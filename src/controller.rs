//! Control loop: reads sensors, runs the PI controller, drives the workers
//! and the GPU, and exposes a `Snapshot` for the TUI.
//!
//! The loop is the same algorithm as before (EMA on input, smooth PI with
//! anti-windup, EMA on output, hard-trip above cap+margin). The TUI calls
//! `tick()` once per frame; the headless mode calls it in a plain loop with
//! `std::thread::sleep` between ticks.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::config::{ControllerState, LiveParams, Params, Snapshot};
use crate::probe::Probe;
use crate::vulkan::Device;
use crate::worker;

const HISTORY_LEN: usize = 120; // 24 s at 5 Hz
const TEMP_EMA_ALPHA: f32 = 0.18;
const OUTPUT_EMA_ALPHA: f32 = 0.35;
const OVERSHOOT_GRACE_TICKS: u32 = 4;
const HARD_TRIP_MARGIN_C: f32 = 8.0;
const GPU_FULL_ITERS: u32 = 50_000;

pub struct Controller {
    pub probe: Box<dyn Probe>,
    pub gpu_dev: Option<Device>,
    pub shared: Arc<worker::Shared>,
    pub live: Arc<LiveParams>,
    gpu_power_range: Option<(u64, u64)>,

    // Loop state
    cpu_load: f32,
    gpu_load: f32,
    cpu_load_ema: f32,
    gpu_load_ema: f32,
    cpu_int: f32,
    gpu_int: f32,
    cpu_temp_ema: Option<f32>,
    gpu_temp_ema: Option<f32>,
    cpu_overshoot_ticks: u32,
    gpu_overshoot_ticks: u32,
    tick_count: u64,

    // Histories (most-recent on the right)
    cpu_temp_hist: Vec<f32>,
    gpu_temp_hist: Vec<f32>,
    cpu_load_hist: Vec<f32>,
    gpu_load_hist: Vec<f32>,
}

impl Controller {
    pub fn new(
        probe: Box<dyn Probe>,
        gpu_dev: Option<Device>,
        shared: Arc<worker::Shared>,
        live: Arc<LiveParams>,
    ) -> Self {
        let p = live.get();
        let gpu_power_range = probe.gpu_power_cap_range();
        // Even if the per-device flags and caps say "go", the master
        // arm switch defaults to off, so we start cold. The user
        // presses `a` in the TUI to actually start drawing power.
        let cpu_load = if p.armed && p.do_cpu {
            p.cpu_target_load
        } else {
            0.0
        };
        let gpu_load = if p.armed && p.do_gpu {
            p.gpu_target_load
        } else {
            0.0
        };
        shared.set_load(cpu_load);
        let mut gpu_dev = gpu_dev;
        if let Some(dev) = gpu_dev.as_mut() {
            dev.set_load(if gpu_load > 0.0 { 1.0 } else { 0.0 });
        }
        Self {
            probe,
            gpu_dev,
            shared,
            live,
            gpu_power_range,
            cpu_load,
            gpu_load,
            cpu_load_ema: cpu_load,
            gpu_load_ema: gpu_load,
            cpu_int: 0.0,
            gpu_int: 0.0,
            cpu_temp_ema: None,
            gpu_temp_ema: None,
            cpu_overshoot_ticks: 0,
            gpu_overshoot_ticks: 0,
            tick_count: 0,
            cpu_temp_hist: vec![f32::NAN; HISTORY_LEN],
            gpu_temp_hist: vec![f32::NAN; HISTORY_LEN],
            cpu_load_hist: vec![0.0; HISTORY_LEN],
            gpu_load_hist: vec![0.0; HISTORY_LEN],
        }
    }

    /// The current interval as set by `Params::interval_ms`. We snapshot
    /// it on every tick so the TUI can change it on the fly.
    fn interval(&self) -> Duration {
        Duration::from_millis(self.live.get().interval_ms.max(20) as u64)
    }

    /// One control step. Returns the snapshot the TUI can render. This
    /// function does not sleep — the caller (headless loop or TUI) is
    /// responsible for pacing.
    pub fn tick(&mut self) -> Snapshot {
        let tick = Instant::now();
        let p: Params = self.live.get();

        let cpu_temp_raw = self.probe.cpu_temp_c().unwrap_or(f32::NAN);
        let gpu_temp_raw = self.probe.gpu_temp_c().unwrap_or(f32::NAN);

        let cpu_temp = match (cpu_temp_raw.is_nan(), self.cpu_temp_ema) {
            (true, _) => f32::NAN,
            (false, None) => {
                self.cpu_temp_ema = Some(cpu_temp_raw);
                cpu_temp_raw
            }
            (false, Some(prev)) => {
                let v = prev * (1.0 - TEMP_EMA_ALPHA) + cpu_temp_raw * TEMP_EMA_ALPHA;
                self.cpu_temp_ema = Some(v);
                v
            }
        };
        let gpu_temp = match (gpu_temp_raw.is_nan(), self.gpu_temp_ema) {
            (true, _) => f32::NAN,
            (false, None) => {
                self.gpu_temp_ema = Some(gpu_temp_raw);
                gpu_temp_raw
            }
            (false, Some(prev)) => {
                let v = prev * (1.0 - TEMP_EMA_ALPHA) + gpu_temp_raw * TEMP_EMA_ALPHA;
                self.gpu_temp_ema = Some(v);
                v
            }
        };

        // CPU PI
        let mut cpu_pi = if p.do_cpu && !cpu_temp.is_nan() {
            let err = (p.cpu_temp_c - cpu_temp) / p.safety_margin_c;
            let mut v = pi_step(err, p.kp, p.ki, &mut self.cpu_int);
            v *= p.cpu_target_load;
            if cpu_temp >= p.cpu_temp_c + HARD_TRIP_MARGIN_C {
                self.cpu_overshoot_ticks += 1;
                if self.cpu_overshoot_ticks >= OVERSHOOT_GRACE_TICKS {
                    v = 0.0;
                }
            } else {
                self.cpu_overshoot_ticks = 0;
            }
            v
        } else if !p.do_cpu {
            0.0
        } else {
            p.cpu_target_load
        };
        cpu_pi = cpu_pi.clamp(0.0, 1.0);
        // Master arm switch. When the user hasn't armed the heater
        // yet, force the load to zero even if `do_cpu` is true. We
        // still let the PI run (so the integrator tracks when arming
        // happens) but its output is gated.
        if !p.armed {
            cpu_pi = 0.0;
        }
        self.cpu_load_ema += (cpu_pi - self.cpu_load_ema) * OUTPUT_EMA_ALPHA;
        self.cpu_load = self.cpu_load_ema.clamp(0.0, 1.0);
        self.shared.set_load(self.cpu_load);

        // GPU PI
        let mut gpu_pi = if p.do_gpu && self.gpu_dev.is_some() && !gpu_temp.is_nan() {
            let err = (p.gpu_temp_c - gpu_temp) / p.safety_margin_c;
            let mut v = pi_step(err, p.kp, p.ki, &mut self.gpu_int);
            v *= p.gpu_target_load;
            if gpu_temp >= p.gpu_temp_c + HARD_TRIP_MARGIN_C {
                self.gpu_overshoot_ticks += 1;
                if self.gpu_overshoot_ticks >= OVERSHOOT_GRACE_TICKS {
                    v = 0.0;
                }
            } else {
                self.gpu_overshoot_ticks = 0;
            }
            v
        } else if !p.do_gpu || self.gpu_dev.is_none() {
            0.0
        } else {
            p.gpu_target_load
        };
        gpu_pi = gpu_pi.clamp(0.0, 1.0);
        if !p.armed {
            gpu_pi = 0.0;
        }
        self.gpu_load_ema += (gpu_pi - self.gpu_load_ema) * OUTPUT_EMA_ALPHA;
        self.gpu_load = self.gpu_load_ema.clamp(0.0, 1.0);

        // Drive the GPU. Keep the queue saturated with the max dispatch
        // count and modulate only the inner-iteration count.
        let interval = self.interval();
        if let Some(dev) = self.gpu_dev.as_mut() {
            if self.gpu_load > 0.0 {
                dev.set_load(1.0);
                let iters = ((self.gpu_load * GPU_FULL_ITERS as f32) as u32).max(1);
                let deadline = Instant::now() + interval.saturating_sub(tick.elapsed());
                loop {
                    if let Err(e) = dev.run(iters) {
                        eprintln!("[gpu] dispatch error: {e}; disabling GPU");
                        dev.destroy();
                        self.gpu_dev = None;
                        break;
                    }
                    if Instant::now() >= deadline {
                        break;
                    }
                }
            } else {
                dev.set_load(0.0);
            }
        }

        // Power cap (best effort). We always set the cap to max so the
        // driver doesn't independently throttle the GPU while the
        // controller is doing its job. The cap is a safety net for
        // runaway conditions; the controller is the primary throttle.
        // (The old code scaled the cap with load, which double-throttled
        // and prevented full power in normal operation.)
        if self.gpu_dev.is_some() {
            if let Some((_, max_mw)) = self.gpu_power_range {
                let _ = self.probe.set_gpu_power_cap(max_mw);
            }
        }

        // Update histories
        self.tick_count += 1;
        push_ring(&mut self.cpu_temp_hist, cpu_temp_raw);
        push_ring(&mut self.gpu_temp_hist, gpu_temp_raw);
        push_ring(&mut self.cpu_load_hist, self.cpu_load * 100.0);
        push_ring(&mut self.gpu_load_hist, self.gpu_load * 100.0);

        self.snapshot_inner(
            cpu_temp,
            gpu_temp,
            ControllerState {
                cpu_integral: self.cpu_int,
                gpu_integral: self.gpu_int,
                cpu_pi,
                gpu_pi,
                cpu_overshoot_ticks: self.cpu_overshoot_ticks,
                gpu_overshoot_ticks: self.gpu_overshoot_ticks,
            },
        )
    }

    fn snapshot_inner(&self, cpu_temp: f32, gpu_temp: f32, st: ControllerState) -> Snapshot {
        let p = self.live.get();
        Snapshot {
            cpu_temp_c: cpu_temp,
            gpu_temp_c: gpu_temp,
            cpu_load: self.cpu_load,
            gpu_load: self.gpu_load,
            params: p,
            tick: self.tick_count,
            cpu_sensor_label: self.probe.cpu_label().to_string(),
            gpu_sensor_label: self.probe.gpu_path_label().map(|(_, l)| l),
            gpu_power_cap_range: self.gpu_power_range,
            cpu_temp_history: self.cpu_temp_hist.clone(),
            gpu_temp_history: self.gpu_temp_hist.clone(),
            cpu_load_history: self.cpu_load_hist.clone(),
            gpu_load_history: self.gpu_load_hist.clone(),
            controller_state: st,
        }
    }

    /// Restore the GPU power cap and shut down workers. The worker pool
    /// polls `shared.stop` between iters, so flipping it is what actually
    /// unblocks the `join()` calls in `main`.
    pub fn shutdown(&mut self) {
        // Belt-and-suspenders disarm: set the master switch off so
        // any in-flight tick is forced to zero, drop the worker load
        // to 0, and tell the workers to exit. The first one is what
        // actually stops the load within a tick; the others are what
        // unblock the worker joins.
        let mut p = self.live.get();
        p.armed = false;
        self.live.set(&p);
        self.shared.set_load(0.0);
        self.shared.request_stop();
        if let Some(dev) = self.gpu_dev.take() {
            dev.destroy();
        }
        if let Some((_, max_mw)) = self.gpu_power_range {
            self.probe.set_gpu_power_cap(max_mw);
        }
    }
}

fn push_ring(buf: &mut Vec<f32>, v: f32) {
    if buf.len() >= HISTORY_LEN {
        buf.remove(0);
    }
    buf.push(v);
}

/// Smooth PI step with a saturated P term.
///
/// `err` is in units of "margin below cap". With the default kp=1.0 the
/// P term is exactly `clamp(err, 0, 1)`: at err >= 1 (more than one
/// safety-margin below the cap) the output saturates at 1.0, so we get
/// full power when we're well below the cap. Within the last `margin`
/// degrees the output ramps linearly from 1.0 to 0.0, and the integrator
/// removes any steady-state offset so the temperature settles right at
/// the cap rather than `margin` below it. The integrator is clamped to
/// ±2 for anti-windup.
fn pi_step(err: f32, kp: f32, ki: f32, integral: &mut f32) -> f32 {
    let p = (kp * err).clamp(0.0, 1.0);
    *integral += err;
    *integral = integral.clamp(-2.0, 2.0);
    (p + ki * *integral).clamp(0.0, 1.0)
}
