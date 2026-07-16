//! Runtime-configurable parameters and the live state the TUI / controller
//! share.
//!
//! The control loop reads parameters every tick from a `LiveParams` made of
//! atomics, so changes from the TUI take effect on the next tick without
//! locking. `Params` is the plain-old-data view of the same fields used for
//! CLI parsing and the TUI display.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Bit-cast helpers so we can store f32 in an `AtomicU32` without taking a
/// lock. The f32↔u32 bit reinterpret is a no-op for finite values; NaN
/// survives the round-trip.
#[inline]
fn f_to_bits(v: f32) -> u32 {
    v.to_bits()
}
#[inline]
fn bits_to_f(v: u32) -> f32 {
    f32::from_bits(v)
}

/// All knobs the user can tune at runtime (from the CLI or the TUI).
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub cpu_temp_c: f32,
    pub gpu_temp_c: f32,
    pub cpu_target_load: f32,
    pub gpu_target_load: f32,
    pub interval_ms: u32,
    pub kp: f32,
    pub ki: f32,
    pub safety_margin_c: f32,
    pub do_cpu: bool,
    pub do_gpu: bool,
    /// Master switch for heating. When false, the controller forces
    /// `cpu_load=0` and `gpu_load=0` regardless of the per-device
    /// `do_cpu` / `do_gpu` flags. The TUI starts in this state so the
    /// user can review caps, gain, and sensor labels before any power
    /// is drawn. Press `a` in the TUI to arm.
    pub armed: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            cpu_temp_c: 80.0,
            gpu_temp_c: 90.0,
            cpu_target_load: 1.0,
            gpu_target_load: 1.0,
            interval_ms: 200,
            // kp=1.0 with the saturated P term in `pi_step` means:
            //   - when err >= 1 (temp more than `margin` below cap), the
            //     P term is 1.0 and the output is full power;
            //   - within the last `margin` degrees the output ramps
            //     linearly from 1.0 to 0.0;
            //   - the I term removes the steady-state offset so the
            //     temperature settles right at the cap, not below it.
            // The previous default (kp=0.15) gave a 100% load only at
            // err >= 6.67, which is 40 °C below the cap — so the GPU
            // never reached full power in normal operation.
            kp: 1.0,
            ki: 0.01,
            safety_margin_c: 6.0,
            do_cpu: true,
            do_gpu: true,
            // Start disarmed so launching the program (or the TUI)
            // never starts heating on its own. The user explicitly
            // arms from the TUI.
            armed: false,
        }
    }
}

/// Lock-free view of `Params` for the control loop and the TUI.
#[derive(Default)]
pub struct LiveParams {
    cpu_temp_c: AtomicU32,
    gpu_temp_c: AtomicU32,
    cpu_target_load: AtomicU32,
    gpu_target_load: AtomicU32,
    interval_ms: AtomicU32,
    kp: AtomicU32,
    ki: AtomicU32,
    safety_margin_c: AtomicU32,
    do_cpu: AtomicBool,
    do_gpu: AtomicBool,
    armed: AtomicBool,
}

impl LiveParams {
    pub fn from_params(p: &Params) -> Self {
        let l = Self::default();
        l.set(p);
        l
    }

    pub fn set(&self, p: &Params) {
        self.cpu_temp_c
            .store(f_to_bits(p.cpu_temp_c), Ordering::Relaxed);
        self.gpu_temp_c
            .store(f_to_bits(p.gpu_temp_c), Ordering::Relaxed);
        self.cpu_target_load
            .store(f_to_bits(p.cpu_target_load), Ordering::Relaxed);
        self.gpu_target_load
            .store(f_to_bits(p.gpu_target_load), Ordering::Relaxed);
        self.interval_ms.store(p.interval_ms, Ordering::Relaxed);
        self.kp.store(f_to_bits(p.kp), Ordering::Relaxed);
        self.ki.store(f_to_bits(p.ki), Ordering::Relaxed);
        self.safety_margin_c
            .store(f_to_bits(p.safety_margin_c), Ordering::Relaxed);
        self.do_cpu.store(p.do_cpu, Ordering::Relaxed);
        self.do_gpu.store(p.do_gpu, Ordering::Relaxed);
        self.armed.store(p.armed, Ordering::Relaxed);
    }

    pub fn get(&self) -> Params {
        Params {
            cpu_temp_c: bits_to_f(self.cpu_temp_c.load(Ordering::Relaxed)),
            gpu_temp_c: bits_to_f(self.gpu_temp_c.load(Ordering::Relaxed)),
            cpu_target_load: bits_to_f(self.cpu_target_load.load(Ordering::Relaxed)),
            gpu_target_load: bits_to_f(self.gpu_target_load.load(Ordering::Relaxed)),
            interval_ms: self.interval_ms.load(Ordering::Relaxed),
            kp: bits_to_f(self.kp.load(Ordering::Relaxed)),
            ki: bits_to_f(self.ki.load(Ordering::Relaxed)),
            safety_margin_c: bits_to_f(self.safety_margin_c.load(Ordering::Relaxed)),
            do_cpu: self.do_cpu.load(Ordering::Relaxed),
            do_gpu: self.do_gpu.load(Ordering::Relaxed),
            armed: self.armed.load(Ordering::Relaxed),
        }
    }
}

/// What the TUI reads back from the controller each frame.
///
/// `temp_history` and `load_history` are fixed-size ring buffers (most
/// recent sample on the right) so the dashboard can draw sparklines
/// without locking the controller.
#[derive(Clone)]
pub struct Snapshot {
    pub cpu_temp_c: f32,
    pub gpu_temp_c: f32,
    pub cpu_load: f32,
    pub gpu_load: f32,
    pub params: Params,
    pub tick: u64,
    pub cpu_sensor_label: String,
    pub gpu_sensor_label: Option<String>,
    pub gpu_power_cap_range: Option<(u64, u64)>,
    pub cpu_temp_history: Vec<f32>,
    pub gpu_temp_history: Vec<f32>,
    pub cpu_load_history: Vec<f32>,
    pub gpu_load_history: Vec<f32>,
    pub controller_state: ControllerState,
}

/// Per-tick state of the PI controller, useful for the TUI to show whether
/// we are throttling or pinned at full load.
#[derive(Clone, Copy, Debug, Default)]
pub struct ControllerState {
    pub cpu_integral: f32,
    pub gpu_integral: f32,
    pub cpu_pi: f32,
    pub gpu_pi: f32,
    pub cpu_overshoot_ticks: u32,
    pub gpu_overshoot_ticks: u32,
}
