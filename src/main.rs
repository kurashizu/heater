//! heater: drive CPU + GPU to a configurable power level while staying
//! below the user's hotspot temperature limits.
//!
//! Two modes:
//!
//!   * TUI (default): btop-style full-screen dashboard with live charts
//!     and editable parameters. Starts DISARMED: no power is drawn
//!     until you press `a`. This makes it safe to launch the program
//!     in a terminal and review caps/gains before any heat shows up.
//!   * `--no-tui`: headless one-line-per-tick log to stderr. The arm
//!     switch behaves the same way: heating is off until the program
//!     is restarted with a future flag, or a future headless `--arm`.
//!
//! The control loop is the same in both modes; only the renderer differs.
//!
//! Usage:
//!     heater [--cpu-temp 80] [--gpu-temp 90] [--cpu-load 1.0] [--gpu-load 1.0]
//!            [--interval-ms 200] [--pid-kp 1.0] [--pid-ki 0.01]
//!            [--safety-margin 6] [--no-gpu] [--no-cpu] [--no-tui]

use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

mod config;
mod controller;
mod probe;
mod tui;
mod vulkan;
mod worker;

use config::{LiveParams, Params};
use controller::Controller;
use probe::{Probe, SystemProbe};
use vulkan::Device;

fn parse_args() -> (Params, bool) {
    let mut cfg = Params::default();
    // The TUI is the default UI. The user reviews caps, gain, and
    // sensor labels on a frozen dashboard, then presses `a` to arm
    // heating. `--no-tui` opts into the headless one-line-per-tick
    // log for scripts and non-interactive runs.
    let mut tui = true;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--cpu-temp" => cfg.cpu_temp_c = args.next().unwrap().parse().unwrap(),
            "--gpu-temp" => cfg.gpu_temp_c = args.next().unwrap().parse().unwrap(),
            "--cpu-load" => cfg.cpu_target_load = args.next().unwrap().parse().unwrap(),
            "--gpu-load" => cfg.gpu_target_load = args.next().unwrap().parse().unwrap(),
            "--interval-ms" => cfg.interval_ms = args.next().unwrap().parse().unwrap(),
            "--pid-kp" => cfg.kp = args.next().unwrap().parse().unwrap(),
            "--pid-ki" => cfg.ki = args.next().unwrap().parse().unwrap(),
            "--safety-margin" => cfg.safety_margin_c = args.next().unwrap().parse().unwrap(),
            "--no-cpu" => cfg.do_cpu = false,
            "--no-gpu" => cfg.do_gpu = false,
            "--tui" => tui = true,
            "--no-tui" => tui = false,
            "--arm" => cfg.armed = true,
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown argument: {other}");
                print_help();
                std::process::exit(2);
            }
        }
    }
    (cfg, tui)
}

fn print_help() {
    eprintln!(
        "heater - run CPU + GPU as a heater, capped by hotspot temperature

Notes:
  - GPU control uses Vulkan compute; works on any system with a Vulkan
    1.1+ driver (NVIDIA, AMD, Intel, Apple Silicon via MoltenVK).
  - Temperature and power-cap reads use Linux sysfs (/sys/class/hwmon).
    Power-cap writes require root or a udev rule that grants write
    access to /sys/class/hwmon/*/power1_cap; thermal regulation works
    regardless.
  - Memory footprint: ~16 KiB of VRAM for the GPU side; <2 MiB RSS for
    the process.
  - The --tui dashboard (ratatui/crossterm) is the default UI. It
    shows live charts and lets you edit parameters on the fly. The
    heater starts DISARMED: no power is drawn until you press `a`
    in the TUI. Use --no-tui for the headless one-line-per-tick log
    in scripts.

Options:
  --cpu-temp <°C>        CPU hotspot cap (default 80)
  --gpu-temp <°C>        GPU hotspot cap (default 90)
  --cpu-load <0..1>      max CPU load target (default 1.0)
  --gpu-load <0..1>      max GPU load target (default 1.0)
  --interval-ms <ms>     control loop period (default 200)
  --pid-kp <float>       proportional gain (default 1.0)
  --pid-ki <float>       integral gain     (default 0.01)
  --safety-margin <°C>   back off below cap by this much (default 6.0)
  --no-cpu               disable CPU heating
  --no-gpu               disable GPU heating
  --no-tui               run without a UI (headless log instead)
  --arm                  start heating immediately (default: disarmed).
                         In --no-tui mode this is the only way to make
                         the process actually draw power; in --tui mode
                         you can also press `a` to arm interactively."
    );
}

fn main() -> ExitCode {
    let (cfg, use_tui) = parse_args();

    // Trap SIGINT / SIGTERM / SIGHUP so we can shut down cleanly and
    // restore power caps. We use `signal-hook` directly (rather than
    // the `ctrlc` crate) because crossterm internally uses
    // `signal-hook` for SIGWINCH, and in practice the `ctrlc`
    // semaphore-based helper thread never wakes up while the TUI is
    // running. The `signal-hook` API sets an `AtomicBool` directly
    // from a C handler, so it works regardless of what other code is
    // polling.
    let running = Arc::new(AtomicBool::new(true));
    let signal_arrived = Arc::new(AtomicBool::new(false));
    {
        let flag = signal_arrived.clone();
        for sig in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
            // Ignore errors here: if the signal is already handled by
            // something else, the worst that happens is we don't
            // shut down on that particular signal.
            let _ = signal_hook::flag::register(sig, flag.clone());
        }
    }

    eprintln!(
        "[heater] caps: cpu={:.0}°C, gpu={:.0}°C; targets: cpu={:.0}%, gpu={:.0}%; interval={} ms; mode={}",
        cfg.cpu_temp_c,
        cfg.gpu_temp_c,
        cfg.cpu_target_load * 100.0,
        cfg.gpu_target_load * 100.0,
        cfg.interval_ms,
        if use_tui { "tui" } else { "headless" },
    );

    // --- Build probes -------------------------------------------------------
    let probe = match SystemProbe::discover() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[probe] failed to discover sensors: {e}");
            return ExitCode::from(1);
        }
    };
    eprintln!(
        "[probe] cpu hotspot sensor = {} ({})",
        probe.cpu_label(),
        probe.cpu_path().display()
    );
    if let Some((path, label)) = probe.gpu_path_label() {
        eprintln!("[probe] gpu hotspot sensor = {label} ({})", path.display());
    } else {
        eprintln!("[probe] WARNING: no GPU hotspot sensor found; --no-gpu recommended");
    }

    // --- Set up GPU compute (optional) --------------------------------------
    let mut gpu_dev: Option<Device> = if cfg.do_gpu {
        match vulkan::Entry::load() {
            Ok(entry) => {
                let entry = Arc::new(entry);
                match Device::new(entry) {
                    Ok(d) => Some(d),
                    Err(e) => {
                        eprintln!("[gpu] Vulkan init failed: {e}; GPU heating disabled");
                        None
                    }
                }
            }
            Err(e) => {
                eprintln!("[gpu] Vulkan loader not found: {e}; GPU heating disabled");
                None
            }
        }
    } else {
        None
    };

    // --- Spin up CPU workers -----------------------------------------------
    // One worker per logical CPU, pinned 1:1 by `sched_setaffinity` in
    // `worker::run`. See the comment there for why we don't try to land
    // exactly one worker per physical core: guessing the SMT sibling
    // layout is fragile, and using every logical CPU draws more power
    // than under-utilizing half the chip.
    let n_workers = if cfg.do_cpu {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        0
    };
    let shared = Arc::new(worker::Shared::new());
    let mut worker_handles = Vec::new();
    for id in 0..n_workers {
        let s = shared.clone();
        worker_handles.push(thread::spawn(move || worker::run(id, s)));
    }

    // --- Apply initial GPU power cap range read (best effort) --------------
    if let Some((min_mw, max_mw)) = probe.gpu_power_cap_range() {
        eprintln!(
            "[gpu] power cap range: {:.0} W - {:.0} W",
            min_mw as f32 / 1e3,
            max_mw as f32 / 1e3,
        );
    }

    // --- Force GPU to maximum performance level ---------------------------
    // AMD's DPM (Dynamic Power Management) won't boost to max clocks
    // unless the workload crosses a threshold in the driver's heuristic.
    // Writing "high" forces the GPU to run at maximum SCLK/MCLK, which
    // is essential for drawing full power as a heater.
    if cfg.do_gpu {
        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            for ent in entries.flatten() {
                let level_path = ent.path().join("device/power_dpm_force_performance_level");
                if level_path.exists() {
                    match std::fs::write(&level_path, "high") {
                        Ok(()) => eprintln!("[gpu] forced DPM performance level to 'high'"),
                        Err(e) => {
                            eprintln!("[gpu] WARNING: could not set DPM level (root needed?): {e}")
                        }
                    }
                    break;
                }
            }
        }
    }

    // --- Force CPU governor to 'performance' mode --------------------------
    // On Linux, the 'ondemand' or 'schedutil' governor may reduce CPU
    // clocks when it doesn't see sustained load. The 'performance'
    // governor locks all cores at maximum frequency, ensuring the
    // AVX2/FMA workers draw full power.
    let saved_governor = if cfg.do_cpu {
        let saved = read_cpu_governor();
        let _ = force_cpu_governor("performance");
        saved
    } else {
        None
    };

    // --- Build controller + LiveParams -------------------------------------
    let live = Arc::new(LiveParams::from_params(&cfg));
    let mut controller = Controller::new(
        Box::new(probe),
        gpu_dev.take(),
        shared.clone(),
        live.clone(),
    );

    // --- Run ----------------------------------------------------------------
    let result = if use_tui {
        tui::run(
            &mut controller,
            live.clone(),
            running.clone(),
            signal_arrived.clone(),
        )
    } else {
        run_headless(&running, &mut controller, live.clone(), &signal_arrived)
    };

    // --- Shutdown ----------------------------------------------------------
    eprintln!("[heater] shutting down...");
    controller.shutdown();
    for h in worker_handles {
        let _ = h.join();
    }
    restore_gpu_dpm_level();
    if let Some(gov) = saved_governor {
        let _ = force_cpu_governor(&gov);
    }
    running.store(false, Ordering::SeqCst);
    eprintln!("[heater] done");
    if let Err(e) = result {
        eprintln!("[heater] error: {e}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}

/// Headless control loop. One tick per `interval_ms`, with a one-line
/// stderr log. The TUI uses the same controller from a different loop.
fn run_headless(
    running: &Arc<AtomicBool>,
    controller: &mut Controller,
    _live: Arc<LiveParams>,
    signal_arrived: &Arc<AtomicBool>,
) -> std::io::Result<()> {
    while running.load(Ordering::SeqCst) {
        // Translate the signal-hook "arrived" flag into the controller's
        // "still running" flag the first time we see it.
        if signal_arrived.swap(false, Ordering::SeqCst) {
            running.store(false, Ordering::SeqCst);
            break;
        }
        let tick = Instant::now();
        let snap = controller.tick();
        let interval = Duration::from_millis(snap.params.interval_ms.max(20) as u64);
        eprintln!(
            "[tick {:>5}] cpu {:.1}°C load={:.0}%  gpu {:.1}°C load={:.0}%",
            snap.tick,
            snap.cpu_temp_c,
            snap.cpu_load * 100.0,
            snap.gpu_temp_c,
            snap.gpu_load * 100.0,
        );
        let sleep = interval.saturating_sub(tick.elapsed());
        thread::sleep(sleep);
    }
    Ok(())
}

/// Read the current governor of the first CPU that has one, so we can
/// restore it on shutdown instead of leaving every core pinned to
/// 'performance' after the process exits.
fn read_cpu_governor() -> Option<String> {
    let base = std::path::Path::new("/sys/devices/system/cpu");
    for ent in std::fs::read_dir(base).ok()?.flatten() {
        let name = ent.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("cpu") {
            continue;
        }
        let gov_path = ent.path().join("cpufreq/scaling_governor");
        if let Ok(s) = std::fs::read_to_string(&gov_path) {
            let s = s.trim();
            if !s.is_empty() {
                return Some(s.to_string());
            }
        }
    }
    None
}

/// Force all online CPU cores to a given cpufreq governor.
/// Silently returns Ok(()) if sysfs isn't available (non-Linux or
/// no cpufreq support).
fn force_cpu_governor(governor: &str) -> std::io::Result<()> {
    let base = std::path::Path::new("/sys/devices/system/cpu");
    let mut applied = 0u32;
    for ent in std::fs::read_dir(base)?.flatten() {
        let name = ent.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("cpu") {
            continue;
        }
        let gov_path = ent.path().join("cpufreq/scaling_governor");
        if gov_path.exists() {
            if std::fs::write(&gov_path, governor.as_bytes()).is_ok() {
                applied += 1;
            }
        }
    }
    if applied > 0 {
        eprintln!("[cpu] set {applied} cores to '{governor}' governor");
    }
    Ok(())
}

/// Restore the GPU DPM performance level to 'auto' on shutdown.
fn restore_gpu_dpm_level() {
    if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
        for ent in entries.flatten() {
            let level_path = ent.path().join("device/power_dpm_force_performance_level");
            if level_path.exists() {
                let _ = std::fs::write(&level_path, "auto");
                eprintln!("[gpu] restored DPM performance level to 'auto'");
                break;
            }
        }
    }
}
