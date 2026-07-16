# heater

Use your CPU and GPU as a space heater, with a hard thermal cap so the
silicon stays safe. Vulkan compute means it works on any GPU vendor
with a Vulkan 1.1+ driver (NVIDIA, AMD, Intel, Apple Silicon via
MoltenVK).

## What it does

* Reads the **CPU hotspot** temperature (AMD `Tctl` / Intel `Package id 0`).
* Reads the **GPU hotspot** temperature (junction for AMD, hotspot for
  NVIDIA).
* Drives a CPU spinloop with AVX2+FMA on each core (tunable load).
* Drives a tiny Vulkan compute shader on the GPU (one 16 KiB SSBO and
  one 16-byte atomic counter).
* Runs a smooth PI controller with anti-windup and EMA on both input
  and output; force-load=0 if the temperature climbs >8 °C past the cap
  for more than 4 ticks.
* Optionally launches a btop-style full-screen dashboard that draws
  live sparklines of temperature and load and lets you edit every
  parameter on the fly.

## Build

    cargo build --release

The resulting binary is ~810 KiB statically linked (no Vulkan SDK
needed; the loader is loaded via `dlopen`).

You also need a precompiled SPIR-V blob at
`shaders/heater.comp.spv`. To regenerate it:

    glslangValidator -V shaders/heater.comp -o shaders/heater.comp.spv

(`build.rs` will run this automatically if `glslangValidator` is on
`PATH`.)

## Run

    ./target/release/heater                  # headless, default: cpu_t<=80, gpu_t<=90
    ./target/release/heater --tui            # btop-style dashboard
    ./target/release/heater --gpu-temp 70    # tighter GPU cap
    ./target/release/heater --no-cpu         # GPU only
    ./target/release/heater --no-gpu         # CPU only

Other options:

* `--cpu-temp` / `--gpu-temp`: hotspot cap in °C (default 80 / 90)
* `--cpu-load` / `--gpu-load`: max load target in [0, 1]
* `--interval-ms`: control-loop period (default 200)
* `--pid-kp` / `--pid-ki`: PI gains (default 1.0 / 0.01)
* `--safety-margin`: ramp width below the cap (default 6 °C)
* `--tui` / `--no-tui`: launch the dashboard or stay headless

The control loop is a smooth PI controller with anti-windup and an EMA
on both input and output. The P term saturates at 1.0 once the
hotspot is more than one safety-margin below the cap, so the device
runs at full power when there's thermal headroom and throttles
smoothly as it approaches the cap.

## TUI keys

The dashboard layout:

```
┌─ CPU  [ON] ─────────────────────────────────────┐
│ Tctl   temp  66.0°C  load 60%  cap 80°C  +14°C │
│ ┌─ temp °C ──────────────────────────────────┐ │
│ │ ▁▂▃▄▅▆▇████████████████████████████ 66.9 °C│ │
│ └────────────────────────────────────────────┘ │
│ ┌─ load % ───────────────────────────────────┐ │
│ │ ▁▂▃▄▅▆▇████████████████████████████ 65.7 %│ │
│ └────────────────────────────────────────────┘ │
├─ GPU  [ON] ─────────────────────────────────────┤
│ junction …  (same shape)                        │
├─ controller ───────────────────────────────────┤
│ ▶ CPU cap   80 °C      CPU PI  0.64  I +0.32   │
│   GPU cap   90 °C      GPU PI  0.18  I +0.08   │
│   kp        0.150      tick    42               │
│   ki        0.0050                              │
│   …                                            │
├─ status ────────────────────────────────────────┤
│ he  power-cap 127-182 W                         │
└────────────────────────────────────────────────┘
```

* `Tab` / `↑` / `↓` — select a field
* `←` / `→` — adjust value (Shift = ×10 step)
* `Space` / `Enter` — toggle CPU / GPU heating (on the DoCpu/DoGpu rows)
* `r` — reset everything to defaults
* `?` — toggle the help overlay
* `q` / `Esc` / `Ctrl-C` — quit

Edits are applied immediately: the next control tick reads the new
value from the shared `LiveParams` and the controller adjusts.

## Permissions

* GPU power-cap writes (`/sys/class/hwmon/*/power1_cap`) require root
  or a udev rule. Thermal regulation works without this; you just
  won't get the optional power-cap modulation.
* Everything else (temperature reads, Vulkan) works as an unprivileged
  user.

## Memory & runtime cost

* Process RSS: ~3 MiB (TUI takes a bit more than headless)
* VRAM: 16 KiB SSBO + 16 B counter
* CPU: a worker thread per logical core, scaled by the controller

## Cross-platform notes

* **Linux**: tested. CPU/GPU temp + power cap via sysfs.
* **Windows / macOS**: the Vulkan path works out of the box. The sysfs
  probe currently has no fallback; add a Windows (WMI / NVAPI) and
  macOS (IOKit / SMC) implementation of the `Probe` trait to enable
  thermal control there. The heater will still spin the GPU on those
  platforms; you just can't cap temperature without sensors.
