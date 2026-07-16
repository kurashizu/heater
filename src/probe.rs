//! Hardware probes: read CPU and GPU hotspot temperatures and (when
//! possible) tweak the GPU power cap. Linux uses sysfs; other platforms
//! can implement the `Probe` trait with their own backends.

use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

pub trait Probe: Send {
    fn cpu_temp_c(&self) -> Option<f32>;
    fn cpu_path(&self) -> &Path;
    fn cpu_label(&self) -> &str;
    fn gpu_temp_c(&self) -> Option<f32>;
    fn gpu_path_label(&self) -> Option<(PathBuf, String)>;
    fn gpu_power_cap_range(&self) -> Option<(u64, u64)>;
    fn set_gpu_power_cap(&self, cap_mw: u64) -> bool;
}

pub struct SystemProbe {
    cpu: Sensor,
    gpu: Option<Sensor>,
    gpu_power: Option<PowerCap>,
}

struct Sensor {
    path: PathBuf,
    label: String,
}

struct PowerCap {
    cap_path: PathBuf,
    min_mw: u64,
    max_mw: u64,
}

/// Read a sysfs label file for a given temp index.
fn read_label(dir: &Path, idx: usize) -> Option<String> {
    fs::read_to_string(dir.join(format!("temp{idx}_label")))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Read a sysfs milli-degree-Celsius input file.
fn read_input(dir: &Path, idx: usize) -> Option<f32> {
    let s = fs::read_to_string(dir.join(format!("temp{idx}_input"))).ok()?;
    s.trim().parse::<i64>().ok().map(|v| v as f32 / 1000.0)
}

/// Pick the CPU hotspot sensor from a die-temperature driver. Returns
/// the (file, label) pair, preferring "Tctl" / "Tdie" / "Package id 0"
/// depending on the driver.
fn pick_cpu_hotspot(dir: &Path, driver: &str) -> Option<Sensor> {
    for idx in 1..=8 {
        let Some(label) = read_label(dir, idx) else {
            continue;
        };
        if !is_cpu_hotspot(driver, &label) {
            continue;
        }
        if read_input(dir, idx).is_some() {
            return Some(Sensor {
                path: dir.join(format!("temp{idx}_input")),
                label,
            });
        }
    }
    None
}

/// Pick the GPU hotspot sensor from a graphics driver. Prefers
/// "junction" / "hotspot", falls back to "edge".
fn pick_gpu_hotspot(dir: &Path) -> Option<Sensor> {
    // Pass 1: junction / hotspot.
    for idx in 1..=8 {
        let Some(label) = read_label(dir, idx) else {
            continue;
        };
        if label.eq_ignore_ascii_case("junction") || label.eq_ignore_ascii_case("hotspot") {
            if read_input(dir, idx).is_some() {
                return Some(Sensor {
                    path: dir.join(format!("temp{idx}_input")),
                    label,
                });
            }
        }
    }
    // Pass 2: edge as a less-accurate fallback.
    for idx in 1..=8 {
        let Some(label) = read_label(dir, idx) else {
            continue;
        };
        if label.eq_ignore_ascii_case("edge") {
            if read_input(dir, idx).is_some() {
                return Some(Sensor {
                    path: dir.join(format!("temp{idx}_input")),
                    label,
                });
            }
        }
    }
    None
}

/// Parse a power-cap sysfs node.
fn read_power_cap(dir: &Path) -> Option<PowerCap> {
    let cap_path = dir.join("power1_cap");
    let cap_max = dir.join("power1_cap_max");
    let cap_min = dir.join("power1_cap_min");
    if !(cap_path.exists() && cap_max.exists() && cap_min.exists()) {
        return None;
    }
    let parse_uw =
        |p: &Path| -> Option<u64> { fs::read_to_string(p).ok()?.trim().parse::<u64>().ok() };
    let min_uw = parse_uw(&cap_min)?;
    let max_uw = parse_uw(&cap_max)?;
    Some(PowerCap {
        cap_path,
        // sysfs power values are in microwatts; expose in milliwatts.
        min_mw: min_uw / 1_000,
        max_mw: max_uw / 1_000,
    })
}

impl SystemProbe {
    pub fn discover() -> Result<Self, String> {
        let entries = fs::read_dir("/sys/class/hwmon")
            .map_err(|e| format!("read_dir /sys/class/hwmon: {e}"))?;
        let mut cpu: Option<Sensor> = None;
        let mut gpu: Option<Sensor> = None;
        let mut gpu_power: Option<PowerCap> = None;
        for ent in entries.flatten() {
            let dir = ent.path();
            let name = match fs::read_to_string(dir.join("name")) {
                Ok(n) => n.trim().to_string(),
                Err(_) => continue,
            };
            if cpu.is_none() && (name == "k10temp" || name == "coretemp" || name == "zenpower") {
                cpu = pick_cpu_hotspot(&dir, &name);
            }
            if gpu.is_none() && (name == "amdgpu" || name == "nvidia" || name == "nvidia_gpu") {
                gpu = pick_gpu_hotspot(&dir);
                if name == "amdgpu" {
                    gpu_power = read_power_cap(&dir);
                }
            }
        }
        let cpu = cpu.ok_or_else(|| "no CPU hotspot sensor found".to_string())?;
        Ok(Self {
            cpu,
            gpu,
            gpu_power,
        })
    }
}

fn is_cpu_hotspot(driver: &str, label: &str) -> bool {
    let l = label.to_ascii_lowercase();
    if driver == "k10temp" {
        // Tctl is the package-level control temp on Zen.
        return l == "tctl" || l == "tccd1" || l == "tdie";
    }
    if driver == "coretemp" {
        // "Package id 0" is the hottest core package sensor.
        return l.starts_with("package id") || l.starts_with("core ");
    }
    if driver == "zenpower" {
        return l == "tctl" || l == "tdie";
    }
    false
}

impl Probe for SystemProbe {
    fn cpu_temp_c(&self) -> Option<f32> {
        read_milli(&self.cpu.path)
    }
    fn cpu_path(&self) -> &Path {
        &self.cpu.path
    }
    fn cpu_label(&self) -> &str {
        &self.cpu.label
    }
    fn gpu_temp_c(&self) -> Option<f32> {
        self.gpu.as_ref().and_then(|s| read_milli(&s.path))
    }
    fn gpu_path_label(&self) -> Option<(PathBuf, String)> {
        self.gpu.as_ref().map(|s| (s.path.clone(), s.label.clone()))
    }
    fn gpu_power_cap_range(&self) -> Option<(u64, u64)> {
        self.gpu_power.as_ref().map(|p| (p.min_mw, p.max_mw))
    }
    fn set_gpu_power_cap(&self, cap_mw: u64) -> bool {
        if let Some(p) = &self.gpu_power {
            // The cap file expects microwatts.
            let uw = cap_mw.saturating_mul(1_000);
            let clamped = uw.clamp(p.min_mw * 1_000, p.max_mw * 1_000);
            return fs::write(&p.cap_path, clamped.to_string().as_bytes()).is_ok();
        }
        false
    }
}

fn read_milli(path: &Path) -> Option<f32> {
    let mut s = String::new();
    let mut f = fs::File::open(path).ok()?;
    f.read_to_string(&mut s).ok()?;
    let v: i64 = s.trim().parse().ok()?;
    Some(v as f32 / 1000.0)
}

// Suppress unused-io-import warning in non-Linux builds.
#[allow(dead_code)]
fn _silence_io() -> io::Result<()> {
    Ok(())
}
