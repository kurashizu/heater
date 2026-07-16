use std::path::Path;
use std::process::Command;

fn main() {
    let src = Path::new("shaders/heater.comp");
    let dst = Path::new("shaders/heater.comp.spv");

    // Always recompile if the source is newer (cheap check, glslang
    // itself skips work when not needed).
    let needs_build = match (src.metadata(), dst.metadata()) {
        (Ok(s), Ok(d)) => s.modified().ok() > d.modified().ok(),
        (Ok(_), Err(_)) => true,
        _ => false,
    };
    if !needs_build && dst.exists() {
        return;
    }

    // Prefer glslangValidator, fall back to glslang.
    for c in ["glslangValidator", "glslang"] {
        let output = match Command::new(c)
            .arg("-V")
            .arg(src)
            .arg("-o")
            .arg(dst)
            .output()
        {
            Ok(o) => o,
            Err(_) => continue, // compiler not found, try the next one
        };
        if output.status.success() {
            println!("cargo:rerun-if-changed=shaders/heater.comp");
            return;
        }
        // A compile failure must be a hard build error, not a silent
        // warning. Otherwise cargo keeps using a stale .spv and the
        // heater silently runs old shader code forever, which is
        // exactly what happened before this check existed.
        eprintln!(
            "--- {c} stdout ---\n{}",
            String::from_utf8_lossy(&output.stdout)
        );
        eprintln!(
            "--- {c} stderr ---\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        panic!("{c} failed to compile shaders/heater.comp (see output above)");
    }
    panic!(
        "glslangValidator/glslang not found in PATH; install the Vulkan SDK or \
         glslang-tools to compile shaders/heater.comp, or manually produce \
         shaders/heater.comp.spv"
    );
}
