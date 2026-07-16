//! CPU heating worker pool.
//!
//! Each worker thread spins on a load-modulated ratio of hot iterations
//! to parked iterations. The "hot" work is a small AVX2/FMA-heavy loop
//! that the compiler is told to keep in registers; the parked work is a
//! short `thread::sleep` that yields the core. This is more controllable
//! than a pure spinloop (which would give 100% load at all times) and
//! produces more heat per watt than a generic spinloop because of the
//! FMA instruction density.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

pub struct Shared {
    /// Target load in [0, 1000] units. Workers use this to decide
    /// what fraction of micro-iterations are "hot" vs "cool", which
    /// gives sub-percent resolution and avoids the staircase you'd
    /// see with millisecond-granularity duty cycling.
    pub load_milli: AtomicU32,
    /// Set to true when workers should exit.
    pub stop: AtomicBool,
}

impl Shared {
    pub fn new() -> Self {
        Self {
            load_milli: AtomicU32::new(0),
            stop: AtomicBool::new(false),
        }
    }
    pub fn set_load(&self, load: f32) {
        let v = (load.clamp(0.0, 1.0) * 1000.0) as u32;
        self.load_milli.store(v, Ordering::Relaxed);
    }
    pub fn get_load_milli(&self) -> u32 {
        self.load_milli.load(Ordering::Relaxed)
    }
    #[allow(dead_code)]
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

pub fn run(id: usize, shared: Arc<Shared>) {
    // Pin one worker to each logical CPU (id == logical CPU number).
    // We deliberately do NOT try to guess the SMT sibling layout (some
    // CPUs number siblings interleaved: 0,1 same core, 2,3 next core;
    // others use a "block" layout: 0..N-1 are thread-0 of every core,
    // N..2N-1 are thread-1 of every core). A previous version assumed
    // interleaved numbering and pinned workers to `id * 2`, which on a
    // block-layout CPU (e.g. Ryzen 7000-series under amd-pstate) landed
    // multiple workers on the *same* physical cores while leaving other
    // cores completely idle -- roughly halving real power draw despite
    // every worker reporting 100% busy. Pinning 1:1 to every logical
    // CPU sidesteps the topology guess entirely and also uses both SMT
    // threads per core, which draws more power than one thread/core.
    #[cfg(target_os = "linux")]
    unsafe {
        use libc::{cpu_set_t, sched_setaffinity, CPU_SET};
        let mut set: cpu_set_t = std::mem::zeroed();
        CPU_SET(id, &mut set);
        // SAFETY: `set` is a valid cpu_set_t and `id` is in range (the
        // caller only spawns as many workers as logical CPUs exist).
        sched_setaffinity(0, std::mem::size_of::<cpu_set_t>(), &set);
        let _ = sched_setaffinity; // silence unused on non-Linux
    }
    let _ = id;

    let mut state: u64 = 0x9E3779B97F4A7C15u64.wrapping_add(id as u64);

    // Smooth fractional-duty loop. Each cycle is CYCLE_LEN micro-iterations
    // of which `target` are hot and the rest are cool. We re-read the
    // load only once per cycle, so the duty ratio is held constant for
    // the duration of one cycle. The cycle is short enough (~25 us at
    // full load) that controller updates at 5 Hz feel continuous.
    //
    // On top of the discrete hot/cool choice, we apply a per-cycle EMA to
    // the load so that sudden controller jumps don't translate 1:1 into
    // sudden power changes. This is what gives the trajectory a "smooth
    // glide" feel even when the PI output steps in 1% increments.
    const CYCLE_LEN: u32 = 4096;
    const COOL_SPINS: u32 = 96;
    const LOAD_EMA_ALPHA: u32 = 256; // alpha in 0..=1024; 256 ~= 0.25
    let mut smoothed_load_milli: u32 = 0;

    while !shared.stop.load(Ordering::Relaxed) {
        let target_milli = shared.get_load_milli(); // 0..=1000

        // Smooth the load toward the controller's target.
        let diff = target_milli as i32 - smoothed_load_milli as i32;
        smoothed_load_milli =
            (smoothed_load_milli as i32 + diff * LOAD_EMA_ALPHA as i32 / 1024) as u32;

        if smoothed_load_milli == 0 {
            thread::sleep(Duration::from_millis(20));
            continue;
        }

        // Hot iters target for this cycle.
        let target = ((smoothed_load_milli as u32 * CYCLE_LEN) / 1000).min(CYCLE_LEN);

        for i in 0..CYCLE_LEN {
            if shared.stop.load(Ordering::Relaxed) {
                break;
            }
            if i < target {
                state = hot_iter(state);
            } else {
                for _ in 0..COOL_SPINS {
                    std::hint::spin_loop();
                }
            }
            std::hint::black_box(&state);
        }
    }
}

/// A hot iteration that is meant to stay in registers and not be
/// optimized away.
///
/// The previous version chained 32 FMAs into a single dependent
/// sequence (`f = fma(f, b, a)` re-using `f` every step). Because FMA
/// has ~4 cycles of latency but modern cores can *issue* 2 FMAs/cycle,
/// a single dependency chain leaves the FMA ports idle most of the
/// time: the CPU reports "100% busy" but barely sips power. To
/// actually saturate the execution ports we run several *independent*
/// accumulator chains so the out-of-order engine can overlap their
/// latencies and issue back-to-back FMAs every cycle.
#[inline(always)]
fn hot_iter(mut s: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: we just checked the features.
            unsafe {
                s = hot_iter_avx2(s);
            }
        }
    }
    // Scalar tail that's always live; black_box keeps the compiler
    // from eliding it even when AVX2 is disabled.
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    s = s.wrapping_mul(0xFF51AFD7ED558CCD);
    s ^= s >> 33;
    std::hint::black_box(s);
    s
}

/// 8 independent 256-bit FMA accumulator chains (32 lanes in flight).
///
/// Each chain is a genuine data dependency (`a_i = fma(a_i, mul, add)`),
/// but the 8 chains are mutually independent, so the out-of-order
/// scheduler can interleave them and keep issuing FMAs every cycle
/// instead of stalling on any single chain's ~4-cycle latency. This is
/// what actually saturates the FMA execution ports (and therefore
/// power draw), instead of just keeping the core's busy-bit set while
/// the FMA units idle between dependent ops.
///
/// The base values are derived from `s` but kept in a small,
/// always-normal range ([1, 2)) so we never feed denormals/NaN/Inf into
/// the chain: denormal inputs trigger a slow microcode-assisted path on
/// most x86 cores, which would *reduce* power draw, not increase it.
/// Growth within one call is bounded (24 steps of a ~1e-7 relative
/// increment), and the accumulators are *not* carried across calls
/// (only the integer `s` is), so there is no risk of runaway overflow
/// over a long run either.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hot_iter_avx2(s: u64) -> u64 {
    use std::arch::x86_64::*;

    let base = 1.0 + ((s & 0xFFFF) as f64) * (1.0 / 65536.0); // in [1, 2)
    let mul = _mm256_set1_pd(1.0000001_f64);
    let add = _mm256_set1_pd(0.0000003_f64);

    let mut a0 = _mm256_set1_pd(base);
    let mut a1 = _mm256_set1_pd(base + 0.10);
    let mut a2 = _mm256_set1_pd(base + 0.20);
    let mut a3 = _mm256_set1_pd(base + 0.30);
    let mut a4 = _mm256_set1_pd(base + 0.40);
    let mut a5 = _mm256_set1_pd(base + 0.50);
    let mut a6 = _mm256_set1_pd(base + 0.60);
    let mut a7 = _mm256_set1_pd(base + 0.70);

    for _ in 0..24 {
        a0 = _mm256_fmadd_pd(a0, mul, add);
        a1 = _mm256_fmadd_pd(a1, mul, add);
        a2 = _mm256_fmadd_pd(a2, mul, add);
        a3 = _mm256_fmadd_pd(a3, mul, add);
        a4 = _mm256_fmadd_pd(a4, mul, add);
        a5 = _mm256_fmadd_pd(a5, mul, add);
        a6 = _mm256_fmadd_pd(a6, mul, add);
        a7 = _mm256_fmadd_pd(a7, mul, add);
    }

    // Fold everything down to bits. We don't need a meaningful number,
    // just enough entropy to feed the next call's base and prove to
    // the compiler that all 8 chains are actually used.
    let sum01 = _mm256_add_pd(a0, a1);
    let sum23 = _mm256_add_pd(a2, a3);
    let sum45 = _mm256_add_pd(a4, a5);
    let sum67 = _mm256_add_pd(a6, a7);
    let total = _mm256_add_pd(_mm256_add_pd(sum01, sum23), _mm256_add_pd(sum45, sum67));

    let bits = _mm256_castpd_si256(total);
    let lo = _mm256_extract_epi64(bits, 0) as u64;
    let hi = _mm256_extract_epi64(bits, 2) as u64;
    std::hint::black_box((lo, hi));
    s.wrapping_mul(0xFF51AFD7ED558CCD).wrapping_add(lo ^ hi)
}
