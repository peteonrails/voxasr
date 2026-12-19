//! x86-64 kernel sets for voxasr, chosen once at run time.
//!
//! The binary is compiled for the x86-64 baseline; each kernel is a
//! `#[target_feature]` function behind a safe, shape-checking wrapper, and a
//! set is handed out only after `is_x86_feature_detected!` (which also
//! checks that the OS saves the wide registers) confirms the processor runs
//! it. Release check: zmm instructions appear only in `avx512`.
#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
// The kernels index fixed-size register arrays by row; the fast exp's
// constants are deliberate.
#![allow(clippy::needless_range_loop, clippy::approx_constant, clippy::manual_is_multiple_of)]

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;

use voxasr_core::kernels::KernelSet;

/// What the running processor supports, as far as voxasr's kernels care.
#[derive(Clone, Copy, Debug, Default)]
pub struct Features {
    pub avx2_fma_f16c: bool,
    pub avx512: bool,
    pub avx512_vnni: bool,
}

pub fn detect() -> Features {
    #[cfg(target_arch = "x86_64")]
    {
        let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");
        let avx512 = avx2 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl");
        Features { avx2_fma_f16c: avx2, avx512, avx512_vnni: avx512 && is_x86_feature_detected!("avx512vnni") }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        Features::default()
    }
}

/// The kernel sets this processor can run, best first (the portable set,
/// in `voxasr_core::kernels::PORTABLE`, is not listed).
pub fn kernel_sets() -> Vec<&'static KernelSet> {
    let mut v: Vec<&'static KernelSet> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        let f = detect();
        if f.avx512 {
            v.push(if f.avx512_vnni { &avx512::SET } else { &avx512::SET_NO_VNNI });
        }
        if f.avx2_fma_f16c {
            v.push(&avx2::SET);
        }
    }
    v
}
