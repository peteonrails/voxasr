//! x86-64 kernel sets for voxasr. Filled in by the CPU-speed work; for now it
//! only reports what the processor supports.
#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

pub use voxasr_core::kernels::PANEL;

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
