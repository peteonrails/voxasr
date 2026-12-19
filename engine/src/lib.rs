//! voxasr: a speech-to-text engine with a CPU and a Vulkan backend.
//! See DESIGN.md. This is the Rattle crate root; `twin/lib.rs` is the
//! plain-Rust root that compiles the same files with cargo.

#[path = "v8_rattle.rs"]
pub mod v8;
#[path = "vkffi_rattle.rs"]
pub mod vkffi;

/// The proved shape checks (crate `extents`).
pub mod extents {
    pub use ::extents::{fits, gemm_fits, range_fits};
}

pub mod api;
pub mod conformer;
pub mod cpu;
pub mod device;
pub mod gguf;
pub mod kernels;
pub mod mel;
pub mod ops;
pub mod parakeet;
pub mod selftest;
pub mod tdt;
pub mod vk;
pub mod vkdec;
pub mod wav;
