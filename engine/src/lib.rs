//! voxasr: a speech-to-text engine with a CPU and a Vulkan backend.
//! See DESIGN.md.

#[cfg(feature = "rattle")]
#[path = "v8_rattle.rs"]
pub mod v8;
#[cfg(not(feature = "rattle"))]
#[path = "v8_rust.rs"]
pub mod v8;

#[cfg(feature = "rattle")]
#[path = "vkffi_rattle.rs"]
pub mod vkffi;
#[cfg(not(feature = "rattle"))]
#[path = "vkffi_rust.rs"]
pub mod vkffi;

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
pub mod wav;
