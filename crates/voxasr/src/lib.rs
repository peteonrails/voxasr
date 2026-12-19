//! voxasr: speech recognition on the CPU or a Vulkan GPU.
//!
//! This facade picks the device and the CPU kernel set, maps the model file,
//! and exposes the engine API. The portable core is `voxasr_core` (re-exported
//! as `core`), the kernels are in `voxasr_x86` and `voxasr_vk`.
pub use voxasr_core as core;
pub use voxasr_core::{conformer, cpu, gguf, kernels, mel, ops, parakeet, selftest, tdt, wav};
pub use voxasr_vk::{vk, vkdec};

pub mod api;
pub mod device;
pub mod source;
pub use voxasr_x86::{detect as cpu_features, Features as CpuFeatures};
