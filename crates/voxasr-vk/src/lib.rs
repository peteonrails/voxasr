//! voxasr-vk: the Vulkan backend. `VkOps` implements the core's `Ops` on a
//! device; `vkdec` runs the TDT decoder next to the encoder output.
pub mod ctx;
pub mod vk;
pub mod vkdec;
pub mod vkffi;
