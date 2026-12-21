#![allow(clippy::manual_div_ceil, clippy::too_many_arguments, clippy::needless_range_loop)]
//! voxasr-vk: the Vulkan backend.
//!
//! [`ctx`] is the layer over ash (instance, device context, buffers,
//! command streams); [`vk::VkOps`] implements the core's `Ops` on it; and
//! [`vkdec`] runs the TDT decoder next to the encoder output.
pub mod caps;
pub mod ctx;
pub mod vk;
pub mod vkdec;

pub use ctx::{DeviceCtx, DeviceDesc, GgmlFacts, Instance};
