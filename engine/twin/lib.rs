//! Plain-Rust root of the engine: the same source files as the Rattle crate
//! (`src/lib.rs`), with the Rust versions of the three modules that differ.

#[path = "../src/v8_rust.rs"]
pub mod v8;
#[path = "../src/vkffi_rust.rs"]
pub mod vkffi;
#[path = "../../extents/twin.rs"]
pub mod extents;

#[path = "../src/api.rs"]
pub mod api;
#[path = "../src/conformer.rs"]
pub mod conformer;
#[path = "../src/cpu.rs"]
pub mod cpu;
#[path = "../src/device.rs"]
pub mod device;
#[path = "../src/gguf.rs"]
pub mod gguf;
#[path = "../src/kernels.rs"]
pub mod kernels;
#[path = "../src/mel.rs"]
pub mod mel;
#[path = "../src/ops.rs"]
pub mod ops;
#[path = "../src/parakeet.rs"]
pub mod parakeet;
#[path = "../src/selftest.rs"]
pub mod selftest;
#[path = "../src/tdt.rs"]
pub mod tdt;
#[path = "../src/vk.rs"]
pub mod vk;
#[path = "../src/vkdec.rs"]
pub mod vkdec;
#[path = "../src/wav.rs"]
pub mod wav;
