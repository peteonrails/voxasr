//! voxasr-core: the portable, Rattle-ready core of voxasr.
//!
//! No unsafe code, no dependencies, no `std::simd`, memory maps or FFI. It
//! holds the GGUF reader (over [`gguf::TensorSource`]), the shape checks in
//! [`extents`], the mel frontend, the FastConformer encoder and Parakeet
//! model definition, TDT decoding, the [`ops::Ops`] interface that backends
//! implement, and the portable CPU backend whose kernels are the reference
//! every other kernel set is checked against.
#![forbid(unsafe_code)]

pub mod conformer;
pub mod cpu;
pub mod extents;
pub mod gguf;
pub mod kernels;
pub mod mel;
pub mod ops;
pub mod par;
pub mod parakeet;
pub mod selftest;
pub mod tdt;
pub mod v8;
pub mod wav;
