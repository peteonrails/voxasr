//! voxasr-core: the portable, Rattle-ready core of voxasr.
//!
//! No unsafe code, no dependencies, no `std::simd`, memory maps or FFI. It
//! holds the GGUF reader (over [`gguf::TensorSource`]), the shape checks in
//! [`extents`], the mel frontend, the FastConformer encoder and Parakeet
//! model definition, TDT decoding, the [`ops::Ops`] interface that backends
//! implement, and the portable CPU backend whose kernels are the reference
//! every other kernel set is checked against.
#![forbid(unsafe_code)]
// The core keeps Rattle's subset in view: explicit index loops, no iterator
// adaptors in hot code, wide kernel signatures. These lints argue against
// that style, not against correctness. The fast exp's ln 2 / log2(e)
// constants are deliberate (the polynomial was fitted to them).
#![allow(
    clippy::needless_range_loop,
    clippy::manual_div_ceil,
    clippy::manual_is_multiple_of,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::int_plus_one,
    clippy::manual_swap,
    clippy::should_implement_trait,
    clippy::len_without_is_empty,
    clippy::manual_clamp,
    clippy::assign_op_pattern,
    clippy::approx_constant,
    clippy::manual_memcpy,
    clippy::unwrap_or_default
)]

pub mod canary;
pub mod cohere;
pub mod cohere_v2;
pub mod conformer;
pub mod diarize;
pub mod dolphin;
pub mod cpu;
pub mod ecapa;
pub mod extents;
pub mod gguf;
pub mod gigaam;
pub mod gtcrn;
pub mod kernels;
pub mod kquant;
pub mod kyutai_stt;
pub mod load;
pub mod mel;
pub mod moonshine;
pub mod moonshine_streaming;
pub mod nemotron3_diar;
pub mod omnilingual;
pub mod ops;
pub mod par;
pub mod paraformer;
pub mod parakeet;
pub mod qwen3_asr;
pub mod segment;
pub mod selftest;
pub mod sensevoice;
pub mod silero_vad;
pub mod sortformer;
pub mod tdt;
pub mod v8;
pub mod voxtral;
pub mod wav;
pub mod whisper;
pub mod whisper_decode;
pub mod whisper_mel;
pub mod xlmr_punct;
