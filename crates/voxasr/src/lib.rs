//! voxasr: speech recognition on the CPU or a Vulkan GPU.
//!
//! Start with [`Runtime`]: it picks the CPU kernel set, owns the thread
//! pool and finds devices. `Runtime::load` gives an `Arc<Model>`;
//! `Model::session` gives a [`Session`] that transcribes.
//!
//! The portable core is `voxasr_core` (re-exported as `core`); the kernels
//! are in `voxasr_x86`, `voxasr_arm` and `voxasr_vk`.
pub use voxasr_core as core;
pub use voxasr_core::{canary, conformer, cpu, dolphin, ecapa, gguf, gtcrn, kernels, kyutai_stt, mel, moonshine, moonshine_streaming, nemotron3_diar, omnilingual, ops, par, paraformer, parakeet, qwen3_asr, selftest, silero_vad, sortformer, tdt, voxtral, wav, xlmr_punct};
pub use voxasr_hexagon as hexagon;
pub use voxasr_metal as metal;
pub use voxasr_vk as vk;

pub(crate) mod cache;
pub mod device;
pub mod diarize;
pub mod pool;
pub mod runtime;
pub mod source;
pub mod tinyasr;
pub mod whisper;

pub use diarize::{DiarUpdate, DiarizeMode, DiarizeParams, DiarizeStream, Preset, Turn};
pub use runtime::{available_kernels, ms, parse_kernels, pick_kernels, Embedder, Error, InstanceHold, KernelChoice, Model, ModelInfo, MoonshineStream, MoonshineStreamConfig, MoonshineStreamUpdate, ParakeetStream, ParakeetStreamConfig, Punctuator, Runtime, RuntimeOptions, Session, Timings, Transcript};
pub use tinyasr::{TinyAsrModel, TinyAsrOptions, TinyAsrStream, TinyAsrStreamUpdate, TinyAsrTranscript, TinyLidModel};
pub use voxasr_core::ops::EngineError;
pub use voxasr_core::parakeet::Word;
pub use voxasr_arm::{detect as arm_cpu_features, Features as ArmCpuFeatures};
pub use whisper::{WhisperSession, WhisperTimings};
pub use voxasr_core::{whisper as whisper_model, whisper_decode, whisper_mel};
pub use voxasr_x86::{detect as cpu_features, Features as CpuFeatures};
