//! The engine's API, shaped for voxtype.
//!
//! - [`Runtime`]: one per process. It owns the CPU thread pool and the
//!   CPU kernel set (picked once from what the processor supports), and finds
//!   devices.
//! - [`Model`] (`Arc`): a model loaded onto one device. Immutable; its
//!   weights are shared by every session. On a GPU it holds the device
//!   context, so dropping the last `Arc<Model>` (and its sessions) releases
//!   the device and its memory.
//! - [`Session`] (`&mut`): what one transcription stream needs: activation
//!   arenas planned for a clip length, and the decoder state. `prepare`
//!   sizes the arenas and can run while the user is still recording;
//!   `transcribe` then allocates nothing on the encoder path unless the clip
//!   is longer.
//!
//! On a device error a call returns [`Error::Engine`]; after
//! `DeviceLost` or `Timeout` the model is lost (`Model::is_lost`) and the
//! caller drops it and loads it again, on the CPU if need be.

use crate::device::{self, Choice, DeviceDesc, Selected};
use crate::pool::Pool;
use crate::source::MmapSource;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;
use voxasr_core::canary::{self, Canary};
use voxasr_core::cohere::{self, Cohere, DecPlan};
use voxasr_core::cohere_v2::{self, CohereV2};
use voxasr_core::conformer::{encoder_len, rel_positions, Plan, Positions};
use voxasr_core::cpu::{CpuCacheReplay, CpuLoader, CpuOps, CpuWeights};
use voxasr_core::ops::WeightSink;
use voxasr_core::dolphin::{self, Dolphin};
use voxasr_core::ecapa::{self, Ecapa};
use voxasr_core::gigaam::{self, GigaAm};
use voxasr_core::omnilingual::{self, Omnilingual};
use voxasr_core::sensevoice::{self, SenseVoice};
use voxasr_core::gguf::{self, FileSource, Gguf, TensorSource};
use voxasr_core::kernels::KernelSet;
use voxasr_core::kyutai_stt::{self, KyutaiStt};
use voxasr_core::mel::{Frontend, MelConfig};
use voxasr_core::moonshine::{self, Moonshine};
use voxasr_core::moonshine_streaming::{self, MoonshineStreaming};
use voxasr_core::nemotron3_diar::{self, Nemotron3Diar};
use voxasr_core::ops::{Act, Buf, EngineError, Ops};
use voxasr_core::par::Parallel;
use voxasr_core::paraformer::{self, Paraformer};
use voxasr_core::parakeet::{self, Parakeet, Word};
use voxasr_core::qwen3_asr::{self, Qwen3Asr};
use voxasr_core::sortformer::{self, Sortformer};
use voxasr_core::tdt::{DecodeState, TdtHead};
use voxasr_core::voxtral::{self, Voxtral};
use voxasr_core::whisper_mel;
use voxasr_core::xlmr_punct::XlmrPunctModel;
use voxasr_hexagon::{HexagonContext, HexagonLoader, HexagonOps, HexagonWeights};
use voxasr_vk::ctx::{DeviceCtx, Instance};
use voxasr_vk::vk::{VkLoader, VkOps, VkWeights};
use voxasr_vk::vkdec::{VkTdtState, VkTdtWeights};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The backend failed (see [`EngineError`]).
    Engine(EngineError),
    /// The model file is missing, malformed or of an unsupported kind.
    Model(String),
    /// The audio is unusable (too short, wrong format).
    Audio(String),
    /// The requested device does not exist or cannot be opened.
    Device(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Engine(e) => write!(f, "{}", e),
            Error::Model(s) => write!(f, "model: {}", s),
            Error::Audio(s) => write!(f, "audio: {}", s),
            Error::Device(s) => write!(f, "device: {}", s),
        }
    }
}

impl std::error::Error for Error {}

impl From<EngineError> for Error {
    fn from(e: EngineError) -> Error {
        Error::Engine(e)
    }
}

impl Error {
    /// The device is gone: drop the model and load it again (on the CPU).
    pub fn device_lost(&self) -> bool {
        matches!(self, Error::Engine(EngineError::DeviceLost) | Error::Engine(EngineError::Timeout))
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Timings {
    pub mel_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

pub struct Transcript {
    pub text: String,
    pub tokens: Vec<usize>,
    /// Words with their time spans (see `voxasr_core::parakeet::words`).
    pub words: Vec<Word>,
    pub timings: Timings,
}

pub fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Which CPU kernel set to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelChoice {
    /// The best the processor supports.
    Auto,
    Portable,
    Avx2,
    Avx512,
    /// AArch64 Advanced SIMD.
    Neon,
    /// AArch64 with the int8 tiles on `sdot`.
    NeonDotprod,
    /// AArch64 with the Q8_0 tile on `smmla`.
    NeonI8mm,
}

pub fn parse_kernels(s: &str) -> Result<KernelChoice, String> {
    match s {
        "auto" => Ok(KernelChoice::Auto),
        "portable" => Ok(KernelChoice::Portable),
        "avx2" => Ok(KernelChoice::Avx2),
        "avx512" => Ok(KernelChoice::Avx512),
        "neon" => Ok(KernelChoice::Neon),
        "neon-dotprod" => Ok(KernelChoice::NeonDotprod),
        "neon-i8mm" => Ok(KernelChoice::NeonI8mm),
        _ => Err(format!("unknown kernel set '{}' (auto, portable, avx2, avx512, neon, neon-dotprod, neon-i8mm)", s)),
    }
}

/// The kernel sets this processor can run, best first, the portable set last.
pub fn available_kernels() -> Vec<&'static KernelSet> {
    let mut v = voxasr_x86::kernel_sets();
    v.extend(voxasr_arm::kernel_sets());
    v.push(&voxasr_core::kernels::PORTABLE);
    v
}

/// The kernel set for `choice`, if the processor can run it.
pub fn pick_kernels(choice: KernelChoice) -> Result<&'static KernelSet, String> {
    let sets = available_kernels();
    let want = match choice {
        KernelChoice::Auto => return Ok(sets[0]),
        KernelChoice::Portable => "portable",
        KernelChoice::Avx2 => "avx2",
        KernelChoice::Avx512 => "avx512",
        KernelChoice::Neon => "neon",
        KernelChoice::NeonDotprod => "neon-dotprod",
        KernelChoice::NeonI8mm => "neon-i8mm",
    };
    match sets.into_iter().find(|s| s.name == want) {
        Some(s) => Ok(s),
        None => Err(format!("this processor cannot run the {} kernels", want)),
    }
}

pub struct RuntimeOptions {
    /// CPU threads (the caller's included). 0 means the number of cores, at most 8.
    pub threads: usize,
    pub kernels: KernelChoice,
}

impl Default for RuntimeOptions {
    fn default() -> RuntimeOptions {
        RuntimeOptions { threads: 0, kernels: KernelChoice::Auto }
    }
}

pub struct Runtime {
    threads: usize,
    par: Arc<dyn Parallel>,
    /// Loading is a one-off burst: it packs weights on every core (up to 8)
    /// whatever the sessions' thread count.
    load_par: Arc<dyn Parallel>,
    ks: &'static KernelSet,
    /// The live Vulkan instance, if any: listings and loads reuse it, and
    /// it goes when the last device and listing using it do.
    instance: Mutex<Weak<Instance>>,
}

/// Keeps a Vulkan instance alive while it lives; see [`Runtime::hold_instance`].
pub struct InstanceHold(#[allow(dead_code)] Option<Arc<Instance>>);

/// What a model file holds, from its header alone.
#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub architecture: String,
    pub head: String,
    pub tensors: usize,
    pub params: u64,
    pub file_bytes: u64,
    /// Bytes of tensor data per GGUF type name ("F16", "Q8_0", ...).
    pub dtype_bytes: Vec<(String, u64)>,
}

impl ModelInfo {
    /// Whether `Model::session` transcribes with this file: Parakeet with a
    /// TDT head, Parakeet-architecture RNN-T models (Nemotron ASR), GigaAM
    /// RNN-T, SenseVoice (CTC) and Dolphin (CTC). Callers route other files
    /// elsewhere.
    pub fn transcribes(&self) -> bool {
        matches!(
            (self.architecture.as_str(), self.head.as_str()),
            ("parakeet", "tdt")
                | ("parakeet", "rnnt")
                | ("gigaam", "rnnt")
                | ("sensevoice", "ctc")
                | ("paraformer", "cif")
                | ("omnilingual", "ctc")
                | ("moonshine", _)
                | ("moonshine_streaming", _)
                | ("dolphin", "ctc")
                | ("canary", "transformer")
                | ("qwen3_asr", "llm")
                | ("cohere_asr", "transformer")
                | ("cohere_v2", "transformer")
                | ("cohere_asr_v2", "transformer")
                | ("voxtral", "transformer")
                | ("kyutai_stt", "delayed_streams")
        )
    }

    /// Whether this model supports stateful incremental streaming
    /// (`Model::parakeet_stream` or `Model::moonshine_stream`).
    pub fn supports_streaming(&self) -> bool {
        matches!(
            (self.architecture.as_str(), self.head.as_str()),
            ("parakeet", "tdt") | ("parakeet", "rnnt") | ("moonshine_streaming", _)
        )
    }
}

impl Runtime {
    pub fn new(opts: RuntimeOptions) -> Result<Runtime, Error> {
        let threads = if opts.threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8)
        } else {
            opts.threads
        };
        let ks = pick_kernels(opts.kernels).map_err(Error::Device)?;
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
        let par: Arc<dyn Parallel> = Arc::new(Pool::new(threads));
        let load_par: Arc<dyn Parallel> = if cores > threads { Arc::new(voxasr_core::par::Scoped(cores)) } else { par.clone() };
        Ok(Runtime { threads, par, load_par, ks, instance: Mutex::new(Weak::new()) })
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn kernels(&self) -> &'static KernelSet {
        self.ks
    }

    pub fn parallel(&self) -> Arc<dyn Parallel> {
        self.par.clone()
    }

    /// Keep the Vulkan instance alive while the returned value lives, so a
    /// device listing (`select`, `devices`, `whisper_cpp_gpu`) and the load
    /// after it share one instead of creating one each (about 70-150 ms
    /// apiece). Drop it once the model is loaded: an idle hold keeps the
    /// instance (and the driver's device files) open.
    pub fn hold_instance(&self) -> InstanceHold {
        InstanceHold(self.instance().ok())
    }

    /// The pool that packs weights at load.
    pub(crate) fn load_parallel(&self) -> Arc<dyn Parallel> {
        self.load_par.clone()
    }

    pub(crate) fn instance(&self) -> Result<Arc<Instance>, String> {
        let mut g = match self.instance.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(i) = g.upgrade() {
            return Ok(i);
        }
        let i = Instance::new()?;
        *g = Arc::downgrade(&i);
        Ok(i)
    }

    /// The Vulkan devices (none without a Vulkan loader).
    pub fn devices(&self) -> Vec<DeviceDesc> {
        match self.instance() {
            Ok(i) => i.devices(),
            Err(_) => Vec::new(),
        }
    }

    /// The Qualcomm Hexagon NPU (cDSP) on `aarch64-linux`, if detected.
    pub fn hexagon_device(&self) -> Option<device::HexagonDevice> {
        voxasr_hexagon::detect()
    }

    /// The system default Apple Metal GPU on macOS, if detected.
    pub fn metal_device(&self) -> Option<device::MetalDevice> {
        voxasr_metal::detect()
    }

    /// The device whisper.cpp's `gpu_device = n` uses, as a choice for this
    /// engine: `vulkan:N` for the same physical device, `cpu` when ggml would
    /// find no GPU at `n` (whisper.cpp then runs on the CPU). Reads
    /// GGML_VK_VISIBLE_DEVICES as ggml does. `Err` when the answer cannot be
    /// the same (see `device::whisper_cpp_gpu`).
    pub fn whisper_cpp_gpu(&self, n: i32) -> Result<(Choice, Option<String>), String> {
        let facts = match self.instance() {
            Ok(i) => i.ggml_facts(),
            Err(_) => Vec::new(),
        };
        let visible = std::env::var("GGML_VK_VISIBLE_DEVICES").ok();
        Ok(match device::whisper_cpp_gpu(&facts, visible.as_deref(), n)? {
            Some(index) => (Choice::Vulkan(Some(index)), facts.get(index as usize).map(|d| d.name.clone())),
            None => (Choice::Cpu, None),
        })
    }

    pub fn select(&self, choice: &Choice) -> Result<Selected, Error> {
        if *choice == Choice::Cpu {
            return Ok(Selected::Cpu);
        }
        let hex = self.hexagon_device();
        let metal = self.metal_device();
        if matches!(*choice, Choice::Hexagon | Choice::Metal) {
            return device::select_with_accelerators(choice, &[], hex.as_ref(), metal.as_ref()).map_err(Error::Device);
        }
        device::select_with_accelerators(choice, &self.devices(), hex.as_ref(), metal.as_ref()).map_err(Error::Device)
    }

    /// Read a model file's header: architecture, tensors, types, sizes.
    pub fn inspect(path: &str) -> Result<ModelInfo, Error> {
        let src = FileSource::open(path).map_err(Error::Model)?;
        let g = gguf::read_header(&src).map_err(Error::Model)?;
        Ok(info(&g, src.len()))
    }

    pub fn load(&self, path: &str, choice: &Choice) -> Result<Arc<Model>, Error> {
        self.load_with(path, choice, host_decode_env())
    }

    /// `host_decoder`: on a GPU, also keep the TDT head on the host so a
    /// session can decode on the CPU (for --compare).
    pub fn load_with(&self, path: &str, choice: &Choice, host_decoder: bool) -> Result<Arc<Model>, Error> {
        if crate::whisper::is_ggml_bin(path) {
            return self.load_whisper(path, choice);
        }
        let trace = std::env::var("VOXASR_LOAD_TRACE").is_ok();
        let tl = Instant::now();
        let src_file = FileSource::open(path).map_err(Error::Model)?;
        let g = gguf::read_header(&src_file).map_err(Error::Model)?;
        let a = arch(&g)?;
        if let Arch::Ecapa = a {
            return self.load_ecapa_with_header(path, g);
        }
        // One Vulkan instance for the listing and the device: `devices()`
        // alone would create one and drop it, and the device open below
        // would create another (~70 ms each).
        let _instance = if !matches!(*choice, Choice::Cpu | Choice::Hexagon | Choice::Metal) { self.instance().ok() } else { None };
        let selected = self.select(choice)?;
        let load_arch = |g: &Gguf, src: &dyn TensorSource, sink: &mut dyn WeightSink| -> Result<Def, Error> {
            Ok(match a {
                Arch::Parakeet => Def::Parakeet(parakeet::load_on(g, src, sink, true, self.load_par.as_ref()).map_err(Error::Model)?),
                Arch::GigaAm => Def::GigaAm(gigaam::load(g, src, sink, true, self.load_par.as_ref()).map_err(Error::Model)?),
                Arch::SenseVoice => Def::SenseVoice(sensevoice::load(g, src, sink).map_err(Error::Model)?),
                Arch::Paraformer => Def::Paraformer(paraformer::load(g, src, sink).map_err(Error::Model)?),
                Arch::Omnilingual => Def::Omnilingual(omnilingual::load(g, src, sink).map_err(Error::Model)?),
                Arch::Dolphin => Def::Dolphin(dolphin::load(g, src, sink).map_err(Error::Model)?),
                Arch::Sortformer => Def::Sortformer(sortformer::load(g, src, sink).map_err(Error::Model)?),
                Arch::Nemotron3Diar => Def::Nemotron3Diar(nemotron3_diar::load(g, src, sink).map_err(Error::Model)?),
                Arch::Canary => Def::Canary(canary::load(g, src, sink).map_err(Error::Model)?),
                Arch::Cohere => Def::Cohere(cohere::load(g, src, sink).map_err(Error::Model)?),
                Arch::XlmrPunct => Def::XlmrPunct(XlmrPunctModel::load(g, src, sink).map_err(Error::Model)?),
                Arch::CohereV2 => Def::CohereV2(cohere_v2::load(g, src, sink).map_err(Error::Model)?),
                Arch::Moonshine => Def::Moonshine(moonshine::load(g, src, sink).map_err(Error::Model)?),
                Arch::MoonshineStreaming => Def::MoonshineStreaming(moonshine_streaming::load(g, src, sink).map_err(Error::Model)?),
                Arch::Qwen3Asr => Def::Qwen3Asr(qwen3_asr::load(g, src, sink).map_err(Error::Model)?),
                Arch::Voxtral => Def::Voxtral(voxtral::load(g, src, sink).map_err(Error::Model)?),
                Arch::KyutaiStt => Def::KyutaiStt(kyutai_stt::load(g, src, sink).map_err(Error::Model)?),
                Arch::Ecapa => unreachable!("ECAPA loads on the host"),
            })
        };
        let (backend, def, device, info, model_id) = match selected {
            Selected::Hexagon(desc) => {
                drop(src_file);
                if trace {
                    eprintln!("load: parse header {:.1} ms", ms(tl));
                }
                let ctx = HexagonContext::open(&desc)?;
                let src = MmapSource::open(path).map_err(Error::Model)?;
                src.advise_willneed();
                let mut loader = HexagonLoader::new(Arc::clone(&ctx));
                let def = load_arch(&g, &src, &mut loader)?;
                let id = gguf::model_id(&g, &src).map_err(Error::Model)?;
                let weights = loader.finish()?;
                if trace {
                    eprintln!("load: hexagon weights packed {:.1} ms", ms(tl));
                }
                let _ = std::thread::Builder::new().name(String::from("voxasr-unmap")).spawn(move || drop(src));
                let dev_label = format!("hexagon ({})", desc.name);
                (Backend::Hexagon { ctx, weights }, def, dev_label, info(&g, g.file_len as u64), id)
            }
            Selected::Cpu | Selected::Metal(_) => {
                drop(src_file);
                if trace {
                    eprintln!("load: parse header {:.1} ms", ms(tl));
                }
                // Try the read-only mmap panel cache first; fall back seamlessly
                // to full in-memory packing on miss or mismatch.
                let hit = crate::cache::load_cached(path).and_then(|(cached_w, cached_id)| {
                    let src = MmapSource::open(path).ok()?.with_shared_bytes(true);
                    let mut replay = CpuCacheReplay::new(cached_w);
                    let def = load_arch(&g, &src, &mut replay).ok()?;
                    let weights = replay.finish().ok()?;
                    Some((weights, def, cached_id))
                });
                let (weights, def, id) = if let Some((weights, def, id)) = hit {
                    if trace {
                        eprintln!("load: panel cache hit {:.1} ms", ms(tl));
                    }
                    (weights, def, id)
                } else {
                    let src = MmapSource::open(path).map_err(Error::Model)?;
                    src.advise_willneed();
                    if trace {
                        eprintln!("load: map and advise {:.1} ms", ms(tl));
                    }
                    let mut loader = CpuLoader::new(self.load_par.clone()).with_advise(crate::source::advise_hugepages);
                    let def = load_arch(&g, &src, &mut loader)?;
                    let id = gguf::model_id(&g, &src).map_err(Error::Model)?;
                    let weights = loader.finish();
                    if trace {
                        eprintln!("load: weights packed {:.1} ms", ms(tl));
                    }
                    crate::cache::save_cached(path, &weights, id);
                    if trace {
                        eprintln!("load: panel cache saved {:.1} ms", ms(tl));
                    }
                    // Unmapping populated pages takes tens of ms: do it off the caller's path.
                    let _ = std::thread::Builder::new().name(String::from("voxasr-unmap")).spawn(move || drop(src));
                    (weights, def, id)
                };
                (Backend::Cpu(weights), def, format!("cpu ({})", self.ks.name), info(&g, g.file_len as u64), id)
            }
            Selected::Vulkan(desc) => {
                // Only the header is read on the host; the tensor data goes
                // from the file to the GPU in one pass (VkLoader::load_bulk).
                let src = src_file;
                let instance = self.instance().map_err(Error::Device)?;
                let ctx = DeviceCtx::open(instance, desc.index).map_err(Error::Device)?;
                if trace {
                    eprintln!("load: header + device {:.1} ms", ms(tl));
                }
                // Before any weight: see `arena_reserve`.
                let reserve = ctx.buffer(arena_reserve(), false).ok();
                let mut loader = VkLoader::new(&ctx)?;
                let skip_host_emb = |name: &str| match a {
                    Arch::XlmrPunct => name == "emb.word.weight",
                    Arch::Voxtral => name == "dec.embed_tokens.weight",
                    Arch::KyutaiStt => name == "lm.text_emb.weight" || name.starts_with("lm.emb."),
                    Arch::MoonshineStreaming => {
                        name == "dec.token_embd.weight"
                            || name == "adapter.pos_emb.weight"
                            || name == "enc.embedder.conv1.weight"
                            || name == "enc.embedder.conv2.weight"
                            || (name.starts_with("dec.blocks.") && name.ends_with(".ffn.fc1.weight"))
                    }
                    _ => false,
                };
                // F16, Q4_K and Q5_K tensors are used in place (Q8_0 is repacked).
                // Host-only embedding tables stay off VRAM.
                let f16: Vec<(usize, usize)> = g
                    .tensors
                    .iter()
                    .filter(|t| !skip_host_emb(&t.name))
                    .filter(|t| t.dtype == gguf::TYPE_F16 || t.dtype == gguf::TYPE_Q4_K || t.dtype == gguf::TYPE_Q5_K)
                    .map(|t| (t.start, t.nbytes))
                    .collect();
                loader.load_bulk(path, &f16).map_err(Error::Device)?;
                let q8: Vec<(usize, usize)> = g
                    .tensors
                    .iter()
                    .filter(|t| !skip_host_emb(&t.name))
                    .filter(|t| t.dtype == gguf::TYPE_Q8_0)
                    .map(|t| (t.start, t.nbytes))
                    .collect();
                loader.load_raw_q8(path, &q8).map_err(Error::Device)?;
                if trace {
                    eprintln!("load: bulk weights {:.1} ms", ms(tl));
                }
                let (def, dec) = match a {
                    Arch::Parakeet => {
                        let def = parakeet::load(&g, &src, &mut loader, host_decoder).map_err(Error::Model)?;
                        let dec = VkTdtWeights::load(&g, &src, &mut loader).map_err(Error::Model)?;
                        (Def::Parakeet(def), Some(dec))
                    }
                    Arch::GigaAm => {
                        let def = gigaam::load(&g, &src, &mut loader, host_decoder, &voxasr_core::par::Serial).map_err(Error::Model)?;
                        let dec = VkTdtWeights::load_dims(&g, &src, &mut loader, &gigaam::head_dims(&g).map_err(Error::Model)?).map_err(Error::Model)?;
                        (Def::GigaAm(def), Some(dec))
                    }
                    Arch::SenseVoice => (Def::SenseVoice(sensevoice::load(&g, &src, &mut loader).map_err(Error::Model)?), None),
                    Arch::Paraformer => (Def::Paraformer(paraformer::load(&g, &src, &mut loader).map_err(Error::Model)?), None),
                    Arch::Omnilingual => (Def::Omnilingual(omnilingual::load(&g, &src, &mut loader).map_err(Error::Model)?), None),
                    Arch::Dolphin => (Def::Dolphin(dolphin::load(&g, &src, &mut loader).map_err(Error::Model)?), None),
                    Arch::Sortformer => (Def::Sortformer(sortformer::load(&g, &src, &mut loader).map_err(Error::Model)?), None),
                    Arch::Nemotron3Diar => (Def::Nemotron3Diar(nemotron3_diar::load(&g, &src, &mut loader).map_err(Error::Model)?), None),
                    Arch::Canary => (Def::Canary(canary::load(&g, &src, &mut loader).map_err(Error::Model)?), None),
                    Arch::Cohere => (Def::Cohere(cohere::load(&g, &src, &mut loader).map_err(Error::Model)?), None),
                    Arch::XlmrPunct => (Def::XlmrPunct(XlmrPunctModel::load(&g, &src, &mut loader).map_err(Error::Model)?), None),
                    Arch::CohereV2 => (Def::CohereV2(cohere_v2::load(&g, &src, &mut loader).map_err(Error::Model)?), None),
                    Arch::Moonshine => (Def::Moonshine(moonshine::load(&g, &src, &mut loader).map_err(Error::Model)?), None),
                    Arch::MoonshineStreaming => (Def::MoonshineStreaming(moonshine_streaming::load(&g, &src, &mut loader).map_err(Error::Model)?), None),
                    Arch::Qwen3Asr => (Def::Qwen3Asr(qwen3_asr::load(&g, &src, &mut loader).map_err(Error::Model)?), None),
                    Arch::Voxtral => (Def::Voxtral(voxtral::load(&g, &src, &mut loader).map_err(Error::Model)?), None),
                    Arch::KyutaiStt => (Def::KyutaiStt(kyutai_stt::load(&g, &src, &mut loader).map_err(Error::Model)?), None),
                    Arch::Ecapa => unreachable!("ECAPA loads on the host"),
                };
                let id = gguf::model_id(&g, &src).map_err(Error::Model)?;
                if trace {
                    eprintln!("load: model weights {:.1} ms", ms(tl));
                }
                let weights = loader.finish()?;
                (Backend::Vk { ctx, weights, dec, reserve: Mutex::new(reserve) }, def, format!("vulkan:{} ({})", desc.index, desc.name), info(&g, src.len()), id)
            }
        };
        let mut def = def;
        // Local attention: VOXASR_ATT_WINDOW frames (0 = full context).
        if let Some(w) = std::env::var("VOXASR_ATT_WINDOW").ok().and_then(|v| v.parse().ok()) {
            match &mut def {
                Def::Parakeet(p) => p.encoder.att_window = w,
                Def::Sortformer(s) => s.encoder.att_window = w,
                Def::Cohere(c) => c.encoder.att_window = w,
                Def::Canary(c) => c.encoder.att_window = w,
                Def::Ecapa(_) | Def::GigaAm(_) | Def::SenseVoice(_) | Def::Paraformer(_) | Def::Omnilingual(_) | Def::Dolphin(_) | Def::Whisper(_) | Def::XlmrPunct(_) | Def::CohereV2(_) | Def::Moonshine(_) | Def::MoonshineStreaming(_) | Def::Qwen3Asr(_) | Def::Voxtral(_) | Def::KyutaiStt(_) | Def::Nemotron3Diar(_) => {}
            }
        }
        let mel = match &def {
            Def::Parakeet(p) => Some(&p.mel),
            Def::Sortformer(s) => Some(&s.mel),
            Def::Nemotron3Diar(n) => Some(&n.mel),
            Def::Cohere(c) => Some(&c.mel),
            Def::Canary(c) => Some(&c.mel),
            Def::CohereV2(c) => Some(&c.mel),
            Def::Dolphin(d) => Some(&d.mel),
            // GigaAM's frontend is part of its definition.
            Def::GigaAm(_) | Def::SenseVoice(_) | Def::Paraformer(_) | Def::Omnilingual(_) | Def::XlmrPunct(_) | Def::Moonshine(_) | Def::MoonshineStreaming(_) | Def::Qwen3Asr(_) | Def::Voxtral(_) | Def::KyutaiStt(_) => None,
            Def::Ecapa(_) => unreachable!("ECAPA loads on the host"),
            Def::Whisper(_) => unreachable!("Whisper has its own loader"),
        };
        let mut frontend = match mel {
            None => None,
            Some(mel) => Some(Frontend::new(MelConfig {
            sample_rate: mel.sample_rate,
            n_fft: mel.n_fft,
            win_length: mel.win_length,
            hop: mel.hop,
            n_mels: mel.n_mels,
            f_min: mel.f_min,
            f_max: mel.f_max,
            preemph: mel.preemph,
            normalize: mel.normalize,
        })
        .map_err(Error::Model)?),
        };
        // VOXASR_COHERE_PROMPT=id,id,...: another decoder prompt (experiments).
        if let (Def::Cohere(c), Ok(p)) = (&mut def, std::env::var("VOXASR_COHERE_PROMPT")) {
            c.prompt = p.split(',').filter_map(|t| t.trim().parse().ok()).collect();
        }
        // VOXASR_CANARY_PROMPT=id,id,...: another decoder prompt (experiments).
        if let (Def::Canary(c), Ok(p)) = (&mut def, std::env::var("VOXASR_CANARY_PROMPT")) {
            c.prompt = p.split(',').filter_map(|t| t.trim().parse().ok()).collect();
        }
        if let (Def::Cohere(c), Some(frontend)) = (&def, frontend.as_mut()) {
            frontend.pad_frame = true;
            frontend.set_tables(c.mel_filters.as_deref(), c.mel_window.as_deref()).map_err(Error::Model)?;
        }
        if let (Def::Canary(c), Some(frontend)) = (&def, frontend.as_mut()) {
            frontend.pad_frame = true;
            frontend.set_tables(c.mel_filters.as_deref(), c.mel_window.as_deref()).map_err(Error::Model)?;
        }
        if let (Def::CohereV2(c), Some(frontend)) = (&def, frontend.as_mut()) {
            frontend.pad_frame = true;
            frontend.set_tables(c.mel_filters.as_deref(), c.mel_window.as_deref()).map_err(Error::Model)?;
        }
        if let (Def::Nemotron3Diar(n), Some(frontend)) = (&def, frontend.as_mut()) {
            frontend.set_tables(Some(&n.mel_filters), Some(&n.mel_window)).map_err(Error::Model)?;
        }
        // The CPU and Hexagon paths always keep the host head: they decode there.
        let host_decoder = host_decoder || matches!(backend, Backend::Cpu(_) | Backend::Hexagon { .. });
        if trace {
            eprintln!("load: frontend {:.1} ms", ms(tl));
        }
        Ok(Arc::new(Model { device, info, model_id, def, frontend, backend, ks: self.ks, par: self.par.clone(), host_decoder, _trim: Trim }))
    }

    /// An ECAPA-TDNN speaker-embedding model. Small models run on the host
    /// whatever device was asked for.
    fn load_ecapa_with_header(&self, path: &str, g: Gguf) -> Result<Arc<Model>, Error> {
        let src = MmapSource::open(path).map_err(Error::Model)?;
        let mut loader = CpuLoader::new(self.load_par.clone());
        let def = ecapa::load(&g, &src, &mut loader).map_err(Error::Model)?;
        let model_id = gguf::model_id(&g, &src).map_err(Error::Model)?;
        let mut info = info(&g, g.file_len as u64);
        info.head = String::from("speaker_embedding");
        Ok(Arc::new(Model {
            device: format!("cpu ({})", self.ks.name),
            info,
            model_id,
            def: Def::Ecapa(def),
            frontend: None,
            backend: Backend::Cpu(loader.finish()),
            ks: self.ks,
            par: self.par.clone(),
            host_decoder: false,
            _trim: Trim,
        }))
    }
}

pub(crate) fn type_name(t: u32) -> String {
    match t {
        gguf::TYPE_F32 => String::from("F32"),
        gguf::TYPE_F16 => String::from("F16"),
        gguf::TYPE_Q4_0 => String::from("Q4_0"),
        gguf::TYPE_Q4_1 => String::from("Q4_1"),
        gguf::TYPE_Q5_0 => String::from("Q5_0"),
        gguf::TYPE_Q5_1 => String::from("Q5_1"),
        gguf::TYPE_Q8_0 => String::from("Q8_0"),
        gguf::TYPE_Q2_K => String::from("Q2_K"),
        gguf::TYPE_Q3_K => String::from("Q3_K"),
        gguf::TYPE_Q4_K => String::from("Q4_K"),
        gguf::TYPE_Q5_K => String::from("Q5_K"),
        gguf::TYPE_Q6_K => String::from("Q6_K"),
        gguf::TYPE_BF16 => String::from("BF16"),
        _ => format!("type{}", t),
    }
}

fn info(g: &Gguf, file_bytes: u64) -> ModelInfo {
    let mut dtype_bytes: Vec<(String, u64)> = Vec::new();
    let mut params = 0u64;
    for t in &g.tensors {
        params += t.n_elements() as u64;
        let name = type_name(t.dtype);
        match dtype_bytes.iter_mut().find(|e| e.0 == name) {
            Some(e) => e.1 += t.nbytes as u64,
            None => dtype_bytes.push((name, t.nbytes as u64)),
        }
    }
    ModelInfo {
        architecture: g.get_str("general.architecture").unwrap_or("?").to_string(),
        head: match g.get_str("general.architecture") {
            Ok("sortformer") | Ok("nemotron3_diar") => String::from("diarizer"),
            Ok("canary") | Ok("cohere_asr") | Ok("cohere_v2") | Ok("cohere_asr_v2") | Ok("voxtral") | Ok("moonshine_streaming") => String::from("transformer"),
            Ok("qwen3_asr") => String::from("llm"),
            Ok("gigaam") => g.get_str("stt.gigaam.head_kind").unwrap_or("?").to_string(),
            Ok("sensevoice") => String::from("ctc"),
            Ok("paraformer") => String::from("cif"),
            Ok("dolphin") | Ok("omnilingual") => String::from("ctc"),
            Ok("kyutai_stt") => String::from("delayed_streams"),
            Ok("xlmr_punct") => String::from("punctuation"),
            _ => g.get_str("stt.parakeet.head_kind").unwrap_or("?").to_string(),
        },
        tensors: g.tensors.len(),
        params,
        file_bytes,
        dtype_bytes,
    }
}

/// `VOXASR_HOST_DECODE=1`: on a GPU, run the TDT decoder on the CPU (one
/// GPU submission per transcription instead of one per emitted token).
fn host_decode_env() -> bool {
    std::env::var("VOXASR_HOST_DECODE").map(|v| v == "1").unwrap_or(false)
}

enum Arch {
    Parakeet,
    GigaAm,
    SenseVoice,
    Paraformer,
    Omnilingual,
    Dolphin,
    Sortformer,
    Nemotron3Diar,
    Canary,
    Cohere,
    CohereV2,
    Moonshine,
    MoonshineStreaming,
    Qwen3Asr,
    Voxtral,
    KyutaiStt,
    Ecapa,
    XlmrPunct,
}

fn arch(g: &Gguf) -> Result<Arch, Error> {
    match g.get_str("general.architecture").map_err(Error::Model)? {
        "parakeet" => Ok(Arch::Parakeet),
        "gigaam" => Ok(Arch::GigaAm),
        "sensevoice" => Ok(Arch::SenseVoice),
        "paraformer" => Ok(Arch::Paraformer),
        "omnilingual" => Ok(Arch::Omnilingual),
        "dolphin" => Ok(Arch::Dolphin),
        "sortformer" => Ok(Arch::Sortformer),
        "nemotron3_diar" => Ok(Arch::Nemotron3Diar),
        "canary" => Ok(Arch::Canary),
        "cohere_asr" => Ok(Arch::Cohere),
        "cohere_v2" | "cohere_asr_v2" => Ok(Arch::CohereV2),
        "moonshine" => Ok(Arch::Moonshine),
        "moonshine_streaming" => Ok(Arch::MoonshineStreaming),
        "qwen3_asr" => Ok(Arch::Qwen3Asr),
        "voxtral" => Ok(Arch::Voxtral),
        "kyutai_stt" => Ok(Arch::KyutaiStt),
        "ecapa_tdnn" => Ok(Arch::Ecapa),
        "xlmr_punct" => Ok(Arch::XlmrPunct),
        a => Err(Error::Model(format!("unsupported architecture '{}'", a))),
    }
}

/// A model definition, by family (one per model, so the size difference
/// between variants does not matter).
#[allow(clippy::large_enum_variant)]
pub(crate) enum Def {
    Parakeet(Parakeet),
    GigaAm(GigaAm),
    SenseVoice(SenseVoice),
    Paraformer(Paraformer),
    Omnilingual(Omnilingual),
    Dolphin(Dolphin),
    Sortformer(Sortformer),
    Nemotron3Diar(Nemotron3Diar),
    Canary(Canary),
    Cohere(Cohere),
    CohereV2(CohereV2),
    Moonshine(Moonshine),
    MoonshineStreaming(MoonshineStreaming),
    Qwen3Asr(Qwen3Asr),
    Voxtral(Voxtral),
    KyutaiStt(KyutaiStt),
    Ecapa(Ecapa),
    Whisper(voxasr_core::whisper::Whisper),
    XlmrPunct(XlmrPunctModel),
}

// One per model or session: the size difference costs nothing.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Backend {
    Cpu(Arc<CpuWeights>),
    Hexagon {
        ctx: Arc<HexagonContext>,
        weights: Arc<HexagonWeights>,
    },
    Vk {
        ctx: Arc<DeviceCtx>,
        weights: Arc<VkWeights>,
        dec: Option<VkTdtWeights>,
        /// VRAM held for the first session's activations (see `arena_reserve`).
        reserve: Mutex<Option<voxasr_vk::ctx::Buffer>>,
    },
}

/// Bytes of VRAM a Vulkan load sets aside before the weights for the first
/// session's activations (VOXASR_VK_ARENA_MB, default 128, about a 35 s
/// clip's arena). On a nearly full card whatever is allocated last falls
/// back to system memory (GTT) and is never moved back; activations are
/// written and read many times a pass (split-K partials above all) while
/// weights are read once, so the weights should be the ones that spill. The
/// reserve is freed just before the session's arena is allocated, which
/// then takes its place.
pub(crate) fn arena_reserve() -> u64 {
    std::env::var("VOXASR_VK_ARENA_MB").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(128) << 20
}

pub struct Model {
    /// "cpu (avx512)" or "vulkan:0 (name)".
    pub device: String,
    pub info: ModelInfo,
    /// Identity of the model file (`gguf::model_id`), for saved state.
    pub model_id: u64,
    pub(crate) def: Def,
    /// The mel frontend (Parakeet, Sortformer); ECAPA computes its own
    /// filterbank features.
    pub(crate) frontend: Option<Frontend>,
    pub(crate) backend: Backend,
    pub(crate) ks: &'static KernelSet,
    pub(crate) par: Arc<dyn Parallel>,
    host_decoder: bool,
    // Last, so it runs after the weights above are freed.
    _trim: Trim,
}

/// Returns freed weight memory to the system when the model goes.
struct Trim;

impl Drop for Trim {
    fn drop(&mut self) {
        crate::source::release_free_memory();
    }
}

impl Model {
    /// A model from its parts, with no mel frontend (models that compute
    /// their own features).
    pub(crate) fn assemble(device: String, info: ModelInfo, model_id: u64, def: Def, backend: Backend, rt: &Runtime) -> Arc<Model> {
        Arc::new(Model { device, info, model_id, def, frontend: None, backend, ks: rt.kernels(), par: rt.parallel(), host_decoder: false, _trim: Trim })
    }

    /// Free the VRAM set aside at load (see `arena_reserve`): called just
    /// before a session or stream allocates its arena, which takes its place.
    pub(crate) fn release_reserve(&self) {
        if let Backend::Vk { reserve, .. } = &self.backend {
            drop(match reserve.lock() {
                Ok(mut g) => g.take(),
                Err(p) => p.into_inner().take(),
            });
        }
    }

    /// Whether the device under the model was lost (drop it and reload).
    pub fn is_lost(&self) -> bool {
        match &self.backend {
            Backend::Cpu(_) => false,
            Backend::Hexagon { ctx, .. } => ctx.is_lost(),
            Backend::Vk { ctx, .. } => ctx.is_lost(),
        }
    }

    pub fn on_gpu(&self) -> bool {
        matches!(self.backend, Backend::Vk { .. })
    }

    /// Whether the model is resident on a Qualcomm Hexagon cDSP NPU.
    pub fn on_hexagon(&self) -> bool {
        matches!(self.backend, Backend::Hexagon { .. })
    }

    /// Host bytes the weights take (CPU) or 0 (GPU/NPU: they live in device/DMA-BUF memory).
    pub fn host_weight_bytes(&self) -> usize {
        match &self.backend {
            Backend::Cpu(w) => w.bytes(),
            Backend::Hexagon { .. } | Backend::Vk { .. } => 0,
        }
    }

    pub fn sample_rate(&self) -> usize {
        match (&self.def, &self.frontend) {
            (Def::Ecapa(e), _) => e.cfg.sample_rate,
            (Def::GigaAm(m), _) => m.frontend.sample_rate,
            (Def::SenseVoice(m), _) => m.frontend.sample_rate,
            (Def::Paraformer(m), _) => m.frontend.sample_rate,
            (Def::Omnilingual(m), _) => m.sample_rate,
            (Def::Moonshine(m), _) => m.sample_rate,
            (Def::MoonshineStreaming(m), _) => m.sample_rate,
            (Def::Qwen3Asr(q), _) => q.sample_rate,
            (Def::Voxtral(v), _) => v.sample_rate,
            (_, Some(f)) => f.cfg.sample_rate,
            (_, None) => 16000,
        }
    }

    /// Whether the model diarizes (`diarizer`), rather than transcribing
    /// (`session`) or embedding (`embedder`).
    pub fn is_diarizer(&self) -> bool {
        matches!(self.def, Def::Sortformer(_) | Def::Nemotron3Diar(_))
    }

    /// Maximum speaker slots supported by a diarizer model (`None` otherwise).
    pub fn max_speakers(&self) -> Option<usize> {
        match &self.def {
            Def::Sortformer(s) => Some(s.n_spk),
            Def::Nemotron3Diar(n) => Some(n.n_spk),
            _ => None,
        }
    }

    /// Whether the model gives speaker embeddings (`embedder`).
    pub fn is_embedder(&self) -> bool {
        matches!(self.def, Def::Ecapa(_))
    }

    /// The longest audio, in seconds, that `Session::transcribe` sends
    /// through the encoder at once when the model cuts longer audio itself
    /// at pauses (Parakeet Ultra's VAD head); `None` when it does not, and
    /// a caller should window very long audio on its own.
    pub fn self_segments(&self) -> Option<f64> {
        match &self.def {
            Def::Parakeet(p) => p.seg.as_ref().map(|s| s.cfg.max_segment_s),
            Def::CohereV2(c) if c.max_audio_clip_s > 0.0 => Some(c.max_audio_clip_s as f64),
            _ => None,
        }
    }

    /// The transducer model; transducer sessions exist only on these.
    fn asr(&self) -> Asr<'_> {
        match &self.def {
            Def::Parakeet(p) => Asr::Parakeet(p),
            Def::GigaAm(g) => Asr::GigaAm(g),
            _ => unreachable!("a transcription session on another kind of model"),
        }
    }

    /// Whether the model takes a language prompt (`Session::set_language`).
    pub fn has_language_prompt(&self) -> bool {
        matches!(&self.def, Def::Parakeet(p) if p.prompt.is_some()) || matches!(&self.def, Def::Canary(_) | Def::Cohere(_) | Def::CohereV2(_) | Def::Qwen3Asr(_) | Def::Voxtral(_))
    }

    /// The mel frontend of a Parakeet or Sortformer model.
    pub(crate) fn frontend(&self) -> &Frontend {
        match &self.frontend {
            Some(f) => f,
            None => unreachable!("no mel frontend on this kind of model"),
        }
    }

    /// A speaker embedder on this model (an ECAPA-TDNN speaker model).
    pub fn embedder(self: &Arc<Self>) -> Result<Embedder, Error> {
        let (Def::Ecapa(_), Backend::Cpu(w)) = (&self.def, &self.backend) else {
            return Err(Error::Model(String::from("not a speaker-embedding model")));
        };
        Ok(Embedder { ops: CpuOps::new(w.clone(), self.ks, self.par.clone()), model: self.clone(), scratch: ecapa::Scratch::default(), normalize: true })
    }

    /// A punctuation & true-casing session on this model (`xlmr_punct`),
    /// running on whichever backend (CPU SIMD or Vulkan) the model was loaded on.
    pub fn punctuator(self: &Arc<Self>) -> Result<Punctuator, Error> {
        if !matches!(self.def, Def::XlmrPunct(_)) {
            return Err(Error::Model(String::from("not a punctuation model")));
        }
        let ops = match &self.backend {
            Backend::Cpu(w) => SessionOps::Cpu(CpuOps::new(w.clone(), self.ks, self.par.clone())),
            Backend::Hexagon { weights, .. } => SessionOps::Hexagon(HexagonOps::new(weights.clone(), self.ks, self.par.clone())?),
            Backend::Vk { ctx, weights, .. } => SessionOps::Vk(VkOps::new(ctx, weights.clone())?, None),
        };
        Ok(Punctuator { ops, model: self.clone() })
    }

    /// A streaming Parakeet/Nemotron transcription session that keeps the
    /// transducer LSTM state across chunks while rolling a configurable
    /// `[left_context + chunk + right_context]` encoder window on CPU or GPU.
    pub fn parakeet_stream(self: &Arc<Self>, config: ParakeetStreamConfig) -> Result<ParakeetStream, Error> {
        if !matches!(self.def, Def::Parakeet(_)) {
            return Err(Error::Model(String::from("parakeet_stream requires a Parakeet or Nemotron model")));
        }
        let config = config.validate().map_err(Error::Model)?;
        let session = self.session()?;
        Ok(ParakeetStream::new(session, config))
    }

    /// A true stateful incremental streaming transcription session for
    /// Moonshine Streaming (`general.architecture = moonshine_streaming`) on
    /// CPU or Vulkan. Incrementally encodes incoming audio chunks using the
    /// bounded sliding-window encoder and updates the decoder's cross-attention
    /// KV cache on-device without re-encoding prior audio.
    pub fn moonshine_stream(self: &Arc<Self>, config: MoonshineStreamConfig) -> Result<MoonshineStream, Error> {
        if !matches!(self.def, Def::MoonshineStreaming(_)) {
            return Err(Error::Model(String::from("moonshine_stream requires a moonshine_streaming model")));
        }
        let config = config.validate().map_err(Error::Model)?;
        let session = self.session()?;
        Ok(MoonshineStream::new(session, config))
    }

    /// A new transcription session on this model.
    pub fn session(self: &Arc<Self>) -> Result<Session, Error> {
        match self.def {
            Def::Parakeet(_) | Def::GigaAm(_) | Def::SenseVoice(_) | Def::Paraformer(_) | Def::Omnilingual(_) | Def::Dolphin(_) | Def::Canary(_) | Def::Cohere(_) | Def::CohereV2(_) | Def::Moonshine(_) | Def::MoonshineStreaming(_) | Def::Qwen3Asr(_) | Def::Voxtral(_) | Def::KyutaiStt(_) => {}
            Def::Sortformer(_) | Def::Nemotron3Diar(_) => return Err(Error::Model(String::from("this model diarizes; use Model::diarizer"))),
            Def::Ecapa(_) => return Err(Error::Model(String::from("a speaker-embedding model has no transcription session (use embedder)"))),
            Def::Whisper(_) => return Err(Error::Model(String::from("a Whisper model runs in a Whisper session (use whisper_session)"))),
            Def::XlmrPunct(_) => return Err(Error::Model(String::from("a punctuation model has no transcription session (use punctuator)"))),
        }
        let ops = match &self.backend {
            Backend::Cpu(w) => SessionOps::Cpu(CpuOps::new(w.clone(), self.ks, self.par.clone())),
            Backend::Hexagon { weights, .. } => SessionOps::Hexagon(HexagonOps::new(weights.clone(), self.ks, self.par.clone())?),
            Backend::Vk { ctx, weights, dec, .. } => {
                let mut v = VkOps::new(ctx, weights.clone())?;
                // A CTC model decodes on the host from the argmax of each
                // frame; Cohere's decoder keeps its own buffers.
                let st = match (dec, &self.def) {
                    (_, Def::SenseVoice(_) | Def::Paraformer(_) | Def::Omnilingual(_) | Def::Dolphin(_) | Def::Canary(_) | Def::Cohere(_) | Def::CohereV2(_) | Def::Moonshine(_) | Def::MoonshineStreaming(_) | Def::Qwen3Asr(_) | Def::Voxtral(_) | Def::KyutaiStt(_)) => None,
                    (Some(dec), _) => Some(VkTdtState::new(dec, &mut v)?),
                    (None, _) => return Err(Error::Model(String::from("no decoder weights"))),
                };
                SessionOps::Vk(v, st)
            }
        };
        let (state, prompt) = match &self.def {
            Def::Parakeet(Parakeet { prompt: Some(p), .. }) => (Some(self.asr().head().state()), Some(p.auto)),
            // SenseVoice's language query (automatic by default).
            Def::SenseVoice(sv) => (None, Some(sv.language(None).map_err(Error::Model)?)),
            Def::Paraformer(_) | Def::Omnilingual(_) | Def::Dolphin(_) | Def::Canary(_) | Def::Cohere(_) | Def::CohereV2(_) | Def::Moonshine(_) | Def::MoonshineStreaming(_) | Def::Qwen3Asr(_) | Def::Voxtral(_) | Def::KyutaiStt(_) => (None, None),
            _ => (Some(self.asr().head().state()), None),
        };
        Ok(Session {
            ops,
            model: self.clone(),
            cpu_decode: self.host_decoder && self.on_gpu() && host_decode_env(),
            plan: None,
            prompt,
            prompt_bufs: None,
            enc_proj: None,
            mel_host: Vec::new(),
            pos_table: Vec::new(),
            proj_host: Vec::new(),
            state,
            itn: std::env::var("VOXASR_SENSEVOICE_ITN").map(|v| v != "0").unwrap_or(true),
            co: None,
            lang_prompt: None,
            cohere_v2_language: None,
            cohere_v2_style: None,
        })
    }
}

// One per model or session: the size difference costs nothing.
#[allow(clippy::large_enum_variant)]
enum SessionOps {
    Cpu(CpuOps),
    Hexagon(HexagonOps),
    Vk(VkOps, Option<VkTdtState>),
}

impl SessionOps {
    fn ops(&mut self) -> &mut dyn Ops {
        match self {
            SessionOps::Cpu(c) => c,
            SessionOps::Hexagon(h) => h,
            SessionOps::Vk(v, _) => v,
        }
    }
}

/// A transcription model's definition, by family.
#[derive(Clone, Copy)]
enum Asr<'a> {
    Parakeet(&'a Parakeet),
    GigaAm(&'a GigaAm),
}

impl<'a> Asr<'a> {
    fn head(self) -> &'a TdtHead {
        match self {
            Asr::Parakeet(p) => &p.head,
            Asr::GigaAm(g) => &g.head,
        }
    }

    fn vocab(self) -> &'a [String] {
        match self {
            Asr::Parakeet(p) => &p.vocab,
            Asr::GigaAm(g) => &g.vocab,
        }
    }

    fn n_mels(self) -> usize {
        match self {
            Asr::Parakeet(p) => p.mel.n_mels,
            Asr::GigaAm(g) => g.frontend.n_mels,
        }
    }

    /// Encoder frames for `n_mel` feature frames.
    fn out_len(self, n_mel: usize) -> usize {
        match self {
            Asr::Parakeet(p) => p.encoder.out_len(n_mel),
            Asr::GigaAm(g) => g.encoder.out_len(n_mel),
        }
    }

    fn frame_ms(self) -> (i64, i64) {
        match self {
            Asr::Parakeet(p) => p.frame_ms(),
            Asr::GigaAm(g) => g.frame_ms(),
        }
    }

    fn joint_enc(self) -> (&'a voxasr_core::ops::Weight, &'a voxasr_core::ops::Weight) {
        match self {
            Asr::Parakeet(p) => (&p.joint_enc_w, &p.joint_enc_b),
            Asr::GigaAm(g) => (&g.joint_enc_w, &g.joint_enc_b),
        }
    }
}

/// A session's encoder activations, by family.
enum EncPlan {
    Fast(Plan),
    Giga(gigaam::Plan),
    Ctc(sensevoice::Plan),
    Paraformer(paraformer::Plan),
    Omnilingual(omnilingual::Plan),
    Dolphin(dolphin::Plan),
    CohereV2(Box<cohere_v2::Plan>),
    Moonshine(Box<moonshine::Plan>),
    MoonshineStreaming(Box<moonshine_streaming::Plan>),
    MoonshineStreamingStream(Box<moonshine_streaming::StreamPlan>),
    Qwen3Asr(Box<qwen3_asr::Plan>),
    Voxtral(Box<voxtral::Plan>),
}

impl EncPlan {
    fn arena(&self) -> voxasr_core::ops::ArenaId {
        match self {
            EncPlan::Fast(p) => p.arena,
            EncPlan::Giga(p) => p.arena(),
            EncPlan::Ctc(p) => p.arena,
            EncPlan::Paraformer(p) => p.arena,
            EncPlan::Omnilingual(p) => p.arena,
            EncPlan::Dolphin(p) => p.arena,
            EncPlan::CohereV2(p) => p.arena,
            EncPlan::Moonshine(p) => p.arena,
            EncPlan::MoonshineStreaming(p) => p.arena,
            EncPlan::MoonshineStreamingStream(p) => p.arena,
            EncPlan::Qwen3Asr(p) => p.arena,
            EncPlan::Voxtral(p) => p.arena,
        }
    }

    fn cap_mel(&self) -> usize {
        match self {
            EncPlan::Fast(p) => p.cap_mel,
            EncPlan::Giga(p) => p.cap_mel(),
            EncPlan::Ctc(p) => p.cap,
            EncPlan::Paraformer(p) => p.cap,
            EncPlan::Omnilingual(p) => p.cap_samples,
            EncPlan::Dolphin(p) => p.cap_mel,
            EncPlan::CohereV2(p) => p.cap_mel,
            EncPlan::Moonshine(p) => p.cap_t1,
            EncPlan::MoonshineStreaming(p) => p.cap_cross,
            EncPlan::MoonshineStreamingStream(p) => p.cap_cross,
            EncPlan::Qwen3Asr(p) => p.cap_mel,
            EncPlan::Voxtral(p) => p.cap_chunks,
        }
    }
}

pub struct Session {
    // First, so a GPU session's stream and buffers go before the model.
    ops: SessionOps,
    model: Arc<Model>,
    /// Run the TDT loop on the CPU even with a GPU (needs a model loaded
    /// with `host_decoder`; for --compare).
    pub cpu_decode: bool,
    plan: Option<EncPlan>,
    /// The language prompt index, on prompt-conditioned models.
    prompt: Option<usize>,
    /// The prompt kernel's hidden and output buffers, in the plan's arena.
    prompt_bufs: Option<(Buf, Buf)>,
    enc_proj: Option<Buf>,
    mel_host: Vec<f32>,
    /// Relative positions for the planned capacity; shorter clips take the
    /// middle rows (positions T-1 .. -(T-1)).
    pos_table: Vec<f32>,
    proj_host: Vec<f32>,
    /// The transducer's decoder state (none for a CTC model).
    state: Option<DecodeState>,
    /// SenseVoice's text normalization query (punctuation, case, numbers).
    itn: bool,
    /// The decoder's buffers and scratch, on Cohere models.
    co: Option<CohereState>,
    /// The prompt for `set_language`'s language, before the plan exists.
    lang_prompt: Option<Vec<usize>>,
    /// Active Cohere v2 language and transcript style so `set_language` and
    /// `set_transcript_style` compose regardless of call order.
    cohere_v2_language: Option<String>,
    cohere_v2_style: Option<String>,
}

struct CohereState {
    dec: DecPlan,
    /// The decoder prompt for this session's language.
    prompt: Vec<usize>,
    logits: Vec<f32>,
    host: Vec<f32>,
}

impl Session {
    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    /// Size every buffer for clips up to `seconds` long. Cheap to call again
    /// with the same or a shorter length.
    pub fn prepare(&mut self, seconds: f64) -> Result<(), Error> {
        let samples = (seconds * (self.model.sample_rate() as f64)) as usize;
        if let Def::KyutaiStt(_) = &self.model.def {
            return Ok(());
        }
        if let Def::SenseVoice(sv) = &self.model.clone().def {
            return self.ensure_ctc(sv, sv.frontend.n_frames(samples));
        }
        if let Def::Paraformer(pf) = &self.model.clone().def {
            return self.ensure_paraformer(pf, pf.frontend.n_frames(samples));
        }
        if let Def::Omnilingual(om) = &self.model.clone().def {
            return self.ensure_omnilingual(om, samples);
        }
        if let Def::Dolphin(dol) = &self.model.clone().def {
            return self.ensure_dolphin(dol, self.model.frontend().n_frames(samples));
        }
        if let Def::Moonshine(_) = &self.model.def {
            let (t1, _, _) = moonshine::frontend_lens(samples);
            return self.ensure_moonshine(t1.max(13));
        }
        if let Def::MoonshineStreaming(m) = &self.model.clone().def {
            let t_enc = moonshine_streaming::encoder_t_enc(samples, m.frame_len).clamp(1, m.max_pos);
            let l_pad = m.cumulative_left_context() + moonshine_streaming::FRONTEND_PAD_ENC_FRAMES;
            let r_ctx = m.cumulative_right_context();
            let max_win = moonshine_streaming::OFFLINE_ENCODE_WINDOW_EMIT + l_pad + r_ctx;
            return self.ensure_moonshine_streaming(t_enc.min(max_win), t_enc, m.max_tokens_for(t_enc));
        }
        if let Def::Voxtral(v) = &self.model.clone().def {
            let chunks = samples.div_ceil(v.chunk_samples()).max(1).min(v.max_chunks_per_pass());
            return self.ensure_voxtral(chunks);
        }
        let n_mel = match &self.model.def {
            Def::GigaAm(g) => g.frontend.n_frames(samples),
            Def::Qwen3Asr(q) => samples / q.hop_length,
            _ => self.model.frontend().n_frames(samples),
        };
        self.ensure(n_mel)
    }

    fn ensure(&mut self, n_mel: usize) -> Result<(), Error> {
        if let Def::Canary(_) = self.model.def {
            return self.ensure_canary(n_mel);
        }
        if let Def::Cohere(_) = self.model.def {
            return self.ensure_cohere(n_mel);
        }
        if let Def::CohereV2(_) = self.model.def {
            return self.ensure_cohere_v2(n_mel);
        }
        if let Def::Qwen3Asr(_) = self.model.def {
            return self.ensure_qwen3_asr(n_mel);
        }
        if let Some(p) = &self.plan {
            if p.cap_mel() >= n_mel {
                return Ok(());
            }
        }
        // Free the old plan first (re-planning used to leak it).
        if let Some(p) = self.plan.take() {
            self.ops.ops().arena_free(p.arena());
            self.enc_proj = None;
            self.prompt_bufs = None;
        }
        // Grow by a margin so a slightly longer clip doesn't re-plan.
        let cap = n_mel + n_mel / 4 + 64;
        let model = self.model.clone();
        let m = model.asr();
        let t = m.out_len(cap);
        let jh = m.head().joint_hidden;
        let n_mels = m.n_mels();
        if let SessionOps::Vk(v, _) = &mut self.ops {
            v.ensure_staging((cap * n_mels * 4) as u64)?;
        }
        model.release_reserve();
        let ops = self.ops.ops();
        let plan = match m {
            Asr::Parakeet(p) => EncPlan::Fast(p.encoder.plan(ops, cap)?),
            Asr::GigaAm(g) => EncPlan::Giga(g.encoder.plan(ops, cap)?),
        };
        let arena = plan.arena();
        let fail = |ops: &mut dyn Ops, e: EngineError| -> Error {
            ops.arena_free(arena);
            e.into()
        };
        let enc_proj = match ops.buffer(arena, t * jh) {
            Ok(b) => b,
            Err(e) => return Err(fail(ops, e)),
        };
        self.mel_host = vec![0.0f32; cap * n_mels];
        match (m, &plan) {
            (Asr::Parakeet(p), EncPlan::Fast(fp)) => {
                let d = p.encoder.d_model;
                self.pos_table = vec![0.0f32; (2 * t - 1) * d];
                rel_positions(t, d, &mut self.pos_table);
                // The table stays resident; a clip of T frames reads its middle rows.
                if let Err(e) = ops.write(fp.pos_in, &self.pos_table) {
                    return Err(fail(ops, e));
                }
                if let Some(pr) = &p.prompt {
                    let bufs = ops.buffer(arena, t * pr.hidden).and_then(|h| Ok((h, ops.buffer(arena, t * d)?)));
                    match bufs {
                        Ok(b) => self.prompt_bufs = Some(b),
                        Err(e) => return Err(fail(ops, e)),
                    }
                }
            }
            (Asr::GigaAm(g), EncPlan::Giga(gp)) => {
                // RoPE angles for positions 0..t; a clip reads the first rows.
                if let Err(e) = g.encoder.init_plan(ops, gp, &mut self.pos_table) {
                    return Err(fail(ops, e));
                }
            }
            _ => unreachable!("plan of another model"),
        }
        self.proj_host = vec![0.0f32; t * jh];
        self.enc_proj = Some(enc_proj);
        self.plan = Some(plan);
        Ok(())
    }

    /// Condition a model that takes a language on `language`. Nemotron ASR:
    /// `None` or "auto" is the language-agnostic prompt, otherwise a name
    /// from the model's prompt dictionary, e.g. "en-US" or "de". SenseVoice:
    /// "auto", "zh", "en", "yue", "ja", "ko". Cohere: an ISO 639-1 code such
    /// as "en" or "fr" in its decoder prompt (`None`, "" or "auto": the
    /// file's default prompt). Fails if the model has no prompt for the
    /// language; other models ignore it.
    pub fn set_language(&mut self, language: Option<&str>) -> Result<(), Error> {
        match &self.model.def {
            Def::Parakeet(Parakeet { prompt: Some(p), .. }) => {
                let lang = language.filter(|l| !l.is_empty() && *l != "auto");
                self.prompt = Some(p.index(lang).map_err(Error::Model)?);
            }
            Def::SenseVoice(sv) => self.prompt = Some(sv.language(language).map_err(Error::Model)?),
            Def::Canary(c) => {
                let p = c.prompt_for(language).map_err(Error::Model)?;
                if p.len() != c.prompt.len() {
                    return Err(Error::Model(String::from("canary language prompt has an unexpected length")));
                }
                if let Some(co) = self.co.as_mut() {
                    co.prompt = p.clone();
                }
                self.lang_prompt = Some(p);
            }
            Def::Cohere(c) => {
                let p = match language.filter(|l| !l.is_empty() && *l != "auto") {
                    Some(lang) => cohere::prompt(&c.vocab, lang).map_err(Error::Model)?,
                    None => c.prompt.clone(),
                };
                if p.len() != c.prompt.len() {
                    return Err(Error::Model(String::from("language prompt has an unexpected length")));
                }
                if let Some(co) = self.co.as_mut() {
                    co.prompt = p.clone();
                }
                self.lang_prompt = Some(p);
            }
            Def::CohereV2(c) => {
                let p = c
                    .prompt_for_with_style(language, self.cohere_v2_style.as_deref())
                    .map_err(Error::Model)?;
                self.cohere_v2_language = language.map(String::from);
                self.lang_prompt = Some(p);
            }
            Def::Qwen3Asr(q) => {
                let s = q.suffix_tokens(language).map_err(Error::Model)?;
                self.lang_prompt = Some(s);
            }
            Def::Voxtral(v) => {
                let s = v.suffix_tokens(language).map_err(Error::Model)?;
                self.lang_prompt = Some(s);
            }
            _ => {}
        }
        Ok(())
    }

    /// Select a transcript style for models that support it (Cohere Transcribe
    /// 2.0 and 2.0 Nano: `"verbatim"` or `"clean"`; `None` or `""` uses the
    /// model's default). Fails if the model rejects the style name; other
    /// models ignore it.
    pub fn set_transcript_style(&mut self, style: Option<&str>) -> Result<(), Error> {
        if let Def::CohereV2(c) = &self.model.def {
            let p = c
                .prompt_for_with_style(self.cohere_v2_language.as_deref(), style)
                .map_err(Error::Model)?;
            self.cohere_v2_style = style.map(String::from);
            self.lang_prompt = Some(p);
        }
        Ok(())
    }

    /// Buffers for a CTC model (SenseVoice) up to `n` feature frames.
    fn ensure_ctc(&mut self, sv: &SenseVoice, n: usize) -> Result<(), Error> {
        if let Some(p) = &self.plan {
            if p.cap_mel() >= n {
                return Ok(());
            }
        }
        if let Some(p) = self.plan.take() {
            self.ops.ops().arena_free(p.arena());
        }
        let cap = n + n / 4 + 16;
        if let SessionOps::Vk(v, _) = &mut self.ops {
            v.ensure_staging(((cap + sensevoice::QUERIES) * sv.frontend.dim() * 4) as u64)?;
        }
        self.model.release_reserve();
        let plan = sv.plan(self.ops.ops(), cap)?;
        self.mel_host = vec![0.0f32; cap * sv.frontend.dim()];
        self.proj_host = vec![0.0f32; 2 * (cap + sensevoice::QUERIES)];
        self.plan = Some(EncPlan::Ctc(plan));
        Ok(())
    }

    /// SenseVoice: ask for text normalization (punctuation, case, digits)
    /// or not. On by default, as transcribe.cpp 0.5.2 runs it (0.2.3 ran it
    /// off); `VOXASR_SENSEVOICE_ITN=0` changes the default. Other models
    /// ignore it.
    pub fn set_text_normalization(&mut self, on: bool) {
        self.itn = on;
    }

    /// Transcribe with a CTC model (SenseVoice): features, the encoder and
    /// the CTC head's argmax per frame on the device, the greedy collapse on
    /// the host.
    fn transcribe_ctc(&mut self, sv: &SenseVoice, pcm: &[f32]) -> Result<Transcript, Error> {
        let t0 = Instant::now();
        let model = self.model.clone();
        let n = sv.frontend.n_frames(pcm.len());
        if n == 0 {
            return Err(Error::Audio(String::from("audio too short")));
        }
        self.ensure_ctc(sv, n)?;
        let dim = sv.frontend.dim();
        sv.frontend.compute(pcm, &mut self.mel_host[..n * dim], model.par.as_ref());
        let lang = self.prompt.unwrap_or(0);
        sv.input(&self.mel_host, n, lang, self.itn, &mut self.pos_table);
        let mel_ms = ms(t0);
        let t1 = Instant::now();
        let t = n + sensevoice::QUERIES;
        let Some(EncPlan::Ctc(plan)) = &self.plan else {
            return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
        };
        {
            let ops = self.ops.ops();
            ops.upload(plan.x, &self.pos_table[..t * dim])?;
            sv.run(ops, plan, t);
            ops.flush()?;
            ops.read(plan.best, &mut self.proj_host[..2 * t])?;
        }
        let encode_ms = ms(t1);
        let t2 = Instant::now();
        let runs = sensevoice::ctc_collapse(&self.proj_host, t, sv.blank);
        let tokens: Vec<usize> = runs.iter().map(|r| r.0).collect();
        let text = parakeet::detokenize(&sv.vocab, &tokens);
        // Frames of 60 ms after the four query rows.
        let emissions: Vec<voxasr_core::tdt::Emission> =
            runs.iter().filter(|r| r.1 >= sensevoice::QUERIES).map(|r| voxasr_core::tdt::Emission { token: r.0, frame: r.1 - sensevoice::QUERIES, duration: r.2 }).collect();
        let frame = ((sv.frontend.hop * sv.frontend.lfr_n * 1000) as i64, sv.frontend.sample_rate.max(1) as i64);
        let words = parakeet::words(&sv.vocab, &emissions, frame);
        Ok(Transcript { text, tokens, words, timings: Timings { mel_ms, encode_ms, decode_ms: ms(t2), total_ms: ms(t0) } })
    }

    /// Buffers for a Paraformer model up to `n` LFR frames.
    fn ensure_paraformer(&mut self, pf: &Paraformer, n: usize) -> Result<(), Error> {
        if let Some(p) = &self.plan {
            if p.cap_mel() >= n {
                return Ok(());
            }
        }
        if let Some(p) = self.plan.take() {
            self.ops.ops().arena_free(p.arena());
        }
        let cap = n + n / 4 + 16;
        if let SessionOps::Vk(v, _) = &mut self.ops {
            let max_bytes = cap * pf.frontend.dim().max(pf.d_model) * 4;
            v.ensure_staging(max_bytes as u64)?;
        }
        self.model.release_reserve();
        let plan = pf.plan(self.ops.ops(), cap)?;
        self.mel_host = vec![0.0f32; cap * pf.frontend.dim()];
        self.proj_host = vec![0.0f32; cap * pf.d_model];
        self.plan = Some(EncPlan::Paraformer(plan));
        Ok(())
    }

    /// Transcribe with a Paraformer model: Kaldi fbank + LFR + CMVN, SAN-M
    /// encoder + CIF alpha head on device, CIF integrate-and-fire on host,
    /// SAN-M bidirectional decoder + argmax on device.
    fn transcribe_paraformer(&mut self, pf: &Paraformer, pcm: &[f32]) -> Result<Transcript, Error> {
        let t0 = Instant::now();
        let model = self.model.clone();
        let n = pf.frontend.n_frames(pcm.len());
        if n == 0 {
            return Err(Error::Audio(String::from("audio too short")));
        }
        self.ensure_paraformer(pf, n)?;
        let dim = pf.frontend.dim();
        let d = pf.d_model;
        pf.frontend.compute(pcm, &mut self.mel_host[..n * dim], model.par.as_ref());
        pf.input(&self.mel_host, n, &mut self.pos_table);
        let mel_ms = ms(t0);

        let t1 = Instant::now();
        let Some(EncPlan::Paraformer(plan)) = &self.plan else {
            return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
        };
        let mut alphas = vec![0.0f32; n];
        {
            let ops = self.ops.ops();
            ops.upload(plan.x, &self.pos_table[..n * dim])?;
            pf.run_encoder_and_cif(ops, plan, n);
            ops.flush()?;
            ops.read(plan.enc, &mut self.proj_host[..n * d])?;
            ops.read(plan.alphas, &mut alphas)?;
        }
        let encode_ms = ms(t1);

        let t2 = Instant::now();
        let cif = pf.cif_integrate(&self.proj_host[..n * d], &alphas, n);
        let l = cif.fire_frames.len();
        if l == 0 {
            return Ok(Transcript {
                text: String::new(),
                tokens: Vec::new(),
                words: Vec::new(),
                timings: Timings { mel_ms, encode_ms, decode_ms: ms(t2), total_ms: ms(t0) },
            });
        }
        let mut best = vec![0.0f32; 2 * l];
        {
            let ops = self.ops.ops();
            ops.upload(plan.dec_x, &cif.embeds[..l * d])?;
            pf.run_decoder(ops, plan, n, l);
            ops.flush()?;
            ops.read(plan.best, &mut best)?;
        }
        let tokens: Vec<usize> = (0..l).map(|i| best[2 * i] as usize).collect();
        let text = paraformer::detokenize(&pf.vocab, &tokens, pf.blank, pf.bos, pf.eos, pf.unk);
        Ok(Transcript {
            text,
            tokens,
            words: Vec::new(),
            timings: Timings { mel_ms, encode_ms, decode_ms: ms(t2), total_ms: ms(t0) },
        })
    }

    /// Buffers for an Omnilingual CTC model up to `n_samples` PCM samples.
    fn ensure_omnilingual(&mut self, om: &Omnilingual, n_samples: usize) -> Result<(), Error> {
        if let Some(p) = &self.plan {
            if p.cap_mel() >= n_samples {
                return Ok(());
            }
        }
        if let Some(p) = self.plan.take() {
            self.ops.ops().arena_free(p.arena());
        }
        let cap = (n_samples + n_samples / 8 + 1600).max(om.total_stride() * 2);
        if let SessionOps::Vk(v, _) = &mut self.ops {
            v.ensure_staging((cap * 4) as u64)?;
        }
        self.model.release_reserve();
        let plan = om.plan(self.ops.ops(), cap)?;
        self.mel_host = vec![0.0f32; cap];
        self.proj_host = vec![0.0f32; 2 * plan.cap_frames];
        self.plan = Some(EncPlan::Omnilingual(plan));
        Ok(())
    }

    /// Transcribe with Omnilingual: per-utterance mean-variance normalization,
    /// wav2vec 2.0 feature extractor + Transformer encoder + CTC argmax on the
    /// device, greedy CTC collapse on the host.
    fn transcribe_omnilingual(&mut self, om: &Omnilingual, pcm: &[f32]) -> Result<Transcript, Error> {
        let t0 = Instant::now();
        let n_frames = om.n_frames(pcm.len());
        if n_frames == 0 {
            return Err(Error::Audio(String::from("audio too short")));
        }
        self.ensure_omnilingual(om, pcm.len())?;
        omnilingual::normalize_audio(pcm, &mut self.mel_host[..pcm.len()]);
        let mel_ms = ms(t0);
        let t1 = Instant::now();
        let Some(EncPlan::Omnilingual(plan)) = &self.plan else {
            return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
        };
        let t = {
            let ops = self.ops.ops();
            ops.upload(plan.audio, &self.mel_host[..pcm.len()])?;
            let t = om.run(ops, plan, pcm.len());
            ops.flush()?;
            ops.read(plan.best, &mut self.proj_host[..2 * t])?;
            t
        };
        let encode_ms = ms(t1);
        let t2 = Instant::now();
        let (text, tokens, words) = om.decode_best(&self.proj_host, t);
        Ok(Transcript { text, tokens, words, timings: Timings { mel_ms, encode_ms, decode_ms: ms(t2), total_ms: ms(t0) } })
    }

    /// Buffers for Dolphin up to `n_mel` mel frames.
    fn ensure_dolphin(&mut self, dol: &Dolphin, n_mel: usize) -> Result<(), Error> {
        if let Some(p) = &self.plan {
            if p.cap_mel() >= n_mel {
                return Ok(());
            }
        }
        if let Some(p) = self.plan.take() {
            self.ops.ops().arena_free(p.arena());
        }
        let cap = n_mel + n_mel / 4 + 64;
        if let SessionOps::Vk(v, _) = &mut self.ops {
            v.ensure_staging((cap * dol.mel.n_mels * 4) as u64)?;
        }
        self.model.release_reserve();
        let ops = self.ops.ops();
        let plan = dol.plan(ops, cap)?;
        if let Err(e) = dol.init_plan(ops, &plan, &mut self.pos_table) {
            ops.arena_free(plan.arena);
            return Err(e.into());
        }
        self.mel_host = vec![0.0f32; cap * dol.mel.n_mels];
        self.proj_host = vec![0.0f32; 2 * plan.cap_t];
        self.plan = Some(EncPlan::Dolphin(plan));
        Ok(())
    }

    /// Transcribe with Dolphin (E-Branchformer CTC): mel + global CMVN,
    /// encoder + CTC head argmax on the device, greedy collapse on the host.
    fn transcribe_dolphin(&mut self, dol: &Dolphin, pcm: &[f32]) -> Result<Transcript, Error> {
        let t0 = Instant::now();
        let model = self.model.clone();
        let n_mel = model.frontend().n_frames(pcm.len());
        if dolphin::out_len(n_mel) == 0 {
            return Err(Error::Audio(String::from("audio too short")));
        }
        self.ensure_dolphin(dol, n_mel)?;
        let n_mels = dol.mel.n_mels;
        model.frontend().compute(pcm, &mut self.mel_host[..n_mel * n_mels], model.par.as_ref());
        dol.apply_cmvn(&mut self.mel_host, n_mel);
        let mel_ms = ms(t0);
        let t1 = Instant::now();
        let Some(EncPlan::Dolphin(plan)) = &self.plan else {
            return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
        };
        let t = {
            let ops = self.ops.ops();
            ops.upload(plan.mel, &self.mel_host[..n_mel * n_mels])?;
            let t = dol.run(ops, plan, n_mel);
            ops.flush()?;
            ops.read(plan.best, &mut self.proj_host[..2 * t])?;
            t
        };
        let encode_ms = ms(t1);
        let t2 = Instant::now();
        let runs = sensevoice::ctc_collapse(&self.proj_host, t, dol.blank);
        let tokens: Vec<usize> = runs.iter().map(|r| r.0).collect();
        let text = parakeet::detokenize(&dol.vocab, &tokens);
        let emissions: Vec<voxasr_core::tdt::Emission> =
            runs.iter().map(|r| voxasr_core::tdt::Emission { token: r.0, frame: r.1, duration: r.2 }).collect();
        let words = parakeet::words(&dol.vocab, &emissions, dol.frame_ms());
        Ok(Transcript { text, tokens, words, timings: Timings { mel_ms, encode_ms, decode_ms: ms(t2), total_ms: ms(t0) } })
    }

    /// Configure Canary-1B-v2 prompt options (source/target language,
    /// punctuation/casing, ITN, timestamps, diarization). Other models ignore it.
    pub fn set_canary_prompt(&mut self, opts: &canary::PromptOptions) -> Result<(), Error> {
        if let Def::Canary(c) = &self.model.def {
            let p = c.build_prompt(opts).map_err(Error::Model)?;
            if p.len() != c.prompt.len() {
                return Err(Error::Model(String::from("canary prompt has an unexpected length")));
            }
            if let Some(co) = self.co.as_mut() {
                co.prompt = p.clone();
            }
            self.lang_prompt = Some(p);
        }
        Ok(())
    }

    /// Size the encoder and decoder buffers of a Canary model for `n_mel` frames.
    fn ensure_canary(&mut self, n_mel: usize) -> Result<(), Error> {
        if let Some(p) = &self.plan {
            if p.cap_mel() >= n_mel {
                return Ok(());
            }
        }
        if let Some(p) = self.plan.take() {
            self.ops.ops().arena_free(p.arena());
            self.co = None;
        }
        let cap = n_mel + n_mel / 4 + 64;
        let model = self.model.clone();
        let Def::Canary(c) = &model.def else { unreachable!() };
        let t = encoder_len(cap);
        let n_mels = c.mel.n_mels;
        if let SessionOps::Vk(v, _) = &mut self.ops {
            v.ensure_staging((cap * n_mels * 4) as u64)?;
        }
        model.release_reserve();
        let ops = self.ops.ops();
        let plan = c.encoder.plan(ops, cap)?;
        let d = c.encoder.d_model;
        self.pos_table = vec![0.0f32; (2 * t - 1) * d];
        rel_positions(t, d, &mut self.pos_table);
        let r = (|| -> Result<DecPlan, EngineError> {
            ops.write(plan.pos_in, &self.pos_table)?;
            c.plan_decoder(ops, plan.arena, t, c.prompt.len())
        })();
        let dec = match r {
            Ok(dec) => dec,
            Err(e) => {
                ops.arena_free(plan.arena);
                return Err(e.into());
            }
        };
        self.mel_host = vec![0.0f32; cap * n_mels];
        let prompt = match self.co.take() {
            Some(old) => old.prompt,
            None => self.lang_prompt.clone().unwrap_or_else(|| c.prompt.clone()),
        };
        self.co = Some(CohereState { dec, prompt, logits: Vec::new(), host: Vec::new() });
        self.plan = Some(EncPlan::Fast(plan));
        Ok(())
    }

    fn transcribe_canary(&mut self, pcm: &[f32]) -> Result<Transcript, Error> {
        let t0 = Instant::now();
        let model = self.model.clone();
        let Def::Canary(c) = &model.def else { unreachable!() };
        let n_mel = model.frontend().n_frames(pcm.len());
        if n_mel < 9 {
            return Err(Error::Audio(String::from("audio too short")));
        }
        self.ensure(n_mel)?;
        let n_mels = c.mel.n_mels;
        model.frontend().compute(pcm, &mut self.mel_host[..n_mel * n_mels], model.par.as_ref());
        let mel_ms = ms(t0);
        let t1 = Instant::now();
        let d = c.encoder.d_model;
        let t = encoder_len(n_mel);
        let cap_t = (self.pos_table.len() / d).div_ceil(2);
        let (Some(EncPlan::Fast(plan)), Some(co)) = (&self.plan, &mut self.co) else {
            return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
        };
        let ops = self.ops.ops();
        ops.upload(plan.mel, &self.mel_host[..n_mel * n_mels])?;
        let (t_out, out) = c.encoder.run(ops, plan, plan.pos_in.view((cap_t - t) * d), n_mel);
        c.queue_cross(ops, &co.dec, out, t_out);
        ops.flush()?;
        let encode_ms = ms(t1);
        let t2 = Instant::now();
        let tokens = c.greedy(ops, &co.dec, &co.prompt, t_out, &mut co.logits, &mut co.host)?;
        let text = canary::detokenize(&c.vocab, &tokens);
        let decode_ms = ms(t2);
        Ok(Transcript { text, tokens, words: Vec::new(), timings: Timings { mel_ms, encode_ms, decode_ms, total_ms: ms(t0) } })
    }

    /// Size the encoder and decoder buffers of a Cohere model for `n_mel` frames.
    fn ensure_cohere(&mut self, n_mel: usize) -> Result<(), Error> {
        if let Some(p) = &self.plan {
            if p.cap_mel() >= n_mel {
                return Ok(());
            }
        }
        if let Some(p) = self.plan.take() {
            self.ops.ops().arena_free(p.arena());
            self.co = None;
        }
        let cap = n_mel + n_mel / 4 + 64;
        let model = self.model.clone();
        let Def::Cohere(c) = &model.def else { unreachable!() };
        let t = encoder_len(cap);
        let n_mels = c.mel.n_mels;
        if let SessionOps::Vk(v, _) = &mut self.ops {
            v.ensure_staging((cap * n_mels * 4) as u64)?;
        }
        model.release_reserve();
        let ops = self.ops.ops();
        let plan = c.encoder.plan(ops, cap)?;
        let d = c.encoder.d_model;
        self.pos_table = vec![0.0f32; (2 * t - 1) * d];
        rel_positions(t, d, &mut self.pos_table);
        let r = (|| -> Result<DecPlan, EngineError> {
            ops.write(plan.pos_in, &self.pos_table)?;
            c.plan_decoder(ops, plan.arena, t, c.prompt.len())
        })();
        let dec = match r {
            Ok(dec) => dec,
            Err(e) => {
                ops.arena_free(plan.arena);
                return Err(e.into());
            }
        };
        self.mel_host = vec![0.0f32; cap * n_mels];
        let prompt = match self.co.take() {
            Some(old) => old.prompt,
            None => self.lang_prompt.clone().unwrap_or_else(|| c.prompt.clone()),
        };
        self.co = Some(CohereState { dec, prompt, logits: Vec::new(), host: Vec::new() });
        self.plan = Some(EncPlan::Fast(plan));
        Ok(())
    }

    fn transcribe_cohere(&mut self, pcm: &[f32]) -> Result<Transcript, Error> {
        let t0 = Instant::now();
        let model = self.model.clone();
        let Def::Cohere(c) = &model.def else { unreachable!() };
        let n_mel = model.frontend().n_frames(pcm.len());
        if n_mel < 9 {
            return Err(Error::Audio(String::from("audio too short")));
        }
        self.ensure(n_mel)?;
        let n_mels = c.mel.n_mels;
        model.frontend().compute(pcm, &mut self.mel_host[..n_mel * n_mels], model.par.as_ref());
        let mel_ms = ms(t0);
        let t1 = Instant::now();
        let d = c.encoder.d_model;
        let t = encoder_len(n_mel);
        let cap_t = (self.pos_table.len() / d).div_ceil(2);
        let (Some(EncPlan::Fast(plan)), Some(co)) = (&self.plan, &mut self.co) else {
            return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
        };
        let ops = self.ops.ops();
        ops.upload(plan.mel, &self.mel_host[..n_mel * n_mels])?;
        let (t_out, out) = c.encoder.run(ops, plan, plan.pos_in.view((cap_t - t) * d), n_mel);
        c.queue_cross(ops, &co.dec, out, t_out);
        ops.flush()?;
        let encode_ms = ms(t1);
        let t2 = Instant::now();
        let tokens = c.greedy(ops, &co.dec, &co.prompt, t_out, &mut co.logits, &mut co.host)?;
        let text = cohere::detokenize(&c.vocab, &tokens);
        let decode_ms = ms(t2);
        Ok(Transcript { text, tokens, words: Vec::new(), timings: Timings { mel_ms, encode_ms, decode_ms, total_ms: ms(t0) } })
    }

    fn ensure_cohere_v2(&mut self, n_mel: usize) -> Result<(), Error> {
        if let Some(p) = &self.plan {
            if p.cap_mel() >= n_mel {
                return Ok(());
            }
        }
        if let Some(p) = self.plan.take() {
            self.ops.ops().arena_free(p.arena());
        }
        let cap = n_mel + n_mel / 4 + 64;
        let model = self.model.clone();
        let Def::CohereV2(c) = &model.def else { unreachable!() };
        let n_mels = c.mel.n_mels;
        if let SessionOps::Vk(v, _) = &mut self.ops {
            v.ensure_staging((cap * n_mels * 4) as u64)?;
        }
        model.release_reserve();
        let plan = c.plan(self.ops.ops(), cap, c.prompt.len())?;
        self.mel_host = vec![0.0f32; cap * n_mels];
        self.plan = Some(EncPlan::CohereV2(Box::new(plan)));
        Ok(())
    }

    fn transcribe_cohere_v2_piece(&mut self, pcm: &[f32]) -> Result<Transcript, Error> {
        let t0 = Instant::now();
        let model = self.model.clone();
        let Def::CohereV2(c) = &model.def else { unreachable!() };
        let n_mel = model.frontend().n_frames(pcm.len());
        if n_mel < 9 {
            return Err(Error::Audio(String::from("audio too short")));
        }
        self.ensure(n_mel)?;
        let n_mels = c.mel.n_mels;
        model.frontend().compute(pcm, &mut self.mel_host[..n_mel * n_mels], model.par.as_ref());
        let mel_ms = ms(t0);
        let t1 = Instant::now();
        let Some(EncPlan::CohereV2(plan)) = &self.plan else {
            return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
        };
        let prompt = self.lang_prompt.as_deref().unwrap_or(&c.prompt);
        let save_proj = self.cpu_decode || matches!(self.ops, SessionOps::Cpu(_) | SessionOps::Hexagon(_));
        let ops = self.ops.ops();
        ops.upload(plan.mel, &self.mel_host[..n_mel * n_mels])?;
        let (t_out, out) = c.run_encoder(ops, plan, n_mel);
        c.queue_cross(ops, plan, out, t_out);
        if save_proj {
            self.proj_host.resize(t_out * c.d, 0.0);
            ops.read(plan.enc, &mut self.proj_host[..t_out * c.d])?;
        } else {
            ops.flush()?;
        }
        let encode_ms = ms(t1);
        let t2 = Instant::now();
        let mut host = Vec::new();
        let tokens = c.greedy(ops, plan, prompt, t_out, &mut host)?;
        let text = cohere::detokenize(&c.vocab, &tokens);
        let decode_ms = ms(t2);
        Ok(Transcript { text, tokens, words: Vec::new(), timings: Timings { mel_ms, encode_ms, decode_ms, total_ms: ms(t0) } })
    }

    fn transcribe_cohere_v2(&mut self, pcm: &[f32]) -> Result<Transcript, Error> {
        let model = self.model.clone();
        let Def::CohereV2(c) = &model.def else { unreachable!() };
        let chunks = c.split_chunks(pcm);
        if chunks.len() == 1 {
            return self.transcribe_cohere_v2_piece(pcm);
        }
        let t0 = Instant::now();
        let mut texts = Vec::new();
        let mut tokens = Vec::new();
        let (mut mel_ms, mut encode_ms, mut decode_ms) = (0.0, 0.0, 0.0);
        for &(a, b) in &chunks {
            if b - a < 320 {
                continue;
            }
            let r = self.transcribe_cohere_v2_piece(&pcm[a..b])?;
            mel_ms += r.timings.mel_ms;
            encode_ms += r.timings.encode_ms;
            decode_ms += r.timings.decode_ms;
            if !r.text.is_empty() {
                texts.push(r.text);
            }
            tokens.extend(r.tokens);
        }
        Ok(Transcript { text: texts.join(" "), tokens, words: Vec::new(), timings: Timings { mel_ms, encode_ms, decode_ms, total_ms: ms(t0) } })
    }

    fn ensure_moonshine(&mut self, t1: usize) -> Result<(), Error> {
        if let Some(EncPlan::Moonshine(p)) = &self.plan {
            if p.cap_t1 >= t1 {
                return Ok(());
            }
        }
        if let Some(p) = self.plan.take() {
            self.ops.ops().arena_free(p.arena());
        }
        let cap = (t1 + t1 / 4 + 64).max(13);
        let model = self.model.clone();
        let Def::Moonshine(m) = &model.def else { unreachable!() };
        if let SessionOps::Vk(v, _) = &mut self.ops {
            v.ensure_staging((cap * m.d * 4) as u64)?;
        }
        model.release_reserve();
        let plan = m.plan(self.ops.ops(), cap)?;
        self.mel_host = vec![0.0f32; cap * m.d];
        self.plan = Some(EncPlan::Moonshine(Box::new(plan)));
        Ok(())
    }

    fn transcribe_moonshine_piece(&mut self, pcm: &[f32]) -> Result<Transcript, Error> {
        let t0 = Instant::now();
        let model = self.model.clone();
        let Def::Moonshine(m) = &model.def else { unreachable!() };
        let (t1, _, t3_expect) = moonshine::frontend_lens(pcm.len());
        if t3_expect == 0 {
            return Err(Error::Audio(String::from("audio too short")));
        }
        self.ensure_moonshine(t1)?;
        m.frontend_conv1(pcm, &mut self.mel_host[..t1 * m.d], model.par.as_ref());
        let mel_ms = ms(t0);
        let t1_enc = Instant::now();
        let Some(EncPlan::Moonshine(plan)) = &self.plan else {
            return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
        };
        let ops = self.ops.ops();
        ops.upload(plan.c1, &self.mel_host[..t1 * m.d])?;
        let t3 = m.queue_encode(ops, plan, t1);
        ops.flush()?;
        let encode_ms = ms(t1_enc);
        let t2_dec = Instant::now();
        let mut host = Vec::new();
        let tokens = m.greedy(ops, plan, t3, m.max_tokens_for(pcm.len()), &mut host)?;
        let text = moonshine::detokenize(&m.vocab, &tokens);
        let decode_ms = ms(t2_dec);
        Ok(Transcript { text, tokens, words: Vec::new(), timings: Timings { mel_ms, encode_ms, decode_ms, total_ms: ms(t0) } })
    }

    fn transcribe_moonshine(&mut self, pcm: &[f32]) -> Result<Transcript, Error> {
        let model = self.model.clone();
        let Def::Moonshine(m) = &model.def else { unreachable!() };
        let max_chunk = 60 * m.sample_rate;
        if pcm.len() <= max_chunk {
            return self.transcribe_moonshine_piece(pcm);
        }
        let t0 = Instant::now();
        let mut texts = Vec::new();
        let mut tokens = Vec::new();
        let (mut mel_ms, mut encode_ms, mut decode_ms) = (0.0, 0.0, 0.0);
        for chunk in pcm.chunks(max_chunk) {
            if moonshine::frontend_lens(chunk.len()).2 == 0 {
                continue;
            }
            let r = self.transcribe_moonshine_piece(chunk)?;
            mel_ms += r.timings.mel_ms;
            encode_ms += r.timings.encode_ms;
            decode_ms += r.timings.decode_ms;
            if !r.text.is_empty() {
                texts.push(r.text);
            }
            tokens.extend(r.tokens);
        }
        Ok(Transcript { text: texts.join(" "), tokens, words: Vec::new(), timings: Timings { mel_ms, encode_ms, decode_ms, total_ms: ms(t0) } })
    }

    fn ensure_moonshine_streaming(&mut self, need_enc_win: usize, need_cross: usize, need_dec: usize) -> Result<(), Error> {
        let model = self.model.clone();
        let Def::MoonshineStreaming(m) = &model.def else { unreachable!() };
        let need_enc_win = need_enc_win.max(1);
        let need_cross = need_cross.clamp(1, m.max_pos);
        let need_dec = need_dec.clamp(1, m.max_pos);
        if let Some(EncPlan::MoonshineStreaming(p)) = &self.plan {
            if p.cap_enc_win >= need_enc_win && p.cap_cross >= need_cross && p.cap_dec >= need_dec {
                return Ok(());
            }
        }
        if let Some(p) = self.plan.take() {
            self.ops.ops().arena_free(p.arena());
        }
        let l_pad = m.cumulative_left_context() + moonshine_streaming::FRONTEND_PAD_ENC_FRAMES;
        let r_ctx = m.cumulative_right_context();
        let max_win = moonshine_streaming::OFFLINE_ENCODE_WINDOW_EMIT + l_pad + r_ctx;
        let cap_enc_win = (need_enc_win + need_enc_win / 4 + 32).min(max_win).max(need_enc_win);
        let cap_cross = (need_cross + need_cross / 4 + 32).min(m.max_pos).max(need_cross);
        let cap_dec = (need_dec + 64).min(m.max_pos).max(need_dec).max(256.min(m.max_pos));
        if let SessionOps::Vk(v, _) = &mut self.ops {
            v.ensure_staging(m.staging_bytes(cap_enc_win))?;
        }
        model.release_reserve();
        let plan = m.plan(self.ops.ops(), cap_enc_win, cap_cross, cap_dec)?;
        self.plan = Some(EncPlan::MoonshineStreaming(Box::new(plan)));
        Ok(())
    }

    fn transcribe_moonshine_streaming_piece(&mut self, pcm: &[f32]) -> Result<Transcript, Error> {
        let t0 = Instant::now();
        let model = self.model.clone();
        let Def::MoonshineStreaming(m) = &model.def else { unreachable!() };
        let t_total = moonshine_streaming::encoder_t_enc(pcm.len(), m.frame_len);
        if t_total == 0 {
            return Err(Error::Audio(String::from("audio too short")));
        }
        let l_pad = m.cumulative_left_context() + moonshine_streaming::FRONTEND_PAD_ENC_FRAMES;
        let r_ctx = m.cumulative_right_context();
        let emit = moonshine_streaming::OFFLINE_ENCODE_WINDOW_EMIT;
        let max_single = emit + l_pad + r_ctx;
        let need_win = t_total.min(max_single);
        let max_toks = m.max_tokens_for(t_total);
        self.ensure_moonshine_streaming(need_win, t_total, max_toks)?;

        let mut mel_ms = 0.0;
        let mut encode_ms = 0.0;
        let spf = m.samples_per_enc_frame();
        if t_total <= max_single {
            let tm = Instant::now();
            let t_frames = m.frontend_frames(pcm, &mut self.mel_host, model.par.as_ref());
            m.fill_pos_emb(0, t_total, &mut self.pos_table);
            mel_ms += ms(tm);

            let te = Instant::now();
            let Some(EncPlan::MoonshineStreaming(plan)) = &self.plan else {
                return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
            };
            let ops = self.ops.ops();
            ops.write(plan.pos_buf, &self.pos_table[..t_total * m.enc_d])?;
            ops.upload(plan.frames, &self.mel_host[..t_frames * m.frame_len_pad])?;
            let t_enc = m.queue_encode_window(ops, plan, t_frames);
            debug_assert_eq!(t_enc, t_total);
            m.queue_adapt_and_cross(ops, plan, 0, 0, t_enc);
            ops.flush()?;
            encode_ms += ms(te);
        } else {
            let mut emit_start = 0;
            while emit_start < t_total {
                let emit_end = (emit_start + emit).min(t_total);
                let win_start = emit_start.saturating_sub(l_pad);
                let win_end = (emit_end + r_ctx).min(t_total);
                let pcm_start = win_start * spf;
                let pcm_end = if win_end == t_total { pcm.len() } else { win_end * spf };

                let tm = Instant::now();
                let t_frames = m.frontend_frames(&pcm[pcm_start..pcm_end], &mut self.mel_host, model.par.as_ref());
                let n_emit = emit_end - emit_start;
                let rel_emit = emit_start - win_start;
                m.fill_pos_emb(emit_start, n_emit, &mut self.pos_table);
                mel_ms += ms(tm);

                let te = Instant::now();
                let Some(EncPlan::MoonshineStreaming(plan)) = &self.plan else {
                    return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
                };
                let ops = self.ops.ops();
                ops.write(plan.pos_buf, &self.pos_table[..n_emit * m.enc_d])?;
                ops.upload(plan.frames, &self.mel_host[..t_frames * m.frame_len_pad])?;
                let t_enc = m.queue_encode_window(ops, plan, t_frames);
                debug_assert_eq!(t_enc, win_end - win_start);
                m.queue_adapt_and_cross(ops, plan, rel_emit, emit_start, n_emit);
                ops.flush()?;
                encode_ms += ms(te);

                emit_start = emit_end;
            }
        }

        let td = Instant::now();
        let Some(EncPlan::MoonshineStreaming(plan)) = &self.plan else {
            return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
        };
        let ops = self.ops.ops();
        let mut host = Vec::new();
        let tokens = m.greedy(ops, plan, t_total, max_toks, &mut host)?;
        let text = moonshine_streaming::detokenize(&m.vocab, &tokens);
        let decode_ms = ms(td);
        Ok(Transcript {
            text,
            tokens,
            words: Vec::new(),
            timings: Timings { mel_ms, encode_ms, decode_ms, total_ms: ms(t0) },
        })
    }

    fn transcribe_moonshine_streaming(&mut self, pcm: &[f32]) -> Result<Transcript, Error> {
        let model = self.model.clone();
        let Def::MoonshineStreaming(m) = &model.def else { unreachable!() };
        let max_chunk = m.max_pos * m.samples_per_enc_frame();
        if pcm.len() <= max_chunk {
            return self.transcribe_moonshine_streaming_piece(pcm);
        }
        let t0 = Instant::now();
        let mut texts = Vec::new();
        let mut tokens = Vec::new();
        let (mut mel_ms, mut encode_ms, mut decode_ms) = (0.0, 0.0, 0.0);
        for chunk in pcm.chunks(max_chunk) {
            if moonshine_streaming::encoder_t_enc(chunk.len(), m.frame_len) == 0 {
                continue;
            }
            let r = self.transcribe_moonshine_streaming_piece(chunk)?;
            mel_ms += r.timings.mel_ms;
            encode_ms += r.timings.encode_ms;
            decode_ms += r.timings.decode_ms;
            if !r.text.is_empty() {
                texts.push(r.text);
            }
            tokens.extend(r.tokens);
        }
        Ok(Transcript {
            text: texts.join(" "),
            tokens,
            words: Vec::new(),
            timings: Timings { mel_ms, encode_ms, decode_ms, total_ms: ms(t0) },
        })
    }

    fn ensure_qwen3_asr(&mut self, n_mel: usize) -> Result<(), Error> {
        if let Some(p) = &self.plan {
            if p.cap_mel() >= n_mel {
                return Ok(());
            }
        }
        if let Some(p) = self.plan.take() {
            self.ops.ops().arena_free(p.arena());
        }
        let cap = (n_mel + n_mel / 4 + 64).max(100);
        let model = self.model.clone();
        let Def::Qwen3Asr(q) = &model.def else { unreachable!() };
        if let SessionOps::Vk(v, _) = &mut self.ops {
            v.ensure_staging(q.staging_bytes() as u64)?;
        }
        model.release_reserve();
        let plan = q.plan(self.ops.ops(), cap)?;
        self.plan = Some(EncPlan::Qwen3Asr(Box::new(plan)));
        Ok(())
    }

    fn transcribe_qwen3_asr(&mut self, pcm: &[f32]) -> Result<Transcript, Error> {
        let t0 = Instant::now();
        let model = self.model.clone();
        let Def::Qwen3Asr(q) = &model.def else { unreachable!() };
        if pcm.len() < q.hop_length {
            return Err(Error::Audio(String::from("audio too short")));
        }
        let mel = q.compute_mel(pcm, model.par.as_ref());
        if mel.n_len == 0 {
            return Err(Error::Audio(String::from("audio too short")));
        }
        let mel_ms = ms(t0);
        self.ensure_qwen3_asr(mel.n_len)?;
        let Some(EncPlan::Qwen3Asr(plan)) = &self.plan else {
            return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
        };
        let t1 = Instant::now();
        let ops = self.ops.ops();
        let (t_enc, audio_emb) = q.encode(ops, plan, &mel)?;
        let encode_ms = ms(t1);
        let t2 = Instant::now();
        let suffix = self.lang_prompt.as_deref().unwrap_or(&q.suffix_ids);
        let tokens = q.decode_with_suffix(ops, plan, t_enc, &audio_emb, suffix)?;
        let text = q.detokenize(&tokens);
        let decode_ms = ms(t2);
        Ok(Transcript { text, tokens, words: Vec::new(), timings: Timings { mel_ms, encode_ms, decode_ms, total_ms: ms(t0) } })
    }

    fn ensure_voxtral(&mut self, n_chunks: usize) -> Result<(), Error> {
        let model = self.model.clone();
        let Def::Voxtral(v) = &model.def else { unreachable!() };
        let cap_chunks = n_chunks.max(1).min(v.max_chunks_per_pass());
        if let Some(EncPlan::Voxtral(p)) = &self.plan {
            if p.cap_chunks >= cap_chunks {
                return Ok(());
            }
        }
        if let Some(p) = self.plan.take() {
            self.ops.ops().arena_free(p.arena());
        }
        let n_audio = cap_chunks * v.chunk_audio_tokens();
        let cap_seq = (n_audio + 1024).min(v.max_seq);
        if let SessionOps::Vk(vk, _) = &mut self.ops {
            let col1_bytes = (2 * v.max_source_positions * v.n_mels * 3 * 4) as u64;
            let rope_bytes = (cap_seq * v.dk * 4) as u64;
            vk.ensure_staging(col1_bytes.max(rope_bytes))?;
        }
        model.release_reserve();
        let plan = v.plan(self.ops.ops(), cap_chunks, cap_seq)?;
        self.plan = Some(EncPlan::Voxtral(Box::new(plan)));
        Ok(())
    }

    fn transcribe_voxtral(&mut self, pcm: &[f32]) -> Result<Transcript, Error> {
        if pcm.is_empty() {
            return Err(Error::Audio(String::from("audio is empty")));
        }
        let t0 = Instant::now();
        let model = self.model.clone();
        let Def::Voxtral(v) = &model.def else { unreachable!() };
        let chunk_samples = v.chunk_samples();
        let max_chunks = v.max_chunks_per_pass();
        let total_chunks = pcm.len().div_ceil(chunk_samples).max(1);
        let tables = whisper_mel::Tables::new();
        let default_suffix = v.suffix_tokens(None).map_err(Error::Model)?;
        let suffix: Vec<usize> = self.lang_prompt.clone().unwrap_or(default_suffix);
        let mut texts = Vec::new();
        let mut all_tokens = Vec::new();
        let mut mel_ms = 0.0;
        let mut encode_ms = 0.0;
        let mut decode_ms = 0.0;
        let mut col1_host = Vec::new();
        let mut host = Vec::new();

        let mut chunk_start = 0;
        while chunk_start < total_chunks {
            let n_chunks = (total_chunks - chunk_start).min(max_chunks);
            self.ensure_voxtral(n_chunks)?;
            let Some(EncPlan::Voxtral(plan)) = &self.plan else {
                return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
            };
            let ops = self.ops.ops();
            for ci in 0..n_chunks {
                let sample_a = (chunk_start + ci) * chunk_samples;
                let sample_b = (sample_a + chunk_samples).min(pcm.len());
                let tm = Instant::now();
                let mel = whisper_mel::log_mel(&pcm[sample_a..sample_b], &v.filters, v.n_mels, v.n_fft / 2 + 1, &tables, model.par.as_ref());
                v.conv1_input(&mel, &mut col1_host);
                mel_ms += ms(tm);
                let te = Instant::now();
                ops.upload(plan.col1, &col1_host)?;
                v.queue_encoder_chunk(ops, plan, ci);
                encode_ms += ms(te);
            }
            let te_flush = Instant::now();
            ops.flush()?;
            encode_ms += ms(te_flush);

            let td = Instant::now();
            let n_audio = n_chunks * v.chunk_audio_tokens();
            let tokens = v.greedy(ops, plan, n_audio, &suffix, &mut host)?;
            decode_ms += ms(td);
            let text = v.detokenize(&tokens);
            if !text.is_empty() {
                texts.push(text);
            }
            all_tokens.extend(tokens);
            chunk_start += n_chunks;
        }
        Ok(Transcript {
            text: texts.join(" "),
            tokens: all_tokens,
            words: Vec::new(),
            timings: Timings { mel_ms, encode_ms, decode_ms, total_ms: ms(t0) },
        })
    }

    fn transcribe_kyutai_stt(&mut self, pcm: &[f32]) -> Result<Transcript, Error> {
        if pcm.is_empty() {
            return Err(Error::Audio(String::from("audio too short")));
        }
        let t0 = Instant::now();
        let model = self.model.clone();
        let Def::KyutaiStt(k) = &model.def else { unreachable!() };
        let (pcm_24k, n_frames, n_prefix) = k.prepare_audio(pcm);
        let mel_ms = ms(t0);

        if let SessionOps::Vk(v, _) = &mut self.ops {
            let need = ((n_frames * 2 * k.mimi.dim).max(19206 * 64) * 4) as u64;
            v.ensure_staging(need)?;
        }
        model.release_reserve();

        let t1 = Instant::now();
        let codes = k.encode_mimi(self.ops.ops(), &pcm_24k, n_frames)?;
        let encode_ms = ms(t1);

        let t2 = Instant::now();
        let frame_tokens = k.decode_lm(self.ops.ops(), &codes)?;
        let out = k.decode_tokens(&frame_tokens, n_prefix);
        let decode_ms = ms(t2);

        Ok(Transcript {
            text: out.text,
            tokens: out.tokens,
            words: out.words,
            timings: Timings { mel_ms, encode_ms, decode_ms, total_ms: ms(t0) },
        })
    }

    /// Debug hook (Cohere): run the encoder on `pcm` and return each
    /// stage's output, read back after it ran: the subsampling, every
    /// conformer layer, and the projection to the decoder width.
    pub fn trace_encoder(&mut self, pcm: &[f32]) -> Result<Vec<(String, Vec<f32>)>, Error> {
        let model = self.model.clone();
        if let Def::CohereV2(c) = &model.def {
            let n_mel = model.frontend().n_frames(pcm.len());
            if n_mel < 9 {
                return Err(Error::Audio(String::from("audio too short")));
            }
            self.ensure(n_mel)?;
            let n_mels = c.mel.n_mels;
            model.frontend().compute(pcm, &mut self.mel_host[..n_mel * n_mels], model.par.as_ref());
            let Some(EncPlan::CohereV2(plan)) = &self.plan else {
                return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
            };
            let ops = self.ops.ops();
            ops.upload(plan.mel, &self.mel_host[..n_mel * n_mels])?;
            let t_out = c.subsample(ops, plan, n_mel);
            let mut out: Vec<(String, Vec<f32>)> = Vec::new();
            let mut v = vec![0.0f32; t_out * c.enc_d];
            ops.read(plan.x, &mut v)?;
            out.push((String::from("subsampling"), v));
            let mut err: Option<EngineError> = None;
            let last = c.encode_layers_each(ops, plan, t_out, &mut |ops, li, b| {
                let mut v = vec![0.0f32; t_out * c.enc_d];
                if let Err(e) = ops.read(b, &mut v) {
                    err.get_or_insert(e);
                }
                out.push((format!("layer {}", li), v));
            });
            if let Some(e) = err {
                return Err(e.into());
            }
            c.queue_cross(ops, plan, last, t_out);
            let mut v = vec![0.0f32; t_out * c.d];
            ops.read(plan.enc, &mut v)?;
            out.push((String::from("projection"), v));
            return Ok(out);
        }
        if let Def::Canary(c) = &model.def {
            let n_mel = model.frontend().n_frames(pcm.len());
            if n_mel < 9 {
                return Err(Error::Audio(String::from("audio too short")));
            }
            self.ensure(n_mel)?;
            let n_mels = c.mel.n_mels;
            model.frontend().compute(pcm, &mut self.mel_host[..n_mel * n_mels], model.par.as_ref());
            let d = c.encoder.d_model;
            let t = encoder_len(n_mel);
            let cap_t = (self.pos_table.len() / d).div_ceil(2);
            let (Some(EncPlan::Fast(plan)), Some(co)) = (&self.plan, &mut self.co) else {
                return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
            };
            let ops = self.ops.ops();
            ops.upload(plan.mel, &self.mel_host[..n_mel * n_mels])?;
            let t_out = c.encoder.subsample(ops, plan, n_mel);
            let mut out: Vec<(String, Vec<f32>)> = Vec::new();
            let mut v = vec![0.0f32; t_out * d];
            ops.read(plan.x, &mut v)?;
            out.push((String::from("subsampling"), v));
            let mut err: Option<EngineError> = None;
            let pos = Positions::Table(plan.pos_in.view((cap_t - t) * d));
            let last = c.encoder.layers_each(ops, plan, pos, t_out, &mut |ops, li, b| {
                let mut v = vec![0.0f32; t_out * d];
                if let Err(e) = ops.read(b, &mut v) {
                    err.get_or_insert(e);
                }
                out.push((format!("layer {}", li), v));
            });
            if let Some(e) = err {
                return Err(e.into());
            }
            c.queue_cross(ops, &co.dec, last, t_out);
            let mut v = vec![0.0f32; t_out * c.d];
            ops.read(if c.proj.is_some() { co.dec.enc } else { last }, &mut v)?;
            out.push((String::from("projection"), v));
            return Ok(out);
        }
        let Def::Cohere(c) = &model.def else {
            return Err(Error::Model(String::from("trace_encoder: Cohere models only")));
        };
        let n_mel = model.frontend().n_frames(pcm.len());
        if n_mel < 9 {
            return Err(Error::Audio(String::from("audio too short")));
        }
        self.ensure(n_mel)?;
        let n_mels = c.mel.n_mels;
        model.frontend().compute(pcm, &mut self.mel_host[..n_mel * n_mels], model.par.as_ref());
        let d = c.encoder.d_model;
        let t = encoder_len(n_mel);
        let cap_t = (self.pos_table.len() / d).div_ceil(2);
        let (Some(EncPlan::Fast(plan)), Some(co)) = (&self.plan, &mut self.co) else {
            return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
        };
        let ops = self.ops.ops();
        ops.upload(plan.mel, &self.mel_host[..n_mel * n_mels])?;
        let t_out = c.encoder.subsample(ops, plan, n_mel);
        let mut out: Vec<(String, Vec<f32>)> = Vec::new();
        let mut v = vec![0.0f32; t_out * d];
        ops.read(plan.x, &mut v)?;
        out.push((String::from("subsampling"), v));
        let mut err: Option<EngineError> = None;
        let pos = Positions::Table(plan.pos_in.view((cap_t - t) * d));
        let last = c.encoder.layers_each(ops, plan, pos, t_out, &mut |ops, li, b| {
            let mut v = vec![0.0f32; t_out * d];
            if let Err(e) = ops.read(b, &mut v) {
                err.get_or_insert(e);
            }
            out.push((format!("layer {}", li), v));
        });
        if let Some(e) = err {
            return Err(e.into());
        }
        c.queue_cross(ops, &co.dec, last, t_out);
        let mut v = vec![0.0f32; t_out * c.d];
        ops.read(co.dec.enc, &mut v)?;
        out.push((String::from("projection"), v));
        Ok(out)
    }

    /// Transcribe mono samples in [-1, 1] at the model's sample rate (16 kHz).
    /// A model with its own segmenter (Parakeet Ultra) cuts audio longer
    /// than its longest segment at pauses and transcribes each piece.
    pub fn transcribe(&mut self, pcm: &[f32]) -> Result<Transcript, Error> {
        if let Def::Canary(_) = self.model.def {
            return self.transcribe_canary(pcm);
        }
        if let Def::Cohere(_) = self.model.def {
            return self.transcribe_cohere(pcm);
        }
        if let Def::CohereV2(_) = self.model.def {
            return self.transcribe_cohere_v2(pcm);
        }
        if let Def::Moonshine(_) = self.model.def {
            return self.transcribe_moonshine(pcm);
        }
        if let Def::MoonshineStreaming(_) = self.model.def {
            return self.transcribe_moonshine_streaming(pcm);
        }
        if let Def::Qwen3Asr(_) = self.model.def {
            return self.transcribe_qwen3_asr(pcm);
        }
        if let Def::Voxtral(_) = self.model.def {
            return self.transcribe_voxtral(pcm);
        }
        if let Def::KyutaiStt(_) = self.model.def {
            return self.transcribe_kyutai_stt(pcm);
        }
        let model = self.model.clone();
        let cuts = self.segment_cuts(pcm)?;
        if cuts.is_empty() {
            return self.transcribe_one(pcm);
        }
        let t0 = Instant::now();
        let sr = model.sample_rate() as i64;
        let mut bounds: Vec<usize> = vec![0];
        bounds.extend_from_slice(&cuts);
        bounds.push(pcm.len());
        let mut out = Transcript { text: String::new(), tokens: Vec::new(), words: Vec::new(), timings: Timings { mel_ms: 0.0, encode_ms: 0.0, decode_ms: 0.0, total_ms: 0.0 } };
        out.timings.mel_ms = ms(t0);
        for w in bounds.windows(2) {
            let piece = &pcm[w[0]..w[1]];
            if model.frontend().n_frames(piece.len()) < 9 {
                continue;
            }
            let tr = self.transcribe_one(piece)?;
            let off = w[0] as i64 * 1000 / sr;
            if !tr.text.is_empty() {
                if !out.text.is_empty() {
                    out.text.push(' ');
                }
                out.text.push_str(&tr.text);
            }
            out.tokens.extend_from_slice(&tr.tokens);
            for mut word in tr.words {
                word.t0_ms += off;
                word.t1_ms += off;
                out.words.push(word);
            }
            out.timings.mel_ms += tr.timings.mel_ms;
            out.timings.encode_ms += tr.timings.encode_ms;
            out.timings.decode_ms += tr.timings.decode_ms;
        }
        out.timings.total_ms = ms(t0);
        Ok(out)
    }

    /// Where the model's segmenter cuts `pcm`, in samples (empty when the
    /// model has none or the audio fits in one segment).
    pub fn segment_cuts(&mut self, pcm: &[f32]) -> Result<Vec<usize>, Error> {
        let model = self.model.clone();
        let Def::Parakeet(m) = &model.def else { return Ok(Vec::new()) };
        let Some(seg) = &m.seg else { return Ok(Vec::new()) };
        let sr = model.sample_rate();
        let max = (seg.cfg.max_segment_s * sr as f64).round() as usize;
        if pcm.len() <= max {
            return Ok(Vec::new());
        }
        let frame = 8 * m.mel.hop;
        let block = ((seg.cfg.scan_block_s * sr as f64).round() as usize / frame).max(1) * frame;
        let mut probs: Vec<f32> = Vec::new();
        let mut s = 0;
        while s < pcm.len() {
            let e = (s + block).min(pcm.len());
            probs.extend_from_slice(&self.speech_probs(&pcm[s..e])?);
            s = e;
        }
        let speech = seg.cfg.speech_mask(&probs, frame as f64 / sr as f64);
        Ok(seg.cfg.cuts(&speech, frame, sr, pcm.len()))
    }

    fn transcribe_one(&mut self, pcm: &[f32]) -> Result<Transcript, Error> {
        if let Def::SenseVoice(sv) = &self.model.clone().def {
            return self.transcribe_ctc(sv, pcm);
        }
        if let Def::Paraformer(pf) = &self.model.clone().def {
            return self.transcribe_paraformer(pf, pcm);
        }
        if let Def::Omnilingual(om) = &self.model.clone().def {
            return self.transcribe_omnilingual(om, pcm);
        }
        if let Def::Dolphin(dol) = &self.model.clone().def {
            return self.transcribe_dolphin(dol, pcm);
        }
        let t0 = Instant::now();
        let model = self.model.clone();
        let m = model.asr();
        let n_mel = match m {
            Asr::Parakeet(_) => model.frontend().n_frames(pcm.len()),
            Asr::GigaAm(g) => g.frontend.n_frames(pcm.len()),
        };
        if n_mel < 9 {
            return Err(Error::Audio(String::from("audio too short")));
        }
        self.ensure(n_mel)?;
        let n_mels = m.n_mels();
        match m {
            Asr::Parakeet(_) => model.frontend().compute(pcm, &mut self.mel_host[..n_mel * n_mels], model.par.as_ref()),
            Asr::GigaAm(g) => g.frontend.compute(pcm, &mut self.mel_host[..n_mel * n_mels], model.par.as_ref()),
        }
        let mel_ms = ms(t0);

        let t1 = Instant::now();
        let t = m.out_len(n_mel);
        let jh = m.head().joint_hidden;
        let (plan, enc_proj) = match (&self.plan, self.enc_proj) {
            (Some(p), Some(e)) => (p, e),
            _ => return Err(Error::Engine(EngineError::Failed(String::from("no plan")))),
        };
        let gpu_decode = matches!(self.ops, SessionOps::Vk(..)) && !self.cpu_decode;
        if self.cpu_decode && !model.host_decoder && model.on_gpu() {
            return Err(Error::Engine(EngineError::Unsupported(String::from("CPU decoding needs a model loaded with host_decoder"))));
        }
        {
            let ops = self.ops.ops();
            let (t_out, out) = match (m, plan) {
                (Asr::Parakeet(p), EncPlan::Fast(fp)) => {
                    let d = p.encoder.d_model;
                    let cap_t = (self.pos_table.len() / d).div_ceil(2);
                    let pos = fp.pos_in.view((cap_t - t) * d);
                    ops.upload(fp.mel, &self.mel_host[..n_mel * n_mels])?;
                    let (t_out, mut out) = p.encoder.run(ops, fp, pos, n_mel);
                    if let (Some(pr), Some((hid, pout)), Some(idx)) = (&p.prompt, self.prompt_bufs, self.prompt) {
                        // The prompt kernel: [enc; one-hot] -> Linear, ReLU, Linear.
                        ops.matmul(out, &pr.up_w, Some(&pr.up_b[idx]), hid, t_out, Act::Relu, 0.0);
                        ops.matmul(hid, &pr.down_w, Some(&pr.down_b), pout, t_out, Act::None, 0.0);
                        out = pout;
                    }
                    (t_out, out)
                }
                (Asr::GigaAm(g), EncPlan::Giga(gp)) => {
                    ops.upload(gp.mel(), &self.mel_host[..n_mel * n_mels])?;
                    g.encoder.run(ops, gp, n_mel)
                }
                _ => unreachable!("plan of another model"),
            };
            let (jw, jb) = m.joint_enc();
            ops.matmul(out, jw, Some(jb), enc_proj, t_out, Act::None, 0.0);
            if !gpu_decode {
                ops.flush()?;
                ops.read(enc_proj, &mut self.proj_host[..t * jh])?;
            }
        }
        let encode_ms = ms(t1);

        let t2 = Instant::now();
        let h = m.head();
        let emissions = if gpu_decode {
            // The encoder batch is still open: the first decoder window joins
            // it, so the whole encoder plus the first step is one submit.
            match (&mut self.ops, &model.backend) {
                (SessionOps::Vk(v, Some(st)), Backend::Vk { dec: Some(dec), .. }) => {
                    let mut src = st.source(dec, v, enc_proj, t);
                    let tokens = voxasr_core::tdt::greedy(&mut src, t, h.blank, &h.durations, h.max_symbols);
                    if let Some(e) = src.error.take() {
                        return Err(e.into());
                    }
                    tokens
                }
                _ => Vec::new(),
            }
        } else {
            match self.state.as_mut() {
                Some(state) => h.decode(state, &self.proj_host[..t * jh], t, model.ks, model.par.as_ref()),
                None => return Err(Error::Engine(EngineError::Failed(String::from("no decoder state")))),
            }
        };
        let tokens: Vec<usize> = emissions.iter().map(|e| e.token).collect();
        let vocab = m.vocab();
        let text = parakeet::detokenize(vocab, &tokens);
        let words = parakeet::words(vocab, &emissions, m.frame_ms());
        let decode_ms = ms(t2);
        Ok(Transcript { text, tokens, words, timings: Timings { mel_ms, encode_ms, decode_ms, total_ms: ms(t0) } })
    }

    /// Per-op profile from the backend since the last call.
    pub fn take_profile(&mut self) -> String {
        self.ops.ops().take_profile()
    }

    /// The VAD head's speech probability per encoder frame (Parakeet files
    /// that carry one), with `pcm` as one block. The subsampler runs in
    /// windows that fit the session's plan for one segment, so a long
    /// block needs no larger buffers.
    pub fn speech_probs(&mut self, pcm: &[f32]) -> Result<Vec<f32>, Error> {
        let model = self.model.clone();
        let Def::Parakeet(m) = &model.def else {
            return Err(Error::Model(String::from("this model has no VAD head")));
        };
        let Some(seg) = &m.seg else {
            return Err(Error::Model(String::from("this model has no VAD head")));
        };
        let n_mel = model.frontend().n_frames(pcm.len());
        if n_mel < 9 {
            return Ok(vec![0.0; m.encoder.out_len(n_mel)]);
        }
        let n_mels = m.mel.n_mels;
        let mut mel = vec![0.0f32; n_mel * n_mels];
        model.frontend().compute(pcm, &mut mel, model.par.as_ref());
        let seg_mel = model.frontend().n_frames((seg.cfg.max_segment_s * model.sample_rate() as f64).round() as usize);
        self.ensure(n_mel.min(seg_mel))?;
        let Some(EncPlan::Fast(plan)) = &self.plan else {
            return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
        };
        let d = m.encoder.d_model;
        let t = m.encoder.out_len(n_mel);
        // Output frames [q0, q1) take mel frames from 8 (q0 - 1) on: one
        // frame of context, whose output is dropped (see `subsample`).
        let w = (plan.cap_mel / 8).saturating_sub(1).max(1);
        let mut x = vec![0.0f32; t * d];
        let ops = self.ops.ops();
        let mut q0 = 0;
        while q0 < t {
            let q1 = (q0 + w).min(t);
            let (start, skip) = if q0 == 0 { (0, 0) } else { (8 * (q0 - 1), 1) };
            let end = if q1 == t { n_mel } else { 8 * q1 };
            ops.upload(plan.mel, &mel[start * n_mels..end * n_mels])?;
            let tl = m.encoder.subsample(ops, plan, end - start);
            debug_assert_eq!(tl, q1 - q0 + skip);
            ops.read(plan.x.view(skip * d), &mut x[q0 * d..q1 * d])?;
            q0 = q1;
        }
        Ok(seg.head.probs(&x, t))
    }

    /// Debug hook: the encoder output projected for the joint, [T][joint_hidden]
    /// (filled when decoding on the CPU).
    pub fn last_projection(&self) -> &[f32] {
        &self.proj_host
    }

    /// The fence timeout of the last GPU submission, in ns (0 on the CPU).
    pub fn last_fence_timeout_ns(&self) -> u64 {
        match &self.ops {
            SessionOps::Vk(v, _) => v.last_timeout_ns(),
            SessionOps::Cpu(_) | SessionOps::Hexagon(_) => 0,
        }
    }

    /// Encode `pcm` and run the stateful transducer decoder only over encoder
    /// frames `[slice_start, slice_end)`, continuing from the live LSTM state
    /// when `init` is false. Returns `(emissions, frame_carry, timings)`.
    fn encode_and_decode_slice(
        &mut self,
        pcm: &[f32],
        slice_start: usize,
        slice_end: usize,
        frame_carry: usize,
        init: bool,
    ) -> Result<(Vec<voxasr_core::tdt::Emission>, usize, Timings), Error> {
        let t0 = Instant::now();
        let model = self.model.clone();
        let m = model.asr();
        let n_mel = model.frontend().n_frames(pcm.len());
        if n_mel < 9 {
            return Ok((Vec::new(), frame_carry, Timings::default()));
        }
        self.ensure(n_mel)?;
        let n_mels = m.n_mels();
        model.frontend().compute(pcm, &mut self.mel_host[..n_mel * n_mels], model.par.as_ref());
        let mel_ms = ms(t0);

        let t1 = Instant::now();
        let t = m.out_len(n_mel);
        let jh = m.head().joint_hidden;
        let (plan, enc_proj) = match (&self.plan, self.enc_proj) {
            (Some(p), Some(e)) => (p, e),
            _ => return Err(Error::Engine(EngineError::Failed(String::from("no plan")))),
        };
        let gpu_decode = matches!(self.ops, SessionOps::Vk(..)) && !self.cpu_decode;
        if self.cpu_decode && !model.host_decoder && model.on_gpu() {
            return Err(Error::Engine(EngineError::Unsupported(String::from("CPU decoding needs a model loaded with host_decoder"))));
        }
        let s0 = slice_start.min(t);
        let s1 = slice_end.min(t);
        if s0 >= s1 {
            return Ok((Vec::new(), frame_carry, Timings { mel_ms, encode_ms: 0.0, decode_ms: 0.0, total_ms: ms(t0) }));
        }
        let slice_len = s1 - s0;
        {
            let ops = self.ops.ops();
            let (t_out, out) = match (m, plan) {
                (Asr::Parakeet(p), EncPlan::Fast(fp)) => {
                    let d = p.encoder.d_model;
                    let cap_t = (self.pos_table.len() / d).div_ceil(2);
                    let pos = fp.pos_in.view((cap_t - t) * d);
                    ops.upload(fp.mel, &self.mel_host[..n_mel * n_mels])?;
                    let (t_out, mut out) = p.encoder.run(ops, fp, pos, n_mel);
                    if let (Some(pr), Some((hid, pout)), Some(idx)) = (&p.prompt, self.prompt_bufs, self.prompt) {
                        ops.matmul(out, &pr.up_w, Some(&pr.up_b[idx]), hid, t_out, Act::Relu, 0.0);
                        ops.matmul(hid, &pr.down_w, Some(&pr.down_b), pout, t_out, Act::None, 0.0);
                        out = pout;
                    }
                    (t_out, out)
                }
                _ => return Err(Error::Model(String::from("streaming slice requires a Parakeet model"))),
            };
            let (jw, jb) = m.joint_enc();
            ops.matmul(out, jw, Some(jb), enc_proj, t_out, Act::None, 0.0);
            if !gpu_decode {
                ops.flush()?;
                ops.read(enc_proj, &mut self.proj_host[..t * jh])?;
            }
        }
        let encode_ms = ms(t1);

        let t2 = Instant::now();
        let h = m.head();
        let (emissions, next_carry) = if gpu_decode {
            match (&mut self.ops, &model.backend) {
                (SessionOps::Vk(v, Some(st)), Backend::Vk { dec: Some(dec), .. }) => {
                    let mut src = st.source(dec, v, enc_proj.view(s0 * jh), slice_len);
                    let (tokens, carry) = voxasr_core::tdt::greedy_continue(
                        &mut src,
                        frame_carry,
                        slice_len,
                        h.blank,
                        &h.durations,
                        h.max_symbols,
                        init,
                    );
                    if let Some(e) = src.error.take() {
                        return Err(e.into());
                    }
                    (tokens, carry)
                }
                _ => (Vec::new(), 0),
            }
        } else {
            match self.state.as_mut() {
                Some(state) => h.decode_continue(
                    state,
                    &self.proj_host[s0 * jh..s1 * jh],
                    frame_carry,
                    slice_len,
                    init,
                    model.ks,
                    model.par.as_ref(),
                ),
                None => return Err(Error::Engine(EngineError::Failed(String::from("no decoder state")))),
            }
        };
        let decode_ms = ms(t2);
        Ok((emissions, next_carry, Timings { mel_ms, encode_ms, decode_ms, total_ms: ms(t0) }))
    }
}

/// Configuration for [`ParakeetStream`].
#[derive(Clone, Copy, Debug)]
pub struct ParakeetStreamConfig {
    /// New audio committed per streaming step, in seconds (default 2.0).
    pub chunk_secs: f32,
    /// Historical audio kept to the left of each chunk for encoder context (default 10.0).
    pub left_context_secs: f32,
    /// Lookahead audio to the right of each chunk before committing it (default 2.0).
    pub right_context_secs: f32,
}

impl Default for ParakeetStreamConfig {
    fn default() -> Self {
        Self {
            chunk_secs: 2.0,
            left_context_secs: 10.0,
            right_context_secs: 2.0,
        }
    }
}

impl ParakeetStreamConfig {
    pub fn validate(self) -> Result<Self, String> {
        if !self.chunk_secs.is_finite() || self.chunk_secs <= 0.0 {
            return Err(format!("chunk_secs must be positive (got {})", self.chunk_secs));
        }
        if !self.left_context_secs.is_finite() || self.left_context_secs < 0.0 {
            return Err(format!("left_context_secs must be non-negative (got {})", self.left_context_secs));
        }
        if !self.right_context_secs.is_finite() || self.right_context_secs < 0.0 {
            return Err(format!("right_context_secs must be non-negative (got {})", self.right_context_secs));
        }
        Ok(self)
    }
}

/// Incremental streaming transcriber for Parakeet TDT and Nemotron RNNT models.
///
/// Feeds 16 kHz mono audio chunks through a rolling `[left_context + chunk +
/// right_context]` encoder window while keeping the transducer prediction
/// network's LSTM state alive across chunks (on both CPU and Vulkan).
pub struct ParakeetStream {
    session: Session,
    chunk_samples: usize,
    left_context_samples: usize,
    right_context_samples: usize,
    samples_per_frame: usize,
    /// Rolling PCM buffer: `[left_context .. pending_chunk .. right_context]`.
    buf: Vec<f32>,
    /// Index in `buf` where the next unemitted chunk begins.
    emit_pos: usize,
    /// Cumulative encoder frames emitted so far (for word timestamps).
    emitted_frames: usize,
    /// TDT duration carry-over into the next chunk.
    frame_carry: usize,
    /// Whether the transducer predictor has been initialized for this utterance.
    initialized: bool,
    emissions: Vec<voxasr_core::tdt::Emission>,
    timings: Timings,
}

impl ParakeetStream {
    fn new(session: Session, cfg: ParakeetStreamConfig) -> Self {
        let sr = session.model.sample_rate() as f32;
        let samples_per_frame = match &session.model.def {
            Def::Parakeet(p) => 8 * p.mel.hop,
            _ => 1280,
        };
        let snap = |secs: f32| -> usize {
            let raw = (secs * sr).round() as usize;
            (raw / samples_per_frame) * samples_per_frame
        };
        let chunk_samples = snap(cfg.chunk_secs).max(samples_per_frame);
        let left_context_samples = snap(cfg.left_context_secs);
        let right_context_samples = snap(cfg.right_context_secs);
        Self {
            session,
            chunk_samples,
            left_context_samples,
            right_context_samples,
            samples_per_frame,
            buf: Vec::new(),
            emit_pos: 0,
            emitted_frames: 0,
            frame_carry: 0,
            initialized: false,
            emissions: Vec::new(),
            timings: Timings::default(),
        }
    }

    pub fn set_language(&mut self, language: Option<&str>) -> Result<(), Error> {
        self.session.set_language(language)
    }

    /// Reset stream state for a new utterance without reallocating the session.
    pub fn reset(&mut self) {
        self.buf.clear();
        self.emit_pos = 0;
        self.emitted_frames = 0;
        self.frame_carry = 0;
        self.initialized = false;
        self.emissions.clear();
        self.timings = Timings::default();
    }

    /// Feed new 16 kHz mono audio samples. Returns `Ok(Some(cumulative_text))`
    /// whenever one or more chunks were committed, or `Ok(None)` if still
    /// buffering toward the next chunk.
    pub fn feed(&mut self, pcm: &[f32]) -> Result<Option<String>, Error> {
        if pcm.is_empty() {
            return Ok(None);
        }
        self.buf.extend_from_slice(pcm);
        let mut emitted_any = false;
        while self.buf.len().saturating_sub(self.emit_pos) >= self.chunk_samples + self.right_context_samples {
            let window_end = (self.emit_pos + self.chunk_samples + self.right_context_samples).min(self.buf.len());
            let slice_start = self.emit_pos / self.samples_per_frame;
            let slice_end = (self.emit_pos + self.chunk_samples) / self.samples_per_frame;
            let (mut step_em, carry, t) = self.session.encode_and_decode_slice(
                &self.buf[..window_end],
                slice_start,
                slice_end,
                self.frame_carry,
                !self.initialized,
            )?;
            self.initialized = true;
            self.frame_carry = carry;
            for e in &mut step_em {
                e.frame += self.emitted_frames;
            }
            self.emissions.extend(step_em);
            self.emitted_frames += slice_end - slice_start;
            self.timings.mel_ms += t.mel_ms;
            self.timings.encode_ms += t.encode_ms;
            self.timings.decode_ms += t.decode_ms;
            self.timings.total_ms += t.total_ms;

            self.emit_pos += self.chunk_samples;
            if self.emit_pos > self.left_context_samples {
                let drop_n = self.emit_pos - self.left_context_samples;
                self.buf.drain(..drop_n);
                self.emit_pos -= drop_n;
            }
            emitted_any = true;
        }
        if emitted_any {
            Ok(Some(self.current_text()))
        } else {
            Ok(None)
        }
    }

    /// Current cumulative transcript text.
    pub fn current_text(&self) -> String {
        let tokens: Vec<usize> = self.emissions.iter().map(|e| e.token).collect();
        parakeet::detokenize(self.session.model.asr().vocab(), &tokens)
    }

    /// Flush all remaining buffered audio, finalize the transcript, and reset
    /// the stream for the next utterance.
    pub fn flush(&mut self) -> Result<Transcript, Error> {
        if self.buf.len() > self.emit_pos {
            let n_mel = self.session.model.frontend().n_frames(self.buf.len());
            if n_mel >= 9 {
                let total_frames = self.session.model.asr().out_len(n_mel);
                let slice_start = (self.emit_pos / self.samples_per_frame).min(total_frames);
                if slice_start < total_frames {
                    let (mut step_em, carry, t) = self.session.encode_and_decode_slice(
                        &self.buf,
                        slice_start,
                        total_frames,
                        self.frame_carry,
                        !self.initialized,
                    )?;
                    self.initialized = true;
                    self.frame_carry = carry;
                    for e in &mut step_em {
                        e.frame += self.emitted_frames;
                    }
                    self.emissions.extend(step_em);
                    self.emitted_frames += total_frames - slice_start;
                    self.timings.mel_ms += t.mel_ms;
                    self.timings.encode_ms += t.encode_ms;
                    self.timings.decode_ms += t.decode_ms;
                    self.timings.total_ms += t.total_ms;
                }
            }
        }
        let tokens: Vec<usize> = self.emissions.iter().map(|e| e.token).collect();
        let m = self.session.model.asr();
        let vocab = m.vocab();
        let text = parakeet::detokenize(vocab, &tokens);
        let words = parakeet::words(vocab, &self.emissions, m.frame_ms());
        let timings = self.timings;
        self.reset();
        Ok(Transcript { text, tokens, words, timings })
    }
}

/// Configuration for [`MoonshineStream`].
#[derive(Clone, Copy, Debug)]
pub struct MoonshineStreamConfig {
    /// Minimum audio-time interval (in ms) between incremental autoregressive
    /// partial decodes while streaming (default 240 ms, matching the encoder's
    /// lookahead cadence). Set to 0 to decode on every newly emitted frame.
    pub min_decode_interval_ms: u32,
    /// Number of consecutive partial decodes a leading token prefix must agree
    /// across before being marked committed (default 3; 1 commits immediately).
    pub stable_prefix_agreement: usize,
}

impl Default for MoonshineStreamConfig {
    fn default() -> Self {
        Self {
            min_decode_interval_ms: 240,
            stable_prefix_agreement: 3,
        }
    }
}

impl MoonshineStreamConfig {
    pub fn validate(self) -> Result<Self, String> {
        if self.stable_prefix_agreement == 0 {
            return Err(String::from("stable_prefix_agreement must be >= 1"));
        }
        Ok(self)
    }
}

/// Live streaming update produced by [`MoonshineStream::feed`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoonshineStreamUpdate {
    /// Full current transcript hypothesis (`committed_text` + tentative tail).
    pub text: String,
    /// Stable leading prefix whose token IDs agreed across the stability window.
    pub committed_text: String,
    /// Tentative trailing suffix after `committed_text` that may still revise.
    pub partial_text: String,
    /// Number of committed leading tokens.
    pub committed_tokens: usize,
    /// Total encoder frames emitted into the cross-attention KV cache so far.
    pub emitted_frames: usize,
}

/// True stateful incremental streaming transcriber for Moonshine Streaming
/// (`general.architecture = moonshine_streaming`) on CPU or Vulkan.
///
/// Retains the causal conv left-context tails (`conv1`, `conv2`), per-layer
/// sliding-window KV caches and bounded lookahead buffers, and the decoder's
/// persistent cross-attention KV cache on-device across `feed()` calls. Each
/// incoming PCM chunk is encoded exactly once without re-encoding prior audio.
pub struct MoonshineStream {
    session: Session,
    cfg: MoonshineStreamConfig,
    spf: usize,
    cap_chunk: usize,
    min_decode_frames: usize,
    /// Unaligned PCM remainder (< `spf` = 320 samples = 20 ms).
    pcm_tail: Vec<f32>,
    /// Total conv2 encoder frames fed into layer 0 so far (capped at `max_pos`).
    frames_fed: usize,
    /// Total encoder frames committed into `plan.cross[li][0..t_emitted]`.
    t_emitted: usize,
    /// `t_emitted` at the last autoregressive decode.
    last_decoded_t: usize,
    /// True once `frames_fed` reached `max_pos` (adapter position table limit).
    input_capped: bool,
    /// Whether the device encoder state needs zeroing before the next feed.
    dirty_state: bool,
    /// Most recent decoded token sequence.
    last_tokens: Vec<usize>,
    /// Sliding window of recent decoded token sequences for stable-prefix detection.
    token_history: VecDeque<Vec<usize>>,
    /// Leading token prefix length that agreed across the stability window.
    committed_tokens: usize,
    timings: Timings,
    dec_host: Vec<f32>,
}

impl MoonshineStream {
    fn new(session: Session, cfg: MoonshineStreamConfig) -> Self {
        let Def::MoonshineStreaming(m) = &session.model.def else {
            unreachable!("MoonshineStream requires a moonshine_streaming model");
        };
        let spf = m.samples_per_enc_frame();
        let cap_chunk = moonshine_streaming::STREAM_ENCODE_CHUNK;
        let sr = m.sample_rate.max(1) as u64;
        let min_decode_frames = if cfg.min_decode_interval_ms == 0 {
            1
        } else {
            let num = (cfg.min_decode_interval_ms as u64) * sr;
            let den = 1000u64 * (spf.max(1) as u64);
            num.div_ceil(den).max(1) as usize
        };
        Self {
            session,
            cfg,
            spf,
            cap_chunk,
            min_decode_frames,
            pcm_tail: Vec::new(),
            frames_fed: 0,
            t_emitted: 0,
            last_decoded_t: 0,
            input_capped: false,
            dirty_state: false,
            last_tokens: Vec::new(),
            token_history: VecDeque::new(),
            committed_tokens: 0,
            timings: Timings::default(),
            dec_host: Vec::new(),
        }
    }

    /// Reset stream state for a new utterance without reallocating the session plan.
    pub fn reset(&mut self) {
        self.pcm_tail.clear();
        self.frames_fed = 0;
        self.t_emitted = 0;
        self.last_decoded_t = 0;
        self.input_capped = false;
        self.dirty_state = true;
        self.last_tokens.clear();
        self.token_history.clear();
        self.committed_tokens = 0;
        self.timings = Timings::default();
    }

    /// Number of encoder frames committed to the cross-attention KV cache so far.
    pub fn emitted_frames(&self) -> usize {
        self.t_emitted
    }

    /// Whether the stream reached the model's absolute encoder frame limit (`max_pos`).
    pub fn is_truncated(&self) -> bool {
        self.input_capped
    }

    /// Current full hypothesis text (committed prefix + tentative tail).
    pub fn current_text(&self) -> String {
        let Def::MoonshineStreaming(m) = &self.session.model.def else { unreachable!() };
        moonshine_streaming::detokenize(&m.vocab, &self.last_tokens)
    }

    /// Current stable committed prefix text.
    pub fn committed_text(&self) -> String {
        let Def::MoonshineStreaming(m) = &self.session.model.def else { unreachable!() };
        let n = self.committed_tokens.min(self.last_tokens.len());
        moonshine_streaming::detokenize(&m.vocab, &self.last_tokens[..n])
    }

    /// Ensure the stateful [`moonshine_streaming::StreamPlan`] holds at least
    /// `need_cross` cross-KV frames and `need_dec` decoder steps, preserving all
    /// live conv tails, per-layer KV/lookahead buffers, and projected cross-KV
    /// frames if the arena must grow.
    fn ensure_plan(&mut self, need_cross: usize, need_dec: usize) -> Result<(), Error> {
        let model = self.session.model.clone();
        let Def::MoonshineStreaming(m) = &model.def else { unreachable!() };
        let need_cross = need_cross.clamp(1, m.max_pos);
        let need_dec = need_dec.clamp(1, m.max_pos);

        if let Some(EncPlan::MoonshineStreamingStream(p)) = &mut self.session.plan {
            if p.cap_chunk >= self.cap_chunk && p.cap_cross >= need_cross && p.cap_dec >= need_dec {
                if self.dirty_state {
                    m.reset_stream_state(self.session.ops.ops(), p)?;
                    self.dirty_state = false;
                }
                return Ok(());
            }
        }

        // Preserve live streaming encoder + cross-KV state before reallocating.
        struct SavedLayer {
            kv_len: usize,
            kv: Vec<f32>,
            pend_len: usize,
            pend: Option<Vec<f32>>,
        }
        let mut saved_conv1: Option<Vec<f32>> = None;
        let mut saved_conv2: Option<Vec<f32>> = None;
        let mut saved_layers: Vec<SavedLayer> = Vec::new();
        let mut saved_cross: Vec<Vec<f32>> = Vec::new();
        let (old_cross_cap, old_dec_cap) = if let Some(EncPlan::MoonshineStreamingStream(p)) = &self.session.plan {
            if !self.dirty_state && (self.frames_fed > 0 || self.t_emitted > 0) {
                let ops = self.session.ops.ops();
                let mut c1 = vec![0.0f32; 4 * m.enc_d_pad];
                ops.read(p.conv1_hist, &mut c1)?;
                saved_conv1 = Some(c1);
                let mut c2 = vec![0.0f32; 4 * m.conv2_c_in_pad];
                ops.read(p.conv2_hist, &mut c2)?;
                saved_conv2 = Some(c2);

                saved_layers.reserve(p.layers.len());
                for st in &p.layers {
                    let mut kv = vec![0.0f32; st.kv_len * 3 * m.enc_attn_d];
                    if !kv.is_empty() {
                        ops.read(st.kv_buf, &mut kv)?;
                    }
                    let pend = if st.pending_len > 0 {
                        if let Some(pb) = st.pend_x {
                            let mut v = vec![0.0f32; st.pending_len * m.enc_d];
                            ops.read(pb, &mut v)?;
                            Some(v)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    saved_layers.push(SavedLayer { kv_len: st.kv_len, kv, pend_len: st.pending_len, pend });
                }

                let cross_floats = self.t_emitted * 2 * m.dec_d;
                if cross_floats > 0 {
                    saved_cross.reserve(p.cross.len());
                    for &buf in &p.cross {
                        let mut v = vec![0.0f32; cross_floats];
                        ops.read(buf, &mut v)?;
                        saved_cross.push(v);
                    }
                }
            }
            (p.cap_cross, p.cap_dec)
        } else {
            (0, 0)
        };

        if let Some(p) = self.session.plan.take() {
            self.session.ops.ops().arena_free(p.arena());
        }

        let init_cross = 1024usize.min(m.max_pos);
        let init_dec = 512usize.min(m.max_pos);
        let cap_cross = (old_cross_cap * 2).max(need_cross).max(init_cross).min(m.max_pos);
        let cap_dec = (old_dec_cap * 2).max(need_dec).max(init_dec).min(m.max_pos);

        if let SessionOps::Vk(v, _) = &mut self.session.ops {
            v.ensure_staging(m.stream_staging_bytes(self.cap_chunk))?;
        }
        model.release_reserve();
        let mut plan = m.stream_plan(self.session.ops.ops(), self.cap_chunk, cap_cross, cap_dec)?;
        if let (Some(c1), Some(c2)) = (saved_conv1, saved_conv2) {
            let ops = self.session.ops.ops();
            ops.write(plan.conv1_hist, &c1)?;
            ops.write(plan.conv2_hist, &c2)?;
            for (st, saved) in plan.layers.iter_mut().zip(saved_layers) {
                if !saved.kv.is_empty() {
                    ops.write(st.kv_buf, &saved.kv)?;
                }
                st.kv_len = saved.kv_len;
                if let (Some(pb), Some(pv)) = (st.pend_x, saved.pend) {
                    ops.write(pb, &pv)?;
                }
                st.pending_len = saved.pend_len;
            }
            for (buf, data) in plan.cross.iter().zip(saved_cross.iter()) {
                ops.write(*buf, data)?;
            }
        }
        self.dirty_state = false;
        self.session.plan = Some(EncPlan::MoonshineStreamingStream(Box::new(plan)));
        Ok(())
    }

    /// Run one incremental encoder step on `pcm_slice` (empty when flushing
    /// lookahead only) with optional `flush = true` to drain all lookahead tails.
    fn run_encoder_step(&mut self, pcm_slice: &[f32], flush: bool) -> Result<usize, Error> {
        let model = self.session.model.clone();
        let Def::MoonshineStreaming(m) = &model.def else { unreachable!() };
        let n_conv2_in = if pcm_slice.is_empty() {
            0
        } else {
            moonshine_streaming::encoder_t_enc(pcm_slice.len(), m.frame_len)
        };
        if n_conv2_in == 0 && !flush {
            return Ok(0);
        }

        // First ensure the plan exists (and is sized for the worst-case output frames).
        let need_cross = (self.t_emitted + n_conv2_in + m.cumulative_right_context()).min(m.max_pos).max(1);
        let need_dec = m.max_tokens_for(need_cross);
        self.ensure_plan(need_cross, need_dec)?;

        let expected_emit = {
            let Some(EncPlan::MoonshineStreamingStream(plan)) = &self.session.plan else {
                return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
            };
            m.predict_stream_emit(plan, n_conv2_in, flush)
                .min(m.max_pos.saturating_sub(self.t_emitted))
        };

        let tm = Instant::now();
        let t_frames = if pcm_slice.is_empty() {
            0
        } else {
            m.frontend_frames(pcm_slice, &mut self.session.mel_host, model.par.as_ref())
        };
        if expected_emit > 0 {
            m.fill_pos_emb(self.t_emitted, expected_emit, &mut self.session.pos_table);
        }
        self.timings.mel_ms += ms(tm);

        let te = Instant::now();
        let Some(EncPlan::MoonshineStreamingStream(plan)) = &mut self.session.plan else {
            return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
        };
        let ops = self.session.ops.ops();
        if expected_emit > 0 {
            ops.write(plan.pos_buf, &self.session.pos_table[..expected_emit * m.enc_d])?;
        }
        if t_frames > 0 {
            ops.upload(plan.frames, &self.session.mel_host[..t_frames * m.frame_len_pad])?;
        }
        let n_emit = m.queue_stream_step(ops, plan, t_frames, self.t_emitted, flush)?;
        debug_assert_eq!(n_emit, expected_emit);
        ops.flush()?;
        self.timings.encode_ms += ms(te);

        self.frames_fed += n_conv2_in;
        self.t_emitted += n_emit;
        Ok(n_emit)
    }

    fn run_decode(&mut self) -> Result<(), Error> {
        let model = self.session.model.clone();
        let Def::MoonshineStreaming(m) = &model.def else { unreachable!() };
        let t_enc = self.t_emitted;
        if t_enc == 0 {
            return Ok(());
        }
        let max_toks = m.max_tokens_for(t_enc);
        self.ensure_plan(t_enc, max_toks)?;

        let td = Instant::now();
        let Some(EncPlan::MoonshineStreamingStream(plan)) = &self.session.plan else {
            return Err(Error::Engine(EngineError::Failed(String::from("no plan"))));
        };
        let ops = self.session.ops.ops();
        let tokens = m.greedy_stream(ops, plan, t_enc, max_toks, &mut self.dec_host)?;
        self.timings.decode_ms += ms(td);
        self.last_tokens = tokens;
        self.last_decoded_t = t_enc;
        Ok(())
    }

    fn update_stable_prefix(&mut self) {
        let agree = self.cfg.stable_prefix_agreement;
        let prefix = if agree <= 1 {
            self.last_tokens.len()
        } else {
            self.token_history.push_back(self.last_tokens.clone());
            while self.token_history.len() > agree {
                self.token_history.pop_front();
            }
            if self.token_history.len() < agree {
                0
            } else {
                let first = &self.token_history[0];
                let mut p = first.len();
                for seq in self.token_history.iter().skip(1) {
                    p = p.min(moonshine_streaming::longest_common_prefix(first, seq));
                }
                p
            }
        };
        self.committed_tokens = prefix;
    }

    fn build_update(&self) -> MoonshineStreamUpdate {
        let Def::MoonshineStreaming(m) = &self.session.model.def else { unreachable!() };
        let committed_n = self.committed_tokens.min(self.last_tokens.len());
        let text = moonshine_streaming::detokenize(&m.vocab, &self.last_tokens);
        let committed_text = moonshine_streaming::detokenize(&m.vocab, &self.last_tokens[..committed_n]);
        let partial_text = if committed_text.is_empty() {
            text.clone()
        } else if let Some(rest) = text.strip_prefix(&committed_text) {
            rest.trim_start().to_string()
        } else {
            moonshine_streaming::detokenize(&m.vocab, &self.last_tokens[committed_n..])
        };
        MoonshineStreamUpdate {
            text,
            committed_text,
            partial_text,
            committed_tokens: committed_n,
            emitted_frames: self.t_emitted,
        }
    }

    /// Feed new 16 kHz mono audio samples. Incrementally encodes newly arrived
    /// frames through the stateful conv + sliding-window encoder and updates
    /// cross-attention KV on-device. Returns `Ok(Some(update))` whenever an
    /// incremental partial decode ran, or `Ok(None)` while buffering/throttled.
    pub fn feed(&mut self, pcm: &[f32]) -> Result<Option<MoonshineStreamUpdate>, Error> {
        if pcm.is_empty() || self.input_capped {
            return Ok(None);
        }
        let t0 = Instant::now();
        let max_pos = match &self.session.model.def {
            Def::MoonshineStreaming(m) => m.max_pos,
            _ => unreachable!(),
        };

        self.pcm_tail.extend_from_slice(pcm);
        let spf = self.spf;
        let max_step_samples = self.cap_chunk * spf;
        let mut consumed = 0usize;
        while self.pcm_tail.len() - consumed >= spf && !self.input_capped {
            let rem_frames = max_pos.saturating_sub(self.frames_fed);
            if rem_frames == 0 {
                self.input_capped = true;
                break;
            }
            let avail_frames = (self.pcm_tail.len() - consumed) / spf;
            let step_frames = avail_frames.min(self.cap_chunk).min(rem_frames);
            let step_samples = (step_frames * spf).min(max_step_samples);
            let chunk = self.pcm_tail[consumed..consumed + step_samples].to_vec();
            self.run_encoder_step(&chunk, false)?;
            consumed += step_samples;
            if self.frames_fed >= max_pos {
                self.input_capped = true;
                break;
            }
        }
        if self.input_capped {
            self.pcm_tail.clear();
        } else if consumed > 0 {
            self.pcm_tail.drain(..consumed);
        }

        let mut decoded = false;
        if self.t_emitted > self.last_decoded_t && self.t_emitted - self.last_decoded_t >= self.min_decode_frames {
            self.run_decode()?;
            self.update_stable_prefix();
            decoded = true;
        }
        self.timings.total_ms += ms(t0);
        if decoded {
            Ok(Some(self.build_update()))
        } else {
            Ok(None)
        }
    }

    /// Flush any remaining partial PCM frame and the encoder's bounded lookahead
    /// pipeline, run the final autoregressive decode if frames advanced, reset
    /// the stream for reuse, and return the final [`Transcript`].
    pub fn finish(&mut self) -> Result<Transcript, Error> {
        let t0 = Instant::now();
        let max_pos = match &self.session.model.def {
            Def::MoonshineStreaming(m) => m.max_pos,
            _ => unreachable!(),
        };

        let tail = if self.input_capped || self.frames_fed >= max_pos {
            Vec::new()
        } else {
            std::mem::take(&mut self.pcm_tail)
        };
        if !tail.is_empty() || self.frames_fed > self.t_emitted {
            self.run_encoder_step(&tail, true)?;
        }

        if self.t_emitted > 0 && (self.t_emitted > self.last_decoded_t || self.last_tokens.is_empty()) {
            self.run_decode()?;
        }
        self.timings.total_ms += ms(t0);

        let tokens = self.last_tokens.clone();
        let text = self.current_text();
        let timings = self.timings;
        self.reset();
        Ok(Transcript { text, tokens, words: Vec::new(), timings })
    }

    /// Alias for [`Self::finish`], mirroring [`ParakeetStream::flush`].
    pub fn flush(&mut self) -> Result<Transcript, Error> {
        self.finish()
    }
}

/// Speaker embeddings from an ECAPA-TDNN model (`Model::embedder`), on the
/// CPU. Like a session: owns its scratch buffers, `&mut` per call, and as
/// many as wanted can share one model.
pub struct Embedder {
    ops: CpuOps,
    model: Arc<Model>,
    scratch: ecapa::Scratch,
    /// L2-normalise each embedding (default). Off, an embedding is the
    /// model's raw output, as SpeechBrain's `encode_batch` and the ONNX
    /// export give it (norms of a few hundred); cosine similarity is the
    /// same either way, a running mean of raw vectors is not.
    pub normalize: bool,
}

impl Embedder {
    fn def(&self) -> &Ecapa {
        match &self.model.def {
            Def::Ecapa(e) => e,
            _ => unreachable!("an embedder on another kind of model"),
        }
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    /// Values per embedding.
    pub fn dim(&self) -> usize {
        self.def().cfg.embedding_dim
    }

    pub fn sample_rate(&self) -> usize {
        self.def().cfg.sample_rate
    }

    /// The shortest clip `embed` takes, in samples.
    pub fn min_samples(&self) -> usize {
        self.def().cfg.min_samples().max(1)
    }

    /// The embedding of mono samples in [-1, 1] at `sample_rate()` (16 kHz),
    /// computed over the whole clip.
    pub fn embed(&mut self, pcm: &[f32]) -> Result<Vec<f32>, Error> {
        let model = self.model.clone();
        let Def::Ecapa(def) = &model.def else {
            return Err(Error::Model(String::from("not a speaker-embedding model")));
        };
        let mut e = ecapa::embed(def, &mut self.ops, pcm, &mut self.scratch).map_err(Error::Audio)?;
        if self.normalize {
            let mut n = 0.0f64;
            for v in &e {
                n += (*v as f64) * (*v as f64);
            }
            let inv = if n > 0.0 { (1.0 / n.sqrt()) as f32 } else { 0.0 };
            for v in e.iter_mut() {
                *v *= inv;
            }
        }
        Ok(e)
    }

    /// One embedding per sample range `[start, end)` of `pcm`, each computed
    /// as `embed` would on that range alone.
    pub fn embed_ranges(&mut self, pcm: &[f32], ranges: &[(usize, usize)]) -> Result<Vec<Vec<f32>>, Error> {
        let mut out = Vec::with_capacity(ranges.len());
        for &(a, b) in ranges {
            if a >= b || b > pcm.len() {
                return Err(Error::Audio(format!("range {}..{} outside 0..{}", a, b, pcm.len())));
            }
            out.push(self.embed(&pcm[a..b])?);
        }
        Ok(out)
    }

    /// Per-op profile since the last call (`VOXASR_PROFILE=1`).
    pub fn take_profile(&mut self) -> String {
        use voxasr_core::ops::Ops;
        self.ops.take_profile()
    }
}

/// Multilingual punctuation restoration and true-casing session
/// (`Model::punctuator`). Runs on CPU SIMD or Vulkan depending on how the
/// parent [`Model`] was loaded.
pub struct Punctuator {
    ops: SessionOps,
    model: Arc<Model>,
}

impl Punctuator {
    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    pub fn restore(&mut self, text: &str) -> Result<String, Error> {
        let model = self.model.clone();
        let Def::XlmrPunct(def) = &model.def else {
            return Err(Error::Model(String::from("not a punctuation model")));
        };
        let ops: &mut dyn Ops = match &mut self.ops {
            SessionOps::Cpu(c) => c,
            SessionOps::Hexagon(h) => h,
            SessionOps::Vk(v, _) => v,
        };
        def.restore(ops, text).map_err(Error::Engine)
    }
}

#[cfg(test)]
mod streaming_tests {
    use super::*;

    #[test]
    fn stream_config_validation() {
        assert!(ParakeetStreamConfig::default().validate().is_ok());
        assert!(ParakeetStreamConfig { chunk_secs: 0.0, ..Default::default() }.validate().is_err());
        assert!(ParakeetStreamConfig { left_context_secs: -1.0, ..Default::default() }.validate().is_err());
        assert!(ParakeetStreamConfig { right_context_secs: f32::NAN, ..Default::default() }.validate().is_err());
    }

    #[test]
    fn live_parakeet_stream_emits_partials_and_final() {
        let (Ok(model_path), Ok(wav_path)) = (
            std::env::var("VOXASR_TEST_STREAM_MODEL"),
            std::env::var("VOXASR_TEST_WAV"),
        ) else {
            return;
        };
        let rt = Runtime::new(RuntimeOptions::default()).unwrap();
        let model = rt.load(&model_path, &crate::device::Choice::Auto).unwrap();
        let pcm = voxasr_core::wav::parse(&std::fs::read(&wav_path).unwrap()).unwrap();
        let mut batch = model.session().unwrap();
        let batch_tr = batch.transcribe(&pcm).unwrap();

        let mut stream = model
            .parakeet_stream(ParakeetStreamConfig {
                chunk_secs: 1.5,
                left_context_secs: 6.0,
                right_context_secs: 1.0,
            })
            .unwrap();
        let mut partials = Vec::new();
        for chunk in pcm.chunks(4000) {
            if let Some(p) = stream.feed(chunk).unwrap() {
                partials.push(p);
            }
        }
        let final_tr = stream.flush().unwrap();
        eprintln!(
            "stream (gpu={}): {} partials, batch={:?}, stream={:?}",
            model.on_gpu(),
            partials.len(),
            batch_tr.text,
            final_tr.text
        );
        assert!(!partials.is_empty(), "expected streaming partials");
        assert!(!final_tr.text.trim().is_empty(), "expected non-empty final transcript");
    }

    #[test]
    fn punctuator_cpu_and_vulkan() {
        let Ok(path) = std::env::var("VOXASR_TEST_XLMR_PUNCT_GGUF") else {
            return;
        };
        let rt = Runtime::new(RuntimeOptions::default()).unwrap();
        let input = "hello dana can you send me the release notes by friday i want to read them before the meeting on monday";
        let expected = "Hello, Dana, can you send me the release notes by Friday? I want to read them before the meeting on Monday.";

        for choice in [crate::device::Choice::Cpu, crate::device::Choice::Auto] {
            let t0 = Instant::now();
            let model = rt.load(&path, &choice).unwrap();
            let load_ms = ms(t0);
            let mut p = model.punctuator().unwrap();
            let t1 = Instant::now();
            let got = p.restore(input).unwrap();
            let run_ms = ms(t1);
            eprintln!("xlmr_punct on {}: load {:.1} ms, restore {:.1} ms -> {}", model.device, load_ms, run_ms, got);
            assert_eq!(got, expected);
        }
    }
}
