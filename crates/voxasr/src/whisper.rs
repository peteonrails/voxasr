//! Whisper on the engine: loading a legacy ggml `.bin` (whisper.cpp's
//! format) and [`WhisperSession`], which runs whisper.cpp's `whisper_full`
//! decoding (`voxasr_core::whisper_decode`) over the model on the CPU or a
//! Vulkan GPU.
//!
//! A session is whisper.cpp's `whisper_state`: its buffers, and what
//! carries over between calls (decoder 0's random generator, the last audio
//! context, the language). Create one per stream and reuse it, as voxtype
//! reuses its whisper-rs state.

use crate::runtime::{ms, Backend, Def, Error, Model, ModelInfo, Runtime};
use crate::source::MmapSource;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use voxasr_core::cpu::{CpuCacheReplay, CpuLoader, CpuOps};
use voxasr_core::gguf::{self, TensorSource};
use voxasr_core::ops::{EngineError, Ops};
use voxasr_core::whisper::{self, DecPlan, EncPlan, Whisper};
use voxasr_core::whisper_decode::{self, Dims, Output, Params, State};
use voxasr_core::whisper_mel::{self, Tables};
use voxasr_hexagon::{HexagonContext, HexagonLoader, HexagonOps};
use voxasr_vk::ctx::DeviceCtx;
use voxasr_vk::vk::{VkLoader, VkOps};

pub use voxasr_core::whisper::{lang_id, lang_str, LANGUAGES};
pub use voxasr_core::whisper_decode::{Segment, Strategy, TokenData};

/// Whether the file at `path` is a legacy ggml (whisper.cpp) model.
pub fn is_ggml_bin(path: &str) -> bool {
    let mut head = [0u8; 4];
    match std::fs::File::open(path) {
        Ok(mut f) => std::io::Read::read_exact(&mut f, &mut head).is_ok() && whisper::is_ggml_bin(&head),
        Err(_) => false,
    }
}

impl Runtime {
    /// A Whisper model from a ggml `.bin` (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K..Q6_K weights).
    pub(crate) fn load_whisper(&self, path: &str, choice: &crate::device::Choice) -> Result<Arc<Model>, Error> {
        let trace = std::env::var("VOXASR_LOAD_TRACE").is_ok();
        let tl = Instant::now();
        let src = MmapSource::open(path).map_err(Error::Model)?;
        let h = whisper::read_header(&src).map_err(Error::Model)?;
        if trace {
            eprintln!("load: header {:.1} ms", ms(tl));
        }
        if !matches!(h.hp.ftype, 0 | 1 | 2 | 3 | 4 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 24) {
            return Err(Error::Model(format!("whisper: weight type {} is not supported", h.hp.ftype)));
        }
        let id = gguf::model_id(&h.g, &src).map_err(Error::Model)?;
        let mut info = info_of(&h, src.len());
        // One Vulkan instance for the listing and the device (each costs ~70 ms).
        let _instance = if !matches!(*choice, crate::device::Choice::Cpu | crate::device::Choice::Hexagon | crate::device::Choice::Metal) { self.instance().ok() } else { None };
        let selected = self.select(choice)?;
        let (backend, def, device) = match selected {
            crate::device::Selected::Hexagon(desc) => {
                let ctx = HexagonContext::open(&desc)?;
                src.advise_willneed();
                let mut loader = HexagonLoader::new(Arc::clone(&ctx));
                let def = whisper::load(&h, &src, &mut loader).map_err(Error::Model)?;
                let weights = loader.finish()?;
                if trace {
                    eprintln!("load: hexagon weights resident {:.1} ms", ms(tl));
                }
                (Backend::Hexagon { ctx, weights }, def, format!("hexagon ({})", desc.name))
            }
            crate::device::Selected::Cpu | crate::device::Selected::Metal(_) => {
                let hit = crate::cache::load_cached(path).and_then(|(cached_w, _)| {
                    let mut replay = CpuCacheReplay::new(cached_w);
                    let def = whisper::load(&h, &src, &mut replay).ok()?;
                    let weights = replay.finish().ok()?;
                    Some((weights, def))
                });
                let (weights, def) = if let Some((weights, def)) = hit {
                    if trace {
                        eprintln!("load: panel cache hit {:.1} ms", ms(tl));
                    }
                    (weights, def)
                } else {
                    src.advise_willneed();
                    let mut loader = CpuLoader::new(self.load_parallel()).with_advise(crate::source::advise_hugepages);
                    let def = whisper::load(&h, &src, &mut loader).map_err(Error::Model)?;
                    let weights = loader.finish();
                    crate::cache::save_cached(path, &weights, id);
                    (weights, def)
                };
                (Backend::Cpu(weights), def, format!("cpu ({})", self.kernels().name))
            }
            crate::device::Selected::Vulkan(desc) => {
                let instance = self.instance().map_err(Error::Device)?;
                if trace {
                    eprintln!("load: instance {:.1} ms", ms(tl));
                }
                let ctx = DeviceCtx::open(instance, desc.index).map_err(Error::Device)?;
                if trace {
                    eprintln!("load: device and pipelines {:.1} ms", ms(tl));
                }
                let reserve = ctx.buffer(crate::runtime::arena_reserve(), false).ok();
                let mut loader = VkLoader::new(&ctx)?;
                let def = whisper::load(&h, &src, &mut loader).map_err(Error::Model)?;
                if trace {
                    eprintln!("load: weights staged {:.1} ms", ms(tl));
                }
                let weights = loader.finish()?;
                if trace {
                    eprintln!("load: weights resident {:.1} ms", ms(tl));
                }
                (Backend::Vk { ctx, weights, dec: None, reserve: Mutex::new(reserve) }, def, format!("vulkan:{} ({})", desc.index, desc.name))
            }
        };
        info.head = String::from("transformer");
        let _ = std::thread::Builder::new().name(String::from("voxasr-unmap")).spawn(move || drop(src));
        Ok(Model::assemble(device, info, id, Def::Whisper(def), backend, self))
    }
}

fn info_of(h: &whisper::Header, file_bytes: u64) -> ModelInfo {
    let mut dtype_bytes: Vec<(String, u64)> = Vec::new();
    let mut params = 0u64;
    for t in &h.g.tensors {
        params += t.n_elements() as u64;
        let name = crate::runtime::type_name(t.dtype);
        match dtype_bytes.iter_mut().find(|e| e.0 == name) {
            Some(e) => e.1 += t.nbytes as u64,
            None => dtype_bytes.push((name, t.nbytes as u64)),
        }
    }
    ModelInfo { architecture: String::from("whisper"), head: String::from("transformer"), tensors: h.g.tensors.len(), params, file_bytes, dtype_bytes }
}

// One per session: the size difference costs nothing.
#[allow(clippy::large_enum_variant)]
enum WOps {
    Cpu(CpuOps),
    Hexagon(HexagonOps),
    Vk(VkOps),
}

impl WOps {
    fn ops(&mut self) -> &mut dyn Ops {
        match self {
            WOps::Cpu(c) => c,
            WOps::Hexagon(h) => h,
            WOps::Vk(v) => v,
        }
    }
}

/// Stage times of one call, in milliseconds.
#[derive(Clone, Debug, Default)]
pub struct WhisperTimings {
    pub mel_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub decode_calls: usize,
    pub total_ms: f64,
}

/// whisper.cpp's state on one model: buffers and decoding state.
pub struct WhisperSession {
    // First, so a GPU session's stream and buffers go before the model.
    ops: WOps,
    model: Arc<Model>,
    plans: Option<(EncPlan, DecPlan, u32)>,
    state: State,
    tables: Tables,
    host: Vec<f32>,
    mel: Option<whisper_mel::Mel>,
    /// The last call's stage times.
    pub timings: WhisperTimings,
}

impl Model {
    /// A Whisper model's definition, if it is one.
    pub fn is_whisper(&self) -> bool {
        matches!(self.def, Def::Whisper(_))
    }

    fn whisper_def(&self) -> Result<&Whisper, Error> {
        match &self.def {
            Def::Whisper(w) => Ok(w),
            _ => Err(Error::Model(String::from("not a Whisper model"))),
        }
    }

    /// whisper.cpp's `whisper_tokenize` on this model's vocabulary.
    pub fn whisper_tokenize(&self, text: &[u8]) -> Result<Vec<usize>, Error> {
        Ok(whisper::tokenize(&self.whisper_def()?.vocab, text))
    }

    /// Whether the model is multilingual (it can detect languages and translate).
    pub fn whisper_multilingual(&self) -> bool {
        matches!(&self.def, Def::Whisper(w) if w.vocab.is_multilingual())
    }

    /// A new Whisper session (whisper.cpp's `whisper_state`) on this model.
    pub fn whisper_session(self: &Arc<Self>) -> Result<WhisperSession, Error> {
        self.whisper_def()?;
        let ops = match &self.backend {
            Backend::Cpu(w) => WOps::Cpu(CpuOps::new(w.clone(), self.ks, self.par.clone())),
            Backend::Hexagon { weights, .. } => WOps::Hexagon(HexagonOps::new(weights.clone(), self.ks, self.par.clone())?),
            Backend::Vk { ctx, weights, .. } => {
                let mut v = VkOps::new(ctx, weights.clone())?;
                v.prefer_gemv1_f16(true);
                v.prefer_coopmat(true);
                v.set_rows64_from(0);
                WOps::Vk(v)
            }
        };
        Ok(WhisperSession { ops, model: self.clone(), plans: None, state: State::default(), tables: Tables::new(), host: Vec::new(), mel: None, timings: WhisperTimings::default() })
    }
}

impl WhisperSession {
    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    /// Allocate every buffer (the encoder's at the model's full context), so
    /// the first call pays nothing for them. Cheap once done.
    pub fn prepare(&mut self) -> Result<(), Error> {
        if self.plans.is_some() {
            return Ok(());
        }
        let model = self.model.clone();
        let w = model.whisper_def()?;
        if let WOps::Vk(v) = &mut self.ops {
            v.ensure_staging((2 * w.hp.n_audio_ctx * w.hp.n_mels * 3 * 4) as u64)?;
        }
        model.release_reserve();
        let ops = self.ops.ops();
        let enc = w.plan_encoder(ops)?;
        let arena = ops.arena_create();
        let dec = match w.plan_decoder(ops, arena) {
            Ok(d) => d,
            Err(e) => {
                ops.arena_free(enc.arena);
                ops.arena_free(arena);
                return Err(e.into());
            }
        };
        self.plans = Some((enc, dec, arena));
        Ok(())
    }

    fn dims(w: &Whisper) -> Dims {
        Dims { n_audio_ctx: w.hp.n_audio_ctx, n_text_ctx: w.hp.n_text_ctx, n_text_layer: w.hp.n_text_layer, n_vocab: w.hp.n_vocab }
    }

    fn compute_mel(&mut self, pcm: &[f32]) -> Result<(), Error> {
        let model = self.model.clone();
        let w = model.whisper_def()?;
        self.mel = Some(whisper_mel::log_mel(pcm, &w.filters, w.hp.n_mels, whisper_mel::N_FFT / 2 + 1, &self.tables, model.par.as_ref()));
        Ok(())
    }

    /// whisper.cpp's `whisper_full` on 16 kHz mono samples.
    pub fn full(&mut self, pcm: &[f32], params: &Params) -> Result<Output, Error> {
        let t0 = Instant::now();
        if pcm.is_empty() {
            return Err(Error::Audio(String::from("no audio")));
        }
        self.prepare()?;
        self.compute_mel(pcm)?;
        let mel_ms = ms(t0);
        let model = self.model.clone();
        let w = model.whisper_def()?;
        let dims = Self::dims(w);
        let (enc, dec, _) = self.plans.as_mut().ok_or_else(|| Error::Engine(EngineError::Failed(String::from("no plan"))))?;
        let mel = self.mel.as_ref().ok_or_else(|| Error::Audio(String::from("no mel")))?;
        let mut r = whisper::Runner { model: w, ops: self.ops.ops(), enc, dec, n_ctx: 0, host: &mut self.host, encode_ms: 0.0, decode_ms: 0.0, decode_calls: 0 };
        // VOXASR_WHISPER_CPP_NOSPEECH=1: whisper.cpp's stale no-speech rule,
        // for parity runs only (see `Params::whisper_cpp_no_speech`).
        let cpp_rule = std::env::var("VOXASR_WHISPER_CPP_NOSPEECH").map(|v| v == "1").unwrap_or(false);
        let forced;
        let params = if cpp_rule && !params.whisper_cpp_no_speech {
            forced = Params { whisper_cpp_no_speech: true, ..params.clone() };
            &forced
        } else {
            params
        };
        let out = whisper_decode::full(&mut r, &w.vocab, &dims, &mut self.state, params, mel, model.par.as_ref());
        self.timings = WhisperTimings { mel_ms, encode_ms: r.encode_ms, decode_ms: r.decode_ms, decode_calls: r.decode_calls, total_ms: ms(t0) };
        out.map_err(|e| match e {
            whisper_decode::FullError::Engine(e) => Error::Engine(e),
            whisper_decode::FullError::Failed(_, m) => Error::Audio(m),
        })
    }

    /// whisper-rs's `pcm_to_mel` then `lang_detect(0)`: the most likely
    /// language's id and every language's probability (by id).
    pub fn lang_detect(&mut self, pcm: &[f32]) -> Result<(usize, Vec<f32>), Error> {
        if pcm.is_empty() {
            return Err(Error::Audio(String::from("no audio")));
        }
        self.prepare()?;
        self.compute_mel(pcm)?;
        let model = self.model.clone();
        let w = model.whisper_def()?;
        let dims = Self::dims(w);
        let (enc, dec, _) = self.plans.as_mut().ok_or_else(|| Error::Engine(EngineError::Failed(String::from("no plan"))))?;
        let mel = self.mel.as_ref().ok_or_else(|| Error::Audio(String::from("no mel")))?;
        let mut r = whisper::Runner { model: w, ops: self.ops.ops(), enc, dec, n_ctx: 0, host: &mut self.host, encode_ms: 0.0, decode_ms: 0.0, decode_calls: 0 };
        whisper_decode::lang_detect(&mut r, &w.vocab, &dims, &mut self.state, mel).map_err(|e| match e {
            whisper_decode::FullError::Engine(e) => Error::Engine(e),
            whisper_decode::FullError::Failed(_, m) => Error::Audio(m),
        })
    }

    /// Per-op profile from the backend since the last call.
    pub fn take_profile(&mut self) -> String {
        self.ops.ops().take_profile()
    }
}

impl Drop for WhisperSession {
    fn drop(&mut self) {
        if let Some((enc, dec, arena)) = self.plans.take() {
            let ops = self.ops.ops();
            ops.arena_free(enc.arena);
            for a in dec.set_arenas {
                ops.arena_free(a);
            }
            ops.arena_free(arena);
        }
    }
}
