//! Speaker diarization streams on a Sortformer model.
//!
//! ```text
//! let model = runtime.load("diar_streaming_sortformer_4spk-v2.1-Q8_0.gguf", &Choice::Cpu)?;
//! let mut d = model.diarizer(DiarizeParams::default())?;
//! for chunk in audio { let up = d.feed(chunk)?; /* up.turns, up.committed_ms */ }
//! let last = d.flush()?;
//! ```
//!
//! Times are on the stream's own timeline: 0 is the first sample fed since
//! the stream began (or was reset). Slots are numbered from 0 in the order
//! the speakers first spoke, and keep their meaning for the life of the
//! stream: the speaker cache carries every speaker's voice from chunk to
//! chunk. See `voxasr_core::diarize` for the chunk grid and the modes.

use crate::runtime::{Backend, Def, Error, Model};
use std::sync::Arc;
use voxasr_core::cpu::CpuOps;
use voxasr_core::diarize::{self, Config, Mode};
use voxasr_core::ops::{EngineError, Ops};
use voxasr_core::sortformer::{SfPlan, Sortformer};
use voxasr_vk::vk::VkOps;

pub use voxasr_core::diarize::{Turn, Update as DiarUpdate, SNAPSHOT_VERSION};
pub use voxasr_core::sortformer::{Preset, StreamParams};

/// When a stream commits frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiarizeMode {
    /// Mode A: each feed commits everything it brings (less 80 ms of right
    /// context and a little STFT window), as a short chunk if needed, unless
    /// that is under `min_chunk_ms`; then it waits for more audio.
    OnFeed { min_chunk_ms: u32 },
    /// Mode B: chunks on the model's fixed grid; up to one chunk (15 s at
    /// the default preset) waits for the next feed. Equals a batch run
    /// whatever the feed sizes.
    FixedGrid,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiarizeParams {
    pub mode: DiarizeMode,
    pub preset: Preset,
    /// A slot is active in a frame when its probability is above this.
    pub threshold: f32,
}

impl Default for DiarizeParams {
    fn default() -> DiarizeParams {
        DiarizeParams { mode: DiarizeMode::OnFeed { min_chunk_ms: 2000 }, preset: Preset::Default, threshold: 0.5 }
    }
}

// One per stream: the size difference costs nothing.
#[allow(clippy::large_enum_variant)]
enum DOps {
    Cpu(CpuOps),
    Vk(VkOps),
}

impl DOps {
    fn ops(&mut self) -> &mut dyn Ops {
        match self {
            DOps::Cpu(c) => c,
            DOps::Vk(v) => v,
        }
    }
}

/// A diarization stream. Cheap to keep for the length of a meeting: its
/// state is a fixed size (about 1.2 MB at the default preset) whatever the
/// length of the audio.
pub struct DiarizeStream {
    // First, so a GPU stream's buffers go before the model.
    ops: DOps,
    plan: SfPlan,
    model: Arc<Model>,
    core: diarize::Stream,
}

impl Model {
    /// A diarization stream on this (Sortformer) model.
    pub fn diarizer(self: &Arc<Self>, p: DiarizeParams) -> Result<DiarizeStream, Error> {
        let Def::Sortformer(sf) = &self.def else {
            return Err(Error::Model(String::from("this model transcribes; use Model::session")));
        };
        if !(p.threshold > 0.0 && p.threshold < 1.0) {
            return Err(Error::Model(String::from("diarizer threshold must be in (0, 1)")));
        }
        let params = sf.params(p.preset);
        let frame_ms = (sf.subsampling * sf.mel.hop * 1000 / sf.mel.sample_rate) as u32;
        let mode = match p.mode {
            DiarizeMode::OnFeed { min_chunk_ms } => Mode::OnFeed { min_chunk: (min_chunk_ms.div_ceil(frame_ms)).max(1) as usize },
            DiarizeMode::FixedGrid => Mode::FixedGrid,
        };
        let mut ops = match &self.backend {
            Backend::Cpu(w) => DOps::Cpu(CpuOps::new(w.clone(), self.ks, self.par.clone())),
            Backend::Vk { ctx, weights, .. } => {
                let mut v = VkOps::new(ctx, weights.clone())?;
                let cap_mel = (params.left_context + params.chunk_len + params.right_context) * sf.subsampling;
                let need = (cap_mel * sf.mel.n_mels).max(sf.max_t(&params) * sf.encoder.d_model) * 4;
                v.ensure_staging(need as u64)?;
                DOps::Vk(v)
            }
        };
        self.release_reserve();
        let (plan, _) = sf.plan(ops.ops(), &params)?;
        let core = diarize::Stream::new(sf, Config { mode, params, threshold: p.threshold }, self.model_id);
        Ok(DiarizeStream { ops, plan, model: self.clone(), core })
    }
}

impl DiarizeStream {
    fn sf(model: &Model) -> &Sortformer {
        match &model.def {
            Def::Sortformer(s) => s,
            _ => unreachable!("a diarizer on another kind of model"),
        }
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    /// Feed mono samples in [-1, 1] at the model's sample rate (16 kHz).
    /// Returns what became final.
    pub fn feed(&mut self, pcm: &[f32]) -> Result<DiarUpdate, Error> {
        let model = self.model.clone();
        let sf = Self::sf(&model);
        self.core.feed(sf, model.frontend(), self.ops.ops(), &self.plan, model.par.as_ref(), pcm).map_err(Error::Engine)
    }

    /// End of audio: commit the rest and close every turn. Feeding again
    /// needs a `reset`.
    pub fn flush(&mut self) -> Result<DiarUpdate, Error> {
        let model = self.model.clone();
        let sf = Self::sf(&model);
        self.core.flush(sf, model.frontend(), self.ops.ops(), &self.plan, model.par.as_ref()).map_err(Error::Engine)
    }

    /// Start over: no audio, no speakers.
    pub fn reset(&mut self) {
        self.core.reset();
    }

    /// Samples fed since the stream began (or was reset), restored ones
    /// included.
    pub fn samples_fed(&self) -> u64 {
        self.core.samples_fed()
    }

    /// Audio time through which turns are final.
    pub fn committed_ms(&self) -> i64 {
        self.core.committed_ms()
    }

    /// The stream's state as plain data: the speaker cache, FIFO, silence
    /// profile, PCM tail and pending mel frames, versioned
    /// ([`SNAPSHOT_VERSION`]) and tied to this model file.
    pub fn snapshot(&self) -> Vec<u8> {
        self.core.snapshot()
    }

    /// Continue from a snapshot (possibly from another process) taken on
    /// the same model file with the same parameters.
    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.core.restore(bytes).map_err(|e| Error::Engine(EngineError::Failed(e)))
    }

    /// Per-op profile from the backend since the last call.
    pub fn take_profile(&mut self) -> String {
        self.ops.ops().take_profile()
    }
}
