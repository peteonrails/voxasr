//! Speaker diarization streams on a Sortformer or Nemotron-3-Diarization model.
//!
//! ```text
//! let model = runtime.load("Nemotron-3-Diarization-Q8_0.gguf", &Choice::Auto)?;
//! let mut d = model.diarizer(DiarizeParams::default())?;
//! for chunk in audio { let up = d.feed(chunk)?; /* up.turns, up.committed_ms */ }
//! let last = d.flush()?;
//! ```
//!
//! Times are on the stream's own timeline: 0 is the first sample fed since
//! the stream began (or was reset). Slots are numbered from 0 in the order
//! the speakers first spoke, and keep their meaning for the life of the
//! stream: the speaker cache carries every speaker's voice from chunk to
//! chunk. Sortformer supports up to 4 speakers at 80 ms frame resolution;
//! Nemotron-3-Diarization supports up to 8 speakers at 10 ms resolution.

use crate::runtime::{Backend, Def, Error, Model};
use std::sync::Arc;
use voxasr_core::cpu::CpuOps;
use voxasr_core::diarize::{self, Config, Mode};
use voxasr_core::nemotron3_diar::{self, N3dPlan, Nemotron3Diar};
use voxasr_core::ops::{EngineError, Ops};
use voxasr_core::sortformer::{SfPlan, Sortformer};
use voxasr_hexagon::HexagonOps;
use voxasr_vk::vk::VkOps;

pub use voxasr_core::diarize::{Turn, Update as DiarUpdate, SNAPSHOT_VERSION};
pub use voxasr_core::sortformer::{Preset, StreamParams};

/// When a stream commits frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiarizeMode {
    /// Mode A: each feed commits everything it brings (less right context and
    /// a little STFT window), as a short chunk if needed, unless that is under
    /// `min_chunk_ms`; then it waits for more audio.
    OnFeed { min_chunk_ms: u32 },
    /// Mode B: chunks on the model's fixed grid; equals a batch run whatever
    /// the feed sizes.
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
    Hexagon(HexagonOps),
    Vk(VkOps),
}

impl DOps {
    fn ops(&mut self) -> &mut dyn Ops {
        match self {
            DOps::Cpu(c) => c,
            DOps::Hexagon(h) => h,
            DOps::Vk(v) => v,
        }
    }
}

enum DiarPlan {
    Sortformer(SfPlan),
    Nemotron3(N3dPlan),
}

#[allow(clippy::large_enum_variant)]
enum DiarCore {
    Sortformer(diarize::Stream),
    Nemotron3(nemotron3_diar::Stream),
}

/// A diarization stream. Cheap to keep for the length of a meeting: its
/// state is bounded by the speaker cache and FIFO whatever the length of
/// the audio.
pub struct DiarizeStream {
    // First, so a GPU stream's buffers go before the model.
    ops: DOps,
    plan: DiarPlan,
    model: Arc<Model>,
    core: DiarCore,
}

impl Model {
    /// A diarization stream on this diarizer model (`sortformer` or
    /// `nemotron3_diar`).
    pub fn diarizer(self: &Arc<Self>, p: DiarizeParams) -> Result<DiarizeStream, Error> {
        if !(p.threshold > 0.0 && p.threshold < 1.0) {
            return Err(Error::Model(String::from("diarizer threshold must be in (0, 1)")));
        }
        match &self.def {
            Def::Sortformer(sf) => {
                let params = sf.params(p.preset);
                let frame_ms = (sf.subsampling * sf.mel.hop * 1000 / sf.mel.sample_rate) as u32;
                let mode = match p.mode {
                    DiarizeMode::OnFeed { min_chunk_ms } => Mode::OnFeed { min_chunk: (min_chunk_ms.div_ceil(frame_ms)).max(1) as usize },
                    DiarizeMode::FixedGrid => Mode::FixedGrid,
                };
                let mut ops = match &self.backend {
                    Backend::Cpu(w) => DOps::Cpu(CpuOps::new(w.clone(), self.ks, self.par.clone())),
                    Backend::Hexagon { weights, .. } => DOps::Hexagon(HexagonOps::new(weights.clone(), self.ks, self.par.clone())?),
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
                Ok(DiarizeStream { ops, plan: DiarPlan::Sortformer(plan), model: self.clone(), core: DiarCore::Sortformer(core) })
            }
            Def::Nemotron3Diar(n3d) => {
                let params = n3d.params(p.preset);
                let enc_frame_ms = (n3d.frame_hop * 1000 / n3d.mel.sample_rate) as u32;
                let mode = match p.mode {
                    DiarizeMode::OnFeed { min_chunk_ms } => Mode::OnFeed { min_chunk: (min_chunk_ms.div_ceil(enc_frame_ms)).max(1) as usize },
                    DiarizeMode::FixedGrid => Mode::FixedGrid,
                };
                let mut ops = match &self.backend {
                    Backend::Cpu(w) => DOps::Cpu(CpuOps::new(w.clone(), self.ks, self.par.clone())),
                    Backend::Hexagon { weights, .. } => DOps::Hexagon(HexagonOps::new(weights.clone(), self.ks, self.par.clone())?),
                    Backend::Vk { ctx, weights, .. } => {
                        let mut v = VkOps::new(ctx, weights.clone())?;
                        let cap_diar = (params.left_context + params.chunk_len + params.right_context).max(1);
                        let cap_t = n3d.max_t(&params).max(1);
                        let fin = n3d.feat_in * n3d.subsampling;
                        let need = (cap_diar * fin + cap_t * n3d.d_model + cap_t * n3d.upsample_factor * n3d.n_spk + cap_t * n3d.head_dim()) * 4;
                        v.ensure_staging(need as u64)?;
                        DOps::Vk(v)
                    }
                };
                self.release_reserve();
                let plan = n3d.plan(ops.ops(), &params)?;
                let core = nemotron3_diar::Stream::new(n3d, nemotron3_diar::Config { mode, params, threshold: p.threshold }, self.model_id);
                Ok(DiarizeStream { ops, plan: DiarPlan::Nemotron3(plan), model: self.clone(), core: DiarCore::Nemotron3(core) })
            }
            _ => Err(Error::Model(String::from("this model does not diarize; use Model::session"))),
        }
    }

    /// Run offline diarization on a complete mono PCM clip at the model's
    /// sample rate, returning all turns (merged and closed) and frame
    /// probabilities `[frames][n_speakers]`.
    pub fn diarize(self: &Arc<Self>, pcm: &[f32], mut p: DiarizeParams) -> Result<DiarUpdate, Error> {
        p.mode = DiarizeMode::FixedGrid;
        let mut d = self.diarizer(p)?;
        let u1 = d.feed(pcm)?;
        let u2 = d.flush()?;
        let mut probs = u1.probs;
        probs.extend_from_slice(&u2.probs);
        let mut all_turns = u1.turns;
        all_turns.extend(u2.turns);
        // Merge any open turns from `feed` with their final versions from `flush`.
        all_turns.sort_by_key(|t| (t.slot, t.t0_ms, t.t1_ms));
        let mut turns: Vec<Turn> = Vec::with_capacity(all_turns.len());
        for t in all_turns {
            if let Some(last) = turns.last_mut() {
                if last.slot == t.slot && last.t0_ms == t.t0_ms {
                    *last = t;
                    continue;
                }
            }
            turns.push(t);
        }
        turns.sort_by_key(|t| (t.t0_ms, t.slot));
        Ok(DiarUpdate { committed_ms: u2.committed_ms, first_frame: 0, probs, turns })
    }
}

impl DiarizeStream {
    fn sf(model: &Model) -> &Sortformer {
        match &model.def {
            Def::Sortformer(s) => s,
            _ => unreachable!("a sortformer diarizer on another kind of model"),
        }
    }

    fn n3d(model: &Model) -> &Nemotron3Diar {
        match &model.def {
            Def::Nemotron3Diar(n) => n,
            _ => unreachable!("a nemotron3_diar diarizer on another kind of model"),
        }
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    /// Number of speaker slots this diarizer outputs (4 for Sortformer, 8 for
    /// Nemotron-3-Diarization).
    pub fn n_speakers(&self) -> usize {
        match &self.core {
            DiarCore::Sortformer(c) => c.n_spk(),
            DiarCore::Nemotron3(c) => c.n_spk(),
        }
    }

    /// Duration of one output probability frame in milliseconds (80 ms for
    /// Sortformer, 10 ms for Nemotron-3-Diarization).
    pub fn frame_ms(&self) -> u64 {
        match (&self.core, &self.model.def) {
            (DiarCore::Sortformer(_), Def::Sortformer(sf)) => (sf.subsampling * sf.mel.hop * 1000 / sf.mel.sample_rate) as u64,
            (DiarCore::Nemotron3(c), _) => c.frame_ms(),
            _ => unreachable!(),
        }
    }

    /// Feed mono samples in [-1, 1] at the model's sample rate (16 kHz).
    /// Returns what became final.
    pub fn feed(&mut self, pcm: &[f32]) -> Result<DiarUpdate, Error> {
        let model = self.model.clone();
        match (&mut self.core, &self.plan) {
            (DiarCore::Sortformer(c), DiarPlan::Sortformer(plan)) => {
                let sf = Self::sf(&model);
                c.feed(sf, model.frontend(), self.ops.ops(), plan, model.par.as_ref(), pcm).map_err(Error::Engine)
            }
            (DiarCore::Nemotron3(c), DiarPlan::Nemotron3(plan)) => {
                let n3d = Self::n3d(&model);
                c.feed(n3d, model.frontend(), self.ops.ops(), plan, model.par.as_ref(), pcm).map_err(Error::Engine)
            }
            _ => unreachable!(),
        }
    }

    /// End of audio: commit the rest and close every turn. Feeding again
    /// needs a `reset`.
    pub fn flush(&mut self) -> Result<DiarUpdate, Error> {
        let model = self.model.clone();
        match (&mut self.core, &self.plan) {
            (DiarCore::Sortformer(c), DiarPlan::Sortformer(plan)) => {
                let sf = Self::sf(&model);
                c.flush(sf, model.frontend(), self.ops.ops(), plan, model.par.as_ref()).map_err(Error::Engine)
            }
            (DiarCore::Nemotron3(c), DiarPlan::Nemotron3(plan)) => {
                let n3d = Self::n3d(&model);
                c.flush(n3d, model.frontend(), self.ops.ops(), plan, model.par.as_ref()).map_err(Error::Engine)
            }
            _ => unreachable!(),
        }
    }

    /// Start over: no audio, no speakers.
    pub fn reset(&mut self) {
        match &mut self.core {
            DiarCore::Sortformer(c) => c.reset(),
            DiarCore::Nemotron3(c) => c.reset(),
        }
    }

    /// Samples fed since the stream began (or was reset), restored ones
    /// included.
    pub fn samples_fed(&self) -> u64 {
        match &self.core {
            DiarCore::Sortformer(c) => c.samples_fed(),
            DiarCore::Nemotron3(c) => c.samples_fed(),
        }
    }

    /// Audio time through which turns are final.
    pub fn committed_ms(&self) -> i64 {
        match &self.core {
            DiarCore::Sortformer(c) => c.committed_ms(),
            DiarCore::Nemotron3(c) => c.committed_ms(),
        }
    }

    /// The stream's state as plain data: the speaker cache, FIFO, PCM tail and
    /// pending mel frames, versioned and tied to this model file.
    pub fn snapshot(&self) -> Vec<u8> {
        match &self.core {
            DiarCore::Sortformer(c) => c.snapshot(),
            DiarCore::Nemotron3(c) => c.snapshot(),
        }
    }

    /// Continue from a snapshot (possibly from another process) taken on
    /// the same model file with the same parameters.
    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), Error> {
        match &mut self.core {
            DiarCore::Sortformer(c) => c.restore(bytes).map_err(|e| Error::Engine(EngineError::Failed(e))),
            DiarCore::Nemotron3(c) => c.restore(bytes).map_err(|e| Error::Engine(EngineError::Failed(e))),
        }
    }

    /// Per-op profile from the backend since the last call.
    pub fn take_profile(&mut self) -> String {
        self.ops.ops().take_profile()
    }
}
