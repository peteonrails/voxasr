//! The engine's API, shaped for voxtype: load a model once, then transcribe
//! many clips. `prepare` sizes the activation arena for an expected length
//! and can run while the user is still recording; `transcribe` then
//! allocates nothing on the encoder path unless the clip is longer.

use crate::conformer::{encoder_len, rel_positions, Plan};
use crate::cpu::CpuOps;
use crate::device::{self, Choice, Selected};
use crate::gguf;
use crate::mel::Frontend;
use crate::ops::{Act, Buf, Ops};
use crate::parakeet::{self, Parakeet};
use crate::tdt::DecodeState;
use std::time::Instant;

pub struct Timings {
    pub mel_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

pub struct Transcript {
    pub text: String,
    pub tokens: Vec<usize>,
    pub timings: Timings,
}

pub struct Engine {
    pub device: String,
    pub threads: usize,
    ops: Box<dyn Ops>,
    model: Parakeet,
    frontend: Frontend,
    plan: Option<Plan>,
    enc_proj: Option<Buf>,
    mel_host: Vec<f32>,
    pos_host: Vec<f32>,
    /// Relative positions for the planned capacity; shorter clips take the
    /// middle rows (positions T-1 .. -(T-1)).
    pos_table: Vec<f32>,
    proj_host: Vec<f32>,
    state: DecodeState,
}

pub fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

impl Engine {
    /// Load `path` onto the device that `choice` resolves to.
    pub fn load(path: &str, choice: &Choice, threads: usize) -> Result<Engine, String> {
        let selected = device::select(choice)?;
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => return Err(format!("cannot read {}: {}", path, e)),
        };
        let g = gguf::parse(bytes)?;
        let (mut ops, device): (Box<dyn Ops>, String) = match selected {
            Selected::Cpu => (Box::new(CpuOps::new(threads)), String::from("cpu")),
            Selected::Vulkan(index, name) => {
                let v = crate::vk::VkOps::new(index)?;
                (Box::new(v), format!("vulkan:{} ({})", index, name))
            }
        };
        let model = parakeet::load(&g, ops.as_mut())?;
        drop(g);
        let frontend = Frontend::new(crate::mel::MelConfig {
            sample_rate: model.mel.sample_rate,
            n_fft: model.mel.n_fft,
            win_length: model.mel.win_length,
            hop: model.mel.hop,
            n_mels: model.mel.n_mels,
            f_min: model.mel.f_min,
            f_max: model.mel.f_max,
            preemph: model.mel.preemph,
        })?;
        let state = model.head.state();
        Ok(Engine {
            device,
            threads,
            ops,
            model,
            frontend,
            plan: None,
            enc_proj: None,
            mel_host: Vec::new(),
            pos_host: Vec::new(),
            pos_table: Vec::new(),
            proj_host: Vec::new(),
            state,
        })
    }

    /// Size every buffer for clips up to `seconds` long. Cheap to call again
    /// with the same or a shorter length.
    pub fn prepare(&mut self, seconds: f64) {
        let samples = (seconds * (self.model.mel.sample_rate as f64)) as usize;
        let n_mel = self.frontend.n_frames(samples);
        self.ensure(n_mel);
    }

    fn ensure(&mut self, n_mel: usize) {
        if let Some(p) = &self.plan {
            if p.cap_mel >= n_mel {
                return;
            }
        }
        // Grow by a margin so a slightly longer clip doesn't re-plan.
        let cap = n_mel + n_mel / 4 + 64;
        let plan = self.model.encoder.plan(self.ops.as_mut(), cap);
        let t = encoder_len(cap);
        let jh = self.model.head.joint_hidden;
        self.enc_proj = Some(self.ops.buffer(t * jh));
        self.mel_host = vec![0.0f32; cap * self.model.mel.n_mels];
        let d = self.model.encoder.d_model;
        self.pos_host = vec![0.0f32; (2 * t - 1) * d];
        self.pos_table = vec![0.0f32; (2 * t - 1) * d];
        rel_positions(t, d, &mut self.pos_table);
        self.proj_host = vec![0.0f32; t * jh];
        self.plan = Some(plan);
    }

    /// Transcribe 16 kHz mono samples in [-1, 1].
    pub fn transcribe(&mut self, pcm: &[f32]) -> Result<Transcript, String> {
        let t0 = Instant::now();
        let n_mel = self.frontend.n_frames(pcm.len());
        if n_mel < 9 {
            return Err(String::from("audio too short"));
        }
        self.ensure(n_mel);
        let n_mels = self.model.mel.n_mels;
        let mel_threads = if self.threads < 4 { self.threads } else { 4 };
        self.frontend.compute(pcm, &mut self.mel_host[..n_mel * n_mels], mel_threads);
        let mel_ms = ms(t0);

        let t1 = Instant::now();
        let d = self.model.encoder.d_model;
        let t = encoder_len(n_mel);
        {
            let cap_t = (self.pos_table.len() / d + 1) / 2;
            let first = (cap_t - t) * d;
            let n = (2 * t - 1) * d;
            let src = &self.pos_table[first..first + n];
            let dst = &mut self.pos_host[..n];
            let mut i = 0;
            while i < n {
                dst[i] = src[i];
                i += 1;
            }
        }
        let jh = self.model.head.joint_hidden;
        {
            let plan = match &self.plan {
                Some(p) => p,
                None => return Err(String::from("no plan")),
            };
            let enc_proj = match self.enc_proj {
                Some(b) => b,
                None => return Err(String::from("no plan")),
            };
            let ops = self.ops.as_mut();
            ops.write(plan.mel, &self.mel_host[..n_mel * n_mels]);
            ops.write(plan.pos_in, &self.pos_host[..(2 * t - 1) * d]);
            let (t_out, out) = self.model.encoder.run(ops, plan, n_mel);
            ops.matmul(out, &self.model.joint_enc_w, Some(&self.model.joint_enc_b), enc_proj, t_out, Act::None, 0.0);
            ops.flush();
            ops.read(enc_proj, &mut self.proj_host[..t * jh]);
        }
        let encode_ms = ms(t1);

        let t2 = Instant::now();
        // The decode loop's GEMVs are small, so more than four threads
        // spend more on spawning than they save.
        let mut dec_threads = if self.threads < 4 { self.threads } else { 4 };
        if let Ok(v) = std::env::var("VOXASR_DECODE_THREADS") {
            if let Ok(n) = v.parse::<usize>() {
                dec_threads = n;
            }
        }
        let tokens = self.model.head.decode(&mut self.state, &self.proj_host[..t * jh], t, dec_threads);
        let text = parakeet::detokenize(&self.model.vocab, &tokens);
        let decode_ms = ms(t2);
        Ok(Transcript { text, tokens, timings: Timings { mel_ms, encode_ms, decode_ms, total_ms: ms(t0) } })
    }

    /// Per-op profile from the backend since the last call (CPU only).
    pub fn take_profile(&mut self) -> String {
        self.ops.take_profile()
    }

    /// Debug hook: the encoder output projected for the joint, [T][joint_hidden].
    pub fn last_projection(&self) -> &[f32] {
        &self.proj_host
    }
}
