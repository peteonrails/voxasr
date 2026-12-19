//! The engine's API, shaped for voxtype: load a model once, then transcribe
//! many clips. `prepare` sizes the activation arena for an expected length
//! and can run while the user is still recording; `transcribe` then
//! allocates nothing on the encoder path unless the clip is longer.

use crate::device::{self, Choice, Selected};
use crate::source::MmapSource;
use voxasr_core::conformer::{encoder_len, rel_positions, Plan};
use voxasr_core::cpu::CpuOps;
use voxasr_core::gguf::{self, FileSource};
use voxasr_core::mel::Frontend;
use voxasr_core::ops::{Act, Buf, Ops};
use voxasr_core::parakeet::{self, Parakeet};
use voxasr_core::tdt::DecodeState;
use voxasr_vk::vk::VkOps;
use voxasr_vk::vkdec::VkTdt;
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

enum Back {
    Cpu(CpuOps),
    Vk(VkOps, VkTdt),
}

impl Back {
    fn ops(&mut self) -> &mut dyn Ops {
        match self {
            Back::Cpu(c) => c,
            Back::Vk(v, _) => v,
        }
    }
}

pub struct Engine {
    pub device: String,
    pub threads: usize,
    /// Run the TDT loop on the CPU even with a GPU (for --compare).
    pub cpu_decode: bool,
    back: Back,
    model: Parakeet,
    frontend: Frontend,
    plan: Option<Plan>,
    enc_proj: Option<Buf>,
    mel_host: Vec<f32>,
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
        Engine::load_with(path, choice, threads, false)
    }

    /// `host_decoder`: with a GPU, also keep the TDT head on the host so
    /// `cpu_decode` can be switched on (for --compare).
    pub fn load_with(path: &str, choice: &Choice, threads: usize, host_decoder: bool) -> Result<Engine, String> {
        let trace = std::env::var("VOXASR_LOAD_TRACE").is_ok();
        let tl = Instant::now();
        let selected = device::select(choice)?;
        if trace {
            eprintln!("load: select {:.1} ms", ms(tl));
        }
        let (back, model, device) = match selected {
            Selected::Cpu => {
                let src = MmapSource::open(path)?;
                let g = gguf::read_header(&src)?;
                if trace {
                    eprintln!("load: map and parse {:.1} ms", ms(tl));
                }
                let mut c = CpuOps::new(threads);
                let model = parakeet::load(&g, &src, &mut c, true)?;
                (Back::Cpu(c), model, String::from("cpu"))
            }
            Selected::Vulkan(index, name) => {
                // Only the header is read on the host; the tensor data goes
                // from the file to the GPU in one pass (VkOps::load_bulk).
                let src = FileSource::open(path)?;
                let g = gguf::read_header(&src)?;
                if trace {
                    eprintln!("load: header {:.1} ms", ms(tl));
                }
                let mut v = VkOps::new(index)?;
                if trace {
                    eprintln!("load: open {:.1} ms", ms(tl));
                }
                v.load_bulk(path, g.data_start, g.file_len - g.data_start)?;
                if trace {
                    eprintln!("load: bulk weights {:.1} ms", ms(tl));
                }
                let model = parakeet::load(&g, &src, &mut v, host_decoder)?;
                if trace {
                    eprintln!("load: encoder weights {:.1} ms", ms(tl));
                }
                let dec = VkTdt::load(&g, &src, &mut v)?;
                if trace {
                    eprintln!("load: decoder weights {:.1} ms", ms(tl));
                }
                (Back::Vk(v, dec), model, format!("vulkan:{} ({})", index, name))
            }
        };

        let frontend = Frontend::new(voxasr_core::mel::MelConfig {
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
            cpu_decode: false,
            back,
            model,
            frontend,
            plan: None,
            enc_proj: None,
            mel_host: Vec::new(),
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
        let plan = self.model.encoder.plan(self.back.ops(), cap);
        let t = encoder_len(cap);
        let jh = self.model.head.joint_hidden;
        self.enc_proj = Some(self.back.ops().buffer(t * jh));
        self.mel_host = vec![0.0f32; cap * self.model.mel.n_mels];
        let d = self.model.encoder.d_model;
        self.pos_table = vec![0.0f32; (2 * t - 1) * d];
        rel_positions(t, d, &mut self.pos_table);
        // The table stays resident; a clip of T frames reads its middle rows.
        self.back.ops().write(plan.pos_in, &self.pos_table);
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
        let mel_threads = self.threads;
        self.frontend.compute(pcm, &mut self.mel_host[..n_mel * n_mels], mel_threads);
        let mel_ms = ms(t0);

        let t1 = Instant::now();
        let d = self.model.encoder.d_model;
        let t = encoder_len(n_mel);
        let jh = self.model.head.joint_hidden;
        let cap_t = (self.pos_table.len() / d + 1) / 2;
        let plan = match &self.plan {
            Some(p) => p,
            None => return Err(String::from("no plan")),
        };
        let enc_proj = match self.enc_proj {
            Some(b) => b,
            None => return Err(String::from("no plan")),
        };
        let pos = plan.pos_in.view((cap_t - t) * d);
        let gpu_decode = match &self.back {
            Back::Vk(_, _) => !self.cpu_decode,
            Back::Cpu(_) => false,
        };
        {
            let ops = self.back.ops();
            ops.upload(plan.mel, &self.mel_host[..n_mel * n_mels]);
            let (t_out, out) = self.model.encoder.run(ops, plan, pos, n_mel);
            ops.matmul(out, &self.model.joint_enc_w, Some(&self.model.joint_enc_b), enc_proj, t_out, Act::None, 0.0);
            if !gpu_decode {
                ops.flush();
                ops.read(enc_proj, &mut self.proj_host[..t * jh]);
            }
        }
        let encode_ms = ms(t1);

        let t2 = Instant::now();
        let tokens = if gpu_decode {
            // The encoder batch is still open: the first decoder window joins
            // it, so the whole encoder plus the first step is one submit.
            match &mut self.back {
                Back::Vk(v, dec) => {
                    let mut src = dec.source(v, enc_proj, t);
                    let h = &self.model.head;
                    voxasr_core::tdt::greedy(&mut src, t, h.blank, &h.durations, h.max_symbols)
                }
                Back::Cpu(_) => Vec::new(),
            }
        } else {
            // The decode loop's GEMVs are small, so more than four threads
            // spend more on spawning than they save.
            let mut dec_threads = if self.threads < 4 { self.threads } else { 4 };
            if let Ok(v) = std::env::var("VOXASR_DECODE_THREADS") {
                if let Ok(n) = v.parse::<usize>() {
                    dec_threads = n;
                }
            }
            self.model.head.decode(&mut self.state, &self.proj_host[..t * jh], t, dec_threads)
        };
        let text = parakeet::detokenize(&self.model.vocab, &tokens);
        let decode_ms = ms(t2);
        Ok(Transcript { text, tokens, timings: Timings { mel_ms, encode_ms, decode_ms, total_ms: ms(t0) } })
    }

    /// Per-op profile from the backend since the last call (CPU only).
    pub fn take_profile(&mut self) -> String {
        self.back.ops().take_profile()
    }

    /// Debug hook: the encoder output projected for the joint, [T][joint_hidden].
    pub fn last_projection(&self) -> &[f32] {
        &self.proj_host
    }
}
