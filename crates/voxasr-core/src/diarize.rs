//! The Sortformer diarizer as a stream: audio in, speaker turns out, with
//! the speaker cache carried for the life of the stream.
//!
//! **Chunk grid.** NeMo's batch inference walks the whole recording's mel
//! frames in chunks of `chunk_len` output frames, each with up to
//! `left_context` frames before it and `right_context` after it
//! (`streaming_feat_loader`). The stream cuts the same chunks as audio
//! arrives:
//!
//! - [`Mode::FixedGrid`] (mode B): chunks start at multiples of `chunk_len`
//!   from the start of the stream, and one runs once its right context has
//!   arrived. The result does not depend on how the audio was sliced, and
//!   equals one batch run over the whole recording.
//! - [`Mode::OnFeed`] (mode A): as B, and then whatever remains of each feed
//!   (less the right context) runs as a short chunk if it is at least
//!   `min_chunk` frames. Turns are final soon after the audio arrives.
//!
//! **Mel.** The model's frontend is not normalized, so a mel frame depends
//! only on the samples under its window and is computed once those samples
//! have arrived. The stream keeps a PCM tail (the samples later frames
//! still need) and the mel frames from the next chunk's left context on.
//!
//! **Output.** Each update carries the speaker probabilities of the frames
//! it committed (80 ms each) and the turns that ended or grew in them: a
//! slot is active while its probability is above the threshold. A turn
//! still running at `committed_ms` is reported with `open` set and
//! `t1_ms = committed_ms`; later updates report it again with the same slot
//! and `t0_ms` and a later end, and the latest report replaces the earlier
//! ones (the last one has `open` clear).
//!
//! **Snapshots.** [`Stream::snapshot`] is plain data: versioned, tied to the
//! model by an id, and enough to continue the stream in another process
//! with identical results.

use crate::mel::Frontend;
use crate::ops::{EngineError, Ops};
use crate::par::Parallel;
use crate::sortformer::{SfPlan, Sortformer, StreamParams, StreamState};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Mode A: commit what each feed brings, in a short chunk of at least
    /// `min_chunk` frames (80 ms each); less is carried to the next feed.
    OnFeed { min_chunk: usize },
    /// Mode B: chunks on a fixed grid from the start of the stream; the
    /// result equals a batch run.
    FixedGrid,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub mode: Mode,
    pub params: StreamParams,
    /// A slot is active in a frame when its probability is above this.
    pub threshold: f32,
}

/// One speaker turn, or the piece of one inside an update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Turn {
    pub t0_ms: i64,
    pub t1_ms: i64,
    /// Speaker slot, 0-based in order of first speech.
    pub slot: u32,
    /// Mean probability of the slot over the turn so far.
    pub p: f32,
    /// The turn runs on past `t1_ms` (= the update's `committed_ms`); a
    /// later update reports it again with the same `t0_ms`.
    pub open: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Update {
    /// Audio time through which turns and probabilities are final.
    pub committed_ms: i64,
    /// First frame of `probs`.
    pub first_frame: u64,
    /// Probabilities of the newly committed frames, `[frames][n_spk]`.
    pub probs: Vec<f32>,
    /// Turns that ended in the newly committed frames, and turns still open
    /// at `committed_ms` (see [`Turn::open`]).
    pub turns: Vec<Turn>,
}

/// An open turn: first frame, sum of probabilities, frames.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Open {
    start: u64,
    sum: f64,
    n: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stream {
    pub cfg: Config,
    model_id: u64,
    n_spk: usize,
    d: usize,
    n_mels: usize,
    hop: usize,
    half: usize,
    sub: usize,
    sample_rate: usize,
    /// Samples fed so far.
    n_samples: u64,
    prev: Option<f32>,
    /// Pre-emphasized samples from `x_base` on.
    x: Vec<f64>,
    x_base: u64,
    /// Mel frames from `mel_base` on.
    mel: Vec<f32>,
    mel_base: u64,
    /// First mel frame of the next chunk.
    stt: u64,
    state: StreamState,
    /// Output frames committed.
    frames_out: u64,
    open: Vec<Option<Open>>,
    flushed: bool,
}

const MAGIC: &[u8; 4] = b"VXSF";
pub const SNAPSHOT_VERSION: u32 = 2;

impl Stream {
    pub fn new(model: &Sortformer, cfg: Config, model_id: u64) -> Stream {
        let n_spk = model.n_spk;
        let d = model.encoder.d_model;
        Stream {
            cfg,
            model_id,
            n_spk,
            d,
            n_mels: model.mel.n_mels,
            hop: model.mel.hop,
            half: model.mel.n_fft / 2,
            sub: model.subsampling,
            sample_rate: model.mel.sample_rate,
            n_samples: 0,
            prev: None,
            x: Vec::new(),
            x_base: 0,
            mel: Vec::new(),
            mel_base: 0,
            stt: 0,
            state: StreamState::new(d, n_spk),
            frames_out: 0,
            open: vec![None; n_spk],
            flushed: false,
        }
    }

    /// Back to the start: no audio, an empty speaker cache.
    pub fn reset(&mut self) {
        *self = self.clone_empty();
    }

    fn clone_empty(&self) -> Stream {
        Stream {
            cfg: self.cfg,
            model_id: self.model_id,
            n_spk: self.n_spk,
            d: self.d,
            n_mels: self.n_mels,
            hop: self.hop,
            half: self.half,
            sub: self.sub,
            sample_rate: self.sample_rate,
            n_samples: 0,
            prev: None,
            x: Vec::new(),
            x_base: 0,
            mel: Vec::new(),
            mel_base: 0,
            stt: 0,
            state: StreamState::new(self.d, self.n_spk),
            frames_out: 0,
            open: vec![None; self.n_spk],
            flushed: false,
        }
    }

    pub fn committed_ms(&self) -> i64 {
        (self.frames_out * self.frame_ms()) as i64
    }

    pub fn samples_fed(&self) -> u64 {
        self.n_samples
    }

    pub fn n_spk(&self) -> usize {
        self.n_spk
    }

    pub fn state(&self) -> &StreamState {
        &self.state
    }

    fn frame_ms(&self) -> u64 {
        (self.sub * self.hop * 1000 / self.sample_rate) as u64
    }

    fn mel_end(&self) -> u64 {
        self.mel_base + (self.mel.len() / self.n_mels) as u64
    }

    /// Mel frames whose windows lie inside the audio fed so far.
    fn avail(&self) -> u64 {
        let n = self.n_samples;
        let half = self.half as u64;
        if n < half {
            0
        } else {
            (n - half) / self.hop as u64 + 1
        }
    }

    /// Compute mel frames up to `upto`, with samples past `n_total` zero.
    fn extend_mel(&mut self, fe: &Frontend, upto: u64, n_total: usize, par: &dyn Parallel) {
        let from = self.mel_end();
        if upto <= from {
            return;
        }
        let k = (upto - from) as usize;
        let at = self.mel.len();
        self.mel.resize(at + k * self.n_mels, 0.0);
        fe.compute_range(&self.x, self.x_base as usize, n_total, from as usize, k, &mut self.mel[at..], par);
    }

    /// Drop samples no later frame reads, and mel frames before the next
    /// chunk's left context.
    fn prune(&mut self) {
        let next = self.mel_end();
        let keep_x = (next * self.hop as u64).saturating_sub(self.half as u64);
        if keep_x > self.x_base {
            let cut = ((keep_x - self.x_base) as usize).min(self.x.len());
            self.x.drain(..cut);
            self.x_base += cut as u64;
        }
        let lc = (self.cfg.params.left_context * self.sub) as u64;
        let keep_mel = self.stt.saturating_sub(lc);
        if keep_mel > self.mel_base {
            let cut = ((keep_mel - self.mel_base) as usize).min(self.mel.len() / self.n_mels);
            self.mel.drain(..cut * self.n_mels);
            self.mel_base += cut as u64;
        }
    }

    /// Feed mono samples in [-1, 1] at 16 kHz.
    pub fn feed(&mut self, model: &Sortformer, fe: &Frontend, ops: &mut dyn Ops, plan: &SfPlan, par: &dyn Parallel, pcm: &[f32]) -> Result<Update, EngineError> {
        if self.flushed {
            return Err(EngineError::Failed(String::from("diarize: the stream was flushed; reset it first")));
        }
        let p = self.cfg.params;
        let sub = self.sub as u64;
        let full = p.chunk_len as u64 * sub;
        let rc = p.right_context as u64 * sub;
        let mut up = Update { first_frame: self.frames_out, ..Update::default() };
        // A long feed goes in pieces of about a chunk, so the PCM tail and
        // pending mel stay small; full chunks run as soon as they can either
        // way, so the pieces change nothing.
        let piece = (full as usize * self.hop).max(1);
        let mut avail = self.avail();
        for part in pcm.chunks(piece) {
            fe.preemphasize(part, self.prev, &mut self.x);
            if let Some(&last) = part.last() {
                self.prev = Some(last);
            }
            self.n_samples += part.len() as u64;
            avail = self.avail();
            self.extend_mel(fe, avail, usize::MAX, par);
            while self.stt + full + rc <= avail {
                let (stt, end) = (self.stt, self.stt + full);
                self.run_chunk(model, ops, plan, stt, end, rc, &mut up)?;
            }
            self.prune();
        }
        if let Mode::OnFeed { min_chunk } = self.cfg.mode {
            if avail >= self.stt + rc {
                let frames = (avail - rc - self.stt) / sub;
                if frames > 0 && frames >= min_chunk as u64 {
                    let (stt, end) = (self.stt, self.stt + frames * sub);
                    self.run_chunk(model, ops, plan, stt, end, rc, &mut up)?;
                }
            }
        }
        self.prune();
        self.close_pieces(&mut up);
        up.committed_ms = self.committed_ms();
        Ok(up)
    }

    /// End of audio: run what remains as batch inference would, and close
    /// every turn.
    pub fn flush(&mut self, model: &Sortformer, fe: &Frontend, ops: &mut dyn Ops, plan: &SfPlan, par: &dyn Parallel) -> Result<Update, EngineError> {
        let mut up = Update { first_frame: self.frames_out, ..Update::default() };
        if self.flushed {
            up.committed_ms = self.committed_ms();
            return Ok(up);
        }
        let n = self.n_samples as usize;
        // The batch frame count: the centered STFT's n / hop + 1 frames,
        // less the last (see `Frontend::n_frames`).
        let total = fe.n_frames(n) as u64;
        self.extend_mel(fe, total, n, par);
        let p = self.cfg.params;
        let sub = self.sub as u64;
        while self.stt < total {
            let stt = self.stt;
            let end = (stt + p.chunk_len as u64 * sub).min(total);
            let ro = (p.right_context as u64 * sub).min(total - end);
            self.run_chunk(model, ops, plan, stt, end, ro, &mut up)?;
        }
        self.flushed = true;
        // Close every open turn at the end.
        let end = self.frames_out;
        for k in 0..self.n_spk {
            if let Some(o) = self.open[k].take() {
                up.turns.push(self.turn(o, end, k, false));
            }
        }
        up.turns.sort_by_key(|t| (t.t0_ms, t.slot));
        up.committed_ms = self.committed_ms();
        Ok(up)
    }

    /// Run the chunk of mel frames `[stt, end)` with `ro` frames of right
    /// context, and commit its frames.
    fn run_chunk(&mut self, model: &Sortformer, ops: &mut dyn Ops, plan: &SfPlan, stt: u64, end: u64, ro: u64, up: &mut Update) -> Result<(), EngineError> {
        let p = self.cfg.params;
        let sub = self.sub as u64;
        let lo = (p.left_context as u64 * sub).min(stt);
        let a = stt - lo;
        let b = end + ro;
        if a < self.mel_base || b > self.mel_end() {
            return Err(EngineError::Failed(String::from("diarize: mel frames missing")));
        }
        let n_mel = (b - a) as usize;
        let off = (a - self.mel_base) as usize * self.n_mels;
        let embs = model.pre_encode(ops, plan, &self.mel[off..off + n_mel * self.n_mels], n_mel)?;
        let d = self.d;
        let t_chunk = embs.len() / d;
        // NeMo: lc = round(left / 8), rc = ceil(right / 8).
        let lc = ((lo + sub / 2) / sub) as usize;
        let rc = ((ro + sub - 1) / sub) as usize;
        let chunk_len = ((end - stt + sub - 1) / sub) as usize;
        if t_chunk != lc + chunk_len + rc {
            return Err(EngineError::Failed(format!("diarize: chunk of {} frames, expected {}", t_chunk, lc + chunk_len + rc)));
        }
        let mut emb = Vec::new();
        self.state.assemble(&embs, model.xscale, &mut emb);
        let t = emb.len() / d;
        let mut preds = vec![0.0f32; t * self.n_spk];
        model.forward(ops, plan, &emb, t, &mut preds)?;
        let chunk_preds = self.state.update(&p, &embs, &preds, lc, rc);
        self.stt = end;
        self.commit(&chunk_preds, up);
        Ok(())
    }

    fn turn(&self, o: Open, end: u64, slot: usize, open: bool) -> Turn {
        let ms = self.frame_ms() as i64;
        Turn { t0_ms: o.start as i64 * ms, t1_ms: end as i64 * ms, slot: slot as u32, p: (o.sum / o.n.max(1) as f64) as f32, open }
    }

    /// Append committed frames' probabilities and the turns that end in them.
    fn commit(&mut self, probs: &[f32], up: &mut Update) {
        let ns = self.n_spk;
        let frames = probs.len() / ns;
        for i in 0..frames {
            let f = self.frames_out + i as u64;
            for k in 0..ns {
                let v = probs[i * ns + k];
                if v > self.cfg.threshold {
                    match &mut self.open[k] {
                        Some(o) => {
                            o.sum += v as f64;
                            o.n += 1;
                        }
                        None => self.open[k] = Some(Open { start: f, sum: v as f64, n: 1 }),
                    }
                } else if let Some(o) = self.open[k].take() {
                    up.turns.push(self.turn(o, f, k, false));
                }
            }
        }
        self.frames_out += frames as u64;
        up.probs.extend_from_slice(probs);
    }

    /// Report turns still running at the commit point, as open.
    fn close_pieces(&mut self, up: &mut Update) {
        let end = self.frames_out;
        for k in 0..self.n_spk {
            if let Some(o) = self.open[k] {
                up.turns.push(self.turn(o, end, k, true));
            }
        }
        up.turns.sort_by_key(|t| (t.t0_ms, t.slot));
    }

    /// The stream's state as bytes (see the module docs).
    pub fn snapshot(&self) -> Vec<u8> {
        let mut w = Vec::with_capacity(1 << 20);
        w.extend_from_slice(MAGIC);
        put_u32(&mut w, SNAPSHOT_VERSION);
        put_u64(&mut w, self.model_id);
        put_cfg(&mut w, &self.cfg);
        put_u64(&mut w, self.n_spk as u64);
        put_u64(&mut w, self.d as u64);
        put_u64(&mut w, self.n_samples);
        match self.prev {
            Some(v) => {
                w.push(1);
                put_u32(&mut w, v.to_bits());
            }
            None => {
                w.push(0);
                put_u32(&mut w, 0);
            }
        }
        put_u64(&mut w, self.x_base);
        put_u64(&mut w, self.x.len() as u64);
        for &v in &self.x {
            put_u64(&mut w, v.to_bits());
        }
        put_u64(&mut w, self.mel_base);
        put_f32s(&mut w, &self.mel);
        put_u64(&mut w, self.stt);
        put_u64(&mut w, self.frames_out);
        w.push(self.flushed as u8);
        let s = &self.state;
        put_f32s(&mut w, &s.spkcache);
        put_f32s(&mut w, &s.spkcache_preds);
        put_f32s(&mut w, &s.fifo);
        put_f32s(&mut w, &s.fifo_preds);
        put_f32s(&mut w, &s.mean_sil_emb);
        put_u64(&mut w, s.n_sil_frames);
        w.push(s.compressed as u8);
        for o in &self.open {
            match o {
                Some(o) => {
                    w.push(1);
                    put_u64(&mut w, o.start);
                    put_u64(&mut w, o.sum.to_bits());
                    put_u64(&mut w, o.n);
                }
                None => w.push(0),
            }
        }
        w
    }

    /// Continue from a snapshot taken on the same model with the same
    /// settings.
    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), String> {
        let mut r = Reader { b: bytes, at: 0 };
        if r.take(4)? != MAGIC {
            return Err(String::from("not a diarizer snapshot"));
        }
        let v = r.u32()?;
        if v != SNAPSHOT_VERSION {
            return Err(format!("snapshot version {} (this build reads {})", v, SNAPSHOT_VERSION));
        }
        if r.u64()? != self.model_id {
            return Err(String::from("snapshot was taken with a different model"));
        }
        let cfg = get_cfg(&mut r)?;
        if cfg != self.cfg {
            return Err(String::from("snapshot was taken with different diarizer settings"));
        }
        if r.u64()? != self.n_spk as u64 || r.u64()? != self.d as u64 {
            return Err(String::from("snapshot shape does not match the model"));
        }
        let mut s = self.clone_empty();
        s.n_samples = r.u64()?;
        let has_prev = r.take(1)?[0] == 1;
        let pv = f32::from_bits(r.u32()?);
        s.prev = if has_prev { Some(pv) } else { None };
        s.x_base = r.u64()?;
        let nx = r.u64()? as usize;
        if nx > bytes.len() / 8 {
            return Err(String::from("snapshot truncated"));
        }
        s.x = Vec::with_capacity(nx);
        for _ in 0..nx {
            s.x.push(f64::from_bits(r.u64()?));
        }
        s.mel_base = r.u64()?;
        s.mel = r.f32s()?;
        s.stt = r.u64()?;
        s.frames_out = r.u64()?;
        s.flushed = r.take(1)?[0] == 1;
        s.state.spkcache = r.f32s()?;
        s.state.spkcache_preds = r.f32s()?;
        s.state.fifo = r.f32s()?;
        s.state.fifo_preds = r.f32s()?;
        s.state.mean_sil_emb = r.f32s()?;
        s.state.n_sil_frames = r.u64()?;
        s.state.compressed = r.take(1)?[0] == 1;
        for k in 0..s.n_spk {
            s.open[k] = if r.take(1)?[0] == 1 { Some(Open { start: r.u64()?, sum: f64::from_bits(r.u64()?), n: r.u64()? }) } else { None };
        }
        if r.at != bytes.len() || s.mel.len() % s.n_mels != 0 || s.state.mean_sil_emb.len() != s.d || s.state.spkcache.len() % s.d != 0 || s.state.fifo.len() % s.d != 0 {
            return Err(String::from("snapshot is malformed"));
        }
        *self = s;
        Ok(())
    }
}

fn put_u32(w: &mut Vec<u8>, v: u32) {
    w.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(w: &mut Vec<u8>, v: u64) {
    w.extend_from_slice(&v.to_le_bytes());
}

fn put_f32s(w: &mut Vec<u8>, v: &[f32]) {
    put_u64(w, v.len() as u64);
    for &x in v {
        put_u32(w, x.to_bits());
    }
}

fn put_cfg(w: &mut Vec<u8>, c: &Config) {
    match c.mode {
        Mode::OnFeed { min_chunk } => {
            put_u32(w, 1);
            put_u64(w, min_chunk as u64);
        }
        Mode::FixedGrid => {
            put_u32(w, 2);
            put_u64(w, 0);
        }
    }
    put_u32(w, c.threshold.to_bits());
    let p = &c.params;
    for v in [p.chunk_len, p.left_context, p.right_context, p.fifo_len, p.spkcache_len, p.update_period, p.sil_frames_per_spk] {
        put_u64(w, v as u64);
    }
    for v in [p.pred_score_threshold, p.scores_boost_latest, p.sil_threshold, p.strong_boost_rate, p.weak_boost_rate, p.min_pos_scores_rate] {
        put_u32(w, v.to_bits());
    }
}

fn get_cfg(r: &mut Reader) -> Result<Config, String> {
    let tag = r.u32()?;
    let mc = r.u64()? as usize;
    let mode = match tag {
        1 => Mode::OnFeed { min_chunk: mc },
        2 => Mode::FixedGrid,
        _ => return Err(String::from("snapshot has an unknown mode")),
    };
    let threshold = f32::from_bits(r.u32()?);
    let mut u = [0usize; 7];
    for v in u.iter_mut() {
        *v = r.u64()? as usize;
    }
    let mut f = [0f32; 6];
    for v in f.iter_mut() {
        *v = f32::from_bits(r.u32()?);
    }
    Ok(Config {
        mode,
        threshold,
        params: StreamParams {
            chunk_len: u[0],
            left_context: u[1],
            right_context: u[2],
            fifo_len: u[3],
            spkcache_len: u[4],
            update_period: u[5],
            sil_frames_per_spk: u[6],
            pred_score_threshold: f[0],
            scores_boost_latest: f[1],
            sil_threshold: f[2],
            strong_boost_rate: f[3],
            weak_boost_rate: f[4],
            min_pos_scores_rate: f[5],
        },
    })
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.at + n > self.b.len() {
            return Err(String::from("snapshot truncated"));
        }
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let s = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Ok(u64::from_le_bytes(a))
    }
    fn f32s(&mut self) -> Result<Vec<f32>, String> {
        let n = self.u64()? as usize;
        if n > self.b.len() / 4 {
            return Err(String::from("snapshot truncated"));
        }
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(f32::from_bits(self.u32()?));
        }
        Ok(v)
    }
}
