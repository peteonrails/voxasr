//! Whisper decoding: a translation of whisper.cpp v1.8.3's `whisper_full`
//! (`whisper_full_with_state`, `whisper_process_logits`,
//! `whisper_sample_token(_topk)`, `whisper_sequence_score`,
//! `whisper_lang_auto_detect_with_state`; MIT, ggml-org), so that a model
//! run through it makes the decisions whisper-rs does at the same
//! parameters: 30 s windows moved by timestamp tokens, the timestamp rules,
//! blank and non-speech suppression, temperature fallback on entropy and
//! log probability, the no-speech rule, greedy and beam search, the initial
//! prompt, and language detection.
//!
//! Sampling (temperatures above 0, and beam search, which whisper.cpp
//! samples) draws from `std::mt19937` through `std::discrete_distribution`
//! as libstdc++ 16 implements them (`generate_canonical` after P0952: two
//! 32-bit draws as one 64-bit integer, converted and divided by 2^64,
//! redrawn on 1.0), with the same seeds: decoder j > 0 is reseeded with j
//! on every call, decoder 0's generator lives as long as the state.
//!
//! The model is reached through [`Runner`]; this module holds no tensors.

use crate::ops::EngineError;
use crate::par::{Parallel, Slots};
use crate::whisper::{lang_id, lang_str, tokenize, Vocab, LANGUAGES};
use crate::whisper_mel::Mel;

const CHUNK_SIZE: i32 = 30;
const HISTORY_CONDITIONING_TEMP_CUTOFF: f32 = 0.5;
const MAX_DECODERS: usize = 8;
const DELTA_MIN: i32 = 10;

/// The model, as the decoder sees it.
pub trait Runner {
    /// Encode mel frames `[seek, seek + 2 n_ctx)` (zeros past the end) with
    /// `n_ctx` audio positions, and every layer's cross-attention keys and
    /// values; later `decode` calls attend to them.
    fn encode(&mut self, mel: &Mel, seek: usize, n_ctx: usize) -> Result<(), EngineError>;
    /// Run `tokens` at positions `n_past..` with self-attention cache `set`,
    /// writing the last token's logits to `logits`.
    fn decode(&mut self, set: usize, tokens: &[usize], n_past: usize, logits: &mut [f32]) -> Result<(), EngineError>;
    /// `decode`, also writing the logits of `tokens[row]` to `row_logits`.
    fn decode_also(&mut self, set: usize, tokens: &[usize], n_past: usize, logits: &mut [f32], row: usize, row_logits: &mut [f32]) -> Result<(), EngineError>;
    /// Make sure caches `0..n` exist.
    fn ensure_sets(&mut self, n: usize) -> Result<(), EngineError>;
    /// Copy cache `from`'s first `n` positions into cache `to`.
    fn copy_set(&mut self, from: usize, to: usize, n: usize) -> Result<(), EngineError>;
}

/// The model's sizes the decoding needs.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub n_audio_ctx: usize,
    pub n_text_ctx: usize,
    pub n_text_layer: usize,
    pub n_vocab: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    Greedy,
    BeamSearch,
}

/// whisper.cpp's `whisper_full_params`, the fields that change decoding.
#[derive(Clone, Debug)]
pub struct Params {
    pub strategy: Strategy,
    pub n_max_text_ctx: i32,
    pub offset_ms: i32,
    pub duration_ms: i32,
    pub translate: bool,
    pub no_context: bool,
    pub no_timestamps: bool,
    pub single_segment: bool,
    pub max_tokens: i32,
    pub audio_ctx: i32,
    pub initial_prompt: Option<Vec<u8>>,
    pub carry_initial_prompt: bool,
    /// None, "" or "auto": detect the language.
    pub language: Option<String>,
    pub detect_language: bool,
    pub suppress_blank: bool,
    pub suppress_nst: bool,
    pub temperature: f32,
    pub max_initial_ts: f32,
    pub length_penalty: f32,
    pub temperature_inc: f32,
    pub entropy_thold: f32,
    pub logprob_thold: f32,
    pub no_speech_thold: f32,
    /// `greedy.best_of` and `beam_search.beam_size`.
    pub best_of: i32,
    pub beam_size: i32,
    /// Not whisper.cpp's: record each greedy step's two most probable
    /// tokens in `Output::steps` (for near-tie analysis).
    pub trace: bool,
    /// Not whisper.cpp's default: false (the default) takes the no-speech
    /// probability from the start-of-transcript token's logits of each
    /// attempt's prompt pass, as OpenAI's `decoding.py` does (`sot_index`).
    /// true copies whisper.cpp 1.8.3, which reads row 0 of its logits
    /// buffer: after a prompt of several tokens (an initial prompt, the
    /// text carried from the last window, a multilingual task prompt) that
    /// row is stale, so silence with a prompt can be transcribed as "you".
    /// Only for parity runs against whisper.cpp.
    pub whisper_cpp_no_speech: bool,
}

impl Params {
    /// `whisper_full_default_params(strategy)`.
    pub fn defaults(strategy: Strategy) -> Params {
        Params {
            strategy,
            n_max_text_ctx: 16384,
            offset_ms: 0,
            duration_ms: 0,
            translate: false,
            no_context: true,
            no_timestamps: false,
            single_segment: false,
            max_tokens: 0,
            audio_ctx: 0,
            initial_prompt: None,
            carry_initial_prompt: false,
            language: Some(String::from("en")),
            detect_language: false,
            suppress_blank: true,
            suppress_nst: false,
            temperature: 0.0,
            max_initial_ts: 1.0,
            length_penalty: -1.0,
            temperature_inc: 0.2,
            entropy_thold: 2.4,
            logprob_thold: -1.0,
            no_speech_thold: 0.6,
            best_of: if strategy == Strategy::Greedy { 5 } else { -1 },
            beam_size: if strategy == Strategy::BeamSearch { 5 } else { -1 },
            trace: false,
            whisper_cpp_no_speech: false,
        }
    }

    /// whisper-rs's `FullParams::new(SamplingStrategy::Greedy { best_of })`.
    pub fn greedy(best_of: i32) -> Params {
        let mut p = Params::defaults(Strategy::Greedy);
        p.best_of = best_of;
        p
    }

    /// whisper-rs's `FullParams::new(SamplingStrategy::BeamSearch { beam_size, .. })`.
    pub fn beam(beam_size: i32) -> Params {
        let mut p = Params::defaults(Strategy::BeamSearch);
        p.beam_size = beam_size.max(1);
        p
    }
}

/// `whisper_token_data`, the fields whisper.cpp fills while decoding.
#[derive(Clone, Copy, Debug, Default)]
pub struct TokenData {
    pub id: usize,
    pub tid: usize,
    pub p: f32,
    pub plog: f32,
    pub pt: f32,
    pub ptsum: f32,
}

#[derive(Clone, Debug)]
pub struct Segment {
    /// Centiseconds (can be negative, as whisper.cpp's can).
    pub t0: i64,
    pub t1: i64,
    /// The tokens' bytes (not always valid UTF-8 at a segment's edges).
    pub text: Vec<u8>,
    pub tokens: Vec<TokenData>,
    pub no_speech_prob: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Output {
    pub segments: Vec<Segment>,
    /// The language decoded in (multilingual models), or detected.
    pub lang_id: i32,
    /// Windows whose decode the no-speech rule dropped (no segment comes
    /// from them), so a caller can tell an empty result that was judged
    /// silence from one where decoding produced nothing usable.
    pub no_speech_windows: usize,
    /// With `Params::trace`: every sampling step of every decoder.
    pub steps: Vec<StepTrace>,
    /// With `Params::trace`: every temperature tried, and why it was kept.
    pub attempts: Vec<AttemptTrace>,
}

/// One decode of a window at one temperature: the best decoder's numbers
/// and whether the fallback rule kept it.
#[derive(Clone, Copy, Debug)]
pub struct AttemptTrace {
    pub seek: i32,
    pub temperature: f32,
    pub best_decoder: usize,
    pub failed: bool,
    pub avg_logprob: f64,
    pub entropy: f64,
    pub no_speech_prob: f32,
    /// Both rules' values, whichever was used: OpenAI's (the
    /// start-of-transcript row) and whisper.cpp's (stale row 0).
    pub no_speech_sot: f32,
    pub no_speech_row0: f32,
    pub kept: bool,
}

/// One sampling step: where, and the two most probable tokens then.
#[derive(Clone, Copy, Debug)]
pub struct StepTrace {
    pub seek: i32,
    pub temperature: f32,
    pub step: i32,
    pub decoder: usize,
    pub chosen: usize,
    pub top: [(usize, f32); 2],
    /// The timestamp rule's two sides: the log of the summed timestamp
    /// probability and the best text token's log probability (text is
    /// masked when the first is larger).
    pub ts_logprob: f32,
    pub max_text_logprob: f32,
}

fn top2(lp: &[f32]) -> [(usize, f32); 2] {
    let mut t = [(0usize, f32::NEG_INFINITY); 2];
    for (i, &v) in lp.iter().enumerate() {
        if v > t[0].1 {
            t[1] = t[0];
            t[0] = (i, v);
        } else if v > t[1].1 {
            t[1] = (i, v);
        }
    }
    t
}

/// What persists between calls on one state, as in whisper.cpp's
/// `whisper_state`.
pub struct State {
    /// Decoder 0's generator (whisper.cpp seeds it once, with 0).
    pub rng0: Mt19937,
    /// The audio context of the last call (`exp_n_audio_ctx`; 0 = the model's).
    pub exp_n_audio_ctx: usize,
    pub lang_id: i32,
    prompt_past0: Vec<usize>,
    prompt_past1: Vec<usize>,
    /// Row 0 of whisper.cpp's logits buffer (`state->logits`), empty until
    /// a decode writes it. whisper.cpp keeps logits per batch row but a
    /// prompt pass writes only its last row, and its no-speech probability
    /// reads row 0: after a prompt of several tokens that is what the last
    /// one-row decode before it left there (zeros on a fresh state). It is
    /// carried here so `Params::whisper_cpp_no_speech` (parity runs) sees
    /// the same numbers; the default rule does not read it.
    logits_row0: Vec<f32>,
}

impl State {
    fn audio_ctx(&self, dims: &Dims) -> usize {
        if self.exp_n_audio_ctx > 0 { self.exp_n_audio_ctx } else { dims.n_audio_ctx }
    }
}

impl Default for State {
    fn default() -> Self {
        State { rng0: Mt19937::new(0), exp_n_audio_ctx: 0, lang_id: 0, prompt_past0: Vec::new(), prompt_past1: Vec::new(), logits_row0: Vec::new() }
    }
}

/// `std::mt19937`.
#[derive(Clone)]
pub struct Mt19937 {
    mt: [u32; 624],
    idx: usize,
}

impl Mt19937 {
    pub fn new(seed: u32) -> Mt19937 {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            mt[i] = 1_812_433_253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt19937 { mt, idx: 624 }
    }

    fn twist(&mut self) {
        for i in 0..624 {
            let y = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7fff_ffff);
            let mut v = self.mt[(i + 397) % 624] ^ (y >> 1);
            if y & 1 != 0 {
                v ^= 0x9908_b0df;
            }
            self.mt[i] = v;
        }
        self.idx = 0;
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.idx >= 624 {
            self.twist();
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// libstdc++ 16's `generate_canonical<double, 53>` on a 32-bit engine.
    fn canonical(&mut self) -> f64 {
        loop {
            let lo = self.next_u32() as u64;
            let hi = self.next_u32() as u64;
            let sum = lo | (hi << 32);
            let r = sum as f64 / 18_446_744_073_709_551_616.0;
            if r < 1.0 {
                return r;
            }
        }
    }
}

/// `std::discrete_distribution<int>(probs)` drawing once from `rng`.
fn discrete(probs: &[f32], rng: &mut Mt19937) -> usize {
    if probs.len() < 2 {
        return 0;
    }
    let mut sum = 0.0f64;
    for &p in probs {
        sum += p as f64;
    }
    let mut cp: Vec<f64> = Vec::with_capacity(probs.len());
    let mut acc = 0.0f64;
    for &p in probs {
        acc += p as f64 / sum;
        cp.push(acc);
    }
    let last = cp.len() - 1;
    cp[last] = 1.0;
    let u = rng.canonical();
    // std::lower_bound: the first cp >= u.
    cp.partition_point(|&c| c < u)
}

#[derive(Clone, Default)]
struct Sequence {
    tokens: Vec<TokenData>,
    result_len: i32,
    sum_logprobs_all: f64,
    sum_logprobs: f64,
    avg_logprobs: f64,
    entropy: f64,
    score: f64,
}

struct Decoder {
    seq: Sequence,
    seek_delta: i32,
    failed: bool,
    completed: bool,
    has_ts: bool,
    probs: Vec<f32>,
    logits: Vec<f32>,
    logprobs: Vec<f32>,
    rng: Mt19937,
    /// The self-attention cache this decoder uses.
    set: usize,
    /// The last `process_logits`'s timestamp rule (for traces).
    ts_rule: (f32, f32),
    /// `probs` holds every token's probability (else only the timestamps').
    probs_full: bool,
}

/// The non-speech tokens whisper.cpp suppresses with `suppress_nst`.
const NON_SPEECH: [&str; 55] = [
    "\"",
    "#",
    "(",
    ")",
    "*",
    "+",
    "/",
    ":",
    ";",
    "<",
    "=",
    ">",
    "@",
    "[",
    "\\",
    "]",
    "^",
    "_",
    "`",
    "{",
    "|",
    "}",
    "~",
    "\u{300c}",
    "\u{300d}",
    "\u{300e}",
    "\u{300f}",
    "<<",
    ">>",
    "<<<",
    ">>>",
    "--",
    "---",
    "-(",
    "-[",
    "('",
    "(\"",
    "((",
    "))",
    "(((",
    ")))",
    "[[",
    "]]",
    "{{",
    "}}",
    "\u{266a}\u{266a}",
    "\u{266a}\u{266a}\u{266a}",
    "\u{2669}",
    "\u{266a}",
    "\u{266b}",
    "\u{266c}",
    "\u{266d}",
    "\u{266e}",
    "\u{266f}",
    "",
];

/// `whisper_compute_logprobs`. The exponentials are computed on `par`'s
/// threads into `logprobs` and then summed in order, so the sum is
/// whisper.cpp's to the bit (a skipped -inf adds 0, which changes nothing).
fn compute_logprobs(logits: &[f32], logprobs: &mut [f32], par: &dyn Parallel) {
    let mut logit_max = f32::NEG_INFINITY;
    for &l in logits {
        if l > logit_max {
            logit_max = l;
        }
    }
    let n = logits.len();
    let per = 8192usize;
    let jobs = n.div_ceil(per);
    {
        let sizes: Vec<usize> = (0..jobs).map(|j| per.min(n - j * per)).collect();
        let slots = Slots::new(&mut logprobs[..n], &sizes);
        par.run(jobs, &|j| {
            let Some(out) = slots.take(j) else { return };
            let base = j * per;
            for (i, o) in out.iter_mut().enumerate() {
                let l = logits[base + i];
                *o = if l > f32::NEG_INFINITY { (l - logit_max).exp() } else { 0.0 };
            }
        });
    }
    let mut lse = 0.0f32;
    for &e in &logprobs[..n] {
        lse += e;
    }
    let lse = lse.ln() + logit_max;
    for i in 0..logits.len() {
        logprobs[i] = if logits[i] > f32::NEG_INFINITY { logits[i] - lse } else { f32::NEG_INFINITY };
    }
}

/// Softmax probability of `nosp` over raw `logits` (as `whisper_full`
/// computes it, and as `decoding.py` does: no logit filters applied).
fn no_speech_from(logits: &[f32], nosp: usize, par: &dyn Parallel) -> f32 {
    if logits[nosp] == f32::NEG_INFINITY {
        return 0.0;
    }
    let mut lp = vec![0.0f32; logits.len()];
    compute_logprobs(logits, &mut lp, par);
    lp[nosp].exp()
}

fn compute_probs(logits: &[f32], logprobs: &[f32], probs: &mut [f32]) {
    for i in 0..logits.len() {
        probs[i] = if logits[i] == f32::NEG_INFINITY { 0.0 } else { logprobs[i].exp() };
    }
}

fn max_of(v: &[f32]) -> f32 {
    // std::max_element: the first largest; NaN never compares larger.
    let mut m = v[0];
    for &x in &v[1..] {
        if m < x {
            m = x;
        }
    }
    m
}

/// `whisper_process_logits`: filters, then log-probabilities and probabilities.
/// `full`: compute every token's probability. A greedy step at
/// temperature 0 needs only the timestamps' and those of the tokens that
/// can be the most probable, which `sample_token` computes itself (the
/// same values, so the same choice).
fn process_logits(vocab: &Vocab, dims: &Dims, dec: &mut Decoder, raw: &[f32], p: &Params, temperature: f32, full: bool, par: &dyn Parallel) {
    let n = dims.n_vocab;
    let is_initial = dec.seq.tokens.is_empty();
    let logits = &mut dec.logits;
    logits.clear();
    logits.extend_from_slice(&raw[..n]);
    if temperature > 0.0 {
        for l in logits.iter_mut() {
            *l /= temperature;
        }
    }
    dec.probs.resize(n, 0.0);
    dec.logprobs.resize(n, 0.0);
    let ninf = f32::NEG_INFINITY;
    if p.suppress_blank && is_initial {
        logits[vocab.eot] = ninf;
        if let Some(sp) = vocab.id(b" ") {
            logits[sp] = ninf;
        }
    }
    logits[vocab.not] = ninf;
    if p.no_timestamps {
        for l in logits[vocab.beg..n].iter_mut() {
            *l = ninf;
        }
    }
    logits[vocab.sot] = ninf;
    logits[vocab.nosp] = ninf;
    logits[vocab.solm] = ninf;
    logits[vocab.translate] = ninf;
    logits[vocab.transcribe] = ninf;
    logits[vocab.prev] = ninf;
    for i in 0..LANGUAGES.len() {
        let t = vocab.lang_token(i);
        if t < n {
            logits[t] = ninf;
        }
    }
    if p.suppress_nst {
        for tok in NON_SPEECH {
            if tok.is_empty() {
                continue;
            }
            for s in [tok.as_bytes().to_vec(), [&b" "[..], tok.as_bytes()].concat()] {
                if let Some(id) = vocab.id(&s) {
                    logits[id] = ninf;
                }
            }
        }
        for s in [&b" -"[..], b" '"] {
            if let Some(id) = vocab.id(s) {
                logits[id] = ninf;
            }
        }
    }
    {
        let toks = &dec.seq.tokens;
        let last_was_ts = !toks.is_empty() && toks[toks.len() - 1].id >= vocab.beg;
        let penult_was_ts = toks.len() < 2 || toks[toks.len() - 2].id >= vocab.beg;
        if last_was_ts {
            if penult_was_ts {
                for l in logits[vocab.beg..n].iter_mut() {
                    *l = ninf;
                }
            } else {
                for l in logits[..vocab.eot].iter_mut() {
                    *l = ninf;
                }
            }
        }
    }
    if is_initial && p.max_initial_ts > 0.0 {
        let precision = CHUNK_SIZE as f32 / dims.n_audio_ctx as f32;
        let tid0 = (p.max_initial_ts / precision).round() as usize;
        for l in logits[(vocab.beg + tid0 + 1).min(n)..n].iter_mut() {
            *l = ninf;
        }
    }
    if dec.has_ts {
        let tid0 = (dec.seek_delta / 2).max(0) as usize;
        for l in logits[vocab.beg..(vocab.beg + tid0).min(n)].iter_mut() {
            *l = ninf;
        }
    }
    compute_logprobs(logits, &mut dec.logprobs, par);
    {
        let lp = &mut dec.logprobs;
        let mut ts_logprob = ninf;
        let lp_max = max_of(&lp[vocab.beg..n]);
        let mut lse = 0.0f32;
        for &v in &lp[vocab.beg..n] {
            if v > ninf {
                lse += (v - lp_max).exp();
            }
        }
        if lse > 0.0 {
            ts_logprob = lse.ln() + lp_max;
        }
        let max_text = max_of(&lp[..vocab.beg]);
        dec.ts_rule = (ts_logprob, max_text);
        if ts_logprob > max_text {
            for i in 0..vocab.beg {
                logits[i] = ninf;
                lp[i] = ninf;
            }
        }
    }
    if full {
        compute_probs(logits, &dec.logprobs, &mut dec.probs);
    } else {
        compute_probs(&logits[vocab.beg..n], &dec.logprobs[vocab.beg..n], &mut dec.probs[vocab.beg..n]);
    }
    dec.probs_full = full;
}

/// `whisper_sample_token`: the most probable token (`best`) or a sample.
fn sample_token(vocab: &Vocab, dims: &Dims, dec: &mut Decoder, best: bool) -> TokenData {
    let n = dims.n_vocab;
    let mut r = TokenData::default();
    {
        let mut sum_ts = 0.0f64;
        let mut max_ts = 0.0f64;
        for i in vocab.beg..n {
            let pr = dec.probs[i];
            if pr == f32::NEG_INFINITY {
                continue;
            }
            sum_ts += pr as f64;
            if max_ts < pr as f64 {
                max_ts = pr as f64;
                r.tid = i;
            }
        }
        r.pt = (max_ts / (sum_ts + 1e-10)) as f32;
        r.ptsum = sum_ts as f32;
    }
    if best && !dec.probs_full {
        // The first most probable token: only tokens within 1e-3 of the
        // largest log probability can round to the largest probability;
        // every other one is strictly less probable.
        let mut mlp = f32::NEG_INFINITY;
        for &v in &dec.logprobs[..n] {
            if v > mlp {
                mlp = v;
            }
        }
        for i in 0..n {
            let lp = dec.logprobs[i];
            if lp < mlp - 1e-3 {
                continue;
            }
            let pr = if dec.logits[i] == f32::NEG_INFINITY { 0.0 } else { lp.exp() };
            if r.p < pr {
                r.id = i;
                r.p = pr;
                r.plog = lp;
            }
        }
    } else if best {
        for i in 0..n {
            if r.p < dec.probs[i] {
                r.id = i;
                r.p = dec.probs[i];
                r.plog = dec.logprobs[i];
            }
        }
    } else {
        r.id = discrete(&dec.probs[..n], &mut dec.rng);
        r.p = dec.probs[r.id];
        r.plog = dec.logprobs[r.id];
    }
    if r.id >= vocab.beg {
        r.tid = r.id;
        r.pt = r.p;
    }
    r
}

/// `whisper_sample_token_topk`: k draws from the distribution (whisper.cpp
/// samples its beam candidates).
fn sample_topk(vocab: &Vocab, dims: &Dims, dec: &mut Decoder, k: usize) -> Vec<TokenData> {
    let n = dims.n_vocab;
    let mut tid = vocab.beg;
    let (pt, ptsum);
    {
        let mut sum_ts = 0.0f64;
        let mut max_ts = 0.0f64;
        for i in vocab.beg..n {
            let pr = dec.probs[i];
            if pr == f32::NEG_INFINITY {
                continue;
            }
            sum_ts += pr as f64;
            if max_ts < pr as f64 {
                max_ts = pr as f64;
                tid = i;
            }
        }
        pt = (max_ts / (sum_ts + 1e-10)) as f32;
        ptsum = sum_ts as f32;
    }
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        let id = discrete(&dec.probs[..n], &mut dec.rng);
        let mut t = TokenData { id, tid, p: dec.probs[id], plog: dec.logprobs[id], pt, ptsum };
        if id >= vocab.beg {
            t.tid = id;
            t.pt = t.p;
        }
        out.push(t);
    }
    out
}

/// `whisper_sequence_score`.
fn sequence_score(p: &Params, s: &mut Sequence) {
    if s.result_len == 0 {
        return;
    }
    let mut result = 0.0f64;
    for i in 0..s.result_len as usize {
        result += s.tokens[i].plog as f64;
    }
    s.sum_logprobs = result;
    s.avg_logprobs = result / s.result_len as f64;
    let mut penalty = s.result_len as f64;
    if p.length_penalty > 0.0 {
        penalty = ((5.0 + penalty) / 6.0).powf(p.length_penalty as f64);
    }
    s.score = result / penalty;
    let n = 32i32;
    let mut counts: Vec<(usize, i32)> = Vec::new();
    let mut cnt = 0;
    for i in (s.result_len - n).max(0)..s.result_len {
        let id = s.tokens[i as usize].id;
        match counts.iter_mut().find(|c| c.0 == id) {
            Some(c) => c.1 += 1,
            None => counts.push((id, 1)),
        }
        cnt += 1;
    }
    // std::map iterates by token id.
    counts.sort_by_key(|c| c.0);
    let mut entropy = 0.0f64;
    for &(_, c) in &counts {
        let pr = c as f64 / cnt as f64;
        entropy -= pr * pr.ln();
    }
    s.entropy = entropy;
}

/// Why `full` failed, with whisper.cpp's return code.
#[derive(Debug)]
pub enum FullError {
    Engine(EngineError),
    /// whisper.cpp's negative return code and its message.
    Failed(i32, String),
}

impl From<EngineError> for FullError {
    fn from(e: EngineError) -> FullError {
        FullError::Engine(e)
    }
}

impl std::fmt::Display for FullError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FullError::Engine(e) => write!(f, "{}", e),
            FullError::Failed(c, m) => write!(f, "{} ({})", m, c),
        }
    }
}

/// `whisper_lang_auto_detect_with_state` at offset 0: the most likely
/// language and every language's probability (indexed by language id).
pub fn lang_detect(r: &mut dyn Runner, vocab: &Vocab, dims: &Dims, st: &mut State, mel: &Mel) -> Result<(usize, Vec<f32>), FullError> {
    if mel.n_len_org == 0 {
        return Err(FullError::Failed(-2, String::from("offset past the end of the audio")));
    }
    r.encode(mel, 0, st.audio_ctx(dims))?;
    let mut logits = vec![0.0f32; dims.n_vocab];
    r.decode(0, &[vocab.sot], 0, &mut logits)?;
    st.logits_row0.clone_from(&logits);
    let mut ids: Vec<(f64, usize)> = Vec::with_capacity(LANGUAGES.len());
    for &(_, id, _) in LANGUAGES.iter() {
        let t = vocab.lang_token(id);
        ids.push((if t < logits.len() { logits[t] as f64 } else { f64::NEG_INFINITY }, id));
    }
    ids.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let max = ids[0].0;
    let mut sum = 0.0f64;
    for e in ids.iter_mut() {
        e.0 = (e.0 - max).exp();
        sum += e.0;
    }
    let mut probs = vec![0.0f32; LANGUAGES.len()];
    for e in ids.iter_mut() {
        e.0 /= sum;
        probs[e.1] = e.0 as f32;
    }
    Ok((ids[0].1, probs))
}

struct Candidate {
    decoder_idx: usize,
    seek_delta: i32,
    has_ts: bool,
    seq: Sequence,
}

/// `whisper_full_with_state` over a computed spectrogram.
/// `par` runs the vocabulary-wide exponentials of each step.
pub fn full(r: &mut dyn Runner, vocab: &Vocab, dims: &Dims, st: &mut State, params: &Params, mel: &Mel, par: &dyn Parallel) -> Result<Output, FullError> {
    let mut p = params.clone();
    let mut out = Output { segments: Vec::new(), lang_id: st.lang_id, no_speech_windows: 0, steps: Vec::new(), attempts: Vec::new() };
    let auto = match &p.language {
        None => true,
        Some(l) => l.is_empty() || l == "auto",
    };
    let mut encoded_window = None;
    if auto || p.detect_language {
        let (id, _probs) = lang_detect(r, vocab, dims, st, mel)?;
        st.lang_id = id as i32;
        out.lang_id = id as i32;
        p.language = lang_str(id).map(String::from);
        if p.detect_language {
            return Ok(out);
        }
        // Detection used the previous call's audio context, before run applies p.audio_ctx.
        encoded_window = Some((0, st.audio_ctx(dims)));
    }
    let seek_start = p.offset_ms / 10;
    let seek_end = if p.duration_ms == 0 { mel.n_len_org as i32 } else { seek_start + p.duration_ms / 10 };
    if seek_end < seek_start + DELTA_MIN {
        return Ok(out);
    }
    let mut temperatures: Vec<f32> = Vec::new();
    if p.temperature_inc > 0.0 {
        let mut t = p.temperature;
        while t < 1.0f32 + 1e-6f32 {
            temperatures.push(t);
            t += p.temperature_inc;
        }
    } else {
        temperatures.push(p.temperature);
    }
    let n_decoders = match p.strategy {
        Strategy::Greedy => p.best_of,
        Strategy::BeamSearch => p.best_of.max(p.beam_size),
    }
    .max(1) as usize;
    if n_decoders > MAX_DECODERS {
        return Err(FullError::Failed(-4, format!("too many decoders requested ({}), max = {}", n_decoders, MAX_DECODERS)));
    }
    r.ensure_sets(n_decoders)?;
    let n = dims.n_vocab;
    let mut decoders: Vec<Decoder> = Vec::with_capacity(n_decoders);
    for j in 0..n_decoders {
        let rng = if j == 0 { st.rng0.clone() } else { Mt19937::new(j as u32) };
        decoders.push(Decoder {
            seq: Sequence::default(),
            seek_delta: 0,
            failed: false,
            completed: false,
            has_ts: false,
            probs: vec![0.0; n],
            logits: vec![0.0; n],
            logprobs: vec![0.0; n],
            rng,
            set: j,
            ts_rule: (0.0, 0.0),
            probs_full: true,
        });
    }
    let r_out = run(r, vocab, dims, st, &mut p, mel, encoded_window, seek_start, seek_end, &temperatures, &mut decoders, &mut out, par);
    st.rng0 = decoders[0].rng.clone();
    r_out?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run(
    r: &mut dyn Runner,
    vocab: &Vocab,
    dims: &Dims,
    st: &mut State,
    p: &mut Params,
    mel: &Mel,
    mut encoded_window: Option<(i32, usize)>,
    seek_start: i32,
    seek_end: i32,
    temperatures: &[f32],
    decoders: &mut [Decoder],
    out: &mut Output,
    par: &dyn Parallel,
) -> Result<(), FullError> {
    let n = dims.n_vocab;
    if p.no_context {
        st.prompt_past0.clear();
        st.prompt_past1.clear();
    }
    let max_prompt_ctx = (p.n_max_text_ctx).min(dims.n_text_ctx as i32 / 2);
    if let Some(text) = &p.initial_prompt {
        let toks = tokenize(vocab, text);
        if !toks.is_empty() {
            if p.carry_initial_prompt {
                if st.prompt_past0.is_empty() {
                    let max_tokens = (max_prompt_ctx - 1).max(1) as usize;
                    let nt = toks.len().min(max_tokens);
                    st.prompt_past0 = toks[toks.len() - nt..].to_vec();
                }
            } else {
                let k = toks.len();
                st.prompt_past1.extend_from_slice(&toks);
                let len = st.prompt_past1.len();
                st.prompt_past1.rotate_left(len - k);
            }
        }
    }
    if p.audio_ctx > dims.n_audio_ctx as i32 {
        return Err(FullError::Failed(-5, format!("audio_ctx is larger than the maximum allowed ({} > {})", p.audio_ctx, dims.n_audio_ctx)));
    }
    st.exp_n_audio_ctx = p.audio_ctx.max(0) as usize;
    let n_ctx = st.audio_ctx(dims);

    let mut prompt_init = vec![vocab.sot];
    if vocab.is_multilingual() {
        let lid = p.language.as_deref().and_then(lang_id).map(|i| i as i32).unwrap_or(-1);
        st.lang_id = lid;
        out.lang_id = lid;
        prompt_init.push((vocab.sot as i64 + 1 + lid as i64) as usize);
        prompt_init.push(if p.translate { vocab.translate } else { vocab.transcribe });
    }
    let is_distil = dims.n_text_layer == 2 && dims.n_vocab != 51866;
    if is_distil && !p.no_timestamps {
        p.no_timestamps = true;
    }
    if p.no_timestamps {
        prompt_init.push(vocab.not);
    }

    let mut seek = seek_start;
    let mut prompt: Vec<usize> = Vec::with_capacity(dims.n_text_ctx);
    let mut raw = vec![0.0f32; n];
    let mut sot_logits = vec![0.0f32; n];
    let beg = vocab.beg;
    loop {
        if seek + DELTA_MIN >= seek_end {
            break;
        }
        // The first window can still use the cross-attention keys and values from detection.
        if encoded_window.take() != Some((seek, n_ctx)) {
            r.encode(mel, seek as usize, n_ctx)?;
        }
        if seek > seek_start && seek + 500 >= seek_end {
            st.prompt_past0.clear();
            st.prompt_past1.clear();
        }
        let mut best_decoder_id = 0usize;
        let mut no_speech_prob = 0.0f32;
        let mut ns_pair: (f32, f32);
        for (it, &t_cur) in temperatures.iter().enumerate() {
            let n_cur = match p.strategy {
                Strategy::Greedy => {
                    if t_cur > 0.0 {
                        p.best_of
                    } else {
                        1
                    }
                }
                Strategy::BeamSearch => {
                    if t_cur > 0.0 {
                        p.best_of
                    } else {
                        p.beam_size
                    }
                }
            }
            .max(1) as usize;
            for d in decoders[..n_cur].iter_mut() {
                d.seq = Sequence { sum_logprobs: f64::NEG_INFINITY, avg_logprobs: f64::NEG_INFINITY, score: f64::NEG_INFINITY, ..Sequence::default() };
                d.seek_delta = 100 * CHUNK_SIZE;
                d.failed = false;
                d.completed = false;
                d.has_ts = false;
            }
            prompt.clear();
            if p.n_max_text_ctx > 0 && t_cur < HISTORY_CONDITIONING_TEMP_CUTOFF {
                let can0 = p.carry_initial_prompt && !st.prompt_past0.is_empty();
                let can1 = !st.prompt_past1.is_empty();
                if max_prompt_ctx > 0 && (can0 || can1) {
                    prompt.push(vocab.prev);
                    let mut n_take0 = 0;
                    if can0 {
                        n_take0 = st.prompt_past0.len();
                        prompt.extend_from_slice(&st.prompt_past0);
                    }
                    let n_take1 = ((max_prompt_ctx as i64 - n_take0 as i64 - 1).max(0) as usize).min(st.prompt_past1.len());
                    let l1 = st.prompt_past1.len();
                    prompt.extend_from_slice(&st.prompt_past1[l1 - n_take1..]);
                }
            }
            prompt.extend_from_slice(&prompt_init);
            let s0 = decoders[0].set;
            let sot_index = prompt.len() - prompt_init.len();
            let want_sot = !p.whisper_cpp_no_speech || p.trace;
            if want_sot && sot_index + 1 != prompt.len() {
                r.decode_also(s0, &prompt, 0, &mut raw, sot_index, &mut sot_logits)?;
            } else {
                r.decode(s0, &prompt, 0, &mut raw)?;
                if want_sot {
                    sot_logits[..n].copy_from_slice(&raw[..n]);
                }
            }
            if prompt.len() == 1 {
                st.logits_row0.clear();
                st.logits_row0.extend_from_slice(&raw[..n]);
            }
            let ns_sot = if want_sot { no_speech_from(&sot_logits[..n], vocab.nosp, par) } else { f32::NAN };
            let ns_row0 = if p.whisper_cpp_no_speech || p.trace {
                // Row 0 of whisper.cpp's logits buffer (see `State`).
                let row0: Vec<f32> = if st.logits_row0.len() == n { st.logits_row0.clone() } else { vec![0.0f32; n] };
                no_speech_from(&row0, vocab.nosp, par)
            } else {
                f32::NAN
            };
            no_speech_prob = if p.whisper_cpp_no_speech { ns_row0 } else { ns_sot };
            ns_pair = (ns_sot, ns_row0);
            let full = !(p.strategy == Strategy::Greedy && t_cur < 1e-6);
            process_logits(vocab, dims, &mut decoders[0], &raw, p, t_cur, full, par);
            for j in 1..n_cur {
                let (head, tail) = decoders.split_at_mut(j);
                let d0 = &head[0];
                let dj = &mut tail[0];
                r.copy_set(d0.set, dj.set, prompt.len())?;
                dj.probs.clone_from(&d0.probs);
                dj.logits.clone_from(&d0.logits);
                dj.logprobs.clone_from(&d0.logprobs);
            }
            let n_max = dims.n_text_ctx as i32 / 2 - 4;
            let mut i = 0i32;
            while i < n_max {
                let mut candidates: Vec<Candidate> = Vec::new();
                for j in 0..n_cur {
                    let d = &mut decoders[j];
                    if d.completed || d.failed {
                        continue;
                    }
                    match p.strategy {
                        Strategy::Greedy => {
                            let t = sample_token(vocab, dims, d, t_cur < 1e-6);
                            if p.trace {
                                out.steps.push(StepTrace {
                                    seek,
                                    temperature: t_cur,
                                    step: i,
                                    decoder: j,
                                    chosen: t.id,
                                    top: top2(&d.logprobs),
                                    ts_logprob: d.ts_rule.0,
                                    max_text_logprob: d.ts_rule.1,
                                });
                            }
                            d.seq.tokens.push(t);
                            d.seq.sum_logprobs_all += t.plog as f64;
                        }
                        Strategy::BeamSearch => {
                            let toks = sample_topk(vocab, dims, d, p.beam_size.max(1) as usize);
                            for t in toks {
                                let mut seq = d.seq.clone();
                                seq.tokens.push(t);
                                seq.sum_logprobs_all += t.plog as f64;
                                candidates.push(Candidate { decoder_idx: j, seek_delta: d.seek_delta, has_ts: d.has_ts, seq });
                            }
                        }
                    }
                }
                if p.strategy == Strategy::BeamSearch {
                    candidates.sort_by(|a, b| {
                        if a.seq.sum_logprobs_all != b.seq.sum_logprobs_all {
                            b.seq.sum_logprobs_all.partial_cmp(&a.seq.sum_logprobs_all).unwrap_or(std::cmp::Ordering::Equal)
                        } else {
                            a.decoder_idx.cmp(&b.decoder_idx)
                        }
                    });
                    // Each active decoder takes the next candidate; caches follow.
                    let mut src_of: Vec<Option<usize>> = vec![None; n_cur];
                    let mut cur_c = 0usize;
                    for j in 0..n_cur {
                        if decoders[j].completed || decoders[j].failed {
                            continue;
                        }
                        if cur_c >= candidates.len() {
                            cur_c = 0;
                        }
                        let c = cur_c;
                        cur_c += 1;
                        while candidates.len() > cur_c && i > 0 && candidates[cur_c].seq.tokens.len() == candidates[c].seq.tokens.len() && seq_equal(&candidates[cur_c].seq, &candidates[c].seq) {
                            cur_c += 1;
                        }
                        let cand = &candidates[c];
                        decoders[j].seek_delta = cand.seek_delta;
                        decoders[j].has_ts = cand.has_ts;
                        decoders[j].seq = cand.seq.clone();
                        src_of[j] = Some(cand.decoder_idx);
                    }
                    reassign_sets(r, decoders, &src_of, prompt.len() + i as usize)?;
                }
                for j in 0..n_cur {
                    let d = &mut decoders[j];
                    if d.completed || d.failed {
                        continue;
                    }
                    let token = *d.seq.tokens.last().unwrap();
                    if token.id > beg {
                        let seek_delta_new = 2 * (token.id - beg) as i32;
                        if d.has_ts && d.seek_delta > seek_delta_new && d.seq.result_len < i {
                            d.failed = true;
                            continue;
                        }
                        d.seek_delta = seek_delta_new;
                        d.seq.result_len = i + 1;
                        d.has_ts = true;
                    }
                    if token.id == vocab.eot || (p.max_tokens > 0 && i >= p.max_tokens) || (d.has_ts && seek + d.seek_delta + DELTA_MIN >= seek_end) {
                        if d.seq.result_len == 0 && !p.no_timestamps {
                            if seek + d.seek_delta + DELTA_MIN >= seek_end {
                                d.seq.result_len = i + 1;
                            } else {
                                d.failed = true;
                                continue;
                            }
                        }
                        if p.single_segment || p.no_timestamps {
                            d.seq.result_len = i + 1;
                            d.seek_delta = 100 * CHUNK_SIZE;
                        }
                        d.completed = true;
                        continue;
                    }
                    if i == n_max - 1 && (d.seq.result_len == 0 || d.seek_delta < 100 * CHUNK_SIZE / 2) {
                        d.failed = true;
                        continue;
                    }
                }
                if decoders[..n_cur].iter().all(|d| d.completed || d.failed) {
                    break;
                }
                let n_past = prompt.len() + i as usize;
                // whisper.cpp decodes the active decoders as one batch:
                // the first one's logits land in row 0.
                let mut first = true;
                for j in 0..n_cur {
                    let d = &mut decoders[j];
                    if d.failed || d.completed {
                        continue;
                    }
                    let tok = d.seq.tokens.last().unwrap().id;
                    r.decode(d.set, &[tok], n_past, &mut raw)?;
                    if first {
                        st.logits_row0.clear();
                        st.logits_row0.extend_from_slice(&raw[..n]);
                        first = false;
                    }
                    process_logits(vocab, dims, d, &raw, p, t_cur, full, par);
                }
                i += 1;
            }
            let mut best_score = f64::NEG_INFINITY;
            for j in 0..n_cur {
                let d = &mut decoders[j];
                if d.failed {
                    continue;
                }
                let rl = d.seq.result_len.max(0) as usize;
                d.seq.tokens.truncate(rl);
                sequence_score(p, &mut d.seq);
                if d.seq.result_len > 32 && d.seq.entropy < p.entropy_thold as f64 {
                    d.failed = true;
                    continue;
                }
                if best_score < d.seq.score {
                    best_score = d.seq.score;
                    best_decoder_id = j;
                }
            }
            let mut success = true;
            if it != temperatures.len() - 1 {
                let d = &decoders[best_decoder_id];
                if d.failed || (d.seq.avg_logprobs < p.logprob_thold as f64 && no_speech_prob < p.no_speech_thold) {
                    success = false;
                }
            }
            if p.trace {
                let d = &decoders[best_decoder_id];
                out.attempts.push(AttemptTrace {
                    seek,
                    temperature: t_cur,
                    best_decoder: best_decoder_id,
                    failed: d.failed,
                    avg_logprob: d.seq.avg_logprobs,
                    entropy: d.seq.entropy,
                    no_speech_prob,
                    no_speech_sot: ns_pair.0,
                    no_speech_row0: ns_pair.1,
                    kept: success,
                });
            }
            if success {
                break;
            }
        }
        // Output the best decoder's segments.
        let best = &decoders[best_decoder_id];
        let mut seek_delta = best.seek_delta;
        let result_len = best.seq.result_len.max(0) as usize;
        let toks = &best.seq.tokens;
        let is_no_speech = no_speech_prob > p.no_speech_thold && best.seq.avg_logprobs < p.logprob_thold as f64;
        out.no_speech_windows += is_no_speech as usize;
        st.prompt_past1.clear();
        if !p.carry_initial_prompt && !prompt.is_empty() && prompt[0] == vocab.prev {
            st.prompt_past1.extend_from_slice(&prompt[1..prompt.len() - prompt_init.len()]);
        }
        if !is_no_speech {
            for t in &toks[..result_len.min(toks.len())] {
                st.prompt_past1.push(t.id);
            }
        }
        if !toks.is_empty() && !is_no_speech {
            let mut i0 = 0usize;
            let mut t0 = seek as i64 + 2 * (toks[0].tid as i64 - beg as i64);
            let mut text: Vec<u8> = Vec::new();
            let mut i = 0usize;
            while i < toks.len() {
                if toks[i].id < vocab.eot {
                    text.extend_from_slice(&vocab.tokens[toks[i].id]);
                }
                if toks[i].id > beg && !p.single_segment {
                    let t1 = seek as i64 + 2 * (toks[i].tid as i64 - beg as i64);
                    if !text.is_empty() {
                        out.segments.push(Segment { t0, t1, text: std::mem::take(&mut text), tokens: toks[i0..=i].to_vec(), no_speech_prob });
                    }
                    text.clear();
                    while i < toks.len() && toks[i].id > beg {
                        i += 1;
                    }
                    // whisper.cpp steps back one and lets its loop step on.
                    t0 = t1;
                    i0 = i;
                    continue;
                }
                i += 1;
            }
            if !text.is_empty() {
                let t1 = seek as i64 + seek_delta as i64;
                out.segments.push(Segment { t0, t1, text, tokens: toks[i0..].to_vec(), no_speech_prob });
            }
        }
        let single_ts_ending = toks.len() > 1 && toks[toks.len() - 2].id < beg && toks[toks.len() - 1].id > beg;
        if single_ts_ending {
            seek_delta = (seek_end - seek).min(CHUNK_SIZE * 100);
        }
        seek += seek_delta;
    }
    Ok(())
}

fn seq_equal(a: &Sequence, b: &Sequence) -> bool {
    if a.tokens.len() != b.tokens.len() {
        return false;
    }
    for i in (0..a.tokens.len()).rev() {
        if a.tokens[i].id != b.tokens[i].id {
            return false;
        }
    }
    true
}

/// After a beam step decoder j continues the sequence of decoder `src_of[j]`
/// and needs its cache: the first decoder to take a source keeps that
/// source's cache, each further one gets a copy in a cache no active
/// decoder still needs (whisper.cpp copies every one through spare slots).
fn reassign_sets(r: &mut dyn Runner, decoders: &mut [Decoder], src_of: &[Option<usize>], n_past: usize) -> Result<(), EngineError> {
    let n_cur = src_of.len();
    let mut claimed = vec![false; n_cur];
    let mut used_as_src = vec![false; n_cur];
    for s in src_of.iter().flatten() {
        used_as_src[*s] = true;
    }
    let mut free: Vec<usize> = Vec::new();
    for a in 0..n_cur {
        if src_of[a].is_some() && !used_as_src[a] {
            free.push(decoders[a].set);
        }
    }
    let old: Vec<usize> = decoders.iter().map(|d| d.set).collect();
    let mut new_set: Vec<Option<usize>> = vec![None; n_cur];
    // First claimers, in decoder order, keep the source's cache.
    for j in 0..n_cur {
        if let Some(s) = src_of[j] {
            if !claimed[s] {
                claimed[s] = true;
                new_set[j] = Some(old[s]);
            }
        }
    }
    for j in 0..n_cur {
        if let (Some(s), None) = (src_of[j], new_set[j]) {
            let f = free.pop().ok_or_else(|| EngineError::Failed(String::from("beam search: no free cache")))?;
            r.copy_set(old[s], f, n_past)?;
            new_set[j] = Some(f);
        }
    }
    for j in 0..n_cur {
        if let Some(s) = new_set[j] {
            decoders[j].set = s;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct CountWindows {
        encoded: Vec<(usize, usize)>,
        eot: usize,
    }

    impl Runner for CountWindows {
        fn encode(&mut self, _: &Mel, seek: usize, ctx: usize) -> Result<(), EngineError> {
            self.encoded.push((seek, ctx));
            Ok(())
        }

        fn decode(&mut self, _: usize, _: &[usize], _: usize, logits: &mut [f32]) -> Result<(), EngineError> {
            logits.fill(0.0);
            logits[self.eot] = 100.0;
            Ok(())
        }

        fn decode_also(&mut self, set: usize, tokens: &[usize], past: usize, logits: &mut [f32], _: usize, row: &mut [f32]) -> Result<(), EngineError> {
            row.fill(0.0);
            self.decode(set, tokens, past, logits)
        }

        fn ensure_sets(&mut self, _: usize) -> Result<(), EngineError> { Ok(()) }
        fn copy_set(&mut self, _: usize, _: usize, _: usize) -> Result<(), EngineError> { unreachable!() }
    }

    #[test]
    fn reuse_language_window_only_for_matching_seek_and_context() {
        let dims = Dims { n_audio_ctx: 1500, n_text_ctx: 448, n_text_layer: 4, n_vocab: 51866 };
        let vocab = Vocab::new(&[], dims.n_vocab);
        let mel = Mel { n_mel: 1, n_len: 7000, n_len_org: 4000, data: vec![0.0; 7000] };
        let run = |lang: &str, offset_ms, prev_ctx, audio_ctx, detect_language| {
            let mut r = CountWindows { encoded: Vec::new(), eot: vocab.eot };
            let mut st = State { exp_n_audio_ctx: prev_ctx, ..State::default() };
            let p = Params {
                language: Some(lang.into()), offset_ms, audio_ctx, detect_language,
                no_timestamps: true, suppress_blank: false, temperature_inc: 0.0,
                ..Params::greedy(1)
            };
            full(&mut r, &vocab, &dims, &mut st, &p, &mel, &crate::par::Serial).unwrap();
            r.encoded
        };
        assert_eq!(run("en", 0, 0, 0, false), [(0, 1500), (3000, 1500)]);
        assert_eq!(run("auto", 0, 0, 0, true), [(0, 1500)]);
        assert_eq!(run("auto", 100, 0, 0, false), [(0, 1500), (10, 1500), (3010, 1500)]);
        assert_eq!(run("auto", 0, 750, 0, false), [(0, 750), (0, 1500), (3000, 1500)]);
        assert_eq!(run("auto", 0, 0, 750, false), [(0, 1500), (0, 750), (3000, 750)]);
        assert_eq!(run("auto", 0, 750, 750, false), [(0, 750), (3000, 750)]);
        assert_eq!(run("auto", 0, 0, 1500, false), [(0, 1500), (3000, 1500)]);
        assert_eq!(run("auto", 0, 1500, 0, false), [(0, 1500), (3000, 1500)]);
        assert_eq!(run("auto", 0, 0, 0, false), [(0, 1500), (3000, 1500)]);
    }

    #[test]
    fn mt19937_matches_the_standard() {
        // The 10000th output of a default-seeded std::mt19937 is 4123659995.
        let mut g = Mt19937::new(5489);
        let mut v = 0;
        for _ in 0..10000 {
            v = g.next_u32();
        }
        assert_eq!(v, 4_123_659_995);
    }

    #[test]
    fn discrete_picks_by_cumulative_probability() {
        let mut g = Mt19937::new(0);
        let probs = [0.0f32, 1.0, 0.0];
        for _ in 0..5 {
            assert_eq!(discrete(&probs, &mut g), 1);
        }
    }
}
