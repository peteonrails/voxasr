//! A finished recording: only the full-context pass, piece by piece, fed in chunks.
//!
//! Audio is fed via [`Transcription::push`] in arbitrary chunks (and ended with [`Transcription::finish`]). An optional
//! pluggable VAD (or a conservative RMS fallback when no neural VAD is attached) runs incrementally as audio arrives,
//! and already-decoded audio is drained behind a sliding window so long recordings use constant RAM (~2–3 MiB). Each
//! piece runs from the end of the last one to the end of the sentence: a pause where the end-of-turn head says the
//! speaker has finished, or 3 s of silence; at most 20 s.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::model::Token;
use crate::session::{CAP, FR, PAD, SR, close, compress, longest_pause, open_end};
use crate::text::{
    W, balance_quotes, cap, end_mark, heard_until, is_end, show_quotes, spans, trim_trail, units,
    words,
};
use crate::{Models, VAD_CHUNK, VadInstance, Word};

/// Frames of silence that end a sentence.
const LONG: usize = 75;
/// Maximum left context frames a subsequent piece may request (4 s).
const MAX_CTX: usize = (4 * SR / FR) as usize;

/// Recognition of a recording fed in chunks; pull decoded pieces with [`Self::next`] (or `Iterator`).
pub struct Transcription {
    m: Arc<Models>,
    #[cfg(feature = "std")]
    exec: Option<Arc<crate::par::Exec>>,
    audio: Vec<f32>, // sliding window from `base_frame * FR` onward (may end with a partial frame before `finish`)
    vf: Vec<bool>, // speech flags per frame from `base_frame` onward (as far as needed; see `heard_to`)
    base_frame: usize,
    total_samples: usize, // total samples pushed so far (excluding final zero-padding)
    audio_eof: bool,      // true after `finish()`
    vad: Option<Box<dyn VadInstance>>,
    vad_in: bool,
    vad_done: usize,
    lang: usize, // its place among the model's languages
    beam: usize,
    open0: usize,        // global frame where the next piece starts
    ctx: usize,          // frames of left context for it
    eou_tried_to: usize, // global frame up to which EOU was already checked for the current `open0`
    ended: bool,
    last_end: f64, // end of the last word given out (s)
    para: crate::tinypar::ParaState,
    pending: alloc::collections::VecDeque<Vec<Word>>, // multi-piece lookahead (~4 pieces) when tinypar is bound
    ctx_graph: Option<crate::context::ContextGraph>,  // context biasing
    eof: bool,
}

impl Transcription {
    /// Start a chunked full-context transcription. Feed 16 kHz mono audio with [`Self::push`], call [`Self::finish`]
    /// at end-of-audio, and pull decoded pieces via [`Iterator::next`].
    pub fn new(m: Arc<Models>, lang: &str, beam: usize) -> Result<Transcription, String> {
        #[cfg(feature = "std")]
        {
            Self::new_with_exec(m, lang, beam, None)
        }
        #[cfg(not(feature = "std"))]
        {
            let lang = m.one_lang(lang)?;
            let vad = m.vad.as_ref().map(|v| v.create());
            Ok(Transcription {
                m,
                audio: Vec::new(),
                vf: Vec::new(),
                base_frame: 0,
                total_samples: 0,
                audio_eof: false,
                vad,
                vad_in: false,
                vad_done: 0,
                lang,
                beam: beam.max(1),
                open0: 0,
                ctx: 0,
                eou_tried_to: 0,
                ended: true,
                last_end: 0.0,
                para: crate::tinypar::ParaState::new(),
                pending: alloc::collections::VecDeque::new(),
                ctx_graph: None,
                eof: false,
            })
        }
    }

    /// Start a chunked full-context transcription with an optional per-transcription thread executor.
    #[cfg(feature = "std")]
    pub fn new_with_exec(
        m: Arc<Models>,
        lang: &str,
        beam: usize,
        exec: Option<Arc<crate::par::Exec>>,
    ) -> Result<Transcription, String> {
        let lang = m.one_lang(lang)?;
        let vad = m.vad.as_ref().map(|v| v.create());
        Ok(Transcription {
            m,
            exec,
            audio: Vec::new(),
            vf: Vec::new(),
            base_frame: 0,
            total_samples: 0,
            audio_eof: false,
            vad,
            vad_in: false,
            vad_done: 0,
            lang,
            beam: beam.max(1),
            open0: 0,
            ctx: 0,
            eou_tried_to: 0,
            ended: true,
            last_end: 0.0,
            para: crate::tinypar::ParaState::new(),
            pending: alloc::collections::VecDeque::new(),
            ctx_graph: None,
            eof: false,
        })
    }

    /// Bias beam search toward rare / OOV words automatically extracted from prioritized raw text sources
    /// `(text, weight)`. Pass `score <= 0.0` for [`crate::DEFAULT_CONTEXT_SCORE`], or empty `sources` to clear.
    pub fn set_context(&mut self, sources: &[(&str, f32)], score: f32) {
        if sources.is_empty()
            || sources
                .iter()
                .all(|(s, w)| s.trim().is_empty() || *w <= 0.0)
        {
            self.ctx_graph = None;
            return;
        }
        self.ctx_graph = self.m.asr.build_context(self.lang, sources, score);
    }

    /// Bias beam search toward explicit hotword phrases. Pass empty `phrases` to clear biasing.
    pub fn set_context_phrases(&mut self, phrases: &[&str], score: f32) {
        if phrases.is_empty() {
            self.ctx_graph = None;
            return;
        }
        self.ctx_graph = self.m.asr.build_context_phrases(self.lang, phrases, score);
    }

    /// Append a chunk of 16 kHz mono f32 samples. Ignored after [`Self::finish`].
    pub fn push(&mut self, pcm: &[f32]) {
        if self.audio_eof || pcm.is_empty() {
            return;
        }
        self.audio.extend_from_slice(pcm);
        self.total_samples += pcm.len();
    }

    /// Mark end-of-audio: pads any trailing partial 40 ms frame with zeros and allows remaining pieces to flush.
    pub fn finish(&mut self) {
        if self.audio_eof {
            return;
        }
        self.audio_eof = true;
        let rem = self.audio.len() % FR as usize;
        if rem != 0 {
            self.audio
                .resize(self.audio.len() + (FR as usize - rem), 0.0);
        }
    }

    /// Global count of complete 40 ms frames available so far.
    #[inline]
    fn total_frames(&self) -> usize {
        self.base_frame + self.audio.len() / FR as usize
    }

    #[inline]
    fn audio_slice(&self, f0: usize, f1: usize) -> &[f32] {
        let s = f0.saturating_sub(self.base_frame) * FR as usize;
        let e = (f1.saturating_sub(self.base_frame) * FR as usize).min(self.audio.len());
        &self.audio[s.min(e)..e]
    }

    #[inline]
    fn vf_slice(&self, f0: usize, f1: usize) -> &[bool] {
        let s = f0.saturating_sub(self.base_frame);
        let e = f1.saturating_sub(self.base_frame).min(self.vf.len());
        &self.vf[s.min(e)..e]
    }

    #[inline]
    fn vf_at(&self, f: usize) -> bool {
        f.checked_sub(self.base_frame)
            .and_then(|i| self.vf.get(i).copied())
            .unwrap_or(false)
    }

    /// Drop audio and VAD flags behind the active sliding window, always keeping at least
    /// `MAX_CTX` (4 s) before `open0` so a subsequent cut requesting 4 s of left context never underflows.
    fn drain_old(&mut self) {
        let keep = self
            .open0
            .saturating_sub(self.ctx.max(MAX_CTX))
            .min(self.vad_done / FR as usize);
        if keep > self.base_frame {
            let drop_f = (keep - self.base_frame)
                .min(self.vf.len())
                .min(self.audio.len() / FR as usize);
            if drop_f > 0 {
                self.audio.drain(..drop_f * FR as usize);
                self.vf.drain(..drop_f);
                self.base_frame += drop_f;
            }
        }
    }

    /// The speech flags (per 40 ms frame, from p > vad_on until p <= vad_off, as live) up to global frame `to`.
    fn heard_to(&mut self, to: usize) {
        let to = to.min(self.total_frames());
        let (vad_on, vad_off) = (self.m.asr.vad_on, self.m.asr.vad_off);
        let base_samp = self.base_frame * FR as usize;
        for f in self.base_frame + self.vf.len()..to {
            let end = (f + 1) * FR as usize;
            if let Some(vad) = self.vad.as_mut() {
                while self.vad_done + VAD_CHUNK <= end {
                    let off = self.vad_done.saturating_sub(base_samp);
                    let Some(chunk) = self.audio.get(off..off + VAD_CHUNK) else {
                        break;
                    };
                    let p = vad.chunk(chunk);
                    self.vad_in = p > vad_on || (self.vad_in && p > vad_off);
                    self.vad_done += VAD_CHUNK;
                }
            } else {
                let start = f.saturating_sub(self.base_frame) * FR as usize;
                let slice = self.audio.get(start..start + FR as usize).unwrap_or(&[]);
                self.vad_in = crate::frame_is_voiced(slice);
                self.vad_done = end;
            }
            self.vf.push(self.vad_in);
        }
    }

    /// The first global frame of speech from `from` on, if any (heard as far as available).
    fn speech_from(&mut self, from: usize) -> Option<usize> {
        const STEP: usize = 250; // 10 s heard at a time
        let n = self.total_frames();
        let mut i = from;
        while i < n {
            self.heard_to(i + STEP);
            let end = self.base_frame + self.vf.len();
            if let Some(f) = (i..end).find(|&f| self.vf_at(f)) {
                return Some(f);
            }
            i = end;
        }
        None
    }

    /// The transcription's language: the model's own code for the one given.
    pub fn lang(&self) -> &str {
        self.m.code(self.lang)
    }

    /// Audio length fed so far (s).
    pub fn duration(&self) -> f32 {
        let padded = self.total_samples.div_ceil(FR as usize) * FR as usize;
        padded as f32 / SR as f32
    }

    /// Where the next piece starts (s): progress.
    pub fn position(&self) -> f32 {
        (self.open0 as i64 * FR) as f32 / SR as f32
    }

    /// The words out, timed by [`spans`] from the last word given out.
    fn out(&mut self, ws: &[W]) -> Vec<Word> {
        let vf = &self.vf;
        let base = self.base_frame;
        let ws = units(ws.to_vec(), self.m.asr.langs[self.lang].units);
        let sp = spans(&ws, self.last_end, |f| {
            usize::try_from(f)
                .ok()
                .and_then(|i| i.checked_sub(base))
                .and_then(|i| vf.get(i).copied())
        });
        if let Some(&(_, e)) = sp.last() {
            self.last_end = e as f64;
        }
        ws.into_iter()
            .zip(sp)
            .map(|(w, (start, end))| Word {
                text: show_quotes(w.w, &self.m.asr.langs[self.lang]),
                start,
                end,
                join: w.join,
            })
            .collect()
    }

    fn run_next_here(&mut self) -> Option<Vec<Word>> {
        let m = Arc::clone(&self.m);
        #[cfg(feature = "std")]
        {
            let exec = self.exec.clone();
            m.with_exec(exec.as_ref(), || self.next_here())
        }
        #[cfg(not(feature = "std"))]
        {
            m.with_exec(None, || self.next_here())
        }
    }
}

impl Iterator for Transcription {
    type Item = Vec<Word>;

    fn next(&mut self) -> Option<Vec<Word>> {
        let has_para = self.m.para.is_some();
        if has_para {
            if self.pending.is_empty() && !self.eof {
                match self.run_next_here() {
                    Some(w) => self.pending.push_back(w),
                    None => {
                        if self.audio_eof {
                            self.eof = true;
                        } else {
                            return None;
                        }
                    }
                }
            }
            let ready = self
                .pending
                .front()
                .is_some_and(|w| !self.para.reads_lookahead(w));
            while !ready && !self.eof && self.pending.len() < 5 {
                match self.run_next_here() {
                    Some(w) => self.pending.push_back(w),
                    None => {
                        if self.audio_eof {
                            self.eof = true;
                        } else {
                            return None;
                        }
                    }
                }
            }
            let cur_w = self.pending.pop_front()?;
            let mut la_words = Vec::new();
            for pw in &self.pending {
                la_words.extend_from_slice(pw);
            }
            let la_sents = crate::tinypar::ParaState::split_texts(&la_words);
            let m = Arc::clone(&self.m);
            let para = m.para.as_ref()?;
            return Some(
                self.para
                    .format_piece(para, cur_w, &la_sents, m.code(self.lang)),
            );
        }
        self.run_next_here()
    }
}

impl Transcription {
    fn next_here(&mut self) -> Option<Vec<Word>> {
        let n = self.total_frames();
        let tail_pad = (SR / FR) as usize;
        let share = self.m.asr.has_head();
        loop {
            let Some(first) = self.speech_from(self.open0) else {
                if !self.audio_eof && self.ctx == 0 {
                    self.open0 = n;
                    self.eou_tried_to = 0;
                    self.drain_old();
                }
                return None;
            };
            let cap_end = first + (CAP / FR) as usize;
            self.heard_to(cap_end + 6 + tail_pad);
            let (mut b, mut quiet, mut eou) = (first, 0, false);
            let mut pre = None;
            let mut heard = None;
            while b < n && b < cap_end && quiet < LONG {
                quiet = if self.vf_at(b) { 0 } else { quiet + 1 };
                b += 1;
                if quiet == 6 && self.m.asr.has_head() {
                    if !self.audio_eof && b + 6 + tail_pad > n {
                        return None;
                    }
                    if b > self.eou_tried_to && self.vf_slice(b, (b + 6).min(n)).iter().all(|v| !v)
                    {
                        self.eou_tried_to = b;
                        let p = if share && self.ctx == 0 {
                            let (mut x, map) = compress(
                                self.audio_slice(self.open0, b),
                                self.vf_slice(self.open0, b),
                                self.open0 as i64,
                            );
                            x.truncate(map.len() * FR as usize);
                            let e = self.m.asr.encode_audio(&x, self.lang);
                            let p = e
                                .as_ref()
                                .and_then(|(enc, te)| self.m.asr.head_on(enc, *te, self.lang).1);
                            if p.is_some_and(|p| p > 0.5) {
                                pre = e.map(|e| (map, e));
                                heard = Some((b as i64 * FR) as f64 / SR as f64);
                            }
                            p
                        } else {
                            let from = self.open0.max(b.saturating_sub(750));
                            self.m.eou(self.audio_slice(from, b), self.lang)
                        };
                        if p.is_some_and(|p| p > 0.5) {
                            b = (b + 6).min(n);
                            eou = true;
                            break;
                        }
                    }
                }
            }
            let end = eou || quiet >= LONG;
            if !self.audio_eof && ((!end && b < cap_end) || b + tail_pad > n) {
                return None;
            }
            let full = !end && b >= cap_end && (b < n || !self.audio_eof);
            let last = !end && self.audio_eof && b >= n;
            let a = self.open0.saturating_sub(self.ctx).max(self.base_frame);
            let cg = self.ctx_graph.as_ref();
            let (tk, map) = match pre {
                Some((map, (enc, te))) => (
                    self.m.asr.search(&enc, te, self.lang, self.beam, false, cg),
                    map,
                ),
                None => {
                    let (x, map) = compress(self.audio_slice(a, b), self.vf_slice(a, b), a as i64);
                    (self.m.asr.full(&x, self.lang, self.beam, false, cg), map)
                }
            };
            let tk: Vec<Token> = if map.is_empty() {
                Vec::new()
            } else {
                tk.iter()
                    .map(|t| Token {
                        frame: map[(t.frame as usize).min(map.len() - 1)] as u32,
                        ..*t
                    })
                    .collect()
            };
            let o0 = (self.open0 as i64 * FR) as f64 / SR as f64 - 0.02;
            let mut ws: Vec<W> = words(&self.m.asr.pieces, &tk, 0.0)
                .into_iter()
                .filter(|w| w.t >= o0)
                .collect();
            if let (Some(t), Some(w)) = (heard, ws.last_mut()) {
                heard_until(w, t);
            }
            let (keep, next, ctx) = if !full || ws.len() < 2 {
                if end {
                    if let Some(last) = ws.last_mut()
                        && !is_end(&last.w, &self.m.asr.langs[self.lang])
                    {
                        last.w = crate::compat::cat_char(
                            trim_trail(&last.w, &self.m.asr.langs[self.lang]),
                            end_mark(&self.m.asr.langs[self.lang]),
                        );
                    }
                } else if last
                    && ws
                        .last()
                        .is_some_and(|w| open_end(&w.w, &self.m.asr.langs[self.lang]))
                {
                    let from = self.open0.max(b.saturating_sub(750));
                    let mut turn = self.audio_slice(from, b).to_vec();
                    turn.resize(
                        turn.len() + (PAD as usize - quiet.min(PAD as usize)) * FR as usize,
                        0.0,
                    );
                    if let (Some(p), Some(w)) = (self.m.eou(&turn, self.lang), ws.last_mut()) {
                        w.w = close(&w.w, p > 0.5, &self.m.asr.langs[self.lang]);
                    }
                }
                (ws.len(), b, 0)
            } else if let Some(j) = (0..ws.len() - 1)
                .rev()
                .find(|&j| is_end(&ws[j].w, &self.m.asr.langs[self.lang]))
            {
                (j + 1, cut(&ws, j), (SR / FR) as usize)
            } else {
                let j = longest_pause(&ws).unwrap_or(ws.len() - 2);
                (j + 1, cut(&ws, j), (4 * SR / FR) as usize)
            };
            let next = next.max(self.open0 + 1);
            ws.truncate(keep);
            if ws.is_empty() {
                self.open0 = next;
                self.ctx = ctx;
                self.eou_tried_to = 0;
                self.drain_old();
                continue;
            }
            let ended = is_end(&ws[ws.len() - 1].w, &self.m.asr.langs[self.lang]);
            if self.ended {
                ws[0].w = cap(&ws[0].w);
            }
            let out = self.out(&balance_quotes(ws));
            self.open0 = next;
            self.ctx = ctx;
            self.eou_tried_to = 0;
            self.drain_old();
            self.ended = ended;
            return Some(out);
        }
    }
}

/// Frame halfway between word j and j + 1.
fn cut(ws: &[W], j: usize) -> usize {
    ((ws[j].te + ws[j + 1].t) / 2.0 / 0.04 + 0.5) as usize
}
