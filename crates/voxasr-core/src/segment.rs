//! Parakeet Ultra's voice-activity head and long-audio segmenter.
//!
//! Moondream's Parakeet Ultra carries a small VAD head on the encoder's
//! subsampler (`vad.*` tensors, `stt.parakeet.vad.*` keys) and segmenter
//! settings (`stt.parakeet.segmenter.*`). Its model card: "Long audio is
//! segmented by the model itself: the weights carry a small voice-activity
//! head on the encoder's subsampler, and Photon uses it to cut recordings
//! at pauses into segments of at most 30 seconds." Each segment is then
//! transcribed on its own.
//!
//! The card gives no more than that. The wiring and the cut rule below were
//! established against transcribe.cpp 0.5.2's transcripts and word
//! timestamps (black box; see PROVENANCE.md): a segment's words carry its
//! start offset, so word times expose where the reference cut.
//!
//! - Head: `p = sigmoid(out(silu(ctx(silu(proj(x))))))`, `proj` pointwise,
//!   `ctx` a centred conv of `context_kernel` frames with zero padding,
//!   over the subsampler's output (one value per 80 ms encoder frame).
//! - Speech: `p > speech_threshold`; then non-speech runs shorter than
//!   `min_gap_seconds` between speech are filled; then speech runs shorter
//!   than `min_speech_seconds` are dropped.
//! - Pauses: non-speech runs of at least `min_pause_seconds`.
//! - Cuts: while more than `max_segment_seconds` remain after the current
//!   start, cut at the midpoint of the last pause that ends within
//!   `max_segment_seconds` of the start and whose midpoint is more than
//!   `min_segment_seconds` after it; with no such pause, cut at the start
//!   plus `max_segment_seconds`.
//! - The head runs over blocks of `scan_block_seconds`.

use crate::gguf::{Gguf, TensorSource};
use crate::load::{host, key_usize};

/// The VAD head: a pointwise conv d -> hidden, a conv of `kctx` frames
/// hidden -> hidden, then a linear map to one logit per encoder frame.
pub struct VadHead {
    pub d: usize,
    pub hidden: usize,
    pub kctx: usize,
    /// [hidden][d]
    pub proj_w: Vec<f32>,
    pub proj_b: Vec<f32>,
    /// [hidden][hidden][kctx] (out, in, tap)
    pub ctx_w: Vec<f32>,
    pub ctx_b: Vec<f32>,
    /// [hidden]
    pub out_w: Vec<f32>,
    pub out_b: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct SegmenterConfig {
    pub speech_threshold: f32,
    pub min_speech_s: f64,
    pub min_gap_s: f64,
    pub max_segment_s: f64,
    pub min_segment_s: f64,
    pub min_pause_s: f64,
    pub scan_block_s: f64,
}

pub struct Segmenter {
    pub head: VadHead,
    pub cfg: SegmenterConfig,
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl VadHead {
    /// Speech probability per frame of `x` ([t][d], the subsampler's output).
    pub fn probs(&self, x: &[f32], t: usize) -> Vec<f32> {
        let (d, hd, k) = (self.d, self.hidden, self.kctx);
        let mut h1 = vec![0.0f32; t * hd];
        let mut f = 0;
        while f < t {
            let xr = &x[f * d..(f + 1) * d];
            let mut o = 0;
            while o < hd {
                let w = &self.proj_w[o * d..(o + 1) * d];
                let mut s = 0.0f32;
                let mut i = 0;
                while i < d {
                    s += w[i] * xr[i];
                    i += 1;
                }
                h1[f * hd + o] = silu(s + self.proj_b[o]);
                o += 1;
            }
            f += 1;
        }
        let pad = k / 2;
        let mut out = vec![0.0f32; t];
        let mut h2 = vec![0.0f32; hd];
        f = 0;
        while f < t {
            let mut o = 0;
            while o < hd {
                let mut s = self.ctx_b[o];
                let mut j = 0;
                while j < k {
                    if f + j >= pad && f + j - pad < t {
                        let src = (f + j - pad) * hd;
                        let mut i = 0;
                        while i < hd {
                            s += self.ctx_w[(o * hd + i) * k + j] * h1[src + i];
                            i += 1;
                        }
                    }
                    j += 1;
                }
                h2[o] = silu(s);
                o += 1;
            }
            let mut l = self.out_b;
            o = 0;
            while o < hd {
                l += self.out_w[o] * h2[o];
                o += 1;
            }
            out[f] = 1.0 / (1.0 + (-l).exp());
            f += 1;
        }
        out
    }
}

/// Runs of `v` equal to `val`, as [start, end) pairs.
fn runs(v: &[bool], val: bool) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < v.len() {
        if v[i] == val {
            let mut j = i;
            while j < v.len() && v[j] == val {
                j += 1;
            }
            out.push((i, j));
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

impl SegmenterConfig {
    /// Speech per frame from the head's probabilities (`frame_s` seconds
    /// per frame): thresholded, short gaps between speech filled, then
    /// short speech runs dropped.
    pub fn speech_mask(&self, probs: &[f32], frame_s: f64) -> Vec<bool> {
        let n = probs.len();
        let mut s: Vec<bool> = Vec::with_capacity(n);
        let mut i = 0;
        while i < n {
            s.push(probs[i] > self.speech_threshold);
            i += 1;
        }
        for (a, b) in runs(&s, false) {
            if a > 0 && b < n && ((b - a) as f64) * frame_s < self.min_gap_s {
                let mut j = a;
                while j < b {
                    s[j] = true;
                    j += 1;
                }
            }
        }
        for (a, b) in runs(&s, true) {
            if ((b - a) as f64) * frame_s < self.min_speech_s {
                let mut j = a;
                while j < b {
                    s[j] = false;
                    j += 1;
                }
            }
        }
        s
    }

    /// Segment boundaries, in samples, for `n` samples whose frames
    /// (`frame_samples` each) have the speech mask `speech`. Empty when the
    /// clip fits in one segment.
    pub fn cuts(
        &self,
        speech: &[bool],
        frame_samples: usize,
        sample_rate: usize,
        n: usize,
    ) -> Vec<usize> {
        let sr = sample_rate as f64;
        let frame_s = frame_samples as f64 / sr;
        let max = (self.max_segment_s * sr).round() as usize;
        let min_seg = (self.min_segment_s * sr).round() as usize;
        let mut pauses: Vec<(usize, usize)> = Vec::new();
        for (a, b) in runs(speech, false) {
            if ((b - a) as f64) * frame_s >= self.min_pause_s {
                pauses.push((a, b));
            }
        }
        let mut out: Vec<usize> = Vec::new();
        let mut st = 0usize;
        while n - st > max {
            let mut cut = st + max;
            let mut i = pauses.len();
            while i > 0 {
                i -= 1;
                let (a, b) = pauses[i];
                let mid = (a + b) * frame_samples / 2;
                if b * frame_samples <= st + max && mid > st + min_seg {
                    cut = mid;
                    break;
                }
                if b * frame_samples <= st {
                    break;
                }
            }
            out.push(cut);
            st = cut;
        }
        out
    }
}

/// The segmenter, when the file has a VAD head (`None` otherwise).
pub fn load(g: &Gguf, src: &dyn TensorSource, d: usize) -> Result<Option<Segmenter>, String> {
    if g.get("stt.parakeet.vad.hidden").is_none() {
        return Ok(None);
    }
    let hidden = key_usize(g, "stt.parakeet.vad.hidden")?;
    let kctx = key_usize(g, "stt.parakeet.vad.context_kernel")?;
    if g.get_str("stt.parakeet.vad.activation")? != "silu" {
        return Err(String::from("only a silu VAD head is supported"));
    }
    if kctx % 2 != 1 {
        return Err(String::from("the VAD context kernel must be odd"));
    }
    let (d64, h64, k64) = (d as u64, hidden as u64, kctx as u64);
    let head = VadHead {
        d,
        hidden,
        kctx,
        proj_w: host(g, src, "vad.proj.weight", &[1, d64, h64])?,
        proj_b: host(g, src, "vad.proj.bias", &[h64])?,
        ctx_w: host(g, src, "vad.ctx.weight", &[k64, h64, h64])?,
        ctx_b: host(g, src, "vad.ctx.bias", &[h64])?,
        out_w: host(g, src, "vad.out.weight", &[1, h64])?,
        out_b: host(g, src, "vad.out.bias", &[1])?[0],
    };
    let f = |k: &str| g.get_f64(k);
    let cfg = SegmenterConfig {
        speech_threshold: f("stt.parakeet.vad.speech_threshold")? as f32,
        min_speech_s: f("stt.parakeet.vad.min_speech_seconds")?,
        min_gap_s: f("stt.parakeet.vad.min_gap_seconds")?,
        max_segment_s: f("stt.parakeet.segmenter.max_segment_seconds")?,
        min_segment_s: f("stt.parakeet.segmenter.min_segment_seconds")?,
        min_pause_s: f("stt.parakeet.segmenter.min_pause_seconds")?,
        scan_block_s: f("stt.parakeet.segmenter.scan_block_seconds")?,
    };
    if cfg.max_segment_s <= 0.0 || cfg.scan_block_s <= 0.0 {
        return Err(String::from("bad segmenter settings"));
    }
    Ok(Some(Segmenter { head, cfg }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> SegmenterConfig {
        SegmenterConfig {
            speech_threshold: 0.5,
            min_speech_s: 0.1,
            min_gap_s: 0.1,
            max_segment_s: 30.0,
            min_segment_s: 1.0,
            min_pause_s: 0.2,
            scan_block_s: 120.0,
        }
    }

    #[test]
    fn mask_fills_gaps_then_drops_blips() {
        // speech, 1-frame gap, speech | pause | 1-frame blip | pause
        let p = [0.9, 0.9, 0.1, 0.9, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1];
        let m = cfg().speech_mask(&p, 0.08);
        assert_eq!(
            m,
            vec![true, true, true, true, false, false, false, false, false, false]
        );
    }

    #[test]
    fn cuts_at_the_last_pause_that_ends_in_the_window() {
        let c = cfg();
        let fs = 1280;
        // 50 s = 625 frames: pauses at [100,110) and [340,360) (ends 28.8 s)
        // and [370,380) (ends 30.4 s, past the window).
        let mut s = vec![true; 625];
        for r in [(100, 110), (340, 360), (370, 380)] {
            for f in r.0..r.1 {
                s[f] = false;
            }
        }
        assert_eq!(c.cuts(&s, fs, 16000, 625 * fs), vec![350 * fs]);
        // No pause: a hard cut every 30 s.
        let s = vec![true; 1000];
        assert_eq!(c.cuts(&s, fs, 16000, 1000 * fs), vec![480000, 960000]);
        // Fits in one segment.
        assert!(c.cuts(&vec![true; 375], fs, 16000, 375 * fs).is_empty());
        // A 2-frame pause (0.16 s) is not a pause; a pause whose midpoint is
        // within min_segment of the start is skipped.
        let mut s = vec![true; 625];
        for f in [200, 201, 5, 6, 7, 8] {
            s[f] = false;
        }
        assert_eq!(c.cuts(&s, fs, 16000, 625 * fs), vec![480000]);
    }
}
