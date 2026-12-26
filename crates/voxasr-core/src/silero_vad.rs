//! Native Silero VAD v5 inference directly from `ggml-silero-vad.bin`
//! (whisper.cpp's legacy `lmgg` format).
//!
//! Pure Rust, `#![forbid(unsafe_code)]`, zero external dependencies.
//! Processes 16 kHz mono PCM in 512-sample (32 ms) windows with a 64-sample
//! context prefix, producing one speech probability per window and extracting
//! speech segments with hysteresis, minimum-duration filtering, and padding.

use crate::gguf;

/// Magic of whisper.cpp's legacy `ggml-silero-vad.bin` files (`"lmgg"` LE).
pub const SILERO_GGML_MAGIC: u32 = 0x6767_6d6c;
/// Samples per 32 ms analysis window at 16 kHz.
pub const WINDOW_SAMPLES: usize = 512;
/// Context samples prepended to each 512-sample window.
pub const CONTEXT_SAMPLES: usize = 64;
/// Sample rate expected by `silero-16k`.
pub const SAMPLE_RATE: usize = 16_000;

struct Conv1d {
    in_c: usize,
    out_c: usize,
    k: usize,
    stride: usize,
    /// `[out_c][in_c][k]`
    weight: Vec<f32>,
    /// `[out_c]`
    bias: Vec<f32>,
}

/// Loaded Silero VAD v5 weights (immutable, shareable across sessions).
pub struct SileroVad {
    /// STFT forward basis `[258][256]` (129 real + 129 imag rows).
    stft_basis: Vec<f32>,
    enc: [Conv1d; 4],
    /// LSTM input-to-hidden `[512][128]` (PyTorch i, f, g, o gate order).
    rnn_w_ih: Vec<f32>,
    /// LSTM hidden-to-hidden `[512][128]`.
    rnn_w_hh: Vec<f32>,
    /// Combined LSTM bias `bias_ih + bias_hh` `[512]`.
    rnn_bias: Vec<f32>,
    /// Output projection `[128]`.
    out_w: Vec<f32>,
    out_b: f32,
}

/// Mutable per-stream state for frame-by-frame Silero VAD evaluation.
#[derive(Clone, Debug)]
pub struct SileroState {
    h: [f32; 128],
    c: [f32; 128],
    context: [f32; CONTEXT_SAMPLES],
}

impl Default for SileroState {
    fn default() -> Self {
        Self::new()
    }
}

impl SileroState {
    pub fn new() -> Self {
        Self {
            h: [0.0; 128],
            c: [0.0; 128],
            context: [0.0; CONTEXT_SAMPLES],
        }
    }

    pub fn reset(&mut self) {
        self.h.fill(0.0);
        self.c.fill(0.0);
        self.context.fill(0.0);
    }
}

/// Parameters for extracting speech segments from per-window probabilities.
#[derive(Clone, Copy, Debug)]
pub struct SegmentParams {
    /// Speech onset probability threshold (default 0.5).
    pub threshold: f32,
    /// Minimum speech segment duration in milliseconds (default 250).
    pub min_speech_ms: u32,
    /// Minimum silence duration to split speech segments in ms (default 100).
    pub min_silence_ms: u32,
    /// Padding added to each side of a detected speech segment in ms (default 30).
    pub speech_pad_ms: u32,
}

impl Default for SegmentParams {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            min_speech_ms: 250,
            min_silence_ms: 100,
            speech_pad_ms: 30,
        }
    }
}

/// One detected speech segment in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeechSegment {
    pub start_secs: f32,
    pub end_secs: f32,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.data.len() || self.pos > self.data.len() - n {
            return Err(format!("silero-vad: unexpected EOF at byte {}", self.pos));
        }
        let s = self.pos;
        self.pos += n;
        Ok(&self.data[s..s + n])
    }

    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32_vec(&mut self, n: usize, ftype: i32) -> Result<Vec<f32>, String> {
        match ftype {
            0 => {
                let raw = self.take(n * 4)?;
                let mut out = Vec::with_capacity(n);
                let mut i = 0;
                while i < n {
                    let o = i * 4;
                    out.push(f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]));
                    i += 1;
                }
                Ok(out)
            }
            1 => {
                let raw = self.take(n * 2)?;
                let mut out = Vec::with_capacity(n);
                let mut i = 0;
                while i < n {
                    let o = i * 2;
                    let bits = u16::from_le_bytes([raw[o], raw[o + 1]]);
                    out.push(gguf::f16_to_f32(bits));
                    i += 1;
                }
                Ok(out)
            }
            other => Err(format!("silero-vad: unsupported tensor ftype {other}")),
        }
    }
}

impl SileroVad {
    /// Parse a `ggml-silero-vad.bin` byte slice.
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let mut r = Reader { data, pos: 0 };
        let magic = r.u32()?;
        if magic != SILERO_GGML_MAGIC {
            return Err(format!("silero-vad: bad magic 0x{magic:08x}"));
        }
        let name_len = r.u32()? as usize;
        let name_bytes = r.take(name_len)?;
        let model_name = std::str::from_utf8(name_bytes)
            .map_err(|_| String::from("silero-vad: non-UTF8 model name"))?;
        if !model_name.starts_with("silero") {
            return Err(format!("silero-vad: unexpected model '{model_name}'"));
        }
        // 22 i32 header hyperparameters (version, sample-rate flags, layer dims).
        let mut hdr = [0i32; 22];
        let mut hi = 0;
        while hi < 22 {
            hdr[hi] = r.i32()?;
            hi += 1;
        }
        if hdr[3] != WINDOW_SAMPLES as i32 || hdr[4] != CONTEXT_SAMPLES as i32 {
            return Err(format!(
                "silero-vad: expected window=512, context=64; got window={}, context={}",
                hdr[3], hdr[4]
            ));
        }

        let mut stft_basis: Option<Vec<f32>> = None;
        let mut enc_w: [Option<Vec<f32>>; 4] = [None, None, None, None];
        let mut enc_b: [Option<Vec<f32>>; 4] = [None, None, None, None];
        let mut rnn_w_ih: Option<Vec<f32>> = None;
        let mut rnn_w_hh: Option<Vec<f32>> = None;
        let mut rnn_b_ih: Option<Vec<f32>> = None;
        let mut rnn_b_hh: Option<Vec<f32>> = None;
        let mut out_w: Option<Vec<f32>> = None;
        let mut out_b: Option<f32> = None;

        while r.pos < data.len() {
            let nd = r.i32()? as usize;
            let namelen = r.i32()? as usize;
            let ftype = r.i32()?;
            if nd > 4 {
                return Err(format!("silero-vad: invalid tensor ndims {nd}"));
            }
            let mut n_elems: usize = 1;
            let mut di = 0;
            while di < nd {
                let d = r.i32()?;
                if d <= 0 {
                    return Err(format!("silero-vad: invalid tensor dim {d}"));
                }
                n_elems = n_elems
                    .checked_mul(d as usize)
                    .ok_or_else(|| String::from("silero-vad: tensor size overflow"))?;
                di += 1;
            }
            let tname_bytes = r.take(namelen)?;
            let tname = std::str::from_utf8(tname_bytes)
                .map_err(|_| String::from("silero-vad: non-UTF8 tensor name"))?;
            let vals = r.f32_vec(n_elems, ftype)?;

            match tname {
                "_model.stft.forward_basis_buffer" => stft_basis = Some(vals),
                "_model.encoder.0.reparam_conv.weight" => enc_w[0] = Some(vals),
                "_model.encoder.0.reparam_conv.bias" => enc_b[0] = Some(vals),
                "_model.encoder.1.reparam_conv.weight" => enc_w[1] = Some(vals),
                "_model.encoder.1.reparam_conv.bias" => enc_b[1] = Some(vals),
                "_model.encoder.2.reparam_conv.weight" => enc_w[2] = Some(vals),
                "_model.encoder.2.reparam_conv.bias" => enc_b[2] = Some(vals),
                "_model.encoder.3.reparam_conv.weight" => enc_w[3] = Some(vals),
                "_model.encoder.3.reparam_conv.bias" => enc_b[3] = Some(vals),
                "_model.decoder.rnn.weight_ih" => rnn_w_ih = Some(vals),
                "_model.decoder.rnn.weight_hh" => rnn_w_hh = Some(vals),
                "_model.decoder.rnn.bias_ih" => rnn_b_ih = Some(vals),
                "_model.decoder.rnn.bias_hh" => rnn_b_hh = Some(vals),
                "_model.decoder.decoder.2.weight" => out_w = Some(vals),
                "_model.decoder.decoder.2.bias" => {
                    out_b = Some(*vals.first().ok_or("silero-vad: empty out bias")?);
                }
                _ => {}
            }
        }

        let specs: [(usize, usize, usize, usize); 4] = [
            (129, 128, 3, 1),
            (128, 64, 3, 2),
            (64, 64, 3, 2),
            (64, 128, 3, 1),
        ];
        let [w0, w1, w2, w3] = enc_w;
        let [b0, b1, b2, b3] = enc_b;
        let enc_weights = [w0, w1, w2, w3];
        let enc_biases = [b0, b1, b2, b3];
        let mut convs: Vec<Conv1d> = Vec::with_capacity(4);
        for (idx, (w_opt, b_opt)) in enc_weights.into_iter().zip(enc_biases).enumerate() {
            let (in_c, out_c, k, stride) = specs[idx];
            let weight = w_opt.ok_or_else(|| format!("silero-vad: missing encoder.{idx} weight"))?;
            let bias = b_opt.ok_or_else(|| format!("silero-vad: missing encoder.{idx} bias"))?;
            if weight.len() != out_c * in_c * k || bias.len() != out_c {
                return Err(format!("silero-vad: bad shape on encoder.{idx}"));
            }
            convs.push(Conv1d {
                in_c,
                out_c,
                k,
                stride,
                weight,
                bias,
            });
        }
        let Ok(enc) = <[Conv1d; 4]>::try_from(convs) else {
            return Err(String::from("silero-vad: internal encoder count error"));
        };

        let stft_basis = stft_basis.ok_or("silero-vad: missing stft.forward_basis_buffer")?;
        if stft_basis.len() != 258 * 256 {
            return Err(format!("silero-vad: bad stft basis len {}", stft_basis.len()));
        }
        let rnn_w_ih = rnn_w_ih.ok_or("silero-vad: missing rnn.weight_ih")?;
        let rnn_w_hh = rnn_w_hh.ok_or("silero-vad: missing rnn.weight_hh")?;
        let b_ih = rnn_b_ih.ok_or("silero-vad: missing rnn.bias_ih")?;
        let b_hh = rnn_b_hh.ok_or("silero-vad: missing rnn.bias_hh")?;
        if rnn_w_ih.len() != 512 * 128
            || rnn_w_hh.len() != 512 * 128
            || b_ih.len() != 512
            || b_hh.len() != 512
        {
            return Err(String::from("silero-vad: bad LSTM weight/bias shape"));
        }
        let mut rnn_bias = vec![0.0f32; 512];
        let mut bi = 0;
        while bi < 512 {
            rnn_bias[bi] = b_ih[bi] + b_hh[bi];
            bi += 1;
        }
        let out_w = out_w.ok_or("silero-vad: missing decoder output weight")?;
        if out_w.len() != 128 {
            return Err(format!("silero-vad: bad out_w len {}", out_w.len()));
        }
        let out_b = out_b.ok_or("silero-vad: missing decoder output bias")?;

        Ok(Self {
            stft_basis,
            enc,
            rnn_w_ih,
            rnn_w_hh,
            rnn_bias,
            out_w,
            out_b,
        })
    }

    /// Evaluate one 512-sample (32 ms) 16 kHz audio window, updating `state`
    /// and returning the speech probability in `[0.0, 1.0]`.
    pub fn step(&self, state: &mut SileroState, chunk: &[f32; WINDOW_SAMPLES]) -> f32 {
        // Build [context(64), chunk(512), reflect_pad(64)] = 640 samples.
        // Reflect pad on the right mirrors samples[574], samples[573], ...
        let mut x = [0.0f32; CONTEXT_SAMPLES + WINDOW_SAMPLES + 64];
        x[..CONTEXT_SAMPLES].copy_from_slice(&state.context);
        x[CONTEXT_SAMPLES..CONTEXT_SAMPLES + WINDOW_SAMPLES].copy_from_slice(chunk);
        let n = CONTEXT_SAMPLES + WINDOW_SAMPLES; // 576
        let mut i = 0;
        while i < 64 {
            x[n + i] = x[n - 2 - i];
            i += 1;
        }
        // Save last 64 samples of chunk as next window's context.
        state
            .context
            .copy_from_slice(&chunk[WINDOW_SAMPLES - CONTEXT_SAMPLES..]);

        // STFT: 4 frames (hop = 128, filter_length = 256) -> magnitude [129][4].
        let mut spec = [0.0f32; 129 * 4];
        let mut frame = 0;
        while frame < 4 {
            let base = frame * 128;
            let win = &x[base..base + 256];
            let mut bin = 0;
            while bin < 129 {
                let re_row = &self.stft_basis[bin * 256..(bin + 1) * 256];
                let im_row = &self.stft_basis[(bin + 129) * 256..(bin + 130) * 256];
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                let mut k = 0;
                while k < 256 {
                    let s = win[k];
                    re += re_row[k] * s;
                    im += im_row[k] * s;
                    k += 1;
                }
                spec[bin * 4 + frame] = (re * re + im * im).sqrt();
                bin += 1;
            }
            frame += 1;
        }

        // 4 Conv1d + ReLU blocks: [129, 4] -> [128, 4] -> [64, 2] -> [64, 1] -> [128, 1].
        let mut b0 = [0.0f32; 128 * 4];
        conv1d_relu(&self.enc[0], &spec, 4, &mut b0, 4);
        let mut b1 = [0.0f32; 64 * 2];
        conv1d_relu(&self.enc[1], &b0, 4, &mut b1, 2);
        let mut b2 = [0.0f32; 64];
        conv1d_relu(&self.enc[2], &b1, 2, &mut b2, 1);
        let mut feat = [0.0f32; 128];
        conv1d_relu(&self.enc[3], &b2, 1, &mut feat, 1);

        // Single LSTMCell step (128 -> 128).
        let mut gates = [0.0f32; 512];
        let mut g = 0;
        while g < 512 {
            let wi = &self.rnn_w_ih[g * 128..(g + 1) * 128];
            let wh = &self.rnn_w_hh[g * 128..(g + 1) * 128];
            let mut acc = self.rnn_bias[g];
            let mut j = 0;
            while j < 128 {
                acc += wi[j] * feat[j] + wh[j] * state.h[j];
                j += 1;
            }
            gates[g] = acc;
            g += 1;
        }

        let mut j = 0;
        while j < 128 {
            let ig = sigmoid(gates[j]);
            let fg = sigmoid(gates[128 + j]);
            let gg = gates[256 + j].tanh();
            let og = sigmoid(gates[384 + j]);
            let c_new = fg * state.c[j] + ig * gg;
            state.c[j] = c_new;
            state.h[j] = og * c_new.tanh();
            j += 1;
        }

        // Output head: sigmoid(dot(out_w, relu(h)) + out_b).
        let mut logit = self.out_b;
        let mut o = 0;
        while o < 128 {
            let v = if state.h[o] > 0.0 { state.h[o] } else { 0.0 };
            logit += self.out_w[o] * v;
            o += 1;
        }
        sigmoid(logit)
    }

    /// Compute speech probability for every 512-sample window of `samples`
    /// (zero-padding a trailing partial window if any).
    pub fn probs(&self, samples: &[f32]) -> Vec<f32> {
        if samples.is_empty() {
            return Vec::new();
        }
        let mut state = SileroState::new();
        let n_windows = (samples.len() + WINDOW_SAMPLES - 1) / WINDOW_SAMPLES;
        let mut out = Vec::with_capacity(n_windows);
        let mut offset = 0;
        while offset < samples.len() {
            let mut chunk = [0.0f32; WINDOW_SAMPLES];
            let take = (samples.len() - offset).min(WINDOW_SAMPLES);
            chunk[..take].copy_from_slice(&samples[offset..offset + take]);
            out.push(self.step(&mut state, &chunk));
            offset += WINDOW_SAMPLES;
        }
        out
    }

    /// Extract speech segments from 16 kHz mono `samples`.
    pub fn segments(&self, samples: &[f32], params: SegmentParams) -> Vec<SpeechSegment> {
        let probs = self.probs(samples);
        segments_from_probs(&probs, samples.len(), params)
    }
}

/// Extract speech segments from per-window probabilities using Silero's
/// hysteresis rule (onset `threshold`, release `max(threshold - 0.15, 0.01)`),
/// minimum speech/silence duration filtering, and side padding.
pub fn segments_from_probs(
    probs: &[f32],
    total_samples: usize,
    params: SegmentParams,
) -> Vec<SpeechSegment> {
    if probs.is_empty() || total_samples == 0 {
        return Vec::new();
    }
    let threshold = params.threshold.clamp(0.0, 1.0);
    let neg_threshold = (threshold - 0.15).max(0.01);
    let min_speech_samples = (params.min_speech_ms as usize * SAMPLE_RATE) / 1000;
    let min_silence_samples = (params.min_silence_ms as usize * SAMPLE_RATE) / 1000;
    let speech_pad_samples = (params.speech_pad_ms as usize * SAMPLE_RATE) / 1000;

    let mut triggered = false;
    let mut temp_end: usize = 0;
    let mut current_start: usize = 0;
    let mut raw: Vec<(usize, usize)> = Vec::new();

    for (i, &prob) in probs.iter().enumerate() {
        let sample_pos = i * WINDOW_SAMPLES;
        if prob >= threshold && temp_end != 0 {
            temp_end = 0;
        }
        if prob >= threshold && !triggered {
            triggered = true;
            current_start = sample_pos;
            continue;
        }
        if prob < neg_threshold && triggered {
            if temp_end == 0 {
                temp_end = sample_pos;
            }
            if sample_pos.saturating_sub(temp_end) >= min_silence_samples {
                if temp_end.saturating_sub(current_start) >= min_speech_samples {
                    raw.push((current_start, temp_end));
                }
                current_start = 0;
                temp_end = 0;
                triggered = false;
            }
        }
    }

    if triggered {
        let end = if temp_end != 0 {
            temp_end
        } else {
            total_samples
        };
        if end.saturating_sub(current_start) >= min_speech_samples {
            raw.push((current_start, end.min(total_samples)));
        }
    }

    // Apply padding and clamp/merge overlaps.
    let mut segments: Vec<SpeechSegment> = Vec::with_capacity(raw.len());
    for (s, e) in raw {
        let padded_s = s.saturating_sub(speech_pad_samples);
        let padded_e = (e + speech_pad_samples).min(total_samples);
        let start_secs = padded_s as f32 / SAMPLE_RATE as f32;
        let end_secs = padded_e as f32 / SAMPLE_RATE as f32;
        if let Some(last) = segments.last_mut() {
            if start_secs <= last.end_secs {
                if end_secs > last.end_secs {
                    last.end_secs = end_secs;
                }
                continue;
            }
        }
        segments.push(SpeechSegment {
            start_secs,
            end_secs,
        });
    }
    segments
}

fn conv1d_relu(conv: &Conv1d, input: &[f32], t_in: usize, out: &mut [f32], t_out: usize) {
    let pad = 1usize; // k=3, pad=1 for all 4 Silero encoder layers
    let mut oc = 0;
    while oc < conv.out_c {
        let bias = conv.bias[oc];
        let w_oc = &conv.weight[oc * conv.in_c * conv.k..(oc + 1) * conv.in_c * conv.k];
        let mut t = 0;
        while t < t_out {
            let mut acc = bias;
            let in_center = t * conv.stride;
            let mut ic = 0;
            while ic < conv.in_c {
                let in_row = &input[ic * t_in..(ic + 1) * t_in];
                let w_row = &w_oc[ic * conv.k..(ic + 1) * conv.k];
                let mut ki = 0;
                while ki < conv.k {
                    if in_center + ki >= pad && in_center + ki - pad < t_in {
                        acc += w_row[ki] * in_row[in_center + ki - pad];
                    }
                    ki += 1;
                }
                ic += 1;
            }
            out[oc * t_out + t] = if acc > 0.0 { acc } else { 0.0 };
            t += 1;
        }
        oc += 1;
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_extraction_hysteresis_and_padding() {
        // 32 ms per window: 10 windows = 320 ms speech, 5 windows silence, 10 windows speech.
        let mut probs = vec![0.02f32; 5];
        probs.extend(vec![0.85; 10]);
        probs.extend(vec![0.02; 5]);
        probs.extend(vec![0.90; 10]);
        probs.extend(vec![0.02; 5]);
        let segs = segments_from_probs(
            &probs,
            probs.len() * WINDOW_SAMPLES,
            SegmentParams::default(),
        );
        assert_eq!(segs.len(), 2, "{segs:?}");
        assert!(segs[0].end_secs > segs[0].start_secs);
        assert!(segs[1].start_secs > segs[0].end_secs);
    }

    #[test]
    fn real_silero_model_distinguishes_speech_from_silence() {
        let (Ok(model_path), Ok(wav_path)) = (
            std::env::var("VOXASR_TEST_SILERO_VAD"),
            std::env::var("VOXASR_TEST_WAV"),
        ) else {
            return;
        };
        let bytes = std::fs::read(&model_path).unwrap();
        let vad = SileroVad::from_bytes(&bytes).unwrap();

        // Pure silence -> no speech segments, low probabilities.
        let silence = vec![0.0f32; 16_000 * 2];
        let sil_probs = vad.probs(&silence);
        let max_sil = sil_probs.iter().copied().fold(0.0f32, f32::max);
        assert!(max_sil < 0.2, "silence max prob too high: {max_sil}");
        assert!(vad.segments(&silence, SegmentParams::default()).is_empty());

        // Real speech fixture -> high probabilities and detected speech segments.
        let samples = crate::wav::parse(&std::fs::read(&wav_path).unwrap()).unwrap();
        let speech_probs = vad.probs(&samples);
        let max_sp = speech_probs.iter().copied().fold(0.0f32, f32::max);
        let segs = vad.segments(&samples, SegmentParams::default());
        assert!(max_sp > 0.8, "speech max prob too low: {max_sp}");
        assert!(!segs.is_empty(), "expected speech segments");
    }
}
