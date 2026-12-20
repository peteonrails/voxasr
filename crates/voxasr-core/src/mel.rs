//! Log-mel frontend, following NeMo's AudioToMelSpectrogramPreprocessor
//! (FilterbankFeatures): pre-emphasis, a centered STFT with a symmetric Hann
//! window zero-padded to n_fft, power spectrum, a Slaney-normalized mel
//! filterbank (librosa's construction, htk = false), log with an additive
//! guard of 2^-24, and (when the model asks for it) per-feature
//! normalization over the utterance. Dither is a training-time augmentation
//! and is not applied.
//!
//! Without normalization a frame depends only on the samples under its
//! window, so frames can be computed as audio arrives
//! ([`Frontend::compute_range`]) and equal the whole-clip result.

pub struct MelConfig {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop: usize,
    pub n_mels: usize,
    pub f_min: f64,
    pub f_max: f64,
    pub preemph: f32,
    /// Per-feature normalization over the clip (NeMo `normalize =
    /// per_feature`); off for `normalize = none`.
    pub normalize: bool,
}

pub struct Frontend {
    pub cfg: MelConfig,
    /// Keep the centered STFT's last frame as padding: `n / hop + 1`
    /// frames, statistics over the `n / hop` valid ones, the last frame set
    /// to 0 (NeMo's pad value) after normalization. Cohere's reference
    /// behaviour (measured); Parakeet's drops the frame.
    pub pad_frame: bool,
    window: Vec<f64>,   // n_fft long, the win_length Hann centered
    filters: Vec<f32>,  // [n_mels][n_bins]
    n_bins: usize,
    /// Nonzero bin range [lo, hi) of each filter: the filters are
    /// triangles a few bins wide, so the product skips the zeros.
    band_lo: Vec<usize>,
    band_hi: Vec<usize>,
    cos_tab: Vec<f64>,
    sin_tab: Vec<f64>,
    bitrev: Vec<usize>,
}

fn hz_to_mel(f: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / logstep
    } else {
        f / f_sp
    }
}

fn mel_to_hz(m: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if m >= min_log_mel {
        min_log_hz * (logstep * (m - min_log_mel)).exp()
    } else {
        f_sp * m
    }
}

impl Frontend {
    pub fn new(cfg: MelConfig) -> Result<Frontend, String> {
        let n_fft = cfg.n_fft;
        if n_fft < 4 || (n_fft & (n_fft - 1)) != 0 || cfg.win_length > n_fft || cfg.win_length < 2 {
            return Err(String::from("mel: n_fft must be a power of two >= win_length"));
        }
        let n_bins = n_fft / 2 + 1;
        // Symmetric Hann (torch.hann_window(periodic=False)), centered in n_fft.
        let mut window = vec![0.0f64; n_fft];
        let off = (n_fft - cfg.win_length) / 2;
        let denom = (cfg.win_length - 1) as f64;
        let mut i = 0;
        while i < cfg.win_length {
            let x = 2.0 * std::f64::consts::PI * (i as f64) / denom;
            window[off + i] = 0.5 - 0.5 * x.cos();
            i += 1;
        }
        // Mel filterbank.
        let n_mels = cfg.n_mels;
        let mut fft_freqs = vec![0.0f64; n_bins];
        let mut b = 0;
        while b < n_bins {
            fft_freqs[b] = (b as f64) * (cfg.sample_rate as f64) / (n_fft as f64);
            b += 1;
        }
        let m_lo = hz_to_mel(cfg.f_min);
        let m_hi = hz_to_mel(cfg.f_max);
        let mut mel_f = vec![0.0f64; n_mels + 2];
        let mut k = 0;
        while k < n_mels + 2 {
            let m = m_lo + (m_hi - m_lo) * (k as f64) / ((n_mels + 1) as f64);
            mel_f[k] = mel_to_hz(m);
            k += 1;
        }
        let mut filters = vec![0.0f32; n_mels * n_bins];
        let mut m = 0;
        while m < n_mels {
            let lower_w = mel_f[m + 1] - mel_f[m];
            let upper_w = mel_f[m + 2] - mel_f[m + 1];
            let enorm = 2.0 / (mel_f[m + 2] - mel_f[m]);
            let mut b = 0;
            while b < n_bins {
                let lower = (fft_freqs[b] - mel_f[m]) / lower_w;
                let upper = (mel_f[m + 2] - fft_freqs[b]) / upper_w;
                let mut w = if lower < upper { lower } else { upper };
                if w < 0.0 {
                    w = 0.0;
                }
                filters[m * n_bins + b] = (w * enorm) as f32;
                b += 1;
            }
            m += 1;
        }
        // FFT tables.
        let mut cos_tab = vec![0.0f64; n_fft / 2];
        let mut sin_tab = vec![0.0f64; n_fft / 2];
        let mut i = 0;
        while i < n_fft / 2 {
            let a = -2.0 * std::f64::consts::PI * (i as f64) / (n_fft as f64);
            cos_tab[i] = a.cos();
            sin_tab[i] = a.sin();
            i += 1;
        }
        let mut bits = 0;
        while (1usize << bits) < n_fft {
            bits += 1;
        }
        let mut bitrev = vec![0usize; n_fft];
        let mut i = 0;
        while i < n_fft {
            let mut r = 0usize;
            let mut j = 0;
            while j < bits {
                if (i >> j) & 1 == 1 {
                    r |= 1 << (bits - 1 - j);
                }
                j += 1;
            }
            bitrev[i] = r;
            i += 1;
        }
        let (band_lo, band_hi) = bands(&filters, n_mels, n_bins);
        Ok(Frontend { cfg, pad_frame: false, window, filters, n_bins, band_lo, band_hi, cos_tab, sin_tab, bitrev })
    }

    /// Use a model's own tables instead of the computed ones: `filters`
    /// `[n_mels][n_bins]` and/or the `win_length`-long `window` (centered in
    /// n_fft). Cohere's file carries both; its filterbank is the computed
    /// one rounded to bfloat16, as the checkpoint stored it.
    pub fn set_tables(&mut self, filters: Option<&[f32]>, window: Option<&[f32]>) -> Result<(), String> {
        let (n_mels, n_bins, n_fft, wl) = (self.cfg.n_mels, self.n_bins, self.cfg.n_fft, self.cfg.win_length);
        if let Some(f) = filters {
            if f.len() != n_mels * n_bins {
                return Err(String::from("mel: filterbank has the wrong shape"));
            }
            self.filters = f.to_vec();
            let (lo, hi) = bands(&self.filters, n_mels, n_bins);
            self.band_lo = lo;
            self.band_hi = hi;
        }
        if let Some(w) = window {
            if w.len() != wl {
                return Err(String::from("mel: window has the wrong length"));
            }
            let off = (n_fft - wl) / 2;
            self.window = vec![0.0f64; n_fft];
            for i in 0..wl {
                self.window[off + i] = w[i] as f64;
            }
        }
        Ok(())
    }
}

/// Nonzero bin range [lo, hi) of each filter.
fn bands(filters: &[f32], n_mels: usize, n_bins: usize) -> (Vec<usize>, Vec<usize>) {
    let mut band_lo = vec![0usize; n_mels];
    let mut band_hi = vec![0usize; n_mels];
    let mut m = 0;
    while m < n_mels {
        let mut lo = n_bins;
        let mut hi = 0;
        let mut b = 0;
        while b < n_bins {
            if filters[m * n_bins + b] != 0.0 {
                if b < lo {
                    lo = b;
                }
                hi = b + 1;
            }
            b += 1;
        }
        if lo > hi {
            lo = hi;
        }
        band_lo[m] = lo;
        band_hi[m] = hi;
        m += 1;
    }
    (band_lo, band_hi)
}

impl Frontend {
    /// Number of feature frames for `n_samples` of audio (centered STFT).
    ///
    /// The centered STFT has `n / hop + 1` frames; the last one, which only
    /// reaches into the padding past the audio, is dropped, as
    /// transcribe.cpp 0.5.2 does for Parakeet (measured: transcripts of audio
    /// cut mid-word match only without it). With `pad_frame` it is kept as
    /// padding.
    pub fn n_frames(&self, n_samples: usize) -> usize {
        n_samples / self.cfg.hop + self.pad_frame as usize
    }

    fn fft(&self, re: &mut [f64], im: &mut [f64]) {
        let n = self.cfg.n_fft;
        let mut i = 0;
        while i < n {
            let j = self.bitrev[i];
            if j > i {
                let t = re[i];
                re[i] = re[j];
                re[j] = t;
                let t = im[i];
                im[i] = im[j];
                im[j] = t;
            }
            i += 1;
        }
        let mut size = 2;
        while size <= n {
            let half = size / 2;
            let step = n / size;
            let mut start = 0;
            while start < n {
                let mut k = 0;
                while k < half {
                    let wr = self.cos_tab[k * step];
                    let wi = self.sin_tab[k * step];
                    let a = start + k;
                    let b = a + half;
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                    k += 1;
                }
                start += size;
            }
            size *= 2;
        }
    }

    /// Pre-emphasis of `audio`, `prev` being the sample before it (`None`
    /// at the start of a clip, where the first sample is kept as is).
    pub fn preemphasize(&self, audio: &[f32], prev: Option<f32>, out: &mut Vec<f64>) {
        let a = self.cfg.preemph as f64;
        let mut last = prev;
        for &v in audio {
            let y = match last {
                Some(p) => (v as f64) - a * (p as f64),
                None => v as f64,
            };
            out.push(y);
            last = Some(v);
        }
    }

    /// Frames `first .. first + frames` as [frames][n_mels], unnormalized.
    /// `x` holds pre-emphasized samples `x_base .. x_base + x.len()` of a
    /// clip; samples outside `0 .. n_total` are the STFT's zero padding, and
    /// every other sample a frame reads must be in `x`. Frame t reads
    /// samples `t * hop - n_fft / 2 .. t * hop + n_fft / 2`.
    pub fn compute_range(&self, x: &[f64], x_base: usize, n_total: usize, first: usize, frames: usize, out: &mut [f32], par: &dyn crate::par::Parallel) {
        let n_fft = self.cfg.n_fft;
        let hop = self.cfg.hop;
        let n_mels = self.cfg.n_mels;
        let n_bins = self.n_bins;
        let pad = n_fft / 2;
        let guard = 1.0f64 / 16777216.0;
        // Frames are independent: split them across threads.
        let frame = |at: usize, chunk: &mut [f32]| {
            let mut re = vec![0.0f64; n_fft];
            let mut im = vec![0.0f64; n_fft];
            let mut power = vec![0.0f64; n_bins];
            let rows = chunk.len() / n_mels;
            let mut r = 0;
            while r < rows {
                let t = first + at + r;
                // Frame t covers padded[t*hop .. t*hop + n_fft], padded = pad zeros + x + pad zeros.
                let mut k = 0;
                while k < n_fft {
                    let pos = t * hop + k;
                    let v = if pos >= pad && pos - pad < n_total { x[pos - pad - x_base] } else { 0.0 };
                    re[k] = v * self.window[k];
                    im[k] = 0.0;
                    k += 1;
                }
                self.fft(&mut re, &mut im);
                let mut b = 0;
                while b < n_bins {
                    power[b] = re[b] * re[b] + im[b] * im[b];
                    b += 1;
                }
                let mut m = 0;
                while m < n_mels {
                    let mut acc = 0.0f64;
                    let row = m * n_bins;
                    let mut b = self.band_lo[m];
                    while b < self.band_hi[m] {
                        acc += (self.filters[row + b] as f64) * power[b];
                        b += 1;
                    }
                    chunk[r * n_mels + m] = (acc + guard).ln() as f32;
                    m += 1;
                }
                r += 1;
            }
        };
        let parts = par.threads().min(frames / 8 + 1);
        crate::par::rows_mut(par, &mut out[..frames * n_mels], n_mels, frames, parts, &frame);
    }

    /// Features as [n_frames][n_mels], row-major. `out` must hold
    /// n_frames(audio.len()) * n_mels values.
    pub fn compute(&self, audio: &[f32], out: &mut [f32], par: &dyn crate::par::Parallel) {
        let n_mels = self.cfg.n_mels;
        let n = audio.len();
        let frames = self.n_frames(n);
        let mut x: Vec<f64> = Vec::with_capacity(n);
        self.preemphasize(audio, None, &mut x);
        self.compute_range(&x, 0, n, 0, frames, out, par);
        if !self.cfg.normalize {
            return;
        }
        // Statistics over the valid frames; a padding frame (`pad_frame`) is 0.
        let valid = (n / self.cfg.hop).min(frames);
        // Per-feature normalization (unbiased std, +1e-5 on the std).
        let mut m = 0;
        while m < n_mels {
            let mut mean = 0.0f64;
            let mut t = 0;
            while t < valid {
                mean += out[t * n_mels + m] as f64;
                t += 1;
            }
            mean /= valid.max(1) as f64;
            let mut var = 0.0f64;
            let mut t = 0;
            while t < valid {
                let d = (out[t * n_mels + m] as f64) - mean;
                var += d * d;
                t += 1;
            }
            let denom = if valid > 1 { (valid - 1) as f64 } else { 1.0 };
            let std = (var / denom).sqrt() + 1e-5;
            let mut t = 0;
            while t < frames {
                let v = if t < valid { ((out[t * n_mels + m] as f64) - mean) / std } else { 0.0 };
                out[t * n_mels + m] = v as f32;
                t += 1;
            }
            m += 1;
        }
    }
}
