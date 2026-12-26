//! Whisper's log-mel spectrogram, computed as whisper.cpp's
//! `log_mel_spectrogram` does (v1.8.3, MIT, ggml-org): the same recursive
//! FFT with a DFT at odd lengths, the same sine/cosine tables and periodic
//! Hann window, power summed against the filters in groups of four in f32
//! and then in f64, log10 with a 1e-10 floor, clamped to the maximum less
//! 8 and mapped by (v + 4) / 4. Translated from whisper-rt's port, which is
//! bit-identical to whisper.cpp on its fixtures.
//!
//! The audio is padded as whisper.cpp pads it: 30 s of zeros after, and the
//! first 200 samples reflected before. Frames past the audio and its
//! reflection see only zeros, so they are not computed: their value is
//! log10(1e-10), exactly what computing them gives.

use crate::par::{Parallel, Slots};

pub const SAMPLE_RATE: usize = 16000;
pub const N_FFT: usize = 400;
pub const HOP_LENGTH: usize = 160;

const PI: f64 = std::f64::consts::PI;

/// `n_mel` rows of `n_len` frames (`data[mel * n_len + frame]`).
pub struct Mel {
    pub n_mel: usize,
    pub n_len: usize,
    /// Frames the audio itself covers, before the 30 s of padding
    /// (whisper.cpp's `n_len_org`).
    pub n_len_org: usize,
    pub data: Vec<f32>,
}

/// The sine and cosine tables and Hann window of whisper.cpp's global cache.
pub struct Tables {
    sin: Vec<f32>,
    cos: Vec<f32>,
    hann: Vec<f32>,
}

impl Tables {
    pub fn new() -> Tables {
        let mut sin = Vec::with_capacity(N_FFT);
        let mut cos = Vec::with_capacity(N_FFT);
        let mut hann = Vec::with_capacity(N_FFT);
        for i in 0..N_FFT {
            let theta = (2.0 * PI * i as f64) / N_FFT as f64;
            sin.push((theta as f32).sin());
            cos.push((theta as f32).cos());
            hann.push((0.5 * (1.0 - (theta as f32).cos() as f64)) as f32);
        }
        Tables { sin, cos, hann }
    }
}

impl Default for Tables {
    fn default() -> Self {
        Tables::new()
    }
}

fn dft(input: &[f32], out: &mut [f32], t: &Tables) {
    let n = input.len();
    let step = N_FFT / n;
    for k in 0..n {
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for j in 0..n {
            let idx = (k * j * step) % N_FFT;
            re = re + input[j] * t.cos[idx];
            im = im - input[j] * t.sin[idx];
        }
        out[2 * k] = re;
        out[2 * k + 1] = im;
    }
}

/// Recursive radix-2 FFT of `inp[..n]`, falling back to the DFT at odd
/// lengths, with whisper.cpp's scratch layout: `inp[n..]` holds the even
/// and then the odd half, `out[2n..]` and `out[3n..]` their transforms
/// (`inp` at least 2n long, `out` at least 8n), so nothing is allocated.
fn fft(inp: &mut [f32], n: usize, out: &mut [f32], t: &Tables) {
    if n == 1 {
        out[0] = inp[0];
        out[1] = 0.0;
        return;
    }
    let half = n / 2;
    if n - half * 2 == 1 {
        dft(&inp[..n], out, t);
        return;
    }
    {
        let (a, b) = inp.split_at_mut(n);
        for i in 0..half {
            b[i] = a[2 * i];
        }
    }
    fft(&mut inp[n..], half, &mut out[2 * n..], t);
    {
        let (a, b) = inp.split_at_mut(n);
        for i in 0..half {
            b[i] = a[2 * i + 1];
        }
    }
    fft(&mut inp[n..], half, &mut out[3 * n..], t);
    let step = N_FFT / n;
    let (o, rest) = out.split_at_mut(2 * n);
    let (even_fft, rest) = rest.split_at(n);
    let odd_fft = &rest[..n];
    for k in 0..half {
        let idx = k * step;
        let re = t.cos[idx];
        let im = -t.sin[idx];
        let re_odd = odd_fft[2 * k];
        let im_odd = odd_fft[2 * k + 1];
        o[2 * k] = even_fft[2 * k] + re * re_odd - im * im_odd;
        o[2 * k + 1] = even_fft[2 * k + 1] + re * im_odd + im * re_odd;
        o[2 * (k + half)] = even_fft[2 * k] - re * re_odd + im * im_odd;
        o[2 * (k + half) + 1] = even_fft[2 * k + 1] - re * im_odd - im * re_odd;
    }
}

/// Scratch for one thread's frames.
struct Scratch {
    fft_in: Vec<f32>,
    fft_out: Vec<f32>,
    power: Vec<f32>,
}

/// One frame's log10 mel energies into `col` (`n_mel` values).
fn frame(samples: &[f32], n_samples: usize, filters: &[f32], n_mel: usize, n_fft: usize, t: &Tables, f: usize, col: &mut [f32], sc: &mut Scratch) {
    let offset = f * HOP_LENGTH;
    let available = if n_samples - offset < N_FFT { n_samples - offset } else { N_FFT };
    for j in 0..available {
        sc.fft_in[j] = t.hann[j] * samples[offset + j];
    }
    for j in available..N_FFT {
        sc.fft_in[j] = 0.0;
    }
    fft(&mut sc.fft_in, N_FFT, &mut sc.fft_out, t);
    let power = &mut sc.power;
    let fft_out = &sc.fft_out;
    for j in 0..n_fft {
        power[j] = fft_out[2 * j] * fft_out[2 * j] + fft_out[2 * j + 1] * fft_out[2 * j + 1];
    }
    for j in 0..n_mel {
        let row = &filters[j * n_fft..(j + 1) * n_fft];
        let mut sum = 0.0f64;
        let mut k = 0;
        while k + 3 < n_fft {
            let g = power[k] * row[k] + power[k + 1] * row[k + 1] + power[k + 2] * row[k + 2] + power[k + 3] * row[k + 3];
            sum += g as f64;
            k += 4;
        }
        while k < n_fft {
            sum += (power[k] * row[k]) as f64;
            k += 1;
        }
        let clamped = if sum > 1e-10 { sum } else { 1e-10 };
        col[j] = clamped.log10() as f32;
    }
}

/// The normalized log-mel spectrogram of 16 kHz mono `samples`, with the
/// model's filters (`n_mel` rows of `n_fft` = 201 weights).
pub fn log_mel(samples: &[f32], filters: &[f32], n_mel: usize, n_fft: usize, t: &Tables, par: &dyn Parallel) -> Mel {
    let n_samples = samples.len();
    let stage_1_pad = SAMPLE_RATE * 30;
    let stage_2_pad = N_FFT / 2;
    let padded_len = n_samples + stage_1_pad + stage_2_pad * 2;
    let mut padded = vec![0.0f32; padded_len];
    padded[stage_2_pad..stage_2_pad + n_samples].copy_from_slice(samples);
    // Samples 1..=200 reflected into the start (std::reverse_copy).
    for i in 0..stage_2_pad {
        let from = stage_2_pad - i;
        padded[i] = if from < n_samples { samples[from] } else { 0.0 };
    }
    let n_len = (padded_len - N_FFT) / HOP_LENGTH;
    let with_audio = n_samples + stage_2_pad;
    let computed = (with_audio / HOP_LENGTH + 1).min(n_len);

    // Frame-major while computing, so jobs write disjoint runs.
    let mut by_frame = vec![(1e-10f64).log10() as f32; n_len * n_mel];
    {
        let per = 16usize;
        let jobs = computed.div_ceil(per);
        let mut sizes = Vec::with_capacity(jobs);
        for j in 0..jobs {
            sizes.push((per.min(computed - j * per)) * n_mel);
        }
        let slots = Slots::new(&mut by_frame[..computed * n_mel], &sizes);
        let padded = &padded;
        par.run(jobs, &|j| {
            let Some(out) = slots.take(j) else { return };
            let mut sc = Scratch { fft_in: vec![0.0f32; 2 * N_FFT], fft_out: vec![0.0f32; 8 * N_FFT], power: vec![0.0f32; n_fft] };
            for (i, col) in out.chunks_mut(n_mel).enumerate() {
                frame(padded, with_audio, filters, n_mel, n_fft, t, j * per + i, col, &mut sc);
            }
        });
    }

    let mut data = vec![0.0f32; n_mel * n_len];
    let mut max = -1e20f64;
    for i in 0..n_len {
        for j in 0..n_mel {
            let v = by_frame[i * n_mel + j];
            data[j * n_len + i] = v;
            if v as f64 > max {
                max = v as f64;
            }
        }
    }
    let floor = max - 8.0;
    for v in data.iter_mut() {
        let x = if (*v as f64) < floor { floor as f32 } else { *v };
        *v = ((x as f64 + 4.0) / 4.0) as f32;
    }
    // 1 + (n_samples + 200 - 400) / 160 in whisper.cpp's signed arithmetic.
    let n_len_org = if n_samples + stage_2_pad >= N_FFT { 1 + (n_samples + stage_2_pad - N_FFT) / HOP_LENGTH } else { 1 };
    Mel { n_mel, n_len, n_len_org, data }
}

/// Unpadded Whisper log-mel spectrogram matching HuggingFace
/// `WhisperFeatureExtractor(padding=True, truncation=False)` sliced to the
/// valid audio frames (`n_len = samples.len() / HOP_LENGTH`): reflect-padded
/// by `N_FFT / 2` on both ends, log10 with a 1e-10 floor, clamped to `max - 8`
/// over the valid frames only, and mapped by `(v + 4) / 4`.
pub fn log_mel_unpadded(samples: &[f32], filters: &[f32], n_mel: usize, n_fft: usize, t: &Tables, par: &dyn Parallel) -> Mel {
    let n_samples = samples.len();
    let n_len = n_samples / HOP_LENGTH;
    if n_len == 0 {
        return Mel { n_mel, n_len: 0, n_len_org: 0, data: Vec::new() };
    }
    let pad = N_FFT / 2;
    let padded_len = n_samples + 2 * pad;
    let mut padded = vec![0.0f32; padded_len];
    padded[pad..pad + n_samples].copy_from_slice(samples);
    // Reflect padding on left: samples[pad], samples[pad-1], ..., samples[1]
    for i in 0..pad {
        let from = pad - i;
        padded[i] = if from < n_samples { samples[from] } else { 0.0 };
    }
    // Reflect padding on right: samples[n-2], samples[n-3], ...
    for i in 0..pad {
        let from = n_samples.saturating_sub(2 + i);
        padded[pad + n_samples + i] = if n_samples > 1 && 2 + i <= n_samples { samples[from] } else { 0.0 };
    }

    let mut by_frame = vec![(1e-10f64).log10() as f32; n_len * n_mel];
    {
        let per = 16usize;
        let jobs = n_len.div_ceil(per);
        let mut sizes = Vec::with_capacity(jobs);
        for j in 0..jobs {
            sizes.push((per.min(n_len - j * per)) * n_mel);
        }
        let slots = Slots::new(&mut by_frame, &sizes);
        let padded = &padded;
        par.run(jobs, &|j| {
            let Some(out) = slots.take(j) else { return };
            let mut sc = Scratch { fft_in: vec![0.0f32; 2 * N_FFT], fft_out: vec![0.0f32; 8 * N_FFT], power: vec![0.0f32; n_fft] };
            for (i, col) in out.chunks_mut(n_mel).enumerate() {
                frame(padded, padded_len, filters, n_mel, n_fft, t, j * per + i, col, &mut sc);
            }
        });
    }

    let mut data = vec![0.0f32; n_mel * n_len];
    let mut max = -1e20f64;
    for i in 0..n_len {
        for j in 0..n_mel {
            let v = by_frame[i * n_mel + j];
            data[j * n_len + i] = v;
            if v as f64 > max {
                max = v as f64;
            }
        }
    }
    let floor = max - 8.0;
    for v in data.iter_mut() {
        let x = if (*v as f64) < floor { floor as f32 } else { *v };
        *v = ((x as f64 + 4.0) / 4.0) as f32;
    }
    Mel { n_mel, n_len, n_len_org: n_len, data }
}
