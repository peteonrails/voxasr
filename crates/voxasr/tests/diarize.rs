//! Diarizer stream properties on real audio, on the CPU. Needs the
//! Sortformer GGUF and a WAV: VOXASR_SORTFORMER_MODEL and VOXASR_DIAR_WAV
//! (defaults: the research checkout's model and mix4 fixture). Skipped, with
//! a note, when either is missing.

use voxasr::device::Choice;
use voxasr::{DiarUpdate, DiarizeMode, DiarizeParams, Runtime, RuntimeOptions, Turn};

fn inputs() -> Option<(String, Vec<f32>)> {
    let home = std::env::var("HOME").unwrap_or_default();
    let model = std::env::var("VOXASR_SORTFORMER_MODEL").unwrap_or(format!("{}/Work/voxasr-research/models/diar_streaming_sortformer_4spk-v2.1-Q8_0.gguf", home));
    let wav = std::env::var("VOXASR_DIAR_WAV").unwrap_or(format!("{}/Work/voxasr-research/data/bench/mix4.wav", home));
    let (Ok(_), Ok(bytes)) = (std::fs::metadata(&model), std::fs::read(&wav)) else {
        eprintln!("skipped: no Sortformer model or audio (set VOXASR_SORTFORMER_MODEL, VOXASR_DIAR_WAV)");
        return None;
    };
    Some((model, voxasr::wav::parse(&bytes).expect("wav")))
}

/// Run the stream over `pcm` in `feed`-sample slices, flushing at the end.
fn run(d: &mut voxasr::DiarizeStream, pcm: &[f32], feed: usize) -> (Vec<f32>, Vec<Turn>) {
    let mut probs = Vec::new();
    let mut turns = Vec::new();
    let mut take = |u: DiarUpdate| {
        probs.extend(u.probs);
        turns.extend(u.turns);
    };
    for part in pcm.chunks(feed) {
        take(d.feed(part).unwrap());
    }
    take(d.flush().unwrap());
    (probs, whole(turns))
}

/// The latest report of each (slot, start).
fn whole(mut t: Vec<Turn>) -> Vec<Turn> {
    t.sort_by_key(|x| (x.slot, x.t0_ms, x.t1_ms));
    let mut out: Vec<Turn> = Vec::new();
    for x in t {
        match out.last_mut() {
            Some(l) if l.slot == x.slot && l.t0_ms == x.t0_ms => *l = x,
            _ => out.push(x),
        }
    }
    out
}

#[test]
fn fixed_grid_is_slice_and_snapshot_invariant() {
    let Some((path, pcm)) = inputs() else { return };
    let rt = Runtime::new(RuntimeOptions { threads: 4, ..Default::default() }).unwrap();
    let model = rt.load(&path, &Choice::Cpu).unwrap();
    let p = DiarizeParams { mode: DiarizeMode::FixedGrid, ..Default::default() };
    let mut d = model.diarizer(p).unwrap();
    let (whole_probs, whole_turns) = run(&mut d, &pcm, pcm.len());
    assert!(!whole_turns.is_empty() && whole_turns.iter().all(|t| !t.open && t.t1_ms > t.t0_ms));
    for secs in [7usize, 1] {
        d.reset();
        let (p2, t2) = run(&mut d, &pcm, secs * 16000);
        assert!(p2 == whole_probs, "{} s feeds changed the probabilities", secs);
        assert!(t2 == whole_turns, "{} s feeds changed the turns", secs);
    }
    // Half, snapshot, a new stream restores and finishes.
    d.reset();
    let half = pcm.len() / 2 / 16000 * 16000;
    let mut probs = Vec::new();
    let mut turns = Vec::new();
    for part in pcm[..half].chunks(16000) {
        let u = d.feed(part).unwrap();
        probs.extend(u.probs);
        turns.extend(u.turns);
    }
    let snap = d.snapshot();
    let mut e = model.diarizer(p).unwrap();
    e.restore(&snap).unwrap();
    assert_eq!(e.samples_fed() as usize, half);
    for part in pcm[half..].chunks(16000) {
        let u = e.feed(part).unwrap();
        probs.extend(u.probs);
        turns.extend(u.turns);
    }
    let u = e.flush().unwrap();
    probs.extend(u.probs);
    turns.extend(u.turns);
    assert!(probs == whole_probs, "restore changed the probabilities");
    assert!(whole(turns) == whole_turns, "restore changed the turns");
    // A snapshot from other settings is refused.
    let mut f = model.diarizer(DiarizeParams::default()).unwrap();
    assert!(f.restore(&snap).is_err());
}

#[test]
fn on_feed_commits_each_feed() {
    let Some((path, pcm)) = inputs() else { return };
    let rt = Runtime::new(RuntimeOptions { threads: 4, ..Default::default() }).unwrap();
    let model = rt.load(&path, &Choice::Cpu).unwrap();
    let mut d = model.diarizer(DiarizeParams { mode: DiarizeMode::OnFeed { min_chunk_ms: 0 }, ..Default::default() }).unwrap();
    let mut fed = 0usize;
    let mut last_committed = 0i64;
    for part in pcm.chunks(30 * 16000) {
        let u = d.feed(part).unwrap();
        fed += part.len();
        let fed_ms = (fed / 16) as i64;
        assert!(u.committed_ms >= last_committed && u.committed_ms <= fed_ms);
        if part.len() == 30 * 16000 {
            assert!(fed_ms - u.committed_ms <= 170, "mode A left {} ms pending", fed_ms - u.committed_ms);
        }
        // Open turns end exactly at the commit point.
        assert!(u.turns.iter().all(|t| !t.open || t.t1_ms == u.committed_ms));
        last_committed = u.committed_ms;
    }
    let u = d.flush().unwrap();
    assert!(u.turns.iter().all(|t| !t.open));
    assert_eq!(u.committed_ms, (pcm.len() / 160 + 7) as i64 / 8 * 80);
}

#[test]
fn stream_is_send() {
    fn send<T: Send>() {}
    send::<voxasr::DiarizeStream>();
    send::<std::sync::Arc<voxasr::Model>>();
}

/// Build a small, valid, 8-speaker Nemotron-3-Diarization GGUF v3 file
/// (BF16 linear weights, F16 upsample conv, F32 norms/biases/frontend).
fn synthetic_nemotron3_diar_gguf() -> Vec<u8> {
    use voxasr::core::gguf::{TYPE_BF16, TYPE_F16, TYPE_F32};
    use voxasr::core::kernels::f32_to_f16;

    struct Builder {
        kvs: Vec<(String, u32, Vec<u8>)>,
        tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    }
    impl Builder {
        fn kv_str(&mut self, k: &str, v: &str) {
            let mut b = Vec::new();
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            b.extend_from_slice(v.as_bytes());
            self.kvs.push((k.to_string(), 8, b));
        }
        fn kv_u32(&mut self, k: &str, v: u32) {
            self.kvs.push((k.to_string(), 4, v.to_le_bytes().to_vec()));
        }
        fn kv_f32(&mut self, k: &str, v: f32) {
            self.kvs.push((k.to_string(), 6, v.to_le_bytes().to_vec()));
        }
        fn add_f32(&mut self, name: &str, dims: &[u64], data: &[f32]) {
            let mut raw = Vec::with_capacity(data.len() * 4);
            for &x in data {
                raw.extend_from_slice(&x.to_le_bytes());
            }
            self.tensors.push((name.to_string(), dims.to_vec(), TYPE_F32, raw));
        }
        fn add_bf16(&mut self, name: &str, dims: &[u64], data: &[f32]) {
            let mut raw = Vec::with_capacity(data.len() * 2);
            for &x in data {
                raw.extend_from_slice(&((x.to_bits() >> 16) as u16).to_le_bytes());
            }
            self.tensors.push((name.to_string(), dims.to_vec(), TYPE_BF16, raw));
        }
        fn add_f16(&mut self, name: &str, dims: &[u64], data: &[f32]) {
            let mut raw = Vec::with_capacity(data.len() * 2);
            for &x in data {
                raw.extend_from_slice(&f32_to_f16(x).to_le_bytes());
            }
            self.tensors.push((name.to_string(), dims.to_vec(), TYPE_F16, raw));
        }
        fn finish(self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
            for (k, ty, v) in &self.kvs {
                out.extend_from_slice(&(k.len() as u64).to_le_bytes());
                out.extend_from_slice(k.as_bytes());
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(v);
            }
            let mut data = Vec::new();
            for (name, dims, dtype, raw) in &self.tensors {
                while data.len() % 32 != 0 {
                    data.push(0);
                }
                let off = data.len() as u64;
                data.extend_from_slice(raw);
                out.extend_from_slice(&(name.len() as u64).to_le_bytes());
                out.extend_from_slice(name.as_bytes());
                out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &dim in dims {
                    out.extend_from_slice(&dim.to_le_bytes());
                }
                out.extend_from_slice(&dtype.to_le_bytes());
                out.extend_from_slice(&off.to_le_bytes());
            }
            while out.len() % 32 != 0 {
                out.push(0);
            }
            out.extend_from_slice(&data);
            out
        }
    }

    let n_layers = 2usize;
    let d = 32usize;
    let heads = 4usize;
    let d_ff = 64usize;
    let hd = 16usize;
    let n_mels = 16usize;
    let sub = 8usize;
    let up = 8usize;
    let n_spk = 8usize;
    let n_fft = 64usize;
    let win_len = 48usize;
    let hop = 160usize;
    let sr = 16000usize;
    let n_bins = n_fft / 2 + 1;
    let fin = n_mels * sub;

    let det = |seed: u32, n: usize, scale: f32| -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (((s >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    };

    let mut b = Builder { kvs: Vec::new(), tensors: Vec::new() };
    b.kv_str("general.architecture", "nemotron3_diar");
    b.kv_u32("stt.nemotron3_diar.max_speakers", n_spk as u32);
    b.kv_u32("stt.nemotron3_diar.frame_hop", (hop * sub) as u32);
    b.kv_u32("stt.nemotron3_diar.output_hop", hop as u32);
    b.kv_u32("stt.nemotron3_diar.upsample_factor", up as u32);
    b.kv_u32("stt.nemotron3_diar.encoder.n_layers", n_layers as u32);
    b.kv_u32("stt.nemotron3_diar.encoder.d_model", d as u32);
    b.kv_u32("stt.nemotron3_diar.encoder.n_heads", heads as u32);
    b.kv_u32("stt.nemotron3_diar.encoder.d_ff", d_ff as u32);
    b.kv_u32("stt.nemotron3_diar.encoder.feat_in", n_mels as u32);
    b.kv_u32("stt.nemotron3_diar.encoder.subsampling_factor", sub as u32);
    b.kv_str("stt.nemotron3_diar.encoder.subsampling", "feature_stacking");
    b.kv_f32("stt.nemotron3_diar.encoder.rope_base", 10000.0);
    b.kv_f32("stt.nemotron3_diar.encoder.rotary_fraction", 1.0);
    b.kv_f32("stt.nemotron3_diar.encoder.layer_norm_eps", 1e-5);
    b.kv_str("stt.nemotron3_diar.encoder.activation", "gelu");
    b.kv_u32("stt.nemotron3_diar.head.d_model", hd as u32);
    b.kv_u32("stt.nemotron3_diar.aosc.spkcache_sil_frames_per_spk", 1);
    b.kv_f32("stt.nemotron3_diar.aosc.pred_score_threshold", 0.25);
    b.kv_f32("stt.nemotron3_diar.aosc.scores_boost_latest", 0.05);
    b.kv_f32("stt.nemotron3_diar.aosc.sil_threshold", 0.2);
    b.kv_f32("stt.nemotron3_diar.aosc.strong_boost_rate", 0.75);
    b.kv_f32("stt.nemotron3_diar.aosc.weak_boost_rate", 1.5);
    b.kv_f32("stt.nemotron3_diar.aosc.min_pos_scores_rate", 0.5);
    b.kv_u32("stt.nemotron3_diar.aosc.max_index", 99999);
    b.kv_u32("stt.nemotron3_diar.stream.spkcache_len", 24);
    b.kv_u32("stt.nemotron3_diar.stream.fifo_len", 8);
    b.kv_u32("stt.nemotron3_diar.stream.chunk_len", 6);
    b.kv_u32("stt.nemotron3_diar.stream.chunk_right_context", 2);
    b.kv_u32("stt.nemotron3_diar.stream.spkcache_update_period", 6);
    b.kv_u32("stt.frontend.num_mels", n_mels as u32);
    b.kv_u32("stt.frontend.sample_rate", sr as u32);
    b.kv_u32("stt.frontend.n_fft", n_fft as u32);
    b.kv_u32("stt.frontend.win_length", win_len as u32);
    b.kv_u32("stt.frontend.hop_length", hop as u32);
    b.kv_str("stt.frontend.window", "hann_symmetric");
    b.kv_str("stt.frontend.normalize", "none");
    b.kv_f32("stt.frontend.dither", 0.0);
    b.kv_f32("stt.frontend.pre_emphasis", 0.97);

    let win: Vec<f32> = (0..win_len)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (win_len - 1) as f64).cos()) as f32)
        .collect();
    let mut fb = vec![0.0f32; n_mels * n_bins];
    for m in 0..n_mels {
        fb[m * n_bins + ((m + 1) * (n_bins - 1)) / (n_mels + 1)] = 1.0;
    }
    b.add_f32("frontend.window", &[win_len as u64], &win);
    b.add_f32("frontend.mel_filterbank", &[n_bins as u64, n_mels as u64], &fb);
    b.add_bf16("enc.pre_encode.proj.weight", &[fin as u64, d as u64], &det(11, d * fin, 0.08));
    b.add_f32("enc.embed.norm.weight", &[d as u64], &vec![1.0; d]);
    b.add_f32("enc.embed.norm.bias", &[d as u64], &vec![0.0; d]);
    for i in 0..n_layers {
        let p = format!("enc.blocks.{}", i);
        let s = (i as u32 + 1) * 100;
        b.add_f32(&format!("{}.norm_1.weight", p), &[d as u64], &vec![1.0; d]);
        b.add_f32(&format!("{}.norm_1.bias", p), &[d as u64], &vec![0.0; d]);
        b.add_bf16(&format!("{}.attn.qkv.weight", p), &[d as u64, (3 * d) as u64], &det(s + 1, 3 * d * d, 0.08));
        b.add_bf16(&format!("{}.attn.out.weight", p), &[d as u64, d as u64], &det(s + 2, d * d, 0.08));
        b.add_f32(&format!("{}.attn.out.bias", p), &[d as u64], &det(s + 3, d, 0.02));
        b.add_f32(&format!("{}.norm_2.weight", p), &[d as u64], &vec![1.0; d]);
        b.add_f32(&format!("{}.norm_2.bias", p), &[d as u64], &vec![0.0; d]);
        b.add_bf16(&format!("{}.ff.in.weight", p), &[d as u64, d_ff as u64], &det(s + 4, d_ff * d, 0.08));
        b.add_f32(&format!("{}.ff.in.bias", p), &[d_ff as u64], &det(s + 5, d_ff, 0.02));
        b.add_bf16(&format!("{}.ff.out.weight", p), &[d_ff as u64, d as u64], &det(s + 6, d * d_ff, 0.08));
        b.add_f32(&format!("{}.ff.out.bias", p), &[d as u64], &det(s + 7, d, 0.02));
    }
    b.add_f32("enc.final_norm.weight", &[d as u64], &vec![1.0; d]);
    b.add_f32("enc.final_norm.bias", &[d as u64], &vec![0.0; d]);
    b.add_bf16("diar.encoder_proj.weight", &[d as u64, hd as u64], &det(900, hd * d, 0.08));
    b.add_f32("diar.encoder_proj.bias", &[hd as u64], &det(901, hd, 0.02));
    b.add_f16("diar.upsample.conv.weight", &[3, hd as u64, (hd * up) as u64], &det(902, hd * up * hd * 3, 0.08));
    b.add_f32("diar.upsample.conv.bias", &[(hd * up) as u64], &det(903, hd * up, 0.02));
    b.add_bf16("diar.fc1.weight", &[hd as u64, hd as u64], &det(904, hd * hd, 0.08));
    b.add_f32("diar.fc1.bias", &[hd as u64], &det(905, hd, 0.02));
    b.add_bf16("diar.single_spk_head.weight", &[hd as u64, n_spk as u64], &det(906, n_spk * hd, 0.2));
    b.add_f32("diar.single_spk_head.bias", &[n_spk as u64], &[0.3, -0.3, 0.2, -0.2, 0.4, -0.4, 0.1, -0.1]);
    b.add_f32("diar.sil_emb", &[d as u64], &det(907, d, 0.1));
    b.finish()
}

#[test]
fn nemotron3_diar_runtime_cpu_and_vulkan_roundtrip() {
    let gguf = synthetic_nemotron3_diar_gguf();
    let path = std::env::temp_dir().join(format!("voxasr_nemotron3_diar_test_{}.gguf", std::process::id()));
    std::fs::write(&path, &gguf).expect("write synthetic gguf");
    let path_s = path.to_string_lossy().to_string();

    // 1. Inspect metadata.
    let info = Runtime::inspect(&path_s).expect("inspect nemotron3_diar");
    assert_eq!(info.architecture, "nemotron3_diar");
    assert_eq!(info.head, "diarizer");
    assert!(!info.transcribes());
    assert!(info.dtype_bytes.iter().any(|(dt, _)| dt == "BF16"));
    assert!(info.dtype_bytes.iter().any(|(dt, _)| dt == "F16"));
    assert!(info.dtype_bytes.iter().any(|(dt, _)| dt == "F32"));

    // 2. Load on CPU and verify offline == streaming, OnFeed, snapshot, presets.
    let rt = Runtime::new(RuntimeOptions { threads: 2, ..Default::default() }).unwrap();
    let model = rt.load(&path_s, &Choice::Cpu).expect("load on CPU");
    assert!(model.is_diarizer());
    assert_eq!(model.max_speakers(), Some(8));
    assert!(model.session().is_err());

    let pcm: Vec<f32> = (0..38_777)
        .map(|i| {
            let t = i as f32 / 16000.0;
            0.35 * (2.0 * std::f32::consts::PI * (200.0 + 150.0 * (t * 3.0).cos()) * t).sin()
        })
        .collect();
    let expected_frames = pcm.len() / 160;

    let p = DiarizeParams { mode: DiarizeMode::FixedGrid, preset: voxasr::Preset::Default, threshold: 0.5 };
    let off = model.diarize(&pcm, p).expect("offline diarize");
    assert_eq!(off.probs.len(), expected_frames * 8);
    assert!(off.probs.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
    assert_eq!(off.committed_ms, (expected_frames * 10) as i64);
    assert!(off.turns.iter().all(|t| !t.open && t.slot < 8 && t.t1_ms > t.t0_ms));

    let mut d = model.diarizer(p).expect("diarizer");
    assert_eq!(d.n_speakers(), 8);
    assert_eq!(d.frame_ms(), 10);
    let (inc_probs, inc_turns) = run(&mut d, &pcm, 2768);
    assert_eq!(inc_probs, off.probs);
    assert_eq!(inc_turns, off.turns);

    // OnFeed mode commits incrementally and finishes cleanly.
    let mut d_a = model
        .diarizer(DiarizeParams { mode: DiarizeMode::OnFeed { min_chunk_ms: 400 }, preset: voxasr::Preset::Default, threshold: 0.5 })
        .unwrap();
    let (a_probs, a_turns) = run(&mut d_a, &pcm, 16000);
    assert_eq!(a_probs.len(), expected_frames * 8);
    assert!(a_turns.iter().all(|t| !t.open && t.slot < 8));

    // Mid-stream snapshot/restore roundtrip.
    d.reset();
    let half = 19_200usize;
    let mut sp = Vec::new();
    for part in pcm[..half].chunks(3200) {
        sp.extend(d.feed(part).unwrap().probs);
    }
    let snap = d.snapshot();
    let mut d2 = model.diarizer(p).unwrap();
    d2.restore(&snap).expect("restore nemotron3_diar snapshot");
    assert_eq!(d2.samples_fed() as usize, half);
    for part in pcm[half..].chunks(3200) {
        sp.extend(d2.feed(part).unwrap().probs);
    }
    sp.extend(d2.flush().unwrap().probs);
    assert_eq!(sp, off.probs);
    assert!(d_a.restore(&snap).is_err());

    // All 5 presets load and run cleanly.
    for preset in [voxasr::Preset::Default, voxasr::Preset::VeryHigh, voxasr::Preset::Low, voxasr::Preset::VeryLow, voxasr::Preset::UltraLow] {
        let mut dp = model.diarizer(DiarizeParams { mode: DiarizeMode::FixedGrid, preset, threshold: 0.5 }).unwrap();
        let (pr, _) = run(&mut dp, &pcm[..8000], 4000);
        assert_eq!(pr.len(), (8000 / 160) * 8);
        assert!(pr.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
    }

    // 3. Vulkan parity (if a usable Vulkan device is present).
    if rt.select(&Choice::Vulkan(None)).is_ok() {
        let vk_model = rt.load(&path_s, &Choice::Vulkan(None)).expect("load nemotron3_diar on Vulkan");
        assert!(vk_model.on_gpu());
        assert!(vk_model.is_diarizer());
        let vk_off = vk_model.diarize(&pcm, p).expect("Vulkan offline diarize");
        assert_eq!(vk_off.probs.len(), off.probs.len());
        assert!(vk_off.probs.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
        let max_diff = off.probs.iter().zip(&vk_off.probs).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 2e-2, "Vulkan vs CPU nemotron3_diar max prob diff {:.4e}", max_diff);

        let mut vd = vk_model.diarizer(p).expect("Vulkan diarizer stream");
        let (vk_inc, _) = run(&mut vd, &pcm, 5000);
        assert_eq!(vk_inc.len(), vk_off.probs.len());
        let stream_diff = vk_off.probs.iter().zip(&vk_inc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(stream_diff < 1e-5, "Vulkan streaming vs offline diff {:.4e}", stream_diff);
    }

    let _ = std::fs::remove_file(&path);
}

#[test]
fn nemotron3_diar_prod_dims_q8_0_cpu_and_vulkan() {
    use voxasr::core::gguf::{TYPE_F16, TYPE_F32, TYPE_Q8_0};
    use voxasr::core::kernels::f32_to_f16;
    use voxasr::core::selftest::to_q8_0_bytes;

    struct Builder {
        kvs: Vec<(String, u32, Vec<u8>)>,
        tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
    }
    impl Builder {
        fn kv_str(&mut self, k: &str, v: &str) {
            let mut b = Vec::new();
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            b.extend_from_slice(v.as_bytes());
            self.kvs.push((k.to_string(), 8, b));
        }
        fn kv_u32(&mut self, k: &str, v: u32) {
            self.kvs.push((k.to_string(), 4, v.to_le_bytes().to_vec()));
        }
        fn kv_f32(&mut self, k: &str, v: f32) {
            self.kvs.push((k.to_string(), 6, v.to_le_bytes().to_vec()));
        }
        fn add_f32(&mut self, name: &str, dims: &[u64], data: &[f32]) {
            let mut raw = Vec::with_capacity(data.len() * 4);
            for &x in data {
                raw.extend_from_slice(&x.to_le_bytes());
            }
            self.tensors.push((name.to_string(), dims.to_vec(), TYPE_F32, raw));
        }
        fn add_f16(&mut self, name: &str, dims: &[u64], data: &[f32]) {
            let mut raw = Vec::with_capacity(data.len() * 2);
            for &x in data {
                raw.extend_from_slice(&f32_to_f16(x).to_le_bytes());
            }
            self.tensors.push((name.to_string(), dims.to_vec(), TYPE_F16, raw));
        }
        fn add_q8(&mut self, name: &str, dims: &[u64], data: &[f32]) {
            self.tensors.push((name.to_string(), dims.to_vec(), TYPE_Q8_0, to_q8_0_bytes(data)));
        }
        fn finish(self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
            for (k, ty, v) in &self.kvs {
                out.extend_from_slice(&(k.len() as u64).to_le_bytes());
                out.extend_from_slice(k.as_bytes());
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(v);
            }
            let mut data = Vec::new();
            for (name, dims, dtype, raw) in &self.tensors {
                while data.len() % 32 != 0 {
                    data.push(0);
                }
                let off = data.len() as u64;
                data.extend_from_slice(raw);
                out.extend_from_slice(&(name.len() as u64).to_le_bytes());
                out.extend_from_slice(name.as_bytes());
                out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &dim in dims {
                    out.extend_from_slice(&dim.to_le_bytes());
                }
                out.extend_from_slice(&dtype.to_le_bytes());
                out.extend_from_slice(&off.to_le_bytes());
            }
            while out.len() % 32 != 0 {
                out.push(0);
            }
            out.extend_from_slice(&data);
            out
        }
    }

    let det = |seed: u32, n: usize, scale: f32| -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (((s >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    };

    // Exact production dimensions (except n_layers=1 for fast test runtime).
    let (n_layers, d, heads, d_ff, hd, n_mels, sub, up, n_spk) = (1, 512, 8, 2048, 192, 128, 8, 8, 8);
    let (n_fft, win_len, hop, sr) = (512, 400, 160, 16000);
    let n_bins = n_fft / 2 + 1;
    let fin = n_mels * sub;

    let mut b = Builder { kvs: Vec::new(), tensors: Vec::new() };
    b.kv_str("general.architecture", "nemotron3_diar");
    b.kv_u32("stt.nemotron3_diar.max_speakers", n_spk as u32);
    b.kv_u32("stt.nemotron3_diar.frame_hop", (hop * sub) as u32);
    b.kv_u32("stt.nemotron3_diar.output_hop", hop as u32);
    b.kv_u32("stt.nemotron3_diar.upsample_factor", up as u32);
    b.kv_u32("stt.nemotron3_diar.encoder.n_layers", n_layers as u32);
    b.kv_u32("stt.nemotron3_diar.encoder.d_model", d as u32);
    b.kv_u32("stt.nemotron3_diar.encoder.n_heads", heads as u32);
    b.kv_u32("stt.nemotron3_diar.encoder.d_ff", d_ff as u32);
    b.kv_u32("stt.nemotron3_diar.encoder.feat_in", n_mels as u32);
    b.kv_u32("stt.nemotron3_diar.encoder.subsampling_factor", sub as u32);
    b.kv_str("stt.nemotron3_diar.encoder.subsampling", "feature_stacking");
    b.kv_f32("stt.nemotron3_diar.encoder.rope_base", 10000.0);
    b.kv_f32("stt.nemotron3_diar.encoder.rotary_fraction", 1.0);
    b.kv_f32("stt.nemotron3_diar.encoder.layer_norm_eps", 1e-5);
    b.kv_str("stt.nemotron3_diar.encoder.activation", "gelu");
    b.kv_u32("stt.nemotron3_diar.head.d_model", hd as u32);
    b.kv_u32("stt.nemotron3_diar.aosc.spkcache_sil_frames_per_spk", 1);
    b.kv_f32("stt.nemotron3_diar.aosc.pred_score_threshold", 0.25);
    b.kv_f32("stt.nemotron3_diar.aosc.scores_boost_latest", 0.05);
    b.kv_f32("stt.nemotron3_diar.aosc.sil_threshold", 0.2);
    b.kv_f32("stt.nemotron3_diar.aosc.strong_boost_rate", 0.75);
    b.kv_f32("stt.nemotron3_diar.aosc.weak_boost_rate", 1.5);
    b.kv_f32("stt.nemotron3_diar.aosc.min_pos_scores_rate", 0.5);
    b.kv_u32("stt.nemotron3_diar.aosc.max_index", 99999);
    b.kv_u32("stt.nemotron3_diar.stream.spkcache_len", 264);
    b.kv_u32("stt.nemotron3_diar.stream.fifo_len", 40);
    b.kv_u32("stt.nemotron3_diar.stream.chunk_len", 340);
    b.kv_u32("stt.nemotron3_diar.stream.chunk_right_context", 40);
    b.kv_u32("stt.nemotron3_diar.stream.spkcache_update_period", 300);
    b.kv_u32("stt.frontend.num_mels", n_mels as u32);
    b.kv_u32("stt.frontend.sample_rate", sr as u32);
    b.kv_u32("stt.frontend.n_fft", n_fft as u32);
    b.kv_u32("stt.frontend.win_length", win_len as u32);
    b.kv_u32("stt.frontend.hop_length", hop as u32);
    b.kv_str("stt.frontend.window", "hann_symmetric");
    b.kv_str("stt.frontend.normalize", "none");
    b.kv_f32("stt.frontend.dither", 0.0);
    b.kv_f32("stt.frontend.pre_emphasis", 0.97);

    let win: Vec<f32> = (0..win_len)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (win_len - 1) as f64).cos()) as f32)
        .collect();
    let mut fb = vec![0.0f32; n_mels * n_bins];
    for m in 0..n_mels {
        fb[m * n_bins + ((m + 1) * (n_bins - 1)) / (n_mels + 1)] = 1.0;
    }
    b.add_f32("frontend.window", &[win_len as u64], &win);
    b.add_f32("frontend.mel_filterbank", &[n_bins as u64, n_mels as u64], &fb);
    b.add_q8("enc.pre_encode.proj.weight", &[fin as u64, d as u64], &det(11, d * fin, 0.04));
    b.add_f32("enc.embed.norm.weight", &[d as u64], &vec![1.0; d]);
    b.add_f32("enc.embed.norm.bias", &[d as u64], &vec![0.0; d]);
    b.add_f32("enc.blocks.0.norm_1.weight", &[d as u64], &vec![1.0; d]);
    b.add_f32("enc.blocks.0.norm_1.bias", &[d as u64], &vec![0.0; d]);
    b.add_q8("enc.blocks.0.attn.qkv.weight", &[d as u64, (3 * d) as u64], &det(101, 3 * d * d, 0.04));
    b.add_q8("enc.blocks.0.attn.out.weight", &[d as u64, d as u64], &det(102, d * d, 0.04));
    b.add_f32("enc.blocks.0.attn.out.bias", &[d as u64], &det(103, d, 0.01));
    b.add_f32("enc.blocks.0.norm_2.weight", &[d as u64], &vec![1.0; d]);
    b.add_f32("enc.blocks.0.norm_2.bias", &[d as u64], &vec![0.0; d]);
    b.add_q8("enc.blocks.0.ff.in.weight", &[d as u64, d_ff as u64], &det(104, d_ff * d, 0.04));
    b.add_f32("enc.blocks.0.ff.in.bias", &[d_ff as u64], &det(105, d_ff, 0.01));
    b.add_q8("enc.blocks.0.ff.out.weight", &[d_ff as u64, d as u64], &det(106, d * d_ff, 0.04));
    b.add_f32("enc.blocks.0.ff.out.bias", &[d as u64], &det(107, d, 0.01));
    b.add_f32("enc.final_norm.weight", &[d as u64], &vec![1.0; d]);
    b.add_f32("enc.final_norm.bias", &[d as u64], &vec![0.0; d]);
    b.add_q8("diar.encoder_proj.weight", &[d as u64, hd as u64], &det(900, hd * d, 0.04));
    b.add_f32("diar.encoder_proj.bias", &[hd as u64], &det(901, hd, 0.01));
    b.add_f16("diar.upsample.conv.weight", &[3, hd as u64, (hd * up) as u64], &det(902, hd * up * hd * 3, 0.04));
    b.add_f32("diar.upsample.conv.bias", &[(hd * up) as u64], &det(903, hd * up, 0.01));
    b.add_q8("diar.fc1.weight", &[hd as u64, hd as u64], &det(904, hd * hd, 0.04));
    b.add_f32("diar.fc1.bias", &[hd as u64], &det(905, hd, 0.01));
    b.add_q8("diar.single_spk_head.weight", &[hd as u64, n_spk as u64], &det(906, n_spk * hd, 0.08));
    b.add_f32("diar.single_spk_head.bias", &[n_spk as u64], &[0.2, -0.2, 0.1, -0.1, 0.3, -0.3, 0.0, -0.05]);
    b.add_f32("diar.sil_emb", &[d as u64], &det(907, d, 0.05));

    let path = std::env::temp_dir().join(format!("voxasr_nemotron3_diar_prod_{}.gguf", std::process::id()));
    std::fs::write(&path, b.finish()).expect("write prod gguf");
    let path_s = path.to_string_lossy().to_string();

    let rt = Runtime::new(RuntimeOptions { threads: 4, ..Default::default() }).unwrap();
    let cpu_m = rt.load(&path_s, &Choice::Cpu).expect("CPU load prod dims Q8_0");
    // 10 seconds of audio at Low preset (chunk 9, rc 4 -> ~13 chunks!).
    let pcm: Vec<f32> = (0..160_000).map(|i| 0.3 * (i as f32 * 0.05).sin()).collect();
    let p = DiarizeParams { mode: DiarizeMode::FixedGrid, preset: voxasr::Preset::Low, threshold: 0.5 };
    let cpu_out = cpu_m.diarize(&pcm, p).expect("CPU diarize");
    assert_eq!(cpu_out.probs.len(), (pcm.len() / 160) * 8);
    assert!(cpu_out.probs.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));

    if rt.select(&Choice::Vulkan(None)).is_ok() {
        let vk_m = rt.load(&path_s, &Choice::Vulkan(None)).expect("Vulkan load prod dims Q8_0");
        let vk_out = vk_m.diarize(&pcm, p).expect("Vulkan diarize");
        assert_eq!(vk_out.probs.len(), cpu_out.probs.len());
        let max_diff = cpu_out.probs.iter().zip(&vk_out.probs).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 5e-2, "Vulkan vs CPU prod-dims Q8_0 max prob diff {:.4e}", max_diff);
    }

    let _ = std::fs::remove_file(&path);
}

#[test]
fn nemotron3_diar_panel_cache_roundtrip() {
    use std::sync::Arc;
    use voxasr::core::cpu::{CpuCacheReplay, CpuLoader, CpuOps};
    use voxasr::core::diarize::Mode;
    use voxasr::core::gguf::{self, MemSource, TensorSource};
    use voxasr::core::mel::Frontend;
    use voxasr::core::nemotron3_diar::{self, Config, Stream};
    use voxasr::core::ops::DType;
    use voxasr::core::par::Serial;

    let raw = synthetic_nemotron3_diar_gguf();
    let g = gguf::parse(&raw).expect("parse synthetic nemotron3_diar");
    let src = MemSource(raw.clone());
    let par: Arc<dyn voxasr::core::par::Parallel> = Arc::new(Serial);

    // 1. Cold pack via CpuLoader and verify BF16 weights upcast losslessly to F32.
    let mut loader = CpuLoader::new(par.clone());
    let def_orig = nemotron3_diar::load(&g, &src, &mut loader).expect("load orig");
    assert_eq!(def_orig.pre_encode_proj_w.dtype, DType::F32);
    assert_eq!(def_orig.blocks[0].attn_qkv_w.dtype, DType::F32);
    assert_eq!(def_orig.upsample_w.dtype, DType::F16);
    let weights_orig = loader.finish();

    // 2. Replay via CpuCacheReplay with a source that only allows reading the 3
    // host-side f32 arrays (frontend.window, frontend.mel_filterbank, diar.sil_emb),
    // proving all matrix/norm/bias weights short-circuit through take_cached.
    struct HostOnlySource {
        inner: MemSource,
        allowed: Vec<(u64, u64)>,
    }
    impl TensorSource for HostOnlySource {
        fn len(&self) -> u64 {
            self.inner.len()
        }
        fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), String> {
            let end = offset + dst.len() as u64;
            if self.allowed.iter().any(|&(a, b)| offset >= a && end <= b) {
                self.inner.read_at(offset, dst)
            } else {
                Err(format!("unexpected weight tensor read at {}..{} on cache hit", offset, end))
            }
        }
    }
    let allowed: Vec<(u64, u64)> = ["frontend.window", "frontend.mel_filterbank", "diar.sil_emb"]
        .iter()
        .map(|name| {
            let i = g.find(name).unwrap();
            let t = &g.tensors[i];
            (t.start as u64, (t.start + t.nbytes) as u64)
        })
        .collect();
    let host_only = HostOnlySource { inner: MemSource(raw), allowed };

    let mut replay = CpuCacheReplay::new(weights_orig.clone());
    let def_cached = nemotron3_diar::load(&g, &host_only, &mut replay).expect("replay nemotron3_diar");
    let weights_cached = replay.finish().expect("replay finish");

    // 3. Run streaming diarization on both and assert bit-exact parity.
    let pcm: Vec<f32> = (0..25_600).map(|i| 0.3 * (i as f32 * 0.04).sin()).collect();
    let ks = voxasr::available_kernels()[0];
    let run_one = |def: &nemotron3_diar::Nemotron3Diar, weights: Arc<voxasr::core::cpu::CpuWeights>| -> Vec<f32> {
        let m = &def.mel;
        let mut fe = Frontend::new(voxasr::core::mel::MelConfig {
            sample_rate: m.sample_rate,
            n_fft: m.n_fft,
            win_length: m.win_length,
            hop: m.hop,
            n_mels: m.n_mels,
            f_min: m.f_min,
            f_max: m.f_max,
            preemph: m.preemph,
            normalize: m.normalize,
        })
        .unwrap();
        fe.set_tables(Some(&def.mel_filters), Some(&def.mel_window)).unwrap();
        let cfg = Config { mode: Mode::FixedGrid, params: def.params(voxasr::Preset::Default), threshold: 0.5 };
        let mut ops = CpuOps::new(weights, ks, par.clone());
        let plan = def.plan(&mut ops, &cfg.params).unwrap();
        let mut st = Stream::new(def, cfg, 1);
        let mut out = st.feed(def, &fe, &mut ops, &plan, par.as_ref(), &pcm).unwrap().probs;
        out.extend(st.flush(def, &fe, &mut ops, &plan, par.as_ref()).unwrap().probs);
        out
    };
    let p_orig = run_one(&def_orig, weights_orig);
    let p_cached = run_one(&def_cached, weights_cached);
    assert_eq!(p_orig.len(), p_cached.len());
    for (i, (a, b)) in p_orig.iter().zip(&p_cached).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "nemotron3_diar cache mismatch at {}: {} vs {}", i, a, b);
    }
}
