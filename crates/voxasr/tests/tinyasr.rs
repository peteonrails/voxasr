use std::path::PathBuf;
use std::time::Instant;
use voxasr::tinyasr::{
    is_tlid_bytes, is_tzf_bytes, normalize_language_code, TinyAsrModel, TinyAsrOptions,
    TinyLidModel,
};
use voxasr::wav;

fn default_test_wav() -> PathBuf {
    if let Ok(p) = std::env::var("VOXASR_TEST_WAV") {
        return PathBuf::from(p);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../bench/long35.wav")
}

#[test]
fn tinyasr_normalize_language_rules() {
    let balkans = ["bg", "sr", "sr_latn", "hr", "bs", "sl", "mk"];
    assert_eq!(
        normalize_language_code(&balkans, "sr-Latn").as_deref(),
        Some("sr_latn")
    );
    assert_eq!(
        normalize_language_code(&balkans, "sr_latn").as_deref(),
        Some("sr_latn")
    );
    assert_eq!(
        normalize_language_code(&balkans, "SR-LATN").as_deref(),
        Some("sr_latn")
    );
    assert_eq!(
        normalize_language_code(&balkans, "sr-Cyrl").as_deref(),
        Some("sr")
    );

    let romance = ["en", "es", "it", "pt"];
    assert_eq!(
        normalize_language_code(&romance, "pt-BR").as_deref(),
        Some("pt")
    );
    assert_eq!(
        normalize_language_code(&romance, "pt_PT").as_deref(),
        Some("pt")
    );
    assert_eq!(
        normalize_language_code(&romance, "en-US").as_deref(),
        Some("en")
    );

    let zh = ["zh-Hans", "zh-Hant"];
    assert_eq!(
        normalize_language_code(&zh, "zh-CN").as_deref(),
        Some("zh-Hans")
    );
    assert_eq!(
        normalize_language_code(&zh, "zh_CN").as_deref(),
        Some("zh-Hans")
    );
    assert_eq!(
        normalize_language_code(&zh, "zh-TW").as_deref(),
        Some("zh-Hant")
    );
    assert_eq!(
        normalize_language_code(&zh, "zh_HK").as_deref(),
        Some("zh-Hant")
    );

    assert!(!is_tzf_bytes(b"NOTAZF"));
    assert!(is_tzf_bytes(b"TZF7\x00"));
    assert!(is_tlid_bytes(b"TLID\x01"));
    assert!(TinyAsrModel::from_bytes(b"bad".to_vec()).is_err());
    assert!(TinyLidModel::from_bytes(b"bad".to_vec()).is_err());
}

#[test]
fn tinyasr_offline_streaming_and_context_e2e() {
    let Ok(model_path) = std::env::var("VOXASR_TEST_TINYASR_MODEL") else {
        return;
    };
    let wav_path = default_test_wav();
    let wav_bytes = std::fs::read(&wav_path)
        .unwrap_or_else(|e| panic!("failed to read test wav {}: {e}", wav_path.display()));
    let pcm = wav::parse(&wav_bytes).expect("parse 16k mono wav");
    let audio_secs = pcm.len() as f64 / 16_000.0;

    let t_load = Instant::now();
    let model = TinyAsrModel::from_file(std::path::Path::new(&model_path))
        .expect("load tinyasr .tzf from file");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let langs = model.languages();
    assert!(!langs.is_empty(), "pack must report at least one language");
    eprintln!(
        "TinyASR loaded {} in {:.1} ms | langs={:?} chunk_ms={} has_eou={}",
        model_path,
        load_ms,
        langs,
        model.chunk_ms(),
        model.has_end_of_turn_head()
    );

    if langs.iter().any(|l| l == "en") {
        assert_eq!(model.normalize_language("en-US").as_deref(), Some("en"));
        assert_eq!(model.normalize_language("EN_gb").as_deref(), Some("en"));
        assert_eq!(model.normalize_language("de"), None);
    }

    // Verify from_bytes produces matching metadata.
    let raw_bytes = std::fs::read(&model_path).expect("read .tzf bytes");
    let model_mem = TinyAsrModel::from_bytes(raw_bytes).expect("load tinyasr .tzf from bytes");
    assert_eq!(model_mem.languages(), langs);

    // 1. Offline transcription (full-context beam=4).
    let opts = TinyAsrOptions {
        language: Some(String::from("en-US")),
        ..TinyAsrOptions::default()
    };
    let tr = model.transcribe(&pcm, &opts).expect("offline transcribe");
    let rtf = (tr.timings.total_ms / 1000.0) / audio_secs.max(1e-6);
    eprintln!(
        "TinyASR offline ({:.2}s audio): {:.1} ms (RTF {:.4}, {:.1}x RT) | lang={} words={} span=[{:?}..{:?}]\n  text: {}",
        audio_secs,
        tr.timings.total_ms,
        rtf,
        1.0 / rtf.max(1e-9),
        tr.language,
        tr.words.len(),
        tr.words.first().map(|w| w.t0_ms),
        tr.words.last().map(|w| w.t1_ms),
        tr.text
    );
    assert_eq!(tr.language, "en");
    assert!(
        !tr.text.trim().is_empty(),
        "offline transcript must not be empty"
    );
    assert!(
        !tr.words.is_empty(),
        "offline transcript must include timed words"
    );
    for w in &tr.words {
        assert!(w.t0_ms <= w.t1_ms, "word timestamps must be ordered: {w:?}");
    }

    // 2. Context biasing (initial_prompt).
    let ctx_opts = TinyAsrOptions {
        language: Some(String::from("en")),
        context: Some(String::from(
            "Voxtype, Zipformer, Hyprland, PipeWire, speech recognition benchmark.",
        )),
        ..TinyAsrOptions::default()
    };
    let tr_ctx = model
        .transcribe(&pcm, &ctx_opts)
        .expect("offline transcribe with context biasing");
    eprintln!(
        "TinyASR context-biased: {:.1} ms | words={}\n  text: {}",
        tr_ctx.timings.total_ms,
        tr_ctx.words.len(),
        tr_ctx.text
    );
    assert!(!tr_ctx.text.trim().is_empty());

    // 3. Live streaming (160 ms chunks = 2560 samples, and 320 ms chunks = 5120 samples).
    for chunk_ms in [160usize, 320usize] {
        let chunk_samples = chunk_ms * 16;
        let mut stream = model.start_stream(&opts).expect("start tinyasr stream");
        assert_eq!(stream.language(), "en");
        let mut updates_changed = 0usize;
        let mut saw_partial_or_commit = false;
        let t_stream = Instant::now();
        for chunk in pcm.chunks(chunk_samples) {
            let up = stream.push_audio(chunk).expect("push audio chunk");
            if up.changed {
                updates_changed += 1;
            }
            if !up.full_text.is_empty() {
                saw_partial_or_commit = true;
            }
        }
        let final_tr = stream.finish().expect("finish tinyasr stream");
        let wall_ms = t_stream.elapsed().as_secs_f64() * 1000.0;
        let stream_rtf = (final_tr.timings.total_ms / 1000.0) / audio_secs.max(1e-6);
        eprintln!(
            "TinyASR stream ({chunk_ms}ms chunks, {:.2}s audio): compute={:.1} ms wall={:.1} ms (RTF {:.4}, {:.1}x RT) | updates={} words={}\n  text: {}",
            audio_secs,
            final_tr.timings.total_ms,
            wall_ms,
            stream_rtf,
            1.0 / stream_rtf.max(1e-9),
            updates_changed,
            final_tr.words.len(),
            final_tr.text
        );
        assert!(
            saw_partial_or_commit,
            "stream should emit live text while pushing chunks"
        );
        assert!(
            !final_tr.text.trim().is_empty(),
            "stream final transcript must not be empty"
        );
        assert!(
            !final_tr.words.is_empty(),
            "stream final transcript must include timed words"
        );
    }
}

#[test]
fn tinylid_detect_e2e() {
    let Ok(lid_path) = std::env::var("VOXASR_TEST_TINYLID_MODEL") else {
        return;
    };
    let wav_path = default_test_wav();
    let wav_bytes = std::fs::read(&wav_path)
        .unwrap_or_else(|e| panic!("failed to read test wav {}: {e}", wav_path.display()));
    let pcm = wav::parse(&wav_bytes).expect("parse 16k mono wav");

    let t_load = Instant::now();
    let lid = TinyLidModel::from_file(std::path::Path::new(&lid_path))
        .expect("load tinylid.bin from file");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    assert!(
        lid.languages().len() >= 70,
        "expected >= 70 languages in tinylid.bin"
    );

    let t_det = Instant::now();
    let (lang, prob) = lid
        .detect(&pcm, &["en", "ru", "uk"])
        .expect("tinylid detect among en/ru/uk");
    let det_ms = t_det.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "TinyLID loaded {} in {:.1} ms ({} langs) | detect([en,ru,uk]) => ({}, {:.4}) in {:.1} ms",
        lid_path,
        load_ms,
        lid.languages().len(),
        lang,
        prob,
        det_ms
    );
    assert_eq!(lang, "en", "English speech should be identified as 'en'");
    assert!(
        prob > 0.05,
        "expected positive confidence for English, got {prob}"
    );

    // Verify '-' / '_' normalized candidate matching.
    let (norm_lang, norm_prob) = lid
        .detect(&pcm, &["en-US", "ru_RU", "uk"])
        .expect("tinylid detect with region tags");
    assert_eq!(norm_lang, "en-US");
    assert!(norm_prob > 0.05);

    // Verify unrestricted detection across all languages.
    let (all_lang, all_prob) = lid.detect(&pcm, &[]).expect("tinylid detect unrestricted");
    eprintln!("TinyLID detect(all) => ({all_lang}, {all_prob:.4})");
    assert!(!all_lang.is_empty() && all_prob > 0.0);
    if !wav_path.ends_with("long35.wav") {
        assert_eq!(all_lang, "en");
    }
}

#[test]
fn tinyasr_with_silero_vad_e2e() {
    let Ok(model_path) = std::env::var("VOXASR_TEST_TINYASR_MODEL") else {
        return;
    };
    let Ok(vad_path) = std::env::var("VOXASR_TEST_SILERO_VAD") else {
        return;
    };
    let wav_path = default_test_wav();
    let wav_bytes = std::fs::read(&wav_path)
        .unwrap_or_else(|e| panic!("failed to read test wav {}: {e}", wav_path.display()));
    let pcm = wav::parse(&wav_bytes).expect("parse 16k mono wav");
    let audio_secs = pcm.len() as f64 / 16_000.0;

    let vad_bytes = std::fs::read(&vad_path).expect("read silero vad ggml");
    let vad = std::sync::Arc::new(
        voxasr::silero_vad::SileroVad::from_bytes(&vad_bytes).expect("parse silero vad"),
    );

    let model = TinyAsrModel::from_file(std::path::Path::new(&model_path))
        .expect("load tinyasr .tzf")
        .with_silero_vad(std::sync::Arc::clone(&vad));

    let opts = TinyAsrOptions {
        language: Some(String::from("en")),
        ..TinyAsrOptions::default()
    };
    let tr = model
        .transcribe(&pcm, &opts)
        .expect("offline transcribe with silero vad");
    let rtf = (tr.timings.total_ms / 1000.0) / audio_secs.max(1e-6);
    eprintln!(
        "TinyASR+Silero offline ({:.2}s audio): {:.1} ms (RTF {:.4}, {:.1}x RT) | words={} span=[{:?}..{:?}]\n  text: {}",
        audio_secs,
        tr.timings.total_ms,
        rtf,
        1.0 / rtf.max(1e-9),
        tr.words.len(),
        tr.words.first().map(|w| w.t0_ms),
        tr.words.last().map(|w| w.t1_ms),
        tr.text
    );
    assert!(!tr.text.trim().is_empty());

    if let Ok(lid_path) = std::env::var("VOXASR_TEST_TINYLID_MODEL") {
        let lid = TinyLidModel::from_file_with_silero_vad(std::path::Path::new(&lid_path), vad)
            .expect("load tinylid with silero vad");
        let (lang, prob) = lid
            .detect(&pcm, &["en", "ru", "uk"])
            .expect("tinylid+silero detect");
        eprintln!("TinyLID+Silero detect([en,ru,uk]) => ({lang}, {prob:.4})");
        assert_eq!(lang, "en");
    }
}
