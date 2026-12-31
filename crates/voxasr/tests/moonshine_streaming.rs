use std::env;
use voxasr::device::Choice;
use voxasr::wav;
use voxasr::{ModelInfo, MoonshineStreamConfig, Runtime, RuntimeOptions};

#[test]
fn moonshine_stream_config_and_model_info() {
    assert!(MoonshineStreamConfig::default().validate().is_ok());
    assert!(MoonshineStreamConfig { min_decode_interval_ms: 0, stable_prefix_agreement: 1 }.validate().is_ok());
    assert!(MoonshineStreamConfig { min_decode_interval_ms: 240, stable_prefix_agreement: 0 }.validate().is_err());

    let ms_info = ModelInfo {
        architecture: String::from("moonshine_streaming"),
        head: String::from("transformer"),
        tensors: 262,
        params: 140_000_000,
        file_bytes: 0,
        dtype_bytes: Vec::new(),
    };
    assert!(ms_info.transcribes());
    assert!(ms_info.supports_streaming());

    let parakeet_info = ModelInfo {
        architecture: String::from("parakeet"),
        head: String::from("tdt"),
        tensors: 0,
        params: 0,
        file_bytes: 0,
        dtype_bytes: Vec::new(),
    };
    assert!(parakeet_info.transcribes());
    assert!(parakeet_info.supports_streaming());

    let offline_moonshine = ModelInfo {
        architecture: String::from("moonshine"),
        head: String::from("?"),
        tensors: 0,
        params: 0,
        file_bytes: 0,
        dtype_bytes: Vec::new(),
    };
    assert!(offline_moonshine.transcribes());
    assert!(!offline_moonshine.supports_streaming());
}

fn load_test_pcm() -> Option<(String, Vec<f32>)> {
    let gguf_path = env::var("VOXASR_TEST_MOONSHINE_STREAMING_GGUF").ok()?;
    let wav_path = env::var("VOXASR_TEST_WAV").unwrap_or_else(|_| {
        format!("{}/../../bench/long35.wav", env!("CARGO_MANIFEST_DIR"))
    });
    let max_secs: Option<f64> = env::var("VOXASR_TEST_MAX_SECS").ok().and_then(|s| s.parse().ok());
    let bytes = std::fs::read(&wav_path).expect("read test wav");
    let mut pcm = wav::parse(&bytes).expect("parse 16 kHz mono WAV");
    if let Some(secs) = max_secs {
        let max_samples = (secs * 16_000.0) as usize;
        if pcm.len() > max_samples {
            pcm.truncate(max_samples);
        }
    }
    Some((gguf_path, pcm))
}

fn normalize_words(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty())
        .map(|w| w.to_ascii_lowercase())
        .collect()
}

#[test]
fn moonshine_streaming_offline_cpu_and_vulkan_parity() {
    let Some((gguf_path, pcm)) = load_test_pcm() else {
        return;
    };

    let info = Runtime::inspect(&gguf_path).expect("inspect gguf");
    assert_eq!(info.architecture, "moonshine_streaming");
    assert!(info.transcribes(), "ModelInfo::transcribes() must be true");
    assert!(info.supports_streaming(), "ModelInfo::supports_streaming() must be true");

    let rt = Runtime::new(RuntimeOptions::default()).expect("runtime");

    let cpu_model = rt.load(&gguf_path, &Choice::Cpu).expect("load moonshine_streaming on cpu");
    assert!(cpu_model.info.transcribes());
    assert!(cpu_model.info.supports_streaming());
    let mut cpu_sess = cpu_model.session().expect("cpu session");
    let cpu_tr = cpu_sess.transcribe(&pcm).expect("cpu transcribe");
    eprintln!(
        "OFFLINE CPU [{}]: fe={:.1}ms enc={:.1}ms dec={:.1}ms total={:.1}ms ({} toks): {}",
        cpu_model.device,
        cpu_tr.timings.mel_ms,
        cpu_tr.timings.encode_ms,
        cpu_tr.timings.decode_ms,
        cpu_tr.timings.total_ms,
        cpu_tr.tokens.len(),
        cpu_tr.text
    );
    assert!(!cpu_tr.text.is_empty(), "empty CPU transcript");

    if !rt.devices().is_empty() {
        let vk_model = rt.load(&gguf_path, &Choice::Auto).expect("load moonshine_streaming on vulkan");
        assert!(vk_model.on_gpu(), "expected Vulkan GPU");
        let mut vk_sess = vk_model.session().expect("vk session");
        let vk_tr = vk_sess.transcribe(&pcm).expect("vk transcribe");
        eprintln!(
            "OFFLINE VK  [{}]: fe={:.1}ms enc={:.1}ms dec={:.1}ms total={:.1}ms ({} toks): {}",
            vk_model.device,
            vk_tr.timings.mel_ms,
            vk_tr.timings.encode_ms,
            vk_tr.timings.decode_ms,
            vk_tr.timings.total_ms,
            vk_tr.tokens.len(),
            vk_tr.text
        );
        if cpu_tr.tokens.len() <= 32 {
            assert_eq!(vk_tr.text, cpu_tr.text, "CPU vs Vulkan offline transcript mismatch");
            assert_eq!(vk_tr.tokens, cpu_tr.tokens, "CPU vs Vulkan offline token mismatch");
        } else {
            assert_eq!(
                normalize_words(&vk_tr.text),
                normalize_words(&cpu_tr.text),
                "CPU vs Vulkan offline word mismatch:\n  vk : {}\n  cpu: {}",
                vk_tr.text,
                cpu_tr.text
            );
        }
    }
}

#[test]
fn moonshine_streaming_incremental_cpu_and_vulkan() {
    let Some((gguf_path, pcm)) = load_test_pcm() else {
        return;
    };
    let rt = Runtime::new(RuntimeOptions::default()).expect("runtime");

    let mut choices = vec![Choice::Cpu];
    if !rt.devices().is_empty() {
        choices.push(Choice::Auto);
    }

    let mut cpu_final: Option<String> = None;
    for choice in choices {
        let model = rt.load(&gguf_path, &choice).expect("load moonshine_streaming");
        let mut batch = model.session().expect("session");
        let offline = batch.transcribe(&pcm).expect("offline transcribe");

        // Feed 160 ms chunks (2560 samples) to verify true incremental streaming.
        let mut stream = model.moonshine_stream(MoonshineStreamConfig::default()).expect("moonshine_stream");
        let mut updates = Vec::new();
        let mut last_frames = 0usize;
        for chunk in pcm.chunks(2560) {
            if let Some(u) = stream.feed(chunk).expect("feed 160ms") {
                assert!(u.emitted_frames > last_frames, "emitted_frames must advance monotonically");
                last_frames = u.emitted_frames;
                updates.push(u);
            }
        }
        let final_tr = stream.finish().expect("finish");
        eprintln!(
            "STREAM 160ms [{}]: {} updates (last committed={:?}), fe={:.1}ms enc={:.1}ms dec={:.1}ms total={:.1}ms -> {}",
            model.device,
            updates.len(),
            updates.last().map(|u| u.committed_text.as_str()).unwrap_or(""),
            final_tr.timings.mel_ms,
            final_tr.timings.encode_ms,
            final_tr.timings.decode_ms,
            final_tr.timings.total_ms,
            final_tr.text
        );
        assert!(!updates.is_empty(), "expected incremental streaming updates before finish()");
        assert!(updates.iter().any(|u| !u.text.is_empty()), "expected non-empty partial text before finish()");
        assert!(!final_tr.text.is_empty(), "empty streaming final transcript");
        if offline.tokens.len() <= 32 {
            assert_eq!(final_tr.text, offline.text, "streaming 160ms transcript differs from offline on {}", model.device);
        } else {
            assert_eq!(
                normalize_words(&final_tr.text),
                normalize_words(&offline.text),
                "streaming 160ms words differ from offline on {}:\n  stream : {}\n  offline: {}",
                model.device,
                final_tr.text,
                offline.text
            );
        }

        // Reuse the same stream after finish() with 320 ms chunks (5120 samples) on a prefix.
        let short_len = pcm.len().min(3 * 16_000);
        let short_offline = batch.transcribe(&pcm[..short_len]).expect("short offline");
        let mut short_updates = 0usize;
        for chunk in pcm[..short_len].chunks(5120) {
            if stream.feed(chunk).expect("feed 320ms").is_some() {
                short_updates += 1;
            }
        }
        let short_final = stream.finish().expect("short finish");
        eprintln!(
            "STREAM 320ms [{}] ({:.2}s): {} updates -> {}",
            model.device,
            short_len as f64 / 16_000.0,
            short_updates,
            short_final.text
        );
        assert!(short_updates > 0, "expected updates on 320ms chunks");
        assert_eq!(short_final.text, short_offline.text, "reused 320ms stream differs from offline");

        // Cancel / drop mid-stream must be clean and leak-free.
        {
            let mut cancelled = model.moonshine_stream(MoonshineStreamConfig::default()).expect("cancel stream");
            for chunk in pcm[..pcm.len().min(16_000)].chunks(2560) {
                let _ = cancelled.feed(chunk).expect("feed before cancel");
            }
            // Drop without finish().
        }

        if choice == Choice::Cpu {
            cpu_final = Some(final_tr.text);
        } else if let Some(ref cpu_text) = cpu_final {
            if offline.tokens.len() <= 32 {
                assert_eq!(&final_tr.text, cpu_text, "CPU vs Vulkan streaming final mismatch");
            } else {
                assert_eq!(
                    normalize_words(&final_tr.text),
                    normalize_words(cpu_text),
                    "CPU vs Vulkan streaming word mismatch:\n  vk : {}\n  cpu: {}",
                    final_tr.text,
                    cpu_text
                );
            }
        }
    }
}
