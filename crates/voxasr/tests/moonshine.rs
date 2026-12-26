use std::env;
use voxasr::device::Choice;
use voxasr::wav;
use voxasr::{Runtime, RuntimeOptions};

#[test]
fn moonshine_cpu_and_vulkan_parity() {
    let Ok(gguf_path) = env::var("VOXASR_TEST_MOONSHINE_GGUF") else {
        return;
    };
    let Ok(wav_path) = env::var("VOXASR_TEST_WAV") else {
        return;
    };
    let max_secs: Option<f64> = env::var("VOXASR_TEST_MAX_SECS").ok().and_then(|s| s.parse().ok());

    let bytes = std::fs::read(&wav_path).expect("read test wav");
    let mut pcm = wav::parse(&bytes).expect("parse 16 kHz mono WAV");
    if let Some(secs) = max_secs {
        let max_samples = (secs * 16_000.0) as usize;
        if pcm.len() > max_samples {
            pcm.truncate(max_samples);
        }
    }

    let rt = Runtime::new(RuntimeOptions::default()).expect("runtime");

    // CPU SIMD run.
    let cpu_model = rt.load(&gguf_path, &Choice::Cpu).expect("load moonshine on cpu");
    assert!(cpu_model.info.transcribes(), "Moonshine ModelInfo::transcribes() must be true");
    let mut cpu_sess = cpu_model.session().expect("cpu session");
    let cpu_tr = cpu_sess.transcribe(&pcm).expect("cpu transcribe");
    eprintln!(
        "CPU  [{}]: mel={:.1}ms enc={:.1}ms dec={:.1}ms total={:.1}ms ({} toks): {}",
        cpu_model.device,
        cpu_tr.timings.mel_ms,
        cpu_tr.timings.encode_ms,
        cpu_tr.timings.decode_ms,
        cpu_tr.timings.total_ms,
        cpu_tr.tokens.len(),
        cpu_tr.text
    );
    assert!(!cpu_tr.text.is_empty(), "empty CPU transcript");

    // Vulkan GPU run (if a Vulkan device is available).
    if !rt.devices().is_empty() {
        let vk_model = rt.load(&gguf_path, &Choice::Auto).expect("load moonshine on vulkan");
        assert!(vk_model.on_gpu(), "expected Vulkan GPU");
        let mut vk_sess = vk_model.session().expect("vk session");
        let vk_tr = vk_sess.transcribe(&pcm).expect("vk transcribe");
        eprintln!(
            "VK   [{}]: mel={:.1}ms enc={:.1}ms dec={:.1}ms total={:.1}ms ({} toks): {}",
            vk_model.device,
            vk_tr.timings.mel_ms,
            vk_tr.timings.encode_ms,
            vk_tr.timings.decode_ms,
            vk_tr.timings.total_ms,
            vk_tr.tokens.len(),
            vk_tr.text
        );
        assert_eq!(vk_tr.text, cpu_tr.text, "CPU vs Vulkan transcript mismatch");
        assert_eq!(vk_tr.tokens, cpu_tr.tokens, "CPU vs Vulkan token mismatch");
    }
}
