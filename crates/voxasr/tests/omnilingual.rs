use voxasr::device::Choice;
use voxasr::{Runtime, RuntimeOptions};

#[test]
fn omnilingual_cpu_and_vulkan_parity() {
    let Ok(model_path) = std::env::var("VOXASR_TEST_OMNILINGUAL_GGUF") else {
        return;
    };
    let Ok(wav_path) = std::env::var("VOXASR_TEST_WAV") else {
        return;
    };
    let wav = std::fs::read(&wav_path).expect("read wav");
    let pcm = voxasr::wav::parse(&wav).expect("parse wav");
    let max_samples = std::env::var("VOXASR_TEST_MAX_SAMPLES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(pcm.len());
    let pcm = &pcm[..pcm.len().min(max_samples)];

    let rt = Runtime::new(RuntimeOptions::default()).expect("runtime");

    let cpu_model = rt.load(&model_path, &Choice::Cpu).expect("load cpu");
    let mut cpu_sess = cpu_model.session().expect("cpu session");
    let cpu_tr = cpu_sess.transcribe(pcm).expect("cpu transcribe");
    eprintln!(
        "CPU ({}) [{:.2}s audio]: mel={:.1}ms enc={:.1}ms dec={:.1}ms tot={:.1}ms | {:?}",
        cpu_model.device,
        pcm.len() as f64 / cpu_model.sample_rate() as f64,
        cpu_tr.timings.mel_ms,
        cpu_tr.timings.encode_ms,
        cpu_tr.timings.decode_ms,
        cpu_tr.timings.total_ms,
        cpu_tr.text
    );
    assert!(!cpu_tr.text.is_empty(), "CPU transcript is empty");

    if let Ok(vk_model) = rt.load(&model_path, &Choice::Vulkan(Some(0))) {
        let mut vk_sess = vk_model.session().expect("vk session");
        let vk_tr = vk_sess.transcribe(pcm).expect("vk transcribe");
        eprintln!(
            "VK  ({}) [{:.2}s audio]: mel={:.1}ms enc={:.1}ms dec={:.1}ms tot={:.1}ms | {:?}",
            vk_model.device,
            pcm.len() as f64 / vk_model.sample_rate() as f64,
            vk_tr.timings.mel_ms,
            vk_tr.timings.encode_ms,
            vk_tr.timings.decode_ms,
            vk_tr.timings.total_ms,
            vk_tr.text
        );
        let diff = char_edit_distance(&vk_tr.text, &cpu_tr.text);
        let max_len = vk_tr.text.chars().count().max(cpu_tr.text.chars().count()).max(1);
        let cer = diff as f64 / max_len as f64;
        eprintln!("VK vs CPU edit distance: {diff}/{max_len} (CER={:.3}%)", cer * 100.0);
        assert!(cer <= 0.02, "Vulkan vs CPU CER too high: {cer:.4} ({:?} vs {:?})", vk_tr.text, cpu_tr.text);
    }
}

fn char_edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}
