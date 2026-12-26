use voxasr::device::Choice;
use voxasr::{wav, Runtime, RuntimeOptions};

#[test]
fn paraformer_cpu_and_vulkan_parity() {
    let Ok(gguf_path) = std::env::var("VOXASR_TEST_PARAFORMER_GGUF") else {
        return;
    };
    let Ok(wav_path) = std::env::var("VOXASR_TEST_WAV") else {
        return;
    };

    let info = Runtime::inspect(&gguf_path).expect("inspect paraformer GGUF");
    assert_eq!(info.architecture, "paraformer");
    assert_eq!(info.head, "cif");
    assert!(info.transcribes());

    let wav_bytes = std::fs::read(&wav_path).expect("read test wav");
    let pcm = wav::parse(&wav_bytes).expect("parse 16k mono wav");

    let rt = Runtime::new(RuntimeOptions::default()).expect("create runtime");

    let cpu_model = rt.load(&gguf_path, &Choice::Cpu).expect("load paraformer on CPU");
    let mut cpu_sess = cpu_model.session().expect("create CPU session");
    let cpu_tr = cpu_sess.transcribe(&pcm).expect("transcribe on CPU");
    assert!(!cpu_tr.text.is_empty(), "CPU transcript should not be empty");
    eprintln!(
        "Paraformer CPU ({}): mel={:.1}ms enc={:.1}ms dec={:.1}ms total={:.1}ms | {}",
        cpu_model.device,
        cpu_tr.timings.mel_ms,
        cpu_tr.timings.encode_ms,
        cpu_tr.timings.decode_ms,
        cpu_tr.timings.total_ms,
        cpu_tr.text
    );

    if !rt.devices().is_empty() {
        let vk_model = rt.load(&gguf_path, &Choice::Vulkan(None)).expect("load paraformer on Vulkan");
        let mut vk_sess = vk_model.session().expect("create Vulkan session");
        let vk_tr = vk_sess.transcribe(&pcm).expect("transcribe on Vulkan");
        eprintln!(
            "Paraformer Vulkan ({}): mel={:.1}ms enc={:.1}ms dec={:.1}ms total={:.1}ms | {}",
            vk_model.device,
            vk_tr.timings.mel_ms,
            vk_tr.timings.encode_ms,
            vk_tr.timings.decode_ms,
            vk_tr.timings.total_ms,
            vk_tr.text
        );
        assert_eq!(vk_tr.text, cpu_tr.text, "Vulkan transcript should match CPU transcript");
    }
}
