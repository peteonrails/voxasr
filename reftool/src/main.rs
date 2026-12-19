//! Black-box reference runner for transcribe.cpp (voxasr validation only).
//! usage: reftool <cpu|vulkan> <threads> <model.gguf> <wav>...
use std::time::Instant;
use transcribe_cpp::{Backend, Model, ModelOptions, RunOptions, SessionOptions};

fn read_wav(path: &str) -> Vec<f32> {
    let mut r = hound::WavReader::open(path).expect("wav");
    let spec = r.spec();
    assert_eq!(spec.sample_rate, 16000);
    assert_eq!(spec.channels, 1);
    r.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let backend = match args[1].as_str() { "cpu" => Backend::Cpu, "vulkan" => Backend::Vulkan, _ => panic!() };
    let threads: i32 = args[2].parse().unwrap();
    transcribe_cpp::init_backends_default().unwrap();
    let t0 = Instant::now();
    let model = Model::load_with(&args[3], &ModelOptions { backend, ..Default::default() }).unwrap();
    let mut session = model.session_with(&SessionOptions { n_threads: threads, ..Default::default() }).unwrap();
    eprintln!("load {:.1} ms, backend {} device {:?}", t0.elapsed().as_secs_f64() * 1e3, model.backend(), model.device().map(|d| d.name));
    for wav in &args[4..] {
        let pcm = read_wav(wav);
        let mut best = f64::MAX;
        let mut text = String::new();
        for _ in 0..3 {
            let t = Instant::now();
            let tr = session.run(&pcm, &RunOptions::default()).unwrap();
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
            text = tr.text;
        }
        println!("{}\t{:.1}s\tbest {:.1} ms\t{}", wav, pcm.len() as f64 / 16000.0, best, text);
    }
}
