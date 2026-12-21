//! Black-box reference runner for transcribe.cpp (voxasr validation only).
//! usage: reftool <cpu|vulkan> <threads> <runs> <model.gguf> <wav>...
//! runs = 0: one untimed-warmup-free run per file (for end-to-end timing).
//! runs = N: one warmup run, then N timed runs; prints the median.
//! REFTOOL_WORDS=1: also print the word timestamps (`word<TAB>t0<TAB>t1<TAB>text`).
//! REFTOOL_LANG=L: pass L as the run's language (prompt-conditioned models).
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
    let runs: usize = args[3].parse().unwrap();
    transcribe_cpp::disable_logging();
    transcribe_cpp::init_backends_default().unwrap();
    let t0 = Instant::now();
    let model = Model::load_with(&args[4], &ModelOptions { backend, ..Default::default() }).unwrap();
    let mut session = model.session_with(&SessionOptions { n_threads: threads, ..Default::default() }).unwrap();
    eprintln!("load {:.1} ms, backend {}", t0.elapsed().as_secs_f64() * 1e3, model.backend());
    let run_opts = RunOptions { language: std::env::var("REFTOOL_LANG").ok().filter(|l| !l.is_empty()), ..Default::default() };
    for wav in &args[5..] {
        let pcm = read_wav(wav);
        let mut text = String::new();
        let mut times: Vec<f64> = Vec::new();
        let mut stages: Vec<(f64, f32, f32, f32)> = Vec::new();
        if runs > 0 {
            session.run(&pcm, &run_opts).unwrap();
        }
        for _ in 0..runs.max(1) {
            let t = Instant::now();
            let tr = session.run(&pcm, &run_opts).unwrap();
            let e = t.elapsed().as_secs_f64() * 1e3;
            times.push(e);
            stages.push((e, tr.timings.mel_ms, tr.timings.encode_ms, tr.timings.decode_ms));
            text = tr.text;
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        stages.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let m = stages[stages.len() / 2];
        eprintln!("ref stages: total {:.2} mel {:.2} encode {:.2} decode {:.2}", m.0, m.1, m.2, m.3);
        let name = wav.rsplit('/').next().unwrap();
        println!("ref\t{}\tmedian_ms\t{:.2}\tmin_ms\t{:.2}\t{}", name, times[times.len() / 2], times[0], text);
        // REFTOOL_WORDS=1: one more run with word timestamps, one line per word.
        if std::env::var("REFTOOL_WORDS").map(|v| v == "1").unwrap_or(false) {
            let opts = RunOptions { timestamps: transcribe_cpp::TimestampKind::Word, ..Default::default() };
            let tr = session.run(&pcm, &opts).unwrap();
            for w in &tr.words {
                println!("word\t{}\t{}\t{}", w.t0_ms, w.t1_ms, w.text.trim());
            }
        }
    }
}
