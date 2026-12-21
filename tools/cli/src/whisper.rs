//! `voxasr whisper`: Whisper (ggml `.bin`) transcription with whisper-rs's
//! parameters, printing what `tools/whisperref` prints so the two diff
//! line for line.
//!
//!   voxasr whisper [options] <model.bin> <audio.wav>...
//!
//! Parameters default to voxtype's plain dictation (greedy best_of 1,
//! suppress_blank, suppress_nst, no_context, single segment under 30 s).
//!   --beam             voxtype's retry: beam search 5, no single segment
//!   --timed            voxtype's timed decode: no single segment
//!   --lang CODE        language (default en); "auto" detects
//!   --translate        translate to English
//!   --prompt STR       initial prompt
//!   --audio-ctx N      audio_ctx (voxtype's context_window_optimization)
//!   --no-fallback      temperature_inc 0
//!   --ctx-opt          voxtype's context_window_optimization (audio_ctx from the duration)
//!   --temperature T    the request's temperature (voxtype's API path)
//!   --detect L1,L2     voxtype's constrained detection before each run
//!   --tokens           print every token
//!   --runs N           calls per file on one session (default 1)
//!   --fresh            a new session for every run
//!   --profile          per-op profile on stderr (VOXVK_PROFILE=1 / VOXASR_PROFILE=1)
//!   --trace            print every greedy step's two most probable tokens
//!   --flash-attn       accepted and ignored: the engine's attention is always fused
//!   --cpp-nospeech     whisper.cpp's no-speech rule (stale logits row 0), for parity runs;
//!                      VOXASR_WHISPER_CPP_NOSPEECH=1 does the same
//!   --device, --threads (default 4), --kernels as for transcription

use std::time::Instant;
use voxasr::device;
use voxasr::whisper::lang_str;
use voxasr::whisper_decode::Params;
use voxasr::{Runtime, RuntimeOptions};

fn die(e: impl std::fmt::Display) -> ! {
    eprintln!("voxasr whisper: {}", e);
    std::process::exit(1);
}

fn read_wav(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| die(format!("{}: {}", path, e)));
    voxasr::wav::parse(&bytes).unwrap_or_else(|e| die(format!("{}: {}", path, e)))
}

pub fn main(args: &[String]) {
    let mut device_s = std::env::var("VOXASR_DEVICE").unwrap_or_else(|_| String::from("auto"));
    let mut threads: usize = 4;
    let mut kernels_s = String::from("auto");
    let (mut runs, mut beam, mut timed, mut translate, mut no_fallback, mut tokens, mut fresh) = (1usize, false, false, false, false, false, false);
    let mut profile = false;
    let mut ctx_opt = false;
    let mut temperature: Option<f32> = None;
    let mut trace = false;
    let mut cpp_nospeech = false;
    let mut lang: Option<String> = Some(String::from("en"));
    let mut prompt: Option<String> = None;
    let mut audio_ctx: Option<i32> = None;
    let mut detect: Option<Vec<String>> = None;
    let mut pos: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut next = || {
            i += 1;
            args.get(i).cloned().unwrap_or_else(|| die(format!("{} needs a value", a)))
        };
        match a {
            "--device" => device_s = next(),
            "--threads" | "-t" => threads = next().parse().unwrap_or_else(|e| die(e)),
            "--kernels" => kernels_s = next(),
            "--runs" => runs = next().parse().unwrap_or_else(|e| die(e)),
            "--beam" => beam = true,
            "--timed" => timed = true,
            "--lang" => {
                let l = next();
                lang = if l == "auto" { None } else { Some(l) };
            }
            "--translate" => translate = true,
            "--prompt" => prompt = Some(next()),
            "--audio-ctx" => audio_ctx = Some(next().parse().unwrap_or_else(|e| die(e))),
            "--no-fallback" => no_fallback = true,
            "--detect" => detect = Some(next().split(',').map(String::from).collect()),
            "--tokens" => tokens = true,
            "--fresh" => fresh = true,
            "--profile" => profile = true,
            "--ctx-opt" => ctx_opt = true,
            "--temperature" => temperature = Some(next().parse().unwrap_or_else(|e| die(e))),
            "--trace" => trace = true,
            "--cpp-nospeech" => cpp_nospeech = true,
            // whisper.cpp's kernel option; the engine always fuses its
            // attention, so this changes nothing (accepted for parity runs).
            "--flash-attn" => {}
            _ if a.starts_with("--") => die(format!("unknown option {}", a)),
            _ => pos.push(args[i].clone()),
        }
        i += 1;
    }
    if pos.len() < 2 {
        die("usage: voxasr whisper [options] <model.bin> <audio.wav>...");
    }
    let choice = device::parse_choice(&device_s).unwrap_or_else(|e| die(e));
    let kernels = voxasr::parse_kernels(&kernels_s).unwrap_or_else(|e| die(e));
    let rt = Runtime::new(RuntimeOptions { threads, kernels }).unwrap_or_else(|e| die(e));
    let t0 = Instant::now();
    let model = rt.load(&pos[0], &choice).unwrap_or_else(|e| die(e));
    let mut s = model.whisper_session().unwrap_or_else(|e| die(e));
    s.prepare().unwrap_or_else(|e| die(e));
    println!("load_ms {:.1}", t0.elapsed().as_secs_f64() * 1e3);
    eprintln!("device {}", model.device);
    if let Some(pr) = &prompt {
        println!("prompt_tokens {:?}", model.whisper_tokenize(pr.as_bytes()).unwrap_or_default());
    }
    for wav in &pos[1..] {
        let pcm = read_wav(wav);
        let dur = pcm.len() as f32 / 16000.0;
        let name = wav.rsplit('/').next().unwrap_or(wav);
        // A fresh state per file, as whisperref makes one.
        s = model.whisper_session().unwrap_or_else(|e| die(e));
        s.prepare().unwrap_or_else(|e| die(e));
        for run in 0..runs {
            if fresh && run > 0 {
                s = model.whisper_session().unwrap_or_else(|e| die(e));
                s.prepare().unwrap_or_else(|e| die(e));
            }
            let mut chosen: Option<String> = None;
            if let Some(langs) = &detect {
                let t = Instant::now();
                let (id, probs) = s.lang_detect(&pcm).unwrap_or_else(|e| die(e));
                let mut best = String::new();
                let mut bp = -1.0f32;
                let mut line = String::new();
                for l in langs {
                    let p = voxasr::whisper::lang_id(l).map(|i| probs[i]).unwrap_or(-1.0);
                    line.push_str(&format!(" {}={:.6}", l, p));
                    if p > bp {
                        bp = p;
                        best = l.clone();
                    }
                }
                println!("## {} detect_ms {:.2} detected {} selected {}{}", name, t.elapsed().as_secs_f64() * 1e3, lang_str(id).unwrap_or("?"), best, line);
                chosen = Some(best.clone());
            }
            let mut p = if beam { Params::beam(5) } else { Params::greedy(1) };
            p.language = chosen.clone().or_else(|| lang.clone());
            p.translate = translate;
            p.suppress_blank = true;
            p.suppress_nst = true;
            p.no_context = true;
            p.initial_prompt = prompt.as_ref().map(|s| s.as_bytes().to_vec());
            if dur < 30.0 && !beam && !timed {
                p.single_segment = true;
            }
            let ctx = audio_ctx.or(if ctx_opt && dur <= 22.5 { Some((((dur * 50.0) as i32 + 128).max(384) + 7) / 8 * 8) } else { None });
            if let (Some(a), false) = (ctx, beam) {
                p.audio_ctx = a;
            }
            if let Some(t) = temperature {
                p.temperature = t;
            }
            if no_fallback {
                p.temperature_inc = 0.0;
            }
            p.trace = trace;
            p.whisper_cpp_no_speech = cpp_nospeech;
            let t = Instant::now();
            let out = s.full(&pcm, &p).unwrap_or_else(|e| die(e));
            let call_ms = t.elapsed().as_secs_f64() * 1e3;
            println!("## {} run {} ms {:.2} lang {}", name, run, call_ms, lang_str(out.lang_id.max(0) as usize).unwrap_or("?"));
            let tm = &s.timings;
            eprintln!("{} run {}: mel {:.1} encode {:.1} decode {:.1} ({} calls) total {:.1} ms", name, run, tm.mel_ms, tm.encode_ms, tm.decode_ms, tm.decode_calls, tm.total_ms);
            if profile {
                eprint!("{}", s.take_profile());
            }
            let mut text = String::new();
            for seg in &out.segments {
                let st = String::from_utf8_lossy(&seg.text);
                println!("seg {} {} {}", seg.t0, seg.t1, st);
                text.push_str(&st);
                if tokens {
                    for d in &seg.tokens {
                        println!("tok {} p {:.6} plog {:.6} tid {} pt {:.6}", d.id, d.p, d.plog, d.tid, d.pt);
                    }
                }
            }
            println!("text {}", text.trim());
            for a in &out.attempts {
                println!(
                    "attempt seek {} t {:.1} best {} failed {} avg_logprob {:.5} entropy {:.4} no_speech {:.5} sot {:.5} row0 {:.5} kept {}",
                    a.seek, a.temperature, a.best_decoder, a.failed, a.avg_logprob, a.entropy, a.no_speech_prob, a.no_speech_sot, a.no_speech_row0, a.kept
                );
            }
            for st in &out.steps {
                println!(
                    "step seek {} t {:.1} i {} dec {} chose {} top {} {:.5} {} {:.5} tsrule {:.5} {:.5}",
                    st.seek, st.temperature, st.step, st.decoder, st.chosen, st.top[0].0, st.top[0].1, st.top[1].0, st.top[1].1, st.ts_logprob, st.max_text_logprob
                );
            }
        }
    }
}
