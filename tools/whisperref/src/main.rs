//! Whisper reference runner: whisper-rs as voxtype uses it (voxasr
//! validation only). Parameters default to voxtype's `build_params` for a
//! plain dictation (greedy best_of 1, suppress_blank, suppress_nst,
//! no_context, single segment under 30 s, temperature fallback as
//! whisper.cpp's defaults).
//!
//! usage: whisperref [options] MODEL WAV...
//!   --gpu             load with use_gpu (a Vulkan build); default CPU
//!   --flash-attn      whisper.cpp's flash attention (voxtype's [whisper] flash_attention)
//!   -t N              threads (default 4, voxtype's min(cores, 4))
//!   --runs N          decodes per file on one state (default 1); timings per run
//!   --beam            voxtype's retry: beam search 5, no single segment
//!   --timed           voxtype's timed decode: no single segment
//!   --lang CODE       language (default en); "auto" = None (whisper detects)
//!   --translate       translate to English
//!   --prompt STR      initial prompt
//!   --audio-ctx N     audio_ctx (voxtype's context_window_optimization)
//!   --no-fallback     temperature_inc 0
//!   --ctx-opt         voxtype's context_window_optimization (audio_ctx from the duration)
//!   --temperature T   the request's temperature (voxtype's API path)
//!   --detect L1,L2    voxtype's constrained detection: pcm_to_mel + lang_detect,
//!                     print the probabilities of these languages
//!   --tokens          print every token (id, p, plog, tid, pt)
//!   --fresh           a new state for every run (default: one state per file)
use std::time::Instant;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

struct Opts {
    gpu: bool,
    flash_attn: bool,
    threads: i32,
    runs: usize,
    beam: bool,
    timed: bool,
    lang: Option<String>,
    translate: bool,
    prompt: Option<String>,
    audio_ctx: Option<i32>,
    ctx_opt: bool,
    temperature: Option<f32>,
    no_fallback: bool,
    detect: Option<Vec<String>>,
    tokens: bool,
    fresh: bool,
}

fn read_wav(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read wav");
    voxasr_core::wav::parse(&bytes).expect("parse wav")
}

fn params<'a>(o: &'a Opts, dur: f32) -> FullParams<'a, 'a> {
    let mut p = if o.beam { FullParams::new(SamplingStrategy::BeamSearch { beam_size: 5, patience: -1.0 }) } else { FullParams::new(SamplingStrategy::Greedy { best_of: 1 }) };
    p.set_language(o.lang.as_deref());
    p.set_translate(o.translate);
    p.set_n_threads(o.threads);
    p.set_print_special(false);
    p.set_print_progress(false);
    p.set_print_realtime(false);
    p.set_print_timestamps(false);
    p.set_suppress_blank(true);
    p.set_suppress_nst(true);
    p.set_no_context(true);
    if let Some(pr) = &o.prompt {
        p.set_initial_prompt(pr);
    }
    if dur < 30.0 && !o.beam && !o.timed {
        p.set_single_segment(true);
    }
    if let Some(a) = o.audio_ctx.or(if o.ctx_opt { calculate_audio_ctx(dur) } else { None }) {
        if !o.beam {
            p.set_audio_ctx(a);
        }
    }
    if let Some(t) = o.temperature {
        p.set_temperature(t);
    }
    if o.no_fallback {
        p.set_temperature_inc(0.0);
    }
    p
}

/// voxtype's `calculate_audio_ctx` (context_window_optimization).
fn calculate_audio_ctx(duration_secs: f32) -> Option<i32> {
    if duration_secs <= 22.5 {
        let raw = (duration_secs * 50.0) as i32 + 128;
        Some((raw.max(384) + 7) / 8 * 8)
    } else {
        None
    }
}

fn main() {
    let mut o = Opts {
        gpu: false,
        flash_attn: false,
        threads: 4,
        runs: 1,
        beam: false,
        timed: false,
        lang: Some(String::from("en")),
        translate: false,
        prompt: None,
        audio_ctx: None,
        ctx_opt: false,
        temperature: None,
        no_fallback: false,
        detect: None,
        tokens: false,
        fresh: false,
    };
    let args: Vec<String> = std::env::args().collect();
    let mut pos: Vec<String> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        let mut next = || {
            i += 1;
            args[i].clone()
        };
        match a {
            "--gpu" => o.gpu = true,
            "--flash-attn" => o.flash_attn = true,
            "-t" => o.threads = next().parse().unwrap(),
            "--runs" => o.runs = next().parse().unwrap(),
            "--beam" => o.beam = true,
            "--timed" => o.timed = true,
            "--lang" => {
                let l = next();
                o.lang = if l == "auto" { None } else { Some(l) };
            }
            "--translate" => o.translate = true,
            "--prompt" => o.prompt = Some(next()),
            "--audio-ctx" => o.audio_ctx = Some(next().parse().unwrap()),
            "--no-fallback" => o.no_fallback = true,
            "--ctx-opt" => o.ctx_opt = true,
            "--temperature" => o.temperature = Some(next().parse().unwrap()),
            "--detect" => o.detect = Some(next().split(',').map(String::from).collect()),
            "--tokens" => o.tokens = true,
            "--fresh" => o.fresh = true,
            _ => pos.push(args[i].clone()),
        }
        i += 1;
    }
    let model = &pos[0];
    let t0 = Instant::now();
    let mut cp = WhisperContextParameters::default();
    cp.use_gpu(o.gpu);
    cp.flash_attn(o.flash_attn);
    let ctx = WhisperContext::new_with_params(model, cp).expect("load");
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("load_ms {:.1}", load_ms);
    if let Some(pr) = &o.prompt {
        println!("prompt_tokens {:?}", ctx.tokenize(pr, 1024).expect("tokenize"));
    }
    for wav in &pos[1..] {
        let pcm = read_wav(wav);
        let dur = pcm.len() as f32 / 16000.0;
        let name = wav.rsplit('/').next().unwrap();
        let mut state = ctx.create_state().expect("state");
        for run in 0..o.runs {
            if o.fresh && run > 0 {
                state = ctx.create_state().expect("state");
            }
            let mut chosen: Option<String> = None;
            if let Some(langs) = &o.detect {
                let t = Instant::now();
                state.pcm_to_mel(&pcm, o.threads as usize).expect("mel");
                let (id, probs) = state.lang_detect(0, o.threads as usize).expect("detect");
                let mut best = String::new();
                let mut bp = -1.0f32;
                let mut line = String::new();
                for l in langs {
                    let p = whisper_rs::get_lang_id(l).map(|i| probs[i as usize]).unwrap_or(-1.0);
                    line.push_str(&format!(" {}={:.6}", l, p));
                    if p > bp {
                        bp = p;
                        best = l.clone();
                    }
                }
                println!("## {} detect_ms {:.2} detected {} selected {}{}", name, t.elapsed().as_secs_f64() * 1e3, whisper_rs::get_lang_str(id).unwrap_or("?"), best, line);
                chosen = Some(best.clone());
            }
            let mut p = params(&o, dur);
            if let Some(l) = &chosen {
                p.set_language(Some(l));
            }
            let t = Instant::now();
            state.full(p, &pcm).expect("full");
            let call_ms = t.elapsed().as_secs_f64() * 1e3;
            println!("## {} run {} ms {:.2} lang {}", name, run, call_ms, whisper_rs::get_lang_str(state.full_lang_id_from_state()).unwrap_or("?"));
            let mut text = String::new();
            for seg in state.as_iter() {
                let s = seg.to_str_lossy().unwrap();
                println!("seg {} {} {}", seg.start_timestamp(), seg.end_timestamp(), s);
                text.push_str(&s);
                if o.tokens {
                    for k in 0..seg.n_tokens() {
                        let tk = seg.get_token(k).unwrap();
                        let d = tk.token_data();
                        println!("tok {} p {:.6} plog {:.6} tid {} pt {:.6}", d.id, d.p, d.plog, d.tid, d.pt);
                    }
                }
            }
            println!("text {}", text.trim());
        }
    }
}
