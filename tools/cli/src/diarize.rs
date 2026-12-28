//! `voxasr diarize`: speaker turns from a Sortformer or Nemotron-3-Diarization model.
//!
//!   voxasr diarize [options] <model.gguf> <audio.wav>
//!
//! Options:
//!   --mode A|B             A: commit on each feed (default); B: fixed chunk grid (= batch)
//!   --feed-ms N            feed the audio in slices of N ms (default 30000; 0 = one feed)
//!   --min-chunk-ms N       mode A: shortest chunk a feed commits (default 2000)
//!   --preset P             default | very_high | low | very_low | ultra_low
//!   --threshold T          slot activity threshold (default 0.5)
//!   --rttm FILE            write the turns as RTTM (default: stdout)
//!   --uri NAME             RTTM file id (default: the wav's stem)
//!   --probs FILE           write the frame probabilities, little-endian f32 [frames][slots]
//!   --stop-at-ms MS        stop feeding at MS (no flush) and write --snapshot-out
//!   --snapshot-out FILE    where --stop-at-ms writes the stream's snapshot
//!   --restore FILE         continue a snapshot: feed the wav from where it stopped
//!   --runs N               one warmup, then N timed runs; report the median
//!   --timings              per-op profile on stderr (CPU: with VOXASR_PROFILE=1)
//!   --mem                  print where the GPU memory sits after load and after the run
//!   --device, --threads, --kernels as for transcription
//!
//! Prints one JSON line on stderr: audio length, wall time, real-time factor,
//! slots used and seconds per slot.

use std::io::Write;
use std::time::Instant;
use voxasr::device;
use voxasr::{DiarizeMode, DiarizeParams, Preset, Runtime, RuntimeOptions, Turn};

fn die(e: impl std::fmt::Display) -> ! {
    eprintln!("voxasr diarize: {}", e);
    std::process::exit(1);
}

fn usage() -> ! {
    eprintln!("usage: voxasr diarize [--mode A|B] [--feed-ms N] [--min-chunk-ms N] [--preset P] [--threshold T] [--rttm FILE] [--uri NAME] [--probs FILE]");
    eprintln!("                      [--stop-at-ms MS --snapshot-out FILE | --restore FILE] [--runs N] [--device D] [--threads N] [--kernels K] <model.gguf> <audio.wav>");
    std::process::exit(2);
}

/// Whole turns sorted by start: an open turn is reported again by later
/// updates with the same slot and start, and the latest report wins.
fn merge(mut turns: Vec<Turn>) -> Vec<Turn> {
    turns.sort_by_key(|t| (t.slot, t.t0_ms, t.t1_ms));
    let mut out: Vec<Turn> = Vec::with_capacity(turns.len());
    for t in turns {
        if let Some(last) = out.last_mut() {
            if last.slot == t.slot && last.t0_ms == t.t0_ms {
                *last = t;
                continue;
            }
        }
        out.push(t);
    }
    out.sort_by_key(|t| (t.t0_ms, t.slot));
    out
}

struct Run {
    turns: Vec<Turn>,
    probs: Vec<f32>,
    wall_ms: f64,
    first_frame: Option<u64>,
}

pub fn main(args: &[String]) {
    let mut device_s = std::env::var("VOXASR_DEVICE").unwrap_or_else(|_| String::from("cpu"));
    let mut threads: usize = std::env::var("VOXASR_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    let mut kernels_s = std::env::var("VOXASR_KERNELS").unwrap_or_else(|_| String::from("auto"));
    let mut p = DiarizeParams::default();
    let mut mode_b = false;
    let mut min_chunk_ms = 2000u32;
    let mut feed_ms: u64 = 30000;
    let mut rttm: Option<String> = None;
    let mut uri: Option<String> = None;
    let mut probs_out: Option<String> = None;
    let mut stop_at: Option<u64> = None;
    let mut snap_out: Option<String> = None;
    let mut restore: Option<String> = None;
    let mut runs = 0usize;
    let mut timings = false;
    let mut mem = false;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut next = || -> String {
            i += 1;
            if i >= args.len() {
                usage();
            }
            args[i].clone()
        };
        match a {
            "--mode" => match next().as_str() {
                "A" | "a" => mode_b = false,
                "B" | "b" => mode_b = true,
                _ => usage(),
            },
            "--feed-ms" => feed_ms = next().parse().unwrap_or_else(|_| usage()),
            "--min-chunk-ms" => min_chunk_ms = next().parse().unwrap_or_else(|_| usage()),
            "--preset" => {
                p.preset = match next().as_str() {
                    "default" => Preset::Default,
                    "very_high" | "very_high_latency" => Preset::VeryHigh,
                    "low" | "low_latency" => Preset::Low,
                    "very_low" | "very_low_latency" => Preset::VeryLow,
                    "ultra_low" | "ultra_low_latency" => Preset::UltraLow,
                    _ => usage(),
                }
            }
            "--threshold" => p.threshold = next().parse().unwrap_or_else(|_| usage()),
            "--rttm" => rttm = Some(next()),
            "--uri" => uri = Some(next()),
            "--probs" => probs_out = Some(next()),
            "--stop-at-ms" => stop_at = Some(next().parse().unwrap_or_else(|_| usage())),
            "--snapshot-out" => snap_out = Some(next()),
            "--restore" => restore = Some(next()),
            "--runs" => runs = next().parse().unwrap_or_else(|_| usage()),
            "--timings" => timings = true,
            "--mem" => mem = true,
            "--device" => device_s = next(),
            "--threads" => threads = next().parse().unwrap_or_else(|_| usage()),
            "--kernels" => kernels_s = next(),
            _ if a.starts_with("--") => usage(),
            _ => files.push(args[i].clone()),
        }
        i += 1;
    }
    if files.len() != 2 || (stop_at.is_some() != snap_out.is_some()) || (stop_at.is_some() && runs > 0) {
        usage();
    }
    p.mode = if mode_b { DiarizeMode::FixedGrid } else { DiarizeMode::OnFeed { min_chunk_ms } };
    let choice = device::parse_choice(&device_s).unwrap_or_else(|e| die(e));
    let kernels = voxasr::parse_kernels(&kernels_s).unwrap_or_else(|e| die(e));
    let rt = Runtime::new(RuntimeOptions { threads, kernels }).unwrap_or_else(|e| die(e));
    let t_load = Instant::now();
    let model = rt.load(&files[0], &choice).unwrap_or_else(|e| die(e));
    let mut d = model.diarizer(p).unwrap_or_else(|e| die(e));
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    if mem {
        crate::report_mem("after load");
    }
    let bytes = std::fs::read(&files[1]).unwrap_or_else(|e| die(format!("{}: {}", files[1], e)));
    let pcm = voxasr::wav::parse(&bytes).unwrap_or_else(|e| die(format!("{}: {}", files[1], e)));
    let sr = model.sample_rate() as u64;
    let snapshot = restore.as_ref().map(|f| std::fs::read(f).unwrap_or_else(|e| die(format!("{}: {}", f, e))));

    let once = |d: &mut voxasr::DiarizeStream| -> Run {
        d.reset();
        let mut start = 0usize;
        if let Some(s) = &snapshot {
            d.restore(s).unwrap_or_else(|e| die(e));
            start = d.samples_fed() as usize;
        }
        let stop = stop_at.map(|ms| ((ms * sr / 1000) as usize).min(pcm.len())).unwrap_or(pcm.len());
        let step = if feed_ms == 0 { pcm.len().max(1) } else { (feed_ms * sr / 1000).max(1) as usize };
        let mut r = Run { turns: Vec::new(), probs: Vec::new(), wall_ms: 0.0, first_frame: None };
        let t0 = Instant::now();
        let mut at = start;
        while at < stop {
            let end = (at + step).min(stop);
            let up = d.feed(&pcm[at..end]).unwrap_or_else(|e| die(e));
            r.first_frame.get_or_insert(up.first_frame);
            r.turns.extend(up.turns);
            r.probs.extend(up.probs);
            at = end;
        }
        if stop_at.is_none() {
            let up = d.flush().unwrap_or_else(|e| die(e));
            r.first_frame.get_or_insert(up.first_frame);
            r.turns.extend(up.turns);
            r.probs.extend(up.probs);
        }
        r.wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        r
    };

    let run = if runs > 0 {
        let _ = once(&mut d);
        let mut all: Vec<Run> = (0..runs).map(|_| once(&mut d)).collect();
        all.sort_by(|a, b| a.wall_ms.total_cmp(&b.wall_ms));
        all.swap_remove(all.len() / 2)
    } else {
        once(&mut d)
    };
    if timings {
        eprint!("{}", d.take_profile());
    }
    if mem {
        crate::report_mem("after the run");
    }
    if let (Some(f), Some(_)) = (&snap_out, stop_at) {
        std::fs::write(f, d.snapshot()).unwrap_or_else(|e| die(format!("{}: {}", f, e)));
    }
    if let Some(f) = &probs_out {
        let mut b = Vec::with_capacity(run.probs.len() * 4);
        for v in &run.probs {
            b.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(f, b).unwrap_or_else(|e| die(format!("{}: {}", f, e)));
    }
    let turns = merge(run.turns);
    let name = uri.unwrap_or_else(|| std::path::Path::new(&files[1]).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
    let mut text = String::new();
    for t in &turns {
        text.push_str(&format!("SPEAKER {} 1 {:.3} {:.3} <NA> <NA> S{} <NA> <NA>\n", name, t.t0_ms as f64 / 1000.0, (t.t1_ms - t.t0_ms) as f64 / 1000.0, t.slot + 1));
    }
    match &rttm {
        Some(f) => std::fs::write(f, &text).unwrap_or_else(|e| die(format!("{}: {}", f, e))),
        None => {
            let _ = std::io::stdout().write_all(text.as_bytes());
        }
    }
    let audio_s = pcm.len() as f64 / sr as f64;
    let mut per = [0.0f64; 16];
    for t in &turns {
        per[t.slot as usize] += (t.t1_ms - t.t0_ms) as f64 / 1000.0;
    }
    let used: Vec<String> = per.iter().enumerate().filter(|(_, &s)| s > 0.0).map(|(k, s)| format!("\"S{}\":{:.1}", k + 1, s)).collect();
    eprintln!(
        "{{\"uri\":\"{}\",\"device\":\"{}\",\"threads\":{},\"mode\":\"{}\",\"feed_ms\":{},\"audio_s\":{:.2},\"load_ms\":{:.1},\"wall_ms\":{:.1},\"rtf_x\":{:.1},\"frames\":{},\"first_frame\":{},\"n_spk\":{},\"spk_secs\":{{{}}}}}",
        name,
        model.device,
        rt.threads(),
        if mode_b { "B" } else { "A" },
        feed_ms,
        audio_s,
        load_ms,
        run.wall_ms,
        audio_s * 1000.0 / run.wall_ms.max(1e-9),
        run.probs.len() / d.n_speakers().max(1),
        run.first_frame.unwrap_or(0),
        used.len(),
        used.join(",")
    );
}
