//! voxasr command line.
//!
//!   voxasr [options] <model.gguf> <audio.wav>...   print each transcript
//!   voxasr --list-devices                          show compute devices
//!
//! Options:
//!   --device auto|cpu|vulkan|vulkan:N   compute device (env VOXASR_DEVICE, default auto)
//!   --threads N                         CPU threads (env VOXASR_THREADS, default 8)
//!   --repeat N                          run each file N times, report the fastest
//!   --timings                           print timings to stderr

use std::time::Instant;
use voxasr::api::{ms, Engine};
use voxasr::device;

fn usage() -> ! {
    eprintln!("usage: voxasr [--device auto|cpu|vulkan|vulkan:N] [--threads N] [--repeat N] [--timings] <model.gguf> <audio.wav>...");
    eprintln!("       voxasr --list-devices");
    std::process::exit(2);
}

fn list_devices() {
    let devs = device::list();
    if devs.is_empty() {
        println!("no Vulkan devices (or no Vulkan loader)");
    }
    for d in &devs {
        println!(
            "vulkan:{}  {}  [{} {}, vendor 0x{:04x} device 0x{:04x}, {} MiB device-local]",
            d.index,
            d.name,
            device::vendor_name(d.vendor),
            device::kind_name(d.kind),
            d.vendor,
            d.device_id,
            d.local_bytes >> 20
        );
    }
    println!("cpu  (always available)");
    match device::select(&device::Choice::Auto) {
        Ok(device::Selected::Cpu) => println!("auto -> cpu"),
        Ok(device::Selected::Vulkan(i, name)) => println!("auto -> vulkan:{} ({})", i, name),
        Err(e) => println!("auto -> error: {}", e),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut device_s = match std::env::var("VOXASR_DEVICE") {
        Ok(s) => s,
        Err(_) => String::from("auto"),
    };
    let mut threads: usize = match std::env::var("VOXASR_THREADS") {
        Ok(s) => s.parse().unwrap_or(8),
        Err(_) => 8,
    };
    let mut repeat = 1;
    let mut timings = false;
    let mut files: Vec<String> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--list-devices" {
            list_devices();
            return;
        } else if a == "--device" && i + 1 < args.len() {
            device_s = args[i + 1].clone();
            i += 1;
        } else if a == "--threads" && i + 1 < args.len() {
            threads = args[i + 1].parse().unwrap_or_else(|_| usage());
            i += 1;
        } else if a == "--repeat" && i + 1 < args.len() {
            repeat = args[i + 1].parse().unwrap_or_else(|_| usage());
            i += 1;
        } else if a == "--timings" {
            timings = true;
        } else if a.starts_with("--") {
            usage();
        } else {
            files.push(args[i].clone());
        }
        i += 1;
    }
    if files.len() < 2 {
        usage();
    }
    let choice = match device::parse_choice(&device_s) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("voxasr: {}", e);
            std::process::exit(2);
        }
    };
    let t0 = Instant::now();
    let mut engine = match Engine::load(&files[0], &choice, threads) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("voxasr: {}", e);
            std::process::exit(1);
        }
    };
    eprintln!("voxasr: device {}, {} CPU threads, model loaded in {:.0} ms", engine.device, engine.threads, ms(t0));
    let mut f = 1;
    while f < files.len() {
        let bytes = match std::fs::read(&files[f]) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("voxasr: {}: {}", files[f], e);
                std::process::exit(1);
            }
        };
        let pcm = match voxasr::wav::parse(&bytes) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("voxasr: {}: {}", files[f], e);
                std::process::exit(1);
            }
        };
        let mut best: Option<voxasr::api::Transcript> = None;
        let mut r = 0;
        while r < repeat {
            match engine.transcribe(&pcm) {
                Ok(t) => {
                    let better = match &best {
                        None => true,
                        Some(b) => t.timings.total_ms < b.timings.total_ms,
                    };
                    if better {
                        best = Some(t);
                    }
                }
                Err(e) => {
                    eprintln!("voxasr: {}: {}", files[f], e);
                    std::process::exit(1);
                }
            }
            r += 1;
        }
        if let Some(t) = best {
            if timings {
                eprintln!(
                    "{}: {:.2} s audio, total {:.1} ms (mel {:.1}, encode {:.1}, decode {:.1}), {} tokens",
                    files[f],
                    pcm.len() as f64 / 16000.0,
                    t.timings.total_ms,
                    t.timings.mel_ms,
                    t.timings.encode_ms,
                    t.timings.decode_ms,
                    t.tokens.len()
                );
            }
            if timings {
                eprint!("{}", engine.take_profile());
            }
            if files.len() > 2 {
                println!("{}\t{}", files[f], t.text);
            } else {
                println!("{}", t.text);
            }
        }
        f += 1;
    }
}
