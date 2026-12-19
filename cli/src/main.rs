//! voxasr command line.
//!
//!   voxasr [options] <model.gguf> <audio.wav>...   print each transcript
//!   voxasr --list-devices                          show compute devices
//!   voxasr --selftest [--device vulkan:N]          check every GPU op against the CPU op
//!   voxasr --compare <model.gguf> <audio.wav>...   run CPU and GPU, compare encoder outputs
//!
//! Options:
//!   --device auto|cpu|vulkan|vulkan:N   compute device (env VOXASR_DEVICE, default auto)
//!   --threads N                         CPU threads (env VOXASR_THREADS, default 8)
//!   --repeat N                          run each file N times, report the fastest
//!   --runs N                            one warmup, then N timed runs; print the median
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

fn selftest(choice: &device::Choice) {
    let index = match device::select(choice) {
        Ok(device::Selected::Vulkan(i, name)) => {
            println!("selftest: cpu (reference) vs vulkan:{} ({})", i, name);
            i
        }
        _ => {
            eprintln!("voxasr: --selftest needs a Vulkan device");
            std::process::exit(1);
        }
    };
    let mut cpu = voxasr::cpu::CpuOps::new(8);
    let mut gpu = match voxasr::vk::VkOps::new(index) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("voxasr: {}", e);
            std::process::exit(1);
        }
    };
    let results = voxasr::selftest::compare(&mut cpu, &mut gpu);
    let mut worst = 0.0f32;
    for (name, err) in &results {
        let ok = *err < 1e-3;
        println!("  {:<24} max rel err {:.2e}  {}", name, err, if ok { "ok" } else { "FAIL" });
        if !(*err < worst) {
            worst = *err;
        }
    }
    if !(worst < 1e-3) {
        std::process::exit(1);
    }
}

fn compare(files: &[String], threads: usize) {
    let mut cpu = Engine::load(&files[0], &device::Choice::Cpu, threads).unwrap_or_else(|e| {
        eprintln!("voxasr: {}", e);
        std::process::exit(1)
    });
    let mut gpu = Engine::load_with(&files[0], &device::Choice::Vulkan(None), threads, true).unwrap_or_else(|e| {
        eprintln!("voxasr: {}", e);
        std::process::exit(1)
    });
    gpu.cpu_decode = true;
    println!("compare: {} vs {}", cpu.device, gpu.device);
    let mut bad = false;
    for f in &files[1..] {
        let bytes = std::fs::read(f).unwrap();
        let pcm = voxasr::wav::parse(&bytes).unwrap();
        let a = cpu.transcribe(&pcm).unwrap();
        let b = gpu.transcribe(&pcm).unwrap();
        let pa = cpu.last_projection();
        let pb = gpu.last_projection();
        let mut mx = 0.0f32;
        let mut md = 0.0f32;
        for i in 0..pa.len() {
            mx = mx.max(pa[i].abs());
            md = md.max((pa[i] - pb[i]).abs());
        }
        gpu.cpu_decode = false;
        let c = gpu.transcribe(&pcm).unwrap();
        gpu.cpu_decode = true;
        let same = a.text == b.text && b.text == c.text;
        bad |= !same || !(md / mx < 1e-2);
        println!("  {}: joint input max rel err {:.2e}, transcripts {}", f, md / mx, if same { "identical" } else { "DIFFER" });
        if !same {
            println!("    cpu: {}\n    gpu: {}\n    gpu decode: {}", a.text, b.text, c.text);
        }
    }
    if bad {
        std::process::exit(1);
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
    let mut runs: usize = 0;
    let mut timings = false;
    let mut files: Vec<String> = Vec::new();
    let mut mode = 0;
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--list-devices" {
            list_devices();
            return;
        } else if a == "--selftest" {
            mode = 1;
        } else if a == "--bench-ops" {
            mode = 3;
        } else if a == "--compare" {
            mode = 2;
        } else if a == "--device" && i + 1 < args.len() {
            device_s = args[i + 1].clone();
            i += 1;
        } else if a == "--threads" && i + 1 < args.len() {
            threads = args[i + 1].parse().unwrap_or_else(|_| usage());
            i += 1;
        } else if a == "--runs" && i + 1 < args.len() {
            runs = args[i + 1].parse().unwrap_or_else(|_| usage());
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
    let choice = match device::parse_choice(&device_s) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("voxasr: {}", e);
            std::process::exit(2);
        }
    };
    if mode == 1 {
        selftest(&choice);
        return;
    }
    if mode == 3 {
        let mut ops: Box<dyn voxasr::ops::Ops> = match device::select(&choice) {
            Ok(device::Selected::Vulkan(i, _)) => Box::new(voxasr::vk::VkOps::new(i).unwrap()),
            _ => Box::new(voxasr::cpu::CpuOps::new(threads)),
        };
        let t: usize = std::env::var("VOXASR_BENCH_T").ok().and_then(|v| v.parse().ok()).unwrap_or(61);
        let t0 = Instant::now();
        voxasr::selftest::bench(ops.as_mut(), t, std::env::var("VOXASR_BENCH_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20));
        eprintln!("bench-ops: T={} x20 in {:.1} ms", t, ms(t0));
        eprint!("{}", ops.take_profile());
        return;
    }
    if files.len() < 2 {
        usage();
    }
    if mode == 2 {
        compare(&files, threads);
        return;
    }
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
        if runs > 0 {
            let mut all: Vec<voxasr::api::Transcript> = Vec::new();
            let mut r = 0;
            while r <= runs {
                match engine.transcribe(&pcm) {
                    Ok(t) => {
                        if r > 0 {
                            all.push(t);
                        }
                    }
                    Err(e) => {
                        eprintln!("voxasr: {}: {}", files[f], e);
                        std::process::exit(1);
                    }
                }
                r += 1;
            }
            all.sort_by(|a, b| a.timings.total_ms.partial_cmp(&b.timings.total_ms).unwrap());
            let med = &all[all.len() / 2];
            let name = match files[f].rsplit('/').next() {
                Some(n) => n,
                None => files[f].as_str(),
            };
            if timings {
                eprintln!(
                    "{}: median {:.2} ms (mel {:.2}, encode {:.2}, decode {:.2})",
                    name, med.timings.total_ms, med.timings.mel_ms, med.timings.encode_ms, med.timings.decode_ms
                );
                eprint!("{}", engine.take_profile());
            }
            println!("voxasr\t{}\tmedian_ms\t{:.2}\tmin_ms\t{:.2}\t{}", name, med.timings.total_ms, all[0].timings.total_ms, med.text);
            f += 1;
            continue;
        }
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
