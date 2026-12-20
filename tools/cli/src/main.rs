//! voxasr command line.
//!
//!   voxasr [options] <model.gguf> <audio.wav>...   print each transcript
//!   voxasr --list-devices                          show devices and CPU kernel sets
//!   voxasr --inspect <model.gguf>                  show what a model file holds
//!   voxasr --selftest [--device vulkan:N]          every op on every kernel set and the
//!                                                  GPU, against the portable reference
//!   voxasr --compare <model.gguf> <audio.wav>...   run CPU and GPU, compare encoder outputs
//!   voxasr --bench-ops [--device D]                time each op at encoder sizes
//!   voxasr --reload N <model.gguf> <audio.wav>     load, transcribe and drop N times;
//!                                                  report RSS, open files and VRAM
//!
//! Options:
//!   --device auto|cpu|vulkan|vulkan:N   compute device (env VOXASR_DEVICE, default auto)
//!   --threads N                         CPU threads (env VOXASR_THREADS, default 8)
//!   --kernels auto|portable|avx2|avx512 CPU kernel set (env VOXASR_KERNELS, default auto)
//!   --repeat N                          run each file N times, report the fastest
//!   --runs N                            one warmup, then N timed runs; print the median
//!   --timings                           print timings to stderr
//!   --mem                               print this process's GPU memory resident in VRAM and in GTT (DRM fdinfo) after load and after each file
//!   --words                             after the transcript, one line per word: word<TAB>t0_ms<TAB>t1_ms<TAB>text
//!   --fallback                          if the GPU is lost, reload on the CPU and retry
//!
//! Fault injection: VOXASR_FAULT=device_lost@N or fence_timeout@N fails the
//! Nth GPU submission.

use std::sync::Arc;
use std::time::Instant;
use voxasr::device::{self, Choice, Selected};
use voxasr::selftest;
use voxasr::{ms, Error, KernelChoice, Model, Runtime, RuntimeOptions, Transcript};

fn usage() -> ! {
    eprintln!("usage: voxasr [--device auto|cpu|vulkan|vulkan:N] [--threads N] [--kernels K] [--runs N] [--timings] [--mem] [--words] [--fallback] <model.gguf> <audio.wav>...");
    eprintln!("       voxasr --list-devices | --inspect <model> | --vram-ballast <MiB> <seconds> | --selftest | --compare <model> <wav>... | --bench-ops | --reload N <model> <wav>");
    std::process::exit(2);
}

fn die(e: impl std::fmt::Display) -> ! {
    eprintln!("voxasr: {}", e);
    std::process::exit(1);
}

fn list_devices(rt: &Runtime) {
    let f = voxasr::cpu_features();
    println!("cpu: avx2+fma+f16c {}, avx512 {}, avx512-vnni {}", f.avx2_fma_f16c, f.avx512, f.avx512_vnni);
    let sets: Vec<&str> = voxasr::available_kernels().iter().map(|k| k.name).collect();
    println!("cpu kernel sets: {} (using {})", sets.join(", "), rt.kernels().name);
    let devs = rt.devices();
    if devs.is_empty() {
        println!("no Vulkan devices (or no Vulkan loader)");
    }
    for d in &devs {
        println!(
            "vulkan:{}  {}  [{} {}, vendor 0x{:04x} device 0x{:04x}, {} MiB device-local, driver 0x{:x}]",
            d.index,
            d.name,
            device::vendor_name(d.vendor),
            device::kind_name(d.kind),
            d.vendor,
            d.device_id,
            d.local_bytes >> 20,
            d.driver_version
        );
    }
    println!("cpu  (always available)");
    match rt.select(&Choice::Auto) {
        Ok(Selected::Cpu) => println!("auto -> cpu"),
        Ok(Selected::Vulkan(d)) => println!("auto -> vulkan:{} ({})", d.index, d.name),
        Err(e) => println!("auto -> error: {}", e),
    }
}

fn inspect(path: &str) {
    let i = Runtime::inspect(path).unwrap_or_else(|e| die(e));
    println!("{}: {} ({} head), {} tensors, {:.1} M parameters, {} bytes", path, i.architecture, i.head, i.tensors, i.params as f64 / 1e6, i.file_bytes);
    for (t, b) in &i.dtype_bytes {
        println!("  {:<6} {:>12} bytes", t, b);
    }
}

type Outputs = Vec<(String, Vec<f32>, f32)>;

/// The selftest cases on a CPU kernel set.
fn cpu_outputs(ks: &'static voxasr::kernels::KernelSet, threads: usize) -> Result<Outputs, String> {
    let par: Arc<dyn voxasr::par::Parallel> = Arc::new(voxasr::pool::Pool::new(threads));
    let mut loader = voxasr::cpu::CpuLoader::new(par.clone());
    let tw = selftest::build_weights(&mut loader, true).map_err(|e| e.to_string())?;
    let mut ops = voxasr::cpu::CpuOps::new(loader.finish(), ks, par);
    selftest::run(&mut ops, &tw).map_err(|e| e.to_string())
}

fn gpu_outputs(rt: &Runtime, index: u32) -> Result<Outputs, String> {
    let inst = voxasr::vk::Instance::new()?;
    let _ = rt;
    let ctx = voxasr::vk::DeviceCtx::open(inst, index)?;
    let mut loader = voxasr::vk::vk::VkLoader::new(&ctx).map_err(|e| e.to_string())?;
    let tw = selftest::build_weights(&mut loader, voxasr::vk::vk::Q8_MATMUL).map_err(|e| e.to_string())?;
    let mut ops = voxasr::vk::vk::VkOps::new(&ctx, loader.finish().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    selftest::run(&mut ops, &tw).map_err(|e| e.to_string())
}

fn report(name: &str, reference: &Outputs, other: &Outputs) -> bool {
    println!("{} vs portable:", name);
    let mut ok = true;
    for (case, err, tol) in selftest::compare(reference, other) {
        let pass = err <= tol;
        ok &= pass;
        println!("  {:<34} max rel err {:.2e}  {}", case, err, if pass { "ok" } else { "FAIL" });
    }
    ok
}

/// The GPU quantizes activations for Q8_0 products in a pass of its own
/// (division on the GPU may round its last bit differently, which can tip a
/// value's rounding), so its Q8_0 output is checked against the reference's
/// quantized product at a tighter bound than the case's own: within the
/// quantization step of a rare tipped value.
fn report_q8_dequantized(reference: &Outputs, gpu: &Outputs) -> bool {
    let mut ok = true;
    for (name, rv, _) in reference.iter().filter(|c| c.0.starts_with("matmul q8_0 m=")) {
        let Some(g) = gpu.iter().find(|c| &c.0 == name) else { continue };
        let err = selftest::rel_err(rv, &g.1);
        let pass = err <= 1e-3;
        ok &= pass;
        println!("  {:<34} max rel err {:.2e}  {}", format!("{} (quantized)", name), err, if pass { "ok" } else { "FAIL" });
    }
    ok
}

fn selftest_all(rt: &Runtime, choice: &Choice, threads: usize) {
    let reference = cpu_outputs(&voxasr::core::kernels::PORTABLE, threads).unwrap_or_else(|e| die(e));
    let mut ok = true;
    for ks in voxasr::available_kernels() {
        if ks.name == "portable" {
            // Threads change only the split, never a chain: one thread must agree too.
            let one = cpu_outputs(ks, 1).unwrap_or_else(|e| die(e));
            ok &= report("portable, 1 thread", &reference, &one);
            continue;
        }
        let out = cpu_outputs(ks, threads).unwrap_or_else(|e| die(e));
        ok &= report(&format!("cpu {}", ks.name), &reference, &out);
    }
    if *choice != Choice::Cpu {
        match rt.select(&if *choice == Choice::Auto { Choice::Vulkan(None) } else { choice.clone() }) {
            Ok(Selected::Vulkan(d)) => {
                let out = gpu_outputs(rt, d.index).unwrap_or_else(|e| die(e));
                ok &= report(&format!("vulkan:{} ({})", d.index, d.name), &reference, &out);
                ok &= report_q8_dequantized(&reference, &out);
            }
            _ => {
                if *choice != Choice::Auto {
                    die("--selftest: no Vulkan device");
                }
                println!("(no Vulkan device: GPU kernels not checked)");
            }
        }
    }
    if !ok {
        std::process::exit(1);
    }
    println!("selftest: all checks pass");
}

fn read_wav(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| die(format!("{}: {}", path, e)));
    voxasr::wav::parse(&bytes).unwrap_or_else(|e| die(format!("{}: {}", path, e)))
}

fn compare(rt: &Runtime, files: &[String]) {
    let cpu = rt.load(&files[0], &Choice::Cpu).unwrap_or_else(|e| die(e));
    let gpu = rt.load_with(&files[0], &Choice::Vulkan(None), true).unwrap_or_else(|e| die(e));
    let mut cs = cpu.session().unwrap_or_else(|e| die(e));
    let mut gs = gpu.session().unwrap_or_else(|e| die(e));
    gs.cpu_decode = true;
    println!("compare: {} vs {}", cpu.device, gpu.device);
    let mut bad = false;
    for f in &files[1..] {
        let pcm = read_wav(f);
        let a = cs.transcribe(&pcm).unwrap_or_else(|e| die(e));
        let b = gs.transcribe(&pcm).unwrap_or_else(|e| die(e));
        let err = selftest::rel_err(cs.last_projection(), gs.last_projection());
        gs.cpu_decode = false;
        let c = gs.transcribe(&pcm).unwrap_or_else(|e| die(e));
        gs.cpu_decode = true;
        let same = a.text == b.text && b.text == c.text;
        // A NaN error counts as bad.
        bad |= !same || err.partial_cmp(&1e-2) != Some(std::cmp::Ordering::Less);
        println!("  {}: joint input max rel err {:.2e}, transcripts {}", f, err, if same { "identical" } else { "DIFFER" });
        if !same {
            println!("    cpu: {}\n    gpu: {}\n    gpu decode: {}", a.text, b.text, c.text);
        }
    }
    if bad {
        std::process::exit(1);
    }
}

/// VmRSS in KiB, open file descriptors, and this process's VRAM in bytes
/// (the `drm-memory-vram` of its DRM file descriptors, as amdgpu, i915/xe
/// and others report them), if any are open.
fn process_stats() -> (u64, usize, Option<u64>) {
    let rss = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse().ok()))
        .unwrap_or(0);
    let fds = std::fs::read_dir("/proc/self/fd").map(|d| d.count()).unwrap_or(0);
    let mut vram = None;
    if let Ok(dir) = std::fs::read_dir("/proc/self/fdinfo") {
        for e in dir.flatten() {
            let Ok(s) = std::fs::read_to_string(e.path()) else { continue };
            for l in s.lines().filter(|l| l.starts_with("drm-memory-vram:")) {
                let mut it = l.split_whitespace().skip(1);
                let (Some(v), unit) = (it.next().and_then(|v| v.parse::<u64>().ok()), it.next()) else { continue };
                let bytes = match unit {
                    Some("KiB") => v << 10,
                    Some("MiB") => v << 20,
                    _ => v,
                };
                vram = Some(vram.unwrap_or(0) + bytes);
            }
        }
    }
    (rss, fds, vram)
}

/// This process's GPU memory by placement, from DRM fdinfo: (resident in
/// VRAM, resident in GTT, i.e. system memory), in bytes, summed over its
/// DRM file descriptors. `None` when no descriptor reports them.
fn drm_resident() -> Option<(u64, u64)> {
    let mut out: Option<(u64, u64)> = None;
    for e in std::fs::read_dir("/proc/self/fdinfo").ok()?.flatten() {
        let Ok(s) = std::fs::read_to_string(e.path()) else { continue };
        for l in s.lines() {
            let mut it = l.split_whitespace();
            let (Some(key), Some(v), unit) = (it.next(), it.next().and_then(|v| v.parse::<u64>().ok()), it.next()) else { continue };
            let bytes = match unit {
                Some("KiB") => v << 10,
                Some("MiB") => v << 20,
                _ => v,
            };
            let o = out.get_or_insert((0, 0));
            match key {
                "drm-resident-vram:" => o.0 += bytes,
                "drm-resident-gtt:" => o.1 += bytes,
                _ => {}
            }
        }
    }
    out
}

/// `--mem`: where this process's GPU memory sits.
fn report_mem(when: &str) {
    match drm_resident() {
        Some((v, g)) => eprintln!("mem {}: resident vram {} MiB, gtt {} MiB", when, v >> 20, g >> 20),
        None => eprintln!("mem {}: no DRM memory reported", when),
    }
}

fn vram_ballast(mib: u64, secs: u64) {
    let inst = voxasr::vk::Instance::new().unwrap_or_else(|e| die(e));
    let ctx = voxasr::vk::DeviceCtx::open(inst, 0).unwrap_or_else(|e| die(e));
    let mut stream = voxasr::vk::ctx::Stream::new(&ctx, 64 << 20).unwrap_or_else(|e| die(e));
    let zeros = vec![0u8; 64 << 20];
    let mut held = Vec::new();
    let mut left = mib << 20;
    while left > 0 {
        let n = left.min(256 << 20);
        let b = ctx.buffer(n, false).unwrap_or_else(|e| die(e));
        let mut at = 0;
        while at < n {
            let m = (n - at).min(zeros.len() as u64);
            stream.write(&b, at, &zeros[..m as usize]).unwrap_or_else(|e| die(e));
            at += m;
        }
        held.push(b);
        left -= n;
    }
    report_mem("ballast");
    std::thread::sleep(std::time::Duration::from_secs(secs));
}

/// GPU device nodes this process holds open (`/dev/dri/*`, `/dev/nvidia*`,
/// `/dev/kfd`), as a list for the log, or "none".
fn device_nodes() -> String {
    let mut v: Vec<String> = std::fs::read_dir("/proc/self/fd")
        .map(|d| {
            d.flatten()
                .filter_map(|e| std::fs::read_link(e.path()).ok())
                .map(|p| p.to_string_lossy().into_owned())
                .filter(|p| p.starts_with("/dev/dri/") || p.starts_with("/dev/nvidia") || p == "/dev/kfd")
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    if v.is_empty() {
        "none".into()
    } else {
        v.join(" ")
    }
}

fn reload_loop(rt: &Runtime, choice: &Choice, n: usize, model: &str, wav: &str) {
    let pcm = read_wav(wav);
    let (r0, f0, v0) = process_stats();
    println!("before: rss {} KiB, fds {}, vram {:?} MiB, device nodes {}", r0, f0, v0.map(|v| v >> 20), device_nodes());
    for i in 0..n {
        let m = rt.load(model, choice).unwrap_or_else(|e| die(e));
        let mut s = m.session().unwrap_or_else(|e| die(e));
        let t = s.transcribe(&pcm).unwrap_or_else(|e| die(e));
        let (r1, f1, v1) = process_stats();
        let n1 = device_nodes();
        drop(s);
        drop(m);
        let (r2, f2, v2) = process_stats();
        println!(
            "round {}: loaded rss {} KiB fds {} vram {:?} MiB nodes {}; dropped rss {} KiB fds {} vram {:?} MiB nodes {}; {}",
            i + 1,
            r1,
            f1,
            v1.map(|v| v >> 20),
            n1,
            r2,
            f2,
            v2.map(|v| v >> 20),
            device_nodes(),
            t.text
        );
    }
}

/// Transcribe, and with `fallback`, reload on the CPU when the GPU is lost.
fn transcribe(rt: &Runtime, model: &mut Arc<Model>, session: &mut voxasr::Session, path: &str, pcm: &[f32], fallback: bool) -> Result<Transcript, Error> {
    match session.transcribe(pcm) {
        Ok(t) => Ok(t),
        Err(e) if fallback && e.device_lost() => {
            eprintln!("voxasr: {} on {} ({}); reloading on the CPU", e, model.device, path);
            let path0 = model_path();
            *model = rt.load(&path0, &Choice::Cpu)?;
            *session = model.session()?;
            session.transcribe(pcm)
        }
        Err(e) => Err(e),
    }
}

static MODEL_PATH: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn model_path() -> String {
    MODEL_PATH.get().cloned().unwrap_or_default()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut device_s = std::env::var("VOXASR_DEVICE").unwrap_or_else(|_| String::from("auto"));
    let mut threads: usize = std::env::var("VOXASR_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    let mut kernels_s = std::env::var("VOXASR_KERNELS").unwrap_or_else(|_| String::from("auto"));
    let mut repeat = 1;
    let mut runs: usize = 0;
    let mut reload: usize = 0;
    let mut timings = false;
    let mut fallback = false;
    let mut mem = false;
    let mut words = false;
    let mut files: Vec<String> = Vec::new();
    let mut mode = "";
    let mut i = 1;
    let mut list = false;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize| -> String {
            if *i + 1 >= args.len() {
                usage();
            }
            *i += 1;
            args[*i].clone()
        };
        match a {
            "--list-devices" => list = true,
            "--selftest" => mode = "selftest",
            "--bench-ops" => mode = "bench",
            "--compare" => mode = "compare",
            "--inspect" => mode = "inspect",
            "--vram-ballast" => mode = "ballast",
            "--reload" => {
                mode = "reload";
                reload = next(&mut i).parse().unwrap_or_else(|_| usage());
            }
            "--device" => device_s = next(&mut i),
            "--threads" => threads = next(&mut i).parse().unwrap_or_else(|_| usage()),
            "--kernels" => kernels_s = next(&mut i),
            "--runs" => runs = next(&mut i).parse().unwrap_or_else(|_| usage()),
            "--repeat" => repeat = next(&mut i).parse().unwrap_or_else(|_| usage()),
            "--timings" => timings = true,
            "--fallback" => fallback = true,
            "--mem" => mem = true,
            "--words" => words = true,
            _ if a.starts_with("--") => usage(),
            _ => files.push(args[i].clone()),
        }
        i += 1;
    }
    let choice = device::parse_choice(&device_s).unwrap_or_else(|e| die(e));
    let kernels = voxasr::parse_kernels(&kernels_s).unwrap_or_else(|e| die(e));
    if mode == "ballast" {
        // Testing aid: hold `MiB` of resident VRAM for `seconds`, to load
        // the card the way a busy desktop does.
        let (Some(mib), Some(secs)) = (files.first().and_then(|v| v.parse::<u64>().ok()), files.get(1).and_then(|v| v.parse::<u64>().ok())) else { usage() };
        return vram_ballast(mib, secs);
    }
    if mode == "inspect" {
        if files.is_empty() {
            usage();
        }
        for f in &files {
            inspect(f);
        }
        return;
    }
    let rt = Runtime::new(RuntimeOptions { threads, kernels }).unwrap_or_else(|e| die(e));
    if list {
        list_devices(&rt);
        return;
    }
    match mode {
        "selftest" => return selftest_all(&rt, &choice, threads),
        "bench" => {
            let t: usize = std::env::var("VOXASR_BENCH_T").ok().and_then(|v| v.parse().ok()).unwrap_or(61);
            let reps: usize = std::env::var("VOXASR_BENCH_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
            let t0 = Instant::now();
            let r = match rt.select(&choice).unwrap_or_else(|e| die(e)) {
                Selected::Vulkan(d) => {
                    let ctx = voxasr::vk::DeviceCtx::open(voxasr::vk::Instance::new().unwrap_or_else(|e| die(e)), d.index).unwrap_or_else(|e| die(e));
                    let mut l = voxasr::vk::vk::VkLoader::new(&ctx).unwrap_or_else(|e| die(e));
                    let tw = selftest::build_weights(&mut l, false).unwrap_or_else(|e| die(e));
                    let mut o = voxasr::vk::vk::VkOps::new(&ctx, l.finish().unwrap_or_else(|e| die(e))).unwrap_or_else(|e| die(e));
                    selftest::bench(&mut o, &tw, t, reps)
                }
                Selected::Cpu => {
                    std::env::set_var("VOXASR_PROFILE", "1");
                    let mut l = voxasr::cpu::CpuLoader::new(rt.parallel());
                    let tw = selftest::build_weights(&mut l, false).unwrap_or_else(|e| die(e));
                    let mut o = voxasr::cpu::CpuOps::new(l.finish(), rt.kernels(), rt.parallel());
                    selftest::bench(&mut o, &tw, t, reps)
                }
            };
            r.unwrap_or_else(|e| die(e));
            eprintln!("bench-ops: T={} x{} in {:.1} ms", t, reps, ms(t0));
            return;
        }
        _ => {}
    }
    if kernels != KernelChoice::Auto && choice != Choice::Cpu && timings {
        eprintln!("voxasr: --kernels applies to the CPU backend");
    }
    if files.len() < 2 {
        usage();
    }
    let _ = MODEL_PATH.set(files[0].clone());
    match mode {
        "compare" => return compare(&rt, &files),
        "reload" => return reload_loop(&rt, &choice, reload, &files[0], &files[1]),
        _ => {}
    }
    let t0 = Instant::now();
    let mut model = rt.load(&files[0], &choice).unwrap_or_else(|e| die(e));
    let t_loaded = ms(t0);
    let mut session = model.session().unwrap_or_else(|e| die(e));
    if std::env::var("VOXASR_LOAD_TRACE").is_ok() {
        eprintln!("load: returned {:.1} ms, session {:.1} ms", t_loaded, ms(t0));
    }
    eprintln!("voxasr: device {}, {} CPU threads, model loaded in {:.0} ms", model.device, rt.threads(), ms(t0));
    if mem {
        report_mem("after load");
    }
    for f in &files[1..] {
        let pcm = read_wav(f);
        let name = f.rsplit('/').next().unwrap_or(f.as_str());
        if runs > 0 {
            let mut all: Vec<Transcript> = Vec::new();
            for r in 0..=runs {
                let t = transcribe(&rt, &mut model, &mut session, f, &pcm, fallback).unwrap_or_else(|e| die(format!("{}: {}", f, e)));
                if r > 0 {
                    all.push(t);
                }
            }
            if mem {
                report_mem(&format!("after {}", name));
            }
            all.sort_by(|a, b| a.timings.total_ms.total_cmp(&b.timings.total_ms));
            let med = &all[all.len() / 2];
            if timings {
                eprintln!("{}: median {:.2} ms (mel {:.2}, encode {:.2}, decode {:.2})", name, med.timings.total_ms, med.timings.mel_ms, med.timings.encode_ms, med.timings.decode_ms);
                eprint!("{}", session.take_profile());
            }
            println!("voxasr\t{}\tmedian_ms\t{:.2}\tmin_ms\t{:.2}\t{}", name, med.timings.total_ms, all[0].timings.total_ms, med.text);
            continue;
        }
        let mut best: Option<Transcript> = None;
        for _ in 0..repeat.max(1) {
            let t = transcribe(&rt, &mut model, &mut session, f, &pcm, fallback).unwrap_or_else(|e| die(format!("{}: {}", f, e)));
            if best.as_ref().map(|b| t.timings.total_ms < b.timings.total_ms).unwrap_or(true) {
                best = Some(t);
            }
        }
        if mem {
            report_mem(&format!("after {}", name));
        }
        if let Some(t) = best {
            if timings {
                eprintln!(
                    "{}: {:.2} s audio, total {:.1} ms (mel {:.1}, encode {:.1}, decode {:.1}), {} tokens",
                    f,
                    pcm.len() as f64 / 16000.0,
                    t.timings.total_ms,
                    t.timings.mel_ms,
                    t.timings.encode_ms,
                    t.timings.decode_ms,
                    t.tokens.len()
                );
                eprint!("{}", session.take_profile());
                if model.on_gpu() {
                    eprintln!("  last fence timeout {:.0} ms", session.last_fence_timeout_ns() as f64 / 1e6);
                }
            }
            if files.len() > 2 {
                println!("{}\t{}", f, t.text);
            } else {
                println!("{}", t.text);
            }
            if words {
                for w in &t.words {
                    println!("word\t{}\t{}\t{}", w.t0_ms, w.t1_ms, w.text);
                }
            }
        }
    }
}
