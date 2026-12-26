//! `voxasr-quantize`: standalone pure-Rust GGUF quantizer CLI.
//!
//! Converts any canonical F32 or F16 `voxasr` GGUF into `F16`, `Q8_0`, `Q6_K`,
//! or `Q4_K_M` GGUF files while preserving all metadata KV pairs, 32-byte
//! alignment, and stacked sibling adjacency for zero-copy `load::mat_from`.

#![forbid(unsafe_code)]

mod gguf_rw;
mod preset;
mod quant;

use std::fs::File;
use std::io::BufWriter;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use gguf_rw::{read_metadata, write_gguf, OutTensor};
use preset::{plan_tensors, PlannedTensor, Preset};
use quant::{cosine_similarity, dequantize_bytes, dtype_name, quantize_tensor};
use voxasr_core::gguf::{
    self, FileSource, Gguf, TensorSource, TYPE_F16, TYPE_F32, TYPE_Q4_K, TYPE_Q6_K, TYPE_Q8_0,
};

struct Config {
    input: String,
    output: String,
    preset: Preset,
    threads: usize,
    verify: bool,
    verbose: bool,
}

fn usage() -> ! {
    eprintln!("usage: voxasr-quantize [options] <input.gguf> <output.gguf>");
    eprintln!();
    eprintln!("Options:");
    eprintln!("  --preset f16|q8_0|q6_k|q4_k_m   Quantization preset (default: q4_k_m)");
    eprintln!("  --threads N                     Worker threads (default: available CPU cores)");
    eprintln!("  --verify                        Re-parse output GGUF and verify every tensor");
    eprintln!("  -v, --verbose                   Print per-tensor dtype and cosine similarity");
    eprintln!("  -h, --help                      Show this help");
    std::process::exit(2);
}

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("voxasr-quantize: {}", msg);
    std::process::exit(1);
}

fn parse_args() -> Config {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut preset = Preset::Q4KM;
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut verify = false;
    let mut verbose = false;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => usage(),
            "--verify" => verify = true,
            "-v" | "--verbose" => verbose = true,
            "--preset" => {
                i += 1;
                if i >= args.len() {
                    die("--preset requires an argument");
                }
                preset = Preset::parse(&args[i]).unwrap_or_else(|e| die(e));
            }
            "--threads" => {
                i += 1;
                if i >= args.len() {
                    die("--threads requires an argument");
                }
                threads = args[i]
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .unwrap_or_else(|| die("invalid --threads value"));
            }
            s if s.starts_with("--preset=") => {
                preset = Preset::parse(&s["--preset=".len()..]).unwrap_or_else(|e| die(e));
            }
            s if s.starts_with("--threads=") => {
                threads = s["--threads=".len()..]
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .unwrap_or_else(|| die("invalid --threads value"));
            }
            s if s.starts_with('-') => die(format!("unknown option {}", s)),
            _ => positional.push(args[i].clone()),
        }
        i += 1;
    }

    if positional.len() != 2 {
        usage();
    }

    Config {
        input: positional[0].clone(),
        output: positional[1].clone(),
        preset,
        threads,
        verify,
        verbose,
    }
}

struct TensorResult {
    out: OutTensor,
    in_dtype: u32,
    cosine: Option<f64>,
}

fn quantize_all(
    g: &Gguf,
    src: &dyn TensorSource,
    plan: &[PlannedTensor],
    threads: usize,
) -> Result<Vec<TensorResult>, String> {
    let n = plan.len();
    let results: Vec<Mutex<Option<Result<TensorResult, String>>>> =
        (0..n).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let workers = threads.min(n.max(1));

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= n {
                    break;
                }
                let p = plan[idx];
                let t = &g.tensors[p.input_index];
                let res = (|| -> Result<TensorResult, String> {
                    let (data, cosine) = if t.dtype == p.target_dtype {
                        // Exact passthrough when dtype is unchanged.
                        (g.tensor_vec(src, p.input_index)?, None)
                    } else {
                        let vals = gguf::to_f32(g, src, p.input_index)?;
                        let qbytes = quantize_tensor(&vals, p.target_dtype)?;
                        let deq = dequantize_bytes(&qbytes, p.target_dtype, vals.len())?;
                        let cos = cosine_similarity(&vals, &deq);
                        (qbytes, Some(cos))
                    };
                    Ok(TensorResult {
                        out: OutTensor {
                            name: t.name.clone(),
                            dims: t.dims.clone(),
                            dtype: p.target_dtype,
                            data,
                        },
                        in_dtype: t.dtype,
                        cosine,
                    })
                })();
                *results[idx].lock().unwrap() = Some(res);
            });
        }
    });

    let mut out = Vec::with_capacity(n);
    for slot in results {
        let res = slot
            .into_inner()
            .unwrap()
            .ok_or_else(|| String::from("missing worker result"))?;
        out.push(res?);
    }
    Ok(out)
}

fn verify_output_file(
    in_g: &Gguf,
    in_src: &dyn TensorSource,
    out_path: &str,
    threads: usize,
) -> Result<(usize, f64, f64, String), String> {
    let out_src = FileSource::open(out_path)?;
    let out_g = gguf::read_header(&out_src)?;
    if out_g.tensors.len() != in_g.tensors.len() {
        return Err(format!(
            "tensor count mismatch: input {}, output {}",
            in_g.tensors.len(),
            out_g.tensors.len()
        ));
    }

    type VerifyItem = Result<(String, bool, f64), String>;
    let n = out_g.tensors.len();
    let slots: Vec<Mutex<Option<VerifyItem>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let workers = threads.min(n.max(1));

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let oi = next.fetch_add(1, Ordering::Relaxed);
                if oi >= n {
                    break;
                }
                let ot = &out_g.tensors[oi];
                let res = (|| -> Result<(String, bool, f64), String> {
                    let ii = in_g.find(&ot.name)?;
                    let it = &in_g.tensors[ii];
                    if it.dims != ot.dims {
                        return Err(format!(
                            "tensor {} dims mismatch: {:?} vs {:?}",
                            ot.name, it.dims, ot.dims
                        ));
                    }
                    let orig = gguf::to_f32(in_g, in_src, ii)?;
                    let deq = gguf::to_f32(&out_g, &out_src, oi)?;
                    let cos = cosine_similarity(&orig, &deq);
                    Ok((ot.name.clone(), it.dtype != ot.dtype, cos))
                })();
                *slots[oi].lock().unwrap() = Some(res);
            });
        }
    });

    let mut q_count = 0usize;
    let mut cos_sum = 0.0f64;
    let mut worst_cos = 2.0f64;
    let mut worst_name = String::new();
    for slot in slots {
        let (name, quantized, cos) = slot
            .into_inner()
            .unwrap()
            .ok_or_else(|| String::from("missing verify result"))??;
        if quantized {
            q_count += 1;
            cos_sum += cos;
            if cos < worst_cos {
                worst_cos = cos;
                worst_name = name;
            }
        }
    }
    let mean = if q_count > 0 { cos_sum / q_count as f64 } else { 1.0 };
    if q_count == 0 {
        worst_cos = 1.0;
    }
    Ok((q_count, mean, worst_cos, worst_name))
}

fn fmt_mib(bytes: u64) -> String {
    format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
}

fn run(cfg: &Config) -> Result<(), String> {
    let t0 = Instant::now();
    let src = FileSource::open(&cfg.input)?;
    let g = gguf::read_header(&src)?;
    let kvs = read_metadata(&src, g.data_start)?;
    let arch = g.get_str("general.architecture").unwrap_or("unknown");

    let plan = plan_tensors(cfg.preset, arch, &g.tensors);
    let results = quantize_all(&g, &src, &plan, cfg.threads)?;

    if cfg.verbose {
        for r in &results {
            let cos_str = match r.cosine {
                Some(c) => format!("{:.6}", c),
                None => String::from("exact"),
            };
            println!(
                "  {:<52} {:>4} -> {:<4}  {:>10} B  cos={}",
                r.out.name,
                dtype_name(r.in_dtype),
                dtype_name(r.out.dtype),
                r.out.data.len(),
                cos_str
            );
        }
    }

    // Per-dtype stats and cosine summary.
    let dtypes = [TYPE_F32, TYPE_F16, TYPE_Q8_0, TYPE_Q6_K, TYPE_Q4_K];
    let mut counts = [0usize; 5];
    let mut bytes = [0u64; 5];
    let mut q_count = 0usize;
    let mut cos_sum = 0.0f64;
    let mut worst_cos = 2.0f64;
    let mut worst_name = String::new();

    for r in &results {
        if let Some(pos) = dtypes.iter().position(|&d| d == r.out.dtype) {
            counts[pos] += 1;
            bytes[pos] += r.out.data.len() as u64;
        }
        if let Some(cos) = r.cosine {
            q_count += 1;
            cos_sum += cos;
            if cos < worst_cos {
                worst_cos = cos;
                worst_name = r.out.name.clone();
            }
        }
    }

    let out_tensors: Vec<OutTensor> = results.into_iter().map(|r| r.out).collect();
    let file = File::create(&cfg.output)
        .map_err(|e| format!("cannot create {}: {}", cfg.output, e))?;
    let mut writer = BufWriter::with_capacity(4 << 20, file);
    let out_bytes = write_gguf(&mut writer, &kvs, &out_tensors)?;
    std::io::Write::flush(&mut writer).map_err(|e| format!("flush error: {}", e))?;
    drop(writer);

    let in_bytes = src.len();
    let ratio = if out_bytes > 0 {
        in_bytes as f64 / out_bytes as f64
    } else {
        0.0
    };

    println!(
        "voxasr-quantize: {} -> {} (arch={}, preset={}, {:.2}s)",
        cfg.input,
        cfg.output,
        arch,
        cfg.preset.name(),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  size: {} -> {} ({:.2}x compression)",
        fmt_mib(in_bytes),
        fmt_mib(out_bytes),
        ratio
    );
    println!("  tensors by dtype:");
    for (i, &dt) in dtypes.iter().enumerate() {
        if counts[i] > 0 {
            println!(
                "    {:<4}: {:>4} tensors, {:>10} ({} B)",
                dtype_name(dt),
                counts[i],
                fmt_mib(bytes[i]),
                bytes[i]
            );
        }
    }
    if q_count > 0 {
        println!(
            "  quantized accuracy ({} tensors): mean cos={:.6}, worst cos={:.6} ({})",
            q_count,
            cos_sum / q_count as f64,
            worst_cos,
            worst_name
        );
    }

    if cfg.verify {
        let vt0 = Instant::now();
        let (vq, vmean, vworst, vname) = verify_output_file(&g, &src, &cfg.output, cfg.threads)?;
        println!(
            "  verified ({} quantized tensors, {:.2}s): mean cos={:.6}, worst cos={:.6}{}",
            vq,
            vt0.elapsed().as_secs_f64(),
            vmean,
            vworst,
            if vname.is_empty() {
                String::new()
            } else {
                format!(" ({})", vname)
            }
        );
    }

    Ok(())
}

fn main() {
    let cfg = parse_args();
    if let Err(e) = run(&cfg) {
        die(e);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf_rw::{parse_metadata, MetaKv, MetaValue};
    use voxasr_core::gguf::{MemSource, TensorInfo};
    use voxasr_core::kquant::{dequant_q4k, dequant_q6k, Q4K_BLOCK, Q6K_BLOCK, QK_K};

    fn make_weights(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        let mut next_u = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32) / ((1u64 << 24) as f32)
        };
        // Approximate zero-mean Gaussian-like weights (sum of 4 uniforms - 2) * 0.08
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let g = (next_u() + next_u() + next_u() + next_u() - 2.0) * 0.08;
            out.push(g);
        }
        out
    }

    #[test]
    fn quantize_q8_0_roundtrip_and_cosine() {
        let w = make_weights(4096, 101);
        let q = quant::quantize_q8_0(&w);
        assert_eq!(q.len(), (4096 / 32) * quant::Q8_0_BLOCK);

        // Build a minimal GGUF and verify through `voxasr_core::gguf::to_f32`.
        let mut buf = Vec::new();
        write_gguf(
            &mut buf,
            &[],
            &[OutTensor {
                name: String::from("w"),
                dims: vec![256, 16],
                dtype: TYPE_Q8_0,
                data: q,
            }],
        )
        .unwrap();
        let g = gguf::parse(&buf).unwrap();
        let src = MemSource(buf);
        let deq = gguf::to_f32(&g, &src, 0).unwrap();
        let cos = cosine_similarity(&w, &deq);
        assert!(cos > 0.9999, "Q8_0 cosine too low: {}", cos);
    }

    #[test]
    fn quantize_q6_k_roundtrip_and_cosine() {
        let w = make_weights(8192, 202);
        let q = quant::quantize_q6_k(&w);
        assert_eq!(q.len(), (8192 / QK_K) * Q6K_BLOCK);

        let mut deq_direct = vec![0.0f32; w.len()];
        for (i, blk) in q.as_chunks::<Q6K_BLOCK>().0.iter().enumerate() {
            dequant_q6k(blk, &mut deq_direct[i * QK_K..(i + 1) * QK_K]);
        }

        let mut buf = Vec::new();
        write_gguf(
            &mut buf,
            &[],
            &[OutTensor {
                name: String::from("w"),
                dims: vec![512, 16],
                dtype: TYPE_Q6_K,
                data: q,
            }],
        )
        .unwrap();
        let g = gguf::parse(&buf).unwrap();
        let src = MemSource(buf);
        let deq_gguf = gguf::to_f32(&g, &src, 0).unwrap();
        assert_eq!(deq_direct, deq_gguf);

        let cos = cosine_similarity(&w, &deq_direct);
        assert!(cos > 0.999, "Q6_K cosine too low: {}", cos);
    }

    #[test]
    fn quantize_q4_k_roundtrip_and_cosine() {
        let w = make_weights(8192, 303);
        let q = quant::quantize_q4_k(&w);
        assert_eq!(q.len(), (8192 / QK_K) * Q4K_BLOCK);

        let mut deq_direct = vec![0.0f32; w.len()];
        for (i, blk) in q.as_chunks::<Q4K_BLOCK>().0.iter().enumerate() {
            dequant_q4k(blk, &mut deq_direct[i * QK_K..(i + 1) * QK_K]);
        }

        let mut buf = Vec::new();
        write_gguf(
            &mut buf,
            &[],
            &[OutTensor {
                name: String::from("w"),
                dims: vec![512, 16],
                dtype: TYPE_Q4_K,
                data: q,
            }],
        )
        .unwrap();
        let g = gguf::parse(&buf).unwrap();
        let src = MemSource(buf);
        let deq_gguf = gguf::to_f32(&g, &src, 0).unwrap();
        assert_eq!(deq_direct, deq_gguf);

        let cos = cosine_similarity(&w, &deq_direct);
        assert!(cos > 0.995, "Q4_K cosine too low: {}", cos);
    }

    #[test]
    fn quantize_edge_cases_zeros_and_all_positive() {
        let zeros = vec![0.0f32; 512];
        for dt in [TYPE_F16, TYPE_Q8_0, TYPE_Q4_K, TYPE_Q6_K] {
            let q = quantize_tensor(&zeros, dt).unwrap();
            let d = dequantize_bytes(&q, dt, zeros.len()).unwrap();
            assert!(d.iter().all(|&v| v == 0.0), "dtype {} did not preserve zeros", dt);
        }

        let pos: Vec<f32> = (0..512).map(|i| 0.5 + (i as f32) * 0.002).collect();
        for (dt, min_cos) in [
            (TYPE_Q8_0, 0.9999),
            (TYPE_Q6_K, 0.999),
            (TYPE_Q4_K, 0.995),
        ] {
            let q = quantize_tensor(&pos, dt).unwrap();
            let d = dequantize_bytes(&q, dt, pos.len()).unwrap();
            let cos = cosine_similarity(&pos, &d);
            assert!(cos > min_cos, "dtype {} positive cos={}", dt, cos);
        }
    }

    #[test]
    fn gguf_v3_header_and_metadata_roundtrip() {
        let kvs = vec![
            MetaKv { key: String::from("general.architecture"), value: MetaValue::Str(String::from("parakeet")) },
            MetaKv { key: String::from("k.u8"), value: MetaValue::U8(7) },
            MetaKv { key: String::from("k.i8"), value: MetaValue::I8(-5) },
            MetaKv { key: String::from("k.u16"), value: MetaValue::U16(1024) },
            MetaKv { key: String::from("k.i16"), value: MetaValue::I16(-2048) },
            MetaKv { key: String::from("k.u32"), value: MetaValue::U32(42) },
            MetaKv { key: String::from("k.i32"), value: MetaValue::I32(-99) },
            MetaKv { key: String::from("k.f32"), value: MetaValue::F32(1.5) },
            MetaKv { key: String::from("k.bool"), value: MetaValue::Bool(true) },
            MetaKv { key: String::from("k.u64"), value: MetaValue::U64(1u64 << 40) },
            MetaKv { key: String::from("k.i64"), value: MetaValue::I64(-(1i64 << 40)) },
            MetaKv { key: String::from("k.f64"), value: MetaValue::F64(std::f64::consts::PI) },
            MetaKv {
                key: String::from("k.str_arr"),
                value: MetaValue::Arr {
                    elem_type: 8,
                    items: vec![
                        MetaValue::Str(String::from("hello")),
                        MetaValue::Str(String::from("world")),
                    ],
                },
            },
            MetaKv {
                key: String::from("k.nested_arr"),
                value: MetaValue::Arr {
                    elem_type: 9,
                    items: vec![
                        MetaValue::Arr {
                            elem_type: 4,
                            items: vec![MetaValue::U32(1), MetaValue::U32(2)],
                        },
                        MetaValue::Arr {
                            elem_type: 4,
                            items: vec![MetaValue::U32(3)],
                        },
                    ],
                },
            },
        ];

        let t0 = make_weights(256, 11);
        let t1 = make_weights(512, 22);
        let mut buf = Vec::new();
        let written = write_gguf(
            &mut buf,
            &kvs,
            &[
                OutTensor {
                    name: String::from("bias"),
                    dims: vec![256],
                    dtype: TYPE_F32,
                    data: quant::quantize_f32(&t0),
                },
                OutTensor {
                    name: String::from("mat"),
                    dims: vec![256, 2],
                    dtype: TYPE_Q4_K,
                    data: quant::quantize_q4_k(&t1),
                },
            ],
        )
        .unwrap();
        assert_eq!(written as usize, buf.len());

        // Exact metadata round-trip.
        let kvs_back = parse_metadata(&buf).unwrap();
        assert_eq!(kvs, kvs_back);

        // Parse with `voxasr-core::gguf::parse`.
        let g = gguf::parse(&buf).unwrap();
        assert_eq!(g.data_start % 32, 0);
        assert_eq!(g.get_str("general.architecture").unwrap(), "parakeet");
        assert_eq!(g.get_u64("k.u32").unwrap(), 42);
        assert_eq!(g.get_i64("k.i32").unwrap(), -99);
        assert!(g.get_bool("k.bool").unwrap());
        assert_eq!(g.get_strings("k.str_arr").unwrap(), vec!["hello", "world"]);
        assert_eq!(g.tensors.len(), 2);
        assert_eq!(g.tensors[0].start % 32, 0);
        assert_eq!(g.tensors[1].start % 32, 0);

        let src = MemSource(buf);
        assert_eq!(gguf::to_f32(&g, &src, 0).unwrap(), t0);
        let t1_back = gguf::to_f32(&g, &src, 1).unwrap();
        assert!(cosine_similarity(&t1, &t1_back) > 0.995);
    }

    #[test]
    fn preset_q4km_rules_and_qkv_adjacency() {
        let mk = |name: &str, dims: Vec<u64>| TensorInfo {
            name: String::from(name),
            dims,
            dtype: TYPE_F32,
            start: 0,
            nbytes: 0,
        };
        let tensors = vec![
            mk("enc.blocks.0.norm_attn.weight", vec![512]),
            mk("enc.blocks.0.attn.linear_q.weight", vec![512, 512]),
            mk("enc.blocks.0.attn.linear_q.bias", vec![512]),
            mk("enc.blocks.0.attn.linear_k.weight", vec![512, 512]),
            mk("enc.blocks.0.attn.linear_v.weight", vec![512, 512]),
            mk("enc.blocks.0.attn.pos_bias_u", vec![64, 8]),
            mk("enc.blocks.0.conv.pointwise1.weight", vec![1, 512, 1024]),
            mk("enc.blocks.0.conv.depthwise.weight", vec![9, 1, 512]),
            mk("enc.blocks.0.ff1.linear1.weight", vec![512, 2048]),
            mk("enc.blocks.0.ff1.linear2.weight", vec![2048, 512]),
            mk("enc.blocks.1.ff1.linear2.weight", vec![2048, 512]),
            mk("enc.blocks.1.attn.linear_q.weight", vec![512, 512]),
            mk("enc.blocks.1.attn.linear_k.weight", vec![512, 512]),
            mk("enc.blocks.1.attn.linear_v.weight", vec![512, 512]),
            mk("vad.conv0.weight", vec![512, 256]),
            mk("dec.embed.weight", vec![512, 1024]),
        ];

        let plan = plan_tensors(Preset::Q4KM, "parakeet", &tensors);
        let by_name = |name: &str| {
            let p = plan.iter().find(|p| tensors[p.input_index].name == name).unwrap();
            p.target_dtype
        };
        let pos_of = |name: &str| {
            plan.iter().position(|p| tensors[p.input_index].name == name).unwrap()
        };

        // 1D norm & bias stay F32.
        assert_eq!(by_name("enc.blocks.0.norm_attn.weight"), TYPE_F32);
        assert_eq!(by_name("enc.blocks.0.attn.linear_q.bias"), TYPE_F32);
        // Sensitive heads stay F32.
        assert_eq!(by_name("enc.blocks.0.attn.pos_bias_u"), TYPE_F32);
        assert_eq!(by_name("vad.conv0.weight"), TYPE_F32);
        // Depthwise conv stays F16; pointwise [1, 512, 1024] quantizes to Q4_K.
        assert_eq!(by_name("enc.blocks.0.conv.depthwise.weight"), TYPE_F16);
        assert_eq!(by_name("enc.blocks.0.conv.pointwise1.weight"), TYPE_Q4_K);
        // Embeddings -> Q6_K.
        assert_eq!(by_name("dec.embed.weight"), TYPE_Q6_K);
        // ff_down: layer 0 -> Q6_K, layer 1 -> Q4_K.
        assert_eq!(by_name("enc.blocks.0.ff1.linear2.weight"), TYPE_Q6_K);
        assert_eq!(by_name("enc.blocks.1.ff1.linear2.weight"), TYPE_Q4_K);
        // QKV siblings on layer 0: unified to Q6_K AND placed adjacent despite bias in between!
        assert_eq!(by_name("enc.blocks.0.attn.linear_q.weight"), TYPE_Q6_K);
        assert_eq!(by_name("enc.blocks.0.attn.linear_k.weight"), TYPE_Q6_K);
        assert_eq!(by_name("enc.blocks.0.attn.linear_v.weight"), TYPE_Q6_K);
        let q0 = pos_of("enc.blocks.0.attn.linear_q.weight");
        assert_eq!(pos_of("enc.blocks.0.attn.linear_k.weight"), q0 + 1);
        assert_eq!(pos_of("enc.blocks.0.attn.linear_v.weight"), q0 + 2);
        // QKV siblings on layer 1: all Q4_K and adjacent.
        assert_eq!(by_name("enc.blocks.1.attn.linear_q.weight"), TYPE_Q4_K);
        assert_eq!(by_name("enc.blocks.1.attn.linear_k.weight"), TYPE_Q4_K);
        assert_eq!(by_name("enc.blocks.1.attn.linear_v.weight"), TYPE_Q4_K);
        let q1 = pos_of("enc.blocks.1.attn.linear_q.weight");
        assert_eq!(pos_of("enc.blocks.1.attn.linear_k.weight"), q1 + 1);
        assert_eq!(pos_of("enc.blocks.1.attn.linear_v.weight"), q1 + 2);
    }

    #[test]
    fn end_to_end_qkv_zero_copy_adjacency_in_gguf() {
        let mut in_buf = Vec::new();
        let kvs = vec![MetaKv {
            key: String::from("general.architecture"),
            value: MetaValue::Str(String::from("parakeet")),
        }];
        let q_w = make_weights(256 * 32, 1);
        let bias = make_weights(32, 2);
        let k_w = make_weights(256 * 32, 3);
        let v_w = make_weights(256 * 32, 4);
        write_gguf(
            &mut in_buf,
            &kvs,
            &[
                OutTensor {
                    name: String::from("enc.blocks.1.attn.linear_q.weight"),
                    dims: vec![256, 32],
                    dtype: TYPE_F32,
                    data: quant::quantize_f32(&q_w),
                },
                OutTensor {
                    name: String::from("enc.blocks.1.attn.linear_q.bias"),
                    dims: vec![32],
                    dtype: TYPE_F32,
                    data: quant::quantize_f32(&bias),
                },
                OutTensor {
                    name: String::from("enc.blocks.1.attn.linear_k.weight"),
                    dims: vec![256, 32],
                    dtype: TYPE_F32,
                    data: quant::quantize_f32(&k_w),
                },
                OutTensor {
                    name: String::from("enc.blocks.1.attn.linear_v.weight"),
                    dims: vec![256, 32],
                    dtype: TYPE_F32,
                    data: quant::quantize_f32(&v_w),
                },
            ],
        )
        .unwrap();

        let in_g = gguf::parse(&in_buf).unwrap();
        let in_src = MemSource(in_buf);
        let plan = plan_tensors(Preset::Q4KM, "parakeet", &in_g.tensors);
        let results = quantize_all(&in_g, &in_src, &plan, 2).unwrap();
        let out_tensors: Vec<OutTensor> = results.into_iter().map(|r| r.out).collect();

        let mut out_buf = Vec::new();
        write_gguf(&mut out_buf, &kvs, &out_tensors).unwrap();

        let out_g = gguf::parse(&out_buf).unwrap();
        let qi = out_g.find("enc.blocks.1.attn.linear_q.weight").unwrap();
        let ki = out_g.find("enc.blocks.1.attn.linear_k.weight").unwrap();
        let vi = out_g.find("enc.blocks.1.attn.linear_v.weight").unwrap();
        assert_eq!(out_g.tensors[qi].dtype, TYPE_Q4_K);
        assert_eq!(out_g.tensors[ki].dtype, TYPE_Q4_K);
        assert_eq!(out_g.tensors[vi].dtype, TYPE_Q4_K);
        // Zero-copy adjacency check matching `voxasr_core::load::mat_from`.
        assert_eq!(out_g.tensors[qi].start + out_g.tensors[qi].nbytes, out_g.tensors[ki].start);
        assert_eq!(out_g.tensors[ki].start + out_g.tensors[ki].nbytes, out_g.tensors[vi].start);
    }

    #[test]
    fn preset_arch_sensitive_heads_and_fallbacks() {
        let mk = |name: &str, dims: Vec<u64>| TensorInfo {
            name: String::from(name),
            dims,
            dtype: TYPE_F32,
            start: 0,
            nbytes: 0,
        };
        let ecapa = [
            mk("fc.weight", vec![512, 192]),
            mk("blk.0.conv.weight", vec![5, 512, 512]),
            mk("proj.weight", vec![192, 512]), // 192 % 256 != 0, 192 % 32 == 0 -> Q8_0
            mk("odd.weight", vec![100, 64]),   // 100 % 32 != 0 -> F16
        ];
        let plan_e = plan_tensors(Preset::Q4KM, "ecapa_tdnn", &ecapa);
        assert_eq!(plan_e[0].target_dtype, TYPE_F32);
        assert_eq!(plan_e[1].target_dtype, TYPE_F16);
        assert_eq!(plan_e[2].target_dtype, TYPE_Q8_0);
        assert_eq!(plan_e[3].target_dtype, TYPE_F16);

        let xlmr = [
            mk("head.weight", vec![768, 8]),
            mk("enc.layers.0.fc1.weight", vec![768, 3072]),
        ];
        let plan_x = plan_tensors(Preset::Q4KM, "xlmr_punct", &xlmr);
        assert_eq!(plan_x[0].target_dtype, TYPE_F32);
        assert_eq!(plan_x[1].target_dtype, TYPE_Q4_K);
    }
}
