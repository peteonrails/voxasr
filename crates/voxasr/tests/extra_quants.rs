//! End-to-end tests for extra ggml quantization types (`BF16`, `Q4_0`, `Q4_1`,
//! `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`) on every available CPU kernel set
//! (`avx512`, `avx2`, `portable`, ...) and on Vulkan (`vulkan:0` when present).

use std::sync::Arc;
use voxasr::{available_kernels, Runtime};
use voxasr_core::cpu::{CpuCacheReplay, CpuLoader, CpuOps};
use voxasr_core::gguf::{
    self, parse, to_f32, MemSource, TensorSource, TYPE_BF16, TYPE_Q2_K, TYPE_Q3_K, TYPE_Q4_0, TYPE_Q4_1, TYPE_Q5_0, TYPE_Q5_1,
};
use voxasr_core::kernels::f32_to_f16;
use voxasr_core::load::mat;
use voxasr_core::ops::{Act, DType, Ops};
use voxasr_core::par::Serial;
use voxasr_core::selftest::rel_err;
use voxasr_vk::ctx::{DeviceCtx, Instance};
use voxasr_vk::vk::{VkLoader, VkOps};

fn build_gguf(tensors: &[(&str, &[u64], u32, &[u8])]) -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(b"GGUF");
    f.extend_from_slice(&3u32.to_le_bytes());
    f.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    f.extend_from_slice(&0u64.to_le_bytes());
    let mut off = 0u64;
    for (name, dims, dtype, data) in tensors {
        let nb = name.as_bytes();
        f.extend_from_slice(&(nb.len() as u64).to_le_bytes());
        f.extend_from_slice(nb);
        f.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in *dims {
            f.extend_from_slice(&d.to_le_bytes());
        }
        f.extend_from_slice(&dtype.to_le_bytes());
        f.extend_from_slice(&off.to_le_bytes());
        let padded = (data.len() as u64 + 31) / 32 * 32;
        off += padded;
    }
    while f.len() % 32 != 0 {
        f.push(0);
    }
    for (_, _, _, data) in tensors {
        f.extend_from_slice(data);
        while f.len() % 32 != 0 {
            f.push(0);
        }
    }
    f
}

fn make_quant_bytes(dtype: u32, n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    let mut next = || -> u32 {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        s >> 8
    };
    let mut bytes = Vec::new();
    match dtype {
        TYPE_BF16 => {
            for _ in 0..n {
                let v = ((next() % 2001) as f32 - 1000.0) * 1e-3;
                let bf = (v.to_bits() >> 16) as u16;
                bytes.extend_from_slice(&bf.to_le_bytes());
            }
        }
        TYPE_Q4_0 => {
            for _ in 0..n / 32 {
                let d = ((next() % 200) as f32 - 100.0) * 5e-4;
                bytes.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                for _ in 0..16 {
                    bytes.push((next() & 0xff) as u8);
                }
            }
        }
        TYPE_Q4_1 => {
            for _ in 0..n / 32 {
                let d = (next() % 100) as f32 * 5e-4 + 1e-4;
                let m = ((next() % 200) as f32 - 100.0) * 1e-3;
                bytes.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                bytes.extend_from_slice(&f32_to_f16(m).to_le_bytes());
                for _ in 0..16 {
                    bytes.push((next() & 0xff) as u8);
                }
            }
        }
        TYPE_Q5_0 => {
            for _ in 0..n / 32 {
                let d = ((next() % 200) as f32 - 100.0) * 2.5e-4;
                bytes.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                for _ in 0..20 {
                    bytes.push((next() & 0xff) as u8);
                }
            }
        }
        TYPE_Q5_1 => {
            for _ in 0..n / 32 {
                let d = (next() % 100) as f32 * 2.5e-4 + 1e-4;
                let m = ((next() % 200) as f32 - 100.0) * 1e-3;
                bytes.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                bytes.extend_from_slice(&f32_to_f16(m).to_le_bytes());
                for _ in 0..20 {
                    bytes.push((next() & 0xff) as u8);
                }
            }
        }
        TYPE_Q2_K => {
            for _ in 0..n / 256 {
                for _ in 0..80 {
                    bytes.push((next() & 0xff) as u8);
                }
                let d = (next() % 100) as f32 * 1e-4 + 1e-4;
                let dm = (next() % 100) as f32 * 1e-4;
                bytes.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                bytes.extend_from_slice(&f32_to_f16(dm).to_le_bytes());
            }
        }
        TYPE_Q3_K => {
            for _ in 0..n / 256 {
                for _ in 0..108 {
                    bytes.push((next() & 0xff) as u8);
                }
                let d = (next() % 100) as f32 * 5e-5 + 5e-5;
                bytes.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            }
        }
        _ => unreachable!(),
    }
    bytes
}

fn ref_matmul(x: &[f32], w: &[f32], m: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * rows];
    for r in 0..m {
        for o in 0..rows {
            let mut sum = 0.0f64;
            for c in 0..cols {
                sum += x[r * cols + c] as f64 * w[o * cols + c] as f64;
            }
            out[r * rows + o] = sum as f32;
        }
    }
    out
}

const CASES: &[(u32, &str, DType, f32)] = &[
    (TYPE_BF16, "BF16", DType::F16, 1e-3),
    (TYPE_Q4_0, "Q4_0", DType::Q8_0, 1.5e-2),
    (TYPE_Q4_1, "Q4_1", DType::Q8_0, 2e-2),
    (TYPE_Q5_0, "Q5_0", DType::Q8_0, 1.5e-2),
    (TYPE_Q5_1, "Q5_1", DType::Q8_0, 2e-2),
    (TYPE_Q2_K, "Q2_K", DType::Q8_0, 2e-2),
    (TYPE_Q3_K, "Q3_K", DType::Q8_0, 2e-2),
];

#[test]
fn extra_quants_cpu_all_kernel_sets_and_inspect() {
    let (rows, cols) = (96usize, 512usize);
    let mut tensor_blobs: Vec<Vec<u8>> = Vec::new();
    for (i, &(dtype, _, _, _)) in CASES.iter().enumerate() {
        tensor_blobs.push(make_quant_bytes(dtype, rows * cols, 0x7700 + i as u32 * 131));
    }
    let dims = [cols as u64, rows as u64];
    let entries: Vec<(&str, &[u64], u32, &[u8])> = CASES
        .iter()
        .zip(&tensor_blobs)
        .map(|(&(_, name, _, _), blob)| (name, &dims[..], gguf_type_for_name(name), blob.as_slice()))
        .collect();
    let raw = build_gguf(&entries);

    // Verify Runtime::inspect reports human-readable type names for all 7 types.
    let tmp = std::env::temp_dir().join(format!("voxasr-extra-quants-{}.gguf", std::process::id()));
    std::fs::write(&tmp, &raw).unwrap();
    let info = Runtime::inspect(tmp.to_str().unwrap()).unwrap();
    let _ = std::fs::remove_file(&tmp);
    for &(_, name, _, _) in CASES {
        assert!(
            info.dtype_bytes.iter().any(|(n, b)| n == name && *b > 0),
            "inspect missing type {}: {:?}",
            name,
            info.dtype_bytes
        );
    }

    let g = parse(&raw).unwrap();
    let src = MemSource(raw);
    let par: Arc<dyn voxasr_core::par::Parallel> = Arc::new(Serial);

    // Test every CPU kernel set available on this machine (avx512, avx2, portable, ...).
    let mut loader = CpuLoader::new(par.clone());
    let mut weights = Vec::new();
    let mut refs = Vec::new();
    for (idx, &(_, name, want_dt, _)) in CASES.iter().enumerate() {
        let w = mat(&g, &src, &mut loader, name, &dims, rows, cols).unwrap();
        assert_eq!(w.dtype, want_dt, "{}: expected {:?}, got {:?}", name, want_dt, w.dtype);
        weights.push(w);
        refs.push(to_f32(&g, &src, idx).unwrap());
    }
    let cpu_weights = loader.finish();

    for m in [1usize, 5, 17, 64] {
        let x: Vec<f32> = (0..m * cols).map(|i| ((i * 29 % 97) as f32 - 48.0) * 0.02).collect();
        for ks in available_kernels() {
            let mut ops = CpuOps::new(cpu_weights.clone(), ks, par.clone());
            let a = ops.arena_create();
            let xb = ops.buffer(a, x.len()).unwrap();
            let ob = ops.buffer(a, m * rows).unwrap();
            ops.write(xb, &x).unwrap();
            for (idx, &(_, name, _, tol)) in CASES.iter().enumerate() {
                ops.matmul(xb, &weights[idx], None, ob, m, Act::None, 0.0);
                let mut got = vec![0.0f32; m * rows];
                ops.read(ob, &mut got).unwrap();
                let want = ref_matmul(&x, &refs[idx], m, rows, cols);
                let err = rel_err(&want, &got);
                assert!(err < tol, "kernel={} type={} m={}: rel_err={} >= {}", ks.name, name, m, err, tol);
            }
            ops.arena_free(a);
        }
    }
}

#[test]
fn extra_quants_vulkan_matmul() {
    let Ok(inst) = Instance::new() else {
        return;
    };
    if inst.devices().is_empty() {
        return;
    }
    let ctx = DeviceCtx::open(inst, 0).expect("open vulkan:0");
    let (rows, cols) = (96usize, 512usize);
    let mut tensor_blobs: Vec<Vec<u8>> = Vec::new();
    for (i, &(dtype, _, _, _)) in CASES.iter().enumerate() {
        tensor_blobs.push(make_quant_bytes(dtype, rows * cols, 0x9900 + i as u32 * 137));
    }
    let dims = [cols as u64, rows as u64];
    let entries: Vec<(&str, &[u64], u32, &[u8])> = CASES
        .iter()
        .zip(&tensor_blobs)
        .map(|(&(_, name, _, _), blob)| (name, &dims[..], gguf_type_for_name(name), blob.as_slice()))
        .collect();
    let raw = build_gguf(&entries);
    let g = parse(&raw).unwrap();
    let src = MemSource(raw);

    let mut loader = VkLoader::new(&ctx).expect("VkLoader::new");
    let mut weights = Vec::new();
    let mut refs = Vec::new();
    for (idx, &(_, name, want_dt, _)) in CASES.iter().enumerate() {
        let w = mat(&g, &src, &mut loader, name, &dims, rows, cols).unwrap();
        assert_eq!(w.dtype, want_dt, "vk {}: expected {:?}, got {:?}", name, want_dt, w.dtype);
        weights.push(w);
        refs.push(to_f32(&g, &src, idx).unwrap());
    }
    let vk_weights = loader.finish().expect("VkLoader::finish");
    let mut ops = VkOps::new(&ctx, vk_weights).expect("VkOps::new");

    for m in [1usize, 5, 17, 64] {
        let x: Vec<f32> = (0..m * cols).map(|i| ((i * 31 % 97) as f32 - 48.0) * 0.02).collect();
        let a = ops.arena_create();
        let xb = ops.buffer(a, x.len()).unwrap();
        let ob = ops.buffer(a, m * rows).unwrap();
        ops.write(xb, &x).unwrap();
        for (idx, &(_, name, _, tol)) in CASES.iter().enumerate() {
            ops.matmul(xb, &weights[idx], None, ob, m, Act::None, 0.0);
            let mut got = vec![0.0f32; m * rows];
            ops.read(ob, &mut got).unwrap();
            let want = ref_matmul(&x, &refs[idx], m, rows, cols);
            let err = rel_err(&want, &got);
            assert!(err < tol, "vulkan:0 type={} m={}: rel_err={} >= {}", name, m, err, tol);
        }
        ops.arena_free(a);
    }
}

fn gguf_type_for_name(name: &str) -> u32 {
    match name {
        "BF16" => gguf::TYPE_BF16,
        "Q4_0" => gguf::TYPE_Q4_0,
        "Q4_1" => gguf::TYPE_Q4_1,
        "Q5_0" => gguf::TYPE_Q5_0,
        "Q5_1" => gguf::TYPE_Q5_1,
        "Q2_K" => gguf::TYPE_Q2_K,
        "Q3_K" => gguf::TYPE_Q3_K,
        _ => unreachable!(),
    }
}

struct NoReadSource(u64);

impl TensorSource for NoReadSource {
    fn len(&self) -> u64 {
        self.0
    }
    fn read_at(&self, _offset: u64, _dst: &mut [u8]) -> Result<(), String> {
        Err(String::from("unexpected tensor read on panel cache hit"))
    }
}

#[test]
fn extra_quants_cpu_cache_replay_skips_reads_and_matches_exact() {
    let (rows, cols) = (64usize, 512usize);
    let mut tensor_blobs: Vec<Vec<u8>> = Vec::new();
    for (i, &(dtype, _, _, _)) in CASES.iter().enumerate() {
        tensor_blobs.push(make_quant_bytes(dtype, rows * cols, 0xaa00 + i as u32 * 149));
    }
    let dims = [cols as u64, rows as u64];
    let entries: Vec<(&str, &[u64], u32, &[u8])> = CASES
        .iter()
        .zip(&tensor_blobs)
        .map(|(&(_, name, _, _), blob)| (name, &dims[..], gguf_type_for_name(name), blob.as_slice()))
        .collect();
    let raw = build_gguf(&entries);
    let g = parse(&raw).unwrap();
    let file_len = raw.len() as u64;
    let src = MemSource(raw);
    let par: Arc<dyn voxasr_core::par::Parallel> = Arc::new(Serial);

    // 1. Pack via CpuLoader (cache miss path).
    let mut loader = CpuLoader::new(par.clone());
    let mut orig_weights = Vec::new();
    for &(_, name, want_dt, _) in CASES {
        let w = mat(&g, &src, &mut loader, name, &dims, rows, cols).unwrap();
        assert_eq!(w.dtype, want_dt);
        orig_weights.push(w);
    }
    let packed = loader.finish();

    // 2. Replay via CpuCacheReplay with NoReadSource: must hit take_cached on every
    // extra-quant weight without touching any tensor bytes.
    let no_read = NoReadSource(file_len);
    let mut replay = CpuCacheReplay::new(packed.clone());
    let mut replay_weights = Vec::new();
    for &(_, name, want_dt, _) in CASES {
        let w = mat(&g, &no_read, &mut replay, name, &dims, rows, cols).unwrap();
        assert_eq!(w.dtype, want_dt);
        replay_weights.push(w);
    }
    let replayed = replay.finish().unwrap();

    // 3. Verify bit-exact matmul parity between original and replayed weights.
    let ks = available_kernels()[0];
    let m = 7usize;
    let x: Vec<f32> = (0..m * cols).map(|i| ((i * 23 % 89) as f32 - 44.0) * 0.025).collect();
    let mut ops_orig = CpuOps::new(packed, ks, par.clone());
    let mut ops_rep = CpuOps::new(replayed, ks, par);
    let a1 = ops_orig.arena_create();
    let a2 = ops_rep.arena_create();
    let x1 = ops_orig.buffer(a1, x.len()).unwrap();
    let o1 = ops_orig.buffer(a1, m * rows).unwrap();
    let x2 = ops_rep.buffer(a2, x.len()).unwrap();
    let o2 = ops_rep.buffer(a2, m * rows).unwrap();
    ops_orig.write(x1, &x).unwrap();
    ops_rep.write(x2, &x).unwrap();
    for (idx, &(_, name, _, _)) in CASES.iter().enumerate() {
        ops_orig.matmul(x1, &orig_weights[idx], None, o1, m, Act::None, 0.0);
        ops_rep.matmul(x2, &replay_weights[idx], None, o2, m, Act::None, 0.0);
        let mut g1 = vec![0.0f32; m * rows];
        let mut g2 = vec![0.0f32; m * rows];
        ops_orig.read(o1, &mut g1).unwrap();
        ops_rep.read(o2, &mut g2).unwrap();
        for (k, (u, v)) in g1.iter().zip(&g2).enumerate() {
            assert_eq!(u.to_bits(), v.to_bits(), "{}: mismatch at {}", name, k);
        }
    }
    ops_orig.arena_free(a1);
    ops_rep.arena_free(a2);
}
