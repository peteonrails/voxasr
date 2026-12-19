//! Op-level cross-check: run every op on two backends with the same
//! pseudo-random inputs and report the largest difference relative to the
//! reference's magnitude. The CPU backend is the reference.

use crate::ops::{s2_len, Act, Ops, Weight};

/// Deterministic xorshift values in [-scale, scale).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }
    pub fn next(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
    }
    pub fn fill(&mut self, n: usize, scale: f32) -> Vec<f32> {
        let mut v: Vec<f32> = Vec::with_capacity(n);
        let mut i = 0;
        while i < n {
            v.push(self.next() * scale);
            i += 1;
        }
        v
    }
}

fn to_f16_bytes(v: &[f32]) -> Vec<u8> {
    // Round to nearest half by way of the bit layout (inputs are small normals).
    let mut out: Vec<u8> = Vec::with_capacity(v.len() * 2);
    for &x in v {
        let b = x.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
        let h: u16 = if exp <= 0 {
            sign
        } else {
            let man = (b >> 13) & 0x3ff;
            let round = (b >> 12) & 1;
            let v = ((exp as u32) << 10 | man) + round;
            sign | (v as u16)
        };
        out.push((h & 0xff) as u8);
        out.push((h >> 8) as u8);
    }
    out
}

struct Pair {
    a: Weight,
    b: Weight,
}

fn wpair(a: &mut dyn Ops, b: &mut dyn Ops, v: &[f32], rows: usize, cols: usize, f16: bool) -> Pair {
    if f16 {
        let bytes = to_f16_bytes(v);
        let parts: [&[u8]; 1] = [&bytes];
        Pair { a: a.weight_f16(&parts, rows, cols), b: b.weight_f16(&parts, rows, cols) }
    } else {
        Pair { a: a.weight_f32(v, rows, cols), b: b.weight_f32(v, rows, cols) }
    }
}

/// Largest |x - y| over the largest |x|.
fn rel_err(x: &[f32], y: &[f32]) -> f32 {
    let mut mx = 0.0f32;
    let mut md = 0.0f32;
    let mut i = 0;
    while i < x.len() {
        let ax = if x[i] < 0.0 { -x[i] } else { x[i] };
        let d = x[i] - y[i];
        let ad = if d < 0.0 { -d } else { d };
        if ax > mx {
            mx = ax;
        }
        if ad > md || ad != ad {
            md = ad;
        }
        i += 1;
    }
    if mx == 0.0 {
        md
    } else {
        md / mx
    }
}

fn run_both(a: &mut dyn Ops, b: &mut dyn Ops, input: &[f32], in_len: usize, out_len: usize, op: &dyn Fn(&mut dyn Ops, crate::ops::Buf, crate::ops::Buf, bool)) -> f32 {
    let ia = a.buffer(in_len);
    let oa = a.buffer(out_len);
    let ib = b.buffer(in_len);
    let ob = b.buffer(out_len);
    a.write(ia, input);
    b.write(ib, input);
    let zeros = vec![0.0f32; out_len];
    a.write(oa, &zeros);
    b.write(ob, &zeros);
    op(a, ia, oa, true);
    op(b, ib, ob, false);
    a.flush();
    b.flush();
    let mut ra = vec![0.0f32; out_len];
    let mut rb = vec![0.0f32; out_len];
    a.read(oa, &mut ra);
    b.read(ob, &mut rb);
    rel_err(&ra, &rb)
}

/// Returns (op name, relative error) for every op. `a` is the reference.
pub fn compare(a: &mut dyn Ops, b: &mut dyn Ops) -> Vec<(String, f32)> {
    let mut rng = Rng::new(12345);
    let mut out: Vec<(String, f32)> = Vec::new();
    let (m, k, n) = (37, 1024, 2048);

    // matmul, F16 weight, bias + SiLU, at several row counts.
    let wv = rng.fill(n * k, 0.05);
    let bv = rng.fill(n, 0.1);
    let w = wpair(a, b, &wv, n, k, true);
    let bias = wpair(a, b, &bv, 1, n, false);
    let rows = [1usize, 13, 60, m, 64, 119, 130, 455];
    for &mm in rows.iter() {
        let x = rng.fill(mm * k, 1.0);
        let e = run_both(a, b, &x, mm * k, mm * n, &|o: &mut dyn Ops, i, r, first| {
            let (ww, bb) = if first { (&w.a, &bias.a) } else { (&w.b, &bias.b) };
            o.matmul(i, ww, Some(bb), r, mm, Act::Silu, 0.0);
        });
        out.push((format!("matmul f16 silu m={}", mm), e));
    }

    // matmul, F32 weight, ReLU, accumulate into zeros with 0.5.
    let wv2 = rng.fill(256 * 256, 0.1);
    let w2 = wpair(a, b, &wv2, 256, 256, false);
    let x2 = rng.fill(91 * 256, 1.0);
    let e = run_both(a, b, &x2, 91 * 256, 91 * 256, &|o: &mut dyn Ops, i, r, first| {
        let ww = if first { &w2.a } else { &w2.b };
        o.matmul(i, ww, None, r, 91, Act::Relu, 0.5);
    });
    out.push((String::from("matmul f32 relu acc"), e));

    // layer norm.
    let d = 1024;
    let g = wpair(a, b, &rng.fill(d, 1.0), 1, d, false);
    let be = wpair(a, b, &rng.fill(d, 0.5), 1, d, false);
    let xl = rng.fill(29 * d, 3.0);
    let e = run_both(a, b, &xl, 29 * d, 29 * d, &|o: &mut dyn Ops, i, r, first| {
        let (gg, bb) = if first { (&g.a, &be.a) } else { (&g.b, &be.b) };
        o.layer_norm(i, r, 29, d, gg, bb, 1e-5);
    });
    out.push((String::from("layer_norm"), e));

    // GLU.
    let xg = rng.fill(29 * 2 * d, 2.0);
    let e = run_both(a, b, &xg, 29 * 2 * d, 29 * d, &|o: &mut dyn Ops, i, r, _first| {
        o.glu(i, r, 29, d);
    });
    out.push((String::from("glu"), e));

    // Depthwise conv1d + BN + SiLU.
    let dw = wpair(a, b, &rng.fill(d * 9, 0.3), d, 9, false);
    let sc = wpair(a, b, &rng.fill(d, 1.0), 1, d, false);
    let sh = wpair(a, b, &rng.fill(d, 0.2), 1, d, false);
    let xd = rng.fill(29 * d, 1.0);
    let e = run_both(a, b, &xd, 29 * d, 29 * d, &|o: &mut dyn Ops, i, r, first| {
        let (w, s, h) = if first { (&dw.a, &sc.a, &sh.a) } else { (&dw.b, &sc.b, &sh.b) };
        o.dwconv1d_bn_silu(i, r, 29, d, w, s, h);
    });
    out.push((String::from("dwconv1d_bn_silu"), e));

    // Relative-position attention at several lengths.
    let lens = [23usize, 60, 61, 130, 455];
    for &t in lens.iter() {
    let heads = 8;
    let dk = 128;
    let u = wpair(a, b, &rng.fill(heads * dk, 0.1), heads, dk, false);
    let vb = wpair(a, b, &rng.fill(heads * dk, 0.1), heads, dk, false);
    let qkv = rng.fill(t * 3 * d, 1.0);
    let pos = rng.fill((2 * t - 1) * d, 1.0);
    {
        let qa = a.buffer(t * 3 * d);
        let pa = a.buffer((2 * t - 1) * d);
        let oa = a.buffer(t * d);
        let qb = b.buffer(t * 3 * d);
        let pb = b.buffer((2 * t - 1) * d);
        let ob = b.buffer(t * d);
        a.write(qa, &qkv);
        b.write(qb, &qkv);
        a.write(pa, &pos);
        b.write(pb, &pos);
        a.rel_attention(qa, pa, &u.a, &vb.a, oa, t, heads, dk);
        b.rel_attention(qb, pb, &u.b, &vb.b, ob, t, heads, dk);
        a.flush();
        b.flush();
        let mut ra = vec![0.0f32; t * d];
        let mut rb = vec![0.0f32; t * d];
        a.read(oa, &mut ra);
        b.read(ob, &mut rb);
        out.push((format!("rel_attention t={}", t), rel_err(&ra, &rb)));
    }
    }

    // Subsampling convs.
    let c = 256;
    let (ti, fi) = (41, 128);
    let cw = wpair(a, b, &rng.fill(c * 9, 0.3), c, 9, false);
    let cb = wpair(a, b, &rng.fill(c, 0.1), 1, c, false);
    let xc = rng.fill(ti * fi, 1.0);
    let olen = s2_len(ti) * s2_len(fi) * c;
    let e = run_both(a, b, &xc, ti * fi, olen, &|o: &mut dyn Ops, i, r, first| {
        let (w, bb) = if first { (&cw.a, &cb.a) } else { (&cw.b, &cb.b) };
        o.conv2d_s2_relu(i, r, ti, fi, w, bb);
    });
    out.push((String::from("conv2d_s2_relu"), e));
    let (ti2, fi2) = (21, 64);
    let xc2 = rng.fill(ti2 * fi2 * c, 1.0);
    let olen2 = s2_len(ti2) * s2_len(fi2) * c;
    let e = run_both(a, b, &xc2, ti2 * fi2 * c, olen2, &|o: &mut dyn Ops, i, r, first| {
        let (w, bb) = if first { (&cw.a, &cb.a) } else { (&cw.b, &cb.b) };
        o.dwconv2d_s2(i, r, ti2, fi2, c, w, bb);
    });
    out.push((String::from("dwconv2d_s2"), e));
    out
}

/// Run each encoder op `reps` times at the sizes of a T-frame encoder layer
/// (one submit per op type), for profiling a backend.
pub fn bench(o: &mut dyn Ops, t: usize, reps: usize) {
    let mut rng = Rng::new(7);
    let d = 1024;
    let x = o.buffer(2 * t * 4096);
    let y = o.buffer(2 * t * 4096);
    let qkv = o.buffer(t * 3 * d);
    let pos = o.buffer((2 * t - 1) * d);
    let xs = rng.fill(2 * t * 4096, 1.0);
    o.write(x, &xs);
    o.write(qkv, &rng.fill(t * 3 * d, 1.0));
    o.write(pos, &rng.fill((2 * t - 1) * d, 1.0));
    let w1 = o.weight_f16(&[&to_f16_bytes(&rng.fill(4096 * d, 0.03))], 4096, d);
    let w2 = o.weight_f16(&[&to_f16_bytes(&rng.fill(d * d, 0.03))], d, d);
    let g = o.weight_f32(&rng.fill(d, 1.0), 1, d);
    let b = o.weight_f32(&rng.fill(d, 1.0), 1, d);
    let dw = o.weight_f32(&rng.fill(d * 9, 0.3), d, 9);
    let u = o.weight_f32(&rng.fill(d, 0.1), 8, 128);
    {
        // Memory bandwidth probe: GLU over 64M inputs (256 MB read, 128 MB written).
        let rows = 32768;
        let cols = 1024;
        let bx = o.buffer(rows * 2 * cols);
        let by = o.buffer(rows * cols);
        let mut r = 0;
        while r < 10 {
            o.glu(bx, by, rows, cols);
            r += 1;
        }
        o.flush();
        eprint!("{:<24} {}", "glu 384 MB x10", o.take_profile());
    }
    let mut kind = 0;
    while kind < 7 {
        let mut r = 0;
        while r < reps {
            match kind {
                0 => o.matmul(x, &w1, None, y, t, Act::Silu, 0.0),
                1 => o.matmul(x, &w2, None, y, t, Act::None, 1.0),
                2 => o.layer_norm(x, y, t, d, &g, &b, 1e-5),
                3 => o.dwconv1d_bn_silu(x, y, t, d, &dw, &g, &b),
                4 => o.rel_attention(qkv, pos, &u, &u, y, t, 8, 128),
                5 => o.glu(x, y, t, d),
                _ => o.matmul(x, &w2, None, y, 2 * t - 1, Act::None, 0.0),
            }
            r += 1;
        }
        o.flush();
        let names = ["ff up 1024->4096 silu", "proj 1024->1024 acc", "layer_norm", "dwconv1d", "rel_attention", "glu", "pos 1024->1024, 2T-1 rows"];
        eprint!("{:<24} {}", names[kind], o.take_profile());
        kind += 1;
    }
}
