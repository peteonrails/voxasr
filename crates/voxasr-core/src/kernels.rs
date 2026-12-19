//! CPU kernels. Safe code only: bounds-checked slices, `Simd<f32, 8>` (via
//! `v8`) in the inner loops, and threads that each own a disjoint chunk of
//! the output (`split_at_mut`). These are also the reference the Vulkan
//! kernels are checked against.

use crate::ops::Act;
use crate::v8;

/// Split `out` (made of `units` pieces of `unit` values) into contiguous
/// chunks and run `f(first_unit, chunk)` on each, in parallel.
pub fn par_chunks<F>(out: &mut [f32], unit: usize, units: usize, threads: usize, f: &F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    let mut threads = threads;
    if threads < 1 {
        threads = 1;
    }
    if threads > units {
        threads = units;
    }
    if threads <= 1 {
        f(0, out);
        return;
    }
    let per = (units + threads - 1) / threads;
    std::thread::scope(|s| {
        let mut rest = out;
        let mut start = 0;
        while start < units {
            let mut cnt = per;
            if cnt > units - start {
                cnt = units - start;
            }
            let r = rest;
            let (head, tail) = r.split_at_mut(cnt * unit);
            rest = tail;
            let first = start;
            if start + cnt >= units {
                f(first, head);
            } else {
                s.spawn(move || f(first, head));
            }
            start += cnt;
        }
    });
}

/// e^x for f32, accurate to a few ulp over the range that matters here.
/// Rattle's own `f32::exp` is correctly rounded through f64 and too slow for
/// the ~16 million calls an encoder pass makes, so the CPU backend uses this
/// in both builds. x = n ln 2 + r, |r| <= ln2 / 2, e^r by a degree-6
/// polynomial, 2^n by building the exponent bits.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let mut x = x;
    if x > 88.0 {
        x = 88.0;
    }
    if x < -87.0 {
        x = -87.0;
    }
    // Round x / ln2 to the nearest integer with the 1.5 * 2^23 trick.
    let t = x * 1.442_695_f32 + 12_582_912.0;
    let n = t - 12_582_912.0;
    let r = (x - n * 0.693_145_75) - n * 1.428_606_8e-6;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_888_9)))));
    let bits = ((n as i32) + 127) as u32;
    p * f32::from_bits(bits << 23)
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    2.0 * sigmoid(2.0 * x) - 1.0
}

#[inline(always)]
fn finish(v: f32, act: Act) -> f32 {
    match act {
        Act::None => v,
        Act::Relu => {
            if v > 0.0 {
                v
            } else {
                0.0
            }
        }
        Act::Silu => silu(v),
    }
}

/// Dot product of two equal-length slices.
#[inline(always)]
pub fn dot(a: &[f32], b: &[f32], k: usize) -> f32 {
    let k8 = k / 8 * 8;
    let mut s0 = v8::splat(0.0);
    let mut s1 = v8::splat(0.0);
    let mut p = 0;
    while p + 16 <= k8 {
        s0 = v8::fma(v8::load(&a[p..]), v8::load(&b[p..]), s0);
        s1 = v8::fma(v8::load(&a[p + 8..]), v8::load(&b[p + 8..]), s1);
        p += 16;
    }
    if p < k8 {
        s0 = v8::fma(v8::load(&a[p..]), v8::load(&b[p..]), s0);
        p += 8;
    }
    let mut s = v8::sum(v8::add(s0, s1));
    while p < k {
        s += a[p] * b[p];
        p += 1;
    }
    s
}

#[inline(always)]
fn put(out: &mut [f32], at: usize, v: f32, accumulate: f32) {
    if accumulate != 0.0 {
        out[at] += accumulate * v;
    } else {
        out[at] = v;
    }
}

/// out[m][n] (= or +=) act(x[m][:] . w[n][:] + bias[n]) for the `m` rows given.
/// `x` is m*k, `w` is n*k, `out` is m*n.
pub fn gemm(x: &[f32], m: usize, k: usize, w: &[f32], n: usize, bias: Option<&[f32]>, act: Act, accumulate: f32, out: &mut [f32]) {
    let k8 = k / 8 * 8;
    let mut j = 0;
    while j + 4 <= n {
        let w0 = &w[j * k..(j + 1) * k];
        let w1 = &w[(j + 1) * k..(j + 2) * k];
        let w2 = &w[(j + 2) * k..(j + 3) * k];
        let w3 = &w[(j + 3) * k..(j + 4) * k];
        let mut b = [0.0f32; 4];
        if let Some(bb) = bias {
            b[0] = bb[j];
            b[1] = bb[j + 1];
            b[2] = bb[j + 2];
            b[3] = bb[j + 3];
        }
        let mut i = 0;
        while i + 4 <= m {
            let x0 = &x[i * k..(i + 1) * k];
            let x1 = &x[(i + 1) * k..(i + 2) * k];
            let x2 = &x[(i + 2) * k..(i + 3) * k];
            let x3 = &x[(i + 3) * k..(i + 4) * k];
            let z = v8::splat(0.0);
            let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
            let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
            let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
            let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);
            let mut p = 0;
            while p < k8 {
                let vw0 = v8::load(&w0[p..]);
                let vw1 = v8::load(&w1[p..]);
                let vw2 = v8::load(&w2[p..]);
                let vw3 = v8::load(&w3[p..]);
                let vx = v8::load(&x0[p..]);
                a00 = v8::fma(vx, vw0, a00);
                a01 = v8::fma(vx, vw1, a01);
                a02 = v8::fma(vx, vw2, a02);
                a03 = v8::fma(vx, vw3, a03);
                let vx = v8::load(&x1[p..]);
                a10 = v8::fma(vx, vw0, a10);
                a11 = v8::fma(vx, vw1, a11);
                a12 = v8::fma(vx, vw2, a12);
                a13 = v8::fma(vx, vw3, a13);
                let vx = v8::load(&x2[p..]);
                a20 = v8::fma(vx, vw0, a20);
                a21 = v8::fma(vx, vw1, a21);
                a22 = v8::fma(vx, vw2, a22);
                a23 = v8::fma(vx, vw3, a23);
                let vx = v8::load(&x3[p..]);
                a30 = v8::fma(vx, vw0, a30);
                a31 = v8::fma(vx, vw1, a31);
                a32 = v8::fma(vx, vw2, a32);
                a33 = v8::fma(vx, vw3, a33);
                p += 8;
            }
            let mut r = [
                v8::sum(a00), v8::sum(a01), v8::sum(a02), v8::sum(a03),
                v8::sum(a10), v8::sum(a11), v8::sum(a12), v8::sum(a13),
                v8::sum(a20), v8::sum(a21), v8::sum(a22), v8::sum(a23),
                v8::sum(a30), v8::sum(a31), v8::sum(a32), v8::sum(a33),
            ];
            while p < k {
                let mut ii = 0;
                while ii < 4 {
                    let xv = x[(i + ii) * k + p];
                    r[ii * 4] += xv * w0[p];
                    r[ii * 4 + 1] += xv * w1[p];
                    r[ii * 4 + 2] += xv * w2[p];
                    r[ii * 4 + 3] += xv * w3[p];
                    ii += 1;
                }
                p += 1;
            }
            let mut ii = 0;
            while ii < 4 {
                let mut jj = 0;
                while jj < 4 {
                    let v = finish(r[ii * 4 + jj] + b[jj], act);
                    put(out, (i + ii) * n + j + jj, v, accumulate);
                    jj += 1;
                }
                ii += 1;
            }
            i += 4;
        }
        while i < m {
            let xr = &x[i * k..(i + 1) * k];
            let mut jj = 0;
            while jj < 4 {
                let wr = &w[(j + jj) * k..(j + jj + 1) * k];
                let v = finish(dot(xr, wr, k) + b[jj], act);
                put(out, i * n + j + jj, v, accumulate);
                jj += 1;
            }
            i += 1;
        }
        j += 4;
    }
    while j < n {
        let wr = &w[j * k..(j + 1) * k];
        let bj = match bias {
            Some(bb) => bb[j],
            None => 0.0,
        };
        let mut i = 0;
        while i < m {
            let v = finish(dot(&x[i * k..(i + 1) * k], wr, k) + bj, act);
            put(out, i * n + j, v, accumulate);
            i += 1;
        }
        j += 1;
    }
}

pub fn layer_norm_rows(x: &[f32], rows: usize, cols: usize, gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32]) {
    let mut r = 0;
    while r < rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mut mean = 0.0f32;
        let mut c = 0;
        while c < cols {
            mean += row[c];
            c += 1;
        }
        mean /= cols as f32;
        let mut var = 0.0f32;
        let mut c = 0;
        while c < cols {
            let d = row[c] - mean;
            var += d * d;
            c += 1;
        }
        var /= cols as f32;
        let inv = 1.0 / (var + eps).sqrt();
        let mut c = 0;
        while c < cols {
            out[r * cols + c] = (row[c] - mean) * inv * gamma[c] + beta[c];
            c += 1;
        }
        r += 1;
    }
}

/// Relative-position attention for query rows `i0 .. i0 + rows` (see Ops::rel_attention).
pub fn rel_attention_rows(
    qkv: &[f32],
    pos: &[f32],
    u: &[f32],
    vb: &[f32],
    t: usize,
    heads: usize,
    dk: usize,
    i0: usize,
    rows: usize,
    out: &mut [f32],
) {
    let d = heads * dk;
    let stride = 3 * d;
    let scale = 1.0 / (dk as f32).sqrt();
    let mut qu = vec![0.0f32; dk];
    let mut qv = vec![0.0f32; dk];
    let mut sc = vec![0.0f32; t];
    let mut acc = vec![0.0f32; dk];
    let mut r = 0;
    while r < rows {
        let i = i0 + r;
        let mut h = 0;
        while h < heads {
            let q = &qkv[i * stride + h * dk..i * stride + (h + 1) * dk];
            let mut e = 0;
            while e < dk {
                qu[e] = q[e] + u[h * dk + e];
                qv[e] = q[e] + vb[h * dk + e];
                e += 1;
            }
            let mut mx = f32::NEG_INFINITY;
            let mut j = 0;
            while j < t {
                let kb = j * stride + d + h * dk;
                let pb = (t - 1 - i + j) * d + h * dk;
                let s = (dot(&qu, &qkv[kb..kb + dk], dk) + dot(&qv, &pos[pb..pb + dk], dk)) * scale;
                sc[j] = s;
                if s > mx {
                    mx = s;
                }
                j += 1;
            }
            let mut total = 0.0f32;
            let mut j = 0;
            while j < t {
                let e = exp(sc[j] - mx);
                sc[j] = e;
                total += e;
                j += 1;
            }
            let mut e = 0;
            while e < dk {
                acc[e] = 0.0;
                e += 1;
            }
            let mut j = 0;
            while j < t {
                let pj = v8::splat(sc[j]);
                let vbase = j * stride + 2 * d + h * dk;
                let vrow = &qkv[vbase..vbase + dk];
                let mut e = 0;
                while e + 8 <= dk {
                    let a = v8::fma(pj, v8::load(&vrow[e..]), v8::load(&acc[e..]));
                    v8::store(a, &mut acc[e..]);
                    e += 8;
                }
                while e < dk {
                    acc[e] += sc[j] * vrow[e];
                    e += 1;
                }
                j += 1;
            }
            let inv = 1.0 / total;
            let mut e = 0;
            while e < dk {
                out[r * d + h * dk + e] = acc[e] * inv;
                e += 1;
            }
            h += 1;
        }
        r += 1;
    }
}

/// Columns per packed panel.
pub const PANEL: usize = 16;
/// K block kept in L1 while a panel slice is reused across rows.
const KB: usize = 256;

/// Pack a row-major `[n][k]` matrix (n a multiple of PANEL) into panels
/// `[n / PANEL][k][PANEL]`, so the GEMM inner loop reads 16 consecutive
/// output columns for each k.
pub fn pack_panels(w: &[f32], n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n * k];
    let mut p = 0;
    while p < n / PANEL {
        let mut kk = 0;
        while kk < k {
            let mut l = 0;
            while l < PANEL {
                out[(p * k + kk) * PANEL + l] = w[(p * PANEL + l) * k + kk];
                l += 1;
            }
            kk += 1;
        }
        p += 1;
    }
    out
}

/// tile[m][(p1 - p0) * PANEL] = x[m][k] . W^T for panels p0..p1 of `packed`.
/// Outer-product form: six rows of x are broadcast against 16 columns, so
/// twelve 8-lane accumulators stay in registers and no horizontal sums are
/// needed.
pub fn gemm_panels(x: &[f32], m: usize, k: usize, packed: &[f32], p0: usize, p1: usize, tile: &mut [f32]) {
    let nc = (p1 - p0) * PANEL;
    let mut z = 0;
    while z < m * nc {
        tile[z] = 0.0;
        z += 1;
    }
    let mut kb = 0;
    while kb < k {
        let mut kl = KB;
        if kl > k - kb {
            kl = k - kb;
        }
        let mut p = p0;
        while p < p1 {
            let pw = &packed[(p * k + kb) * PANEL..(p * k + kb + kl) * PANEL];
            let col = (p - p0) * PANEL;
            let mut i = 0;
            while i + 6 <= m {
                let x0 = &x[i * k + kb..i * k + kb + kl];
                let x1 = &x[(i + 1) * k + kb..(i + 1) * k + kb + kl];
                let x2 = &x[(i + 2) * k + kb..(i + 2) * k + kb + kl];
                let x3 = &x[(i + 3) * k + kb..(i + 3) * k + kb + kl];
                let x4 = &x[(i + 4) * k + kb..(i + 4) * k + kb + kl];
                let x5 = &x[(i + 5) * k + kb..(i + 5) * k + kb + kl];
                let b0 = i * nc + col;
                let b1 = b0 + nc;
                let b2 = b1 + nc;
                let b3 = b2 + nc;
                let b4 = b3 + nc;
                let b5 = b4 + nc;
                let mut a00 = v8::load(&tile[b0..]);
                let mut a01 = v8::load(&tile[b0 + 8..]);
                let mut a10 = v8::load(&tile[b1..]);
                let mut a11 = v8::load(&tile[b1 + 8..]);
                let mut a20 = v8::load(&tile[b2..]);
                let mut a21 = v8::load(&tile[b2 + 8..]);
                let mut a30 = v8::load(&tile[b3..]);
                let mut a31 = v8::load(&tile[b3 + 8..]);
                let mut a40 = v8::load(&tile[b4..]);
                let mut a41 = v8::load(&tile[b4 + 8..]);
                let mut a50 = v8::load(&tile[b5..]);
                let mut a51 = v8::load(&tile[b5 + 8..]);
                let mut kk = 0;
                while kk < kl {
                    let w0 = v8::load(&pw[kk * PANEL..]);
                    let w1 = v8::load(&pw[kk * PANEL + 8..]);
                    let s = v8::splat(x0[kk]);
                    a00 = v8::fma(s, w0, a00);
                    a01 = v8::fma(s, w1, a01);
                    let s = v8::splat(x1[kk]);
                    a10 = v8::fma(s, w0, a10);
                    a11 = v8::fma(s, w1, a11);
                    let s = v8::splat(x2[kk]);
                    a20 = v8::fma(s, w0, a20);
                    a21 = v8::fma(s, w1, a21);
                    let s = v8::splat(x3[kk]);
                    a30 = v8::fma(s, w0, a30);
                    a31 = v8::fma(s, w1, a31);
                    let s = v8::splat(x4[kk]);
                    a40 = v8::fma(s, w0, a40);
                    a41 = v8::fma(s, w1, a41);
                    let s = v8::splat(x5[kk]);
                    a50 = v8::fma(s, w0, a50);
                    a51 = v8::fma(s, w1, a51);
                    kk += 1;
                }
                v8::store(a00, &mut tile[b0..]);
                v8::store(a01, &mut tile[b0 + 8..]);
                v8::store(a10, &mut tile[b1..]);
                v8::store(a11, &mut tile[b1 + 8..]);
                v8::store(a20, &mut tile[b2..]);
                v8::store(a21, &mut tile[b2 + 8..]);
                v8::store(a30, &mut tile[b3..]);
                v8::store(a31, &mut tile[b3 + 8..]);
                v8::store(a40, &mut tile[b4..]);
                v8::store(a41, &mut tile[b4 + 8..]);
                v8::store(a50, &mut tile[b5..]);
                v8::store(a51, &mut tile[b5 + 8..]);
                i += 6;
            }
            while i < m {
                let xr = &x[i * k + kb..i * k + kb + kl];
                let b0 = i * nc + col;
                let mut a0 = v8::load(&tile[b0..]);
                let mut a1 = v8::load(&tile[b0 + 8..]);
                let mut kk = 0;
                while kk < kl {
                    let s = v8::splat(xr[kk]);
                    a0 = v8::fma(s, v8::load(&pw[kk * PANEL..]), a0);
                    a1 = v8::fma(s, v8::load(&pw[kk * PANEL + 8..]), a1);
                    kk += 1;
                }
                v8::store(a0, &mut tile[b0..]);
                v8::store(a1, &mut tile[b0 + 8..]);
                i += 1;
            }
            p += 1;
        }
        kb += kl;
    }
}

/// Copy rows r0..r0+rows of a panel tile (columns c0..c0+nc of the full
/// output) into `chunk` (rows of the full [m][n] output starting at r0),
/// applying bias, activation and the accumulate rule.
pub fn scatter_tile(tile: &[f32], nc: usize, c0: usize, r0: usize, rows: usize, n: usize, bias: Option<&[f32]>, act: Act, accumulate: f32, chunk: &mut [f32]) {
    let mut r = 0;
    while r < rows {
        let src = (r0 + r) * nc;
        let dst = r * n + c0;
        let mut c = 0;
        while c < nc {
            let mut v = tile[src + c];
            if let Some(b) = bias {
                v += b[c0 + c];
            }
            v = finish(v, act);
            put(chunk, dst + c, v, accumulate);
            c += 1;
        }
        r += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_close() {
        let mut worst = 0.0f64;
        let mut x = -87.0f32;
        while x < 88.0 {
            let want = (x as f64).exp();
            let got = exp(x) as f64;
            let rel = ((got - want) / want).abs();
            if rel > worst {
                worst = rel;
            }
            x += 0.0137;
        }
        assert!(worst < 4e-7, "worst relative error {}", worst);
    }

    #[test]
    fn gemm_matches_naive() {
        let (m, k, n) = (7, 40, 9);
        let mut x = vec![0.0f32; m * k];
        let mut w = vec![0.0f32; n * k];
        for i in 0..m * k {
            x[i] = ((i * 7 % 13) as f32) * 0.1 - 0.6;
        }
        for i in 0..n * k {
            w[i] = ((i * 5 % 11) as f32) * 0.1 - 0.5;
        }
        let mut out = vec![0.0f32; m * n];
        gemm(&x, m, k, &w, n, None, Act::None, 0.0, &mut out);
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for p in 0..k {
                    s += x[i * k + p] * w[j * k + p];
                }
                assert!((s - out[i * n + j]).abs() < 1e-4);
            }
        }
    }
}
