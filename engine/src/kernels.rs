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

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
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
                let e = (sc[j] - mx).exp();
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
