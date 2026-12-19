//! Eight f32 lanes for the plain-Rust twin. The Rattle build uses
//! `v8_rattle.rs`, which maps the same functions onto `Simd<f32, 8>`.
//! rustc turns these fixed-size loops into AVX2 code.

#[derive(Clone, Copy)]
pub struct V(pub [f32; 8]);

#[inline(always)]
pub fn splat(x: f32) -> V {
    V([x; 8])
}

#[inline(always)]
pub fn load(s: &[f32]) -> V {
    let mut a = [0.0f32; 8];
    a.copy_from_slice(&s[..8]);
    V(a)
}

#[inline(always)]
pub fn store(v: V, s: &mut [f32]) {
    s[..8].copy_from_slice(&v.0);
}

/// a * b + c, lane by lane.
#[inline(always)]
pub fn fma(a: V, b: V, c: V) -> V {
    let mut r = [0.0f32; 8];
    for i in 0..8 {
        r[i] = a.0[i].mul_add(b.0[i], c.0[i]);
    }
    V(r)
}

#[inline(always)]
pub fn add(a: V, b: V) -> V {
    let mut r = [0.0f32; 8];
    for i in 0..8 {
        r[i] = a.0[i] + b.0[i];
    }
    V(r)
}

#[inline(always)]
pub fn mul(a: V, b: V) -> V {
    let mut r = [0.0f32; 8];
    for i in 0..8 {
        r[i] = a.0[i] * b.0[i];
    }
    V(r)
}

#[inline(always)]
pub fn sum(v: V) -> f32 {
    let a = v.0;
    ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]))
}
