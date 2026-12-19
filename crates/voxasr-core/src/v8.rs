//! Eight f32 lanes as a plain array. rustc turns these fixed-size loops into
//! SIMD code at the baseline target (SSE2 pairs) or wider where inlined into a
//! function with more target features. This is the portable reference; the
//! fast paths live in `voxasr-x86`.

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

/// a * b + c, lane by lane: rounded once where the target has a fused
/// multiply-add, else a product and a sum (`f32::mul_add` without hardware
/// FMA calls libm's software `fmaf`, about 100 times slower).
#[inline(always)]
pub fn fma(a: V, b: V, c: V) -> V {
    let mut r = [0.0f32; 8];
    for i in 0..8 {
        r[i] = fmadd(a.0[i], b.0[i], c.0[i]);
    }
    V(r)
}

/// Scalar `a * b + c`, fused where that is cheap (see `fma`).
#[inline(always)]
pub fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_feature = "fma", target_arch = "aarch64")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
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
