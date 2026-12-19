//! Eight f32 lanes on Rattle's `Simd<f32, 8>`. Same functions as v8_rust.rs.

use std::simd::prelude::*;
use std::simd::StdFloat;

pub type V = Simd<f32, 8>;

#[inline(always)]
pub fn splat(x: f32) -> V {
    Simd::splat(x)
}

#[inline(always)]
pub fn load(s: &[f32]) -> V {
    Simd::from_slice(s)
}

#[inline(always)]
pub fn store(v: V, s: &mut [f32]) {
    v.copy_to_slice(s)
}

#[inline(always)]
pub fn fma(a: V, b: V, c: V) -> V {
    a.mul_add(b, c)
}

#[inline(always)]
pub fn add(a: V, b: V) -> V {
    a + b
}

#[inline(always)]
pub fn mul(a: V, b: V) -> V {
    a * b
}

#[inline(always)]
pub fn sum(v: V) -> f32 {
    v.reduce_sum()
}
