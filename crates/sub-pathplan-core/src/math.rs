//! Hardware-accelerated math dispatch (`std` intrinsics) with `#![no_std]` `libm` fallback.

#[cfg(not(any(feature = "std", feature = "libm")))]
compile_error!("sub-pathplan-core requires either the `std` or `libm` feature");

/// Branchless sign-bit clear (`andpd` / `f64.abs` in both `std` and `no_std`).
#[inline(always)]
pub(crate) fn fabs(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn sqrt(x: f64) -> f64 {
    x.sqrt()
}

#[cfg(not(feature = "std"))]
#[inline(always)]
pub(crate) fn sqrt(x: f64) -> f64 {
    libm::sqrt(x)
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn ceil(x: f64) -> f64 {
    x.ceil()
}

#[cfg(not(feature = "std"))]
#[inline(always)]
pub(crate) fn ceil(x: f64) -> f64 {
    libm::ceil(x)
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn sin(x: f64) -> f64 {
    x.sin()
}

#[cfg(not(feature = "std"))]
#[inline(always)]
pub(crate) fn sin(x: f64) -> f64 {
    libm::sin(x)
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn cos(x: f64) -> f64 {
    x.cos()
}

#[cfg(not(feature = "std"))]
#[inline(always)]
pub(crate) fn cos(x: f64) -> f64 {
    libm::cos(x)
}

/// Fast `(sin(x), cos(x))` for small angles (`|x| <= 0.65 rad`, max error `<= 2.2e-10`), falling
/// back to `sin`/`cos` for larger angles. Avoids `libm::__sincos_fma` calls on arc steps.
#[inline(always)]
pub(crate) fn sincos_small(x: f64) -> (f64, f64) {
    if fabs(x) <= 0.65 {
        let x2 = x * x;
        let s = x
            * (1.0
                - x2 * (1.0 / 6.0
                    - x2 * (1.0 / 120.0 - x2 * (1.0 / 5040.0 - x2 * (1.0 / 362_880.0)))));
        let c = 1.0
            - x2 * (0.5
                - x2 * (1.0 / 24.0
                    - x2 * (1.0 / 720.0 - x2 * (1.0 / 40_320.0 - x2 * (1.0 / 3_628_800.0)))));
        (s, c)
    } else {
        (sin(x), cos(x))
    }
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn atan2(y: f64, x: f64) -> f64 {
    y.atan2(x)
}

#[cfg(not(feature = "std"))]
#[inline(always)]
pub(crate) fn atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn acos(x: f64) -> f64 {
    x.acos()
}

#[cfg(not(feature = "std"))]
#[inline(always)]
pub(crate) fn acos(x: f64) -> f64 {
    libm::acos(x)
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn hypot(x: f64, y: f64) -> f64 {
    x.hypot(y)
}

#[cfg(not(feature = "std"))]
#[inline(always)]
pub(crate) fn hypot(x: f64, y: f64) -> f64 {
    libm::hypot(x, y)
}

/// Branchless sign-bit clear (`andps` / `f32.abs` in both `std` and `no_std`).
#[inline(always)]
pub(crate) fn fabs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn sqrt_f32(x: f32) -> f32 {
    x.sqrt()
}

#[cfg(not(feature = "std"))]
#[inline(always)]
pub(crate) fn sqrt_f32(x: f32) -> f32 {
    libm::sqrtf(x)
}

/// 4-wide SoA `f32` square root: lowers to a single `sqrtps` (SSE2/AVX2), `fsqrt.4s` (NEON),
/// or `f32x4.sqrt` (WASM SIMD128) — 2× lane width vs `f64` on portable `amd64`.
#[inline(always)]
pub(crate) fn sqrt_x4_f32(v: [f32; 4]) -> [f32; 4] {
    [
        sqrt_f32(v[0]),
        sqrt_f32(v[1]),
        sqrt_f32(v[2]),
        sqrt_f32(v[3]),
    ]
}

/// 8-wide SoA `f32` square root: lowers to a single 256-bit `vsqrtps` under runtime AVX2
/// (`simd` feature) and two pipelined 128-bit `sqrtps` instructions on baseline SSE2.
#[inline(always)]
pub(crate) fn sqrt_x8_f32(v: [f32; 8]) -> [f32; 8] {
    [
        sqrt_f32(v[0]),
        sqrt_f32(v[1]),
        sqrt_f32(v[2]),
        sqrt_f32(v[3]),
        sqrt_f32(v[4]),
        sqrt_f32(v[5]),
        sqrt_f32(v[6]),
        sqrt_f32(v[7]),
    ]
}

#[cfg(all(feature = "std", feature = "libm"))]
#[allow(dead_code)]
pub(crate) fn libm_reference_sqrt(x: f64) -> f64 {
    libm::sqrt(x)
}
