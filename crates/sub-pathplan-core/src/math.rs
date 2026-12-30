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

/// 4-wide SoA square root enabling LLVM SSE2/AVX2/NEON/`wasm32-simd128` auto-vectorization.
#[inline(always)]
pub(crate) fn sqrt_x4(v: [f64; 4]) -> [f64; 4] {
    [sqrt(v[0]), sqrt(v[1]), sqrt(v[2]), sqrt(v[3])]
}

#[cfg(all(feature = "std", feature = "libm"))]
#[allow(dead_code)]
pub(crate) fn libm_reference_sqrt(x: f64) -> f64 {
    libm::sqrt(x)
}
