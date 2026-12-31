//! Optional runtime CPU dispatch for the hot planner kernels (`simd` feature).
//!
//! With `simd`, [`dispatch_simd`] runs a named [`pulp::WithSimd`] operation inside a `pulp` dispatch
//! context so the inlined kernel body is compiled once for baseline `x86-64` (SSE2, with SSE4.1/4.2
//! used when LLVM selects them) and once for `x86-64-v3` (AVX2 + FMA), selecting the best variant
//! at runtime. AArch64 uses NEON. Using named `WithSimd` structs (instead of generic closures)
//! guarantees LLVM inlines every `#[inline(always)]` kernel inside the matching trampoline.
//!
//! Under `no_std` the `simd` feature is off, so kernels stay on the compile-time
//! `cfg(target_feature)` path (SSE2/SSE4, NEON, or WASM SIMD128). Runtime x86 CPU checks apply
//! only with `std` + `simd`.

#[cfg(feature = "simd")]
use core::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "simd")]
use std::sync::OnceLock;

#[cfg(feature = "simd")]
static FORCE_BASELINE: AtomicBool = AtomicBool::new(false);
#[cfg(feature = "simd")]
static CACHED_ARCH: OnceLock<pulp::Arch> = OnceLock::new();

/// Test hook: forces the baseline (non-dispatched) path. Planner output is identical either way.
#[cfg(all(test, feature = "simd"))]
pub(crate) fn set_force_baseline(force: bool) {
    FORCE_BASELINE.store(force, Ordering::Relaxed);
}

/// Runs a named `pulp::WithSimd` operation with the best runtime CPU feature level (detected once).
#[cfg(feature = "simd")]
#[inline(always)]
pub(crate) fn dispatch_simd<Op: pulp::WithSimd>(op: Op) -> Op::Output {
    if FORCE_BASELINE.load(Ordering::Relaxed) {
        pulp::Arch::Scalar.dispatch(op)
    } else {
        let arch = *CACHED_ARCH.get_or_init(pulp::Arch::new);
        arch.dispatch(op)
    }
}
