use alloc::string::String;

use crate::math::{cos, sin};
use crate::types::{DemGrid, PlanError};

impl DemGrid {
    /// Validates grid dimensions, cell spacing, and finite elevation values.
    pub fn validate(&self) -> Result<(), PlanError> {
        if !self.origin_east_m.is_finite()
            || !self.origin_north_m.is_finite()
            || !self.cell_size_m.is_finite()
        {
            return Err(PlanError::InvalidInput(String::from(
                "DEM metadata contains non-finite value",
            )));
        }
        if self.cell_size_m <= 0.0 {
            return Err(PlanError::InvalidInput(String::from(
                "DEM cell_size_m must be positive",
            )));
        }
        if self.cols < 2 || self.rows < 2 {
            return Err(PlanError::InvalidInput(String::from(
                "DEM requires at least 2x2 cells",
            )));
        }
        let expected = self.cols.saturating_mul(self.rows);
        if self.elevations_m.len() != expected {
            return Err(PlanError::InvalidInput(String::from(
                "DEM elevations_m length does not match rows * cols",
            )));
        }
        if self.elevations_m.iter().any(|z| !z.is_finite()) {
            return Err(PlanError::InvalidInput(String::from(
                "DEM contains non-finite elevation",
            )));
        }
        Ok(())
    }

    #[inline]
    fn cell_and_frac(&self, east_m: f64, north_m: f64) -> (usize, usize, f64, f64) {
        let max_c = (self.cols - 1) as f64;
        let max_r = (self.rows - 1) as f64;
        let inv_cell = 1.0 / self.cell_size_m;
        let u = ((east_m - self.origin_east_m) * inv_cell).clamp(0.0, max_c);
        let v = ((north_m - self.origin_north_m) * inv_cell).clamp(0.0, max_r);

        // `u` and `v` are non-negative and finite, so integer truncation equals `floor`.
        // `u as u32` lowers to a cheaper saturating conversion than `u as usize`.
        let c0 = ((u as u32) as usize).min(self.cols - 2);
        let r0 = ((v as u32) as usize).min(self.rows - 2);
        let fu = (u - c0 as f64).clamp(0.0, 1.0);
        let fv = (v - r0 as f64).clamp(0.0, 1.0);
        (c0, r0, fu, fv)
    }

    /// Bilinearly interpolates terrain elevation `z_up_m` at `(east_m, north_m)`.
    #[must_use]
    pub fn sample_elevation(&self, east_m: f64, north_m: f64) -> f64 {
        let (c0, r0, fu, fv) = self.cell_and_frac(east_m, north_m);
        let cols = self.cols;
        let idx0 = r0 * cols + c0;
        let span = &self.elevations_m[idx0..idx0 + cols + 2];
        let z00 = span[0] as f64;
        let z10 = span[1] as f64;
        let z01 = span[cols] as f64;
        let z11 = span[cols + 1] as f64;
        let z0 = z00 + fu * (z10 - z00);
        let z1 = z01 + fu * (z11 - z01);
        z0 + fv * (z1 - z0)
    }

    /// Evaluates the local terrain gradient `(dz_dx, dz_dy)` in dimensionless rise/run units.
    #[must_use]
    pub fn sample_gradient(&self, east_m: f64, north_m: f64) -> (f64, f64) {
        let (c0, r0, fu, fv) = self.cell_and_frac(east_m, north_m);
        let cols = self.cols;
        let idx0 = r0 * cols + c0;
        let span = &self.elevations_m[idx0..idx0 + cols + 2];
        let z00 = span[0] as f64;
        let z10 = span[1] as f64;
        let z01 = span[cols] as f64;
        let z11 = span[cols + 1] as f64;
        let dz_dx = ((1.0 - fv) * (z10 - z00) + fv * (z11 - z01)) / self.cell_size_m;
        let dz_dy = ((1.0 - fu) * (z01 - z00) + fu * (z11 - z10)) / self.cell_size_m;
        (dz_dx, dz_dy)
    }

    /// 4-wide SoA batch elevation + gradient sampling in relative `f32` coordinates
    /// (`rel_e = (east - origin_east_m) as f32`, `rel_n = (north - origin_north_m) as f32`).
    ///
    /// Splits pure-SIMD coordinate clamping/index math from the single-slice 4-corner gather
    /// so LLVM vectorizes coordinate conversion cleanly and halves per-lane bounds checks.
    #[inline(always)]
    #[allow(clippy::manual_clamp)] // Branchless max/min vectorizes cleanly without clamp()'s panic check.
    pub(crate) fn sample_elev_and_grad_x4_f32(
        &self,
        rel_e: [f32; 4],
        rel_n: [f32; 4],
    ) -> ([f32; 4], [f32; 4], [f32; 4]) {
        let max_c = (self.cols - 1) as f32;
        let max_r = (self.rows - 1) as f32;
        let max_c0 = (self.cols - 2) as u32;
        let max_r0 = (self.rows - 2) as u32;
        let inv_cell = (1.0 / self.cell_size_m) as f32;
        let cols = self.cols;
        let elev = &self.elevations_m;

        let mut fu = [0.0_f32; 4];
        let mut fv = [0.0_f32; 4];
        let mut c0s = [0u32; 4];
        let mut r0s = [0u32; 4];

        for lane in 0..4 {
            let u = (rel_e[lane] * inv_cell).max(0.0).min(max_c);
            let v = (rel_n[lane] * inv_cell).max(0.0).min(max_r);
            let c0 = (u as u32).min(max_c0);
            let r0 = (v as u32).min(max_r0);
            c0s[lane] = c0;
            r0s[lane] = r0;
            fu[lane] = (u - c0 as f32).max(0.0).min(1.0);
            fv[lane] = (v - r0 as f32).max(0.0).min(1.0);
        }

        let mut z00 = [0.0_f32; 4];
        let mut z10 = [0.0_f32; 4];
        let mut z01 = [0.0_f32; 4];
        let mut z11 = [0.0_f32; 4];
        for lane in 0..4 {
            let idx0 = (r0s[lane] as usize) * cols + (c0s[lane] as usize);
            let span = &elev[idx0..idx0 + cols + 2];
            z00[lane] = span[0];
            z10[lane] = span[1];
            z01[lane] = span[cols];
            z11[lane] = span[cols + 1];
        }

        let mut z = [0.0_f32; 4];
        let mut gx = [0.0_f32; 4];
        let mut gy = [0.0_f32; 4];
        for lane in 0..4 {
            let a = z00[lane];
            let b = z10[lane];
            let c = z01[lane];
            let d = z11[lane];
            let u = fu[lane];
            let v = fv[lane];
            let ba = b - a;
            let dc = d - c;
            let z_lo = a + u * ba;
            let z_hi = c + u * dc;
            z[lane] = z_lo + v * (z_hi - z_lo);
            gx[lane] = ((1.0 - v) * ba + v * dc) * inv_cell;
            gy[lane] = ((1.0 - u) * (c - a) + u * (d - b)) * inv_cell;
        }
        (z, gx, gy)
    }

    /// 8-wide SoA batch elevation + gradient sampling in relative `f32` coordinates.
    ///
    /// Fills a full 256-bit `ymm` register under runtime AVX2 (`simd` feature) and splits cleanly
    /// into two pipelined 128-bit `xmm` lanes on baseline SSE2.
    #[inline(always)]
    #[allow(clippy::manual_clamp)] // Branchless max/min vectorizes cleanly without clamp()'s panic check.
    pub(crate) fn sample_elev_and_grad_x8_f32(
        &self,
        rel_e: [f32; 8],
        rel_n: [f32; 8],
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        let max_c = (self.cols - 1) as f32;
        let max_r = (self.rows - 1) as f32;
        let max_c0 = (self.cols - 2) as u32;
        let max_r0 = (self.rows - 2) as u32;
        let inv_cell = (1.0 / self.cell_size_m) as f32;
        let cols = self.cols;
        let elev = &self.elevations_m;

        let mut fu = [0.0_f32; 8];
        let mut fv = [0.0_f32; 8];
        let mut c0s = [0u32; 8];
        let mut r0s = [0u32; 8];

        for lane in 0..8 {
            let u = (rel_e[lane] * inv_cell).max(0.0).min(max_c);
            let v = (rel_n[lane] * inv_cell).max(0.0).min(max_r);
            let c0 = (u as u32).min(max_c0);
            let r0 = (v as u32).min(max_r0);
            c0s[lane] = c0;
            r0s[lane] = r0;
            fu[lane] = (u - c0 as f32).max(0.0).min(1.0);
            fv[lane] = (v - r0 as f32).max(0.0).min(1.0);
        }

        let mut z00 = [0.0_f32; 8];
        let mut z10 = [0.0_f32; 8];
        let mut z01 = [0.0_f32; 8];
        let mut z11 = [0.0_f32; 8];
        for lane in 0..8 {
            let idx0 = (r0s[lane] as usize) * cols + (c0s[lane] as usize);
            let span = &elev[idx0..idx0 + cols + 2];
            z00[lane] = span[0];
            z10[lane] = span[1];
            z01[lane] = span[cols];
            z11[lane] = span[cols + 1];
        }

        let mut z = [0.0_f32; 8];
        let mut gx = [0.0_f32; 8];
        let mut gy = [0.0_f32; 8];
        for lane in 0..8 {
            let a = z00[lane];
            let b = z10[lane];
            let c = z01[lane];
            let d = z11[lane];
            let u = fu[lane];
            let v = fv[lane];
            let ba = b - a;
            let dc = d - c;
            let z_lo = a + u * ba;
            let z_hi = c + u * dc;
            z[lane] = z_lo + v * (z_hi - z_lo);
            gx[lane] = ((1.0 - v) * ba + v * dc) * inv_cell;
            gy[lane] = ((1.0 - u) * (c - a) + u * (d - b)) * inv_cell;
        }
        (z, gx, gy)
    }

    /// 4-wide SoA batch elevation-only sampling in relative `f32` coordinates (for waypoint
    /// materialization without gradient computation).
    #[inline(always)]
    #[allow(clippy::manual_clamp)] // Branchless max/min vectorizes cleanly without clamp()'s panic check.
    pub(crate) fn sample_elevation_x4_f32(&self, rel_e: [f32; 4], rel_n: [f32; 4]) -> [f32; 4] {
        let max_c = (self.cols - 1) as f32;
        let max_r = (self.rows - 1) as f32;
        let max_c0 = (self.cols - 2) as u32;
        let max_r0 = (self.rows - 2) as u32;
        let inv_cell = (1.0 / self.cell_size_m) as f32;
        let cols = self.cols;
        let elev = &self.elevations_m;

        let mut fu = [0.0_f32; 4];
        let mut fv = [0.0_f32; 4];
        let mut c0s = [0u32; 4];
        let mut r0s = [0u32; 4];

        for lane in 0..4 {
            let u = (rel_e[lane] * inv_cell).max(0.0).min(max_c);
            let v = (rel_n[lane] * inv_cell).max(0.0).min(max_r);
            let c0 = (u as u32).min(max_c0);
            let r0 = (v as u32).min(max_r0);
            c0s[lane] = c0;
            r0s[lane] = r0;
            fu[lane] = (u - c0 as f32).max(0.0).min(1.0);
            fv[lane] = (v - r0 as f32).max(0.0).min(1.0);
        }

        let mut z00 = [0.0_f32; 4];
        let mut z10 = [0.0_f32; 4];
        let mut z01 = [0.0_f32; 4];
        let mut z11 = [0.0_f32; 4];
        for lane in 0..4 {
            let idx0 = (r0s[lane] as usize) * cols + (c0s[lane] as usize);
            let span = &elev[idx0..idx0 + cols + 2];
            z00[lane] = span[0];
            z10[lane] = span[1];
            z01[lane] = span[cols];
            z11[lane] = span[cols + 1];
        }

        let mut z = [0.0_f32; 4];
        for lane in 0..4 {
            let a = z00[lane];
            let b = z10[lane];
            let c = z01[lane];
            let d = z11[lane];
            let u = fu[lane];
            let v = fv[lane];
            let z_lo = a + u * (b - a);
            let z_hi = c + u * (d - c);
            z[lane] = z_lo + v * (z_hi - z_lo);
        }
        z
    }

    /// 8-wide SoA batch elevation-only sampling in relative `f32` coordinates (fills a 256-bit
    /// `ymm` register under runtime AVX2 for waypoint materialization).
    #[inline(always)]
    #[allow(clippy::manual_clamp)] // Branchless max/min vectorizes cleanly without clamp()'s panic check.
    pub(crate) fn sample_elevation_x8_f32(&self, rel_e: [f32; 8], rel_n: [f32; 8]) -> [f32; 8] {
        let max_c = (self.cols - 1) as f32;
        let max_r = (self.rows - 1) as f32;
        let max_c0 = (self.cols - 2) as u32;
        let max_r0 = (self.rows - 2) as u32;
        let inv_cell = (1.0 / self.cell_size_m) as f32;
        let cols = self.cols;
        let elev = &self.elevations_m;

        let mut fu = [0.0_f32; 8];
        let mut fv = [0.0_f32; 8];
        let mut c0s = [0u32; 8];
        let mut r0s = [0u32; 8];

        for lane in 0..8 {
            let u = (rel_e[lane] * inv_cell).max(0.0).min(max_c);
            let v = (rel_n[lane] * inv_cell).max(0.0).min(max_r);
            let c0 = (u as u32).min(max_c0);
            let r0 = (v as u32).min(max_r0);
            c0s[lane] = c0;
            r0s[lane] = r0;
            fu[lane] = (u - c0 as f32).max(0.0).min(1.0);
            fv[lane] = (v - r0 as f32).max(0.0).min(1.0);
        }

        let mut z00 = [0.0_f32; 8];
        let mut z10 = [0.0_f32; 8];
        let mut z01 = [0.0_f32; 8];
        let mut z11 = [0.0_f32; 8];
        for lane in 0..8 {
            let idx0 = (r0s[lane] as usize) * cols + (c0s[lane] as usize);
            let span = &elev[idx0..idx0 + cols + 2];
            z00[lane] = span[0];
            z10[lane] = span[1];
            z01[lane] = span[cols];
            z11[lane] = span[cols + 1];
        }

        let mut z = [0.0_f32; 8];
        for lane in 0..8 {
            let a = z00[lane];
            let b = z10[lane];
            let c = z01[lane];
            let d = z11[lane];
            let u = fu[lane];
            let v = fv[lane];
            let z_lo = a + u * (b - a);
            let z_hi = c + u * (d - c);
            z[lane] = z_lo + v * (z_hi - z_lo);
        }
        z
    }

    /// 8-wide SoA batch gradient sampling in relative `f32` coordinates.
    #[inline(always)]
    pub(crate) fn sample_gradient_x8_f32(
        &self,
        rel_e: [f32; 8],
        rel_n: [f32; 8],
    ) -> ([f32; 8], [f32; 8]) {
        let (_, gx, gy) = self.sample_elev_and_grad_x8_f32(rel_e, rel_n);
        (gx, gy)
    }

    /// 4-wide SoA batch gradient sampling in relative `f32` coordinates.
    #[inline(always)]
    pub(crate) fn sample_gradient_x4_f32(
        &self,
        rel_e: [f32; 4],
        rel_n: [f32; 4],
    ) -> ([f32; 4], [f32; 4]) {
        let (_, gx, gy) = self.sample_elev_and_grad_x4_f32(rel_e, rel_n);
        (gx, gy)
    }

    /// Scalar elevation + gradient sampling in relative `f32` coordinates (tail helper).
    #[inline(always)]
    #[allow(clippy::manual_clamp)] // Branchless max/min vectorizes cleanly without clamp()'s panic check.
    pub(crate) fn sample_elev_and_grad_f32(&self, rel_e: f32, rel_n: f32) -> (f32, f32, f32) {
        let max_c = (self.cols - 1) as f32;
        let max_r = (self.rows - 1) as f32;
        let inv_cell = (1.0 / self.cell_size_m) as f32;
        let u = (rel_e * inv_cell).max(0.0).min(max_c);
        let v = (rel_n * inv_cell).max(0.0).min(max_r);
        let c0 = ((u as u32) as usize).min(self.cols - 2);
        let r0 = ((v as u32) as usize).min(self.rows - 2);
        let fu = (u - c0 as f32).max(0.0).min(1.0);
        let fv = (v - r0 as f32).max(0.0).min(1.0);
        let cols = self.cols;
        let idx0 = r0 * cols + c0;
        let span = &self.elevations_m[idx0..idx0 + cols + 2];
        let (a, b, c, d) = (span[0], span[1], span[cols], span[cols + 1]);
        let ba = b - a;
        let dc = d - c;
        let z_lo = a + fu * ba;
        let z_hi = c + fu * dc;
        let z = z_lo + fv * (z_hi - z_lo);
        let gx = ((1.0 - fv) * ba + fv * dc) * inv_cell;
        let gy = ((1.0 - fu) * (c - a) + fu * (d - b)) * inv_cell;
        (z, gx, gy)
    }

    /// Projects the local terrain gradient onto `heading_rad` (`atan2(dy, dx)`) and its left normal,
    /// returning `(longitudinal_slope_pct, cross_slope_pct)`.
    #[must_use]
    pub fn sample_slopes(&self, east_m: f64, north_m: f64, heading_rad: f64) -> (f64, f64) {
        let (dz_dx, dz_dy) = self.sample_gradient(east_m, north_m);
        let tx = cos(heading_rad);
        let ty = sin(heading_rad);
        let nx = -ty;
        let ny = tx;
        let long_pct = 100.0 * (dz_dx * tx + dz_dy * ty);
        let cross_pct = 100.0 * (dz_dx * nx + dz_dy * ny);
        (long_pct, cross_pct)
    }
}
