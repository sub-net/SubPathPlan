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

    #[inline]
    fn elev_at(&self, col: usize, row: usize) -> f64 {
        self.elevations_m[row * self.cols + col] as f64
    }

    /// Bilinearly interpolates terrain elevation `z_up_m` at `(east_m, north_m)`.
    #[must_use]
    pub fn sample_elevation(&self, east_m: f64, north_m: f64) -> f64 {
        let (c0, r0, fu, fv) = self.cell_and_frac(east_m, north_m);
        let z00 = self.elev_at(c0, r0);
        let z10 = self.elev_at(c0 + 1, r0);
        let z01 = self.elev_at(c0, r0 + 1);
        let z11 = self.elev_at(c0 + 1, r0 + 1);
        let z0 = z00 + fu * (z10 - z00);
        let z1 = z01 + fu * (z11 - z01);
        z0 + fv * (z1 - z0)
    }

    /// Evaluates the local terrain gradient `(dz_dx, dz_dy)` in dimensionless rise/run units.
    #[must_use]
    pub fn sample_gradient(&self, east_m: f64, north_m: f64) -> (f64, f64) {
        let (c0, r0, fu, fv) = self.cell_and_frac(east_m, north_m);
        let z00 = self.elev_at(c0, r0);
        let z10 = self.elev_at(c0 + 1, r0);
        let z01 = self.elev_at(c0, r0 + 1);
        let z11 = self.elev_at(c0 + 1, r0 + 1);
        let dz_dx = ((1.0 - fv) * (z10 - z00) + fv * (z11 - z01)) / self.cell_size_m;
        let dz_dy = ((1.0 - fu) * (z01 - z00) + fu * (z11 - z10)) / self.cell_size_m;
        (dz_dx, dz_dy)
    }

    /// Evaluates elevation `z_up_m` and gradient `(dz_dx, dz_dy)` in a single cell lookup.
    #[inline]
    pub(crate) fn sample_elev_and_grad(&self, east_m: f64, north_m: f64) -> (f64, f64, f64) {
        let (c0, r0, fu, fv) = self.cell_and_frac(east_m, north_m);
        let row0 = r0 * self.cols + c0;
        let row1 = row0 + self.cols;
        let z00 = self.elevations_m[row0] as f64;
        let z10 = self.elevations_m[row0 + 1] as f64;
        let z01 = self.elevations_m[row1] as f64;
        let z11 = self.elevations_m[row1 + 1] as f64;
        let z0 = z00 + fu * (z10 - z00);
        let z1 = z01 + fu * (z11 - z01);
        let z = z0 + fv * (z1 - z0);
        let inv_cell = 1.0 / self.cell_size_m;
        let dz_dx = ((1.0 - fv) * (z10 - z00) + fv * (z11 - z01)) * inv_cell;
        let dz_dy = ((1.0 - fu) * (z01 - z00) + fu * (z11 - z10)) * inv_cell;
        (z, dz_dx, dz_dy)
    }

    /// 4-wide SoA batch elevation + gradient sampling for LLVM auto-vectorization.
    #[inline]
    pub(crate) fn sample_elev_and_grad_x4(
        &self,
        east: [f64; 4],
        north: [f64; 4],
    ) -> ([f64; 4], [f64; 4], [f64; 4]) {
        let max_c = (self.cols - 1) as f64;
        let max_r = (self.rows - 1) as f64;
        let max_c0 = self.cols - 2;
        let max_r0 = self.rows - 2;
        let inv_cell = 1.0 / self.cell_size_m;
        let oe = self.origin_east_m;
        let on = self.origin_north_m;
        let cols = self.cols;
        let elev = &self.elevations_m;

        let mut fu = [0.0_f64; 4];
        let mut fv = [0.0_f64; 4];
        let mut z00 = [0.0_f64; 4];
        let mut z10 = [0.0_f64; 4];
        let mut z01 = [0.0_f64; 4];
        let mut z11 = [0.0_f64; 4];

        for lane in 0..4 {
            let u = ((east[lane] - oe) * inv_cell).clamp(0.0, max_c);
            let v = ((north[lane] - on) * inv_cell).clamp(0.0, max_r);
            let c0 = ((u as u32) as usize).min(max_c0);
            let r0 = ((v as u32) as usize).min(max_r0);
            fu[lane] = (u - c0 as f64).clamp(0.0, 1.0);
            fv[lane] = (v - r0 as f64).clamp(0.0, 1.0);
            let idx0 = r0 * cols + c0;
            let idx1 = idx0 + cols;
            let lo = &elev[idx0..idx0 + 2];
            let hi = &elev[idx1..idx1 + 2];
            z00[lane] = lo[0] as f64;
            z10[lane] = lo[1] as f64;
            z01[lane] = hi[0] as f64;
            z11[lane] = hi[1] as f64;
        }

        let mut z = [0.0_f64; 4];
        let mut gx = [0.0_f64; 4];
        let mut gy = [0.0_f64; 4];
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
            gx[lane] = ((1.0 - v) * (b - a) + v * (d - c)) * inv_cell;
            gy[lane] = ((1.0 - u) * (c - a) + u * (d - b)) * inv_cell;
        }
        (z, gx, gy)
    }

    /// 4-wide SoA batch gradient sampling at 4 query points.
    #[inline]
    pub(crate) fn sample_gradient_x4(
        &self,
        east: [f64; 4],
        north: [f64; 4],
    ) -> ([f64; 4], [f64; 4]) {
        let (_, gx, gy) = self.sample_elev_and_grad_x4(east, north);
        (gx, gy)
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
