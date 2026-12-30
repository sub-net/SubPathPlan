use alloc::string::String;
use libm::{cos, sin};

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
        let c0 = (u as usize).min(self.cols - 2);
        let r0 = (v as usize).min(self.rows - 2);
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
