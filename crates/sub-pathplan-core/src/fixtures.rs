use alloc::vec;
use alloc::vec::Vec;

use crate::math::sin;
use crate::types::{DemGrid, MissionInput, PlannerConfig, RobotProfile, RowPolyline};

/// Generates the deterministic synthetic `12.7 ha` sloped-field benchmark input:
///
/// - `100` rows, `3.2 m` row spacing (`316.8 m` span across East), average row length `150 m`
///   (total field block + headlands ~`12.7 ha`, e.g., `340 m x 374 m` or `100` rows with
///   varying `120..=180 m` row lengths and realistic hillside topography).
/// - Longitudinal terrain slope spanning `8%` to `16%` across the hillside with gentle cross-slope
///   safely below `max_cross_slope_pct`.
/// - Minimum turning radius `1.8 m` (`2 * R_min = 3.6 m > 3.2 m` row spacing), requiring either
///   skip-row Dubins U-turns or tight adjacent fishtails.
#[must_use]
pub fn synthetic_benchmark_field() -> MissionInput {
    synthetic_field_with_rows(100)
}

/// Generates the same deterministic sloped-field layout as [`synthetic_benchmark_field`] with
/// `row_count` rows (`3.2 m` spacing, `135..=165 m` rows, `8%..=16%` hillside grade, DEM sized to
/// the field, battery `360 Wh + 1 Wh` per row above `100`). `row_count` below `2` is raised to
/// `2`. `synthetic_field_with_rows(100)` equals [`synthetic_benchmark_field`] exactly.
#[must_use]
pub fn synthetic_field_with_rows(row_count: usize) -> MissionInput {
    let num_rows: usize = row_count.max(2);
    let row_spacing_m = 3.2_f64;
    let avg_row_len_m = 150.0_f64;
    let headland_pad_x = 12.0_f64;
    let headland_pad_y = 12.0_f64;

    // Terrain elevation z(x, y): smooth hillside sloping upward to the North (+Y)
    // with longitudinal slope smoothly varying from 8% on the West side to 16% on the East side,
    // and gentle cross-slope (<= ~7.5%) well within the 18% safety limit.
    let span_x = ((num_rows - 1) as f64) * row_spacing_m;
    let elev_fn = |x: f64, y: f64| -> f64 {
        let u = (x / span_x).clamp(0.0, 1.0);
        let long_grade = 0.08 + 0.08 * u;
        let y_clamped = y.max(-headland_pad_y);
        long_grade * (y_clamped + headland_pad_y) + 0.02 * x
    };

    // Build DEM grid covering the full headland polygon.
    let dem_origin_x = -headland_pad_x - 4.0;
    let dem_origin_y = -headland_pad_y - 4.0;
    let cell_size_m = 4.0_f64;
    let dem_width_m = span_x + 2.0 * (headland_pad_x + 4.0);
    let dem_height_m = avg_row_len_m + 30.0 + 2.0 * (headland_pad_y + 4.0);
    assert!(
        dem_width_m.is_finite() && dem_height_m.is_finite(),
        "synthetic field dimensions must be finite"
    );
    let cols = ((dem_width_m / cell_size_m) as usize)
        .checked_add(2)
        .expect("synthetic field DEM cols overflow");
    let rows_n = ((dem_height_m / cell_size_m) as usize)
        .checked_add(2)
        .expect("synthetic field DEM rows overflow");
    let cell_count = cols
        .checked_mul(rows_n)
        .expect("synthetic field DEM cell count overflow");
    let mut elevations_m = Vec::with_capacity(cell_count);
    for r in 0..rows_n {
        let y = dem_origin_y + (r as f64) * cell_size_m;
        for c in 0..cols {
            let x = dem_origin_x + (c as f64) * cell_size_m;
            elevations_m.push(elev_fn(x, y) as f32);
        }
    }
    let dem = DemGrid {
        origin_east_m: dem_origin_x,
        origin_north_m: dem_origin_y,
        cell_size_m,
        cols,
        rows: rows_n,
        elevations_m,
    };

    let mut rows = Vec::with_capacity(num_rows);
    let mut max_y_end = 0.0_f64;
    for i in 0..num_rows {
        let x = (i as f64) * row_spacing_m;
        // Mild deterministic variation around 150 m average length (135 m .. 165 m, exact mean 150 m).
        let phase = (i as f64) * core::f64::consts::TAU / (num_rows as f64);
        let row_len = avg_row_len_m + 15.0 * sin(phase);
        if row_len > max_y_end {
            max_y_end = row_len;
        }
        let segments = 5usize;
        let mut waypoints = Vec::with_capacity(segments + 1);
        for s in 0..=segments {
            let y = row_len * (s as f64) / (segments as f64);
            waypoints.push([x, y, elev_fn(x, y)]);
        }
        rows.push(RowPolyline {
            row_id: (i + 1) as u32,
            waypoints,
            width_m: row_spacing_m as f32,
            passes_required: 1,
        });
    }

    let headland_boundary = vec![
        [-headland_pad_x, -headland_pad_y],
        [span_x + headland_pad_x, -headland_pad_y],
        [span_x + headland_pad_x, max_y_end + headland_pad_y],
        [-headland_pad_x, max_y_end + headland_pad_y],
    ];

    let dock_x = -6.0;
    let dock_y = -6.0;
    let dock_xyz_m = [dock_x, dock_y, elev_fn(dock_x, dock_y)];

    let robot = RobotProfile {
        mass_kg: 180.0,
        // `360 Wh` for the 100-row benchmark; larger fields add `1 Wh` per extra row so the
        // longest dock round trip (`~0.5 Wh` per row of span) plus one row still fits a sortie.
        battery_wh: 360.0 + num_rows.saturating_sub(100) as f32,
        reserve_soc_pct: 20.0,
        safety_margin: 1.15,
        nominal_speed_m_s: 1.2,
        headland_speed_m_s: 0.6,
        min_turn_radius_m: 1.8,
        aux_power_w: 65.0,
        rolling_coeff: 0.08,
        drive_efficiency: 0.78,
        regen_efficiency: 0.0,
        max_long_slope_pct: 30.0,
        max_cross_slope_pct: 18.0,
    };

    let config = PlannerConfig {
        dem: Some(dem),
        ..PlannerConfig::default()
    };

    MissionInput {
        rows,
        headland_boundary,
        dock_xyz_m,
        robot,
        config,
    }
}
