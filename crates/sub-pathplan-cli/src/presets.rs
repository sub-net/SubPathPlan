//! Built-in deterministic synthetic field presets for CLI planning, smoke tests, and benchmarks.

use sub_pathplan_core::{
    synthetic_benchmark_field, MissionInput, PlannerConfig, RobotProfile, RowPolyline,
};

/// Resolves a named built-in synthetic sloped-field preset.
pub fn load_preset(name: &str) -> Result<MissionInput, String> {
    match name {
        "synthetic-12ha" | "synthetic" | "benchmark" | "default" => Ok(synthetic_benchmark_field()),
        "small-ramp" => Ok(small_ramp_field()),
        other => Err(format!(
            "unknown preset '{other}'; expected one of: synthetic-12ha, small-ramp"
        )),
    }
}

/// Small deterministic 6-row sloped-field fixture (10% north grade) for rapid CLI smoke checks.
fn small_ramp_field() -> MissionInput {
    let row_count = 6u32;
    let row_spacing_m = 3.2f64;
    let row_length_m = 60.0f64;
    let grade = 0.10f64; // 10% longitudinal uphill grade northward (+Y)
    let cross_grade = 0.03f64; // 3% eastward (+X) cross slope

    let mut rows = Vec::with_capacity(row_count as usize);
    for idx in 0..row_count {
        let x = 15.0 + f64::from(idx) * row_spacing_m;
        let mut waypoints = Vec::with_capacity(7);
        for step in 0..=6 {
            let y = 15.0 + (step as f64) * (row_length_m / 6.0);
            let z = y * grade + x * cross_grade;
            waypoints.push([x, y, z]);
        }
        rows.push(RowPolyline {
            row_id: idx + 1,
            waypoints,
            width_m: row_spacing_m as f32,
            passes_required: 1,
        });
    }

    let headland_boundary = vec![
        [0.0, 0.0],
        [50.0, 0.0],
        [50.0, 95.0],
        [0.0, 95.0],
    ];
    let dock_xyz_m = [4.0, 4.0, 4.0 * grade + 4.0 * cross_grade];

    MissionInput {
        rows,
        headland_boundary,
        dock_xyz_m,
        robot: RobotProfile::default(),
        config: PlannerConfig::default(),
    }
}
