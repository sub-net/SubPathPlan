//! WebAssembly (`wasm-bindgen`) mission planning bindings for `sub-pathplan-core`.
//!
//! Exposes JSON-based mission planning, validation, GeoJSON trajectory export,
//! per-sortie State-of-Charge (SoC) curves, and per-edge slope heatmaps for
//! interactive browser mission previews.

#![forbid(unsafe_code)]

use serde::Serialize;
use serde_json::{json, Value};
use sub_pathplan_core::{
    plan_mission, simulate_mission_energy, synthetic_benchmark_field, validate_mission, DemGrid,
    EnergySample, MissionInput, MissionPlan, SegmentKind, TurnKind,
};
use wasm_bindgen::prelude::*;

/// Return the `sub-pathplan-wasm` crate version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Top-level summary metrics returned alongside detailed trajectories.
#[derive(Clone, Debug, Serialize)]
pub struct WasmMissionSummary {
    pub sortie_count: usize,
    pub warning_count: usize,
    pub total_distance_m: f32,
    pub productive_distance_m: f32,
    pub headland_distance_m: f32,
    pub total_energy_wh: f32,
    pub total_duration_s: f32,
    pub field_efficiency_pct: f32,
    pub min_soc_pct: f32,
    pub max_long_slope_pct: f32,
    pub max_cross_slope_pct: f32,
}

/// Headland turn arc summary extracted for direct overlay rendering.
#[derive(Clone, Debug, Serialize)]
pub struct WasmHeadlandTurnArc {
    pub sortie_index: u32,
    pub segment_index: usize,
    pub turn_kind: TurnKind,
    pub waypoints: Vec<[f64; 3]>,
    pub distance_m: f32,
    pub duration_s: f32,
    pub energy_wh: f32,
    pub max_curvature_inv_m: f32,
    pub max_long_slope_pct: f32,
    pub max_cross_slope_pct: f32,
}

/// Per-sortie State-of-Charge (SoC) curve derived from terramechanics simulation.
#[derive(Clone, Debug, Serialize)]
pub struct WasmSortieSocCurve {
    pub sortie_index: u32,
    pub min_soc_pct: f32,
    pub total_energy_wh: f32,
    pub points: Vec<EnergySample>,
}

/// Per-edge slope heatmap record for 2D/3D terrain visualization.
#[derive(Clone, Debug, Serialize)]
pub struct WasmSlopeHeatmapEdge {
    pub sortie_index: u32,
    pub segment_index: usize,
    pub segment_kind: SegmentKind,
    pub row_id: Option<u32>,
    pub start_xyz_m: [f64; 3],
    pub end_xyz_m: [f64; 3],
    pub long_slope_pct: f32,
    pub cross_slope_pct: f32,
    pub severity: &'static str,
}

/// Complete JSON response returned by [`plan_mission_json`].
#[derive(Clone, Debug, Serialize)]
pub struct WasmMissionPreview {
    pub summary: WasmMissionSummary,
    pub geojson: Value,
    pub headland_turns: Vec<WasmHeadlandTurnArc>,
    pub soc_curves: Vec<WasmSortieSocCurve>,
    pub slope_heatmap: Vec<WasmSlopeHeatmapEdge>,
    pub plan: MissionPlan,
}

fn sample_dem_elevation(dem: &DemGrid, x_m: f64, y_m: f64) -> Option<f64> {
    if dem.cols < 2 || dem.rows < 2 || !dem.cell_size_m.is_finite() || dem.cell_size_m <= 0.0 {
        return None;
    }
    if dem.elevations_m.len() < dem.cols.saturating_mul(dem.rows) {
        return None;
    }
    let gx = (x_m - dem.origin_east_m) / dem.cell_size_m;
    let gy = (y_m - dem.origin_north_m) / dem.cell_size_m;
    let max_x = (dem.cols - 1) as f64;
    let max_y = (dem.rows - 1) as f64;
    let cx = gx.clamp(0.0, max_x);
    let cy = gy.clamp(0.0, max_y);

    let x0 = (cx.floor() as usize).min(dem.cols - 2);
    let y0 = (cy.floor() as usize).min(dem.rows - 2);
    let tx = cx - x0 as f64;
    let ty = cy - y0 as f64;

    let z00 = f64::from(dem.elevations_m[y0 * dem.cols + x0]);
    let z10 = f64::from(dem.elevations_m[y0 * dem.cols + x0 + 1]);
    let z01 = f64::from(dem.elevations_m[(y0 + 1) * dem.cols + x0]);
    let z11 = f64::from(dem.elevations_m[(y0 + 1) * dem.cols + x0 + 1]);

    let z0 = z00 + tx * (z10 - z00);
    let z1 = z01 + tx * (z11 - z01);
    Some(z0 + ty * (z1 - z0))
}

fn edge_cross_slope_pct(dem: Option<&DemGrid>, p0: [f64; 3], p1: [f64; 3], fallback: f32) -> f32 {
    let Some(grid) = dem else {
        return fallback;
    };
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let ds = (dx * dx + dy * dy).sqrt();
    if ds < 1e-6 {
        return 0.0;
    }
    let mx = 0.5 * (p0[0] + p1[0]);
    let my = 0.5 * (p0[1] + p1[1]);
    let h = (0.5 * grid.cell_size_m).max(0.25);
    // Unit left-normal perpendicular to heading (dx, dy) in ENU.
    let nx = -dy / ds;
    let ny = dx / ds;
    match (
        sample_dem_elevation(grid, mx + nx * h, my + ny * h),
        sample_dem_elevation(grid, mx - nx * h, my - ny * h),
    ) {
        (Some(zl), Some(zr)) => ((zl - zr) / (2.0 * h) * 100.0) as f32,
        _ => fallback,
    }
}

fn classify_slope_severity(
    long_slope_pct: f32,
    cross_slope_pct: f32,
    max_long_limit: f32,
    max_cross_limit: f32,
) -> &'static str {
    let long_ratio = if max_long_limit > 0.0 {
        long_slope_pct.abs() / max_long_limit
    } else {
        0.0
    };
    let cross_ratio = if max_cross_limit > 0.0 {
        cross_slope_pct.abs() / max_cross_limit
    } else {
        0.0
    };
    let ratio = long_ratio.max(cross_ratio);
    if ratio >= 0.75 {
        "steep"
    } else if ratio >= 0.40 {
        "moderate"
    } else {
        "nominal"
    }
}

fn build_geojson(input: &MissionInput, plan: &MissionPlan) -> Value {
    let mut features = Vec::new();

    features.push(json!({
        "type": "Feature",
        "geometry": {
            "type": "Point",
            "coordinates": [input.dock_xyz_m[0], input.dock_xyz_m[1], input.dock_xyz_m[2]],
        },
        "properties": {
            "feature_kind": "dock",
        },
    }));

    if !input.headland_boundary.is_empty() {
        let mut ring: Vec<[f64; 2]> = input.headland_boundary.clone();
        if let (Some(&first), Some(&last)) = (ring.first(), ring.last()) {
            if first != last {
                ring.push(first);
            }
        }
        features.push(json!({
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [ring],
            },
            "properties": {
                "feature_kind": "headland_boundary",
            },
        }));
    }

    for sortie in &plan.sorties {
        for (seg_idx, seg) in sortie.segments.iter().enumerate() {
            if seg.waypoints.is_empty() {
                continue;
            }
            let geometry = if seg.waypoints.len() == 1 {
                json!({
                    "type": "Point",
                    "coordinates": seg.waypoints[0],
                })
            } else {
                json!({
                    "type": "LineString",
                    "coordinates": seg.waypoints,
                })
            };
            features.push(json!({
                "type": "Feature",
                "geometry": geometry,
                "properties": {
                    "feature_kind": "segment",
                    "sortie_index": sortie.sortie_index,
                    "segment_index": seg_idx,
                    "segment_kind": seg.kind,
                    "row_id": seg.row_id,
                    "pass_index": seg.pass_index,
                    "direction": seg.direction,
                    "turn_kind": seg.turn_kind,
                    "distance_m": seg.distance_m,
                    "duration_s": seg.duration_s,
                    "energy_wh": seg.energy_wh,
                    "start_soc_pct": seg.start_soc_pct,
                    "end_soc_pct": seg.end_soc_pct,
                    "max_long_slope_pct": seg.max_long_slope_pct,
                    "max_cross_slope_pct": seg.max_cross_slope_pct,
                    "max_curvature_inv_m": seg.max_curvature_inv_m,
                },
            }));
        }
    }

    json!({
        "type": "FeatureCollection",
        "features": features,
    })
}

fn build_preview(input: &MissionInput, plan: MissionPlan) -> WasmMissionPreview {
    let min_soc_pct = if plan.sorties.is_empty() {
        100.0
    } else {
        plan.sorties
            .iter()
            .map(|s| s.min_soc_pct)
            .fold(f32::INFINITY, f32::min)
    };
    let max_long_slope_pct = plan
        .sorties
        .iter()
        .map(|s| s.max_slope_pct)
        .fold(0.0_f32, f32::max);
    let max_cross_slope_pct = plan
        .sorties
        .iter()
        .map(|s| s.max_cross_slope_pct)
        .fold(0.0_f32, f32::max);

    let summary = WasmMissionSummary {
        sortie_count: plan.sorties.len(),
        warning_count: plan.warnings.len(),
        total_distance_m: plan.total_distance_m,
        productive_distance_m: plan.productive_distance_m,
        headland_distance_m: plan.headland_distance_m,
        total_energy_wh: plan.total_energy_wh,
        total_duration_s: plan.total_duration_s,
        field_efficiency_pct: plan.field_efficiency_pct,
        min_soc_pct,
        max_long_slope_pct,
        max_cross_slope_pct,
    };

    let geojson = build_geojson(input, &plan);
    let energy_samples = simulate_mission_energy(&plan, &input.robot, &input.config);

    let mut soc_curves: Vec<WasmSortieSocCurve> = plan
        .sorties
        .iter()
        .map(|s| WasmSortieSocCurve {
            sortie_index: s.sortie_index,
            min_soc_pct: s.min_soc_pct,
            total_energy_wh: s.estimated_energy_wh,
            points: Vec::new(),
        })
        .collect();
    for sample in energy_samples {
        if let Some(curve) = soc_curves
            .iter_mut()
            .find(|c| c.sortie_index == sample.sortie_index)
        {
            curve.points.push(sample);
        }
    }

    let mut headland_turns = Vec::new();
    let mut slope_heatmap = Vec::new();
    let dem = input.config.dem.as_ref();

    for sortie in &plan.sorties {
        for (seg_idx, seg) in sortie.segments.iter().enumerate() {
            if seg.kind == SegmentKind::HeadlandTurn {
                headland_turns.push(WasmHeadlandTurnArc {
                    sortie_index: sortie.sortie_index,
                    segment_index: seg_idx,
                    turn_kind: seg.turn_kind,
                    waypoints: seg.waypoints.clone(),
                    distance_m: seg.distance_m,
                    duration_s: seg.duration_s,
                    energy_wh: seg.energy_wh,
                    max_curvature_inv_m: seg.max_curvature_inv_m,
                    max_long_slope_pct: seg.max_long_slope_pct,
                    max_cross_slope_pct: seg.max_cross_slope_pct,
                });
            }
            for edge in seg.waypoints.windows(2) {
                let p0 = edge[0];
                let p1 = edge[1];
                let dx = p1[0] - p0[0];
                let dy = p1[1] - p0[1];
                let dz = p1[2] - p0[2];
                let ds_horiz = (dx * dx + dy * dy).sqrt();
                let long_slope_pct = if ds_horiz > 1e-9 {
                    (100.0 * dz / ds_horiz) as f32
                } else {
                    0.0
                };
                let cross_slope_pct = edge_cross_slope_pct(dem, p0, p1, seg.max_cross_slope_pct);
                let severity = classify_slope_severity(
                    long_slope_pct,
                    cross_slope_pct,
                    input.robot.max_long_slope_pct,
                    input.robot.max_cross_slope_pct,
                );
                slope_heatmap.push(WasmSlopeHeatmapEdge {
                    sortie_index: sortie.sortie_index,
                    segment_index: seg_idx,
                    segment_kind: seg.kind,
                    row_id: seg.row_id,
                    start_xyz_m: p0,
                    end_xyz_m: p1,
                    long_slope_pct,
                    cross_slope_pct,
                    severity,
                });
            }
        }
    }

    WasmMissionPreview {
        summary,
        geojson,
        headland_turns,
        soc_curves,
        slope_heatmap,
        plan,
    }
}

/// Pure-Rust implementation of [`plan_mission_json`] (callable from native unit tests).
pub fn plan_mission_json_inner(input_json: &str) -> Result<String, String> {
    let input: MissionInput =
        serde_json::from_str(input_json).map_err(|e| format!("invalid mission input JSON: {e}"))?;
    let plan = plan_mission(
        &input.rows,
        &input.headland_boundary,
        input.dock_xyz_m,
        &input.robot,
        &input.config,
    )
    .map_err(|e| e.to_string())?;
    let preview = build_preview(&input, plan);
    serde_json::to_string(&preview).map_err(|e| format!("failed to serialize mission preview: {e}"))
}

/// Pure-Rust implementation of [`validate_mission_json`] (callable from native unit tests).
pub fn validate_mission_json_inner(input_json: &str, plan_json: &str) -> Result<String, String> {
    let input: MissionInput =
        serde_json::from_str(input_json).map_err(|e| format!("invalid mission input JSON: {e}"))?;
    let plan: MissionPlan =
        serde_json::from_str(plan_json).map_err(|e| format!("invalid mission plan JSON: {e}"))?;
    let report = validate_mission(
        &input.rows,
        &input.headland_boundary,
        input.dock_xyz_m,
        &input.robot,
        &input.config,
        &plan,
    );
    serde_json::to_string(&report)
        .map_err(|e| format!("failed to serialize validation report: {e}"))
}

/// Pure-Rust implementation of [`synthetic_benchmark_input_json`].
pub fn synthetic_benchmark_input_json_inner() -> Result<String, String> {
    let input = synthetic_benchmark_field();
    serde_json::to_string(&input)
        .map_err(|e| format!("failed to serialize benchmark field input: {e}"))
}

/// Plan a field coverage mission from a JSON `MissionInput` string and return a
/// JSON payload containing GeoJSON trajectories, headland turn arcs, per-sortie
/// SoC curves, slope heatmaps, summary metrics, and the full `MissionPlan`.
#[wasm_bindgen]
pub fn plan_mission_json(input_json: &str) -> Result<String, JsValue> {
    plan_mission_json_inner(input_json).map_err(|e| JsValue::from_str(&e))
}

/// Validate a JSON `MissionPlan` against a JSON `MissionInput` and return a
/// serialized `ValidationReport`.
#[wasm_bindgen]
pub fn validate_mission_json(input_json: &str, plan_json: &str) -> Result<String, JsValue> {
    validate_mission_json_inner(input_json, plan_json).map_err(|e| JsValue::from_str(&e))
}

/// Generate the deterministic synthetic sloped-field benchmark input as JSON.
#[wasm_bindgen]
pub fn synthetic_benchmark_input_json() -> Result<String, JsValue> {
    synthetic_benchmark_input_json_inner().map_err(|e| JsValue::from_str(&e))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use sub_pathplan_core::{PlannerConfig, RobotProfile, RowPolyline, ValidationReport};

    fn sample_mission_input() -> MissionInput {
        let rows = (0..6)
            .map(|i| {
                let x = (i as f64) * 3.5;
                RowPolyline {
                    row_id: (i + 1) as u32,
                    waypoints: vec![[x, 0.0, 0.0], [x, 40.0, 3.2], [x, 80.0, 6.4]],
                    width_m: 3.5,
                    passes_required: 1,
                }
            })
            .collect();
        MissionInput {
            rows,
            headland_boundary: vec![
                [-15.0, -15.0],
                [40.0, -15.0],
                [40.0, 95.0],
                [-15.0, 95.0],
            ],
            dock_xyz_m: [-5.0, -5.0, 0.0],
            robot: RobotProfile::default(),
            config: PlannerConfig::default(),
        }
    }

    #[test]
    fn wasm_version_matches_crate() {
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn wasm_plans_valid_mission_and_validates() {
        let input = sample_mission_input();
        let input_json = serde_json::to_string(&input).unwrap();
        let out_json = plan_mission_json_inner(&input_json).unwrap();
        let parsed: Value = serde_json::from_str(&out_json).unwrap();

        assert_eq!(parsed["geojson"]["type"], "FeatureCollection");
        let features = parsed["geojson"]["features"].as_array().unwrap();
        assert!(features.iter().any(|f| f["properties"]["feature_kind"] == "dock"));
        assert!(features
            .iter()
            .any(|f| f["properties"]["feature_kind"] == "headland_boundary"));
        assert!(features
            .iter()
            .any(|f| f["properties"]["feature_kind"] == "segment"));

        let summary = &parsed["summary"];
        assert!(summary["sortie_count"].as_u64().unwrap() >= 1);
        assert!(summary["min_soc_pct"].as_f64().unwrap() >= f64::from(input.robot.reserve_soc_pct) - 1e-3);

        let soc_curves = parsed["soc_curves"].as_array().unwrap();
        assert_eq!(soc_curves.len(), summary["sortie_count"].as_u64().unwrap() as usize);
        for curve in soc_curves {
            let pts = curve["points"].as_array().unwrap();
            assert!(!pts.is_empty());
            for pt in pts {
                assert!(
                    pt["soc_pct"].as_f64().unwrap() >= f64::from(input.robot.reserve_soc_pct) - 1e-3
                );
            }
        }

        assert!(!parsed["headland_turns"].as_array().unwrap().is_empty());
        assert!(!parsed["slope_heatmap"].as_array().unwrap().is_empty());

        let plan_json = serde_json::to_string(&parsed["plan"]).unwrap();
        let report_json = validate_mission_json_inner(&input_json, &plan_json).unwrap();
        let report: ValidationReport = serde_json::from_str(&report_json).unwrap();
        assert!(report.is_valid, "validation violations: {:?}", report.violations);
    }

    #[test]
    fn wasm_rejects_invalid_and_hazardous_inputs() {
        assert!(plan_mission_json_inner("{invalid json").is_err());

        let mut steep = sample_mission_input();
        steep.rows[0].waypoints = vec![[0.0, 0.0, 0.0], [0.0, 20.0, 10.0]]; // 50% grade
        let steep_json = serde_json::to_string(&steep).unwrap();
        let err = plan_mission_json_inner(&steep_json).unwrap_err();
        assert!(err.contains("slope hazard"), "unexpected error: {err}");

        let mut tiny_battery = sample_mission_input();
        tiny_battery.robot.battery_wh = 5.0;
        let tiny_json = serde_json::to_string(&tiny_battery).unwrap();
        let err_bat = plan_mission_json_inner(&tiny_json).unwrap_err();
        assert!(err_bat.contains("exceeding usable battery"), "unexpected error: {err_bat}");
    }
}
