//! Integration tests for the `sub-pathplan` CLI covering all 5 subcommands and error exit codes.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!(
            "sub-pathplan-cli-test-{}-{seq}-{tag}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn bin_path() -> PathBuf {
    if let Some(p) = option_env!("CARGO_BIN_EXE_sub-pathplan") {
        return PathBuf::from(p);
    }
    if let Ok(p) = env::var("CARGO_BIN_EXE_sub-pathplan") {
        return PathBuf::from(p);
    }
    let mut path = env::current_exe().expect("current test exe path");
    path.pop(); // strip test binary name
    if path.ends_with("deps") {
        path.pop();
    }
    path.push(format!("sub-pathplan{}", env::consts::EXE_SUFFIX));
    path
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(bin_path())
        .args(args)
        .output()
        .expect("spawn sub-pathplan binary")
}

#[test]
fn plan_and_validate_roundtrip_and_hazard_rejection() {
    let dir = TempDir::new("plan-validate");
    let input_path = dir.join("input.json");
    let plan_path = dir.join("plan.json");

    // Emit the deterministic small-ramp MissionInput JSON.
    let emit_out = run_cli(&[
        "plan",
        "--preset",
        "small-ramp",
        "--emit-input",
        "--output",
        input_path.to_str().unwrap(),
    ]);
    assert!(
        emit_out.status.success(),
        "emit-input failed: {}",
        String::from_utf8_lossy(&emit_out.stderr)
    );

    // Plan from the JSON file.
    let plan_out = run_cli(&[
        "plan",
        "--input",
        input_path.to_str().unwrap(),
        "--output",
        plan_path.to_str().unwrap(),
    ]);
    assert!(
        plan_out.status.success(),
        "plan failed: {}",
        String::from_utf8_lossy(&plan_out.stderr)
    );

    let plan_json: Value =
        serde_json::from_str(&fs::read_to_string(&plan_path).unwrap()).expect("valid plan JSON");
    assert!(!plan_json["sorties"].as_array().unwrap().is_empty());
    assert!(plan_json["total_energy_wh"].as_f64().unwrap() > 0.0);
    assert!(plan_json["field_efficiency_pct"].as_f64().unwrap() > 0.0);

    // Validate input + plan passes with exit 0.
    let val_ok = run_cli(&[
        "validate",
        "--input",
        input_path.to_str().unwrap(),
        "--plan",
        plan_path.to_str().unwrap(),
    ]);
    assert!(
        val_ok.status.success(),
        "validate failed: {}",
        String::from_utf8_lossy(&val_ok.stderr)
    );
    let val_report: Value = serde_json::from_slice(&val_ok.stdout).expect("valid report JSON");
    assert_eq!(val_report["is_valid"], Value::Bool(true));
    assert!(val_report["violations"].as_array().unwrap().is_empty());

    // Tamper plan (drop all sorties) -> validate must exit non-zero with structured violations.
    let mut bad_plan = plan_json.clone();
    bad_plan["sorties"] = Value::Array(Vec::new());
    let bad_plan_path = dir.join("bad_plan.json");
    fs::write(&bad_plan_path, serde_json::to_string(&bad_plan).unwrap()).unwrap();

    let val_bad = run_cli(&[
        "validate",
        "--input",
        input_path.to_str().unwrap(),
        "--plan",
        bad_plan_path.to_str().unwrap(),
    ]);
    assert_eq!(val_bad.status.code(), Some(1));
    let bad_report: Value =
        serde_json::from_slice(&val_bad.stdout).expect("structured violation JSON");
    assert_eq!(bad_report["is_valid"], Value::Bool(false));
    assert!(!bad_report["violations"].as_array().unwrap().is_empty());

    // Steep slope hazard: lower max_long_slope_pct below the 10% ramp grade -> both plan and validate fail.
    let mut hazard_input: Value =
        serde_json::from_str(&fs::read_to_string(&input_path).unwrap()).unwrap();
    hazard_input["robot"]["max_long_slope_pct"] = serde_json::json!(5.0);
    let hazard_path = dir.join("hazard_input.json");
    fs::write(&hazard_path, serde_json::to_string(&hazard_input).unwrap()).unwrap();

    let plan_hazard = run_cli(&["plan", "--input", hazard_path.to_str().unwrap()]);
    assert_eq!(plan_hazard.status.code(), Some(1));

    let val_hazard = run_cli(&["validate", "--input", hazard_path.to_str().unwrap()]);
    assert_eq!(val_hazard.status.code(), Some(1));
    let hazard_report: Value = serde_json::from_slice(&val_hazard.stdout).unwrap();
    assert_eq!(hazard_report["is_valid"], Value::Bool(false));
    assert_eq!(hazard_report["violations"][0]["code"], "SLOPE_EXCEEDED");
}

#[test]
fn simulate_energy_plan_csv_and_polyline_json() {
    let dir = TempDir::new("sim-energy");
    let plan_path = dir.join("plan.json");

    let plan_out = run_cli(&[
        "plan",
        "--preset",
        "small-ramp",
        "--output",
        plan_path.to_str().unwrap(),
    ]);
    assert!(
        plan_out.status.success(),
        "plan failed: {}",
        String::from_utf8_lossy(&plan_out.stderr)
    );

    // Simulate along planned mission -> CSV output.
    let csv_out = run_cli(&[
        "simulate-energy",
        "--preset",
        "small-ramp",
        "--plan",
        plan_path.to_str().unwrap(),
        "--format",
        "csv",
    ]);
    assert!(
        csv_out.status.success(),
        "simulate-energy csv failed: {}",
        String::from_utf8_lossy(&csv_out.stderr)
    );
    let csv_text = String::from_utf8(csv_out.stdout).unwrap();
    let mut lines = csv_text.lines();
    assert_eq!(
        lines.next(),
        Some("sortie_index,segment_index,segment_kind,cumulative_distance_m,cumulative_time_s,power_w,segment_energy_wh,cumulative_energy_wh,soc_pct,long_slope_pct,cross_slope_pct")
    );
    assert!(lines.count() >= 3, "expected multiple CSV energy samples");

    // Simulate along a 3-segment polyline (uphill 10%, flat 0%, downhill -10%) -> JSON output.
    let poly_path = dir.join("poly.json");
    let poly_json = serde_json::json!({
        "waypoints": [
            [0.0, 0.0, 0.0],
            [100.0, 0.0, 10.0],
            [200.0, 0.0, 10.0],
            [300.0, 0.0, 0.0]
        ],
        "speed_m_s": 1.2,
        "cross_slope_pct": 0.0
    });
    fs::write(&poly_path, serde_json::to_string(&poly_json).unwrap()).unwrap();

    let json_out = run_cli(&[
        "simulate-energy",
        "--polyline",
        poly_path.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        json_out.status.success(),
        "simulate-energy polyline failed: {}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let summary: Value = serde_json::from_slice(&json_out.stdout).unwrap();
    let samples = summary["samples"].as_array().unwrap();
    assert_eq!(samples.len(), 3);
    let e_up = samples[0]["segment_energy_wh"].as_f64().unwrap();
    let e_flat = samples[1]["segment_energy_wh"].as_f64().unwrap();
    let e_down = samples[2]["segment_energy_wh"].as_f64().unwrap();
    assert!(e_up > e_flat && e_flat > e_down && e_down > 0.0);

    // Steep polyline exceeding slope limit fails with exit code 1.
    let steep_path = dir.join("steep.json");
    fs::write(&steep_path, "[[0.0, 0.0, 0.0], [10.0, 0.0, 8.0]]").unwrap();
    let steep_out = run_cli(&["simulate-energy", "--polyline", steep_path.to_str().unwrap()]);
    assert_eq!(steep_out.status.code(), Some(1));
}

#[test]
fn export_geojson_contains_required_features_and_properties() {
    let geo_out = run_cli(&["export-geojson", "--preset", "small-ramp"]);
    assert!(
        geo_out.status.success(),
        "export-geojson failed: {}",
        String::from_utf8_lossy(&geo_out.stderr)
    );

    let fc: Value = serde_json::from_slice(&geo_out.stdout).expect("valid GeoJSON");
    assert_eq!(fc["type"], "FeatureCollection");
    let features = fc["features"].as_array().expect("features array");

    let mut has_dock = false;
    let mut has_headland = false;
    let mut has_row_scan = false;
    let mut has_headland_turn = false;
    let mut has_transit = false;

    for feat in features {
        assert_eq!(feat["type"], "Feature");
        let props = feat["properties"].as_object().expect("properties object");
        for key in ["sortie_index", "segment_kind", "energy_wh", "soc_pct", "slope_pct"] {
            assert!(props.contains_key(key), "missing property '{key}'");
        }
        let geom_type = feat["geometry"]["type"].as_str().unwrap();
        match props["segment_kind"].as_str().unwrap() {
            "Dock" => {
                assert_eq!(geom_type, "Point");
                has_dock = true;
            }
            "HeadlandBoundary" => {
                assert_eq!(geom_type, "Polygon");
                let ring = feat["geometry"]["coordinates"][0].as_array().unwrap();
                assert!(ring.len() >= 4);
                assert_eq!(ring.first(), ring.last(), "polygon ring must be closed");
                has_headland = true;
            }
            "RowScan" => {
                assert_eq!(geom_type, "LineString");
                has_row_scan = true;
            }
            "HeadlandTurn" => {
                assert_eq!(geom_type, "LineString");
                has_headland_turn = true;
            }
            "TransitFromDock" | "TransitToDock" => {
                assert_eq!(geom_type, "LineString");
                has_transit = true;
            }
            other => panic!("unexpected segment_kind '{other}'"),
        }
    }

    assert!(has_dock, "missing dock Point feature");
    assert!(has_headland, "missing headland Polygon feature");
    assert!(has_row_scan, "missing RowScan LineString features");
    assert!(has_headland_turn, "missing HeadlandTurn LineString features");
    assert!(has_transit, "missing dock transit LineString features");
}

#[test]
fn bench_synthetic_field_meets_optimization_and_validation_gates() {
    let out = run_cli(&[
        "bench",
        "--warmup",
        "0",
        "--rounds",
        "1",
        "--format",
        "json",
        "--check-gates",
    ]);
    assert!(
        out.status.success(),
        "bench --check-gates failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let report: Value = serde_json::from_slice(&out.stdout).expect("valid bench JSON");
    assert_eq!(report["row_count"], 100);
    assert_eq!(report["validation_ok"], Value::Bool(true));
    assert!(report["energy_reduction_pct"].as_f64().unwrap() >= 6.0);
    assert!(report["headland_energy_reduction_pct"].as_f64().unwrap() >= 20.0);
    assert!(report["headland_distance_reduction_pct"].as_f64().unwrap() >= 20.0);
    assert_eq!(report["optimized_fishtails"], 0);
    assert_eq!(report["gates"]["all_passed"], Value::Bool(true));
}

#[test]
fn fast_preview_plan_validate_geojson_and_bench_gates() {
    let dir = TempDir::new("fast-preview");
    let plan_path = dir.join("fast_plan.json");

    let plan_out = run_cli(&[
        "plan",
        "--preset",
        "small-ramp",
        "--fast",
        "--output",
        plan_path.to_str().unwrap(),
    ]);
    assert!(
        plan_out.status.success(),
        "plan --fast failed: {}",
        String::from_utf8_lossy(&plan_out.stderr)
    );

    let val_out = run_cli(&[
        "validate",
        "--preset",
        "small-ramp",
        "--plan",
        plan_path.to_str().unwrap(),
    ]);
    assert!(
        val_out.status.success(),
        "validate on fast plan failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&val_out.stdout),
        String::from_utf8_lossy(&val_out.stderr)
    );
    let val_report: Value = serde_json::from_slice(&val_out.stdout).expect("valid report JSON");
    assert_eq!(val_report["is_valid"], Value::Bool(true));
    assert!(val_report["violations"].as_array().unwrap().is_empty());

    let geo_out = run_cli(&["export-geojson", "--preset", "small-ramp", "--fast"]);
    assert!(
        geo_out.status.success(),
        "export-geojson --fast failed: {}",
        String::from_utf8_lossy(&geo_out.stderr)
    );
    let fc: Value = serde_json::from_slice(&geo_out.stdout).expect("valid GeoJSON");
    assert_eq!(fc["type"], "FeatureCollection");
    assert!(!fc["features"].as_array().unwrap().is_empty());

    let bench_out = run_cli(&[
        "bench",
        "--fast",
        "--warmup",
        "0",
        "--rounds",
        "1",
        "--format",
        "json",
        "--check-gates",
    ]);
    assert!(
        bench_out.status.success(),
        "bench --fast --check-gates failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&bench_out.stdout),
        String::from_utf8_lossy(&bench_out.stderr)
    );
    let report: Value = serde_json::from_slice(&bench_out.stdout).expect("valid bench JSON");
    assert_eq!(report["fast_preview"], Value::Bool(true));
    assert_eq!(report["row_count"], 100);
    assert_eq!(report["validation_ok"], Value::Bool(true));
    assert!(report["energy_reduction_pct"].as_f64().unwrap() >= 6.0);
    assert!(report["headland_energy_reduction_pct"].as_f64().unwrap() >= 20.0);
    assert!(report["headland_distance_reduction_pct"].as_f64().unwrap() >= 20.0);
    assert_eq!(report["optimized_fishtails"], 0);
    assert_eq!(report["gates"]["all_passed"], Value::Bool(true));
}

#[test]
fn simulate_energy_honors_robot_override_and_safety_margin() {
    let dir = TempDir::new("sim-robot-override");
    let plan_path = dir.join("plan.json");
    let heavy_robot_path = dir.join("heavy_robot.json");
    let poly_path = dir.join("uphill.json");
    let margin_robot_path = dir.join("margin_robot.json");

    let plan_out = run_cli(&[
        "plan",
        "--preset",
        "small-ramp",
        "--output",
        plan_path.to_str().unwrap(),
    ]);
    assert!(
        plan_out.status.success(),
        "plan failed: {}",
        String::from_utf8_lossy(&plan_out.stderr)
    );

    let base_sim = run_cli(&[
        "simulate-energy",
        "--preset",
        "small-ramp",
        "--plan",
        plan_path.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        base_sim.status.success(),
        "base simulate-energy failed: {}",
        String::from_utf8_lossy(&base_sim.stderr)
    );
    let base_json: Value = serde_json::from_slice(&base_sim.stdout).expect("base sim JSON");

    // Double robot mass on the exact same saved plan -> traction energy must increase substantially.
    let heavy_robot = serde_json::json!({
        "mass_kg": 640.0
    });
    fs::write(&heavy_robot_path, serde_json::to_string(&heavy_robot).unwrap()).unwrap();

    let heavy_sim = run_cli(&[
        "simulate-energy",
        "--preset",
        "small-ramp",
        "--plan",
        plan_path.to_str().unwrap(),
        "--robot",
        heavy_robot_path.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        heavy_sim.status.success(),
        "heavy simulate-energy failed: {}",
        String::from_utf8_lossy(&heavy_sim.stderr)
    );
    let heavy_json: Value = serde_json::from_slice(&heavy_sim.stdout).expect("heavy sim JSON");

    let base_wh = base_json["total_energy_wh"].as_f64().unwrap();
    let plan_json: Value =
        serde_json::from_str(&fs::read_to_string(&plan_path).unwrap()).expect("plan JSON");
    let planned_wh = plan_json["total_energy_wh"].as_f64().unwrap();
    let rel_diff = (base_wh - planned_wh).abs() / planned_wh;
    assert!(
        rel_diff < 0.01,
        "re-integrated base energy must match planned energy (incl. dock corridor scrub): planned={planned_wh:.3} Wh, sim={base_wh:.3} Wh"
    );

    let heavy_wh = heavy_json["total_energy_wh"].as_f64().unwrap();
    assert!(
        heavy_wh > base_wh * 1.25,
        "doubling mass on an existing plan must increase simulated energy: base={base_wh:.3} Wh, heavy={heavy_wh:.3} Wh"
    );
    assert!(
        heavy_json["min_soc_pct"].as_f64().unwrap() < base_json["min_soc_pct"].as_f64().unwrap(),
        "heavier robot must yield lower min_soc_pct"
    );

    // Verify skid-steer (R_min = 0) plan re-integration matches core including pivot angle + spin aux.
    let skid_input_path = dir.join("skid_input.json");
    let skid_plan_path = dir.join("skid_plan.json");
    let emit_out = run_cli(&[
        "plan",
        "--preset",
        "small-ramp",
        "--emit-input",
        "--output",
        skid_input_path.to_str().unwrap(),
    ]);
    assert!(emit_out.status.success());
    let mut skid_input: Value =
        serde_json::from_str(&fs::read_to_string(&skid_input_path).unwrap()).unwrap();
    skid_input["robot"]["min_turn_radius_m"] = serde_json::json!(0.0);
    fs::write(&skid_input_path, serde_json::to_string(&skid_input).unwrap()).unwrap();
    let skid_plan_out = run_cli(&[
        "plan",
        "--input",
        skid_input_path.to_str().unwrap(),
        "--output",
        skid_plan_path.to_str().unwrap(),
    ]);
    assert!(
        skid_plan_out.status.success(),
        "skid-steer plan failed: {}",
        String::from_utf8_lossy(&skid_plan_out.stderr)
    );
    let skid_sim_out = run_cli(&[
        "simulate-energy",
        "--input",
        skid_input_path.to_str().unwrap(),
        "--plan",
        skid_plan_path.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        skid_sim_out.status.success(),
        "skid-steer simulate-energy failed: {}",
        String::from_utf8_lossy(&skid_sim_out.stderr)
    );
    let skid_plan_json: Value =
        serde_json::from_str(&fs::read_to_string(&skid_plan_path).unwrap()).unwrap();
    let skid_sim_json: Value = serde_json::from_slice(&skid_sim_out.stdout).unwrap();
    let skid_planned_wh = skid_plan_json["total_energy_wh"].as_f64().unwrap();
    let skid_sim_wh = skid_sim_json["total_energy_wh"].as_f64().unwrap();
    let skid_rel_diff = (skid_sim_wh - skid_planned_wh).abs() / skid_planned_wh;
    assert!(
        skid_rel_diff < 0.01,
        "skid-steer re-integration must match planned energy (incl. pivot scrub & spin aux): planned={skid_planned_wh:.3} Wh, sim={skid_sim_wh:.3} Wh"
    );

    // Verify polyline simulation applies safety_margin identically to sub-pathplan-core.
    fs::write(&poly_path, "[[0.0, 0.0, 0.0], [100.0, 0.0, 10.0]]").unwrap();
    let margin_robot = serde_json::json!({
        "battery_wh": 500.0,
        "safety_margin": 1.5
    });
    fs::write(
        &margin_robot_path,
        serde_json::to_string(&margin_robot).unwrap(),
    )
    .unwrap();

    let poly_sim = run_cli(&[
        "simulate-energy",
        "--polyline",
        poly_path.to_str().unwrap(),
        "--robot",
        margin_robot_path.to_str().unwrap(),
        "--format",
        "json",
    ]);
    assert!(
        poly_sim.status.success(),
        "polyline simulate-energy failed: {}",
        String::from_utf8_lossy(&poly_sim.stderr)
    );
    let poly_json: Value = serde_json::from_slice(&poly_sim.stdout).expect("polyline sim JSON");
    let total_wh = poly_json["total_energy_wh"].as_f64().unwrap();
    let expected_soc = 100.0 * (1.0 - (total_wh * 1.5) / 500.0);
    let actual_soc = poly_json["min_soc_pct"].as_f64().unwrap();
    assert!(
        (actual_soc - expected_soc).abs() < 1e-3,
        "polyline SoC must apply safety_margin: expected={expected_soc:.4}%, actual={actual_soc:.4}%"
    );
    assert_eq!(poly_json["safety_margin"].as_f64().unwrap(), 1.5);
}

#[test]
fn bench_custom_rows_and_parallel_batch_throughput() {
    let rows_out = run_cli(&[
        "bench",
        "--rows",
        "300",
        "--warmup",
        "0",
        "--rounds",
        "1",
        "--format",
        "json",
    ]);
    assert!(
        rows_out.status.success(),
        "bench --rows 300 failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&rows_out.stdout),
        String::from_utf8_lossy(&rows_out.stderr)
    );
    let rows_report: Value = serde_json::from_slice(&rows_out.stdout).expect("valid rows JSON");
    assert_eq!(rows_report["row_count"], 300);
    assert_eq!(rows_report["batch_size"], 1);
    assert_eq!(rows_report["validation_ok"], Value::Bool(true));
    assert!(rows_report["solver_latency_ms"].as_f64().unwrap() > 0.0);

    let batch_out = run_cli(&[
        "bench",
        "--batch",
        "4",
        "--warmup",
        "0",
        "--rounds",
        "1",
        "--format",
        "json",
    ]);
    assert!(
        batch_out.status.success(),
        "bench --batch 4 failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&batch_out.stdout),
        String::from_utf8_lossy(&batch_out.stderr)
    );
    let batch_report: Value = serde_json::from_slice(&batch_out.stdout).expect("valid batch JSON");
    assert_eq!(batch_report["row_count"], 100);
    assert_eq!(batch_report["batch_size"], 4);
    assert_eq!(batch_report["validation_ok"], Value::Bool(true));
    assert!(batch_report["solver_latency_ms"].as_f64().unwrap() > 0.0);
    assert!(batch_report["per_field_latency_ms"].as_f64().unwrap() > 0.0);
    assert!(batch_report["throughput_fields_per_s"].as_f64().unwrap() > 0.0);
}

#[test]
fn simulate_energy_rejects_malformed_dem_and_skid_steer_pivot_hazard() {
    let dir = TempDir::new("sim-dem-and-skid-hazard");
    let input_path = dir.join("input.json");
    let plan_path = dir.join("plan.json");
    let bad_dem_input_path = dir.join("bad_dem_input.json");
    let skid_dem_input_path = dir.join("skid_dem_input.json");
    let skid_plan_path = dir.join("skid_plan.json");
    let strict_robot_path = dir.join("strict_robot.json");

    let emit_out = run_cli(&[
        "plan",
        "--preset",
        "small-ramp",
        "--emit-input",
        "--output",
        input_path.to_str().unwrap(),
    ]);
    assert!(emit_out.status.success());

    let plan_out = run_cli(&[
        "plan",
        "--input",
        input_path.to_str().unwrap(),
        "--output",
        plan_path.to_str().unwrap(),
    ]);
    assert!(plan_out.status.success());

    // 1. Malformed DEM (elevations_m length != rows * cols) must fail cleanly (no panic).
    let mut bad_input: Value =
        serde_json::from_str(&fs::read_to_string(&input_path).unwrap()).unwrap();
    bad_input["config"]["dem"] = serde_json::json!({
        "origin_east_m": 0.0,
        "origin_north_m": 0.0,
        "cell_size_m": 5.0,
        "cols": 3,
        "rows": 3,
        "elevations_m": [0.0, 1.0]
    });
    fs::write(
        &bad_dem_input_path,
        serde_json::to_string(&bad_input).unwrap(),
    )
    .unwrap();

    let bad_sim = run_cli(&[
        "simulate-energy",
        "--input",
        bad_dem_input_path.to_str().unwrap(),
        "--plan",
        plan_path.to_str().unwrap(),
    ]);
    assert_eq!(bad_sim.status.code(), Some(1));
    let stderr_str = String::from_utf8_lossy(&bad_sim.stderr);
    assert!(
        stderr_str.contains("DEM"),
        "expected clean DEM validation error, got: {stderr_str}"
    );

    // 2. Skid-steer pivot cross-slope hazard: rows run N-S on a 10% northward slope (0% cross-slope
    // along rows, 10% cross-slope during 90-deg skid-steer pivot). Simulating the saved plan with
    // a stricter robot (max_cross_slope_pct = 8%) must fail cleanly with a slope hazard.
    let mut skid_input: Value =
        serde_json::from_str(&fs::read_to_string(&input_path).unwrap()).unwrap();
    skid_input["robot"]["min_turn_radius_m"] = serde_json::json!(0.0);
    skid_input["robot"]["max_cross_slope_pct"] = serde_json::json!(18.0);
    let cols = 12usize;
    let rows = 22usize;
    let mut elevs = Vec::with_capacity(cols * rows);
    for r in 0..rows {
        let y = (r as f64) * 5.0;
        for _c in 0..cols {
            elevs.push((0.10 * y) as f32);
        }
    }
    skid_input["config"]["dem"] = serde_json::json!({
        "origin_east_m": 0.0,
        "origin_north_m": 0.0,
        "cell_size_m": 5.0,
        "cols": cols,
        "rows": rows,
        "elevations_m": elevs
    });
    fs::write(
        &skid_dem_input_path,
        serde_json::to_string(&skid_input).unwrap(),
    )
    .unwrap();

    let skid_plan_out = run_cli(&[
        "plan",
        "--input",
        skid_dem_input_path.to_str().unwrap(),
        "--output",
        skid_plan_path.to_str().unwrap(),
    ]);
    assert!(
        skid_plan_out.status.success(),
        "skid-steer DEM plan failed: {}",
        String::from_utf8_lossy(&skid_plan_out.stderr)
    );

    let strict_robot = serde_json::json!({
        "min_turn_radius_m": 0.0,
        "max_cross_slope_pct": 8.0
    });
    fs::write(
        &strict_robot_path,
        serde_json::to_string(&strict_robot).unwrap(),
    )
    .unwrap();

    let pivot_hazard_sim = run_cli(&[
        "simulate-energy",
        "--input",
        skid_dem_input_path.to_str().unwrap(),
        "--plan",
        skid_plan_path.to_str().unwrap(),
        "--robot",
        strict_robot_path.to_str().unwrap(),
    ]);
    assert_eq!(
        pivot_hazard_sim.status.code(),
        Some(1),
        "expected skid-steer pivot cross-slope hazard rejection"
    );
    let hazard_stderr = String::from_utf8_lossy(&pivot_hazard_sim.stderr);
    assert!(
        hazard_stderr.contains("slope hazard"),
        "expected slope hazard message, got: {hazard_stderr}"
    );
}

#[test]
fn unknown_subcommand_exits_with_usage_code() {
    let out = run_cli(&["does-not-exist"]);
    assert_eq!(out.status.code(), Some(2));
}
