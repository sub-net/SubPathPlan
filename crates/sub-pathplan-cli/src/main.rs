//! `sub-pathplan` CLI: plan, validate, simulate-energy, export-geojson, bench.

mod geojson;
mod presets;

use std::env;
use std::fs;
use std::hint::black_box;
use std::io::{self, Read, Write};
use std::process;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use sub_pathplan_core::{
    evaluate_segment_energy, plan_mission, plan_missions_batch, simulate_mission_energy,
    synthetic_benchmark_field, synthetic_field_with_rows, validate_mission, EnergySample,
    MissionInput, MissionPlan, PlanError, PlannerConfig, RobotProfile, RoutingStrategy,
    SegmentHazard, SegmentKind, ValidationReport, ValidationViolation, CRATE_VERSION,
};

const HELP_ROOT: &str = "\
sub-pathplan — Slope-energy and battery-aware field coverage path planner

Usage:
  sub-pathplan <subcommand> [options]

Subcommands:
  plan             Plan a multi-sortie mission from JSON input or a synthetic preset
  validate         Validate a mission input and/or planned output against safety invariants
  simulate-energy  Simulate segment-by-segment power (W), energy (Wh), and SoC (%) curve
  export-geojson   Export a mission plan to a GeoJSON FeatureCollection
  bench            Run the 12.7 ha (100-row) sloped-field benchmark against naive routing

Global options:
  -h, --help       Show help for sub-pathplan or a subcommand
  -V, --version    Print version
";

const HELP_PLAN: &str = "\
Usage:
  sub-pathplan plan [INPUT.json] [--input <FILE>] [--preset <NAME>] [--synthetic]
                    [--strategy <optimized|naive>] [--fast] [--emit-input]
                    [--output <FILE>] [--compact]

Options:
  -i, --input <FILE>     MissionInput JSON file ('-' for stdin)
  --preset <NAME>        Built-in synthetic field preset (synthetic-12ha, small-ramp)
  --synthetic            Shorthand for --preset synthetic-12ha
  --strategy <NAME>      Override routing strategy (optimized, naive)
  --fast                 Apply fast-preview preset (coarser sampling, sub-ms previews)
  --emit-input           Emit resolved MissionInput JSON instead of planning
  -o, --output <FILE>    Write output to FILE instead of stdout
  --compact              Emit compact single-line JSON
";

const HELP_VALIDATE: &str = "\
Usage:
  sub-pathplan validate [FILE.json] [--input <FILE>] [--preset <NAME>] [--synthetic]
                        [--plan <FILE>] [--output <FILE>] [--compact]

Options:
  -i, --input <FILE>     MissionInput JSON file ('-' for stdin)
  --preset <NAME>        Built-in synthetic field preset (synthetic-12ha, small-ramp)
  --synthetic            Shorthand for --preset synthetic-12ha
  -p, --plan <FILE>      MissionPlan JSON file to validate against input (or standalone)
  -o, --output <FILE>    Write ValidationReport JSON to FILE instead of stdout
  --compact              Emit compact single-line JSON

Exit status:
  0 when all invariants pass; 1 when any invariant violation or planning error occurs.
";

const HELP_SIMULATE_ENERGY: &str = "\
Usage:
  sub-pathplan simulate-energy [FILE.json] [--plan <FILE>] [--input <FILE>]
                               [--preset <NAME>] [--synthetic] [--polyline <FILE>]
                               [--robot <FILE>] [--speed <M_S>] [--cross-slope <PCT>]
                               [--format <json|csv>] [--output <FILE>] [--compact]

Options:
  -p, --plan <FILE>      MissionPlan JSON file
  -i, --input <FILE>     MissionInput JSON file (provides robot/config, or planned if --plan omitted)
  --preset <NAME>        Built-in synthetic field preset (synthetic-12ha, small-ramp)
  --synthetic            Shorthand for --preset synthetic-12ha
  --polyline <FILE>      Polyline JSON file (object with waypoints, RowPolyline, or [[x,y,z],...])
  --robot <FILE>         RobotProfile JSON override
  --speed <M_S>          Travel speed override in m/s (polyline mode)
  --cross-slope <PCT>    Lateral cross-slope override in % (polyline mode)
  -f, --format <FMT>     Output format: json (default) or csv
  -o, --output <FILE>    Write output to FILE instead of stdout
  --compact              Emit compact single-line JSON
";

const HELP_EXPORT_GEOJSON: &str = "\
Usage:
  sub-pathplan export-geojson [FILE.json] [--input <FILE>] [--preset <NAME>] [--synthetic]
                              [--plan <FILE>] [--strategy <optimized|naive>] [--fast]
                              [--output <FILE>] [--compact]

Options:
  -i, --input <FILE>     MissionInput JSON file ('-' for stdin)
  --preset <NAME>        Built-in synthetic field preset (synthetic-12ha, small-ramp)
  --synthetic            Shorthand for --preset synthetic-12ha
  -p, --plan <FILE>      MissionPlan JSON file (when omitted, plans from input/preset)
  --strategy <NAME>      Override routing strategy when planning (optimized, naive)
  --fast                 Apply fast-preview preset when planning
  -o, --output <FILE>    Write GeoJSON FeatureCollection to FILE instead of stdout
  --compact              Emit compact single-line JSON
";

const HELP_BENCH: &str = "\
Usage:
  sub-pathplan bench [--rows <N>] [--batch <K>] [--fast] [--warmup <N>] [--rounds <N>]
                     [--check-gates] [--max-latency-ms <MS>] [--format <text|json>]
                     [--output <FILE>] [--compact]

Options:
  --rows <N>             Number of rows in synthetic sloped field (default: 100)
  --batch <K>            Number of fields per batch via plan_missions_batch (default: 1)
  --fast                 Benchmark fast-preview preset (with_fast_preview)
  --warmup <N>           Warmup runs before timing (default: 1)
  --rounds <N>           Timed rounds for median solver latency (default: 5)
  --check-gates          Exit non-zero if DoD benchmark gates fail
  --max-latency-ms <MS>  Override latency threshold in ms (default: 50.0 in release)
  -f, --format <FMT>     Output format: text (default) or json
  -o, --output <FILE>    Write output to FILE instead of stdout
  --compact              Emit compact single-line JSON
";

#[derive(Debug)]
struct CliError {
    code: i32,
    message: String,
}

impl CliError {
    fn runtime(msg: impl Into<String>) -> Self {
        Self {
            code: 1,
            message: msg.into(),
        }
    }

    fn usage(msg: impl Into<String>) -> Self {
        Self {
            code: 2,
            message: msg.into(),
        }
    }
}

fn main() {
    let mut args = env::args().skip(1);
    let Some(cmd) = args.next() else {
        eprint!("{HELP_ROOT}");
        process::exit(2);
    };
    let rest: Vec<String> = args.collect();

    let result = match cmd.as_str() {
        "-h" | "--help" | "help" => {
            if let Some(sub) = rest.first() {
                print_subcommand_help(sub)
            } else {
                print!("{HELP_ROOT}");
                Ok(())
            }
        }
        "-V" | "--version" => {
            println!("sub-pathplan {CRATE_VERSION}");
            Ok(())
        }
        "plan" => cmd_plan(&rest),
        "validate" => cmd_validate(&rest),
        "simulate-energy" => cmd_simulate_energy(&rest),
        "export-geojson" => cmd_export_geojson(&rest),
        "bench" => cmd_bench(&rest),
        other => Err(CliError::usage(format!(
            "unknown subcommand '{other}' (run 'sub-pathplan --help')"
        ))),
    };

    if let Err(err) = result {
        if !err.message.is_empty() {
            let _ = writeln!(io::stderr(), "sub-pathplan: {}", err.message);
        }
        process::exit(err.code);
    }
}

fn print_subcommand_help(sub: &str) -> Result<(), CliError> {
    match sub {
        "plan" => print!("{HELP_PLAN}"),
        "validate" => print!("{HELP_VALIDATE}"),
        "simulate-energy" => print!("{HELP_SIMULATE_ENERGY}"),
        "export-geojson" => print!("{HELP_EXPORT_GEOJSON}"),
        "bench" => print!("{HELP_BENCH}"),
        other => {
            return Err(CliError::usage(format!("unknown subcommand '{other}'")));
        }
    }
    Ok(())
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, CliError> {
    *i += 1;
    if *i >= args.len() {
        return Err(CliError::usage(format!("missing value for {flag}")));
    }
    Ok(args[*i].as_str())
}

fn read_text(path: &str) -> Result<String, CliError> {
    if path == "-" {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| CliError::runtime(format!("failed reading stdin: {e}")))?;
        Ok(buf)
    } else {
        fs::read_to_string(path)
            .map_err(|e| CliError::runtime(format!("failed reading '{path}': {e}")))
    }
}

fn write_text(path: Option<&str>, content: &str) -> Result<(), CliError> {
    match path {
        Some(p) if p != "-" => fs::write(p, content)
            .map_err(|e| CliError::runtime(format!("failed writing '{p}': {e}"))),
        _ => {
            let mut stdout = io::stdout().lock();
            stdout
                .write_all(content.as_bytes())
                .and_then(|()| {
                    if !content.ends_with('\n') {
                        stdout.write_all(b"\n")
                    } else {
                        Ok(())
                    }
                })
                .map_err(|e| CliError::runtime(format!("failed writing stdout: {e}")))
        }
    }
}

fn serialize_json<T: Serialize>(value: &T, compact: bool) -> Result<String, CliError> {
    let encoded = if compact {
        serde_json::to_string(value)
    } else {
        serde_json::to_string_pretty(value)
    };
    encoded.map_err(|e| CliError::runtime(format!("failed serializing JSON: {e}")))
}

fn parse_strategy(s: &str) -> Result<RoutingStrategy, CliError> {
    match s {
        "optimized" => Ok(RoutingStrategy::Optimized),
        "naive" | "naive-sequential-fishtail" => Ok(RoutingStrategy::NaiveSequentialFishtail),
        other => Err(CliError::usage(format!(
            "unknown strategy '{other}'; expected 'optimized' or 'naive'"
        ))),
    }
}

fn load_mission_input(
    input_path: Option<&str>,
    preset: Option<&str>,
) -> Result<MissionInput, CliError> {
    match (input_path, preset) {
        (Some(_), Some(_)) => Err(CliError::usage(
            "specify either --input or --preset/--synthetic, not both",
        )),
        (Some(path), None) => {
            let text = read_text(path)?;
            serde_json::from_str(&text)
                .map_err(|e| CliError::runtime(format!("invalid MissionInput JSON '{path}': {e}")))
        }
        (None, Some(name)) => presets::load_preset(name).map_err(CliError::usage),
        (None, None) => Err(CliError::usage(
            "missing mission input: pass --input <FILE> or --preset <NAME>",
        )),
    }
}

fn load_mission_plan(path: &str) -> Result<MissionPlan, CliError> {
    let text = read_text(path)?;
    serde_json::from_str(&text)
        .map_err(|e| CliError::runtime(format!("invalid MissionPlan JSON '{path}': {e}")))
}

fn load_robot_profile(path: &str) -> Result<RobotProfile, CliError> {
    let text = read_text(path)?;
    serde_json::from_str(&text)
        .map_err(|e| CliError::runtime(format!("invalid RobotProfile JSON '{path}': {e}")))
}

// ---------------------------------------------------------------------------
// 1. plan
// ---------------------------------------------------------------------------

fn cmd_plan(args: &[String]) -> Result<(), CliError> {
    let mut input_path: Option<String> = None;
    let mut preset: Option<String> = None;
    let mut strategy_override: Option<RoutingStrategy> = None;
    let mut fast = false;
    let mut output_path: Option<String> = None;
    let mut compact = false;
    let mut emit_input = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print!("{HELP_PLAN}");
                return Ok(());
            }
            "-i" | "--input" => input_path = Some(next_val(args, &mut i, "--input")?.to_string()),
            "--preset" => preset = Some(next_val(args, &mut i, "--preset")?.to_string()),
            "--synthetic" => preset = Some(String::from("synthetic-12ha")),
            "--strategy" => {
                strategy_override = Some(parse_strategy(next_val(args, &mut i, "--strategy")?)?);
            }
            "--fast" => fast = true,
            "--emit-input" => emit_input = true,
            "-o" | "--output" => output_path = Some(next_val(args, &mut i, "--output")?.to_string()),
            "--compact" => compact = true,
            arg if arg.starts_with('-') && arg != "-" => {
                return Err(CliError::usage(format!("unknown option '{arg}' for plan")));
            }
            positional => {
                if input_path.is_some() {
                    return Err(CliError::usage(format!(
                        "unexpected positional argument '{positional}'"
                    )));
                }
                input_path = Some(positional.to_string());
            }
        }
        i += 1;
    }

    let mut input = load_mission_input(input_path.as_deref(), preset.as_deref())?;
    if fast {
        input.config = input.config.with_fast_preview();
    }
    if let Some(strategy) = strategy_override {
        input.config.strategy = strategy;
    }

    if emit_input {
        let json = serialize_json(&input, compact)?;
        return write_text(output_path.as_deref(), &json);
    }

    let plan = plan_mission(
        &input.rows,
        &input.headland_boundary,
        input.dock_xyz_m,
        &input.robot,
        &input.config,
    )
    .map_err(|e| CliError::runtime(format!("planning failed: {e}")))?;

    let json = serialize_json(&plan, compact)?;
    write_text(output_path.as_deref(), &json)
}

// ---------------------------------------------------------------------------
// 2. validate
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct MissionBundle {
    input: MissionInput,
    plan: MissionPlan,
}

fn cmd_validate(args: &[String]) -> Result<(), CliError> {
    let mut input_path: Option<String> = None;
    let mut preset: Option<String> = None;
    let mut plan_path: Option<String> = None;
    let mut positional_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut compact = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print!("{HELP_VALIDATE}");
                return Ok(());
            }
            "-i" | "--input" => input_path = Some(next_val(args, &mut i, "--input")?.to_string()),
            "--preset" => preset = Some(next_val(args, &mut i, "--preset")?.to_string()),
            "--synthetic" => preset = Some(String::from("synthetic-12ha")),
            "-p" | "--plan" => plan_path = Some(next_val(args, &mut i, "--plan")?.to_string()),
            "-o" | "--output" => output_path = Some(next_val(args, &mut i, "--output")?.to_string()),
            "--compact" => compact = true,
            arg if arg.starts_with('-') && arg != "-" => {
                return Err(CliError::usage(format!(
                    "unknown option '{arg}' for validate"
                )));
            }
            positional => {
                if positional_path.is_none() && input_path.is_none() {
                    positional_path = Some(positional.to_string());
                } else if plan_path.is_none() {
                    plan_path = Some(positional.to_string());
                } else {
                    return Err(CliError::usage(format!(
                        "unexpected positional argument '{positional}'"
                    )));
                }
            }
        }
        i += 1;
    }

    if input_path.is_some() && preset.is_some() {
        return Err(CliError::usage(
            "specify either --input or --preset/--synthetic, not both",
        ));
    }

    let report = if let Some(pos) = positional_path.as_deref() {
        if let Some(pp) = plan_path.as_deref() {
            let inp = load_mission_input(Some(pos), None)?;
            let plan = load_mission_plan(pp)?;
            validate_input_and_plan(&inp, &plan)
        } else {
            let text = read_text(pos)?;
            if let Ok(bundle) = serde_json::from_str::<MissionBundle>(&text) {
                validate_input_and_plan(&bundle.input, &bundle.plan)
            } else if let Ok(inp) = serde_json::from_str::<MissionInput>(&text) {
                validate_input_only(&inp)
            } else if let Ok(plan) = serde_json::from_str::<MissionPlan>(&text) {
                validate_plan_standalone(&plan)
            } else {
                return Err(CliError::runtime(format!(
                    "could not parse '{pos}' as MissionInput, MissionPlan, or {{input, plan}} bundle"
                )));
            }
        }
    } else if input_path.is_some() || preset.is_some() {
        let inp = load_mission_input(input_path.as_deref(), preset.as_deref())?;
        if let Some(pp) = plan_path.as_deref() {
            let plan = load_mission_plan(pp)?;
            validate_input_and_plan(&inp, &plan)
        } else {
            validate_input_only(&inp)
        }
    } else if let Some(pp) = plan_path.as_deref() {
        let plan = load_mission_plan(pp)?;
        validate_plan_standalone(&plan)
    } else {
        return Err(CliError::usage(
            "missing input: pass --input <FILE>, --plan <FILE>, or --preset <NAME>",
        ));
    };

    let json = serialize_json(&report, compact)?;
    write_text(output_path.as_deref(), &json)?;

    if !report.is_valid {
        return Err(CliError::runtime(format!(
            "validation failed with {} violation(s)",
            report.violations.len()
        )));
    }
    Ok(())
}

fn validate_input_and_plan(input: &MissionInput, plan: &MissionPlan) -> ValidationReport {
    let mut violations = Vec::new();
    if let Err(err) = input.robot.validate() {
        violations.push(plan_error_to_violation(&err));
    }
    let core_report = validate_mission(
        &input.rows,
        &input.headland_boundary,
        input.dock_xyz_m,
        &input.robot,
        &input.config,
        plan,
    );
    violations.extend(core_report.violations);
    ValidationReport {
        is_valid: violations.is_empty(),
        violations,
    }
}

fn validate_input_only(input: &MissionInput) -> ValidationReport {
    if let Err(err) = input.robot.validate() {
        return ValidationReport {
            is_valid: false,
            violations: vec![plan_error_to_violation(&err)],
        };
    }
    match plan_mission(
        &input.rows,
        &input.headland_boundary,
        input.dock_xyz_m,
        &input.robot,
        &input.config,
    ) {
        Ok(plan) => validate_mission(
            &input.rows,
            &input.headland_boundary,
            input.dock_xyz_m,
            &input.robot,
            &input.config,
            &plan,
        ),
        Err(err) => ValidationReport {
            is_valid: false,
            violations: vec![plan_error_to_violation(&err)],
        },
    }
}

fn validate_plan_standalone(plan: &MissionPlan) -> ValidationReport {
    let mut violations = Vec::new();

    if plan.sorties.is_empty() {
        violations.push(ValidationViolation {
            code: String::from("EMPTY_PLAN"),
            sortie_index: None,
            segment_index: None,
            row_id: None,
            message: String::from("mission plan contains zero sorties"),
        });
    }

    let summary_vals = [
        plan.total_distance_m,
        plan.productive_distance_m,
        plan.headland_distance_m,
        plan.total_energy_wh,
        plan.total_duration_s,
        plan.field_efficiency_pct,
    ];
    if summary_vals.iter().any(|v| !v.is_finite() || *v < 0.0) {
        violations.push(ValidationViolation {
            code: String::from("INVALID_SUMMARY_METRIC"),
            sortie_index: None,
            segment_index: None,
            row_id: None,
            message: String::from("mission summary contains non-finite or negative metric"),
        });
    }

    for (expected_idx, sortie) in plan.sorties.iter().enumerate() {
        if sortie.sortie_index != expected_idx as u32 {
            violations.push(ValidationViolation {
                code: String::from("SORTIE_INDEX_MISMATCH"),
                sortie_index: Some(sortie.sortie_index),
                segment_index: None,
                row_id: None,
                message: format!(
                    "expected sortie_index {expected_idx}, found {}",
                    sortie.sortie_index
                ),
            });
        }
        if sortie.segments.is_empty() {
            violations.push(ValidationViolation {
                code: String::from("EMPTY_SORTIE"),
                sortie_index: Some(sortie.sortie_index),
                segment_index: None,
                row_id: None,
                message: String::from("sortie contains zero segments"),
            });
            continue;
        }

        if sortie.segments.first().map(|s| s.kind) != Some(SegmentKind::TransitFromDock)
            || sortie.segments.last().map(|s| s.kind) != Some(SegmentKind::TransitToDock)
        {
            violations.push(ValidationViolation {
                code: String::from("SORTIE_DOCK_BOUNDARY"),
                sortie_index: Some(sortie.sortie_index),
                segment_index: None,
                row_id: None,
                message: String::from(
                    "sortie must start with TransitFromDock and end with TransitToDock",
                ),
            });
        }

        if !sortie.min_soc_pct.is_finite() || !(0.0..=100.0).contains(&sortie.min_soc_pct) {
            violations.push(ValidationViolation {
                code: String::from("SOC_OUT_OF_RANGE"),
                sortie_index: Some(sortie.sortie_index),
                segment_index: None,
                row_id: None,
                message: format!("sortie min_soc_pct {} is outside [0, 100]", sortie.min_soc_pct),
            });
        }

        for (seg_idx, seg) in sortie.segments.iter().enumerate() {
            if seg.waypoints.len() < 2 {
                violations.push(ValidationViolation {
                    code: String::from("SHORT_SEGMENT"),
                    sortie_index: Some(sortie.sortie_index),
                    segment_index: Some(seg_idx),
                    row_id: seg.row_id,
                    message: String::from("segment has fewer than 2 waypoints"),
                });
            }
            if !seg.distance_m.is_finite()
                || seg.distance_m < 0.0
                || !seg.duration_s.is_finite()
                || seg.duration_s < 0.0
                || !seg.energy_wh.is_finite()
                || seg.energy_wh < 0.0
            {
                violations.push(ValidationViolation {
                    code: String::from("INVALID_SEGMENT_METRIC"),
                    sortie_index: Some(sortie.sortie_index),
                    segment_index: Some(seg_idx),
                    row_id: seg.row_id,
                    message: String::from("segment contains negative or non-finite metric"),
                });
            }
            if !seg.start_soc_pct.is_finite()
                || !seg.end_soc_pct.is_finite()
                || seg.end_soc_pct < 0.0
                || seg.start_soc_pct > 100.01
            {
                violations.push(ValidationViolation {
                    code: String::from("INVALID_SEGMENT_SOC"),
                    sortie_index: Some(sortie.sortie_index),
                    segment_index: Some(seg_idx),
                    row_id: seg.row_id,
                    message: format!(
                        "segment SoC out of range: start={:.2}%, end={:.2}%",
                        seg.start_soc_pct, seg.end_soc_pct
                    ),
                });
            }
        }
    }

    ValidationReport {
        is_valid: violations.is_empty(),
        violations,
    }
}

fn plan_error_to_violation(err: &PlanError) -> ValidationViolation {
    match err {
        PlanError::InvalidInput(_) => ValidationViolation {
            code: String::from("INVALID_INPUT"),
            sortie_index: None,
            segment_index: None,
            row_id: None,
            message: err.to_string(),
        },
        PlanError::EmptyField => ValidationViolation {
            code: String::from("EMPTY_FIELD"),
            sortie_index: None,
            segment_index: None,
            row_id: None,
            message: err.to_string(),
        },
        PlanError::DuplicateRowId { row_id } => ValidationViolation {
            code: String::from("DUPLICATE_ROW_ID"),
            sortie_index: None,
            segment_index: None,
            row_id: Some(*row_id),
            message: err.to_string(),
        },
        PlanError::InvalidRowGeometry { row_id, .. } => ValidationViolation {
            code: String::from("INVALID_ROW_GEOMETRY"),
            sortie_index: None,
            segment_index: None,
            row_id: Some(*row_id),
            message: err.to_string(),
        },
        PlanError::InvalidHeadlandBoundary(_) => ValidationViolation {
            code: String::from("INVALID_HEADLAND_BOUNDARY"),
            sortie_index: None,
            segment_index: None,
            row_id: None,
            message: err.to_string(),
        },
        PlanError::HazardDetected {
            row_id,
            segment_index,
            hazard,
        } => {
            let code = match hazard {
                SegmentHazard::SlopeExceeded { .. } => "SLOPE_EXCEEDED",
            };
            ValidationViolation {
                code: String::from(code),
                sortie_index: None,
                segment_index: Some(*segment_index),
                row_id: *row_id,
                message: err.to_string(),
            }
        }
        PlanError::InfeasibleHeadlandTurn { from_row_id, .. } => ValidationViolation {
            code: String::from("INFEASIBLE_HEADLAND_TURN"),
            sortie_index: None,
            segment_index: None,
            row_id: Some(*from_row_id),
            message: err.to_string(),
        },
        PlanError::RowExceedsBattery { row_id, .. } => ValidationViolation {
            code: String::from("ROW_EXCEEDS_BATTERY"),
            sortie_index: None,
            segment_index: None,
            row_id: Some(*row_id),
            message: err.to_string(),
        },
        PlanError::DockTransitInfeasible { row_id, .. } => ValidationViolation {
            code: String::from("DOCK_TRANSIT_INFEASIBLE"),
            sortie_index: None,
            segment_index: None,
            row_id: Some(*row_id),
            message: err.to_string(),
        },
    }
}

// ---------------------------------------------------------------------------
// 3. simulate-energy
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct PolylineInput {
    waypoints: Vec<[f64; 3]>,
    #[serde(default)]
    speed_m_s: Option<f32>,
    #[serde(default)]
    cross_slope_pct: Option<f32>,
    #[serde(default)]
    robot: Option<RobotProfile>,
}

#[derive(Serialize)]
struct EnergySimulationSummary {
    battery_wh: f32,
    reserve_soc_pct: f32,
    total_distance_m: f32,
    total_duration_s: f32,
    total_energy_wh: f32,
    min_soc_pct: f32,
    peak_power_w: f32,
    sample_count: usize,
    samples: Vec<EnergySample>,
}

fn cmd_simulate_energy(args: &[String]) -> Result<(), CliError> {
    let mut plan_path: Option<String> = None;
    let mut input_path: Option<String> = None;
    let mut preset: Option<String> = None;
    let mut polyline_path: Option<String> = None;
    let mut robot_path: Option<String> = None;
    let mut positional_path: Option<String> = None;
    let mut speed_override: Option<f32> = None;
    let mut cross_slope_override: Option<f32> = None;
    let mut format = String::from("json");
    let mut output_path: Option<String> = None;
    let mut compact = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print!("{HELP_SIMULATE_ENERGY}");
                return Ok(());
            }
            "-p" | "--plan" => plan_path = Some(next_val(args, &mut i, "--plan")?.to_string()),
            "-i" | "--input" => input_path = Some(next_val(args, &mut i, "--input")?.to_string()),
            "--preset" => preset = Some(next_val(args, &mut i, "--preset")?.to_string()),
            "--synthetic" => preset = Some(String::from("synthetic-12ha")),
            "--polyline" => {
                polyline_path = Some(next_val(args, &mut i, "--polyline")?.to_string());
            }
            "--robot" => robot_path = Some(next_val(args, &mut i, "--robot")?.to_string()),
            "--speed" => {
                let raw = next_val(args, &mut i, "--speed")?;
                speed_override = Some(
                    raw.parse::<f32>()
                        .map_err(|_| CliError::usage(format!("invalid --speed '{raw}'")))?,
                );
            }
            "--cross-slope" => {
                let raw = next_val(args, &mut i, "--cross-slope")?;
                cross_slope_override = Some(
                    raw.parse::<f32>()
                        .map_err(|_| CliError::usage(format!("invalid --cross-slope '{raw}'")))?,
                );
            }
            "-f" | "--format" => format = next_val(args, &mut i, "--format")?.to_string(),
            "-o" | "--output" => output_path = Some(next_val(args, &mut i, "--output")?.to_string()),
            "--compact" => compact = true,
            arg if arg.starts_with('-') && arg != "-" => {
                return Err(CliError::usage(format!(
                    "unknown option '{arg}' for simulate-energy"
                )));
            }
            positional => {
                if positional_path.is_some() {
                    return Err(CliError::usage(format!(
                        "unexpected positional argument '{positional}'"
                    )));
                }
                positional_path = Some(positional.to_string());
            }
        }
        i += 1;
    }

    if format != "json" && format != "csv" {
        return Err(CliError::usage(format!(
            "unknown format '{format}'; expected 'json' or 'csv'"
        )));
    }
    if input_path.is_some() && preset.is_some() {
        return Err(CliError::usage(
            "specify either --input or --preset/--synthetic, not both",
        ));
    }

    let robot_override = match robot_path.as_deref() {
        Some(p) => Some(load_robot_profile(p)?),
        None => None,
    };

    let (samples, robot) = if let Some(poly_path) = polyline_path.as_deref() {
        simulate_polyline_file(
            poly_path,
            robot_override,
            speed_override,
            cross_slope_override,
        )?
    } else if let Some(pp) = plan_path.as_deref() {
        let plan = load_mission_plan(pp)?;
        let (mut robot, cfg) = if input_path.is_some() || preset.is_some() {
            let inp = load_mission_input(input_path.as_deref(), preset.as_deref())?;
            (inp.robot, inp.config)
        } else {
            (RobotProfile::default(), PlannerConfig::default())
        };
        if let Some(r) = robot_override {
            robot = r;
        }
        robot
            .validate()
            .map_err(|e| CliError::runtime(format!("invalid robot profile: {e}")))?;
        let samples = simulate_mission_energy(&plan, &robot, &cfg);
        (samples, robot)
    } else if input_path.is_some() || preset.is_some() {
        let mut inp = load_mission_input(input_path.as_deref(), preset.as_deref())?;
        if let Some(r) = robot_override {
            inp.robot = r;
        }
        let plan = plan_mission(
            &inp.rows,
            &inp.headland_boundary,
            inp.dock_xyz_m,
            &inp.robot,
            &inp.config,
        )
        .map_err(|e| CliError::runtime(format!("planning failed: {e}")))?;
        let samples = simulate_mission_energy(&plan, &inp.robot, &inp.config);
        (samples, inp.robot)
    } else if let Some(pos) = positional_path.as_deref() {
        let text = read_text(pos)?;
        if let Ok(plan) = serde_json::from_str::<MissionPlan>(&text) {
            let robot = robot_override.unwrap_or_default();
            robot
                .validate()
                .map_err(|e| CliError::runtime(format!("invalid robot profile: {e}")))?;
            let samples = simulate_mission_energy(&plan, &robot, &PlannerConfig::default());
            (samples, robot)
        } else if let Ok(mut inp) = serde_json::from_str::<MissionInput>(&text) {
            if let Some(r) = robot_override {
                inp.robot = r;
            }
            let plan = plan_mission(
                &inp.rows,
                &inp.headland_boundary,
                inp.dock_xyz_m,
                &inp.robot,
                &inp.config,
            )
            .map_err(|e| CliError::runtime(format!("planning failed: {e}")))?;
            let samples = simulate_mission_energy(&plan, &inp.robot, &inp.config);
            (samples, inp.robot)
        } else {
            simulate_polyline_text(&text, pos, robot_override, speed_override, cross_slope_override)?
        }
    } else {
        return Err(CliError::usage(
            "missing input: pass --plan <FILE>, --input <FILE>, --polyline <FILE>, or --preset <NAME>",
        ));
    };

    let output = if format == "csv" {
        format_samples_csv(&samples)
    } else {
        let summary = summarize_energy_samples(&samples, &robot);
        serialize_json(&summary, compact)?
    };

    write_text(output_path.as_deref(), &output)
}

fn simulate_polyline_file(
    path: &str,
    robot_override: Option<RobotProfile>,
    speed_override: Option<f32>,
    cross_slope_override: Option<f32>,
) -> Result<(Vec<EnergySample>, RobotProfile), CliError> {
    let text = read_text(path)?;
    simulate_polyline_text(
        &text,
        path,
        robot_override,
        speed_override,
        cross_slope_override,
    )
}

fn simulate_polyline_text(
    text: &str,
    source_label: &str,
    robot_override: Option<RobotProfile>,
    speed_override: Option<f32>,
    cross_slope_override: Option<f32>,
) -> Result<(Vec<EnergySample>, RobotProfile), CliError> {
    let (waypoints, speed_opt, cross_opt, payload_robot) =
        if let Ok(poly) = serde_json::from_str::<PolylineInput>(text) {
            (
                poly.waypoints,
                poly.speed_m_s,
                poly.cross_slope_pct,
                poly.robot,
            )
        } else if let Ok(coords) = serde_json::from_str::<Vec<[f64; 3]>>(text) {
            (coords, None, None, None)
        } else {
            return Err(CliError::runtime(format!(
                "invalid polyline JSON in '{source_label}'"
            )));
        };

    if waypoints.len() < 2 {
        return Err(CliError::runtime(
            "polyline must contain at least 2 waypoints",
        ));
    }

    let robot = robot_override.or(payload_robot).unwrap_or_default();
    robot
        .validate()
        .map_err(|e| CliError::runtime(format!("invalid robot profile: {e}")))?;

    let speed_m_s = speed_override
        .or(speed_opt)
        .unwrap_or(robot.nominal_speed_m_s);
    if !speed_m_s.is_finite() || speed_m_s <= 0.0 {
        return Err(CliError::runtime("speed_m_s must be finite and positive"));
    }
    let cross_slope_pct = cross_slope_override.or(cross_opt).unwrap_or(0.0);
    if !cross_slope_pct.is_finite() {
        return Err(CliError::runtime("cross_slope_pct must be finite"));
    }

    let mut samples = Vec::with_capacity(waypoints.len() - 1);
    let mut cum_dist_m = 0.0f64;
    let mut cum_time_s = 0.0f64;
    let mut cum_energy_wh = 0.0f64;

    for (seg_idx, pair) in waypoints.windows(2).enumerate() {
        let eval = evaluate_segment_energy(pair[0], pair[1], speed_m_s, cross_slope_pct, &robot)
            .map_err(|hazard| {
                let err = PlanError::HazardDetected {
                    row_id: None,
                    segment_index: seg_idx,
                    hazard,
                };
                CliError::runtime(format!("polyline energy simulation failed: {err}"))
            })?;

        cum_dist_m += eval.distance_m;
        cum_time_s += eval.duration_s;
        cum_energy_wh += eval.energy_wh;
        let soc_pct = 100.0 - (cum_energy_wh / f64::from(robot.battery_wh)) * 100.0;

        samples.push(EnergySample {
            sortie_index: 0,
            segment_index: seg_idx,
            segment_kind: SegmentKind::RowScan,
            cumulative_distance_m: cum_dist_m as f32,
            cumulative_time_s: cum_time_s as f32,
            power_w: eval.total_power_w as f32,
            segment_energy_wh: eval.energy_wh as f32,
            cumulative_energy_wh: cum_energy_wh as f32,
            soc_pct: soc_pct as f32,
            long_slope_pct: eval.long_slope_pct as f32,
            cross_slope_pct: eval.cross_slope_pct as f32,
        });
    }

    Ok((samples, robot))
}

fn summarize_energy_samples(
    samples: &[EnergySample],
    robot: &RobotProfile,
) -> EnergySimulationSummary {
    let total_distance_m = samples
        .last()
        .map(|s| s.cumulative_distance_m)
        .unwrap_or(0.0);
    let total_duration_s = samples.last().map(|s| s.cumulative_time_s).unwrap_or(0.0);
    let total_energy_wh: f32 = samples.iter().map(|s| s.segment_energy_wh).sum();
    let min_soc_pct = samples
        .iter()
        .map(|s| s.soc_pct)
        .fold(100.0f32, f32::min);
    let peak_power_w = samples
        .iter()
        .map(|s| s.power_w)
        .fold(0.0f32, f32::max);

    EnergySimulationSummary {
        battery_wh: robot.battery_wh,
        reserve_soc_pct: robot.reserve_soc_pct,
        total_distance_m,
        total_duration_s,
        total_energy_wh,
        min_soc_pct,
        peak_power_w,
        sample_count: samples.len(),
        samples: samples.to_vec(),
    }
}

fn format_samples_csv(samples: &[EnergySample]) -> String {
    let mut out = String::from(
        "sortie_index,segment_index,segment_kind,cumulative_distance_m,cumulative_time_s,power_w,segment_energy_wh,cumulative_energy_wh,soc_pct,long_slope_pct,cross_slope_pct\n",
    );
    for s in samples {
        use std::fmt::Write as _;
        let _ = writeln!(
            out,
            "{},{},{},{:.4},{:.4},{:.4},{:.6},{:.6},{:.4},{:.4},{:.4}",
            s.sortie_index,
            s.segment_index,
            geojson::segment_kind_str(s.segment_kind),
            s.cumulative_distance_m,
            s.cumulative_time_s,
            s.power_w,
            s.segment_energy_wh,
            s.cumulative_energy_wh,
            s.soc_pct,
            s.long_slope_pct,
            s.cross_slope_pct,
        );
    }
    out
}

// ---------------------------------------------------------------------------
// 4. export-geojson
// ---------------------------------------------------------------------------

fn cmd_export_geojson(args: &[String]) -> Result<(), CliError> {
    let mut input_path: Option<String> = None;
    let mut preset: Option<String> = None;
    let mut plan_path: Option<String> = None;
    let mut positional_path: Option<String> = None;
    let mut strategy_override: Option<RoutingStrategy> = None;
    let mut fast = false;
    let mut output_path: Option<String> = None;
    let mut compact = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print!("{HELP_EXPORT_GEOJSON}");
                return Ok(());
            }
            "-i" | "--input" => input_path = Some(next_val(args, &mut i, "--input")?.to_string()),
            "--preset" => preset = Some(next_val(args, &mut i, "--preset")?.to_string()),
            "--synthetic" => preset = Some(String::from("synthetic-12ha")),
            "-p" | "--plan" => plan_path = Some(next_val(args, &mut i, "--plan")?.to_string()),
            "--strategy" => {
                strategy_override = Some(parse_strategy(next_val(args, &mut i, "--strategy")?)?);
            }
            "--fast" => fast = true,
            "-o" | "--output" => output_path = Some(next_val(args, &mut i, "--output")?.to_string()),
            "--compact" => compact = true,
            arg if arg.starts_with('-') && arg != "-" => {
                return Err(CliError::usage(format!(
                    "unknown option '{arg}' for export-geojson"
                )));
            }
            positional => {
                if positional_path.is_some() {
                    return Err(CliError::usage(format!(
                        "unexpected positional argument '{positional}'"
                    )));
                }
                positional_path = Some(positional.to_string());
            }
        }
        i += 1;
    }

    if input_path.is_some() && preset.is_some() {
        return Err(CliError::usage(
            "specify either --input or --preset/--synthetic, not both",
        ));
    }

    let (plan, input_ctx) = if input_path.is_some() || preset.is_some() {
        let mut inp = load_mission_input(input_path.as_deref(), preset.as_deref())?;
        if fast {
            inp.config = inp.config.with_fast_preview();
        }
        if let Some(strategy) = strategy_override {
            inp.config.strategy = strategy;
        }
        let plan = if let Some(pp) = plan_path.as_deref() {
            load_mission_plan(pp)?
        } else {
            plan_mission(
                &inp.rows,
                &inp.headland_boundary,
                inp.dock_xyz_m,
                &inp.robot,
                &inp.config,
            )
            .map_err(|e| CliError::runtime(format!("planning failed: {e}")))?
        };
        (plan, Some(inp))
    } else if let Some(pp) = plan_path.as_deref() {
        (load_mission_plan(pp)?, None)
    } else if let Some(pos) = positional_path.as_deref() {
        let text = read_text(pos)?;
        if let Ok(bundle) = serde_json::from_str::<MissionBundle>(&text) {
            (bundle.plan, Some(bundle.input))
        } else if let Ok(mut inp) = serde_json::from_str::<MissionInput>(&text) {
            if fast {
                inp.config = inp.config.with_fast_preview();
            }
            if let Some(strategy) = strategy_override {
                inp.config.strategy = strategy;
            }
            let plan = plan_mission(
                &inp.rows,
                &inp.headland_boundary,
                inp.dock_xyz_m,
                &inp.robot,
                &inp.config,
            )
            .map_err(|e| CliError::runtime(format!("planning failed: {e}")))?;
            (plan, Some(inp))
        } else if let Ok(plan) = serde_json::from_str::<MissionPlan>(&text) {
            (plan, None)
        } else {
            return Err(CliError::runtime(format!(
                "could not parse '{pos}' as MissionInput, MissionPlan, or {{input, plan}} bundle"
            )));
        }
    } else {
        return Err(CliError::usage(
            "missing input: pass --input <FILE>, --plan <FILE>, or --preset <NAME>",
        ));
    };

    let fc = geojson::build_geojson(&plan, input_ctx.as_ref());
    let json = serialize_json(&fc, compact)?;
    write_text(output_path.as_deref(), &json)
}

// ---------------------------------------------------------------------------
// 5. bench
// ---------------------------------------------------------------------------

const GATE_ENERGY_REDUCTION_PCT: f64 = 12.0;
const GATE_HEADLAND_REDUCTION_PCT: f64 = 20.0;
const DEFAULT_RELEASE_LATENCY_MS: f64 = 50.0;

#[derive(Serialize)]
struct BenchGates {
    energy_reduction_target_pct: f64,
    energy_reduction_pass: bool,
    headland_distance_reduction_target_pct: f64,
    headland_distance_reduction_pass: bool,
    validation_pass: bool,
    latency_target_ms: f64,
    latency_enforced: bool,
    latency_pass: bool,
    all_passed: bool,
}

#[derive(Serialize)]
struct BenchReport {
    build_profile: &'static str,
    fast_preview: bool,
    row_count: usize,
    batch_size: usize,
    warmup_rounds: usize,
    timed_rounds: usize,
    naive_energy_wh: f32,
    optimized_energy_wh: f32,
    energy_reduction_pct: f64,
    naive_headland_distance_m: f32,
    optimized_headland_distance_m: f32,
    headland_distance_reduction_pct: f64,
    naive_non_productive_distance_m: f32,
    optimized_non_productive_distance_m: f32,
    naive_field_efficiency_pct: f32,
    optimized_field_efficiency_pct: f32,
    naive_sorties: usize,
    optimized_sorties: usize,
    naive_duration_s: f32,
    optimized_duration_s: f32,
    optimized_min_soc_pct: f32,
    solver_latency_ms: f64,
    min_latency_ms: f64,
    max_latency_ms: f64,
    per_field_latency_ms: f64,
    throughput_fields_per_s: f64,
    validation_ok: bool,
    validation_violations: usize,
    gates: BenchGates,
}

fn cmd_bench(args: &[String]) -> Result<(), CliError> {
    let mut row_count: usize = 100;
    let mut batch_size: usize = 1;
    let mut fast = false;
    let mut warmup: usize = 1;
    let mut rounds: usize = 5;
    let mut check_gates = false;
    let mut max_latency_override: Option<f64> = None;
    let mut format = String::from("text");
    let mut output_path: Option<String> = None;
    let mut compact = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print!("{HELP_BENCH}");
                return Ok(());
            }
            "--rows" => {
                let raw = next_val(args, &mut i, "--rows")?;
                row_count = raw
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid --rows '{raw}'")))?;
                if row_count == 0 {
                    return Err(CliError::usage("--rows must be >= 1"));
                }
            }
            "--batch" => {
                let raw = next_val(args, &mut i, "--batch")?;
                batch_size = raw
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid --batch '{raw}'")))?;
                if batch_size == 0 {
                    return Err(CliError::usage("--batch must be >= 1"));
                }
            }
            "--fast" => fast = true,
            "--warmup" => {
                let raw = next_val(args, &mut i, "--warmup")?;
                warmup = raw
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid --warmup '{raw}'")))?;
            }
            "--rounds" => {
                let raw = next_val(args, &mut i, "--rounds")?;
                rounds = raw
                    .parse::<usize>()
                    .map_err(|_| CliError::usage(format!("invalid --rounds '{raw}'")))?;
                if rounds == 0 {
                    return Err(CliError::usage("--rounds must be >= 1"));
                }
            }
            "--check-gates" => check_gates = true,
            "--max-latency-ms" => {
                let raw = next_val(args, &mut i, "--max-latency-ms")?;
                let val = raw
                    .parse::<f64>()
                    .map_err(|_| CliError::usage(format!("invalid --max-latency-ms '{raw}'")))?;
                if !val.is_finite() || val <= 0.0 {
                    return Err(CliError::usage("--max-latency-ms must be positive"));
                }
                max_latency_override = Some(val);
            }
            "-f" | "--format" => format = next_val(args, &mut i, "--format")?.to_string(),
            "-o" | "--output" => output_path = Some(next_val(args, &mut i, "--output")?.to_string()),
            "--compact" => compact = true,
            arg => {
                return Err(CliError::usage(format!("unknown option '{arg}' for bench")));
            }
        }
        i += 1;
    }

    if format != "text" && format != "json" {
        return Err(CliError::usage(format!(
            "unknown format '{format}'; expected 'text' or 'json'"
        )));
    }

    let input = if row_count == 100 {
        synthetic_benchmark_field()
    } else {
        synthetic_field_with_rows(row_count)
    };

    let base_cfg = if fast {
        input.config.clone().with_fast_preview()
    } else {
        input.config.clone()
    };

    let mut naive_cfg = base_cfg.clone();
    naive_cfg.strategy = RoutingStrategy::NaiveSequentialFishtail;
    let naive_plan = plan_mission(
        &input.rows,
        &input.headland_boundary,
        input.dock_xyz_m,
        &input.robot,
        &naive_cfg,
    )
    .map_err(|e| CliError::runtime(format!("naive baseline planning failed: {e}")))?;

    let mut opt_cfg = base_cfg;
    opt_cfg.strategy = RoutingStrategy::Optimized;

    let mut latencies_ms = Vec::with_capacity(rounds);
    let optimized_plan = if batch_size > 1 {
        let mut opt_input = input.clone();
        opt_input.config = opt_cfg.clone();
        let batch_inputs = vec![opt_input; batch_size];

        for _ in 0..warmup {
            let warm = plan_missions_batch(&batch_inputs);
            for (idx, res) in warm.into_iter().enumerate() {
                let plan = res.map_err(|e| {
                    CliError::runtime(format!("batch warmup planning failed at index {idx}: {e}"))
                })?;
                black_box(plan.sorties.len());
            }
        }

        let mut last_first_plan: Option<MissionPlan> = None;
        for _ in 0..rounds {
            let t0 = Instant::now();
            let results = plan_missions_batch(&batch_inputs);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut total_wh = 0.0f32;
            let mut first_plan: Option<MissionPlan> = None;
            for (idx, res) in results.into_iter().enumerate() {
                let plan = res.map_err(|e| {
                    CliError::runtime(format!("batch planning failed at index {idx}: {e}"))
                })?;
                total_wh += plan.total_energy_wh;
                if first_plan.is_none() {
                    first_plan = Some(plan);
                }
            }
            black_box(total_wh);
            latencies_ms.push(elapsed_ms);
            last_first_plan = first_plan;
        }
        last_first_plan.expect("batch_size >= 1 and rounds >= 1")
    } else {
        for _ in 0..warmup {
            let warm_plan = plan_mission(
                &input.rows,
                &input.headland_boundary,
                input.dock_xyz_m,
                &input.robot,
                &opt_cfg,
            )
            .map_err(|e| CliError::runtime(format!("optimized warmup planning failed: {e}")))?;
            black_box(warm_plan.sorties.len());
        }

        let mut last_plan: Option<MissionPlan> = None;
        for _ in 0..rounds {
            let t0 = Instant::now();
            let plan = plan_mission(
                &input.rows,
                &input.headland_boundary,
                input.dock_xyz_m,
                &input.robot,
                &opt_cfg,
            )
            .map_err(|e| CliError::runtime(format!("optimized planning failed: {e}")))?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            black_box(plan.total_energy_wh);
            latencies_ms.push(elapsed_ms);
            last_plan = Some(plan);
        }
        last_plan.expect("rounds >= 1")
    };

    latencies_ms.sort_by(f64::total_cmp);
    let solver_latency_ms = latencies_ms[latencies_ms.len() / 2];
    let min_latency_ms = latencies_ms[0];
    let max_latency_ms = *latencies_ms.last().expect("non-empty");
    let per_field_latency_ms = solver_latency_ms / (batch_size as f64);
    let throughput_fields_per_s = if solver_latency_ms > 0.0 {
        (batch_size as f64) * 1000.0 / solver_latency_ms
    } else {
        0.0
    };

    let validation = validate_mission(
        &input.rows,
        &input.headland_boundary,
        input.dock_xyz_m,
        &input.robot,
        &opt_cfg,
        &optimized_plan,
    );

    let energy_reduction_pct = pct_reduction(
        f64::from(naive_plan.total_energy_wh),
        f64::from(optimized_plan.total_energy_wh),
    );
    let headland_distance_reduction_pct = pct_reduction(
        f64::from(naive_plan.headland_distance_m),
        f64::from(optimized_plan.headland_distance_m),
    );
    let naive_non_productive = naive_plan.total_distance_m - naive_plan.productive_distance_m;
    let opt_non_productive = optimized_plan.total_distance_m - optimized_plan.productive_distance_m;
    let optimized_min_soc_pct = optimized_plan
        .sorties
        .iter()
        .map(|s| s.min_soc_pct)
        .fold(100.0f32, f32::min);

    let is_release = !cfg!(debug_assertions);
    let build_profile = if is_release { "release" } else { "debug" };
    let latency_target_ms = max_latency_override.unwrap_or(DEFAULT_RELEASE_LATENCY_MS);
    let latency_enforced = is_release || max_latency_override.is_some();

    let energy_reduction_pass = energy_reduction_pct >= GATE_ENERGY_REDUCTION_PCT;
    let headland_distance_reduction_pass =
        headland_distance_reduction_pct >= GATE_HEADLAND_REDUCTION_PCT;
    let validation_pass = validation.is_valid;
    let latency_pass = per_field_latency_ms < latency_target_ms;
    let all_passed = energy_reduction_pass
        && headland_distance_reduction_pass
        && validation_pass
        && (!latency_enforced || latency_pass);

    let report = BenchReport {
        build_profile,
        fast_preview: fast,
        row_count: input.rows.len(),
        batch_size,
        warmup_rounds: warmup,
        timed_rounds: rounds,
        naive_energy_wh: naive_plan.total_energy_wh,
        optimized_energy_wh: optimized_plan.total_energy_wh,
        energy_reduction_pct,
        naive_headland_distance_m: naive_plan.headland_distance_m,
        optimized_headland_distance_m: optimized_plan.headland_distance_m,
        headland_distance_reduction_pct,
        naive_non_productive_distance_m: naive_non_productive,
        optimized_non_productive_distance_m: opt_non_productive,
        naive_field_efficiency_pct: naive_plan.field_efficiency_pct,
        optimized_field_efficiency_pct: optimized_plan.field_efficiency_pct,
        naive_sorties: naive_plan.sorties.len(),
        optimized_sorties: optimized_plan.sorties.len(),
        naive_duration_s: naive_plan.total_duration_s,
        optimized_duration_s: optimized_plan.total_duration_s,
        optimized_min_soc_pct,
        solver_latency_ms,
        min_latency_ms,
        max_latency_ms,
        per_field_latency_ms,
        throughput_fields_per_s,
        validation_ok: validation.is_valid,
        validation_violations: validation.violations.len(),
        gates: BenchGates {
            energy_reduction_target_pct: GATE_ENERGY_REDUCTION_PCT,
            energy_reduction_pass,
            headland_distance_reduction_target_pct: GATE_HEADLAND_REDUCTION_PCT,
            headland_distance_reduction_pass,
            validation_pass,
            latency_target_ms,
            latency_enforced,
            latency_pass,
            all_passed,
        },
    };

    let rendered = if format == "json" {
        serialize_json(&report, compact)?
    } else {
        format_bench_text(&report)
    };
    write_text(output_path.as_deref(), &rendered)?;

    if check_gates && !report.gates.all_passed {
        let mut failures = Vec::new();
        if !report.gates.validation_pass {
            failures.push(format!(
                "validation ({} violation(s))",
                report.validation_violations
            ));
        }
        if !report.gates.energy_reduction_pass {
            failures.push(format!(
                "energy_reduction_pct {:.2}% < {:.1}%",
                report.energy_reduction_pct, report.gates.energy_reduction_target_pct
            ));
        }
        if !report.gates.headland_distance_reduction_pass {
            failures.push(format!(
                "headland_distance_reduction_pct {:.2}% < {:.1}%",
                report.headland_distance_reduction_pct,
                report.gates.headland_distance_reduction_target_pct
            ));
        }
        if report.gates.latency_enforced && !report.gates.latency_pass {
            let (label, measured) = if report.batch_size > 1 {
                ("per_field_latency_ms", report.per_field_latency_ms)
            } else {
                ("solver_latency_ms", report.solver_latency_ms)
            };
            failures.push(format!(
                "{label} {measured:.2} ms >= {:.1} ms",
                report.gates.latency_target_ms
            ));
        }
        return Err(CliError::runtime(format!(
            "benchmark gates failed: {}",
            failures.join("; ")
        )));
    }

    Ok(())
}

fn pct_reduction(baseline: f64, optimized: f64) -> f64 {
    if baseline > 0.0 {
        (baseline - optimized) / baseline * 100.0
    } else {
        0.0
    }
}

fn format_bench_text(r: &BenchReport) -> String {
    let latency_note = if r.gates.latency_enforced {
        format!(
            "{} (< {:.1} ms)",
            pass_fail(r.gates.latency_pass),
            r.gates.latency_target_ms
        )
    } else {
        format!(
            "SKIPPED (debug build; release gate < {:.1} ms)",
            r.gates.latency_target_ms
        )
    };

    let mode = if r.fast_preview {
        "fast-preview"
    } else {
        "exact"
    };

    let header = if r.batch_size > 1 {
        format!(
            "SubPathPlan Batch Sloped-Field Benchmark ({}, {}, {}x {} rows, {} timed rounds)",
            r.build_profile, mode, r.batch_size, r.row_count, r.timed_rounds
        )
    } else if r.row_count == 100 {
        format!(
            "SubPathPlan 12.7 ha Sloped-Field Benchmark ({}, {}, {} rows, {} timed rounds)",
            r.build_profile, mode, r.row_count, r.timed_rounds
        )
    } else {
        format!(
            "SubPathPlan Synthetic Sloped-Field Benchmark ({}, {}, {} rows, {} timed rounds)",
            r.build_profile, mode, r.row_count, r.timed_rounds
        )
    };

    let latency_line = if r.batch_size > 1 {
        format!(
            "Batch latency (ms):       median {lat_med:7.2}  (min {lat_min:.2}, max {lat_max:.2})  |  {per_field:.3} ms/field  |  {tput:.1} fields/s  [{lat_note}]",
            lat_med = r.solver_latency_ms,
            lat_min = r.min_latency_ms,
            lat_max = r.max_latency_ms,
            per_field = r.per_field_latency_ms,
            tput = r.throughput_fields_per_s,
            lat_note = latency_note,
        )
    } else {
        format!(
            "Solver latency (ms):      median {lat_med:7.2}  (min {lat_min:.2}, max {lat_max:.2})  [{lat_note}]",
            lat_med = r.solver_latency_ms,
            lat_min = r.min_latency_ms,
            lat_max = r.max_latency_ms,
            lat_note = latency_note,
        )
    };

    format!(
        "{header}\n\
         ------------------------------------------------------------------------\n\
         Total energy (Wh):        naive {n_wh:9.2}  |  optimized {o_wh:9.2}  |  reduction {e_red:6.2}%  [{e_gate} >= {e_tgt:.1}%]\n\
         Headland distance (m):    naive {n_hl:9.2}  |  optimized {o_hl:9.2}  |  reduction {h_red:6.2}%  [{h_gate} >= {h_tgt:.1}%]\n\
         Non-productive dist (m):  naive {n_np:9.2}  |  optimized {o_np:9.2}\n\
         Field efficiency (%):     naive {n_eff:9.2}  |  optimized {o_eff:9.2}\n\
         Sortie count:             naive {n_sor:9}  |  optimized {o_sor:9}\n\
         Mission duration (s):     naive {n_dur:9.1}  |  optimized {o_dur:9.1}\n\
         Min sortie SoC (%):       optimized {min_soc:5.2}%\n\
         Validation invariants:    {v_gate} ({v_cnt} violations)\n\
         {latency_line}\n\
         Overall gate status:      {overall}\n",
        header = header,
        n_wh = r.naive_energy_wh,
        o_wh = r.optimized_energy_wh,
        e_red = r.energy_reduction_pct,
        e_gate = pass_fail(r.gates.energy_reduction_pass),
        e_tgt = r.gates.energy_reduction_target_pct,
        n_hl = r.naive_headland_distance_m,
        o_hl = r.optimized_headland_distance_m,
        h_red = r.headland_distance_reduction_pct,
        h_gate = pass_fail(r.gates.headland_distance_reduction_pass),
        h_tgt = r.gates.headland_distance_reduction_target_pct,
        n_np = r.naive_non_productive_distance_m,
        o_np = r.optimized_non_productive_distance_m,
        n_eff = r.naive_field_efficiency_pct,
        o_eff = r.optimized_field_efficiency_pct,
        n_sor = r.naive_sorties,
        o_sor = r.optimized_sorties,
        n_dur = r.naive_duration_s,
        o_dur = r.optimized_duration_s,
        min_soc = r.optimized_min_soc_pct,
        v_gate = pass_fail(r.gates.validation_pass),
        v_cnt = r.validation_violations,
        latency_line = latency_line,
        overall = pass_fail(r.gates.all_passed),
    )
}

fn pass_fail(ok: bool) -> &'static str {
    if ok {
        "PASS"
    } else {
        "FAIL"
    }
}
