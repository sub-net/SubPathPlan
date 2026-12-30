#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

mod batch;
mod energy;
mod fixtures;
mod geometry;
mod headland;
mod math;
mod planner;
mod simd;
mod terrain;
pub mod types;

pub use batch::plan_missions_batch;
pub use energy::{evaluate_segment_energy, simulate_mission_energy};
pub use fixtures::{synthetic_benchmark_field, synthetic_field_with_rows};
pub use headland::plan_headland_turn;
pub use planner::{plan_mission, plan_mission_in, validate_mission, PlannerWorkspace};
pub use types::{
    CrossAisle, DemGrid, EnergySample, HeadlandTurn, MissionInput, MissionPlan, PlanError,
    PlanWarning, PlannedSegment, PlannerConfig, Pose2D, RobotProfile, RoutingStrategy,
    RowDirection, RowPolyline, SegmentEnergy, SegmentHazard, SegmentKind, SortiePlan, TurnKind,
    ValidationReport, ValidationViolation, GRAVITY_M_S2,
};

/// Crate version string from `Cargo.toml`.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;
    use core::f64::consts::{FRAC_PI_2, PI};
    use super::*;
    use crate::geometry::{angle_diff, heading_2d, max_polyline_curvature, polyline_inside_polygon};
    use crate::math::{atan2, cos, fabs, hypot, sin};

    /// Deterministic xorshift64* PRNG for reproducible `#![no_std]` randomized scenarios.
    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
        }
        fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next_f64()
        }
        fn range_usize(&mut self, lo: usize, hi_incl: usize) -> usize {
            lo + (self.next_u64() as usize) % (hi_incl - lo + 1)
        }
    }

    #[test]
    fn spatial_orientation_and_turn_chirality_three_landmarks() {
        // Explicit ENU frame verification with 3 asymmetric landmarks:
        // 1. Dock at bottom-west (-4, -4, 0)
        // 2. Steep N-S row rising northward from (0, 0, 0) to (0, 100, 12) (+12% uphill North)
        // 3. Headland extending top-east to (+20, +112)
        let dock = [-4.0, -4.0, 0.0];
        let row0 = RowPolyline {
            row_id: 1,
            waypoints: vec![[0.0, 0.0, 0.0], [0.0, 100.0, 12.0]],
            width_m: 4.0,
            passes_required: 1,
        };
        let row1 = RowPolyline {
            row_id: 2,
            waypoints: vec![[4.0, 0.0, 0.0], [4.0, 100.0, 12.0]],
            width_m: 4.0,
            passes_required: 1,
        };
        let headland = vec![[-8.0, -8.0], [20.0, -8.0], [20.0, 112.0], [-8.0, 112.0]];
        let robot = RobotProfile::default();
        let cfg = PlannerConfig::default();

        // Heading convention: +Y North is +pi/2, +X East is 0.
        assert!(fabs(heading_2d([0.0, 0.0], [10.0, 0.0])) < 1e-12);
        assert!(fabs(heading_2d([0.0, 0.0], [0.0, 100.0]) - FRAC_PI_2) < 1e-12);

        // Uphill (+Y North, dz=+12) must consume strictly more energy than downhill (-Y South, dz=-12).
        let up = evaluate_segment_energy(
            row0.waypoints[0],
            row0.waypoints[1],
            robot.nominal_speed_m_s,
            0.0,
            &robot,
        )
        .expect("uphill valid");
        let down = evaluate_segment_energy(
            row0.waypoints[1],
            row0.waypoints[0],
            robot.nominal_speed_m_s,
            0.0,
            &robot,
        )
        .expect("downhill valid");
        assert!(up.long_slope_pct > 11.9 && up.long_slope_pct < 12.1);
        assert!(down.long_slope_pct < -11.9 && down.long_slope_pct > -12.1);
        assert!(
            up.energy_wh > 5.0 * down.energy_wh,
            "uphill ({:.3} Wh) must greatly exceed downhill ({:.3} Wh)",
            up.energy_wh,
            down.energy_wh
        );

        // Turn chirality at top headland: exiting row 1 northward (+pi/2) to enter row 2 southward
        // (-pi/2) at x=+4 (East, to the RIGHT of North) must curve RIGHT (RSR), protruding into +Y.
        let turn = plan_headland_turn(
            Pose2D {
                x_m: 0.0,
                y_m: 100.0,
                heading_rad: FRAC_PI_2,
            },
            12.0,
            Pose2D {
                x_m: 4.0,
                y_m: 100.0,
                heading_rad: -FRAC_PI_2,
            },
            12.0,
            &headland,
            &robot,
            &cfg,
            false,
        )
        .expect("top-east turn feasible");
        assert_eq!(turn.kind, TurnKind::DubinsRsr);
        let max_y = turn
            .waypoints
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(max_y > 101.5, "turn must protrude into top headland +Y");

        // Full mission plan passes independent validation.
        let plan = plan_mission(&[row0.clone(), row1.clone()], &headland, dock, &robot, &cfg)
            .expect("2-row plan succeeds");
        let report = validate_mission(&[row0, row1], &headland, dock, &robot, &cfg, &plan);
        assert!(report.is_valid, "violations: {:?}", report.violations);
    }

    #[test]
    fn closed_form_energy_conservation_and_zero_regen_non_negative() {
        let robot = RobotProfile {
            mass_kg: 300.0,
            battery_wh: 1000.0,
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

        // 10% slope over 100 m horizontal run (dz = +10 m uphill, 0 m flat, -10 m downhill).
        let p_base = [0.0, 0.0, 0.0];
        let p_up = [0.0, 100.0, 10.0];
        let p_flat = [0.0, 100.0, 0.0];
        let p_down = [0.0, 100.0, -10.0];

        let e_up = evaluate_segment_energy(p_base, p_up, 1.2, 0.0, &robot).unwrap();
        let e_flat = evaluate_segment_energy(p_base, p_flat, 1.2, 0.0, &robot).unwrap();
        let e_down = evaluate_segment_energy(p_base, p_down, 1.2, 0.0, &robot).unwrap();

        // Analytical closed-form check to < 1e-4 Wh.
        let alpha = atan2(10.0, 100.0);
        let ds_sloped = hypot(100.0, 10.0);
        let dt_sloped = ds_sloped / 1.2;
        let f_roll = 0.08 * 300.0 * GRAVITY_M_S2 * cos(alpha);
        let f_grade = 300.0 * GRAVITY_M_S2 * sin(alpha);
        let expected_up_wh = (((f_roll + f_grade) * 1.2 / 0.78) + 65.0) * dt_sloped / 3600.0;
        let expected_flat_wh =
            ((0.08 * 300.0 * GRAVITY_M_S2 * 1.2 / 0.78) + 65.0) * (100.0 / 1.2) / 3600.0;
        let expected_down_wh = 65.0 * dt_sloped / 3600.0; // P_mech < 0 with regen=0 -> aux only

        assert!(fabs(e_up.energy_wh - expected_up_wh) < 1e-4);
        assert!(fabs(e_flat.energy_wh - expected_flat_wh) < 1e-4);
        assert!(fabs(e_down.energy_wh - expected_down_wh) < 1e-4);
        assert!(e_up.energy_wh > e_flat.energy_wh);
        assert!(e_flat.energy_wh > e_down.energy_wh);

        // Zero regen MUST never yield negative energy (always >= aux * dt / 3600).
        let steep_down = evaluate_segment_energy([0.0, 0.0, 25.0], [0.0, 100.0, 0.0], 1.2, 0.0, &robot)
            .unwrap();
        let dt_steep = hypot(100.0, 25.0) / (robot.nominal_speed_m_s as f64);
        assert!(steep_down.energy_wh >= (robot.aux_power_w as f64) * dt_steep / 3600.0 - 1e-9);
        assert!(steep_down.energy_wh > 0.0);

        // Bounded regen still never yields negative net energy (clamped >= 0).
        let mut regen_robot = robot;
        regen_robot.regen_efficiency = 0.30;
        let regen_down =
            evaluate_segment_energy([0.0, 0.0, 25.0], [0.0, 100.0, 0.0], 1.2, 0.0, &regen_robot)
                .unwrap();
        assert!(regen_down.energy_wh >= 0.0);
        assert!(regen_down.energy_wh < steep_down.energy_wh);
    }

    #[test]
    fn headland_turn_families_containment_curvature_and_tangents() {
        let robot = RobotProfile {
            min_turn_radius_m: 1.8,
            ..RobotProfile::default()
        };
        let cfg = PlannerConfig::default();
        let wide_headland = vec![[-10.0, -10.0], [30.0, -10.0], [30.0, 20.0], [-10.0, 20.0]];

        // 1. Dubins RSR (gap = 6.4 m >= 2 * 1.8 m).
        let dubins = plan_headland_turn(
            Pose2D {
                x_m: 0.0,
                y_m: 0.0,
                heading_rad: FRAC_PI_2,
            },
            0.0,
            Pose2D {
                x_m: 6.4,
                y_m: 0.0,
                heading_rad: -FRAC_PI_2,
            },
            0.0,
            &wide_headland,
            &robot,
            &cfg,
            false,
        )
        .expect("dubins feasible");
        assert_eq!(dubins.kind, TurnKind::DubinsRsr);
        assert!(!dubins.uses_reverse);
        verify_turn_invariants(&dubins, FRAC_PI_2, -FRAC_PI_2, &wide_headland, 1.8);

        // 2. Omega/Bulb forward-only (gap = 3.2 m < 3.6 m, deep headland available).
        let omega = plan_headland_turn(
            Pose2D {
                x_m: 0.0,
                y_m: 0.0,
                heading_rad: FRAC_PI_2,
            },
            0.0,
            Pose2D {
                x_m: 3.2,
                y_m: 0.0,
                heading_rad: -FRAC_PI_2,
            },
            0.0,
            &wide_headland,
            &robot,
            &cfg,
            false,
        )
        .expect("omega feasible");
        assert_eq!(omega.kind, TurnKind::OmegaBulb);
        assert!(!omega.uses_reverse);
        verify_turn_invariants(&omega, FRAC_PI_2, -FRAC_PI_2, &wide_headland, 1.8);

        // 3. Tight headland depth (2.3 m): Omega needs ~3.0 m so solver must choose Fishtail K-turn!
        let shallow_headland = vec![[-10.0, -0.2], [30.0, -0.2], [30.0, 2.3], [-10.0, 2.3]];
        let fishtail = plan_headland_turn(
            Pose2D {
                x_m: 0.0,
                y_m: 0.0,
                heading_rad: FRAC_PI_2,
            },
            0.0,
            Pose2D {
                x_m: 3.2,
                y_m: 0.0,
                heading_rad: -FRAC_PI_2,
            },
            0.0,
            &shallow_headland,
            &robot,
            &cfg,
            false,
        )
        .expect("fishtail feasible in shallow headland");
        assert_eq!(fishtail.kind, TurnKind::FishtailKTurn);
        assert!(fishtail.uses_reverse);
        verify_turn_invariants(&fishtail, FRAC_PI_2, -FRAC_PI_2, &shallow_headland, 1.8);

        // 4. Zero-turn skid-steer (`min_turn_radius_m == 0.0`).
        let skid_robot = RobotProfile {
            min_turn_radius_m: 0.0,
            ..robot
        };
        let skid = plan_headland_turn(
            Pose2D {
                x_m: 0.0,
                y_m: 0.0,
                heading_rad: FRAC_PI_2,
            },
            0.0,
            Pose2D {
                x_m: 3.2,
                y_m: 0.0,
                heading_rad: -FRAC_PI_2,
            },
            0.0,
            &shallow_headland,
            &skid_robot,
            &cfg,
            false,
        )
        .expect("skid-steer feasible");
        assert_eq!(skid.kind, TurnKind::SkidSteer);
        assert!(polyline_inside_polygon(&skid.waypoints, &shallow_headland, 0.0));
    }

    fn verify_turn_invariants(
        turn: &HeadlandTurn,
        exit_heading: f64,
        entry_heading: f64,
        headland: &[[f64; 2]],
        r_min: f64,
    ) {
        assert!(polyline_inside_polygon(&turn.waypoints, headland, 0.0));
        let curv = max_polyline_curvature(&turn.waypoints, turn.uses_reverse);
        assert!(
            curv <= 1.0 / r_min + 1e-5,
            "curvature {curv} exceeded limit {}",
            1.0 / r_min + 1e-5
        );
        let n = turn.waypoints.len();
        let h_start = heading_2d(
            [turn.waypoints[0][0], turn.waypoints[0][1]],
            [turn.waypoints[1][0], turn.waypoints[1][1]],
        );
        let h_end = heading_2d(
            [turn.waypoints[n - 2][0], turn.waypoints[n - 2][1]],
            [turn.waypoints[n - 1][0], turn.waypoints[n - 1][1]],
        );
        assert!(
            fabs(angle_diff(h_start, exit_heading)) <= 0.01,
            "start tangent mismatch: {}",
            fabs(angle_diff(h_start, exit_heading))
        );
        assert!(
            fabs(angle_diff(h_end, entry_heading)) <= 0.01,
            "end tangent mismatch: {}",
            fabs(angle_diff(h_end, entry_heading))
        );
    }

    #[test]
    fn adversarial_hazards_and_cross_aisle_splitting() {
        let headland = vec![[-10.0, -10.0], [30.0, -10.0], [30.0, 220.0], [-10.0, 220.0]];
        let dock = [0.0, -5.0, 0.0];
        let robot = RobotProfile::default();
        let cfg = PlannerConfig::default();

        // 1. Longitudinal slope exceeded (35% > 30% limit).
        let steep_row = RowPolyline {
            row_id: 1,
            waypoints: vec![[0.0, 0.0, 0.0], [0.0, 100.0, 35.0]],
            width_m: 3.2,
            passes_required: 1,
        };
        let err = plan_mission(&[steep_row], &headland, dock, &robot, &cfg).unwrap_err();
        assert!(matches!(
            err,
            PlanError::HazardDetected {
                row_id: Some(1),
                hazard: SegmentHazard::SlopeExceeded { .. },
                ..
            }
        ));

        // 2. Cross-slope exceeded via DEM (25% East-West roll slope > 18% limit).
        let dem_steep_cross = DemGrid {
            origin_east_m: -20.0,
            origin_north_m: -20.0,
            cell_size_m: 10.0,
            cols: 8,
            rows: 16,
            elevations_m: (0..16)
                .flat_map(|_| (0..8).map(|c| (c as f32) * 2.5)) // 2.5m per 10m = 25% cross-slope!
                .collect(),
        };
        let flat_row = RowPolyline {
            row_id: 2,
            waypoints: vec![[0.0, 0.0, 5.0], [0.0, 80.0, 5.0]],
            width_m: 3.2,
            passes_required: 1,
        };
        let cfg_dem = PlannerConfig {
            dem: Some(dem_steep_cross),
            ..PlannerConfig::default()
        };
        let err = plan_mission(&[flat_row], &headland, dock, &robot, &cfg_dem).unwrap_err();
        assert!(matches!(
            err,
            PlanError::HazardDetected {
                hazard: SegmentHazard::SlopeExceeded { .. },
                ..
            }
        ));

        // 3. Single row exceeds small battery -> RowExceedsBattery error.
        let long_row = RowPolyline {
            row_id: 7,
            waypoints: vec![[0.0, 0.0, 0.0], [0.0, 100.0, 4.0], [0.0, 200.0, 8.0]],
            width_m: 3.2,
            passes_required: 1,
        };
        let mid_dock = [-5.0, 100.0, 4.0];
        let small_bat = RobotProfile {
            battery_wh: 50.0,
            ..robot
        };
        let err = plan_mission(
            core::slice::from_ref(&long_row),
            &headland,
            mid_dock,
            &small_bat,
            &cfg,
        )
        .unwrap_err();
        assert!(matches!(err, PlanError::RowExceedsBattery { row_id: 7, .. }));

        // 4. Providing a CrossAisle at waypoint index 1 splits the oversized row into 2 feasible sorties!
        let cfg_aisle = PlannerConfig {
            cross_aisles: vec![CrossAisle {
                row_id: 7,
                waypoint_index: 1,
            }],
            ..PlannerConfig::default()
        };
        let split_plan = plan_mission(
            core::slice::from_ref(&long_row),
            &headland,
            mid_dock,
            &small_bat,
            &cfg_aisle,
        )
        .expect("cross-aisle split should succeed");
        assert!(split_plan.sorties.len() >= 2);
        assert!(split_plan
            .warnings
            .iter()
            .any(|w| matches!(w, PlanWarning::RowSplitAtCrossAisle { row_id: 7, waypoint_index: 1 })));
        let report = validate_mission(
            &[long_row],
            &headland,
            mid_dock,
            &small_bat,
            &cfg_aisle,
            &split_plan,
        );
        assert!(report.is_valid, "violations: {:?}", report.violations);

        // 5. Invalid inputs: empty rows, bad robot, duplicate row IDs.
        assert!(matches!(
            plan_mission(&[], &headland, dock, &robot, &cfg),
            Err(PlanError::EmptyField)
        ));
        let mut bad_robot = robot;
        bad_robot.safety_margin = 0.5;
        assert!(matches!(bad_robot.validate(), Err(PlanError::InvalidInput(_))));
    }

    #[test]
    fn fifty_randomized_sloped_field_scenarios_strict_invariants() {
        let mut rng = Rng::new(0x5EB_9A74_2026_u64);

        for scenario in 0..50 {
            let num_rows = rng.range_usize(10, 150);
            let row_spacing = rng.range_f64(2.4, 4.5);
            let avg_len = rng.range_f64(45.0, 120.0);
            let grade_pct = rng.range_f64(0.0, 22.0);
            let battery_wh = rng.range_f64(300.0, 2000.0) as f32;
            let reserve_soc_pct = rng.range_f64(15.0, 25.0) as f32;
            let min_turn_radius_m = if scenario % 7 == 0 {
                0.0
            } else {
                rng.range_f64(1.2, 2.2) as f32
            };
            let passes_required = if scenario % 5 == 0 { 2u8 } else { 1u8 };

            let robot = RobotProfile {
                mass_kg: rng.range_f64(180.0, 340.0) as f32,
                battery_wh,
                reserve_soc_pct,
                safety_margin: 1.15,
                nominal_speed_m_s: 1.2,
                headland_speed_m_s: 0.6,
                min_turn_radius_m,
                aux_power_w: 60.0,
                rolling_coeff: 0.08,
                drive_efficiency: 0.78,
                regen_efficiency: if scenario % 4 == 0 { 0.2 } else { 0.0 },
                max_long_slope_pct: 30.0,
                max_cross_slope_pct: 18.0,
            };

            let span_x = ((num_rows - 1) as f64) * row_spacing;
            let pad = 12.0;
            let mut rows = Vec::with_capacity(num_rows);
            let mut max_y = 0.0_f64;
            for i in 0..num_rows {
                let x = (i as f64) * row_spacing;
                let len = avg_len * rng.range_f64(0.85, 1.15);
                if len > max_y {
                    max_y = len;
                }
                let local_grade = (grade_pct * rng.range_f64(0.7, 1.0)) / 100.0;
                rows.push(RowPolyline {
                    row_id: (i + 1) as u32,
                    waypoints: vec![
                        [x, 0.0, 0.0],
                        [x, 0.5 * len, 0.5 * len * local_grade],
                        [x, len, len * local_grade],
                    ],
                    width_m: row_spacing as f32,
                    passes_required,
                });
            }

            let headland = vec![
                [-pad, -pad],
                [span_x + pad, -pad],
                [span_x + pad, max_y + pad],
                [-pad, max_y + pad],
            ];
            let dock = [0.5 * span_x, -6.0, 0.0];
            let cfg = PlannerConfig {
                max_local_search_iters: 4,
                ..PlannerConfig::default()
            };

            let res = plan_mission(&rows, &headland, dock, &robot, &cfg);
            match res {
                Ok(plan) => {
                    let report = validate_mission(&rows, &headland, dock, &robot, &cfg, &plan);
                    assert!(
                        report.is_valid,
                        "scenario {scenario} (rows={num_rows}, grade={grade_pct:.1}%, bat={battery_wh:.0}Wh) failed validation: {:?}",
                        report.violations
                    );
                    for sortie in &plan.sorties {
                        assert!(
                            sortie.min_soc_pct + 1e-3 >= robot.reserve_soc_pct,
                            "scenario {scenario} sortie {} SoC {} < {}",
                            sortie.sortie_index,
                            sortie.min_soc_pct,
                            robot.reserve_soc_pct
                        );
                    }
                    let samples = simulate_mission_energy(&plan, &robot, &cfg);
                    assert!(!samples.is_empty());
                }
                Err(PlanError::RowExceedsBattery { .. }) => {
                    // Acceptable only when small random battery cannot physically reach the farthest row.
                    assert!(battery_wh < 600.0);
                }
                Err(other) => {
                    panic!(
                        "scenario {scenario} (rows={num_rows}, grade={grade_pct:.1}%, bat={battery_wh:.0}Wh) unexpected error: {other}"
                    );
                }
            }
        }
    }

    #[test]
    fn batch_and_large_field_execution_paths_match_sequential_output() {
        // Batch API: same order and values as individual sequential solves.
        let inputs: Vec<MissionInput> = [12usize, 40, 100, 7]
            .iter()
            .map(|&n| synthetic_field_with_rows(n))
            .collect();
        let batch = plan_missions_batch(&inputs);
        assert_eq!(batch.len(), inputs.len());
        for (input, got) in inputs.iter().zip(&batch) {
            let want = plan_mission(
                &input.rows,
                &input.headland_boundary,
                input.dock_xyz_m,
                &input.robot,
                &input.config,
            );
            assert_eq!(got, &want);
        }
        assert_eq!(synthetic_field_with_rows(100), synthetic_benchmark_field());

        // 300 rows crosses the multi-core threshold: the parallel path must equal the
        // single-threaded path bit for bit, and runtime SIMD dispatch must equal the baseline.
        let big = synthetic_field_with_rows(300);
        let solve = |parallel: bool| {
            crate::planner::plan_mission_with(
                &big.rows,
                &big.headland_boundary,
                big.dock_xyz_m,
                &big.robot,
                &big.config,
                crate::planner::ExecOpts { parallel },
            )
            .expect("300-row plan succeeds")
        };
        let single = solve(false);
        assert_eq!(solve(true), single);
        #[cfg(feature = "simd")]
        {
            crate::simd::set_force_baseline(true);
            let baseline = solve(false);
            crate::simd::set_force_baseline(false);
            assert_eq!(baseline, single);
        }
        let report = validate_mission(
            &big.rows,
            &big.headland_boundary,
            big.dock_xyz_m,
            &big.robot,
            &big.config,
            &single,
        );
        assert!(report.is_valid, "300-row plan invalid: {:?}", report.violations);
    }

    #[test]
    fn fast_preview_keeps_invariants_gates_and_energy_within_half_percent() {
        let input = synthetic_benchmark_field();
        let fast_cfg = input.config.clone().with_fast_preview();
        assert_eq!(
            PlannerConfig {
                dem: input.config.dem.clone(),
                ..PlannerConfig::fast_preview()
            },
            fast_cfg
        );
        let plan = |cfg: &PlannerConfig| {
            plan_mission(
                &input.rows,
                &input.headland_boundary,
                input.dock_xyz_m,
                &input.robot,
                cfg,
            )
            .expect("plan succeeds")
        };
        let exact = plan(&input.config);
        let fast = plan(&fast_cfg);
        let mut fast_naive_cfg = fast_cfg.clone();
        fast_naive_cfg.strategy = RoutingStrategy::NaiveSequentialFishtail;
        let fast_naive = plan(&fast_naive_cfg);

        for (cfg, p) in [(&fast_cfg, &fast), (&fast_naive_cfg, &fast_naive)] {
            let report = validate_mission(
                &input.rows,
                &input.headland_boundary,
                input.dock_xyz_m,
                &input.robot,
                cfg,
                p,
            );
            assert!(report.is_valid, "fast preview plan invalid: {:?}", report.violations);
        }
        for s in &fast.sorties {
            assert!(s.min_soc_pct >= input.robot.reserve_soc_pct);
        }

        let e_exact = f64::from(exact.total_energy_wh);
        let e_fast = f64::from(fast.total_energy_wh);
        let delta_pct = 100.0 * (e_fast - e_exact).abs() / e_exact;
        assert!(delta_pct < 0.5, "fast preview energy delta {delta_pct:.3}% >= 0.5%");

        let energy_red = 100.0 * (1.0 - e_fast / f64::from(fast_naive.total_energy_wh));
        let headland_red = 100.0
            * (1.0 - f64::from(fast.headland_distance_m) / f64::from(fast_naive.headland_distance_m));
        assert!(energy_red >= 12.0, "fast preview energy reduction {energy_red:.2}% < 12%");
        assert!(headland_red >= 20.0, "fast preview headland reduction {headland_red:.2}% < 20%");
    }

    #[test]
    fn benchmark_field_optimization_quality_gates() {
        let input = synthetic_benchmark_field();
        let opt_plan = plan_mission(
            &input.rows,
            &input.headland_boundary,
            input.dock_xyz_m,
            &input.robot,
            &input.config,
        )
        .expect("optimized plan succeeds");

        let mut naive_cfg = input.config.clone();
        naive_cfg.strategy = RoutingStrategy::NaiveSequentialFishtail;
        let naive_plan = plan_mission(
            &input.rows,
            &input.headland_boundary,
            input.dock_xyz_m,
            &input.robot,
            &naive_cfg,
        )
        .expect("naive plan succeeds");

        let opt_report = validate_mission(
            &input.rows,
            &input.headland_boundary,
            input.dock_xyz_m,
            &input.robot,
            &input.config,
            &opt_plan,
        );
        assert!(
            opt_report.is_valid,
            "optimized benchmark plan invalid: {:?}",
            opt_report.violations
        );

        let naive_report = validate_mission(
            &input.rows,
            &input.headland_boundary,
            input.dock_xyz_m,
            &input.robot,
            &naive_cfg,
            &naive_plan,
        );
        assert!(
            naive_report.is_valid,
            "naive benchmark plan invalid: {:?}",
            naive_report.violations
        );

        let energy_reduction_pct =
            100.0 * (naive_plan.total_energy_wh - opt_plan.total_energy_wh) / naive_plan.total_energy_wh;
        let headland_reduction_pct = 100.0
            * (naive_plan.headland_distance_m - opt_plan.headland_distance_m)
            / naive_plan.headland_distance_m;

        let summarize = |p: &MissionPlan| {
            let mut row_wh = 0.0_f32;
            let mut turn_wh = 0.0_f32;
            let mut dock_wh = 0.0_f32;
            let mut turn_dist = 0.0_f32;
            let mut dock_dist = 0.0_f32;
            let mut fishtails = 0usize;
            for s in &p.sorties {
                for seg in &s.segments {
                    match seg.kind {
                        SegmentKind::RowScan => row_wh += seg.energy_wh,
                        SegmentKind::HeadlandTurn => {
                            turn_wh += seg.energy_wh;
                            turn_dist += seg.distance_m;
                            if seg.turn_kind == TurnKind::FishtailKTurn {
                                fishtails += 1;
                            }
                        }
                        SegmentKind::TransitFromDock | SegmentKind::TransitToDock => {
                            dock_wh += seg.energy_wh;
                            dock_dist += seg.distance_m;
                        }
                    }
                }
            }
            alloc::format!(
                "sorties={}, total_wh={:.1} (row={:.1}, turn={:.1}, dock={:.1}), headland_m={:.1} (turn={:.1}, dock={:.1}), fishtails={}",
                p.sorties.len(),
                p.total_energy_wh,
                row_wh,
                turn_wh,
                dock_wh,
                p.headland_distance_m,
                turn_dist,
                dock_dist,
                fishtails
            )
        };

        assert!(
            energy_reduction_pct >= 12.0 && headland_reduction_pct >= 20.0,
            "energy_red={:.2}%, headland_red={:.2}%\n  naive: {}\n  opt:   {}",
            energy_reduction_pct,
            headland_reduction_pct,
            summarize(&naive_plan),
            summarize(&opt_plan)
        );
        let _ = PI;
    }

    #[test]
    fn large_field_500_rows_scales_cleanly_with_all_invariants() {
        let num_rows = 500usize;
        let spacing = 3.2_f64;
        let len = 100.0_f64;
        let span_x = ((num_rows - 1) as f64) * spacing;
        let mut rows = Vec::with_capacity(num_rows);
        for i in 0..num_rows {
            let x = (i as f64) * spacing;
            rows.push(RowPolyline {
                row_id: (i + 1) as u32,
                waypoints: vec![[x, 0.0, 0.0], [x, len, 10.0]],
                width_m: spacing as f32,
                passes_required: 1,
            });
        }
        let headland = vec![
            [-12.0, -12.0],
            [span_x + 12.0, -12.0],
            [span_x + 12.0, len + 12.0],
            [-12.0, len + 12.0],
        ];
        let dock = [0.5 * span_x, -6.0, 0.0];
        let robot = RobotProfile {
            battery_wh: 1200.0,
            ..RobotProfile::default()
        };
        let cfg = PlannerConfig::default();
        let plan = plan_mission(&rows, &headland, dock, &robot, &cfg).expect("500-row plan succeeds");
        let report = validate_mission(&rows, &headland, dock, &robot, &cfg, &plan);
        assert!(report.is_valid, "500-row violations: {:?}", report.violations);
    }

    #[test]
    fn planner_workspace_reuse_matches_fresh_plan_across_sizes_and_configs() {
        let f100 = synthetic_benchmark_field();
        let mut f100_fast = f100.clone();
        f100_fast.config = f100_fast.config.with_fast_preview();
        let f40 = synthetic_field_with_rows(40);
        let mut f40_naive = f40.clone();
        f40_naive.config.strategy = RoutingStrategy::NaiveSequentialFishtail;
        let f40_bad = {
            let mut m = synthetic_field_with_rows(40);
            m.robot.battery_wh = 10.0; // triggers RowExceedsBattery to verify error state hygiene
            m
        };

        let ref_100 = plan_mission(
            &f100.rows,
            &f100.headland_boundary,
            f100.dock_xyz_m,
            &f100.robot,
            &f100.config,
        )
        .expect("fresh 100-row exact");
        let ref_fast = plan_mission(
            &f100_fast.rows,
            &f100_fast.headland_boundary,
            f100_fast.dock_xyz_m,
            &f100_fast.robot,
            &f100_fast.config,
        )
        .expect("fresh 100-row fast");
        let ref_40 = plan_mission(
            &f40.rows,
            &f40.headland_boundary,
            f40.dock_xyz_m,
            &f40.robot,
            &f40.config,
        )
        .expect("fresh 40-row");
        let ref_naive = plan_mission(
            &f40_naive.rows,
            &f40_naive.headland_boundary,
            f40_naive.dock_xyz_m,
            &f40_naive.robot,
            &f40_naive.config,
        )
        .expect("fresh 40-row naive");

        // Reuse ONE PlannerWorkspace across different sizes, strategies, configs, and an error.
        let mut ws = PlannerWorkspace::new();
        let p1 = plan_mission_in(
            &f100.rows,
            &f100.headland_boundary,
            f100.dock_xyz_m,
            &f100.robot,
            &f100.config,
            &mut ws,
        )
        .expect("ws 100-row exact #1");
        assert_eq!(p1, ref_100);

        let err = plan_mission_in(
            &f40_bad.rows,
            &f40_bad.headland_boundary,
            f40_bad.dock_xyz_m,
            &f40_bad.robot,
            &f40_bad.config,
            &mut ws,
        );
        assert!(matches!(err, Err(PlanError::RowExceedsBattery { .. })));

        let p2 = plan_mission_in(
            &f40.rows,
            &f40.headland_boundary,
            f40.dock_xyz_m,
            &f40.robot,
            &f40.config,
            &mut ws,
        )
        .expect("ws 40-row after error");
        assert_eq!(p2, ref_40);

        let p3 = plan_mission_in(
            &f100_fast.rows,
            &f100_fast.headland_boundary,
            f100_fast.dock_xyz_m,
            &f100_fast.robot,
            &f100_fast.config,
            &mut ws,
        )
        .expect("ws 100-row fast");
        assert_eq!(p3, ref_fast);

        let p4 = plan_mission_in(
            &f40_naive.rows,
            &f40_naive.headland_boundary,
            f40_naive.dock_xyz_m,
            &f40_naive.robot,
            &f40_naive.config,
            &mut ws,
        )
        .expect("ws 40-row naive");
        assert_eq!(p4, ref_naive);

        let p5 = plan_mission_in(
            &f100.rows,
            &f100.headland_boundary,
            f100.dock_xyz_m,
            &f100.robot,
            &f100.config,
            &mut ws,
        )
        .expect("ws 100-row exact #2");
        assert_eq!(p5, ref_100);
    }

    #[cfg(all(feature = "std", feature = "libm"))]
    #[test]
    fn std_and_libm_math_numerical_equivalence() {
        for &x in &[0.0_f64, 0.25, 1.0, 2.5, 10.75, 144.0] {
            assert!(fabs(crate::math::sqrt(x) - crate::math::libm_reference_sqrt(x)) < 1e-12);
        }
        for &a in &[-2.5_f64, -1.0, -0.3, 0.0, 0.4, 1.2, 3.0] {
            assert!(fabs(crate::math::sin(a) - libm::sin(a)) < 1e-12);
            assert!(fabs(crate::math::cos(a) - libm::cos(a)) < 1e-12);
            assert!(fabs(crate::math::atan2(a, 1.7) - libm::atan2(a, 1.7)) < 1e-12);
            assert!(fabs(crate::math::ceil(a) - libm::ceil(a)) < 1e-12);
            assert!(fabs(crate::math::fabs(a) - libm::fabs(a)) < 1e-12);
        }
        for &c in &[-1.0_f64, -0.5, 0.0, 0.5, 1.0] {
            assert!(fabs(crate::math::acos(c) - libm::acos(c)) < 1e-12);
        }
    }
}
