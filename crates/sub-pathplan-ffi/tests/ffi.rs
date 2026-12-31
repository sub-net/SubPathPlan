use std::ffi::{c_char, CStr};
use std::ptr;

use sub_pathplan::{
    sub_pathplan_config_default, sub_pathplan_last_error, sub_pathplan_last_error_code,
    sub_pathplan_plan, sub_pathplan_plan_free, sub_pathplan_plan_json, sub_pathplan_plan_summary,
    sub_pathplan_plan_to_json, sub_pathplan_robot_profile_default, sub_pathplan_sortie_summary,
    sub_pathplan_string_free, sub_pathplan_version, SubMissionPlan, SubMissionSummary, SubPoint2D,
    SubPoint3D, SubPlannerConfig, SubRobotProfile, SubRowPolyline, SubSortieSummary,
    SUB_PATHPLAN_ERR_EMPTY_FIELD, SUB_PATHPLAN_ERR_HAZARD, SUB_PATHPLAN_ERR_INVALID_ARG,
    SUB_PATHPLAN_ERR_JSON, SUB_PATHPLAN_ERR_NULL_POINTER, SUB_PATHPLAN_ERR_ROW_EXCEEDS_BATTERY,
    SUB_PATHPLAN_OK, SUB_PATHPLAN_STRATEGY_NAIVE_FISHTAIL_FAST,
    SUB_PATHPLAN_STRATEGY_OPTIMIZED_FAST,
};
use sub_pathplan_core::{MissionInput, MissionPlan, PlannerConfig, RobotProfile, RowPolyline};

fn last_error_str() -> String {
    // SAFETY: `sub_pathplan_last_error` always returns a valid NUL-terminated pointer.
    unsafe { CStr::from_ptr(sub_pathplan_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn sample_headland() -> Vec<SubPoint2D> {
    vec![
        SubPoint2D {
            x_m: -15.0,
            y_m: -15.0,
        },
        SubPoint2D {
            x_m: 45.0,
            y_m: -15.0,
        },
        SubPoint2D {
            x_m: 45.0,
            y_m: 75.0,
        },
        SubPoint2D {
            x_m: -15.0,
            y_m: 75.0,
        },
    ]
}

fn sample_row_waypoints() -> Vec<Vec<SubPoint3D>> {
    // 6 parallel N-S rows spaced 3.5 m apart on a gentle 8% uphill north grade.
    (0..6)
        .map(|i| {
            let x = (i as f64) * 3.5;
            vec![
                SubPoint3D {
                    x_m: x,
                    y_m: 0.0,
                    z_m: 0.0,
                },
                SubPoint3D {
                    x_m: x,
                    y_m: 30.0,
                    z_m: 2.4,
                },
                SubPoint3D {
                    x_m: x,
                    y_m: 60.0,
                    z_m: 4.8,
                },
            ]
        })
        .collect()
}

#[test]
fn version_and_null_guards() {
    let ver = unsafe { CStr::from_ptr(sub_pathplan_version()) }
        .to_str()
        .unwrap();
    assert_eq!(ver, env!("CARGO_PKG_VERSION"));

    unsafe {
        assert_eq!(
            sub_pathplan_robot_profile_default(ptr::null_mut()),
            SUB_PATHPLAN_ERR_NULL_POINTER
        );
        assert_eq!(sub_pathplan_last_error_code(), SUB_PATHPLAN_ERR_NULL_POINTER);
        assert!(!last_error_str().is_empty());

        // Free helpers and version query must preserve last_error.
        sub_pathplan_plan_free(ptr::null_mut());
        sub_pathplan_string_free(ptr::null_mut());
        let _ = sub_pathplan_version();
        assert_eq!(sub_pathplan_last_error_code(), SUB_PATHPLAN_ERR_NULL_POINTER);

        assert_eq!(
            sub_pathplan_config_default(ptr::null_mut()),
            SUB_PATHPLAN_ERR_NULL_POINTER
        );
        assert_eq!(
            sub_pathplan_plan_summary(ptr::null(), ptr::null_mut()),
            SUB_PATHPLAN_ERR_NULL_POINTER
        );
        assert_eq!(
            sub_pathplan_sortie_summary(ptr::null(), 0, ptr::null_mut()),
            SUB_PATHPLAN_ERR_NULL_POINTER
        );
        assert_eq!(
            sub_pathplan_plan_to_json(ptr::null(), ptr::null_mut(), ptr::null_mut()),
            SUB_PATHPLAN_ERR_NULL_POINTER
        );
        assert_eq!(
            sub_pathplan_plan_json(ptr::null(), 0, ptr::null_mut(), ptr::null_mut()),
            SUB_PATHPLAN_ERR_NULL_POINTER
        );
    }
}

#[test]
fn validates_non_finite_and_overflow_arguments() {
    let mut robot = SubRobotProfile::from(RobotProfile::default());
    let mut cfg = SubPlannerConfig::from(&PlannerConfig::default());
    let dock = SubPoint3D {
        x_m: -5.0,
        y_m: -5.0,
        z_m: 0.0,
    };
    let headland = sample_headland();
    let mut plan: *mut SubMissionPlan = ptr::null_mut();

    unsafe {
        // Non-finite dock coordinate.
        let bad_dock = SubPoint3D {
            x_m: f64::NAN,
            y_m: 0.0,
            z_m: 0.0,
        };
        assert_eq!(
            sub_pathplan_plan(
                ptr::null(),
                0,
                headland.as_ptr(),
                headland.len(),
                &bad_dock,
                &robot,
                &cfg,
                &mut plan,
            ),
            SUB_PATHPLAN_ERR_INVALID_ARG
        );
        assert!(plan.is_null());

        // Non-finite robot field.
        robot.mass_kg = f32::INFINITY;
        assert_eq!(
            sub_pathplan_plan(
                ptr::null(),
                0,
                headland.as_ptr(),
                headland.len(),
                &dock,
                &robot,
                &cfg,
                &mut plan,
            ),
            SUB_PATHPLAN_ERR_INVALID_ARG
        );
        assert_eq!(sub_pathplan_robot_profile_default(&mut robot), SUB_PATHPLAN_OK);

        // Invalid strategy code.
        cfg.strategy = 99;
        assert_eq!(
            sub_pathplan_plan(
                ptr::null(),
                0,
                headland.as_ptr(),
                headland.len(),
                &dock,
                &robot,
                &cfg,
                &mut plan,
            ),
            SUB_PATHPLAN_ERR_INVALID_ARG
        );
        assert_eq!(sub_pathplan_config_default(&mut cfg), SUB_PATHPLAN_OK);

        // Length overflow on rows.
        let dummy_row = SubRowPolyline {
            waypoints: ptr::null(),
            waypoint_count: 0,
            row_id: 1,
            width_m: 3.0,
            passes_required: 1,
            _reserved: [0; 3],
        };
        assert_eq!(
            sub_pathplan_plan(
                &dummy_row,
                usize::MAX,
                headland.as_ptr(),
                headland.len(),
                &dock,
                &robot,
                &cfg,
                &mut plan,
            ),
            SUB_PATHPLAN_ERR_INVALID_ARG
        );

        // Empty field.
        assert_eq!(
            sub_pathplan_plan(
                ptr::null(),
                0,
                headland.as_ptr(),
                headland.len(),
                &dock,
                &robot,
                &cfg,
                &mut plan,
            ),
            SUB_PATHPLAN_ERR_EMPTY_FIELD
        );
        assert!(plan.is_null());
    }
}

#[test]
fn plans_sloped_field_exports_json_and_reports_summaries() {
    let mut robot = SubRobotProfile::from(RobotProfile::default());
    let mut cfg = SubPlannerConfig::from(&PlannerConfig::default());
    unsafe {
        assert_eq!(sub_pathplan_robot_profile_default(&mut robot), SUB_PATHPLAN_OK);
        assert_eq!(sub_pathplan_config_default(&mut cfg), SUB_PATHPLAN_OK);
    }

    let headland = sample_headland();
    let wps = sample_row_waypoints();
    let rows: Vec<SubRowPolyline> = wps
        .iter()
        .enumerate()
        .map(|(i, pts)| SubRowPolyline {
            waypoints: pts.as_ptr(),
            waypoint_count: pts.len(),
            row_id: (i + 1) as u32,
            width_m: 3.5,
            passes_required: 1,
            _reserved: [0; 3],
        })
        .collect();
    let dock = SubPoint3D {
        x_m: -5.0,
        y_m: -5.0,
        z_m: 0.0,
    };

    let mut plan: *mut SubMissionPlan = ptr::null_mut();
    unsafe {
        let rc = sub_pathplan_plan(
            rows.as_ptr(),
            rows.len(),
            headland.as_ptr(),
            headland.len(),
            &dock,
            &robot,
            &cfg,
            &mut plan,
        );
        assert_eq!(rc, SUB_PATHPLAN_OK, "plan failed: {}", last_error_str());
        assert!(!plan.is_null());

        let mut summary = SubMissionSummary::default();
        assert_eq!(sub_pathplan_plan_summary(plan, &mut summary), SUB_PATHPLAN_OK);
        assert!(summary.sortie_count >= 1);
        assert!(summary.total_energy_wh > 0.0);
        assert!(summary.productive_distance_m >= 359.0);
        assert!(summary.min_soc_pct >= robot.reserve_soc_pct - 1e-3);

        let mut sortie = SubSortieSummary::default();
        assert_eq!(
            sub_pathplan_sortie_summary(plan, 0, &mut sortie),
            SUB_PATHPLAN_OK
        );
        assert_eq!(sortie.sortie_index, 0);
        assert!(sortie.segment_count >= 3);
        assert!(sortie.min_soc_pct >= robot.reserve_soc_pct - 1e-3);

        assert_eq!(
            sub_pathplan_sortie_summary(plan, summary.sortie_count, &mut sortie),
            SUB_PATHPLAN_ERR_INVALID_ARG
        );

        let mut json_ptr: *mut c_char = ptr::null_mut();
        let mut json_len: usize = 0;
        assert_eq!(
            sub_pathplan_plan_to_json(plan, &mut json_ptr, &mut json_len),
            SUB_PATHPLAN_OK
        );
        assert!(!json_ptr.is_null());
        assert!(json_len > 0);
        let json_str = CStr::from_ptr(json_ptr).to_str().unwrap();
        assert_eq!(json_str.len(), json_len);
        let parsed: MissionPlan = serde_json::from_str(json_str).unwrap();
        assert_eq!(parsed.sorties.len(), summary.sortie_count as usize);

        sub_pathplan_string_free(json_ptr);
        sub_pathplan_plan_free(plan);
    }
}

#[test]
fn rejects_slope_hazard_and_battery_overflow() {
    let mut robot = SubRobotProfile::from(RobotProfile::default());
    let headland = sample_headland();
    let dock = SubPoint3D {
        x_m: -5.0,
        y_m: -5.0,
        z_m: 0.0,
    };

    // 45% longitudinal grade exceeds default 30% max_long_slope_pct.
    let steep_pts = [
        SubPoint3D {
            x_m: 0.0,
            y_m: 0.0,
            z_m: 0.0,
        },
        SubPoint3D {
            x_m: 0.0,
            y_m: 40.0,
            z_m: 18.0,
        },
    ];
    let steep_row = SubRowPolyline {
        waypoints: steep_pts.as_ptr(),
        waypoint_count: steep_pts.len(),
        row_id: 1,
        width_m: 3.5,
        passes_required: 1,
        _reserved: [0; 3],
    };

    let mut plan: *mut SubMissionPlan = ptr::null_mut();
    unsafe {
        let rc = sub_pathplan_plan(
            &steep_row,
            1,
            headland.as_ptr(),
            headland.len(),
            &dock,
            &robot,
            ptr::null(),
            &mut plan,
        );
        assert_eq!(rc, SUB_PATHPLAN_ERR_HAZARD);
        assert!(plan.is_null());
        assert!(!last_error_str().is_empty());
    }

    // Tiny battery cannot cover even a single 60 m row + dock return.
    robot.battery_wh = 5.0;
    let gentle_pts = [
        SubPoint3D {
            x_m: 0.0,
            y_m: 0.0,
            z_m: 0.0,
        },
        SubPoint3D {
            x_m: 0.0,
            y_m: 60.0,
            z_m: 3.0,
        },
    ];
    let gentle_row = SubRowPolyline {
        waypoints: gentle_pts.as_ptr(),
        waypoint_count: gentle_pts.len(),
        row_id: 2,
        width_m: 3.5,
        passes_required: 1,
        _reserved: [0; 3],
    };
    unsafe {
        let rc = sub_pathplan_plan(
            &gentle_row,
            1,
            headland.as_ptr(),
            headland.len(),
            &dock,
            &robot,
            ptr::null(),
            &mut plan,
        );
        assert_eq!(rc, SUB_PATHPLAN_ERR_ROW_EXCEEDS_BATTERY);
        assert!(plan.is_null());
    }
}

#[test]
fn plan_json_roundtrip_and_error_cases() {
    let input = MissionInput {
        rows: vec![
            RowPolyline {
                row_id: 1,
                waypoints: vec![[0.0, 0.0, 0.0], [0.0, 50.0, 3.0]],
                width_m: 3.5,
                passes_required: 1,
            },
            RowPolyline {
                row_id: 2,
                waypoints: vec![[4.0, 0.0, 0.0], [4.0, 50.0, 3.0]],
                width_m: 3.5,
                passes_required: 1,
            },
        ],
        headland_boundary: vec![[-12.0, -12.0], [20.0, -12.0], [20.0, 62.0], [-12.0, 62.0]],
        dock_xyz_m: [-4.0, -4.0, 0.0],
        robot: RobotProfile::default(),
        config: PlannerConfig::default(),
    };
    let in_json = serde_json::to_string(&input).unwrap();
    let mut out_ptr: *mut c_char = ptr::null_mut();
    let mut out_len: usize = 0;

    unsafe {
        let rc = sub_pathplan_plan_json(
            in_json.as_ptr().cast::<c_char>(),
            in_json.len(),
            &mut out_ptr,
            &mut out_len,
        );
        assert_eq!(rc, SUB_PATHPLAN_OK, "plan_json failed: {}", last_error_str());
        assert!(!out_ptr.is_null());
        let out_str = CStr::from_ptr(out_ptr).to_str().unwrap();
        assert_eq!(out_str.len(), out_len);
        let plan: MissionPlan = serde_json::from_str(out_str).unwrap();
        assert!(!plan.sorties.is_empty());
        sub_pathplan_string_free(out_ptr);

        // Malformed JSON -> SUB_PATHPLAN_ERR_JSON.
        let bad = "{not-valid-json";
        let rc_bad = sub_pathplan_plan_json(
            bad.as_ptr().cast::<c_char>(),
            bad.len(),
            &mut out_ptr,
            &mut out_len,
        );
        assert_eq!(rc_bad, SUB_PATHPLAN_ERR_JSON);
        assert!(out_ptr.is_null());
        assert_eq!(out_len, 0);
    }
}

#[test]
fn rejects_misaligned_pointers_and_preserves_32_byte_config_abi() {
    // Preserve exact 32-byte v0.4.0 ABI layout on libsub_pathplan.so.0.
    assert_eq!(core::mem::size_of::<SubPlannerConfig>(), 32);

    let mut robot = SubRobotProfile::from(RobotProfile::default());
    let mut cfg = SubPlannerConfig::from(&PlannerConfig::default());
    let headland = sample_headland();
    let wps = sample_row_waypoints();
    let dock = SubPoint3D {
        x_m: -5.0,
        y_m: -5.0,
        z_m: 0.0,
    };

    // Unaligned non-null pointers (offset by 1 byte inside an aligned buffer) must be rejected cleanly.
    let mut buf = [0u64; 32];
    let unaligned_byte = unsafe { buf.as_mut_ptr().cast::<u8>().add(1) };
    let mut plan: *mut SubMissionPlan = ptr::null_mut();

    unsafe {
        assert_eq!(
            sub_pathplan_robot_profile_default(unaligned_byte.cast::<SubRobotProfile>()),
            SUB_PATHPLAN_ERR_INVALID_ARG
        );
        assert_eq!(
            sub_pathplan_config_default(unaligned_byte.cast::<SubPlannerConfig>()),
            SUB_PATHPLAN_ERR_INVALID_ARG
        );

        let misaligned_row = SubRowPolyline {
            waypoints: unaligned_byte.cast::<SubPoint3D>(),
            waypoint_count: 2,
            row_id: 1,
            width_m: 3.5,
            passes_required: 1,
            _reserved: [0; 3],
        };
        assert_eq!(
            sub_pathplan_plan(
                &misaligned_row,
                1,
                headland.as_ptr(),
                headland.len(),
                &dock,
                &robot,
                &cfg,
                &mut plan,
            ),
            SUB_PATHPLAN_ERR_INVALID_ARG
        );
        assert!(plan.is_null());

        assert_eq!(
            sub_pathplan_plan(
                ptr::null(),
                0,
                unaligned_byte.cast::<SubPoint2D>(),
                4,
                &dock,
                &robot,
                &cfg,
                &mut plan,
            ),
            SUB_PATHPLAN_ERR_INVALID_ARG
        );
        assert!(plan.is_null());

        // Fast-preview strategy codes work ABI-safely through the 32-byte SubPlannerConfig.
        assert_eq!(sub_pathplan_robot_profile_default(&mut robot), SUB_PATHPLAN_OK);
        assert_eq!(sub_pathplan_config_default(&mut cfg), SUB_PATHPLAN_OK);

        let rows: Vec<SubRowPolyline> = wps
            .iter()
            .enumerate()
            .map(|(i, pts)| SubRowPolyline {
                waypoints: pts.as_ptr(),
                waypoint_count: pts.len(),
                row_id: (i + 1) as u32,
                width_m: 3.5,
                passes_required: 1,
                _reserved: [0; 3],
            })
            .collect();

        for strat in [
            SUB_PATHPLAN_STRATEGY_OPTIMIZED_FAST,
            SUB_PATHPLAN_STRATEGY_NAIVE_FISHTAIL_FAST,
        ] {
            cfg.strategy = strat;
            let rc = sub_pathplan_plan(
                rows.as_ptr(),
                rows.len(),
                headland.as_ptr(),
                headland.len(),
                &dock,
                &robot,
                &cfg,
                &mut plan,
            );
            assert_eq!(
                rc,
                SUB_PATHPLAN_OK,
                "fast strategy {strat} failed: {}",
                last_error_str()
            );
            assert!(!plan.is_null());
            sub_pathplan_plan_free(plan);
            plan = ptr::null_mut();
        }

        // Out-of-range arc_sample_step_m and unknown strategy are rejected.
        cfg.strategy = SUB_PATHPLAN_STRATEGY_OPTIMIZED_FAST;
        cfg.arc_sample_step_m = 1e-4;
        assert_eq!(
            sub_pathplan_plan(
                rows.as_ptr(),
                rows.len(),
                headland.as_ptr(),
                headland.len(),
                &dock,
                &robot,
                &cfg,
                &mut plan,
            ),
            SUB_PATHPLAN_ERR_INVALID_ARG
        );
        assert!(plan.is_null());

        assert_eq!(sub_pathplan_config_default(&mut cfg), SUB_PATHPLAN_OK);
        cfg.strategy = 4;
        assert_eq!(
            sub_pathplan_plan(
                rows.as_ptr(),
                rows.len(),
                headland.as_ptr(),
                headland.len(),
                &dock,
                &robot,
                &cfg,
                &mut plan,
            ),
            SUB_PATHPLAN_ERR_INVALID_ARG
        );
        assert!(plan.is_null());
    }
}
