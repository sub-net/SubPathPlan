use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;
use libm::{atan2, ceil, cos, fabs, hypot, sin};

use crate::energy::{evaluate_polyline, headland_scrub_energy_wh, soc_pct_after_energy};
use crate::geometry::{
    angle_diff, dist_2d, heading_2d, max_polyline_curvature, polyline_inside_polygon,
    signed_distance_to_polygon, validate_headland_polygon,
};
use crate::headland::{plan_headland_transit, plan_headland_turn};
use crate::types::{
    DemGrid, HeadlandTurn, MissionPlan, PlanError, PlanWarning, PlannedSegment, PlannerConfig,
    Pose2D, RobotProfile, RoutingStrategy, RowDirection, RowPolyline, SegmentKind, SortiePlan,
    TurnKind, ValidationReport, ValidationViolation,
};

type SortieItem = (usize, RowDirection, Option<HeadlandTurn>);
type RawSorties = Vec<Vec<SortieItem>>;

#[derive(Clone, Debug)]
struct Task {
    row_id: u32,
    pass_index: u8,
    fwd_waypoints: Vec<[f64; 3]>,
    rev_waypoints: Vec<[f64; 3]>,
    fwd_dist: f64,
    fwd_dur: f64,
    fwd_wh: f64,
    fwd_max_long: f64,
    fwd_max_cross: f64,
    rev_dist: f64,
    rev_dur: f64,
    rev_wh: f64,
    rev_max_long: f64,
    rev_max_cross: f64,
    /// Pose when entering the row in Forward direction (`waypoints[0] -> waypoints[1]`).
    fwd_entry: Pose2D,
    /// Pose when exiting the row in Forward direction (`waypoints[n-2] -> waypoints[n-1]`).
    fwd_exit: Pose2D,
    /// Pose when entering the row in Reverse direction (`waypoints[n-1] -> waypoints[n-2]`).
    rev_entry: Pose2D,
    /// Pose when exiting the row in Reverse direction (`waypoints[1] -> waypoints[0]`).
    rev_exit: Pose2D,
    /// Midpoint XY for spatial ordering.
    midpoint: [f64; 2],
    /// Precomputed dock transits: [0]=Forward, [1]=Reverse.
    dock_to_entry: [TransitCache; 2],
    exit_to_dock: [TransitCache; 2],
}

#[derive(Clone, Debug)]
struct TransitCache {
    waypoints: Vec<[f64; 3]>,
    dist: f64,
    dur: f64,
    wh: f64,
    max_long: f64,
    max_cross: f64,
}

impl Task {
    #[inline]
    fn dir_idx(dir: RowDirection) -> usize {
        match dir {
            RowDirection::Forward => 0,
            RowDirection::Reverse => 1,
        }
    }

    #[inline]
    fn row_wh(&self, dir: RowDirection) -> f64 {
        match dir {
            RowDirection::Forward => self.fwd_wh,
            RowDirection::Reverse => self.rev_wh,
        }
    }

    #[inline]
    fn entry_pose(&self, dir: RowDirection) -> Pose2D {
        match dir {
            RowDirection::Forward => self.fwd_entry,
            RowDirection::Reverse => self.rev_entry,
        }
    }

    #[inline]
    fn exit_pose(&self, dir: RowDirection) -> Pose2D {
        match dir {
            RowDirection::Forward => self.fwd_exit,
            RowDirection::Reverse => self.rev_exit,
        }
    }

    #[inline]
    fn entry_z(&self, dir: RowDirection) -> f64 {
        match dir {
            RowDirection::Forward => self.fwd_waypoints[0][2],
            RowDirection::Reverse => self.rev_waypoints[0][2],
        }
    }

    #[inline]
    fn exit_z(&self, dir: RowDirection) -> f64 {
        match dir {
            RowDirection::Forward => self.fwd_waypoints[self.fwd_waypoints.len() - 1][2],
            RowDirection::Reverse => self.rev_waypoints[self.rev_waypoints.len() - 1][2],
        }
    }
}

fn validate_config(cfg: &PlannerConfig) -> Result<(), PlanError> {
    let vals = [
        cfg.turn_scrub_wh_per_rad,
        cfg.turn_slope_factor,
        cfg.reverse_penalty_factor,
        cfg.headland_clearance_m,
        cfg.arc_sample_step_m,
    ];
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(PlanError::InvalidInput(String::from(
            "planner config contains non-finite value",
        )));
    }
    if cfg.turn_scrub_wh_per_rad < 0.0 || cfg.turn_slope_factor < 0.0 {
        return Err(PlanError::InvalidInput(String::from(
            "turn scrub parameters must be non-negative",
        )));
    }
    if cfg.reverse_penalty_factor < 1.0 {
        return Err(PlanError::InvalidInput(String::from(
            "reverse_penalty_factor must be >= 1.0",
        )));
    }
    if cfg.headland_clearance_m < 0.0 {
        return Err(PlanError::InvalidInput(String::from(
            "headland_clearance_m must be non-negative",
        )));
    }
    if cfg.arc_sample_step_m <= 0.0 {
        return Err(PlanError::InvalidInput(String::from(
            "arc_sample_step_m must be positive",
        )));
    }
    if let Some(dem) = &cfg.dem {
        dem.validate()?;
    }
    Ok(())
}

fn validate_rows(
    rows: &[RowPolyline],
    headland_boundary: &[[f64; 2]],
    dock_xyz_m: [f64; 3],
) -> Result<(), PlanError> {
    if rows.is_empty() {
        return Err(PlanError::EmptyField);
    }
    if dock_xyz_m.iter().any(|v| !v.is_finite()) {
        return Err(PlanError::InvalidInput(String::from(
            "dock_xyz_m contains non-finite coordinate",
        )));
    }
    if signed_distance_to_polygon([dock_xyz_m[0], dock_xyz_m[1]], headland_boundary) < -1e-6 {
        return Err(PlanError::InvalidHeadlandBoundary(String::from(
            "dock lies outside headland boundary",
        )));
    }
    let mut seen_ids: Vec<u32> = Vec::with_capacity(rows.len());
    for row in rows {
        if seen_ids.contains(&row.row_id) {
            return Err(PlanError::DuplicateRowId { row_id: row.row_id });
        }
        seen_ids.push(row.row_id);
        if row.passes_required != 1 && row.passes_required != 2 {
            return Err(PlanError::InvalidRowGeometry {
                row_id: row.row_id,
                reason: String::from("passes_required must be 1 or 2"),
            });
        }
        if !row.width_m.is_finite() || row.width_m <= 0.0 {
            return Err(PlanError::InvalidRowGeometry {
                row_id: row.row_id,
                reason: String::from("width_m must be finite and positive"),
            });
        }
        if row.waypoints.len() < 2 {
            return Err(PlanError::InvalidRowGeometry {
                row_id: row.row_id,
                reason: String::from("row requires at least 2 waypoints"),
            });
        }
        for wp in &row.waypoints {
            if wp.iter().any(|v| !v.is_finite()) {
                return Err(PlanError::InvalidRowGeometry {
                    row_id: row.row_id,
                    reason: String::from("waypoint contains non-finite coordinate"),
                });
            }
        }
        let mut total_horiz = 0.0;
        for win in row.waypoints.windows(2) {
            total_horiz += dist_2d([win[0][0], win[0][1]], [win[1][0], win[1][1]]);
        }
        if total_horiz <= 1e-4 {
            return Err(PlanError::InvalidRowGeometry {
                row_id: row.row_id,
                reason: String::from("row has zero horizontal length"),
            });
        }
        let first = row.waypoints[0];
        let last = row.waypoints[row.waypoints.len() - 1];
        if signed_distance_to_polygon([first[0], first[1]], headland_boundary) < -1e-6
            || signed_distance_to_polygon([last[0], last[1]], headland_boundary) < -1e-6
        {
            return Err(PlanError::InvalidRowGeometry {
                row_id: row.row_id,
                reason: String::from("row endpoints must lie inside headland boundary"),
            });
        }
    }
    Ok(())
}

fn prepare_waypoints(
    raw: &[[f64; 3]],
    dem: Option<&DemGrid>,
    sample_z: bool,
) -> Vec<[f64; 3]> {
    let mut out: Vec<[f64; 3]> = Vec::with_capacity(raw.len());
    for &p in raw {
        let z = if sample_z {
            if let Some(grid) = dem {
                grid.sample_elevation(p[0], p[1])
            } else {
                p[2]
            }
        } else {
            p[2]
        };
        if let Some(prev) = out.last() {
            if dist_2d([prev[0], prev[1]], [p[0], p[1]]) <= 1e-9 && fabs(prev[2] - z) <= 1e-9 {
                continue;
            }
        }
        out.push([p[0], p[1], z]);
    }
    out
}

fn compute_field_bbox(rows: &[RowPolyline]) -> [f64; 4] {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for row in rows {
        for wp in &row.waypoints {
            if wp[0] < min_x {
                min_x = wp[0];
            }
            if wp[0] > max_x {
                max_x = wp[0];
            }
            if wp[1] < min_y {
                min_y = wp[1];
            }
            if wp[1] > max_y {
                max_y = wp[1];
            }
        }
    }
    [min_x, max_x, min_y, max_y]
}

#[allow(clippy::too_many_arguments)]
fn build_task_from_waypoints(
    row_id: u32,
    pass_index: u8,
    fwd_waypoints: Vec<[f64; 3]>,
    field_bbox: [f64; 4],
    headland_boundary: &[[f64; 2]],
    dock_xyz_m: [f64; 3],
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Result<Task, PlanError> {
    if fwd_waypoints.len() < 2 {
        return Err(PlanError::InvalidRowGeometry {
            row_id,
            reason: String::from("row requires at least 2 distinct waypoints"),
        });
    }
    let mut rev_waypoints = fwd_waypoints.clone();
    rev_waypoints.reverse();

    let fwd_ev = evaluate_polyline(
        &fwd_waypoints,
        robot.nominal_speed_m_s,
        cfg.dem.as_ref(),
        robot,
    )
    .map_err(|(segment_index, hazard)| PlanError::HazardDetected {
        row_id: Some(row_id),
        segment_index,
        hazard,
    })?;

    let rev_ev = evaluate_polyline(
        &rev_waypoints,
        robot.nominal_speed_m_s,
        cfg.dem.as_ref(),
        robot,
    )
    .map_err(|(segment_index, hazard)| PlanError::HazardDetected {
        row_id: Some(row_id),
        segment_index,
        hazard,
    })?;

    let n = fwd_waypoints.len();
    let h_start = heading_2d(
        [fwd_waypoints[0][0], fwd_waypoints[0][1]],
        [fwd_waypoints[1][0], fwd_waypoints[1][1]],
    );
    let h_end = heading_2d(
        [fwd_waypoints[n - 2][0], fwd_waypoints[n - 2][1]],
        [fwd_waypoints[n - 1][0], fwd_waypoints[n - 1][1]],
    );

    let fwd_entry = Pose2D {
        x_m: fwd_waypoints[0][0],
        y_m: fwd_waypoints[0][1],
        heading_rad: h_start,
    };
    let fwd_exit = Pose2D {
        x_m: fwd_waypoints[n - 1][0],
        y_m: fwd_waypoints[n - 1][1],
        heading_rad: h_end,
    };
    let rev_entry = Pose2D {
        x_m: fwd_waypoints[n - 1][0],
        y_m: fwd_waypoints[n - 1][1],
        heading_rad: crate::geometry::wrap_angle(h_end + PI),
    };
    let rev_exit = Pose2D {
        x_m: fwd_waypoints[0][0],
        y_m: fwd_waypoints[0][1],
        heading_rad: crate::geometry::wrap_angle(h_start + PI),
    };

    let mid_idx = n / 2;
    let midpoint = [fwd_waypoints[mid_idx][0], fwd_waypoints[mid_idx][1]];

    let map_transit_err = |e: PlanError| match e {
        PlanError::DockTransitInfeasible { reason, .. } => {
            PlanError::DockTransitInfeasible { row_id, reason }
        }
        other => other,
    };

    let t_dock_fwd = plan_headland_transit(
        dock_xyz_m,
        fwd_waypoints[0],
        field_bbox,
        headland_boundary,
        robot,
        cfg,
    )
    .map_err(map_transit_err)?;
    let t_dock_rev = plan_headland_transit(
        dock_xyz_m,
        rev_waypoints[0],
        field_bbox,
        headland_boundary,
        robot,
        cfg,
    )
    .map_err(map_transit_err)?;
    let t_fwd_dock = plan_headland_transit(
        fwd_waypoints[n - 1],
        dock_xyz_m,
        field_bbox,
        headland_boundary,
        robot,
        cfg,
    )
    .map_err(map_transit_err)?;
    let t_rev_dock = plan_headland_transit(
        rev_waypoints[n - 1],
        dock_xyz_m,
        field_bbox,
        headland_boundary,
        robot,
        cfg,
    )
    .map_err(map_transit_err)?;

    Ok(Task {
        row_id,
        pass_index,
        fwd_waypoints,
        rev_waypoints,
        fwd_dist: fwd_ev.dist,
        fwd_dur: fwd_ev.dur,
        fwd_wh: fwd_ev.wh,
        fwd_max_long: fwd_ev.max_long,
        fwd_max_cross: fwd_ev.max_cross,
        rev_dist: rev_ev.dist,
        rev_dur: rev_ev.dur,
        rev_wh: rev_ev.wh,
        rev_max_long: rev_ev.max_long,
        rev_max_cross: rev_ev.max_cross,
        fwd_entry,
        fwd_exit,
        rev_entry,
        rev_exit,
        midpoint,
        dock_to_entry: [
            TransitCache {
                waypoints: t_dock_fwd.waypoints,
                dist: t_dock_fwd.dist,
                dur: t_dock_fwd.dur,
                wh: t_dock_fwd.wh,
                max_long: t_dock_fwd.max_long,
                max_cross: t_dock_fwd.max_cross,
            },
            TransitCache {
                waypoints: t_dock_rev.waypoints,
                dist: t_dock_rev.dist,
                dur: t_dock_rev.dur,
                wh: t_dock_rev.wh,
                max_long: t_dock_rev.max_long,
                max_cross: t_dock_rev.max_cross,
            },
        ],
        exit_to_dock: [
            TransitCache {
                waypoints: t_fwd_dock.waypoints,
                dist: t_fwd_dock.dist,
                dur: t_fwd_dock.dur,
                wh: t_fwd_dock.wh,
                max_long: t_fwd_dock.max_long,
                max_cross: t_fwd_dock.max_cross,
            },
            TransitCache {
                waypoints: t_rev_dock.waypoints,
                dist: t_rev_dock.dist,
                dur: t_rev_dock.dur,
                wh: t_rev_dock.wh,
                max_long: t_rev_dock.max_long,
                max_cross: t_rev_dock.max_cross,
            },
        ],
    })
}

/// Fast analytical O(1) turn energy + distance estimator used during local search over permutations.
fn estimate_turn_cost_fast(
    from: &Task,
    dir_a: RowDirection,
    to: &Task,
    dir_b: RowDirection,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> (f64, f64) {
    let p_exit = from.exit_pose(dir_a);
    let p_entry = to.entry_pose(dir_b);
    let z_exit = from.exit_z(dir_a);
    let z_entry = to.entry_z(dir_b);

    let dx = p_entry.x_m - p_exit.x_m;
    let dy = p_entry.y_m - p_exit.y_m;
    let chord = hypot(dx, dy);
    let dth = fabs(angle_diff(p_entry.heading_rad, p_exit.heading_rad));
    let r = robot.min_turn_radius_m as f64;

    // Penalize cross-field opposite-end transitions (they would need to route around the field).
    let fwd_proj = dx * cos(p_exit.heading_rad) + dy * sin(p_exit.heading_rad);
    let cross_field_pen = if fwd_proj < -20.0 {
        fabs(fwd_proj) * 2.0
    } else {
        0.0
    };

    let (arc_len, turn_ang, rev_mult) = if r <= 1e-9 {
        (chord + cross_field_pen, dth.max(0.5 * PI), 1.0)
    } else if dth > 2.2 && chord < 2.0 * r {
        // Tight U-turn (< 2*R): either Omega/Bulb (longer forward arc) or Fishtail K-turn (reverse penalty).
        let omega_len = r * (PI + 1.5);
        let fishtail_len = PI * r + (2.0 * r - chord).max(0.0);
        let rev_p = (cfg.reverse_penalty_factor as f64).max(1.0);
        if omega_len <= fishtail_len * rev_p {
            (omega_len + cross_field_pen, PI + 1.5, 1.0)
        } else {
            (fishtail_len + cross_field_pen, PI, rev_p)
        }
    } else {
        let smooth_len = (PI * r + (chord - 2.0 * r).max(0.0)).max(chord);
        (smooth_len + cross_field_pen, dth.max(PI), 1.0)
    };

    let dz = z_entry - z_exit;
    let alpha = if arc_len > 1e-6 {
        atan2(dz, arc_len)
    } else {
        0.0
    };
    let mass = robot.mass_kg as f64;
    let v = (robot.headland_speed_m_s as f64).max(0.1);
    let f_roll = (robot.rolling_coeff as f64) * mass * crate::types::GRAVITY_M_S2 * cos(alpha);
    let f_grade = mass * crate::types::GRAVITY_M_S2 * sin(alpha);
    let p_mech = (f_roll + f_grade) * v;
    let p_drive = if p_mech >= 0.0 {
        p_mech / (robot.drive_efficiency as f64)
    } else {
        p_mech * (robot.regen_efficiency as f64)
    };
    let p_total = (p_drive + (robot.aux_power_w as f64)).max(0.0);
    let dur = arc_len / v;
    let slope_pct = if arc_len > 1e-6 {
        100.0 * fabs(dz) / arc_len
    } else {
        0.0
    };
    let scrub = headland_scrub_energy_wh(turn_ang, slope_pct, cfg) * rev_mult;
    let mut e_wh = p_total * dur / 3600.0 * rev_mult + scrub;
    if rev_mult > 1.0 {
        let dwell_s = 3.0 * rev_mult;
        e_wh += (robot.aux_power_w as f64) * dwell_s / 3600.0;
    }
    (e_wh, arc_len)
}

/// Evaluates an ordering with Joint Direction-Aware Prins Split DP using the fast turn estimator.
///
/// Returns `(total_energy_wh, total_headland_dist_m)` or `f64::INFINITY` if infeasible.
fn evaluate_order_prins_fast(
    tasks: &[Task],
    order: &[usize],
    usable_wh: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> (f64, f64) {
    let m = order.len();
    let mut dp_e = vec![f64::INFINITY; m + 1];
    let mut dp_hd = vec![f64::INFINITY; m + 1];
    dp_e[0] = 0.0;
    dp_hd[0] = 0.0;

    let dirs = [RowDirection::Forward, RowDirection::Reverse];

    for i in 0..m {
        if !dp_e[i].is_finite() {
            continue;
        }
        let t_first = &tasks[order[i]];
        let mut sub_e = [
            t_first.dock_to_entry[0].wh + t_first.fwd_wh,
            t_first.dock_to_entry[1].wh + t_first.rev_wh,
        ];
        let mut sub_hd = [t_first.dock_to_entry[0].dist, t_first.dock_to_entry[1].dist];

        for j in (i + 1)..=m {
            let t_last = &tasks[order[j - 1]];
            if j > i + 1 {
                let t_prev = &tasks[order[j - 2]];
                let mut next_e = [f64::INFINITY; 2];
                let mut next_hd = [f64::INFINITY; 2];
                for (di_next, &d_next) in dirs.iter().enumerate() {
                    let row_e = t_last.row_wh(d_next);
                    for (di_prev, &d_prev) in dirs.iter().enumerate() {
                        if !sub_e[di_prev].is_finite() {
                            continue;
                        }
                        let (turn_e, turn_d) =
                            estimate_turn_cost_fast(t_prev, d_prev, t_last, d_next, robot, cfg);
                        let cand_e = sub_e[di_prev] + turn_e + row_e;
                        if cand_e < next_e[di_next] {
                            next_e[di_next] = cand_e;
                            next_hd[di_next] = sub_hd[di_prev] + turn_d;
                        }
                    }
                }
                sub_e = next_e;
                sub_hd = next_hd;
            }

            let mut any_feasible = false;
            for di in 0..2 {
                if sub_e[di] <= usable_wh {
                    any_feasible = true;
                }
                let sortie_e = sub_e[di] + t_last.exit_to_dock[di].wh;
                if sortie_e <= usable_wh + 1e-6 {
                    let cand_total_e = dp_e[i] + sortie_e;
                    let cand_total_hd = dp_hd[i] + sub_hd[di] + t_last.exit_to_dock[di].dist;
                    let score_cand = cand_total_e + 1e-4 * cand_total_hd;
                    let score_cur = dp_e[j] + 1e-4 * dp_hd[j];
                    if score_cand < score_cur {
                        dp_e[j] = cand_total_e;
                        dp_hd[j] = cand_total_hd;
                    }
                }
            }
            if !any_feasible {
                break;
            }
        }
    }

    (dp_e[m], dp_hd[m])
}

/// Generates a local race-track skip-row permutation of `0..len` (for `stride == 2`)
/// starting at `0` and finishing at `1` (near the entry side) with every consecutive jump
/// having `|delta| >= 2` for all `len >= 5`.
fn racetrack_slice_indices(len: usize) -> Vec<usize> {
    match len {
        0 => Vec::new(),
        1 => vec![0],
        2 => vec![0, 1],
        3 => vec![0, 2, 1],
        4 => vec![0, 2, 3, 1],
        5 => vec![0, 2, 4, 1, 3],
        n if n % 2 == 0 => {
            // [0, 2, ..., n-6, n-3, n-1, n-4, n-2, n-5, ..., 3, 1]
            let mut v = Vec::with_capacity(n);
            let mut k = 0;
            while k + 6 <= n {
                v.push(k);
                k += 2;
            }
            v.push(n - 3);
            v.push(n - 1);
            v.push(n - 4);
            v.push(n - 2);
            let mut back = n - 5;
            loop {
                v.push(back);
                if back <= 1 {
                    break;
                }
                back -= 2;
            }
            v
        }
        n => {
            // Odd n >= 7: [0, 2, ..., n-1, n-4, n-2, n-6, ..., 3, 1]
            let mut v = Vec::with_capacity(n);
            let mut k = 0;
            while k < n {
                v.push(k);
                k += 2;
            }
            v.push(n - 4);
            v.push(n - 2);
            if n >= 7 {
                let mut back = n - 6;
                loop {
                    v.push(back);
                    if back <= 1 {
                        break;
                    }
                    back -= 2;
                }
            }
            v
        }
    }
}

/// Evaluates a single candidate sortie slice `slice_tasks` (in order) using exact 2-state
/// Viterbi direction DP + fast turn estimator, returning `(energy_wh, headland_dist_m)`.
fn eval_sortie_slice_fast(
    tasks: &[Task],
    slice_order: &[usize],
    usable_wh: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> (f64, f64) {
    let len = slice_order.len();
    if len == 0 {
        return (0.0, 0.0);
    }
    let dirs = [RowDirection::Forward, RowDirection::Reverse];
    let t0 = &tasks[slice_order[0]];
    let mut sub_e = [
        t0.dock_to_entry[0].wh + t0.fwd_wh,
        t0.dock_to_entry[1].wh + t0.rev_wh,
    ];
    let mut sub_hd = [t0.dock_to_entry[0].dist, t0.dock_to_entry[1].dist];

    for u in 1..len {
        let prev = &tasks[slice_order[u - 1]];
        let cur = &tasks[slice_order[u]];
        let mut next_e = [f64::INFINITY; 2];
        let mut next_hd = [f64::INFINITY; 2];
        for (di_next, &d_next) in dirs.iter().enumerate() {
            let row_e = cur.row_wh(d_next);
            for (di_prev, &d_prev) in dirs.iter().enumerate() {
                if !sub_e[di_prev].is_finite() {
                    continue;
                }
                let (te, td) = estimate_turn_cost_fast(prev, d_prev, cur, d_next, robot, cfg);
                let ce = sub_e[di_prev] + te + row_e;
                if ce < next_e[di_next] {
                    next_e[di_next] = ce;
                    next_hd[di_next] = sub_hd[di_prev] + td;
                }
            }
        }
        sub_e = next_e;
        sub_hd = next_hd;
        if sub_e[0] > usable_wh && sub_e[1] > usable_wh {
            return (f64::INFINITY, f64::INFINITY);
        }
    }

    let t_last = &tasks[slice_order[len - 1]];
    let mut best_e = f64::INFINITY;
    let mut best_hd = f64::INFINITY;
    for di in 0..2 {
        let total = sub_e[di] + t_last.exit_to_dock[di].wh;
        if total <= usable_wh + 1e-6 && total < best_e {
            best_e = total;
            best_hd = sub_hd[di] + t_last.exit_to_dock[di].dist;
        }
    }
    (best_e, best_hd)
}

/// Materializes a single sortie from an explicit ordered slice of task indices, choosing the
/// optimal per-row directions via exact 2-state Viterbi DP and exact `plan_headland_turn`.
#[allow(clippy::type_complexity)]
fn materialize_exact_sortie_slice(
    tasks: &[Task],
    slice_order: &[usize],
    headland_boundary: &[[f64; 2]],
    usable_wh: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Option<(f64, f64, Vec<(usize, RowDirection, Option<HeadlandTurn>)>)> {
    let len = slice_order.len();
    if len == 0 {
        return None;
    }
    let dirs = [RowDirection::Forward, RowDirection::Reverse];
    let mut turns: Vec<[[Option<HeadlandTurn>; 2]; 2]> = Vec::with_capacity(len.saturating_sub(1));
    for u in 0..len.saturating_sub(1) {
        let a = &tasks[slice_order[u]];
        let b = &tasks[slice_order[u + 1]];
        let mut mat: [[Option<HeadlandTurn>; 2]; 2] = [[None, None], [None, None]];
        for &(di_a, di_b) in &[(0usize, 1usize), (1usize, 0usize)] {
            if let Ok(t) = plan_headland_turn(
                a.exit_pose(dirs[di_a]),
                a.exit_z(dirs[di_a]),
                b.entry_pose(dirs[di_b]),
                b.entry_z(dirs[di_b]),
                headland_boundary,
                robot,
                cfg,
                false,
            ) {
                mat[di_a][di_b] = Some(t);
            }
        }
        turns.push(mat);
    }

    let t0 = &tasks[slice_order[0]];
    let mut sub_e = [
        t0.dock_to_entry[0].wh + t0.fwd_wh,
        t0.dock_to_entry[1].wh + t0.rev_wh,
    ];
    let mut sub_hd = [t0.dock_to_entry[0].dist, t0.dock_to_entry[1].dist];
    let mut paths: [Vec<RowDirection>; 2] =
        [vec![RowDirection::Forward], vec![RowDirection::Reverse]];

    for u in 1..len {
        let cur = &tasks[slice_order[u]];
        let mut next_e = [f64::INFINITY; 2];
        let mut next_hd = [f64::INFINITY; 2];
        let mut next_paths: [Vec<RowDirection>; 2] = [Vec::new(), Vec::new()];
        for (di_next, &d_next) in dirs.iter().enumerate() {
            let row_e = cur.row_wh(d_next);
            for di_prev in 0..2 {
                if !sub_e[di_prev].is_finite() {
                    continue;
                }
                if let Some(ref turn) = turns[u - 1][di_prev][di_next] {
                    let ce = sub_e[di_prev] + (turn.energy_wh as f64) + row_e;
                    if ce < next_e[di_next] {
                        next_e[di_next] = ce;
                        next_hd[di_next] = sub_hd[di_prev] + (turn.distance_m as f64);
                        let mut p = paths[di_prev].clone();
                        p.push(d_next);
                        next_paths[di_next] = p;
                    }
                }
            }
        }
        sub_e = next_e;
        sub_hd = next_hd;
        paths = next_paths;
    }

    let t_last = &tasks[slice_order[len - 1]];
    let mut best_di = None;
    let mut best_e = f64::INFINITY;
    let mut best_hd = f64::INFINITY;
    for di in 0..2 {
        let total_e = sub_e[di] + t_last.exit_to_dock[di].wh;
        if total_e <= usable_wh + 1e-6 && total_e < best_e {
            best_e = total_e;
            best_hd = sub_hd[di] + t_last.exit_to_dock[di].dist;
            best_di = Some(di);
        }
    }
    let di = best_di?;
    let chosen_dirs = &paths[di];
    let mut items = Vec::with_capacity(len);
    for u in 0..len {
        let turn = if u == 0 {
            None
        } else {
            turns[u - 1][Task::dir_idx(chosen_dirs[u - 1])][Task::dir_idx(chosen_dirs[u])].clone()
        };
        items.push((slice_order[u], chosen_dirs[u], turn));
    }
    Some((best_e, best_hd, items))
}

/// Builds sortie-aligned race-track sorties directly via Prins Split DP + exact verification,
/// ensuring zero cross-block headland jumps.
#[allow(clippy::type_complexity)]
fn solve_racetrack_sorties_exact(
    tasks: &[Task],
    spatial: &[usize],
    headland_boundary: &[[f64; 2]],
    usable_wh: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Option<Vec<Vec<(usize, RowDirection, Option<HeadlandTurn>)>>> {
    let m = spatial.len();
    if m < 6 {
        return None;
    }
    let mut best_plan: Option<(f64, Vec<Vec<(usize, RowDirection, Option<HeadlandTurn>)>>)> = None;
    for margin_scale in [1.0_f64, 0.97_f64] {
        let eff_budget = usable_wh * margin_scale;
        let Some(blocks) = plan_racetrack_blocks_dp(tasks, spatial, eff_budget, robot, cfg) else {
            continue;
        };
        let mut sorties = Vec::with_capacity(blocks.len());
        let mut ok = true;
        let mut tot_e = 0.0;
        let mut tot_hd = 0.0;
        for (i, j, mirrored) in blocks {
            let len = j - i;
            let perm = racetrack_slice_indices(len);
            let slice_order: Vec<usize> = perm
                .into_iter()
                .map(|idx| spatial[i + if mirrored { len - 1 - idx } else { idx }])
                .collect();
            if let Some((se, shd, items)) = materialize_exact_sortie_slice(
                tasks,
                &slice_order,
                headland_boundary,
                usable_wh,
                robot,
                cfg,
            ) {
                tot_e += se;
                tot_hd += shd;
                sorties.push(items);
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            let sc = tot_e + 1e-4 * tot_hd;
            let replace = match &best_plan {
                None => true,
                Some((cur_sc, _)) => sc < *cur_sc,
            };
            if replace {
                best_plan = Some((sc, sorties));
            }
            break;
        }
    }
    best_plan.map(|(_, s)| s)
}

fn plan_racetrack_blocks_dp(
    tasks: &[Task],
    spatial: &[usize],
    usable_wh: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Option<Vec<(usize, usize, bool)>> {
    let m = spatial.len();
    if m < 6 {
        return None;
    }
    let max_sortie_rows = 28usize.min(m);
    let mut dp_e = vec![f64::INFINITY; m + 1];
    let mut dp_hd = vec![f64::INFINITY; m + 1];
    let mut parent: Vec<Option<(usize, bool)>> = vec![None; m + 1];
    dp_e[0] = 0.0;
    dp_hd[0] = 0.0;

    let mut slice_buf: Vec<usize> = Vec::with_capacity(max_sortie_rows);

    for i in 0..m {
        if !dp_e[i].is_finite() {
            continue;
        }
        let j_hi = (i + max_sortie_rows).min(m);
        for j in (i + 1)..=j_hi {
            let len = j - i;
            let perm = racetrack_slice_indices(len);
            let mut any_fit = false;
            for mirrored in [false, true] {
                slice_buf.clear();
                for &idx in &perm {
                    let mapped = if mirrored { len - 1 - idx } else { idx };
                    slice_buf.push(spatial[i + mapped]);
                }
                let (se, shd) = eval_sortie_slice_fast(tasks, &slice_buf, usable_wh, robot, cfg);
                if se.is_finite() {
                    any_fit = true;
                    let ce = dp_e[i] + se;
                    let chd = dp_hd[i] + shd;
                    if ce + 1e-4 * chd < dp_e[j] + 1e-4 * dp_hd[j] {
                        dp_e[j] = ce;
                        dp_hd[j] = chd;
                        parent[j] = Some((i, mirrored));
                    }
                }
            }
            if !any_fit && len >= 3 && dp_e[i + len - 1] == f64::INFINITY {
                break;
            }
        }
    }

    if !dp_e[m].is_finite() {
        return None;
    }

    let mut blocks: Vec<(usize, usize, bool)> = Vec::new();
    let mut cur = m;
    while cur > 0 {
        let (prev, mirrored) = parent[cur]?;
        blocks.push((prev, cur, mirrored));
        cur = prev;
    }
    blocks.reverse();
    Some(blocks)
}

/// Builds a sortie-aligned race-track global ordering by running Prins Split DP over contiguous
/// spatial slices where each slice is internally ordered as a return-to-near-side skip-row loop.
fn build_sortie_aligned_racetrack_order(
    tasks: &[Task],
    spatial: &[usize],
    usable_wh: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Option<Vec<usize>> {
    let blocks = plan_racetrack_blocks_dp(tasks, spatial, usable_wh, robot, cfg)?;
    let mut order = Vec::with_capacity(spatial.len());
    for (i, j, mirrored) in blocks {
        let len = j - i;
        let perm = racetrack_slice_indices(len);
        for idx in perm {
            let mapped = if mirrored { len - 1 - idx } else { idx };
            order.push(spatial[i + mapped]);
        }
    }
    Some(order)
}

fn candidates_spatial_order(tasks: &[Task]) -> Option<Vec<usize>> {
    let m = tasks.len();
    if m < 2 {
        return None;
    }
    let mut sum_cx = 0.0;
    let mut sum_cy = 0.0;
    for t in tasks {
        sum_cx += cos(t.fwd_entry.heading_rad);
        sum_cy += sin(t.fwd_entry.heading_rad);
    }
    let mean_h = if hypot(sum_cx, sum_cy) > 1e-6 {
        atan2(sum_cy, sum_cx)
    } else {
        tasks[0].fwd_entry.heading_rad
    };
    let perp_x = sin(mean_h);
    let perp_y = -cos(mean_h);

    let mut spatial: Vec<usize> = (0..m).collect();
    spatial.sort_by(|&a, &b| {
        let pa = tasks[a].midpoint[0] * perp_x + tasks[a].midpoint[1] * perp_y;
        let pb = tasks[b].midpoint[0] * perp_x + tasks[b].midpoint[1] * perp_y;
        pa.total_cmp(&pb)
            .then_with(|| tasks[a].row_id.cmp(&tasks[b].row_id))
            .then_with(|| tasks[a].pass_index.cmp(&tasks[b].pass_index))
    });
    Some(spatial)
}

/// Builds deterministic candidate row orderings including local-block skip-row Boustrophedon,
/// full-field skip-row Boustrophedon, and spatial sweep.
fn build_candidate_orders(
    tasks: &[Task],
    usable_wh: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Vec<Vec<usize>> {
    let m = tasks.len();
    if m <= 1 {
        return vec![(0..m).collect()];
    }

    // Compute mean row direction and sort tasks along the perpendicular cross-row axis.
    let mut sum_cx = 0.0;
    let mut sum_cy = 0.0;
    for t in tasks {
        sum_cx += cos(t.fwd_entry.heading_rad);
        sum_cy += sin(t.fwd_entry.heading_rad);
    }
    let mean_h = if hypot(sum_cx, sum_cy) > 1e-6 {
        atan2(sum_cy, sum_cx)
    } else {
        tasks[0].fwd_entry.heading_rad
    };
    let perp_x = sin(mean_h);
    let perp_y = -cos(mean_h);

    let mut spatial: Vec<usize> = (0..m).collect();
    spatial.sort_by(|&a, &b| {
        let pa = tasks[a].midpoint[0] * perp_x + tasks[a].midpoint[1] * perp_y;
        let pb = tasks[b].midpoint[0] * perp_x + tasks[b].midpoint[1] * perp_y;
        pa.total_cmp(&pb)
            .then_with(|| tasks[a].row_id.cmp(&tasks[b].row_id))
            .then_with(|| tasks[a].pass_index.cmp(&tasks[b].pass_index))
    });

    // Estimate median adjacent cross-row spacing.
    let mut spacings: Vec<f64> = Vec::with_capacity(m);
    for w in spatial.windows(2) {
        let d = dist_2d(tasks[w[0]].midpoint, tasks[w[1]].midpoint);
        if d > 0.1 {
            spacings.push(d);
        }
    }
    let row_spacing = if spacings.is_empty() {
        3.0
    } else {
        spacings.sort_by(|a, b| a.total_cmp(b));
        spacings[spacings.len() / 2]
    };

    let r = robot.min_turn_radius_m as f64;
    let stride = if r <= 1e-9 {
        1usize
    } else {
        (ceil((2.0 * r) / row_spacing.max(0.1)) as usize).max(1)
    };

    let mut candidates: Vec<Vec<usize>> = Vec::new();
    // 1. Plain spatial sweep.
    candidates.push(spatial.clone());

    if stride > 1 {
        // 2. Sortie-aligned race-track skip-row Boustrophedon (Prins Split over race-track slices).
        if stride == 2 {
            if let Some(rt_order) =
                build_sortie_aligned_racetrack_order(tasks, &spatial, usable_wh, robot, cfg)
            {
                candidates.push(rt_order);
            }
        }

        // 3. Race-track return-to-near-side skip-row Boustrophedon blocks (for stride == 2).
        // Each even block of size B >= 6 visits [0, 2, ..., B-6, B-3, B-1, B-4, B-2, B-5, ..., 3, 1],
        // guaranteeing every intra-block turn has |gap| in {2, 3} (100% forward Dubins, zero fishtails)
        // AND finishing the block at index 1 right next to the entry side (minimizing dock return transit!).
        if stride == 2 {
            for block_sz in [8usize, 12, 16] {
                let mut order = Vec::with_capacity(m);
                let mut base = 0;
                while base < m {
                    let rem_n = m - base;
                    if rem_n >= 6 {
                        let b = if rem_n >= block_sz {
                            block_sz
                        } else if (rem_n & 1) == 0 {
                            rem_n
                        } else {
                            rem_n - 1
                        };
                        let mut k = 0;
                        while k + 6 <= b {
                            order.push(spatial[base + k]);
                            k += 2;
                        }
                        order.push(spatial[base + b - 3]);
                        order.push(spatial[base + b - 1]);
                        order.push(spatial[base + b - 4]);
                        order.push(spatial[base + b - 2]);
                        let mut back = b - 5;
                        loop {
                            order.push(spatial[base + back]);
                            if back <= 1 {
                                break;
                            }
                            back -= 2;
                        }
                        base += b;
                    } else {
                        for rem in 0..stride {
                            let mut k = rem;
                            while k < rem_n {
                                order.push(spatial[base + k]);
                                k += stride;
                            }
                        }
                        base = m;
                    }
                }
                candidates.push(order.clone());
                let mut rev_order = order;
                rev_order.reverse();
                candidates.push(rev_order);
            }
        }

        // 3. General local-block skip-row Boustrophedon for any stride >= 2.
        for mult in [3usize, 6usize] {
            let block_sz = (mult * stride).max(2 * stride + 2);
            let mut order = Vec::with_capacity(m);
            let mut base = 0;
            while base < m {
                let end = (base + block_sz).min(m);
                let len = end - base;
                for rem in 0..stride {
                    let mut k = rem;
                    while k < len {
                        order.push(spatial[base + k]);
                        k += stride;
                    }
                }
                base = end;
            }
            candidates.push(order.clone());
            let mut rev_order = order;
            rev_order.reverse();
            candidates.push(rev_order);
        }

        // 4. Full-field skip-row Boustrophedon.
        let mut full_skip = Vec::with_capacity(m);
        for rem in 0..stride {
            let mut k = rem;
            while k < m {
                full_skip.push(spatial[k]);
                k += stride;
            }
        }
        candidates.push(full_skip);
    }

    // 4. Reverse spatial sweep.
    let mut rev_spatial = spatial;
    rev_spatial.reverse();
    candidates.push(rev_spatial);

    candidates
}

/// Refines a row ordering with fast O(1)-delta 2-Opt and Or-Opt on the giant tour
/// followed by Prins-Split verification.
fn refine_order_local_search(
    tasks: &[Task],
    mut order: Vec<usize>,
    usable_wh: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Vec<usize> {
    let m = order.len();
    if m <= 3 || cfg.max_local_search_iters == 0 {
        return order;
    }

    // Fast O(1) alternating-direction giant-tour edge cost for rapid 2-Opt / Or-Opt screening.
    let edge_cost = |a_idx: usize, da: RowDirection, b_idx: usize, db: RowDirection| -> f64 {
        let (e, hd) =
            estimate_turn_cost_fast(&tasks[a_idx], da, &tasks[b_idx], db, robot, cfg);
        e + 1e-3 * hd
    };

    let mut dirs: Vec<RowDirection> = (0..m)
        .map(|k| {
            if k % 2 == 0 {
                RowDirection::Forward
            } else {
                RowDirection::Reverse
            }
        })
        .collect();

    let (mut best_prins_e, mut best_prins_hd) =
        evaluate_order_prins_fast(tasks, &order, usable_wh, robot, cfg);
    let mut best_order = order.clone();
    let max_iters = cfg.max_local_search_iters.min(16);
    let max_window = 6usize.min(m);

    for _iter in 0..max_iters {
        let mut improved = false;

        // 1. O(1)-delta single-row direction flip.
        for i in 0..m {
            let old_d = dirs[i];
            let new_d = match old_d {
                RowDirection::Forward => RowDirection::Reverse,
                RowDirection::Reverse => RowDirection::Forward,
            };
            let mut old_c = tasks[order[i]].row_wh(old_d);
            let mut new_c = tasks[order[i]].row_wh(new_d);
            if i > 0 {
                old_c += edge_cost(order[i - 1], dirs[i - 1], order[i], old_d);
                new_c += edge_cost(order[i - 1], dirs[i - 1], order[i], new_d);
            }
            if i + 1 < m {
                old_c += edge_cost(order[i], old_d, order[i + 1], dirs[i + 1]);
                new_c += edge_cost(order[i], new_d, order[i + 1], dirs[i + 1]);
            }
            if new_c + 1e-6 < old_c {
                dirs[i] = new_d;
                improved = true;
            }
        }

        // 2. O(1)-delta windowed 2-Opt (reverse contiguous sub-range `i..j`).
        for i in 0..m {
            let j_max = (i + max_window).min(m);
            for j in (i + 2)..=j_max {
                let mut old_c = 0.0;
                let mut new_c = 0.0;
                if i > 0 {
                    old_c += edge_cost(order[i - 1], dirs[i - 1], order[i], dirs[i]);
                    new_c += edge_cost(order[i - 1], dirs[i - 1], order[j - 1], dirs[j - 1]);
                }
                for u in i..(j - 1) {
                    old_c += edge_cost(order[u], dirs[u], order[u + 1], dirs[u + 1]);
                    new_c += edge_cost(order[u + 1], dirs[u + 1], order[u], dirs[u]);
                }
                if j < m {
                    old_c += edge_cost(order[j - 1], dirs[j - 1], order[j], dirs[j]);
                    new_c += edge_cost(order[i], dirs[i], order[j], dirs[j]);
                }
                if new_c + 1e-6 < old_c {
                    order[i..j].reverse();
                    dirs[i..j].reverse();
                    improved = true;
                }
            }
        }

        // 3. O(1)-delta windowed Or-Opt (relocate single task within ±4 positions).
        if m >= 4 {
            for i in 0..m {
                let lo = i.saturating_sub(4);
                let hi = (i + 4).min(m - 1);
                let mut best_dest = i;
                let mut best_delta = -1e-6;
                for dest in lo..=hi {
                    if dest == i {
                        continue;
                    }
                    // Evaluate only the local sub-window [w_lo..=w_hi].
                    let w_lo = i.min(dest).saturating_sub(1);
                    let w_hi = (i.max(dest) + 1).min(m - 1);
                    let mut old_c = 0.0;
                    for u in w_lo..w_hi {
                        old_c += edge_cost(order[u], dirs[u], order[u + 1], dirs[u + 1]);
                    }
                    let mut sub_o: Vec<usize> = order[w_lo..=w_hi].to_vec();
                    let mut sub_d: Vec<RowDirection> = dirs[w_lo..=w_hi].to_vec();
                    let rel_i = i - w_lo;
                    let rel_dest = dest - w_lo;
                    let elem_o = sub_o.remove(rel_i);
                    let elem_d = sub_d.remove(rel_i);
                    sub_o.insert(rel_dest, elem_o);
                    sub_d.insert(rel_dest, elem_d);
                    let mut new_c = 0.0;
                    for u in 0..(sub_o.len() - 1) {
                        new_c += edge_cost(sub_o[u], sub_d[u], sub_o[u + 1], sub_d[u + 1]);
                    }
                    let delta = new_c - old_c;
                    if delta < best_delta {
                        best_delta = delta;
                        best_dest = dest;
                    }
                }
                if best_dest != i {
                    let elem_o = order.remove(i);
                    let elem_d = dirs.remove(i);
                    order.insert(best_dest, elem_o);
                    dirs.insert(best_dest, elem_d);
                    improved = true;
                }
            }
        }

        if improved {
            let (pe, phd) = evaluate_order_prins_fast(tasks, &order, usable_wh, robot, cfg);
            if pe + 1e-4 * phd < best_prins_e + 1e-4 * best_prins_hd {
                best_prins_e = pe;
                best_prins_hd = phd;
                best_order = order.clone();
            }
        } else {
            break;
        }
    }

    best_order
}

/// Runs exact Joint Direction-Aware Prins Split DP using exact materialized headland turns
/// and dock transits, returning the optimal list of sorties `(task_idx, direction, optional_turn_from_prev)`.
#[allow(clippy::type_complexity)]
fn solve_exact_prins_split(
    tasks: &[Task],
    order: &[usize],
    headland_boundary: &[[f64; 2]],
    usable_wh: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Result<Vec<Vec<(usize, RowDirection, Option<HeadlandTurn>)>>, PlanError> {
    let m = order.len();
    let dirs = [RowDirection::Forward, RowDirection::Reverse];

    // Precompute exact headland turns for consecutive pairs in `order`: `turns[u][d_prev][d_next]`.
    // Skip same-direction cross-field jumps (> 40 m) when an opposite-direction turn at the same
    // headland end already exists, avoiding needless sampling of cross-field arcs.
    let mut turns: Vec<[[Option<HeadlandTurn>; 2]; 2]> = Vec::with_capacity(m.saturating_sub(1));
    for u in 0..m.saturating_sub(1) {
        let a = &tasks[order[u]];
        let b = &tasks[order[u + 1]];
        let mut mat: [[Option<HeadlandTurn>; 2]; 2] = [[None, None], [None, None]];
        // Opposite directions first (headland U-turns at same end of rows).
        for &(di_a, di_b) in &[(0usize, 1usize), (1usize, 0usize)] {
            let da = dirs[di_a];
            let db = dirs[di_b];
            if let Ok(t) = plan_headland_turn(
                a.exit_pose(da),
                a.exit_z(da),
                b.entry_pose(db),
                b.entry_z(db),
                headland_boundary,
                robot,
                cfg,
                false,
            ) {
                mat[di_a][di_b] = Some(t);
            }
        }
        // Same-direction transitions only when endpoints are reasonably close or no U-turn exists.
        let has_uturn = mat[0][1].is_some() || mat[1][0].is_some();
        for &(di_a, di_b) in &[(0usize, 0usize), (1usize, 1usize)] {
            let da = dirs[di_a];
            let db = dirs[di_b];
            let p_exit = a.exit_pose(da);
            let p_entry = b.entry_pose(db);
            let chord = dist_2d([p_exit.x_m, p_exit.y_m], [p_entry.x_m, p_entry.y_m]);
            if has_uturn && chord > 40.0 {
                continue;
            }
            if let Ok(t) = plan_headland_turn(
                p_exit,
                a.exit_z(da),
                p_entry,
                b.entry_z(db),
                headland_boundary,
                robot,
                cfg,
                false,
            ) {
                mat[di_a][di_b] = Some(t);
            }
        }
        turns.push(mat);
    }

    let mut dp_e = vec![f64::INFINITY; m + 1];
    let mut dp_hd = vec![f64::INFINITY; m + 1];
    let mut parent: Vec<Option<(usize, Vec<RowDirection>)>> = vec![None; m + 1];
    dp_e[0] = 0.0;
    dp_hd[0] = 0.0;

    for i in 0..m {
        if !dp_e[i].is_finite() {
            continue;
        }
        let t_first = &tasks[order[i]];
        let mut sub_e = [
            t_first.dock_to_entry[0].wh + t_first.fwd_wh,
            t_first.dock_to_entry[1].wh + t_first.rev_wh,
        ];
        let mut sub_hd = [t_first.dock_to_entry[0].dist, t_first.dock_to_entry[1].dist];
        // Track chosen direction path inside the current candidate sortie `i..j`.
        let mut dir_paths: [Vec<RowDirection>; 2] = [
            vec![RowDirection::Forward],
            vec![RowDirection::Reverse],
        ];

        for j in (i + 1)..=m {
            let t_last = &tasks[order[j - 1]];
            if j > i + 1 {
                let mut next_e = [f64::INFINITY; 2];
                let mut next_hd = [f64::INFINITY; 2];
                let mut next_paths: [Vec<RowDirection>; 2] = [Vec::new(), Vec::new()];
                let pair_turns = &turns[j - 2];

                for (di_next, &d_next) in dirs.iter().enumerate() {
                    let row_e = t_last.row_wh(d_next);
                    for di_prev in 0..2 {
                        if !sub_e[di_prev].is_finite() {
                            continue;
                        }
                        if let Some(ref turn) = pair_turns[di_prev][di_next] {
                            let cand_e = sub_e[di_prev] + (turn.energy_wh as f64) + row_e;
                            if cand_e < next_e[di_next] {
                                next_e[di_next] = cand_e;
                                next_hd[di_next] = sub_hd[di_prev] + (turn.distance_m as f64);
                                let mut p = dir_paths[di_prev].clone();
                                p.push(d_next);
                                next_paths[di_next] = p;
                            }
                        }
                    }
                }
                sub_e = next_e;
                sub_hd = next_hd;
                dir_paths = next_paths;
            }

            let mut any_under = false;
            for di in 0..2 {
                if sub_e[di] <= usable_wh {
                    any_under = true;
                }
                let sortie_e = sub_e[di] + t_last.exit_to_dock[di].wh;
                if sortie_e <= usable_wh + 1e-6 {
                    let cand_e = dp_e[i] + sortie_e;
                    let cand_hd = dp_hd[i] + sub_hd[di] + t_last.exit_to_dock[di].dist;
                    if cand_e + 1e-4 * cand_hd < dp_e[j] + 1e-4 * dp_hd[j] {
                        dp_e[j] = cand_e;
                        dp_hd[j] = cand_hd;
                        parent[j] = Some((i, dir_paths[di].clone()));
                    }
                }
            }
            if !any_under {
                break;
            }
        }
    }

    if !dp_e[m].is_finite() {
        // Identify the offending single task if one exceeds usable battery.
        for &idx in order {
            let t = &tasks[idx];
            let req_fwd = t.dock_to_entry[0].wh + t.fwd_wh + t.exit_to_dock[0].wh;
            let req_rev = t.dock_to_entry[1].wh + t.rev_wh + t.exit_to_dock[1].wh;
            let req = req_fwd.min(req_rev);
            if req > usable_wh {
                return Err(PlanError::RowExceedsBattery {
                    row_id: t.row_id,
                    required_wh: req as f32,
                    usable_wh: usable_wh as f32,
                });
            }
        }
        return Err(PlanError::InfeasibleHeadlandTurn {
            from_row_id: tasks[order[0]].row_id,
            to_row_id: tasks[order[m - 1]].row_id,
            reason: String::from("no feasible battery-bounded sortie partition found"),
        });
    }

    // Reconstruct sorties backwards from `m` to `0`.
    let mut sorties_rev: Vec<Vec<(usize, RowDirection, Option<HeadlandTurn>)>> = Vec::new();
    let mut cur = m;
    while cur > 0 {
        let (prev, chosen_dirs) = parent[cur].clone().ok_or_else(|| {
            PlanError::InvalidInput(String::from("internal Prins Split reconstruction error"))
        })?;
        let mut sortie_items = Vec::with_capacity(cur - prev);
        for offset in 0..(cur - prev) {
            let u = prev + offset;
            let dir = chosen_dirs[offset];
            let turn = if offset == 0 {
                None
            } else {
                let d_prev = chosen_dirs[offset - 1];
                turns[u - 1][Task::dir_idx(d_prev)][Task::dir_idx(dir)].clone()
            };
            sortie_items.push((order[u], dir, turn));
        }
        sorties_rev.push(sortie_items);
        cur = prev;
    }
    sorties_rev.reverse();
    Ok(sorties_rev)
}

/// Baseline strategy: sequential row-by-row adjacent traversal with alternating directions,
/// forced fishtail turns when `row_gap < 2 * R_min`, and greedy battery splitting.
#[allow(clippy::type_complexity)]
fn solve_naive_sequential_fishtail(
    tasks: &[Task],
    headland_boundary: &[[f64; 2]],
    usable_wh: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Result<Vec<Vec<(usize, RowDirection, Option<HeadlandTurn>)>>, PlanError> {
    let m = tasks.len();
    let mut sorties: Vec<Vec<(usize, RowDirection, Option<HeadlandTurn>)>> = Vec::new();
    let mut i = 0;

    while i < m {
        let d0 = if i % 2 == 0 {
            RowDirection::Forward
        } else {
            RowDirection::Reverse
        };
        let t0 = &tasks[i];
        let di0 = Task::dir_idx(d0);
        let single_e = t0.dock_to_entry[di0].wh + t0.row_wh(d0) + t0.exit_to_dock[di0].wh;
        let (first_dir, first_acc) = if single_e <= usable_wh + 1e-6 {
            (d0, t0.dock_to_entry[di0].wh + t0.row_wh(d0))
        } else {
            let alt = match d0 {
                RowDirection::Forward => RowDirection::Reverse,
                RowDirection::Reverse => RowDirection::Forward,
            };
            let di_alt = Task::dir_idx(alt);
            let alt_e =
                t0.dock_to_entry[di_alt].wh + t0.row_wh(alt) + t0.exit_to_dock[di_alt].wh;
            if alt_e <= usable_wh + 1e-6 {
                (alt, t0.dock_to_entry[di_alt].wh + t0.row_wh(alt))
            } else {
                return Err(PlanError::RowExceedsBattery {
                    row_id: t0.row_id,
                    required_wh: single_e.min(alt_e) as f32,
                    usable_wh: usable_wh as f32,
                });
            }
        };

        let mut cur_sortie = vec![(i, first_dir, None)];
        let mut acc_e = first_acc;
        let mut prev_dir = first_dir;
        let mut j = i + 1;

        while j < m {
            let next_dir = match prev_dir {
                RowDirection::Forward => RowDirection::Reverse,
                RowDirection::Reverse => RowDirection::Forward,
            };
            let t_prev = &tasks[j - 1];
            let t_next = &tasks[j];
            let gap = dist_2d(
                [t_prev.exit_pose(prev_dir).x_m, t_prev.exit_pose(prev_dir).y_m],
                [t_next.entry_pose(next_dir).x_m, t_next.entry_pose(next_dir).y_m],
            );
            let force_fishtail = robot.min_turn_radius_m > 0.0
                && gap < 2.0 * (robot.min_turn_radius_m as f64) - 1e-6;
            let turn = match plan_headland_turn(
                t_prev.exit_pose(prev_dir),
                t_prev.exit_z(prev_dir),
                t_next.entry_pose(next_dir),
                t_next.entry_z(next_dir),
                headland_boundary,
                robot,
                cfg,
                force_fishtail,
            ) {
                Ok(t) => t,
                Err(_) => break,
            };
            let di_next = Task::dir_idx(next_dir);
            let cand_total = acc_e
                + (turn.energy_wh as f64)
                + t_next.row_wh(next_dir)
                + t_next.exit_to_dock[di_next].wh;
            if cand_total <= usable_wh + 1e-6 {
                acc_e += (turn.energy_wh as f64) + t_next.row_wh(next_dir);
                cur_sortie.push((j, next_dir, Some(turn)));
                prev_dir = next_dir;
                j += 1;
            } else {
                break;
            }
        }

        sorties.push(cur_sortie);
        i = j;
    }

    Ok(sorties)
}

#[allow(clippy::type_complexity)]
fn exact_sorties_cost(
    tasks: &[Task],
    raw_sorties: &[Vec<(usize, RowDirection, Option<HeadlandTurn>)>],
) -> (f64, f64) {
    let mut tot_e = 0.0;
    let mut tot_hd = 0.0;
    for items in raw_sorties {
        if items.is_empty() {
            continue;
        }
        let (first_idx, first_dir, _) = &items[0];
        let tr_from = &tasks[*first_idx].dock_to_entry[Task::dir_idx(*first_dir)];
        tot_e += tr_from.wh;
        tot_hd += tr_from.dist;

        for (task_idx, dir, maybe_turn) in items {
            if let Some(turn) = maybe_turn {
                tot_e += turn.energy_wh as f64;
                tot_hd += turn.distance_m as f64;
            }
            tot_e += tasks[*task_idx].row_wh(*dir);
        }

        let (last_idx, last_dir, _) = &items[items.len() - 1];
        let tr_to = &tasks[*last_idx].exit_to_dock[Task::dir_idx(*last_dir)];
        tot_e += tr_to.wh;
        tot_hd += tr_to.dist;
    }
    (tot_e, tot_hd)
}

#[allow(clippy::type_complexity)]
fn materialize_mission_plan(
    tasks: &[Task],
    raw_sorties: Vec<Vec<(usize, RowDirection, Option<HeadlandTurn>)>>,
    robot: &RobotProfile,
    mut warnings: Vec<PlanWarning>,
) -> MissionPlan {
    let mut sorties = Vec::with_capacity(raw_sorties.len());
    let mut total_distance = 0.0_f64;
    let mut total_productive = 0.0_f64;
    let mut total_headland = 0.0_f64;
    let mut total_energy = 0.0_f64;
    let mut total_duration = 0.0_f64;

    for (sortie_idx, items) in raw_sorties.into_iter().enumerate() {
        let mut segments = Vec::with_capacity(items.len() * 2 + 1);
        let mut consumed_wh = 0.0_f64;
        let mut s_dist = 0.0_f64;
        let mut s_prod = 0.0_f64;
        let mut s_head = 0.0_f64;
        let mut s_dur = 0.0_f64;
        let mut s_max_long = 0.0_f64;
        let mut s_max_cross = 0.0_f64;

        // 1. Transit from dock to first row entry.
        let (first_idx, first_dir, _) = &items[0];
        let t_first = &tasks[*first_idx];
        let tr_from = &t_first.dock_to_entry[Task::dir_idx(*first_dir)];
        let start_soc = soc_pct_after_energy(consumed_wh, robot);
        consumed_wh += tr_from.wh;
        let end_soc = soc_pct_after_energy(consumed_wh, robot);
        s_dist += tr_from.dist;
        s_head += tr_from.dist;
        s_dur += tr_from.dur;
        s_max_long = s_max_long.max(tr_from.max_long);
        s_max_cross = s_max_cross.max(tr_from.max_cross);
        segments.push(PlannedSegment {
            kind: SegmentKind::TransitFromDock,
            row_id: Some(t_first.row_id),
            pass_index: None,
            direction: None,
            turn_kind: TurnKind::None,
            waypoints: tr_from.waypoints.clone(),
            distance_m: tr_from.dist as f32,
            duration_s: tr_from.dur as f32,
            energy_wh: tr_from.wh as f32,
            max_long_slope_pct: tr_from.max_long as f32,
            max_cross_slope_pct: tr_from.max_cross as f32,
            max_curvature_inv_m: 0.0,
            start_soc_pct: start_soc,
            end_soc_pct: end_soc,
        });

        // 2. Interleaved RowScan and HeadlandTurn segments.
        let mut prev_row_id = t_first.row_id;
        for (item_idx, (task_idx, dir, maybe_turn)) in items.iter().enumerate() {
            let t = &tasks[*task_idx];
            if item_idx > 0 {
                if let Some(turn) = maybe_turn {
                    if turn.uses_reverse {
                        warnings.push(PlanWarning::ReverseManeuverUsed {
                            from_row_id: prev_row_id,
                            to_row_id: t.row_id,
                        });
                    }
                    let t_start_soc = soc_pct_after_energy(consumed_wh, robot);
                    consumed_wh += turn.energy_wh as f64;
                    let t_end_soc = soc_pct_after_energy(consumed_wh, robot);
                    s_dist += turn.distance_m as f64;
                    s_head += turn.distance_m as f64;
                    s_dur += turn.duration_s as f64;
                    s_max_long = s_max_long.max(turn.max_long_slope_pct as f64);
                    s_max_cross = s_max_cross.max(turn.max_cross_slope_pct as f64);
                    segments.push(PlannedSegment {
                        kind: SegmentKind::HeadlandTurn,
                        row_id: Some(t.row_id),
                        pass_index: None,
                        direction: None,
                        turn_kind: turn.kind,
                        waypoints: turn.waypoints.clone(),
                        distance_m: turn.distance_m,
                        duration_s: turn.duration_s,
                        energy_wh: turn.energy_wh,
                        max_long_slope_pct: turn.max_long_slope_pct,
                        max_cross_slope_pct: turn.max_cross_slope_pct,
                        max_curvature_inv_m: turn.max_curvature_inv_m,
                        start_soc_pct: t_start_soc,
                        end_soc_pct: t_end_soc,
                    });
                }
            }

            let (wps, dist, dur, wh, ml, mc) = match dir {
                RowDirection::Forward => (
                    &t.fwd_waypoints,
                    t.fwd_dist,
                    t.fwd_dur,
                    t.fwd_wh,
                    t.fwd_max_long,
                    t.fwd_max_cross,
                ),
                RowDirection::Reverse => (
                    &t.rev_waypoints,
                    t.rev_dist,
                    t.rev_dur,
                    t.rev_wh,
                    t.rev_max_long,
                    t.rev_max_cross,
                ),
            };
            if ml > 0.9 * (robot.max_long_slope_pct as f64) {
                warnings.push(PlanWarning::NearSlopeLimit {
                    row_id: Some(t.row_id),
                    slope_pct: ml as f32,
                    limit_pct: robot.max_long_slope_pct,
                });
            }
            if mc > 0.9 * (robot.max_cross_slope_pct as f64) {
                warnings.push(PlanWarning::NearCrossSlopeLimit {
                    row_id: Some(t.row_id),
                    cross_slope_pct: mc as f32,
                    limit_pct: robot.max_cross_slope_pct,
                });
            }

            let r_start_soc = soc_pct_after_energy(consumed_wh, robot);
            consumed_wh += wh;
            let r_end_soc = soc_pct_after_energy(consumed_wh, robot);
            s_dist += dist;
            s_prod += dist;
            s_dur += dur;
            s_max_long = s_max_long.max(ml);
            s_max_cross = s_max_cross.max(mc);
            segments.push(PlannedSegment {
                kind: SegmentKind::RowScan,
                row_id: Some(t.row_id),
                pass_index: Some(t.pass_index),
                direction: Some(*dir),
                turn_kind: TurnKind::None,
                waypoints: wps.clone(),
                distance_m: dist as f32,
                duration_s: dur as f32,
                energy_wh: wh as f32,
                max_long_slope_pct: ml as f32,
                max_cross_slope_pct: mc as f32,
                max_curvature_inv_m: 0.0,
                start_soc_pct: r_start_soc,
                end_soc_pct: r_end_soc,
            });
            prev_row_id = t.row_id;
        }

        // 3. Transit from last row exit back to dock.
        let (last_idx, last_dir, _) = &items[items.len() - 1];
        let t_last = &tasks[*last_idx];
        let tr_to = &t_last.exit_to_dock[Task::dir_idx(*last_dir)];
        let ret_start_soc = soc_pct_after_energy(consumed_wh, robot);
        consumed_wh += tr_to.wh;
        let ret_end_soc = soc_pct_after_energy(consumed_wh, robot);
        s_dist += tr_to.dist;
        s_head += tr_to.dist;
        s_dur += tr_to.dur;
        s_max_long = s_max_long.max(tr_to.max_long);
        s_max_cross = s_max_cross.max(tr_to.max_cross);
        segments.push(PlannedSegment {
            kind: SegmentKind::TransitToDock,
            row_id: Some(t_last.row_id),
            pass_index: None,
            direction: None,
            turn_kind: TurnKind::None,
            waypoints: tr_to.waypoints.clone(),
            distance_m: tr_to.dist as f32,
            duration_s: tr_to.dur as f32,
            energy_wh: tr_to.wh as f32,
            max_long_slope_pct: tr_to.max_long as f32,
            max_cross_slope_pct: tr_to.max_cross as f32,
            max_curvature_inv_m: 0.0,
            start_soc_pct: ret_start_soc,
            end_soc_pct: ret_end_soc,
        });

        let min_soc_pct = segments
            .iter()
            .map(|s| s.end_soc_pct)
            .fold(100.0_f32, f32::min);

        total_distance += s_dist;
        total_productive += s_prod;
        total_headland += s_head;
        total_energy += consumed_wh;
        total_duration += s_dur;

        sorties.push(SortiePlan {
            sortie_index: sortie_idx as u32,
            segments,
            total_distance_m: s_dist as f32,
            productive_distance_m: s_prod as f32,
            headland_distance_m: s_head as f32,
            estimated_duration_s: s_dur as f32,
            estimated_energy_wh: consumed_wh as f32,
            min_soc_pct,
            max_slope_pct: s_max_long as f32,
            max_cross_slope_pct: s_max_cross as f32,
        });
    }

    let field_efficiency_pct = if total_distance > 1e-9 {
        (100.0 * total_productive / total_distance) as f32
    } else {
        0.0
    };

    MissionPlan {
        sorties,
        total_distance_m: total_distance as f32,
        productive_distance_m: total_productive as f32,
        headland_distance_m: total_headland as f32,
        total_energy_wh: total_energy as f32,
        total_duration_s: total_duration as f32,
        field_efficiency_pct,
        warnings,
    }
}

/// Plans a battery-bounded multi-sortie field coverage mission.
pub fn plan_mission(
    rows: &[RowPolyline],
    headland_boundary: &[[f64; 2]],
    dock_xyz_m: [f64; 3],
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Result<MissionPlan, PlanError> {
    robot.validate()?;
    validate_config(cfg)?;
    validate_headland_polygon(headland_boundary)?;
    validate_rows(rows, headland_boundary, dock_xyz_m)?;

    let field_bbox = compute_field_bbox(rows);
    let usable_wh = robot.usable_battery_wh() as f64;
    let mut warnings: Vec<PlanWarning> = Vec::new();
    let mut tasks: Vec<Task> = Vec::new();

    // Build traversal tasks, optionally splitting oversized rows at provided CrossAisles.
    for row in rows {
        let base_wps = prepare_waypoints(&row.waypoints, cfg.dem.as_ref(), cfg.sample_z_from_dem);
        let probe = build_task_from_waypoints(
            row.row_id,
            1,
            base_wps.clone(),
            field_bbox,
            headland_boundary,
            dock_xyz_m,
            robot,
            cfg,
        )?;
        let req_fwd = probe.dock_to_entry[0].wh + probe.fwd_wh + probe.exit_to_dock[0].wh;
        let req_rev = probe.dock_to_entry[1].wh + probe.rev_wh + probe.exit_to_dock[1].wh;
        let min_req = req_fwd.min(req_rev);

        let sub_polylines: Vec<Vec<[f64; 3]>> = if min_req <= usable_wh + 1e-6 {
            vec![base_wps]
        } else {
            let mut split_indices: Vec<usize> = cfg
                .cross_aisles
                .iter()
                .filter(|ca| ca.row_id == row.row_id && ca.waypoint_index > 0 && ca.waypoint_index + 1 < base_wps.len())
                .map(|ca| ca.waypoint_index)
                .collect();
            split_indices.sort_unstable();
            split_indices.dedup();
            if split_indices.is_empty() {
                return Err(PlanError::RowExceedsBattery {
                    row_id: row.row_id,
                    required_wh: min_req as f32,
                    usable_wh: usable_wh as f32,
                });
            }
            let mut parts = Vec::new();
            let mut start = 0usize;
            for &idx in &split_indices {
                warnings.push(PlanWarning::RowSplitAtCrossAisle {
                    row_id: row.row_id,
                    waypoint_index: idx,
                });
                parts.push(base_wps[start..=idx].to_vec());
                start = idx;
            }
            parts.push(base_wps[start..].to_vec());
            parts
        };

        for pass in 1..=row.passes_required {
            for part_wps in &sub_polylines {
                let task = build_task_from_waypoints(
                    row.row_id,
                    pass,
                    part_wps.clone(),
                    field_bbox,
                    headland_boundary,
                    dock_xyz_m,
                    robot,
                    cfg,
                )?;
                let rf = task.dock_to_entry[0].wh + task.fwd_wh + task.exit_to_dock[0].wh;
                let rr = task.dock_to_entry[1].wh + task.rev_wh + task.exit_to_dock[1].wh;
                let mr = rf.min(rr);
                if mr > usable_wh + 1e-6 {
                    return Err(PlanError::RowExceedsBattery {
                        row_id: row.row_id,
                        required_wh: mr as f32,
                        usable_wh: usable_wh as f32,
                    });
                }
                tasks.push(task);
            }
        }
    }

    let raw_sorties = match cfg.strategy {
        RoutingStrategy::NaiveSequentialFishtail => {
            solve_naive_sequential_fishtail(&tasks, headland_boundary, usable_wh, robot, cfg)?
        }
        RoutingStrategy::Optimized => {
            let candidates = build_candidate_orders(&tasks, usable_wh, robot, cfg);
            let mut scored: Vec<(f64, Vec<usize>)> = candidates
                .into_iter()
                .map(|cand| {
                    let (e, hd) = evaluate_order_prins_fast(&tasks, &cand, usable_wh, robot, cfg);
                    (e + 1e-4 * hd, cand)
                })
                .collect();
            scored.sort_by(|a, b| a.0.total_cmp(&b.0));

            // Refine the top candidate with fast local search, then evaluate the best distinct
            // candidate orders with exact materialized Prins Split DP so approximation mismatch
            // never causes a sortie-count spill.
            let mut finalists: Vec<Vec<usize>> = Vec::new();
            if let Some((_, best_seed)) = scored.first() {
                let refined =
                    refine_order_local_search(&tasks, best_seed.clone(), usable_wh, robot, cfg);
                finalists.push(refined);
            }
            for (_, cand) in scored.into_iter().take(2) {
                if !finalists.contains(&cand) {
                    finalists.push(cand);
                }
            }

            let mut best_exact: Option<(f64, RawSorties)> = None;
            let mut last_err: Option<PlanError> = None;

            // Also evaluate direct sortie-aligned race-track blocks (zero cross-block bleed).
            if let Some(spatial) = candidates_spatial_order(&tasks) {
                if let Some(rt_sorties) = solve_racetrack_sorties_exact(
                    &tasks,
                    &spatial,
                    headland_boundary,
                    usable_wh,
                    robot,
                    cfg,
                ) {
                    let (tot_e, tot_hd) = exact_sorties_cost(&tasks, &rt_sorties);
                    best_exact = Some((tot_e + 1e-4 * tot_hd, rt_sorties));
                }
            }

            for order in finalists {
                match solve_exact_prins_split(
                    &tasks,
                    &order,
                    headland_boundary,
                    usable_wh,
                    robot,
                    cfg,
                ) {
                    Ok(sorties) => {
                        let (tot_e, tot_hd) = exact_sorties_cost(&tasks, &sorties);
                        let sc = tot_e + 1e-4 * tot_hd;
                        let better = match &best_exact {
                            None => true,
                            Some((cur_sc, _)) => sc < *cur_sc,
                        };
                        if better {
                            best_exact = Some((sc, sorties));
                        }
                    }
                    Err(e) => {
                        last_err = Some(e);
                    }
                }
            }

            match best_exact {
                Some((_, sorties)) => sorties,
                None => return Err(last_err.unwrap_or(PlanError::EmptyField)),
            }
        }
    };

    Ok(materialize_mission_plan(&tasks, raw_sorties, robot, warnings))
}

/// Independently validates a [`MissionPlan`] against all safety, coverage, kinematic,
/// headland-containment, and State-of-Charge reserve invariants.
pub fn validate_mission(
    rows: &[RowPolyline],
    headland_boundary: &[[f64; 2]],
    dock_xyz_m: [f64; 3],
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    plan: &MissionPlan,
) -> ValidationReport {
    let mut violations = Vec::new();

    if let Err(e) = robot.validate() {
        violations.push(ValidationViolation {
            code: String::from("INVALID_ROBOT"),
            sortie_index: None,
            segment_index: None,
            row_id: None,
            message: format!("{e}"),
        });
    }
    if let Err(e) = validate_headland_polygon(headland_boundary) {
        violations.push(ValidationViolation {
            code: String::from("INVALID_HEADLAND"),
            sortie_index: None,
            segment_index: None,
            row_id: None,
            message: format!("{e}"),
        });
    }
    if plan.sorties.is_empty() && !rows.is_empty() {
        violations.push(ValidationViolation {
            code: String::from("EMPTY_PLAN"),
            sortie_index: None,
            segment_index: None,
            row_id: None,
            message: String::from("plan contains no sorties for a non-empty field"),
        });
    }

    // Track covered distance per (row_id, pass_index) to support both whole rows and cross-aisle splits.
    let mut expected_row_len: Vec<(u32, u8, f64)> = Vec::with_capacity(rows.len());
    for row in rows {
        let mut len = 0.0;
        for w in row.waypoints.windows(2) {
            len += crate::geometry::dist_3d(w[0], w[1]);
        }
        expected_row_len.push((row.row_id, row.passes_required, len));
    }
    let mut covered_len_by_row: Vec<(u32, f64, u32)> = rows
        .iter()
        .map(|r| (r.row_id, 0.0_f64, 0u32))
        .collect();

    let r_min = robot.min_turn_radius_m as f64;
    let max_curv_limit = if r_min > 1e-9 {
        1.0 / r_min + 1e-5
    } else {
        f64::INFINITY
    };

    for sortie in &plan.sorties {
        if sortie.segments.is_empty() {
            violations.push(ValidationViolation {
                code: String::from("EMPTY_SORTIE"),
                sortie_index: Some(sortie.sortie_index),
                segment_index: None,
                row_id: None,
                message: String::from("sortie has no segments"),
            });
            continue;
        }

        // Check dock start and dock end.
        if let Some(first_wp) = sortie.segments.first().and_then(|s| s.waypoints.first()) {
            if dist_2d([first_wp[0], first_wp[1]], [dock_xyz_m[0], dock_xyz_m[1]]) > 0.05 {
                violations.push(ValidationViolation {
                    code: String::from("DOCK_START_MISMATCH"),
                    sortie_index: Some(sortie.sortie_index),
                    segment_index: Some(0),
                    row_id: None,
                    message: String::from("sortie does not start at dock"),
                });
            }
        }
        if let Some(last_wp) = sortie.segments.last().and_then(|s| s.waypoints.last()) {
            if dist_2d([last_wp[0], last_wp[1]], [dock_xyz_m[0], dock_xyz_m[1]]) > 0.05 {
                violations.push(ValidationViolation {
                    code: String::from("DOCK_END_MISMATCH"),
                    sortie_index: Some(sortie.sortie_index),
                    segment_index: Some(sortie.segments.len() - 1),
                    row_id: None,
                    message: String::from("sortie does not end at dock"),
                });
            }
        }

        // Check battery SoC reserve invariant.
        if sortie.min_soc_pct + 1e-3 < robot.reserve_soc_pct {
            violations.push(ValidationViolation {
                code: String::from("SOC_RESERVE_VIOLATION"),
                sortie_index: Some(sortie.sortie_index),
                segment_index: None,
                row_id: None,
                message: format!(
                    "sortie min_soc_pct {:.2}% is below reserve {:.2}%",
                    sortie.min_soc_pct, robot.reserve_soc_pct
                ),
            });
        }
        let recomputed_soc = soc_pct_after_energy(sortie.estimated_energy_wh as f64, robot);
        if recomputed_soc + 1e-2 < robot.reserve_soc_pct {
            violations.push(ValidationViolation {
                code: String::from("ENERGY_BUDGET_EXCEEDED"),
                sortie_index: Some(sortie.sortie_index),
                segment_index: None,
                row_id: None,
                message: format!(
                    "sortie energy {:.2} Wh yields SoC {:.2}% < reserve {:.2}%",
                    sortie.estimated_energy_wh, recomputed_soc, robot.reserve_soc_pct
                ),
            });
        }

        for (seg_idx, seg) in sortie.segments.iter().enumerate() {
            if seg.max_long_slope_pct > robot.max_long_slope_pct + 1e-3
                || seg.max_cross_slope_pct > robot.max_cross_slope_pct + 1e-3
            {
                violations.push(ValidationViolation {
                    code: String::from("SLOPE_EXCEEDED"),
                    sortie_index: Some(sortie.sortie_index),
                    segment_index: Some(seg_idx),
                    row_id: seg.row_id,
                    message: format!(
                        "segment slope long={:.2}%/cross={:.2}% exceeds limits {:.2}%/{:.2}%",
                        seg.max_long_slope_pct,
                        seg.max_cross_slope_pct,
                        robot.max_long_slope_pct,
                        robot.max_cross_slope_pct
                    ),
                });
            }

            if seg.kind == SegmentKind::HeadlandTurn {
                if !polyline_inside_polygon(&seg.waypoints, headland_boundary, 0.0) {
                    violations.push(ValidationViolation {
                        code: String::from("HEADLAND_BOUNDARY_EXIT"),
                        sortie_index: Some(sortie.sortie_index),
                        segment_index: Some(seg_idx),
                        row_id: seg.row_id,
                        message: String::from("headland turn exits headland boundary polygon"),
                    });
                }
                let allow_cusps = seg.turn_kind == TurnKind::FishtailKTurn;
                let curv = max_polyline_curvature(&seg.waypoints, allow_cusps);
                if curv > max_curv_limit {
                    violations.push(ValidationViolation {
                        code: String::from("CURVATURE_EXCEEDED"),
                        sortie_index: Some(sortie.sortie_index),
                        segment_index: Some(seg_idx),
                        row_id: seg.row_id,
                        message: format!(
                            "headland turn curvature {:.5} 1/m exceeds 1/R_min {:.5} 1/m",
                            curv, max_curv_limit
                        ),
                    });
                }
                // Tangent matching with preceding and succeeding RowScan segments (when R_min > 0).
                if r_min > 1e-9 && seg.waypoints.len() >= 2 {
                    if seg_idx > 0 && sortie.segments[seg_idx - 1].kind == SegmentKind::RowScan {
                        let prev_wps = &sortie.segments[seg_idx - 1].waypoints;
                        if prev_wps.len() >= 2 {
                            let h_row = heading_2d(
                                [prev_wps[prev_wps.len() - 2][0], prev_wps[prev_wps.len() - 2][1]],
                                [prev_wps[prev_wps.len() - 1][0], prev_wps[prev_wps.len() - 1][1]],
                            );
                            let h_turn = heading_2d(
                                [seg.waypoints[0][0], seg.waypoints[0][1]],
                                [seg.waypoints[1][0], seg.waypoints[1][1]],
                            );
                            let err = fabs(angle_diff(h_turn, h_row));
                            if err > 0.01 {
                                violations.push(ValidationViolation {
                                    code: String::from("EXIT_TANGENT_MISMATCH"),
                                    sortie_index: Some(sortie.sortie_index),
                                    segment_index: Some(seg_idx),
                                    row_id: seg.row_id,
                                    message: format!(
                                        "headland turn entry tangent error {:.4} rad > 0.01 rad",
                                        err
                                    ),
                                });
                            }
                        }
                    }
                    if seg_idx + 1 < sortie.segments.len()
                        && sortie.segments[seg_idx + 1].kind == SegmentKind::RowScan
                    {
                        let next_wps = &sortie.segments[seg_idx + 1].waypoints;
                        if next_wps.len() >= 2 {
                            let h_row = heading_2d(
                                [next_wps[0][0], next_wps[0][1]],
                                [next_wps[1][0], next_wps[1][1]],
                            );
                            let n = seg.waypoints.len();
                            let h_turn = heading_2d(
                                [seg.waypoints[n - 2][0], seg.waypoints[n - 2][1]],
                                [seg.waypoints[n - 1][0], seg.waypoints[n - 1][1]],
                            );
                            let err = fabs(angle_diff(h_turn, h_row));
                            if err > 0.01 {
                                violations.push(ValidationViolation {
                                    code: String::from("ENTRY_TANGENT_MISMATCH"),
                                    sortie_index: Some(sortie.sortie_index),
                                    segment_index: Some(seg_idx),
                                    row_id: seg.row_id,
                                    message: format!(
                                        "headland turn exit tangent error {:.4} rad > 0.01 rad",
                                        err
                                    ),
                                });
                            }
                        }
                    }
                }
            }

            if seg.kind == SegmentKind::RowScan {
                if let Some(rid) = seg.row_id {
                    if let Some(entry) = covered_len_by_row.iter_mut().find(|e| e.0 == rid) {
                        entry.1 += seg.distance_m as f64;
                        entry.2 += 1;
                    }
                }
            }
        }
    }

    // Verify 100% row coverage and exact pass count.
    let has_cross_aisles = !cfg.cross_aisles.is_empty();
    for (rid, passes, row_len) in expected_row_len {
        let expected_total = row_len * (passes as f64);
        let Some(&(_, cov_len, cov_count)) = covered_len_by_row.iter().find(|e| e.0 == rid) else {
            continue;
        };
        if !has_cross_aisles && cov_count != passes as u32 {
            violations.push(ValidationViolation {
                code: String::from("COVERAGE_PASS_COUNT"),
                sortie_index: None,
                segment_index: None,
                row_id: Some(rid),
                message: format!(
                    "row {rid} covered {cov_count} times, expected {passes}"
                ),
            });
        } else if fabs(cov_len - expected_total) > 0.02 * expected_total.max(1.0) {
            violations.push(ValidationViolation {
                code: String::from("COVERAGE_LENGTH_MISMATCH"),
                sortie_index: None,
                segment_index: None,
                row_id: Some(rid),
                message: format!(
                    "row {rid} covered length {:.2} m differs from expected {:.2} m",
                    cov_len, expected_total
                ),
            });
        }
    }

    ValidationReport {
        is_valid: violations.is_empty(),
        violations,
    }
}
