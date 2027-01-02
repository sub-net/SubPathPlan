use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use crate::energy::{
    evaluate_polyline_both_dirs, evaluate_segment_energy, headland_scrub_energy_wh,
    soc_pct_after_energy,
};
use crate::geometry::{
    angle_diff, dist_2d, heading_2d, max_polyline_curvature, validate_headland_polygon,
    HeadlandChecker,
};
use crate::headland::{
    eval_antiparallel_dubins_batch8, materialize_headland_transit,
    materialize_headland_turn_from_spec, plan_headland_turn_spec_checked,
    skid_steer_pivot_max_cross_slope, DockTransitCache, TransitCost, TurnBatchItem, TurnEval,
    TurnSpec,
};
use crate::math::{atan2, ceil, cos, fabs, hypot, sin, sqrt};
use crate::types::{
    DemGrid, MissionPlan, PlanError, PlanWarning, PlannedSegment, PlannerConfig, Pose2D,
    RobotProfile, RoutingStrategy, RowDirection, RowPolyline, SegmentKind, SortiePlan, TurnKind,
    ValidationReport, ValidationViolation,
};

/// Exact turn evaluation plus its compact `Copy` maneuver specification (zero arena writes).
type SpecTurn = (TurnEval, TurnSpec);
/// Exact turns between two consecutive rows, indexed `[from_dir][to_dir]`.
type PairTurns = [[Option<SpecTurn>; 2]; 2];
type SortieItem = (usize, RowDirection, Option<SpecTurn>);
type RawSorties = Vec<Vec<SortieItem>>;

#[derive(Clone, Copy, Debug)]
struct Task {
    row_id: u32,
    pass_index: u8,
    wp_start: usize,
    wp_len: usize,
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
    /// Endpoint elevations `[Forward, Reverse]` for entry and exit.
    entry_z_m: [f64; 2],
    exit_z_m: [f64; 2],
    /// Precomputed unit tangent vectors `(cos(h), sin(h))` for `[Forward, Reverse]` entry/exit.
    entry_dir: [[f64; 2]; 2],
    exit_dir: [[f64; 2]; 2],
    /// Midpoint XY for spatial ordering.
    midpoint: [f64; 2],
    /// Precomputed dock transit scalar costs: `[0]=Forward, [1]=Reverse`.
    dock_to_entry: [TransitCost; 2],
    exit_to_dock: [TransitCost; 2],
}

/// Compact L1-resident `Copy` task summary used in fast Prins evaluation and local search
/// (no heap pointers, flat contiguous layout).
#[derive(Clone, Copy, Debug)]
struct CompactTask {
    entry_xy: [[f64; 2]; 2],
    exit_xy: [[f64; 2]; 2],
    entry_z: [f64; 2],
    exit_z: [f64; 2],
    entry_dir: [[f64; 2]; 2],
    exit_dir: [[f64; 2]; 2],
    row_wh: [f64; 2],
    dock_to_entry_wh: [f64; 2],
    dock_to_entry_dist: [f64; 2],
    exit_to_dock_wh: [f64; 2],
    exit_to_dock_dist: [f64; 2],
}

impl CompactTask {
    #[inline]
    fn from_task(t: &Task) -> Self {
        Self {
            entry_xy: [
                [t.fwd_entry.x_m, t.fwd_entry.y_m],
                [t.rev_entry.x_m, t.rev_entry.y_m],
            ],
            exit_xy: [
                [t.fwd_exit.x_m, t.fwd_exit.y_m],
                [t.rev_exit.x_m, t.rev_exit.y_m],
            ],
            entry_z: t.entry_z_m,
            exit_z: t.exit_z_m,
            entry_dir: t.entry_dir,
            exit_dir: t.exit_dir,
            row_wh: [t.fwd_wh, t.rev_wh],
            dock_to_entry_wh: [t.dock_to_entry[0].wh, t.dock_to_entry[1].wh],
            dock_to_entry_dist: [t.dock_to_entry[0].dist, t.dock_to_entry[1].dist],
            exit_to_dock_wh: [t.exit_to_dock[0].wh, t.exit_to_dock[1].wh],
            exit_to_dock_dist: [t.exit_to_dock[0].dist, t.exit_to_dock[1].dist],
        }
    }
}

/// Hoisted robot/config constants for the O(1) turn estimator.
#[derive(Clone, Copy)]
struct FastTurnParams {
    r: f64,
    two_r: f64,
    pi_r: f64,
    omega_len: f64,
    rev_p: f64,
    mg_v: f64,
    c_rr: f64,
    inv_v_3600: f64,
    inv_drive: f64,
    regen: f64,
    aux: f64,
    k_turn: f64,
    k_slope_div_100: f64,
    rev_dwell_wh: f64,
}

impl FastTurnParams {
    fn new(robot: &RobotProfile, cfg: &PlannerConfig) -> Self {
        let r = robot.min_turn_radius_m as f64;
        let rev_p = (cfg.reverse_penalty_factor as f64).max(1.0);
        let v = (robot.headland_speed_m_s as f64).max(0.1);
        let aux = robot.aux_power_w as f64;
        Self {
            r,
            two_r: 2.0 * r,
            pi_r: PI * r,
            omega_len: r * (PI + 1.5),
            rev_p,
            mg_v: (robot.mass_kg as f64) * crate::types::GRAVITY_M_S2 * v,
            c_rr: robot.rolling_coeff as f64,
            inv_v_3600: 1.0 / (v * 3600.0),
            inv_drive: 1.0 / (robot.drive_efficiency as f64),
            regen: robot.regen_efficiency as f64,
            aux,
            k_turn: (cfg.turn_scrub_wh_per_rad as f64).max(0.0),
            k_slope_div_100: (cfg.turn_slope_factor as f64).max(0.0) / 100.0,
            rev_dwell_wh: aux * (3.0 * rev_p) / 3600.0,
        }
    }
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
        self.entry_z_m[Self::dir_idx(dir)]
    }

    #[inline]
    fn exit_z(&self, dir: RowDirection) -> f64 {
        self.exit_z_m[Self::dir_idx(dir)]
    }

    #[inline]
    fn waypoints<'a>(&self, row_wps: &'a [[f64; 3]]) -> &'a [[f64; 3]] {
        &row_wps[self.wp_start..self.wp_start + self.wp_len]
    }
}

/// Reusable scratch workspace for repeated calls to [`plan_mission_in`].
///
/// Retains internal row-waypoint arenas, Prins Split DP buffers, headland-turn scratch, and
/// generation-stamped local-search caches across calls to minimize reallocations (the returned
/// [`MissionPlan`] and transient candidate lists still allocate on the heap). Consecutive calls
/// of any field size, strategy, or config produce bit-identical results to fresh [`plan_mission`]
/// calls.
#[derive(Default, Debug)]
pub struct PlannerWorkspace {
    seen_ids: Vec<u32>,
    row_wps: Vec<[f64; 3]>,
    tasks: Vec<Task>,
    spatial: Vec<usize>,
    spacings: Vec<f64>,
    compact_tasks: Vec<CompactTask>,
    prins_scratch: PrinsFastScratch,
    ls_memo_key: Vec<u32>,
    ls_memo_gen: Vec<u32>,
    ls_memo_val: Vec<f64>,
    ls_gen: u32,
    ls_dirs: Vec<u8>,
    ls_cur_edge: Vec<f64>,
    ls_orig_order: Vec<usize>,
    exact_turns: Vec<PairTurns>,
    exact_dp_sc: Vec<f64>,
    exact_parent: Vec<Option<(usize, u8, u8)>>,
    exact_pref_e: [Vec<f64>; 2],
    exact_pref_te: [Vec<f64>; 2],
    exact_pref_thd: [Vec<f64>; 2],
    exact_pref_bad: [Vec<u32>; 2],
    exact_back_dir: Vec<[[(u8, u8); 2]; 2]>,
    turn_scratch_wps: Vec<[f64; 3]>,
    turn_scratch_rev: Vec<bool>,
    transit_cache: DockTransitCache,
}

impl PlannerWorkspace {
    /// Creates an empty reusable workspace (buffers grow lazily on first use).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

pub(crate) fn validate_config(cfg: &PlannerConfig) -> Result<(), PlanError> {
    let vals = [
        cfg.turn_scrub_wh_per_rad,
        cfg.turn_slope_factor,
        cfg.reverse_penalty_factor,
        cfg.headland_clearance_m,
        cfg.arc_sample_step_m,
        cfg.turn_arc_max_step_rad,
        cfg.transit_sample_step_m,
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
    if !(0.05..=20.0).contains(&cfg.arc_sample_step_m) {
        return Err(PlanError::InvalidInput(String::from(
            "arc_sample_step_m must be in 0.05..=20.0 m",
        )));
    }
    if !(0.0..=1.0).contains(&cfg.turn_arc_max_step_rad) {
        return Err(PlanError::InvalidInput(String::from(
            "turn_arc_max_step_rad must be in 0..=1 rad (0 = default)",
        )));
    }
    if cfg.transit_sample_step_m != 0.0 && !(0.25..=50.0).contains(&cfg.transit_sample_step_m) {
        return Err(PlanError::InvalidInput(String::from(
            "transit_sample_step_m must be 0 (default) or in 0.25..=50.0 m",
        )));
    }
    if let Some(dem) = &cfg.dem {
        dem.validate()?;
    }
    Ok(())
}

fn validate_rows(
    rows: &[RowPolyline],
    checker: HeadlandChecker<'_>,
    dock_xyz_m: [f64; 3],
    seen_ids: &mut Vec<u32>,
) -> Result<(), PlanError> {
    if rows.is_empty() {
        return Err(PlanError::EmptyField);
    }
    if dock_xyz_m.iter().any(|v| !v.is_finite()) {
        return Err(PlanError::InvalidInput(String::from(
            "dock_xyz_m contains non-finite coordinate",
        )));
    }
    if checker.signed_distance([dock_xyz_m[0], dock_xyz_m[1]]) < -1e-6 {
        return Err(PlanError::InvalidHeadlandBoundary(String::from(
            "dock lies outside headland boundary",
        )));
    }
    seen_ids.clear();
    seen_ids.reserve(rows.len());
    for row in rows {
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
        if !checker.polyline_inside(&row.waypoints, 0.0) {
            return Err(PlanError::InvalidRowGeometry {
                row_id: row.row_id,
                reason: String::from("row waypoints must lie inside headland boundary"),
            });
        }
    }
    seen_ids.sort_unstable();
    for win in seen_ids.windows(2) {
        if win[0] == win[1] {
            return Err(PlanError::DuplicateRowId { row_id: win[0] });
        }
    }
    Ok(())
}

#[inline(always)]
fn prepare_waypoints_into(
    raw: &[[f64; 3]],
    dem: Option<&DemGrid>,
    sample_z: bool,
    out: &mut Vec<[f64; 3]>,
) -> (usize, usize) {
    let start = out.len();
    out.reserve(raw.len());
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
        if out.len() > start {
            let prev = out[out.len() - 1];
            if dist_2d([prev[0], prev[1]], [p[0], p[1]]) <= 1e-9 && fabs(prev[2] - z) <= 1e-9 {
                continue;
            }
        }
        out.push([p[0], p[1], z]);
    }
    (start, out.len() - start)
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
#[inline(always)]
fn assemble_task(
    row_id: u32,
    pass_index: u8,
    wp_start: usize,
    wp_len: usize,
    wps: &[[f64; 3]],
    fwd_ev: crate::energy::PolylineEval,
    rev_ev: crate::energy::PolylineEval,
    t_dock_fwd: TransitCost,
    t_rev_dock: TransitCost,
    t_dock_rev: TransitCost,
    t_fwd_dock: TransitCost,
) -> Task {
    let n = wps.len();
    let h_start = heading_2d([wps[0][0], wps[0][1]], [wps[1][0], wps[1][1]]);
    let h_end = heading_2d([wps[n - 2][0], wps[n - 2][1]], [wps[n - 1][0], wps[n - 1][1]]);

    let fwd_entry = Pose2D {
        x_m: wps[0][0],
        y_m: wps[0][1],
        heading_rad: h_start,
    };
    let fwd_exit = Pose2D {
        x_m: wps[n - 1][0],
        y_m: wps[n - 1][1],
        heading_rad: h_end,
    };
    let rev_entry = Pose2D {
        x_m: wps[n - 1][0],
        y_m: wps[n - 1][1],
        heading_rad: crate::geometry::wrap_angle(h_end + PI),
    };
    let rev_exit = Pose2D {
        x_m: wps[0][0],
        y_m: wps[0][1],
        heading_rad: crate::geometry::wrap_angle(h_start + PI),
    };

    let mid_idx = n / 2;
    let midpoint = [wps[mid_idx][0], wps[mid_idx][1]];
    let z0 = wps[0][2];
    let z1 = wps[n - 1][2];

    let cs_start = [cos(h_start), sin(h_start)];
    let cs_end = [cos(h_end), sin(h_end)];
    let entry_dir = [cs_start, [-cs_end[0], -cs_end[1]]];
    let exit_dir = [cs_end, [-cs_start[0], -cs_start[1]]];

    Task {
        row_id,
        pass_index,
        wp_start,
        wp_len,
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
        entry_z_m: [z0, z1],
        exit_z_m: [z1, z0],
        entry_dir,
        exit_dir,
        midpoint,
        dock_to_entry: [t_dock_fwd, t_dock_rev],
        exit_to_dock: [t_fwd_dock, t_rev_dock],
    }
}

#[allow(clippy::too_many_arguments)]
fn build_task_from_arena_slice(
    row_id: u32,
    pass_index: u8,
    wp_start: usize,
    wp_len: usize,
    row_wps: &[[f64; 3]],
    transit_cache: &mut DockTransitCache,
    checker: HeadlandChecker<'_>,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Result<Task, PlanError> {
    if wp_len < 2 {
        return Err(PlanError::InvalidRowGeometry {
            row_id,
            reason: String::from("row requires at least 2 distinct waypoints"),
        });
    }
    let wps = &row_wps[wp_start..wp_start + wp_len];
    let (fwd_ev, rev_ev) =
        evaluate_polyline_both_dirs(wps, robot.nominal_speed_m_s, cfg.dem.as_ref(), robot)
            .map_err(|(segment_index, hazard)| PlanError::HazardDetected {
                row_id: Some(row_id),
                segment_index,
                hazard,
            })?;

    let map_transit_err = |e: PlanError| match e {
        PlanError::DockTransitInfeasible { reason, .. } => {
            PlanError::DockTransitInfeasible { row_id, reason }
        }
        other => other,
    };
    let (t_dock_fwd, t_rev_dock) = transit_cache
        .eval_dock_transit_pair(wps[0], checker, robot, cfg)
        .map_err(map_transit_err)?;
    let (t_dock_rev, t_fwd_dock) = transit_cache
        .eval_dock_transit_pair(wps[wps.len() - 1], checker, robot, cfg)
        .map_err(map_transit_err)?;

    Ok(assemble_task(
        row_id,
        pass_index,
        wp_start,
        wp_len,
        wps,
        fwd_ev,
        rev_ev,
        t_dock_fwd,
        t_rev_dock,
        t_dock_rev,
        t_fwd_dock,
    ))
}

/// Fast trig-free analytical O(1) turn energy + distance estimator operating on L1-resident
/// [`CompactTask`] and hoisted [`FastTurnParams`].
#[inline(always)]
fn estimate_turn_cost_fast(
    from: &CompactTask,
    di_a: usize,
    to: &CompactTask,
    di_b: usize,
    tp: &FastTurnParams,
) -> (f64, f64) {
    let p_exit = from.exit_xy[di_a];
    let p_entry = to.entry_xy[di_b];
    let z_exit = from.exit_z[di_a];
    let z_entry = to.entry_z[di_b];

    let dx = p_entry[0] - p_exit[0];
    let dy = p_entry[1] - p_exit[1];
    let chord = sqrt(dx * dx + dy * dy);

    let ea = from.exit_dir[di_a];
    let eb = to.entry_dir[di_b];
    let dot_dir = (ea[0] * eb[0] + ea[1] * eb[1]).clamp(-1.0, 1.0);
    let dth = if dot_dir <= -0.999 {
        PI
    } else if dot_dir >= 0.999 {
        0.0
    } else {
        (1.0 - dot_dir) * (0.5 * PI)
    };

    let fwd_proj = dx * ea[0] + dy * ea[1];
    let cross_field_pen = if fwd_proj < -20.0 {
        fabs(fwd_proj) * 2.0
    } else {
        0.0
    };

    let (arc_len, turn_ang, rev_mult) = if tp.r <= 1e-9 {
        (chord + cross_field_pen, dth.max(0.5 * PI), 1.0)
    } else if dth > 2.2 && chord < tp.two_r {
        let fishtail_len = tp.pi_r + (tp.two_r - chord).max(0.0);
        if tp.omega_len <= fishtail_len * tp.rev_p {
            (tp.omega_len + cross_field_pen, PI + 1.5, 1.0)
        } else {
            (fishtail_len + cross_field_pen, PI, tp.rev_p)
        }
    } else {
        let smooth_len = (tp.pi_r + (chord - tp.two_r).max(0.0)).max(chord);
        (smooth_len + cross_field_pen, dth.max(PI), 1.0)
    };

    let dz = z_entry - z_exit;
    let ds = sqrt(arc_len * arc_len + dz * dz);
    let (cos_a, sin_a) = if ds > 1e-9 {
        let inv_ds = 1.0 / ds;
        (arc_len * inv_ds, dz * inv_ds)
    } else {
        (1.0, 0.0)
    };
    let p_mech = tp.mg_v * (tp.c_rr * cos_a + sin_a);
    let p_drive = if p_mech >= 0.0 {
        p_mech * tp.inv_drive
    } else {
        p_mech * tp.regen
    };
    let p_total = (p_drive + tp.aux).max(0.0);
    let local_slope_pct = if arc_len > 1e-6 {
        100.0 * fabs(dz) / arc_len
    } else {
        0.0
    };
    let scrub = tp.k_turn * turn_ang * (1.0 + tp.k_slope_div_100 * local_slope_pct) * rev_mult;
    let mut e_wh = p_total * ds * tp.inv_v_3600 * rev_mult + scrub;
    if rev_mult > 1.0 {
        e_wh += tp.rev_dwell_wh;
    }
    (e_wh, arc_len)
}

/// Per-position flattened alternating-chain prefix entry (`[chain0, chain1]`) for sortie end `j`:
/// `a = rows[0..j) + turns[0..j-1)`, `end_e = a + exit_to_dock_wh`,
/// `end_sc = end_e + 1e-4 * (turn_hd[0..j-1) + exit_to_dock_dist)`.
#[derive(Clone, Copy, Default, Debug)]
struct ChainPos {
    a: [f64; 2],
    end_e: [f64; 2],
    end_sc: [f64; 2],
}

/// Per-position sortie start entry:
/// `k_e = dock_in_wh - (rows[0..i) + turns[0..i))`,
/// `k_sc = k_e + 1e-4 * (dock_in_hd - turn_hd[0..i))`.
#[derive(Clone, Copy, Default, Debug)]
struct ChainStart {
    k_e: [f64; 2],
    k_sc: [f64; 2],
}

/// Reusable scratch buffers for zero-allocation repeated calls to `evaluate_order_prins_fast`.
#[derive(Default, Debug)]
struct PrinsFastScratch {
    adj_turns: Vec<[[(f64, f64); 2]; 2]>,
    dp_sc: Vec<f64>,
    pos: Vec<ChainPos>,
    start: Vec<ChainStart>,
    /// Spatial rank of each task (`u32::MAX` when unset).
    rank: Vec<u32>,
    /// Memo of opposite-direction fast turn costs `[F->R, R->F]` for spatial-rank neighbours
    /// `delta in {-2, -1, +1, +2}` (`NaN` = not yet computed). Fits inside L1d alongside
    /// `CompactTask` for sequential multi-seed screening.
    opp_memo: Vec<[(f64, f64); 2]>,
}

impl PrinsFastScratch {
    #[cfg(feature = "parallel")]
    fn with_capacity(m: usize) -> Self {
        Self {
            adj_turns: Vec::with_capacity(m),
            dp_sc: Vec::with_capacity(m + 1),
            pos: Vec::with_capacity(m + 1),
            start: Vec::with_capacity(m),
            rank: Vec::new(),
            opp_memo: Vec::new(),
        }
    }

    /// Disables the cross-seed neighbour memo (used on parallel single-candidate workers).
    #[cfg(feature = "parallel")]
    fn clear_spatial_rank(&mut self) {
        self.rank.clear();
    }

    /// Enables the neighbour memo for orders built from `spatial`.
    fn set_spatial_rank(&mut self, spatial: &[usize]) {
        let m = spatial.len();
        self.rank.clear();
        self.rank.resize(m, u32::MAX);
        for (r, &t) in spatial.iter().enumerate() {
            self.rank[t] = r as u32;
        }
        self.opp_memo.clear();
        self.opp_memo.resize(m * 4, [(f64::NAN, f64::NAN); 2]);
    }

    /// Returns the opposite-direction fast turn costs `(a:F -> b:R, a:R -> b:F)`.
    #[inline(always)]
    fn opp_pair(
        &mut self,
        tasks: &[CompactTask],
        a: usize,
        b: usize,
        tp: &FastTurnParams,
    ) -> [(f64, f64); 2] {
        if self.rank.len() == tasks.len() {
            let slot = match self.rank[b] as i64 - self.rank[a] as i64 {
                -2 => 0,
                -1 => 1,
                1 => 2,
                2 => 3,
                _ => usize::MAX,
            };
            if slot != usize::MAX {
                let e = &mut self.opp_memo[a * 4 + slot];
                if e[0].0.is_nan() {
                    *e = [
                        estimate_turn_cost_fast(&tasks[a], 0, &tasks[b], 1, tp),
                        estimate_turn_cost_fast(&tasks[a], 1, &tasks[b], 0, tp),
                    ];
                }
                return *e;
            }
        }
        [
            estimate_turn_cost_fast(&tasks[a], 0, &tasks[b], 1, tp),
            estimate_turn_cost_fast(&tasks[a], 1, &tasks[b], 0, tp),
        ]
    }
}

/// Evaluates an ordering with Joint Direction-Aware Prins Split DP using the fast turn estimator,
/// returning the exact combined objective `total_energy_wh + 1e-4 * total_headland_dist_m`.
///
/// Uses single-scalar `dp_sc` O(1) prefix-sum subtractions along the two alternating direction
/// chains when no adjacent same-direction endpoints lie within `40 m`, falling back to the full
/// 2×2 transition DP on short-row fields. Reuses `scratch` for zero per-candidate heap allocs.
#[inline(always)]
fn evaluate_order_prins_fast(
    tasks: &[CompactTask],
    order: &[usize],
    usable_wh: f64,
    tp: &FastTurnParams,
    scratch: &mut PrinsFastScratch,
) -> f64 {
    let m = order.len();
    if m == 0 {
        return 0.0;
    }

    scratch.adj_turns.clear();
    let mut has_same_dir = false;
    for u in 0..m.saturating_sub(1) {
        let a = &tasks[order[u]];
        let b = &tasks[order[u + 1]];
        let mut mat = [[(f64::INFINITY, f64::INFINITY); 2]; 2];
        let opp = scratch.opp_pair(tasks, order[u], order[u + 1], tp);
        mat[0][1] = opp[0];
        mat[1][0] = opp[1];
        for di in 0..2 {
            let p_exit = a.exit_xy[di];
            let p_entry = b.entry_xy[di];
            let dx = p_entry[0] - p_exit[0];
            let dy = p_entry[1] - p_exit[1];
            if dx * dx + dy * dy <= 1600.0 {
                mat[di][di] = estimate_turn_cost_fast(a, di, b, di, tp);
                has_same_dir = true;
            }
        }
        scratch.adj_turns.push(mat);
    }

    scratch.dp_sc.clear();
    scratch.dp_sc.resize(m + 1, f64::INFINITY);
    scratch.dp_sc[0] = 0.0;

    if !has_same_dir {
        scratch.pos.clear();
        scratch.start.clear();
        scratch.pos.push(ChainPos::default());
        let mut pe = [0.0_f64; 2];
        let mut pte = [0.0_f64; 2];
        let mut pthd = [0.0_f64; 2];
        for k in 0..m {
            let t = &tasks[order[k]];
            let mut st = ChainStart::default();
            let mut ps = ChainPos::default();
            for c in 0..2 {
                let d_k = (k ^ c) & 1;
                let k_e = t.dock_to_entry_wh[d_k] - (pe[c] + pte[c]);
                let k_hd = t.dock_to_entry_dist[d_k] - pthd[c];
                st.k_e[c] = k_e;
                st.k_sc[c] = k_e + 1e-4 * k_hd;
                pe[c] += t.row_wh[d_k];
                let a = pe[c] + pte[c];
                let end_e = a + t.exit_to_dock_wh[d_k];
                let end_hd = pthd[c] + t.exit_to_dock_dist[d_k];
                ps.a[c] = a;
                ps.end_e[c] = end_e;
                ps.end_sc[c] = end_e + 1e-4 * end_hd;
                if k + 1 < m {
                    let (te, thd) = scratch.adj_turns[k][d_k][d_k ^ 1];
                    pte[c] += te;
                    pthd[c] += thd;
                }
            }
            scratch.start.push(st);
            scratch.pos.push(ps);
        }

        let pos = &scratch.pos;
        let start = &scratch.start;
        let dp_sc = &mut scratch.dp_sc;
        let lim = usable_wh + 1e-6;
        for i in 0..m {
            let base_sc = dp_sc[i];
            if !base_sc.is_finite() {
                continue;
            }
            let st = start[i];
            let ke0 = st.k_e[0];
            let ke1 = st.k_e[1];
            let bsc0 = base_sc + st.k_sc[0];
            let bsc1 = base_sc + st.k_sc[1];
            for (p, ds) in pos[i + 1..].iter().zip(dp_sc[i + 1..].iter_mut()) {
                if ke0 + p.a[0] > usable_wh && ke1 + p.a[1] > usable_wh {
                    break;
                }
                let c0 = if ke0 + p.end_e[0] <= lim {
                    bsc0 + p.end_sc[0]
                } else {
                    f64::INFINITY
                };
                let c1 = if ke1 + p.end_e[1] <= lim {
                    bsc1 + p.end_sc[1]
                } else {
                    f64::INFINITY
                };
                let best = if c1 < c0 { c1 } else { c0 };
                if best < *ds {
                    *ds = best;
                }
            }
        }
        return dp_sc[m];
    }

    let dp_sc = &mut scratch.dp_sc;
    let adj_turns = &scratch.adj_turns;
    for i in 0..m {
        if !dp_sc[i].is_finite() {
            continue;
        }
        let t_first = &tasks[order[i]];
        // Track 2 nondominated labels per ending direction: `[0]` = min energy, `[1]` = min
        // combined score `e + 1e-4 * hd` (preserves both feasibility and combined-objective optima).
        let e0 = t_first.dock_to_entry_wh[0] + t_first.row_wh[0];
        let e1 = t_first.dock_to_entry_wh[1] + t_first.row_wh[1];
        let hd0 = t_first.dock_to_entry_dist[0];
        let hd1 = t_first.dock_to_entry_dist[1];
        let mut sub_e = [[e0, e0], [e1, e1]];
        let mut sub_hd = [[hd0, hd0], [hd1, hd1]];

        for j in (i + 1)..=m {
            let t_last = &tasks[order[j - 1]];
            if j > i + 1 {
                let mat = &adj_turns[j - 2];
                let mut next_e = [[f64::INFINITY; 2]; 2];
                let mut next_hd = [[f64::INFINITY; 2]; 2];
                let mut next_sc = [f64::INFINITY; 2];
                for di_next in 0..2 {
                    let row_e = t_last.row_wh[di_next];
                    for di_prev in 0..2 {
                        let (turn_e, turn_d) = mat[di_prev][di_next];
                        if !turn_e.is_finite() {
                            continue;
                        }
                        for lbl in 0..2 {
                            let pe = sub_e[di_prev][lbl];
                            if !pe.is_finite() {
                                continue;
                            }
                            let cand_e = pe + turn_e + row_e;
                            let cand_hd = sub_hd[di_prev][lbl] + turn_d;
                            let cand_sc = cand_e + 1e-4 * cand_hd;
                            if cand_e < next_e[di_next][0]
                                || (cand_e == next_e[di_next][0]
                                    && cand_hd < next_hd[di_next][0])
                            {
                                next_e[di_next][0] = cand_e;
                                next_hd[di_next][0] = cand_hd;
                            }
                            if cand_sc < next_sc[di_next] {
                                next_sc[di_next] = cand_sc;
                                next_e[di_next][1] = cand_e;
                                next_hd[di_next][1] = cand_hd;
                            }
                        }
                    }
                }
                sub_e = next_e;
                sub_hd = next_hd;
            }

            let mut any_feasible = false;
            for di in 0..2 {
                for lbl in 0..2 {
                    if sub_e[di][lbl] <= usable_wh {
                        any_feasible = true;
                    }
                    let sortie_e = sub_e[di][lbl] + t_last.exit_to_dock_wh[di];
                    if sortie_e <= usable_wh + 1e-6 {
                        let cand_sc = dp_sc[i]
                            + sortie_e
                            + 1e-4 * (sub_hd[di][lbl] + t_last.exit_to_dock_dist[di]);
                        if cand_sc < dp_sc[j] {
                            dp_sc[j] = cand_sc;
                        }
                    }
                }
            }
            if !any_feasible {
                break;
            }
        }
    }

    dp_sc[m]
}

fn fill_spatial_order(tasks: &[Task], spatial: &mut Vec<usize>) {
    let m = tasks.len();
    spatial.clear();
    if m < 2 {
        spatial.extend(0..m);
        return;
    }
    let mut sum_cx = 0.0;
    let mut sum_cy = 0.0;
    for t in tasks {
        sum_cx += t.entry_dir[0][0];
        sum_cy += t.entry_dir[0][1];
    }
    let mean_h = if hypot(sum_cx, sum_cy) > 1e-6 {
        atan2(sum_cy, sum_cx)
    } else {
        tasks[0].fwd_entry.heading_rad
    };
    let perp_x = sin(mean_h);
    let perp_y = -cos(mean_h);

    spatial.extend(0..m);
    spatial.sort_by(|&a, &b| {
        let pa = tasks[a].midpoint[0] * perp_x + tasks[a].midpoint[1] * perp_y;
        let pb = tasks[b].midpoint[0] * perp_x + tasks[b].midpoint[1] * perp_y;
        pa.total_cmp(&pb)
            .then_with(|| tasks[a].row_id.cmp(&tasks[b].row_id))
            .then_with(|| tasks[a].pass_index.cmp(&tasks[b].pass_index))
    });
}

fn estimate_skip_stride(
    tasks: &[Task],
    spatial: &[usize],
    robot: &RobotProfile,
    spacings: &mut Vec<f64>,
) -> usize {
    let m = tasks.len();
    if m <= 1 {
        return 1;
    }
    let r = robot.min_turn_radius_m as f64;
    if r <= 1e-9 {
        return 1;
    }
    spacings.clear();
    spacings.reserve(m);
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
    let raw_stride = ceil((2.0 * r) / row_spacing.max(0.1));
    if !raw_stride.is_finite() || raw_stride >= m as f64 {
        m.max(1)
    } else {
        (raw_stride as usize).clamp(1, m.max(1))
    }
}

/// Builds deterministic candidate row orderings including local-block skip-row Boustrophedon,
/// full-field skip-row Boustrophedon, and spatial sweep. When `max_seed_orders > 0`, generates
/// only up to the top `max_seed_orders` priority seeds without constructing discarded orders.
fn build_candidate_orders(
    tasks: &[Task],
    spatial: &[usize],
    stride: usize,
    max_seed_orders: u32,
) -> Vec<(u8, Vec<usize>)> {
    let m = tasks.len();
    if m <= 1 {
        return vec![(0, (0..m).collect())];
    }

    let make_full_skip = || {
        let mut full_skip = Vec::with_capacity(m);
        for rem in 0..stride {
            let mut k = rem;
            while k < m {
                full_skip.push(spatial[k]);
                k += stride;
            }
        }
        full_skip
    };

    let make_block_s2 = |block_sz: usize| {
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
        order
    };

    let make_block_sn = |mult: usize| {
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
        order
    };

    let cap = if max_seed_orders > 0 {
        (max_seed_orders as usize).min(10)
    } else {
        10
    };
    let mut candidates: Vec<(u8, Vec<usize>)> = Vec::with_capacity(cap);

    if max_seed_orders > 0 {
        let limit = max_seed_orders as usize;
        if stride > 1 {
            candidates.push((0, make_full_skip()));
            if candidates.len() >= limit {
                return candidates;
            }
        }
        candidates.push((1, spatial.to_vec()));
        if candidates.len() >= limit {
            return candidates;
        }
        let mut rev_spatial = spatial.to_vec();
        rev_spatial.reverse();
        candidates.push((2, rev_spatial));
        if candidates.len() >= limit || stride <= 1 {
            return candidates;
        }
        if stride == 2 {
            for (block_sz, prio) in [(16usize, 3u8), (12, 5), (8, 7)] {
                let order = make_block_s2(block_sz);
                if candidates.len() + 1 == limit {
                    candidates.push((prio, order));
                    return candidates;
                }
                candidates.push((prio, order.clone()));
                let mut rev_order = order;
                rev_order.reverse();
                candidates.push((prio + 1, rev_order));
                if candidates.len() >= limit {
                    return candidates;
                }
            }
        } else {
            for (mult, prio) in [(6usize, 3u8), (3, 5)] {
                let order = make_block_sn(mult);
                if candidates.len() + 1 == limit {
                    candidates.push((prio, order));
                    return candidates;
                }
                candidates.push((prio, order.clone()));
                let mut rev_order = order;
                rev_order.reverse();
                candidates.push((prio + 1, rev_order));
                if candidates.len() >= limit {
                    return candidates;
                }
            }
        }
        return candidates;
    }

    candidates.push((1, spatial.to_vec()));

    if stride > 1 {
        if stride == 2 {
            for (block_sz, prio) in [(8usize, 7u8), (12, 5), (16, 3)] {
                let order = make_block_s2(block_sz);
                candidates.push((prio, order.clone()));
                let mut rev_order = order;
                rev_order.reverse();
                candidates.push((prio + 1, rev_order));
            }
        } else {
            for (mult, prio) in [(3usize, 5u8), (6, 3)] {
                let order = make_block_sn(mult);
                candidates.push((prio, order.clone()));
                let mut rev_order = order;
                rev_order.reverse();
                candidates.push((prio + 1, rev_order));
            }
        }

        candidates.push((0, make_full_skip()));
    }

    let mut rev_spatial = spatial.to_vec();
    rev_spatial.reverse();
    candidates.push((2, rev_spatial));

    candidates
}

/// Closure-free generation-stamped edge-cost memo so `refine_order_local_search` inlines
/// completely inside `RefineOrderOp`'s AVX2+FMA dispatch trampoline.
struct LsEdgeMemo<'a> {
    tasks: &'a [CompactTask],
    tp: &'a FastTurnParams,
    memo_on: bool,
    gen: u32,
    mask: usize,
    key: &'a mut [u32],
    gen_buf: &'a mut [u32],
    val: &'a mut [f64],
}

impl LsEdgeMemo<'_> {
    #[inline(always)]
    fn cost(&mut self, a_idx: usize, da: u8, b_idx: usize, db: u8) -> f64 {
        const MAX_PROBE: usize = 16;
        if !self.memo_on {
            let (e, hd) = estimate_turn_cost_fast(
                &self.tasks[a_idx],
                da as usize,
                &self.tasks[b_idx],
                db as usize,
                self.tp,
            );
            return e + 1e-3 * hd;
        }
        let key = ((a_idx as u32) << 17) | ((b_idx as u32) << 2) | ((da as u32) << 1) | db as u32;
        let mut slot = (key.wrapping_mul(0x9E37_79B1) as usize) & self.mask;
        for _ in 0..MAX_PROBE {
            if self.gen_buf[slot] == self.gen {
                if self.key[slot] == key {
                    return self.val[slot];
                }
            } else {
                let (e, hd) = estimate_turn_cost_fast(
                    &self.tasks[a_idx],
                    da as usize,
                    &self.tasks[b_idx],
                    db as usize,
                    self.tp,
                );
                let v = e + 1e-3 * hd;
                self.gen_buf[slot] = self.gen;
                self.key[slot] = key;
                self.val[slot] = v;
                return v;
            }
            slot = (slot + 1) & self.mask;
        }
        // Probe window saturated: compute uncached without spinning.
        let (e, hd) = estimate_turn_cost_fast(
            &self.tasks[a_idx],
            da as usize,
            &self.tasks[b_idx],
            db as usize,
            self.tp,
        );
        e + 1e-3 * hd
    }
}

#[cfg(test)]
pub(crate) fn test_ls_edge_memo_bounded_probe_when_full() -> bool {
    let ct = CompactTask {
        entry_xy: [[0.0, 0.0], [0.0, 10.0]],
        exit_xy: [[0.0, 10.0], [0.0, 0.0]],
        entry_z: [0.0, 0.0],
        exit_z: [0.0, 0.0],
        entry_dir: [[0.0, 1.0], [0.0, -1.0]],
        exit_dir: [[0.0, 1.0], [0.0, -1.0]],
        row_wh: [1.0, 1.0],
        dock_to_entry_wh: [0.5, 0.5],
        dock_to_entry_dist: [5.0, 5.0],
        exit_to_dock_wh: [0.5, 0.5],
        exit_to_dock_dist: [5.0, 5.0],
    };
    let tasks = [ct; 4];
    let robot = RobotProfile::default();
    let cfg = PlannerConfig::default();
    let tp = FastTurnParams::new(&robot, &cfg);
    // Deliberately fill every slot in the active generation with sentinel keys so a lookup misses.
    let mut key = [u32::MAX; 8];
    let mut gen_buf = [1u32; 8];
    let mut val = [0.0_f64; 8];
    let mut memo = LsEdgeMemo {
        tasks: &tasks,
        tp: &tp,
        memo_on: true,
        gen: 1,
        mask: 7,
        key: &mut key,
        gen_buf: &mut gen_buf,
        val: &mut val,
    };
    let v = memo.cost(0, 0, 1, 1);
    let (e, hd) = estimate_turn_cost_fast(&tasks[0], 0, &tasks[1], 1, &tp);
    v.is_finite() && fabs(v - (e + 1e-3 * hd)) < 1e-12
}

/// Refines a row ordering with fast O(1)-delta 2-Opt and Or-Opt on the giant tour operating on
/// L1-resident [`CompactTask`] structs and generation-stamped workspace buffers, followed by
/// Prins-Split verification.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn refine_order_local_search(
    tasks: &[CompactTask],
    mut order: Vec<usize>,
    seed_score: f64,
    usable_wh: f64,
    tp: &FastTurnParams,
    cfg: &PlannerConfig,
    prins_scratch: &mut PrinsFastScratch,
    memo_key: &mut Vec<u32>,
    memo_gen: &mut Vec<u32>,
    memo_val: &mut Vec<f64>,
    ls_gen: &mut u32,
    dirs: &mut Vec<u8>,
    cur_edge: &mut Vec<f64>,
    orig_order: &mut Vec<usize>,
) -> Vec<usize> {
    let m = order.len();
    if m <= 3 || cfg.max_local_search_iters == 0 {
        return order;
    }

    let memo_on = m < (1 << 15);
    let cap = if memo_on {
        (m * 16).next_power_of_two().max(512)
    } else {
        0
    };
    *ls_gen = ls_gen.wrapping_add(1);
    if *ls_gen == 0 {
        memo_gen.fill(0);
        *ls_gen = 1;
    }
    let gen = *ls_gen;
    if memo_on && memo_key.len() < cap {
        memo_key.resize(cap, 0);
        memo_gen.resize(cap, 0);
        memo_val.resize(cap, 0.0);
    }

    let mut memo = LsEdgeMemo {
        tasks,
        tp,
        memo_on,
        gen,
        mask: cap.wrapping_sub(1),
        key: &mut memo_key[..cap],
        gen_buf: &mut memo_gen[..cap],
        val: &mut memo_val[..cap],
    };

    dirs.clear();
    dirs.extend((0..m).map(|k| (k & 1) as u8));
    orig_order.clear();
    orig_order.extend_from_slice(&order);

    let max_iters = cfg.max_local_search_iters.min(3);
    let max_window = 5usize.min(m);

    cur_edge.clear();
    cur_edge.reserve(m.saturating_sub(1));
    for u in 0..(m - 1) {
        cur_edge.push(memo.cost(order[u], dirs[u], order[u + 1], dirs[u + 1]));
    }

    for _iter in 0..max_iters {
        let mut improved = false;

        // 1. O(1)-delta single-row direction flip.
        for i in 0..m {
            let old_d = dirs[i];
            let new_d = old_d ^ 1;
            let t = &tasks[order[i]];
            let mut old_c = t.row_wh[old_d as usize];
            let mut new_c = t.row_wh[new_d as usize];
            let mut left_new = 0.0;
            let mut right_new = 0.0;
            if i > 0 {
                old_c += cur_edge[i - 1];
                left_new = memo.cost(order[i - 1], dirs[i - 1], order[i], new_d);
                new_c += left_new;
            }
            if i + 1 < m {
                old_c += cur_edge[i];
                right_new = memo.cost(order[i], new_d, order[i + 1], dirs[i + 1]);
                new_c += right_new;
            }
            if new_c + 1e-6 < old_c {
                dirs[i] = new_d;
                if i > 0 {
                    cur_edge[i - 1] = left_new;
                }
                if i + 1 < m {
                    cur_edge[i] = right_new;
                }
                improved = true;
            }
        }

        // 2. O(1)-delta windowed 2-Opt with exact boundary-cost early pruning.
        for i in 0..m {
            let j_max = (i + max_window).min(m);
            for j in (i + 2)..=j_max {
                let lo_e = i.saturating_sub(1);
                let hi_e = j.min(m - 1);
                let mut old_c = 0.0;
                for &e in &cur_edge[lo_e..hi_e] {
                    old_c += e;
                }
                let mut new_c = 0.0;
                if i > 0 {
                    new_c += memo.cost(order[i - 1], dirs[i - 1], order[j - 1], dirs[j - 1]);
                    if new_c + 1e-6 >= old_c {
                        continue;
                    }
                }
                if j < m {
                    new_c += memo.cost(order[i], dirs[i], order[j], dirs[j]);
                    if new_c + 1e-6 >= old_c {
                        continue;
                    }
                }
                let mut aborted = false;
                for u in i..(j - 1) {
                    new_c += memo.cost(order[u + 1], dirs[u + 1], order[u], dirs[u]);
                    if new_c + 1e-6 >= old_c {
                        aborted = true;
                        break;
                    }
                }
                if !aborted && new_c + 1e-6 < old_c {
                    order[i..j].reverse();
                    dirs[i..j].reverse();
                    for u in lo_e..hi_e {
                        cur_edge[u] = memo.cost(order[u], dirs[u], order[u + 1], dirs[u + 1]);
                    }
                    improved = true;
                }
            }
        }

        // 3. Exact O(1) 3-edge splice delta windowed Or-Opt (relocate single task within ±3).
        if m >= 4 {
            for i in 0..m {
                let oi = order[i];
                let di = dirs[i];
                let lo = i.saturating_sub(3);
                let hi = (i + 3).min(m - 1);
                let mut rem_old = 0.0;
                if i > 0 {
                    rem_old += cur_edge[i - 1];
                }
                if i + 1 < m {
                    rem_old += cur_edge[i];
                }
                let rem_splice = if i > 0 && i + 1 < m {
                    memo.cost(order[i - 1], dirs[i - 1], order[i + 1], dirs[i + 1])
                } else {
                    0.0
                };
                let mut best_dest = i;
                let mut best_delta = -1e-6;
                for dest in lo..=hi {
                    if dest == i {
                        continue;
                    }
                    let delta = if dest == i + 1 {
                        let mut oc = cur_edge[i];
                        if i > 0 {
                            oc += cur_edge[i - 1];
                        }
                        if i + 2 < m {
                            oc += cur_edge[i + 1];
                        }
                        let mut nc = memo.cost(order[i + 1], dirs[i + 1], oi, di);
                        if i > 0 {
                            nc += memo.cost(order[i - 1], dirs[i - 1], order[i + 1], dirs[i + 1]);
                        }
                        if i + 2 < m {
                            nc += memo.cost(oi, di, order[i + 2], dirs[i + 2]);
                        }
                        nc - oc
                    } else if dest + 1 == i {
                        let mut oc = cur_edge[dest];
                        if dest > 0 {
                            oc += cur_edge[dest - 1];
                        }
                        if i + 1 < m {
                            oc += cur_edge[i];
                        }
                        let mut nc = memo.cost(oi, di, order[dest], dirs[dest]);
                        if dest > 0 {
                            nc += memo.cost(order[dest - 1], dirs[dest - 1], oi, di);
                        }
                        if i + 1 < m {
                            nc += memo.cost(order[dest], dirs[dest], order[i + 1], dirs[i + 1]);
                        }
                        nc - oc
                    } else if dest > i {
                        let mut ins_old = 0.0;
                        let mut ins_new = memo.cost(order[dest], dirs[dest], oi, di);
                        if dest + 1 < m {
                            ins_old += cur_edge[dest];
                            ins_new += memo.cost(oi, di, order[dest + 1], dirs[dest + 1]);
                        }
                        (rem_splice + ins_new) - (rem_old + ins_old)
                    } else {
                        let mut ins_old = 0.0;
                        let mut ins_new = memo.cost(oi, di, order[dest], dirs[dest]);
                        if dest > 0 {
                            ins_old += cur_edge[dest - 1];
                            ins_new += memo.cost(order[dest - 1], dirs[dest - 1], oi, di);
                        }
                        (rem_splice + ins_new) - (rem_old + ins_old)
                    };
                    if delta < best_delta {
                        best_delta = delta;
                        best_dest = dest;
                    }
                }
                if best_dest != i {
                    if best_dest > i {
                        order[i..=best_dest].rotate_left(1);
                        dirs[i..=best_dest].rotate_left(1);
                    } else {
                        order[best_dest..=i].rotate_right(1);
                        dirs[best_dest..=i].rotate_right(1);
                    }
                    let lo_u = i.min(best_dest).saturating_sub(1);
                    let hi_u = (i.max(best_dest) + 1).min(m - 1);
                    for u in lo_u..hi_u {
                        cur_edge[u] = memo.cost(order[u], dirs[u], order[u + 1], dirs[u + 1]);
                    }
                    improved = true;
                }
            }
        }

        if !improved {
            break;
        }
    }

    let cand_sc = evaluate_order_prins_fast(tasks, &order, usable_wh, tp, prins_scratch);
    if cand_sc < seed_score {
        order
    } else {
        order.clear();
        order.extend_from_slice(orig_order);
        order
    }
}

#[cfg(feature = "simd")]
struct RefineOrderOp<'a> {
    tasks: &'a [CompactTask],
    order: Vec<usize>,
    seed_score: f64,
    usable_wh: f64,
    tp: &'a FastTurnParams,
    cfg: &'a PlannerConfig,
    prins_scratch: &'a mut PrinsFastScratch,
    memo_key: &'a mut Vec<u32>,
    memo_gen: &'a mut Vec<u32>,
    memo_val: &'a mut Vec<f64>,
    ls_gen: &'a mut u32,
    dirs: &'a mut Vec<u8>,
    cur_edge: &'a mut Vec<f64>,
    orig_order: &'a mut Vec<usize>,
}

#[cfg(feature = "simd")]
impl pulp::WithSimd for RefineOrderOp<'_> {
    type Output = Vec<usize>;
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> Vec<usize> {
        refine_order_local_search(
            self.tasks,
            self.order,
            self.seed_score,
            self.usable_wh,
            self.tp,
            self.cfg,
            self.prins_scratch,
            self.memo_key,
            self.memo_gen,
            self.memo_val,
            self.ls_gen,
            self.dirs,
            self.cur_edge,
            self.orig_order,
        )
    }
}

/// Evaluates the exact headland turns between two consecutive rows (`F->R`, `R->F`, and
/// same-direction transitions when endpoints are within `40 m`) purely in scalar state.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn eval_pair_turns(
    a: &Task,
    b: &Task,
    checker: HeadlandChecker<'_>,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    scratch_wps: &mut Vec<[f64; 3]>,
    scratch_rev: &mut Vec<bool>,
) -> (PairTurns, bool) {
    let dirs = [RowDirection::Forward, RowDirection::Reverse];
    let mut mat: PairTurns = [[None, None], [None, None]];
    let mut same = false;
    for &(di_a, di_b) in &[(0usize, 1usize), (1usize, 0usize), (0usize, 0usize), (1usize, 1usize)] {
        let da = dirs[di_a];
        let db = dirs[di_b];
        let p_exit = a.exit_pose(da);
        let p_entry = b.entry_pose(db);
        if di_a == di_b {
            let has_uturn = mat[0][1].is_some() || mat[1][0].is_some();
            let dx = p_entry.x_m - p_exit.x_m;
            let dy = p_entry.y_m - p_exit.y_m;
            if has_uturn && dx * dx + dy * dy > 1600.0 {
                continue;
            }
        }
        if let Ok(t) = plan_headland_turn_spec_checked(
            p_exit,
            a.exit_z(da),
            p_entry,
            b.entry_z(db),
            checker,
            robot,
            cfg,
            false,
            scratch_wps,
            scratch_rev,
        ) {
            mat[di_a][di_b] = Some(t);
            same |= di_a == di_b;
        }
    }
    (mat, same)
}

#[cfg(feature = "simd")]
struct EvalSingleTurnOp<'a> {
    exit_pose: Pose2D,
    exit_z_m: f64,
    entry_pose: Pose2D,
    entry_z_m: f64,
    checker: HeadlandChecker<'a>,
    robot: &'a RobotProfile,
    cfg: &'a PlannerConfig,
    scratch_wps: &'a mut Vec<[f64; 3]>,
    scratch_rev: &'a mut Vec<bool>,
}

#[cfg(feature = "simd")]
impl pulp::WithSimd for EvalSingleTurnOp<'_> {
    type Output = Option<SpecTurn>;
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> Option<SpecTurn> {
        plan_headland_turn_spec_checked(
            self.exit_pose,
            self.exit_z_m,
            self.entry_pose,
            self.entry_z_m,
            self.checker,
            self.robot,
            self.cfg,
            false,
            self.scratch_wps,
            self.scratch_rev,
        )
        .ok()
    }
}

/// Out-of-line cold fallback for turns excluded from the 8-wide cross-turn batch (long wrap-around
/// jumps, non-analytic turns, Omega/Fishtail, clearance=0 retries, and same-direction transitions).
/// Keeps `EvalPairsRangeOp` tiny (~4 KB) inside L1 i-cache while still running long wrap-around
/// straight legs with AVX2 along-leg SIMD.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn eval_fallback_turn(
    exit_pose: Pose2D,
    exit_z_m: f64,
    entry_pose: Pose2D,
    entry_z_m: f64,
    checker: HeadlandChecker<'_>,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    scratch_wps: &mut Vec<[f64; 3]>,
    scratch_rev: &mut Vec<bool>,
) -> Option<SpecTurn> {
    #[cfg(feature = "simd")]
    {
        crate::simd::dispatch_simd(EvalSingleTurnOp {
            exit_pose,
            exit_z_m,
            entry_pose,
            entry_z_m,
            checker,
            robot,
            cfg,
            scratch_wps,
            scratch_rev,
        })
    }
    #[cfg(not(feature = "simd"))]
    {
        plan_headland_turn_spec_checked(
            exit_pose,
            exit_z_m,
            entry_pose,
            entry_z_m,
            checker,
            robot,
            cfg,
            false,
            scratch_wps,
            scratch_rev,
        )
        .ok()
    }
}

/// Evaluates consecutive row-pair headland turns for `u in u_start..u_end` using cross-turn
/// 8-wide SoA batch evaluation (`eval_antiparallel_dubins_batch8`) on rectangular headlands
/// through a single call site (keeping AVX2 code ~4 KB inside L1 i-cache). Long cross-field
/// wrap-around jumps (`chord > 20 m`) bypass the cross-turn batch so they vectorize 8-wide
/// along their own straight leg without stalling 7 short-turn lanes.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_pairs_range(
    tasks: &[Task],
    order: &[usize],
    u_start: usize,
    u_end: usize,
    checker: HeadlandChecker<'_>,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    turns_out: &mut Vec<PairTurns>,
    scratch_wps: &mut Vec<[f64; 3]>,
    scratch_rev: &mut Vec<bool>,
) -> bool {
    let n = u_end.saturating_sub(u_start);
    turns_out.clear();
    if n == 0 {
        return false;
    }

    let Some(rect) = checker.axis_rect().filter(|_| robot.min_turn_radius_m > 0.0) else {
        turns_out.reserve(n);
        let mut has_same_dir = false;
        for u in u_start..u_end {
            let (mat, same) = eval_pair_turns(
                &tasks[order[u]],
                &tasks[order[u + 1]],
                checker,
                robot,
                cfg,
                scratch_wps,
                scratch_rev,
            );
            turns_out.push(mat);
            has_same_dir |= same;
        }
        return has_same_dir;
    };

    turns_out.resize(n, [[None, None], [None, None]]);

    // Process `F->R` (stream 0, North headland) and `R->F` (stream 1, South headland) via ONE
    // single `eval_antiparallel_dubins_batch8` call site for optimal DEM L1 locality & code size.
    const MAX_BATCH_CHORD_SQ: f64 = 400.0; // 20 m: excludes long cross-field wrap-around jumps.
    for stream in 0..2usize {
        let di_a = stream;
        let di_b = stream ^ 1;
        let mut q_items = [TurnBatchItem::zero(); 8];
        let mut q_idx = [0usize; 8];
        let mut q_len = 0usize;

        for local_u in 0..=n {
            let flush = if local_u < n {
                let u = u_start + local_u;
                let a = &tasks[order[u]];
                let b = &tasks[order[u + 1]];
                let (ep, ez, np, nz) = if stream == 0 {
                    (a.fwd_exit, a.exit_z_m[0], b.rev_entry, b.entry_z_m[1])
                } else {
                    (a.rev_exit, a.exit_z_m[1], b.fwd_entry, b.entry_z_m[0])
                };
                let dx = np.x_m - ep.x_m;
                let dy = np.y_m - ep.y_m;
                if dx * dx + dy * dy <= MAX_BATCH_CHORD_SQ {
                    q_items[q_len] = TurnBatchItem {
                        exit_pose: ep,
                        exit_z_m: ez,
                        entry_pose: np,
                        entry_z_m: nz,
                        exit_dir: a.exit_dir[di_a],
                        entry_dir: b.entry_dir[di_b],
                    };
                    q_idx[q_len] = local_u;
                    q_len += 1;
                }
                q_len == 8
            } else {
                q_len > 0
            };

            if flush {
                let res = eval_antiparallel_dubins_batch8(&q_items, q_len, rect, robot, cfg);
                for l in 0..q_len {
                    turns_out[q_idx[l]][di_a][di_b] = res[l];
                }
                q_len = 0;
            }
        }
    }

    // Cold fallback for individual turns excluded/failed from batch8, plus same-dir transitions.
    let dirs = [RowDirection::Forward, RowDirection::Reverse];
    let mut has_same_dir = false;
    for (local_u, mat) in turns_out.iter_mut().enumerate() {
        let u = u_start + local_u;
        let a = &tasks[order[u]];
        let b = &tasks[order[u + 1]];
        if mat[0][1].is_none() {
            mat[0][1] = eval_fallback_turn(
                a.fwd_exit,
                a.exit_z_m[0],
                b.rev_entry,
                b.entry_z_m[1],
                checker,
                robot,
                cfg,
                scratch_wps,
                scratch_rev,
            );
        }
        if mat[1][0].is_none() {
            mat[1][0] = eval_fallback_turn(
                a.rev_exit,
                a.exit_z_m[1],
                b.fwd_entry,
                b.entry_z_m[0],
                checker,
                robot,
                cfg,
                scratch_wps,
                scratch_rev,
            );
        }
        let has_uturn = mat[0][1].is_some() || mat[1][0].is_some();
        for di in 0..2 {
            let d = dirs[di];
            let p_exit = a.exit_pose(d);
            let p_entry = b.entry_pose(d);
            let dx = p_entry.x_m - p_exit.x_m;
            let dy = p_entry.y_m - p_exit.y_m;
            if has_uturn && dx * dx + dy * dy > 1600.0 {
                continue;
            }
            if let Some(t) = eval_fallback_turn(
                p_exit,
                a.exit_z(d),
                p_entry,
                b.entry_z(d),
                checker,
                robot,
                cfg,
                scratch_wps,
                scratch_rev,
            ) {
                mat[di][di] = Some(t);
                has_same_dir = true;
            }
        }
    }
    has_same_dir
}

#[cfg(feature = "simd")]
struct EvalPairsRangeOp<'a> {
    tasks: &'a [Task],
    order: &'a [usize],
    u_start: usize,
    u_end: usize,
    checker: HeadlandChecker<'a>,
    robot: &'a RobotProfile,
    cfg: &'a PlannerConfig,
    turns_out: &'a mut Vec<PairTurns>,
    scratch_wps: &'a mut Vec<[f64; 3]>,
    scratch_rev: &'a mut Vec<bool>,
}

#[cfg(feature = "simd")]
impl pulp::WithSimd for EvalPairsRangeOp<'_> {
    type Output = bool;
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> bool {
        eval_pairs_range(
            self.tasks,
            self.order,
            self.u_start,
            self.u_end,
            self.checker,
            self.robot,
            self.cfg,
            self.turns_out,
            self.scratch_wps,
            self.scratch_rev,
        )
    }
}

/// Runs exact Joint Direction-Aware Prins Split DP using cross-turn 8-wide SIMD scalar-only
/// [`TurnEval`] + [`TurnSpec`] precomputation (zero waypoint writes during DP), returning
/// lightweight [`RawSorties`] specs for final materialization.
#[allow(clippy::too_many_arguments)]
fn solve_exact_prins_split(
    tasks: &[Task],
    order: &[usize],
    checker: HeadlandChecker<'_>,
    usable_wh: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    parallel: bool,
    ws: &mut PlannerWorkspace,
) -> Result<RawSorties, PlanError> {
    let m = order.len();
    let dirs = [RowDirection::Forward, RowDirection::Reverse];
    let n_pairs = m.saturating_sub(1);

    let mut has_same_dir = false;
    if parallel && n_pairs > 0 {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            const PAIR_CHUNK: usize = 32;
            let n_chunks = n_pairs.div_ceil(PAIR_CHUNK);
            let per_chunk: Vec<(Vec<PairTurns>, bool)> = (0..n_chunks)
                .into_par_iter()
                .map_init(
                    || (Vec::new(), Vec::new()),
                    |(sw, sr), ci| {
                        let u_start = ci * PAIR_CHUNK;
                        let u_end = (u_start + PAIR_CHUNK).min(n_pairs);
                        let mut local_turns = Vec::with_capacity(u_end - u_start);
                        let same = {
                            #[cfg(feature = "simd")]
                            {
                                crate::simd::dispatch_simd(EvalPairsRangeOp {
                                    tasks,
                                    order,
                                    u_start,
                                    u_end,
                                    checker,
                                    robot,
                                    cfg,
                                    turns_out: &mut local_turns,
                                    scratch_wps: sw,
                                    scratch_rev: sr,
                                })
                            }
                            #[cfg(not(feature = "simd"))]
                            {
                                eval_pairs_range(
                                    tasks,
                                    order,
                                    u_start,
                                    u_end,
                                    checker,
                                    robot,
                                    cfg,
                                    &mut local_turns,
                                    sw,
                                    sr,
                                )
                            }
                        };
                        (local_turns, same)
                    },
                )
                .collect();
            ws.exact_turns.clear();
            ws.exact_turns.reserve(n_pairs);
            for (chunk_turns, same) in per_chunk {
                ws.exact_turns.extend(chunk_turns);
                has_same_dir |= same;
            }
        }
    } else {
        #[cfg(feature = "simd")]
        {
            has_same_dir = crate::simd::dispatch_simd(EvalPairsRangeOp {
                tasks,
                order,
                u_start: 0,
                u_end: n_pairs,
                checker,
                robot,
                cfg,
                turns_out: &mut ws.exact_turns,
                scratch_wps: &mut ws.turn_scratch_wps,
                scratch_rev: &mut ws.turn_scratch_rev,
            });
        }
        #[cfg(not(feature = "simd"))]
        {
            has_same_dir = eval_pairs_range(
                tasks,
                order,
                0,
                n_pairs,
                checker,
                robot,
                cfg,
                &mut ws.exact_turns,
                &mut ws.turn_scratch_wps,
                &mut ws.turn_scratch_rev,
            );
        }
    }

    let turns = &ws.exact_turns;
    ws.exact_dp_sc.clear();
    ws.exact_dp_sc.resize(m + 1, f64::INFINITY);
    ws.exact_parent.clear();
    ws.exact_parent.resize(m + 1, None);
    ws.exact_dp_sc[0] = 0.0;

    if !has_same_dir {
        let mut all_ok = true;
        for c in 0..2 {
            ws.exact_pref_e[c].clear();
            ws.exact_pref_e[c].resize(m + 1, 0.0);
            ws.exact_pref_te[c].clear();
            ws.exact_pref_te[c].resize(m, 0.0);
            ws.exact_pref_thd[c].clear();
            ws.exact_pref_thd[c].resize(m, 0.0);
            ws.exact_pref_bad[c].clear();
            ws.exact_pref_bad[c].resize(m, 0);
            for k in 0..m {
                let d_k = (k ^ c) & 1;
                let t = &tasks[order[k]];
                ws.exact_pref_e[c][k + 1] =
                    ws.exact_pref_e[c][k] + if d_k == 0 { t.fwd_wh } else { t.rev_wh };
                if k + 1 < m {
                    let d_next = ((k + 1) ^ c) & 1;
                    if let Some((ref turn, _)) = turns[k][d_k][d_next] {
                        ws.exact_pref_te[c][k + 1] =
                            ws.exact_pref_te[c][k] + (turn.energy_wh as f64);
                        ws.exact_pref_thd[c][k + 1] =
                            ws.exact_pref_thd[c][k] + (turn.distance_m as f64);
                        ws.exact_pref_bad[c][k + 1] = ws.exact_pref_bad[c][k];
                    } else {
                        ws.exact_pref_te[c][k + 1] = ws.exact_pref_te[c][k];
                        ws.exact_pref_thd[c][k + 1] = ws.exact_pref_thd[c][k];
                        ws.exact_pref_bad[c][k + 1] = ws.exact_pref_bad[c][k] + 1;
                        all_ok = false;
                    }
                }
            }
        }

        // Always build compact ChainPos/ChainStart tables (used for both all-ok and partial-bad).
        ws.prins_scratch.pos.clear();
        ws.prins_scratch.start.clear();
        ws.prins_scratch.pos.push(ChainPos::default());
        for k in 0..m {
            let t = &tasks[order[k]];
            let mut st = ChainStart::default();
            let mut ps = ChainPos::default();
            for c in 0..2 {
                let d_k = (k ^ c) & 1;
                let pe_k = ws.exact_pref_e[c][k] + ws.exact_pref_te[c][k];
                let phd_k = ws.exact_pref_thd[c][k];
                let k_e = t.dock_to_entry[d_k].wh - pe_k;
                let k_hd = t.dock_to_entry[d_k].dist - phd_k;
                st.k_e[c] = k_e;
                st.k_sc[c] = k_e + 1e-4 * k_hd;
                let a = ws.exact_pref_e[c][k + 1] + ws.exact_pref_te[c][k];
                let end_e = a + t.exit_to_dock[d_k].wh;
                let end_hd = phd_k + t.exit_to_dock[d_k].dist;
                ps.a[c] = a;
                ps.end_e[c] = end_e;
                ps.end_sc[c] = end_e + 1e-4 * end_hd;
            }
            ws.prins_scratch.start.push(st);
            ws.prins_scratch.pos.push(ps);
        }

        let pos = &ws.prins_scratch.pos;
        let start = &ws.prins_scratch.start;
        let dp_sc = &mut ws.exact_dp_sc;
        let parent = &mut ws.exact_parent;
        let lim = usable_wh + 1e-6;
        if all_ok {
            for i in 0..m {
                let base_sc = dp_sc[i];
                if !base_sc.is_finite() {
                    continue;
                }
                let st = start[i];
                let ke0 = st.k_e[0];
                let ke1 = st.k_e[1];
                let bsc0 = base_sc + st.k_sc[0];
                let bsc1 = base_sc + st.k_sc[1];
                for j in (i + 1)..=m {
                    let p = &pos[j];
                    if ke0 + p.a[0] > usable_wh && ke1 + p.a[1] > usable_wh {
                        break;
                    }
                    let c0 = if ke0 + p.end_e[0] <= lim {
                        bsc0 + p.end_sc[0]
                    } else {
                        f64::INFINITY
                    };
                    let c1 = if ke1 + p.end_e[1] <= lim {
                        bsc1 + p.end_sc[1]
                    } else {
                        f64::INFINITY
                    };
                    let end_d0 = ((j - 1) & 1) as u8;
                    let (best, end_d) = if c1 < c0 {
                        (c1, end_d0 ^ 1)
                    } else {
                        (c0, end_d0)
                    };
                    if best < dp_sc[j] {
                        dp_sc[j] = best;
                        parent[j] = Some((i, end_d, 0));
                    }
                }
            }
        } else {
            let pref_bad = &ws.exact_pref_bad;
            for i in 0..m {
                let base_sc = dp_sc[i];
                if !base_sc.is_finite() {
                    continue;
                }
                let st = start[i];
                let ke0 = st.k_e[0];
                let ke1 = st.k_e[1];
                let bsc0 = base_sc + st.k_sc[0];
                let bsc1 = base_sc + st.k_sc[1];
                let bad0_i = pref_bad[0][i];
                let bad1_i = pref_bad[1][i];
                for j in (i + 1)..=m {
                    let last_idx = j - 1;
                    let p = &pos[j];
                    let ok0 = pref_bad[0][last_idx] == bad0_i;
                    let ok1 = pref_bad[1][last_idx] == bad1_i;
                    let sub0 = if ok0 { ke0 + p.a[0] } else { f64::INFINITY };
                    let sub1 = if ok1 { ke1 + p.a[1] } else { f64::INFINITY };
                    if sub0 > usable_wh && sub1 > usable_wh {
                        break;
                    }
                    let c0 = if ok0 && ke0 + p.end_e[0] <= lim {
                        bsc0 + p.end_sc[0]
                    } else {
                        f64::INFINITY
                    };
                    let c1 = if ok1 && ke1 + p.end_e[1] <= lim {
                        bsc1 + p.end_sc[1]
                    } else {
                        f64::INFINITY
                    };
                    let end_d0 = (last_idx & 1) as u8;
                    let (best, end_d) = if c1 < c0 {
                        (c1, end_d0 ^ 1)
                    } else {
                        (c0, end_d0)
                    };
                    if best < dp_sc[j] {
                        dp_sc[j] = best;
                        parent[j] = Some((i, end_d, 0));
                    }
                }
            }
        }
    } else {
        let dp_sc = &mut ws.exact_dp_sc;
        let parent = &mut ws.exact_parent;
        for i in 0..m {
            if !dp_sc[i].is_finite() {
                continue;
            }
            let t_first = &tasks[order[i]];
            let e0 = t_first.dock_to_entry[0].wh + t_first.fwd_wh;
            let e1 = t_first.dock_to_entry[1].wh + t_first.rev_wh;
            let hd0 = t_first.dock_to_entry[0].dist;
            let hd1 = t_first.dock_to_entry[1].dist;
            let mut sub_e = [[e0, e0], [e1, e1]];
            let mut sub_hd = [[hd0, hd0], [hd1, hd1]];

            for j in (i + 1)..=m {
                let t_last = &tasks[order[j - 1]];
                if j > i + 1 {
                    let mut next_e = [[f64::INFINITY; 2]; 2];
                    let mut next_hd = [[f64::INFINITY; 2]; 2];
                    let mut next_sc = [f64::INFINITY; 2];
                    let pair_turns = &turns[j - 2];

                    for (di_next, &d_next) in dirs.iter().enumerate() {
                        let row_e = t_last.row_wh(d_next);
                        for di_prev in 0..2 {
                            if let Some((ref turn, _)) = pair_turns[di_prev][di_next] {
                                let te = turn.energy_wh as f64;
                                let td = turn.distance_m as f64;
                                for lbl in 0..2 {
                                    let pe = sub_e[di_prev][lbl];
                                    if !pe.is_finite() {
                                        continue;
                                    }
                                    let cand_e = pe + te + row_e;
                                    let cand_hd = sub_hd[di_prev][lbl] + td;
                                    let cand_sc = cand_e + 1e-4 * cand_hd;
                                    if cand_e < next_e[di_next][0]
                                        || (cand_e == next_e[di_next][0]
                                            && cand_hd < next_hd[di_next][0])
                                    {
                                        next_e[di_next][0] = cand_e;
                                        next_hd[di_next][0] = cand_hd;
                                    }
                                    if cand_sc < next_sc[di_next] {
                                        next_sc[di_next] = cand_sc;
                                        next_e[di_next][1] = cand_e;
                                        next_hd[di_next][1] = cand_hd;
                                    }
                                }
                            }
                        }
                    }
                    sub_e = next_e;
                    sub_hd = next_hd;
                }

                let mut any_under = false;
                for di in 0..2 {
                    for lbl in 0..2 {
                        if sub_e[di][lbl] <= usable_wh {
                            any_under = true;
                        }
                        let sortie_e = sub_e[di][lbl] + t_last.exit_to_dock[di].wh;
                        if sortie_e <= usable_wh + 1e-6 {
                            let cand_sc = dp_sc[i]
                                + sortie_e
                                + 1e-4 * (sub_hd[di][lbl] + t_last.exit_to_dock[di].dist);
                            if cand_sc < dp_sc[j] {
                                dp_sc[j] = cand_sc;
                                parent[j] = Some((i, di as u8, lbl as u8));
                            }
                        }
                    }
                }
                if !any_under {
                    break;
                }
            }
        }
    }

    if !ws.exact_dp_sc[m].is_finite() {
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

    // Reconstruct lightweight winning sortie items (waypoints materialized in the final pass).
    let mut sorties_rev: RawSorties = Vec::new();
    let back_dir = &mut ws.exact_back_dir;
    let mut cur = m;
    while cur > 0 {
        let (prev, end_di, end_lbl) = ws.exact_parent[cur].ok_or_else(|| {
            PlanError::InvalidInput(String::from("internal Prins Split reconstruction error"))
        })?;
        let slen = cur - prev;
        let mut chosen_dirs = vec![RowDirection::Forward; slen];
        if !has_same_dir {
            let mut cur_d = end_di as usize;
            for k in (0..slen).rev() {
                chosen_dirs[k] = dirs[cur_d];
                cur_d ^= 1;
            }
        } else {
            let t_first = &tasks[order[prev]];
            let e0 = t_first.dock_to_entry[0].wh + t_first.fwd_wh;
            let e1 = t_first.dock_to_entry[1].wh + t_first.rev_wh;
            let hd0 = t_first.dock_to_entry[0].dist;
            let hd1 = t_first.dock_to_entry[1].dist;
            let mut sub_e = [[e0, e0], [e1, e1]];
            let mut sub_hd = [[hd0, hd0], [hd1, hd1]];
            back_dir.clear();
            back_dir.push([[(0, 0); 2]; 2]);
            for offset in 1..slen {
                let u = prev + offset;
                let t_cur = &tasks[order[u]];
                let pair_turns = &turns[u - 1];
                let mut next_e = [[f64::INFINITY; 2]; 2];
                let mut next_hd = [[f64::INFINITY; 2]; 2];
                let mut next_sc = [f64::INFINITY; 2];
                let mut step_back = [[(0u8, 0u8); 2]; 2];
                for (di_next, &d_next) in dirs.iter().enumerate() {
                    let row_e = t_cur.row_wh(d_next);
                    for di_prev in 0..2 {
                        if let Some((ref turn, _)) = pair_turns[di_prev][di_next] {
                            let te = turn.energy_wh as f64;
                            let td = turn.distance_m as f64;
                            for lbl in 0..2 {
                                let pe = sub_e[di_prev][lbl];
                                if !pe.is_finite() {
                                    continue;
                                }
                                let cand_e = pe + te + row_e;
                                let cand_hd = sub_hd[di_prev][lbl] + td;
                                let cand_sc = cand_e + 1e-4 * cand_hd;
                                if cand_e < next_e[di_next][0]
                                    || (cand_e == next_e[di_next][0]
                                        && cand_hd < next_hd[di_next][0])
                                {
                                    next_e[di_next][0] = cand_e;
                                    next_hd[di_next][0] = cand_hd;
                                    step_back[di_next][0] = (di_prev as u8, lbl as u8);
                                }
                                if cand_sc < next_sc[di_next] {
                                    next_sc[di_next] = cand_sc;
                                    next_e[di_next][1] = cand_e;
                                    next_hd[di_next][1] = cand_hd;
                                    step_back[di_next][1] = (di_prev as u8, lbl as u8);
                                }
                            }
                        }
                    }
                }
                sub_e = next_e;
                sub_hd = next_hd;
                back_dir.push(step_back);
            }
            let mut cur_d = end_di as usize;
            let mut cur_l = end_lbl as usize;
            for k in (0..slen).rev() {
                chosen_dirs[k] = dirs[cur_d];
                let (pd, pl) = back_dir[k][cur_d][cur_l];
                cur_d = pd as usize;
                cur_l = pl as usize;
            }
        }

        let mut sortie_items = Vec::with_capacity(slen);
        for offset in 0..slen {
            let u = prev + offset;
            let dir = chosen_dirs[offset];
            let turn = if offset == 0 {
                None
            } else {
                let d_prev = chosen_dirs[offset - 1];
                turns[u - 1][Task::dir_idx(d_prev)][Task::dir_idx(dir)]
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
fn solve_naive_sequential_fishtail(
    tasks: &[Task],
    checker: HeadlandChecker<'_>,
    usable_wh: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    scratch_wps: &mut Vec<[f64; 3]>,
    scratch_rev: &mut Vec<bool>,
) -> Result<RawSorties, PlanError> {
    let m = tasks.len();
    let mut sorties: RawSorties = Vec::new();
    let mut i = 0;

    while i < m {
        let d0 = if (i & 1) == 0 {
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
            let turn = match plan_headland_turn_spec_checked(
                t_prev.exit_pose(prev_dir),
                t_prev.exit_z(prev_dir),
                t_next.entry_pose(next_dir),
                t_next.entry_z(next_dir),
                checker,
                robot,
                cfg,
                force_fishtail,
                scratch_wps,
                scratch_rev,
            ) {
                Ok(t) => t,
                Err(_) => break,
            };
            let di_next = Task::dir_idx(next_dir);
            let cand_total = acc_e
                + (turn.0.energy_wh as f64)
                + t_next.row_wh(next_dir)
                + t_next.exit_to_dock[di_next].wh;
            if cand_total <= usable_wh + 1e-6 {
                acc_e += (turn.0.energy_wh as f64) + t_next.row_wh(next_dir);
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

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn materialize_one_sortie(
    sortie_idx: usize,
    items: &[SortieItem],
    tasks: &[Task],
    row_wps: &[[f64; 3]],
    field_bbox: [f64; 4],
    dock_xyz_m: [f64; 3],
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> (SortiePlan, Vec<PlanWarning>, [f64; 5]) {
    let mut segments = Vec::with_capacity(items.len() * 2 + 1);
    let mut local_warnings = Vec::new();
    let mut consumed_wh = 0.0_f64;
    let mut s_dist = 0.0_f64;
    let mut s_prod = 0.0_f64;
    let mut s_head = 0.0_f64;
    let mut s_dur = 0.0_f64;
    let mut s_max_long = 0.0_f64;
    let mut s_max_cross = 0.0_f64;

    // 1. Transit from dock to first row entry.
    let (first_idx, first_dir, _) = items[0];
    let t_first = &tasks[first_idx];
    let tr_from = &t_first.dock_to_entry[Task::dir_idx(first_dir)];
    let first_wps = t_first.waypoints(row_wps);
    let first_entry_pt = match first_dir {
        RowDirection::Forward => first_wps[0],
        RowDirection::Reverse => first_wps[first_wps.len() - 1],
    };
    let from_wps = materialize_headland_transit(
        dock_xyz_m,
        first_entry_pt,
        field_bbox,
        tr_from.corridor_kind,
        false,
        robot,
        cfg,
    );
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
        waypoints: from_wps,
        distance_m: tr_from.dist as f32,
        duration_s: tr_from.dur as f32,
        energy_wh: tr_from.wh as f32,
        max_long_slope_pct: tr_from.max_long as f32,
        max_cross_slope_pct: tr_from.max_cross as f32,
        max_curvature_inv_m: tr_from.max_curv as f32,
        start_soc_pct: start_soc,
        end_soc_pct: end_soc,
    });

    // 2. Interleaved RowScan and HeadlandTurn segments.
    let mut prev_idx = first_idx;
    let mut prev_dir = first_dir;
    let mut prev_row_id = t_first.row_id;
    for (item_idx, &(task_idx, dir, maybe_spec)) in items.iter().enumerate() {
        let t = &tasks[task_idx];
        if item_idx > 0 {
            if let Some((eval, spec)) = maybe_spec {
                let t_prev = &tasks[prev_idx];
                let turn = materialize_headland_turn_from_spec(
                    &eval,
                    &spec,
                    t_prev.exit_pose(prev_dir),
                    t_prev.exit_z(prev_dir),
                    t.entry_pose(dir),
                    t.entry_z(dir),
                    robot,
                    cfg,
                );
                if turn.uses_reverse {
                    local_warnings.push(PlanWarning::ReverseManeuverUsed {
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
                    waypoints: turn.waypoints,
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

        let base_wps = t.waypoints(row_wps);
        let (wps, dist, dur, wh, ml, mc) = match dir {
            RowDirection::Forward => (
                base_wps.to_vec(),
                t.fwd_dist,
                t.fwd_dur,
                t.fwd_wh,
                t.fwd_max_long,
                t.fwd_max_cross,
            ),
            RowDirection::Reverse => (
                base_wps.iter().rev().copied().collect(),
                t.rev_dist,
                t.rev_dur,
                t.rev_wh,
                t.rev_max_long,
                t.rev_max_cross,
            ),
        };
        if ml > 0.9 * (robot.max_long_slope_pct as f64) {
            local_warnings.push(PlanWarning::NearSlopeLimit {
                row_id: Some(t.row_id),
                slope_pct: ml as f32,
                limit_pct: robot.max_long_slope_pct,
            });
        }
        if mc > 0.9 * (robot.max_cross_slope_pct as f64) {
            local_warnings.push(PlanWarning::NearCrossSlopeLimit {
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
            direction: Some(dir),
            turn_kind: TurnKind::None,
            waypoints: wps,
            distance_m: dist as f32,
            duration_s: dur as f32,
            energy_wh: wh as f32,
            max_long_slope_pct: ml as f32,
            max_cross_slope_pct: mc as f32,
            max_curvature_inv_m: 0.0,
            start_soc_pct: r_start_soc,
            end_soc_pct: r_end_soc,
        });
        prev_idx = task_idx;
        prev_dir = dir;
        prev_row_id = t.row_id;
    }

    // 3. Transit from last row exit back to dock.
    let (last_idx, last_dir, _) = items[items.len() - 1];
    let t_last = &tasks[last_idx];
    let tr_to = &t_last.exit_to_dock[Task::dir_idx(last_dir)];
    let last_wps = t_last.waypoints(row_wps);
    let last_exit_pt = match last_dir {
        RowDirection::Forward => last_wps[last_wps.len() - 1],
        RowDirection::Reverse => last_wps[0],
    };
    let to_wps = materialize_headland_transit(
        dock_xyz_m,
        last_exit_pt,
        field_bbox,
        tr_to.corridor_kind,
        true,
        robot,
        cfg,
    );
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
        waypoints: to_wps,
        distance_m: tr_to.dist as f32,
        duration_s: tr_to.dur as f32,
        energy_wh: tr_to.wh as f32,
        max_long_slope_pct: tr_to.max_long as f32,
        max_cross_slope_pct: tr_to.max_cross as f32,
        max_curvature_inv_m: tr_to.max_curv as f32,
        start_soc_pct: ret_start_soc,
        end_soc_pct: ret_end_soc,
    });

    let min_soc_pct = segments
        .iter()
        .map(|s| s.end_soc_pct)
        .fold(100.0_f32, f32::min);

    let sortie = SortiePlan {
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
    };
    (
        sortie,
        local_warnings,
        [s_dist, s_prod, s_head, consumed_wh, s_dur],
    )
}

#[cfg(feature = "simd")]
struct MaterializeAllSortiesOp<'a> {
    tasks: &'a [Task],
    row_wps: &'a [[f64; 3]],
    raw_sorties: &'a [Vec<SortieItem>],
    field_bbox: [f64; 4],
    dock_xyz_m: [f64; 3],
    robot: &'a RobotProfile,
    cfg: &'a PlannerConfig,
}

#[cfg(feature = "simd")]
impl pulp::WithSimd for MaterializeAllSortiesOp<'_> {
    type Output = Vec<(SortiePlan, Vec<PlanWarning>, [f64; 5])>;
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> Self::Output {
        let mut out = Vec::with_capacity(self.raw_sorties.len());
        for (idx, items) in self.raw_sorties.iter().enumerate() {
            out.push(materialize_one_sortie(
                idx,
                items,
                self.tasks,
                self.row_wps,
                self.field_bbox,
                self.dock_xyz_m,
                self.robot,
                self.cfg,
            ));
        }
        out
    }
}

#[cfg(all(feature = "simd", feature = "parallel"))]
struct MaterializeOneSortieOp<'a> {
    sortie_idx: usize,
    items: &'a [SortieItem],
    tasks: &'a [Task],
    row_wps: &'a [[f64; 3]],
    field_bbox: [f64; 4],
    dock_xyz_m: [f64; 3],
    robot: &'a RobotProfile,
    cfg: &'a PlannerConfig,
}

#[cfg(all(feature = "simd", feature = "parallel"))]
impl pulp::WithSimd for MaterializeOneSortieOp<'_> {
    type Output = (SortiePlan, Vec<PlanWarning>, [f64; 5]);
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> Self::Output {
        materialize_one_sortie(
            self.sortie_idx,
            self.items,
            self.tasks,
            self.row_wps,
            self.field_bbox,
            self.dock_xyz_m,
            self.robot,
            self.cfg,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn materialize_mission_plan(
    tasks: &[Task],
    row_wps: &[[f64; 3]],
    raw_sorties: RawSorties,
    field_bbox: [f64; 4],
    dock_xyz_m: [f64; 3],
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    mut warnings: Vec<PlanWarning>,
    parallel: bool,
) -> MissionPlan {
    let per_sortie: Vec<(SortiePlan, Vec<PlanWarning>, [f64; 5])> = if parallel && raw_sorties.len() > 1
    {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            raw_sorties
                .par_iter()
                .enumerate()
                .map(|(idx, items)| {
                    #[cfg(feature = "simd")]
                    {
                        crate::simd::dispatch_simd(MaterializeOneSortieOp {
                            sortie_idx: idx,
                            items,
                            tasks,
                            row_wps,
                            field_bbox,
                            dock_xyz_m,
                            robot,
                            cfg,
                        })
                    }
                    #[cfg(not(feature = "simd"))]
                    {
                        materialize_one_sortie(
                            idx, items, tasks, row_wps, field_bbox, dock_xyz_m, robot, cfg,
                        )
                    }
                })
                .collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            unreachable!()
        }
    } else {
        #[cfg(feature = "simd")]
        {
            crate::simd::dispatch_simd(MaterializeAllSortiesOp {
                tasks,
                row_wps,
                raw_sorties: &raw_sorties,
                field_bbox,
                dock_xyz_m,
                robot,
                cfg,
            })
        }
        #[cfg(not(feature = "simd"))]
        {
            raw_sorties
                .iter()
                .enumerate()
                .map(|(idx, items)| {
                    materialize_one_sortie(
                        idx, items, tasks, row_wps, field_bbox, dock_xyz_m, robot, cfg,
                    )
                })
                .collect()
        }
    };

    let mut sorties = Vec::with_capacity(per_sortie.len());
    let mut total_distance = 0.0_f64;
    let mut total_productive = 0.0_f64;
    let mut total_headland = 0.0_f64;
    let mut total_energy = 0.0_f64;
    let mut total_duration = 0.0_f64;

    for (sortie, local_w, totals) in per_sortie {
        sorties.push(sortie);
        warnings.extend(local_w);
        total_distance += totals[0];
        total_productive += totals[1];
        total_headland += totals[2];
        total_energy += totals[3];
        total_duration += totals[4];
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

/// Handles a single row that exceeded battery capacity by splitting at configured cross-aisles.
/// Remaps raw input waypoint indices through the exact `prepare_waypoints_into` deduplication
/// mapping so consecutive duplicate input vertices never shift an authorized split index.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn split_row_at_cross_aisles(
    row: &RowPolyline,
    wp_start: usize,
    wp_len: usize,
    min_req: f64,
    transit_cache: &mut DockTransitCache,
    checker: HeadlandChecker<'_>,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    usable_wh: f64,
    row_wps: &[[f64; 3]],
    tasks: &mut Vec<Task>,
    warnings: &mut Vec<PlanWarning>,
) -> Result<(), PlanError> {
    let dem = cfg.dem.as_ref();
    let mut raw_to_dedup: Vec<usize> = Vec::with_capacity(row.waypoints.len());
    let mut prev_kept: Option<[f64; 3]> = None;
    let mut cur_dedup = 0usize;
    for &p in &row.waypoints {
        let z = if cfg.sample_z_from_dem {
            if let Some(grid) = dem {
                grid.sample_elevation(p[0], p[1])
            } else {
                p[2]
            }
        } else {
            p[2]
        };
        if let Some(prev) = prev_kept {
            if dist_2d([prev[0], prev[1]], [p[0], p[1]]) <= 1e-9 && fabs(prev[2] - z) <= 1e-9 {
                raw_to_dedup.push(cur_dedup);
                continue;
            }
            cur_dedup += 1;
        }
        prev_kept = Some([p[0], p[1], z]);
        raw_to_dedup.push(cur_dedup);
    }

    let mut split_pairs: Vec<(usize, usize)> = cfg
        .cross_aisles
        .iter()
        .filter(|ca| ca.row_id == row.row_id && ca.waypoint_index < raw_to_dedup.len())
        .filter_map(|ca| {
            let mapped = raw_to_dedup[ca.waypoint_index];
            if mapped > 0 && mapped + 1 < wp_len {
                Some((mapped, ca.waypoint_index))
            } else {
                None
            }
        })
        .collect();
    split_pairs.sort_unstable_by_key(|&(mapped, _)| mapped);
    split_pairs.dedup_by_key(|p| p.0);
    if split_pairs.is_empty() {
        return Err(PlanError::RowExceedsBattery {
            row_id: row.row_id,
            required_wh: min_req as f32,
            usable_wh: usable_wh as f32,
        });
    }
    let mut part_tasks: Vec<Task> = Vec::with_capacity(split_pairs.len() + 1);
    let mut start = 0usize;
    for &(mapped_idx, orig_idx) in &split_pairs {
        warnings.push(PlanWarning::RowSplitAtCrossAisle {
            row_id: row.row_id,
            waypoint_index: orig_idx,
        });
        let task = build_task_from_arena_slice(
            row.row_id,
            1,
            wp_start + start,
            mapped_idx - start + 1,
            row_wps,
            transit_cache,
            checker,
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
        part_tasks.push(task);
        start = mapped_idx;
    }
    let last_task = build_task_from_arena_slice(
        row.row_id,
        1,
        wp_start + start,
        wp_len - start,
        row_wps,
        transit_cache,
        checker,
        robot,
        cfg,
    )?;
    let rf = last_task.dock_to_entry[0].wh + last_task.fwd_wh + last_task.exit_to_dock[0].wh;
    let rr = last_task.dock_to_entry[1].wh + last_task.rev_wh + last_task.exit_to_dock[1].wh;
    let mr = rf.min(rr);
    if mr > usable_wh + 1e-6 {
        return Err(PlanError::RowExceedsBattery {
            row_id: row.row_id,
            required_wh: mr as f32,
            usable_wh: usable_wh as f32,
        });
    }
    part_tasks.push(last_task);

    for pass in 1..=row.passes_required {
        for &pt in &part_tasks {
            let mut t = pt;
            t.pass_index = pass;
            tasks.push(t);
        }
    }
    Ok(())
}

/// Builds tasks for a slice of rows using O(1) vertical corridor prefix lookups and along-leg
/// 8-wide SIMD dock transit integration (`eval_dock_transit_pair`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn build_rows_chunk_into(
    rows: &[RowPolyline],
    transit_cache: &mut DockTransitCache,
    checker: HeadlandChecker<'_>,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    usable_wh: f64,
    row_wps: &mut Vec<[f64; 3]>,
    tasks: &mut Vec<Task>,
    warnings: &mut Vec<PlanWarning>,
) -> Result<(), PlanError> {
    let dem = cfg.dem.as_ref();
    for row in rows {
        let (ws, wl) = prepare_waypoints_into(&row.waypoints, dem, cfg.sample_z_from_dem, row_wps);
        if wl < 2 {
            return Err(PlanError::InvalidRowGeometry {
                row_id: row.row_id,
                reason: String::from("row requires at least 2 distinct waypoints"),
            });
        }
        let slice = &row_wps[ws..ws + wl];
        let (fe, re) =
            evaluate_polyline_both_dirs(slice, robot.nominal_speed_m_s, dem, robot).map_err(
                |(segment_index, hazard)| PlanError::HazardDetected {
                    row_id: Some(row.row_id),
                    segment_index,
                    hazard,
                },
            )?;
        let map_err = |e: PlanError| match e {
            PlanError::DockTransitInfeasible { reason, .. } => PlanError::DockTransitInfeasible {
                row_id: row.row_id,
                reason,
            },
            other => other,
        };
        let end_pts = [slice[0], slice[slice.len() - 1]];
        let mut end_tr = [(
            TransitCost {
                dist: 0.0,
                dur: 0.0,
                wh: 0.0,
                max_long: 0.0,
                max_cross: 0.0,
                max_curv: 0.0,
                corridor_kind: 0,
            },
            TransitCost {
                dist: 0.0,
                dur: 0.0,
                wh: 0.0,
                max_long: 0.0,
                max_cross: 0.0,
                max_curv: 0.0,
                corridor_kind: 0,
            },
        ); 2];
        for end_idx in 0..2 {
            end_tr[end_idx] = transit_cache
                .eval_dock_transit_pair(end_pts[end_idx], checker, robot, cfg)
                .map_err(map_err)?;
        }
        let [(t_dock_fwd, t_rev_dock), (t_dock_rev, t_fwd_dock)] = end_tr;

        let probe = assemble_task(
            row.row_id,
            1,
            ws,
            wl,
            slice,
            fe,
            re,
            t_dock_fwd,
            t_rev_dock,
            t_dock_rev,
            t_fwd_dock,
        );
        let req_fwd = probe.dock_to_entry[0].wh + probe.fwd_wh + probe.exit_to_dock[0].wh;
        let req_rev = probe.dock_to_entry[1].wh + probe.rev_wh + probe.exit_to_dock[1].wh;
        let min_req = req_fwd.min(req_rev);

        if min_req <= usable_wh + 1e-6 {
            tasks.push(probe);
            if row.passes_required == 2 {
                let mut second = probe;
                second.pass_index = 2;
                tasks.push(second);
            }
        } else {
            split_row_at_cross_aisles(
                row,
                ws,
                wl,
                min_req,
                transit_cache,
                checker,
                robot,
                cfg,
                usable_wh,
                row_wps,
                tasks,
                warnings,
            )?;
        }
    }
    Ok(())
}

#[cfg(feature = "simd")]
struct BuildRowsChunkOp<'a> {
    rows: &'a [RowPolyline],
    transit_cache: &'a mut DockTransitCache,
    checker: HeadlandChecker<'a>,
    robot: &'a RobotProfile,
    cfg: &'a PlannerConfig,
    usable_wh: f64,
    row_wps: &'a mut Vec<[f64; 3]>,
    tasks: &'a mut Vec<Task>,
    warnings: &'a mut Vec<PlanWarning>,
}

#[cfg(feature = "simd")]
impl pulp::WithSimd for BuildRowsChunkOp<'_> {
    type Output = Result<(), PlanError>;
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> Result<(), PlanError> {
        build_rows_chunk_into(
            self.rows,
            self.transit_cache,
            self.checker,
            self.robot,
            self.cfg,
            self.usable_wh,
            self.row_wps,
            self.tasks,
            self.warnings,
        )
    }
}

#[inline(always)]
fn select_best_seed_order(
    compact_tasks: &[CompactTask],
    candidates: Vec<Vec<usize>>,
    usable_wh: f64,
    tp: &FastTurnParams,
    prins_scratch: &mut PrinsFastScratch,
) -> (Vec<usize>, f64) {
    let mut best_fast_score = f64::INFINITY;
    let mut best_seed = candidates[0].clone();
    for cand in candidates {
        let sc = evaluate_order_prins_fast(compact_tasks, &cand, usable_wh, tp, prins_scratch);
        if sc < best_fast_score {
            best_fast_score = sc;
            best_seed = cand;
        }
    }
    (best_seed, best_fast_score)
}

#[cfg(feature = "simd")]
struct SelectBestSeedOp<'a> {
    compact_tasks: &'a [CompactTask],
    candidates: Vec<Vec<usize>>,
    usable_wh: f64,
    tp: &'a FastTurnParams,
    prins_scratch: &'a mut PrinsFastScratch,
}

#[cfg(feature = "simd")]
impl pulp::WithSimd for SelectBestSeedOp<'_> {
    type Output = (Vec<usize>, f64);
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> (Vec<usize>, f64) {
        select_best_seed_order(
            self.compact_tasks,
            self.candidates,
            self.usable_wh,
            self.tp,
            self.prins_scratch,
        )
    }
}

#[cfg(all(feature = "simd", feature = "parallel"))]
struct EvalFastOrderOp<'a> {
    compact_tasks: &'a [CompactTask],
    order: &'a [usize],
    usable_wh: f64,
    tp: &'a FastTurnParams,
    prins_scratch: &'a mut PrinsFastScratch,
}

#[cfg(all(feature = "simd", feature = "parallel"))]
impl pulp::WithSimd for EvalFastOrderOp<'_> {
    type Output = f64;
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> f64 {
        evaluate_order_prins_fast(
            self.compact_tasks,
            self.order,
            self.usable_wh,
            self.tp,
            self.prins_scratch,
        )
    }
}

/// Internal execution options (parallelism never changes planner output).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ExecOpts {
    /// Allow multi-core evaluation for large fields (`parallel` feature, `>= 256` rows).
    pub(crate) parallel: bool,
}

impl ExecOpts {
    pub(crate) const AUTO: Self = Self { parallel: true };
}

/// Row count from which `plan_mission` evaluates tasks, seeds, turns, and sorties on multiple cores.
#[cfg(feature = "parallel")]
const PARALLEL_MIN_ROWS: usize = 256;

/// Plans a battery-bounded multi-sortie field coverage mission.
///
/// With the `parallel` feature, fields with `>= 256` rows evaluate tasks, candidate seed orders,
/// headland turns, and sortie materialization on multiple cores; with the `simd` feature, hot
/// kernels use runtime CPU dispatch. Both produce the exact same plan as the single-threaded
/// baseline. For repeated planning calls, reuse a [`PlannerWorkspace`] with [`plan_mission_in`].
pub fn plan_mission(
    rows: &[RowPolyline],
    headland_boundary: &[[f64; 2]],
    dock_xyz_m: [f64; 3],
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Result<MissionPlan, PlanError> {
    let mut ws = PlannerWorkspace::new();
    plan_mission_in(rows, headland_boundary, dock_xyz_m, robot, cfg, &mut ws)
}

/// Plans a battery-bounded multi-sortie field coverage mission reusing internal scratch arenas
/// and caches in `ws` across consecutive calls to minimize allocations.
///
/// Produces bit-identical output to [`plan_mission`] with no state carried over between calls.
pub fn plan_mission_in(
    rows: &[RowPolyline],
    headland_boundary: &[[f64; 2]],
    dock_xyz_m: [f64; 3],
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    ws: &mut PlannerWorkspace,
) -> Result<MissionPlan, PlanError> {
    plan_mission_in_with(
        rows,
        headland_boundary,
        dock_xyz_m,
        robot,
        cfg,
        ws,
        ExecOpts::AUTO,
    )
}

#[inline]
fn exec_parallel(exec: ExecOpts, n_rows: usize) -> bool {
    #[cfg(feature = "parallel")]
    {
        exec.parallel && n_rows >= PARALLEL_MIN_ROWS
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = (exec.parallel, n_rows);
        false
    }
}

#[cfg(test)]
pub(crate) fn plan_mission_with(
    rows: &[RowPolyline],
    headland_boundary: &[[f64; 2]],
    dock_xyz_m: [f64; 3],
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    exec: ExecOpts,
) -> Result<MissionPlan, PlanError> {
    let mut ws = PlannerWorkspace::new();
    plan_mission_in_with(rows, headland_boundary, dock_xyz_m, robot, cfg, &mut ws, exec)
}

pub(crate) fn plan_mission_in_with(
    rows: &[RowPolyline],
    headland_boundary: &[[f64; 2]],
    dock_xyz_m: [f64; 3],
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    ws: &mut PlannerWorkspace,
    exec: ExecOpts,
) -> Result<MissionPlan, PlanError> {
    robot.validate()?;
    validate_config(cfg)?;
    validate_headland_polygon(headland_boundary)?;
    let checker = HeadlandChecker::new(headland_boundary);
    validate_rows(rows, checker, dock_xyz_m, &mut ws.seen_ids)?;

    let field_bbox = compute_field_bbox(rows);
    let usable_wh = robot.usable_battery_wh() as f64;
    let mut warnings: Vec<PlanWarning> = Vec::new();
    ws.row_wps.clear();
    ws.tasks.clear();
    ws.tasks.reserve(rows.len());

    let use_parallel = exec_parallel(exec, rows.len());
    if use_parallel {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            const ROW_CHUNK: usize = 16;
            type ChunkRes = Result<(Vec<Task>, Vec<[f64; 3]>, Vec<PlanWarning>), PlanError>;
            let per_chunk: Vec<ChunkRes> = rows
                .par_chunks(ROW_CHUNK)
                .map_init(
                    || DockTransitCache::new(dock_xyz_m, field_bbox, robot, cfg),
                    |cache, chunk| {
                        let mut t = Vec::with_capacity(chunk.len() * 2);
                        let mut wps = Vec::with_capacity(chunk.len() * 8);
                        let mut w = Vec::new();
                        let res = {
                            #[cfg(feature = "simd")]
                            {
                                crate::simd::dispatch_simd(BuildRowsChunkOp {
                                    rows: chunk,
                                    transit_cache: cache,
                                    checker,
                                    robot,
                                    cfg,
                                    usable_wh,
                                    row_wps: &mut wps,
                                    tasks: &mut t,
                                    warnings: &mut w,
                                })
                            }
                            #[cfg(not(feature = "simd"))]
                            {
                                build_rows_chunk_into(
                                    chunk, cache, checker, robot, cfg, usable_wh, &mut wps,
                                    &mut t, &mut w,
                                )
                            }
                        };
                        res.map(|()| (t, wps, w))
                    },
                )
                .collect();
            for r in per_chunk {
                let (mut t, wps, w) = r?;
                let wp_base = ws.row_wps.len();
                ws.row_wps.extend_from_slice(&wps);
                for task in &mut t {
                    task.wp_start += wp_base;
                }
                ws.tasks.extend(t);
                warnings.extend(w);
            }
        }
    } else {
        ws.transit_cache.reset(dock_xyz_m, field_bbox, robot, cfg);
        #[cfg(feature = "simd")]
        {
            crate::simd::dispatch_simd(BuildRowsChunkOp {
                rows,
                transit_cache: &mut ws.transit_cache,
                checker,
                robot,
                cfg,
                usable_wh,
                row_wps: &mut ws.row_wps,
                tasks: &mut ws.tasks,
                warnings: &mut warnings,
            })?;
        }
        #[cfg(not(feature = "simd"))]
        {
            build_rows_chunk_into(
                rows,
                &mut ws.transit_cache,
                checker,
                robot,
                cfg,
                usable_wh,
                &mut ws.row_wps,
                &mut ws.tasks,
                &mut warnings,
            )?;
        }
    }

    // Emit `HeadlandClearanceClamped` if the dock or ANY task endpoint (including newly created
    // cross-aisle split endpoints) lies closer to the boundary than `cfg.headland_clearance_m`.
    if cfg.headland_clearance_m > 0.0 {
        let mut min_inset = checker
            .signed_distance([dock_xyz_m[0], dock_xyz_m[1]])
            .max(0.0);
        for task in &ws.tasks {
            min_inset = min_inset
                .min(
                    checker
                        .signed_distance([task.fwd_entry.x_m, task.fwd_entry.y_m])
                        .max(0.0),
                )
                .min(
                    checker
                        .signed_distance([task.fwd_exit.x_m, task.fwd_exit.y_m])
                        .max(0.0),
                );
        }
        if min_inset + 1e-6 < cfg.headland_clearance_m as f64 {
            warnings.push(PlanWarning::HeadlandClearanceClamped {
                requested_m: cfg.headland_clearance_m,
                effective_m: min_inset as f32,
            });
        }
    }

    let raw_sorties = match cfg.strategy {
        RoutingStrategy::NaiveSequentialFishtail => solve_naive_sequential_fishtail(
            &ws.tasks,
            checker,
            usable_wh,
            robot,
            cfg,
            &mut ws.turn_scratch_wps,
            &mut ws.turn_scratch_rev,
        )?,
        RoutingStrategy::Optimized => {
            fill_spatial_order(&ws.tasks, &mut ws.spatial);
            let stride = estimate_skip_stride(&ws.tasks, &ws.spatial, robot, &mut ws.spacings);
            let raw_candidates =
                build_candidate_orders(&ws.tasks, &ws.spatial, stride, cfg.max_seed_orders);
            let mut candidates: Vec<Vec<usize>> = Vec::with_capacity(raw_candidates.len());
            for (_, cand) in raw_candidates {
                if !candidates.iter().any(|prev| prev == &cand) {
                    candidates.push(cand);
                }
            }

            ws.compact_tasks.clear();
            ws.compact_tasks
                .extend(ws.tasks.iter().map(CompactTask::from_task));
            let tp = FastTurnParams::new(robot, cfg);

            let (best_seed, best_seed_score) = if use_parallel && candidates.len() > 1 {
                #[cfg(feature = "parallel")]
                {
                    use rayon::prelude::*;
                    ws.prins_scratch.clear_spatial_rank();
                    let compact_ref = &ws.compact_tasks;
                    let scores: Vec<f64> = candidates
                        .par_iter()
                        .map_init(
                            || PrinsFastScratch::with_capacity(compact_ref.len()),
                            |scratch, cand| {
                                #[cfg(feature = "simd")]
                                {
                                    crate::simd::dispatch_simd(EvalFastOrderOp {
                                        compact_tasks: compact_ref,
                                        order: cand,
                                        usable_wh,
                                        tp: &tp,
                                        prins_scratch: scratch,
                                    })
                                }
                                #[cfg(not(feature = "simd"))]
                                {
                                    evaluate_order_prins_fast(
                                        compact_ref,
                                        cand,
                                        usable_wh,
                                        &tp,
                                        scratch,
                                    )
                                }
                            },
                        )
                        .collect();
                    // Deterministic selection: strictly lowest score, breaking ties by lowest
                    // seed index (identical to sequential `if sc < best_fast_score`).
                    let mut best_idx = 0usize;
                    let mut best_sc = f64::INFINITY;
                    for (idx, &sc) in scores.iter().enumerate() {
                        if sc < best_sc {
                            best_sc = sc;
                            best_idx = idx;
                        }
                    }
                    (candidates.swap_remove(best_idx), best_sc)
                }
                #[cfg(not(feature = "parallel"))]
                {
                    unreachable!()
                }
            } else {
                ws.prins_scratch.set_spatial_rank(&ws.spatial);
                #[cfg(feature = "simd")]
                {
                    crate::simd::dispatch_simd(SelectBestSeedOp {
                        compact_tasks: &ws.compact_tasks,
                        candidates,
                        usable_wh,
                        tp: &tp,
                        prins_scratch: &mut ws.prins_scratch,
                    })
                }
                #[cfg(not(feature = "simd"))]
                {
                    select_best_seed_order(
                        &ws.compact_tasks,
                        candidates,
                        usable_wh,
                        &tp,
                        &mut ws.prins_scratch,
                    )
                }
            };

            let refined = {
                #[cfg(feature = "simd")]
                {
                    crate::simd::dispatch_simd(RefineOrderOp {
                        tasks: &ws.compact_tasks,
                        order: best_seed,
                        seed_score: best_seed_score,
                        usable_wh,
                        tp: &tp,
                        cfg,
                        prins_scratch: &mut ws.prins_scratch,
                        memo_key: &mut ws.ls_memo_key,
                        memo_gen: &mut ws.ls_memo_gen,
                        memo_val: &mut ws.ls_memo_val,
                        ls_gen: &mut ws.ls_gen,
                        dirs: &mut ws.ls_dirs,
                        cur_edge: &mut ws.ls_cur_edge,
                        orig_order: &mut ws.ls_orig_order,
                    })
                }
                #[cfg(not(feature = "simd"))]
                {
                    refine_order_local_search(
                        &ws.compact_tasks,
                        best_seed,
                        best_seed_score,
                        usable_wh,
                        &tp,
                        cfg,
                        &mut ws.prins_scratch,
                        &mut ws.ls_memo_key,
                        &mut ws.ls_memo_gen,
                        &mut ws.ls_memo_val,
                        &mut ws.ls_gen,
                        &mut ws.ls_dirs,
                        &mut ws.ls_cur_edge,
                        &mut ws.ls_orig_order,
                    )
                }
            };

            let tasks_ptr = core::mem::take(&mut ws.tasks);
            let sorties_res = solve_exact_prins_split(
                &tasks_ptr,
                &refined,
                checker,
                usable_wh,
                robot,
                cfg,
                use_parallel,
                ws,
            );
            ws.tasks = tasks_ptr;
            sorties_res?
        }
    };

    Ok(materialize_mission_plan(
        &ws.tasks,
        &ws.row_wps,
        raw_sorties,
        field_bbox,
        dock_xyz_m,
        robot,
        cfg,
        warnings,
        use_parallel,
    ))
}

/// Projects a 3D point onto a 3D polyline with precomputed cumulative 2D arc lengths `cum_s`,
/// returning `(closest_arc_s, min_2d_distance_m, abs_dz_m)` at the closest horizontal point.
fn project_point_onto_polyline_3d(
    p: [f64; 3],
    poly: &[[f64; 3]],
    cum_s: &[f64],
) -> (f64, f64, f64) {
    let mut best_d2 = f64::INFINITY;
    let mut best_s = 0.0;
    let mut best_dz = 0.0;
    for (idx, win) in poly.windows(2).enumerate() {
        let ax = win[0][0];
        let ay = win[0][1];
        let az = win[0][2];
        let vx = win[1][0] - ax;
        let vy = win[1][1] - ay;
        let vz = win[1][2] - az;
        let len2 = vx * vx + vy * vy;
        let t = if len2 > 1e-18 {
            (((p[0] - ax) * vx + (p[1] - ay) * vy) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let qx = ax + t * vx;
        let qy = ay + t * vy;
        let qz = az + t * vz;
        let dx = p[0] - qx;
        let dy = p[1] - qy;
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 {
            best_d2 = d2;
            best_s = cum_s[idx] + t * sqrt(len2);
            best_dz = fabs(p[2] - qz);
        }
    }
    (best_s, sqrt(best_d2), best_dz)
}

/// Computes cumulative absolute heading change (`rad`) along a polyline, skipping cusp reversals
/// (`dot < 0`) when `allow_cusps` is true.
fn polyline_total_turn_angle(wps: &[[f64; 3]], allow_cusps: bool) -> f64 {
    let mut total = 0.0;
    let mut prev_h: Option<f64> = None;
    for win in wps.windows(2) {
        let dx = win[1][0] - win[0][0];
        let dy = win[1][1] - win[0][1];
        if dx * dx + dy * dy <= 1e-12 {
            continue;
        }
        let h = atan2(dy, dx);
        if let Some(ph) = prev_h {
            let d = fabs(angle_diff(h, ph));
            if allow_cusps && d > 0.5 * PI + 1e-3 {
                // Reversal cusp: track heading reverses by PI.
                let rev_d = fabs(angle_diff(h, ph + PI));
                total += rev_d;
            } else {
                total += d;
            }
        }
        prev_h = Some(h);
    }
    total
}

/// Independently re-integrates a fishtail K-turn polyline (detecting reverse edges both on
/// reverse-first exits relative to `prev_row_h` and across internal cusps) against `dem` and
/// `robot`, returning `(dist_m, energy_wh, max_long_pct, max_cross_pct)`.
fn reintegrate_fishtail_turn(
    wps: &[[f64; 3]],
    prev_row_h: Option<f64>,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Result<(f64, f64, f64, f64), crate::types::SegmentHazard> {
    let rev_pen = (cfg.reverse_penalty_factor as f64).max(1.0);
    let dem = cfg.dem.as_ref();
    let mut is_rev = false;
    let mut prev_dir: Option<[f64; 2]> = prev_row_h.map(|h| [cos(h), sin(h)]);
    let mut tot_dist = 0.0;
    let mut tot_wh = 0.0;
    let mut rev_dist = 0.0;
    let mut max_long = 0.0_f64;
    let mut max_cross = 0.0_f64;

    for win in wps.windows(2) {
        let p0 = win[0];
        let p1 = win[1];
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let horiz = sqrt(dx * dx + dy * dy);
        if horiz > 1e-9 {
            let dir = [dx / horiz, dy / horiz];
            if let Some(pd) = prev_dir {
                if dir[0] * pd[0] + dir[1] * pd[1] < -0.25 {
                    is_rev = !is_rev;
                }
            }
            prev_dir = Some(dir);
        }
        let speed = if is_rev {
            (robot.headland_speed_m_s as f64 / rev_pen) as f32
        } else {
            robot.headland_speed_m_s
        };
        let cross_pct = if let Some(grid) = dem {
            if horiz > 1e-9 {
                let (gx, gy) = grid.sample_gradient(0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]));
                (100.0 * (gx * (-dy / horiz) + gy * (dx / horiz))) as f32
            } else {
                0.0
            }
        } else {
            0.0
        };
        let se = evaluate_segment_energy(p0, p1, speed, cross_pct, robot)?;
        tot_dist += se.distance_m;
        if is_rev {
            rev_dist += se.distance_m;
        }
        tot_wh += se.energy_wh;
        max_long = max_long.max(fabs(se.long_slope_pct));
        max_cross = max_cross.max(fabs(se.cross_slope_pct));
    }

    let turn_ang = polyline_total_turn_angle(wps, true);
    tot_wh += headland_scrub_energy_wh(turn_ang, max_long.max(max_cross), cfg);
    if rev_dist > 1e-6 {
        tot_wh += (robot.aux_power_w as f64) * 3.0 / 3600.0;
    }
    Ok((tot_dist, tot_wh, max_long, max_cross))
}

/// Independently validates a [`MissionPlan`] against all safety, coverage, kinematic,
/// headland-containment, trajectory continuity, independent energy re-integration, and
/// State-of-Charge reserve invariants.
pub fn validate_mission(
    rows: &[RowPolyline],
    headland_boundary: &[[f64; 2]],
    dock_xyz_m: [f64; 3],
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    plan: &MissionPlan,
) -> ValidationReport {
    let mut violations = Vec::new();

    let mut input_ok = true;
    if let Err(e) = robot.validate() {
        input_ok = false;
        violations.push(ValidationViolation {
            code: String::from("INVALID_ROBOT"),
            sortie_index: None,
            segment_index: None,
            row_id: None,
            message: format!("{e}"),
        });
    }
    if let Err(e) = validate_config(cfg) {
        input_ok = false;
        violations.push(ValidationViolation {
            code: String::from("INVALID_CONFIG"),
            sortie_index: None,
            segment_index: None,
            row_id: None,
            message: format!("{e}"),
        });
    }
    let mut headland_ok = true;
    if let Err(e) = validate_headland_polygon(headland_boundary) {
        input_ok = false;
        headland_ok = false;
        violations.push(ValidationViolation {
            code: String::from("INVALID_HEADLAND"),
            sortie_index: None,
            segment_index: None,
            row_id: None,
            message: format!("{e}"),
        });
    }
    if headland_ok {
        let row_checker = HeadlandChecker::new(headland_boundary);
        let mut seen_ids = Vec::with_capacity(rows.len());
        if let Err(e) = validate_rows(rows, row_checker, dock_xyz_m, &mut seen_ids) {
            input_ok = false;
            let (code, row_id) = match &e {
                PlanError::EmptyField => ("EMPTY_FIELD", None),
                PlanError::DuplicateRowId { row_id } => ("DUPLICATE_ROW_ID", Some(*row_id)),
                PlanError::InvalidRowGeometry { row_id, .. } => ("INVALID_ROW", Some(*row_id)),
                PlanError::InvalidHeadlandBoundary(_) => ("INVALID_DOCK", None),
                _ => ("INVALID_INPUT", None),
            };
            violations.push(ValidationViolation {
                code: String::from(code),
                sortie_index: None,
                segment_index: None,
                row_id,
                message: format!("{e}"),
            });
        }
    }
    if !input_ok {
        return ValidationReport {
            is_valid: false,
            violations,
        };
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

    // Precompute canonical reference row polylines + cumulative 2D arc lengths for exact
    // per-(row_id, pass_index) interval coverage and geometric correspondence verification.
    struct RefRow {
        row_id: u32,
        passes_required: u8,
        has_cross_aisle: bool,
        wps: Vec<[f64; 3]>,
        cum_s: Vec<f64>,
        total_horiz_len: f64,
        pass_intervals: [Vec<(f64, f64)>; 2],
    }

    let dem = cfg.dem.as_ref();
    let mut ref_rows: Vec<RefRow> = Vec::with_capacity(rows.len());
    for row in rows {
        let mut wps = Vec::with_capacity(row.waypoints.len());
        prepare_waypoints_into(&row.waypoints, dem, cfg.sample_z_from_dem, &mut wps);
        let mut cum_s = Vec::with_capacity(wps.len());
        let mut s_acc = 0.0;
        cum_s.push(0.0);
        for w in wps.windows(2) {
            s_acc += dist_2d([w[0][0], w[0][1]], [w[1][0], w[1][1]]);
            cum_s.push(s_acc);
        }
        let has_cross_aisle = cfg.cross_aisles.iter().any(|ca| ca.row_id == row.row_id);
        ref_rows.push(RefRow {
            row_id: row.row_id,
            passes_required: row.passes_required,
            has_cross_aisle,
            wps,
            cum_s,
            total_horiz_len: s_acc,
            pass_intervals: [Vec::new(), Vec::new()],
        });
    }
    ref_rows.sort_unstable_by_key(|r| r.row_id);

    let r_min = robot.min_turn_radius_m as f64;
    let max_curv_limit = if r_min > 1e-9 {
        1.0 / r_min + 1e-5
    } else {
        f64::INFINITY
    };

    let checker = HeadlandChecker::new(headland_boundary);
    let req_clear_cfg = (cfg.headland_clearance_m as f64).max(0.0);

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

        let mut re_sortie_wh = 0.0_f64;

        for (seg_idx, seg) in sortie.segments.iter().enumerate() {
            if seg.waypoints.len() < 2 {
                violations.push(ValidationViolation {
                    code: String::from("DEGENERATE_SEGMENT"),
                    sortie_index: Some(sortie.sortie_index),
                    segment_index: Some(seg_idx),
                    row_id: seg.row_id,
                    message: String::from("segment has fewer than 2 waypoints"),
                });
                continue;
            }

            // Consecutive segment spatial continuity check.
            if seg_idx > 0 {
                if let Some(prev_end) = sortie.segments[seg_idx - 1].waypoints.last() {
                    let cur_start = seg.waypoints[0];
                    let gap_xy = dist_2d([prev_end[0], prev_end[1]], [cur_start[0], cur_start[1]]);
                    let gap_z = fabs(prev_end[2] - cur_start[2]);
                    if gap_xy > 0.05 || gap_z > 0.05 {
                        violations.push(ValidationViolation {
                            code: String::from("SEGMENT_DISCONTINUITY"),
                            sortie_index: Some(sortie.sortie_index),
                            segment_index: Some(seg_idx),
                            row_id: seg.row_id,
                            message: format!(
                                "gap to previous segment xy={gap_xy:.3} m z={gap_z:.3} m exceeds 0.05 m"
                            ),
                        });
                    }
                }
            }

            // Stored slope check (in addition to independent re-integration below).
            if !seg.max_long_slope_pct.is_finite()
                || !seg.max_cross_slope_pct.is_finite()
                || seg.max_long_slope_pct > robot.max_long_slope_pct + 1e-3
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

            // Honest clearance threshold for headland maneuvers / transits.
            let p_first = seg.waypoints[0];
            let p_last = seg.waypoints[seg.waypoints.len() - 1];
            let d_first = checker.signed_distance([p_first[0], p_first[1]]).max(0.0);
            let d_last = checker.signed_distance([p_last[0], p_last[1]]).max(0.0);
            let eff_clear = req_clear_cfg.min(d_first.min(d_last));

            match seg.kind {
                SegmentKind::RowScan => {
                    if !checker.polyline_inside(&seg.waypoints, 0.0) {
                        violations.push(ValidationViolation {
                            code: String::from("ROW_BOUNDARY_EXIT"),
                            sortie_index: Some(sortie.sortie_index),
                            segment_index: Some(seg_idx),
                            row_id: seg.row_id,
                            message: String::from("row scan exits headland boundary polygon"),
                        });
                    }
                    match evaluate_polyline_both_dirs(
                        &seg.waypoints,
                        robot.nominal_speed_m_s,
                        dem,
                        robot,
                    ) {
                        Ok((ev, _)) => {
                            re_sortie_wh += ev.wh;
                            if !ev.dist.is_finite()
                                || !seg.distance_m.is_finite()
                                || fabs(ev.dist - seg.distance_m as f64) > 0.05 * ev.dist.max(1.0)
                            {
                                violations.push(ValidationViolation {
                                    code: String::from("DISTANCE_MISMATCH"),
                                    sortie_index: Some(sortie.sortie_index),
                                    segment_index: Some(seg_idx),
                                    row_id: seg.row_id,
                                    message: format!(
                                        "stored distance {:.2} m disagrees with geometry {:.2} m",
                                        seg.distance_m, ev.dist
                                    ),
                                });
                            }
                            if !ev.wh.is_finite()
                                || !seg.energy_wh.is_finite()
                                || fabs(ev.wh - seg.energy_wh as f64) > 0.05 * ev.wh.max(0.5)
                            {
                                violations.push(ValidationViolation {
                                    code: String::from("ENERGY_MISMATCH"),
                                    sortie_index: Some(sortie.sortie_index),
                                    segment_index: Some(seg_idx),
                                    row_id: seg.row_id,
                                    message: format!(
                                        "stored row energy {:.3} Wh disagrees with re-integrated {:.3} Wh",
                                        seg.energy_wh, ev.wh
                                    ),
                                });
                            }
                        }
                        Err((_, hazard)) => {
                            violations.push(ValidationViolation {
                                code: String::from("SLOPE_EXCEEDED"),
                                sortie_index: Some(sortie.sortie_index),
                                segment_index: Some(seg_idx),
                                row_id: seg.row_id,
                                message: format!("independent row slope check failed: {hazard:?}"),
                            });
                        }
                    }

                    // Verify geometric correspondence and record covered [s_lo, s_hi] interval.
                    match (seg.row_id, seg.pass_index) {
                        (Some(rid), Some(pass_idx)) => {
                            if let Ok(pos) = ref_rows.binary_search_by_key(&rid, |r| r.row_id) {
                                let rr = &mut ref_rows[pos];
                                if pass_idx < 1 || pass_idx > rr.passes_required {
                                    violations.push(ValidationViolation {
                                        code: String::from("INVALID_PASS_INDEX"),
                                        sortie_index: Some(sortie.sortie_index),
                                        segment_index: Some(seg_idx),
                                        row_id: Some(rid),
                                        message: format!(
                                            "pass_index {pass_idx} outside 1..={}",
                                            rr.passes_required
                                        ),
                                    });
                                } else if rr.wps.len() >= 2 {
                                    let mut max_dev_xy = 0.0_f64;
                                    let mut max_dev_z = 0.0_f64;
                                    let mut s_first = 0.0;
                                    let mut s_last = 0.0;
                                    for (k, &wp) in seg.waypoints.iter().enumerate() {
                                        let (s_proj, d_xy, d_z) = project_point_onto_polyline_3d(
                                            wp,
                                            &rr.wps,
                                            &rr.cum_s,
                                        );
                                        if d_xy > max_dev_xy {
                                            max_dev_xy = d_xy;
                                        }
                                        if d_z > max_dev_z {
                                            max_dev_z = d_z;
                                        }
                                        if k == 0 {
                                            s_first = s_proj;
                                        }
                                        if k + 1 == seg.waypoints.len() {
                                            s_last = s_proj;
                                        }
                                    }
                                    let mut seg_cum_s = Vec::with_capacity(seg.waypoints.len());
                                    let mut seg_horiz_len = 0.0_f64;
                                    seg_cum_s.push(0.0);
                                    for win in seg.waypoints.windows(2) {
                                        seg_horiz_len +=
                                            dist_2d([win[0][0], win[0][1]], [win[1][0], win[1][1]]);
                                        seg_cum_s.push(seg_horiz_len);
                                        let mid = [
                                            0.5 * (win[0][0] + win[1][0]),
                                            0.5 * (win[0][1] + win[1][1]),
                                            0.5 * (win[0][2] + win[1][2]),
                                        ];
                                        let (_, d_xy, d_z) = project_point_onto_polyline_3d(
                                            mid,
                                            &rr.wps,
                                            &rr.cum_s,
                                        );
                                        if d_xy > max_dev_xy {
                                            max_dev_xy = d_xy;
                                        }
                                        if d_z > max_dev_z {
                                            max_dev_z = d_z;
                                        }
                                    }
                                    let (s_lo, s_hi) = if s_first <= s_last {
                                        (s_first, s_last)
                                    } else {
                                        (s_last, s_first)
                                    };
                                    // Project interior reference vertices inside `(s_lo, s_hi)`
                                    // back onto the scanned polyline so flat or straight-line
                                    // scans cannot skip interior reference hills or bends.
                                    for (ref_idx, &ref_wp) in rr.wps.iter().enumerate() {
                                        let s_ref = rr.cum_s[ref_idx];
                                        if s_ref > s_lo + 1e-6 && s_ref < s_hi - 1e-6 {
                                            let (_, d_xy, d_z) = project_point_onto_polyline_3d(
                                                ref_wp,
                                                &seg.waypoints,
                                                &seg_cum_s,
                                            );
                                            if d_xy > max_dev_xy {
                                                max_dev_xy = d_xy;
                                            }
                                            if d_z > max_dev_z {
                                                max_dev_z = d_z;
                                            }
                                        }
                                    }
                                    let span_s = s_hi - s_lo;
                                    let len_err = fabs(seg_horiz_len - span_s);
                                    if max_dev_xy > 0.05
                                        || max_dev_z > 0.05
                                        || len_err > 0.05 * span_s.max(1.0)
                                    {
                                        violations.push(ValidationViolation {
                                            code: String::from("ROW_GEOMETRY_MISMATCH"),
                                            sortie_index: Some(sortie.sortie_index),
                                            segment_index: Some(seg_idx),
                                            row_id: Some(rid),
                                            message: format!(
                                                "row scan deviates from reference row (xy={max_dev_xy:.3} m, z={max_dev_z:.3} m, len_err={len_err:.3} m)"
                                            ),
                                        });
                                    }
                                    if (pass_idx as usize) <= rr.pass_intervals.len() {
                                        rr.pass_intervals[(pass_idx - 1) as usize]
                                            .push((s_lo, s_hi));
                                    }
                                }
                            } else {
                                violations.push(ValidationViolation {
                                    code: String::from("UNKNOWN_ROW_ID"),
                                    sortie_index: Some(sortie.sortie_index),
                                    segment_index: Some(seg_idx),
                                    row_id: Some(rid),
                                    message: format!("row_id {rid} does not exist in input rows"),
                                });
                            }
                        }
                        _ => {
                            violations.push(ValidationViolation {
                                code: String::from("MISSING_ROW_METADATA"),
                                sortie_index: Some(sortie.sortie_index),
                                segment_index: Some(seg_idx),
                                row_id: seg.row_id,
                                message: String::from("RowScan segment missing row_id or pass_index"),
                            });
                        }
                    }
                }
                SegmentKind::TransitFromDock | SegmentKind::TransitToDock => {
                    if !checker.polyline_inside(&seg.waypoints, eff_clear) {
                        violations.push(ValidationViolation {
                            code: String::from("HEADLAND_BOUNDARY_EXIT"),
                            sortie_index: Some(sortie.sortie_index),
                            segment_index: Some(seg_idx),
                            row_id: seg.row_id,
                            message: String::from(
                                "dock transit violates headland clearance boundary",
                            ),
                        });
                    }
                    if r_min > 1e-9 {
                        let curv = max_polyline_curvature(&seg.waypoints, false);
                        if curv > max_curv_limit {
                            violations.push(ValidationViolation {
                                code: String::from("CURVATURE_EXCEEDED"),
                                sortie_index: Some(sortie.sortie_index),
                                segment_index: Some(seg_idx),
                                row_id: seg.row_id,
                                message: format!(
                                    "dock transit curvature {:.5} 1/m exceeds 1/R_min {:.5} 1/m",
                                    curv, max_curv_limit
                                ),
                            });
                        }
                    } else if dem.is_some() {
                        // Skid-steer sharp corridor corner pivot cross-slope check.
                        let mut prev_h: Option<f64> = None;
                        for win in seg.waypoints.windows(2) {
                            if dist_2d([win[0][0], win[0][1]], [win[1][0], win[1][1]]) <= 1e-6 {
                                continue;
                            }
                            let cur_h = heading_2d([win[0][0], win[0][1]], [win[1][0], win[1][1]]);
                            if let Some(ph) = prev_h {
                                if fabs(angle_diff(cur_h, ph)) > 1e-3 {
                                    let piv = skid_steer_pivot_max_cross_slope(
                                        [win[0][0], win[0][1]],
                                        ph,
                                        cur_h,
                                        dem,
                                    );
                                    if piv > (robot.max_cross_slope_pct as f64) + 1e-2 {
                                        violations.push(ValidationViolation {
                                            code: String::from("SLOPE_EXCEEDED"),
                                            sortie_index: Some(sortie.sortie_index),
                                            segment_index: Some(seg_idx),
                                            row_id: seg.row_id,
                                            message: format!(
                                                "skid-steer transit corner pivot cross-slope {:.2}% exceeds limit {:.2}%",
                                                piv, robot.max_cross_slope_pct
                                            ),
                                        });
                                    }
                                }
                            }
                            prev_h = Some(cur_h);
                        }
                    }
                    match evaluate_polyline_both_dirs(
                        &seg.waypoints,
                        robot.headland_speed_m_s,
                        dem,
                        robot,
                    ) {
                        Ok((ev, _)) => {
                            let bend_ang = polyline_total_turn_angle(&seg.waypoints, false);
                            let scrub = headland_scrub_energy_wh(
                                bend_ang,
                                ev.max_long.max(ev.max_cross),
                                cfg,
                            );
                            let re_wh = ev.wh + scrub;
                            re_sortie_wh += re_wh;
                            if !ev.dist.is_finite()
                                || !seg.distance_m.is_finite()
                                || fabs(ev.dist - seg.distance_m as f64) > 0.05 * ev.dist.max(1.0)
                            {
                                violations.push(ValidationViolation {
                                    code: String::from("DISTANCE_MISMATCH"),
                                    sortie_index: Some(sortie.sortie_index),
                                    segment_index: Some(seg_idx),
                                    row_id: seg.row_id,
                                    message: format!(
                                        "stored transit distance {:.2} m disagrees with geometry {:.2} m",
                                        seg.distance_m, ev.dist
                                    ),
                                });
                            }
                            if !re_wh.is_finite()
                                || !seg.energy_wh.is_finite()
                                || fabs(re_wh - seg.energy_wh as f64) > 0.08 * re_wh.max(0.5)
                            {
                                violations.push(ValidationViolation {
                                    code: String::from("ENERGY_MISMATCH"),
                                    sortie_index: Some(sortie.sortie_index),
                                    segment_index: Some(seg_idx),
                                    row_id: seg.row_id,
                                    message: format!(
                                        "stored transit energy {:.3} Wh disagrees with re-integrated {:.3} Wh",
                                        seg.energy_wh, re_wh
                                    ),
                                });
                            }
                        }
                        Err((_, hazard)) => {
                            violations.push(ValidationViolation {
                                code: String::from("SLOPE_EXCEEDED"),
                                sortie_index: Some(sortie.sortie_index),
                                segment_index: Some(seg_idx),
                                row_id: seg.row_id,
                                message: format!("independent transit slope check failed: {hazard:?}"),
                            });
                        }
                    }
                }
                SegmentKind::HeadlandTurn => {
                    if !checker.polyline_inside(&seg.waypoints, eff_clear) {
                        violations.push(ValidationViolation {
                            code: String::from("HEADLAND_BOUNDARY_EXIT"),
                            sortie_index: Some(sortie.sortie_index),
                            segment_index: Some(seg_idx),
                            row_id: seg.row_id,
                            message: String::from(
                                "headland turn violates headland clearance boundary",
                            ),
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
                    let prev_row_h = if seg_idx > 0
                        && sortie.segments[seg_idx - 1].kind == SegmentKind::RowScan
                    {
                        let pw = &sortie.segments[seg_idx - 1].waypoints;
                        if pw.len() >= 2 {
                            Some(heading_2d(
                                [pw[pw.len() - 2][0], pw[pw.len() - 2][1]],
                                [pw[pw.len() - 1][0], pw[pw.len() - 1][1]],
                            ))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let next_row_h = if seg_idx + 1 < sortie.segments.len()
                        && sortie.segments[seg_idx + 1].kind == SegmentKind::RowScan
                    {
                        let nw = &sortie.segments[seg_idx + 1].waypoints;
                        if nw.len() >= 2 {
                            Some(heading_2d([nw[0][0], nw[0][1]], [nw[1][0], nw[1][1]]))
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    if r_min > 1e-9 {
                        if let Some(h_row) = prev_row_h {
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
                        if let Some(h_row) = next_row_h {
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

                    // Independent turn slope & energy re-integration.
                    if seg.turn_kind == TurnKind::FishtailKTurn {
                        match reintegrate_fishtail_turn(&seg.waypoints, prev_row_h, robot, cfg) {
                            Ok((re_dist, re_wh, _, _)) => {
                                re_sortie_wh += re_wh;
                                if !re_dist.is_finite()
                                    || !seg.distance_m.is_finite()
                                    || fabs(re_dist - seg.distance_m as f64)
                                        > 0.05 * re_dist.max(1.0)
                                {
                                    violations.push(ValidationViolation {
                                        code: String::from("DISTANCE_MISMATCH"),
                                        sortie_index: Some(sortie.sortie_index),
                                        segment_index: Some(seg_idx),
                                        row_id: seg.row_id,
                                        message: format!(
                                            "stored fishtail distance {:.2} m disagrees with geometry {:.2} m",
                                            seg.distance_m, re_dist
                                        ),
                                    });
                                }
                                if !re_wh.is_finite()
                                    || !seg.energy_wh.is_finite()
                                    || fabs(re_wh - seg.energy_wh as f64) > 0.10 * re_wh.max(0.5)
                                {
                                    violations.push(ValidationViolation {
                                        code: String::from("ENERGY_MISMATCH"),
                                        sortie_index: Some(sortie.sortie_index),
                                        segment_index: Some(seg_idx),
                                        row_id: seg.row_id,
                                        message: format!(
                                            "stored fishtail energy {:.3} Wh disagrees with re-integrated {:.3} Wh",
                                            seg.energy_wh, re_wh
                                        ),
                                    });
                                }
                            }
                            Err(hazard) => {
                                violations.push(ValidationViolation {
                                    code: String::from("SLOPE_EXCEEDED"),
                                    sortie_index: Some(sortie.sortie_index),
                                    segment_index: Some(seg_idx),
                                    row_id: seg.row_id,
                                    message: format!(
                                        "independent fishtail slope check failed: {hazard:?}"
                                    ),
                                });
                            }
                        }
                    } else {
                        match evaluate_polyline_both_dirs(
                            &seg.waypoints,
                            robot.headland_speed_m_s,
                            dem,
                            robot,
                        ) {
                            Ok((ev, _)) => {
                                let mut max_c = ev.max_cross;
                                let mut extra_wh = 0.0;
                                if seg.turn_kind == TurnKind::SkidSteer {
                                    let seg_h = heading_2d(
                                        [p_first[0], p_first[1]],
                                        [p_last[0], p_last[1]],
                                    );
                                    let mut spin_ang = 0.0;
                                    if dist_2d([p_first[0], p_first[1]], [p_last[0], p_last[1]])
                                        > 1e-6
                                    {
                                        if let Some(h0) = prev_row_h {
                                            spin_ang += fabs(angle_diff(seg_h, h0));
                                            max_c = max_c.max(skid_steer_pivot_max_cross_slope(
                                                [p_first[0], p_first[1]],
                                                h0,
                                                seg_h,
                                                dem,
                                            ));
                                        }
                                        if let Some(h1) = next_row_h {
                                            spin_ang += fabs(angle_diff(h1, seg_h));
                                            max_c = max_c.max(skid_steer_pivot_max_cross_slope(
                                                [p_last[0], p_last[1]],
                                                seg_h,
                                                h1,
                                                dem,
                                            ));
                                        }
                                    } else if let (Some(h0), Some(h1)) = (prev_row_h, next_row_h) {
                                        spin_ang = fabs(angle_diff(h1, h0));
                                        max_c = max_c.max(skid_steer_pivot_max_cross_slope(
                                            [p_first[0], p_first[1]],
                                            h0,
                                            h1,
                                            dem,
                                        ));
                                    }
                                    if max_c > (robot.max_cross_slope_pct as f64) + 1e-2 {
                                        violations.push(ValidationViolation {
                                            code: String::from("SLOPE_EXCEEDED"),
                                            sortie_index: Some(sortie.sortie_index),
                                            segment_index: Some(seg_idx),
                                            row_id: seg.row_id,
                                            message: format!(
                                                "skid-steer pivot cross-slope {:.2}% exceeds limit {:.2}%",
                                                max_c, robot.max_cross_slope_pct
                                            ),
                                        });
                                    }
                                    extra_wh += headland_scrub_energy_wh(
                                        spin_ang,
                                        ev.max_long.max(max_c),
                                        cfg,
                                    ) + (robot.aux_power_w as f64) * (spin_ang / 0.8) / 3600.0;
                                } else {
                                    let turn_ang = polyline_total_turn_angle(&seg.waypoints, false);
                                    extra_wh += headland_scrub_energy_wh(
                                        turn_ang,
                                        ev.max_long.max(max_c),
                                        cfg,
                                    );
                                }
                                let re_wh = ev.wh + extra_wh;
                                re_sortie_wh += re_wh;
                                if !ev.dist.is_finite()
                                    || !seg.distance_m.is_finite()
                                    || fabs(ev.dist - seg.distance_m as f64)
                                        > 0.05 * ev.dist.max(1.0)
                                {
                                    violations.push(ValidationViolation {
                                        code: String::from("DISTANCE_MISMATCH"),
                                        sortie_index: Some(sortie.sortie_index),
                                        segment_index: Some(seg_idx),
                                        row_id: seg.row_id,
                                        message: format!(
                                            "stored turn distance {:.2} m disagrees with geometry {:.2} m",
                                            seg.distance_m, ev.dist
                                        ),
                                    });
                                }
                                if !re_wh.is_finite()
                                    || !seg.energy_wh.is_finite()
                                    || fabs(re_wh - seg.energy_wh as f64) > 0.10 * re_wh.max(0.5)
                                {
                                    violations.push(ValidationViolation {
                                        code: String::from("ENERGY_MISMATCH"),
                                        sortie_index: Some(sortie.sortie_index),
                                        segment_index: Some(seg_idx),
                                        row_id: seg.row_id,
                                        message: format!(
                                            "stored turn energy {:.3} Wh disagrees with re-integrated {:.3} Wh",
                                            seg.energy_wh, re_wh
                                        ),
                                    });
                                }
                            }
                            Err((_, hazard)) => {
                                violations.push(ValidationViolation {
                                    code: String::from("SLOPE_EXCEEDED"),
                                    sortie_index: Some(sortie.sortie_index),
                                    segment_index: Some(seg_idx),
                                    row_id: seg.row_id,
                                    message: format!(
                                        "independent turn slope check failed: {hazard:?}"
                                    ),
                                });
                            }
                        }
                    }
                }
            }
        }

        // Independent sortie energy & battery SoC reserve invariant checks.
        if !re_sortie_wh.is_finite()
            || !sortie.estimated_energy_wh.is_finite()
            || fabs(re_sortie_wh - sortie.estimated_energy_wh as f64)
                > 0.06 * re_sortie_wh.max(1.0)
        {
            violations.push(ValidationViolation {
                code: String::from("ENERGY_MISMATCH"),
                sortie_index: Some(sortie.sortie_index),
                segment_index: None,
                row_id: None,
                message: format!(
                    "sortie estimated_energy_wh {:.2} Wh disagrees with re-integrated {:.2} Wh",
                    sortie.estimated_energy_wh, re_sortie_wh
                ),
            });
        }
        let recomputed_soc = soc_pct_after_energy(re_sortie_wh, robot);
        if !sortie.min_soc_pct.is_finite() || sortie.min_soc_pct + 1e-3 < robot.reserve_soc_pct {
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
        if !recomputed_soc.is_finite() || recomputed_soc + 1e-2 < robot.reserve_soc_pct {
            violations.push(ValidationViolation {
                code: String::from("ENERGY_BUDGET_EXCEEDED"),
                sortie_index: Some(sortie.sortie_index),
                segment_index: None,
                row_id: None,
                message: format!(
                    "re-integrated sortie energy {:.2} Wh yields SoC {:.2}% < reserve {:.2}%",
                    re_sortie_wh, recomputed_soc, robot.reserve_soc_pct
                ),
            });
        }
        if !sortie.min_soc_pct.is_finite()
            || !recomputed_soc.is_finite()
            || sortie.min_soc_pct > recomputed_soc + 1.0
        {
            violations.push(ValidationViolation {
                code: String::from("SOC_MISMATCH"),
                sortie_index: Some(sortie.sortie_index),
                segment_index: None,
                row_id: None,
                message: format!(
                    "stored min_soc_pct {:.2}% exceeds re-integrated end SoC {:.2}%",
                    sortie.min_soc_pct, recomputed_soc
                ),
            });
        }
    }

    // Verify 100% row coverage, exact pass count, and exact interval partition per (row_id, pass).
    for rr in &mut ref_rows {
        let len = rr.total_horiz_len;
        let tol = (0.02 * len).clamp(0.05, 0.5);
        for pass_i in 0..(rr.passes_required as usize) {
            let ivs = &mut rr.pass_intervals[pass_i];
            if ivs.is_empty() {
                violations.push(ValidationViolation {
                    code: String::from("COVERAGE_PASS_COUNT"),
                    sortie_index: None,
                    segment_index: None,
                    row_id: Some(rr.row_id),
                    message: format!("row {} pass {} is uncovered", rr.row_id, pass_i + 1),
                });
                continue;
            }
            if !rr.has_cross_aisle && ivs.len() != 1 {
                violations.push(ValidationViolation {
                    code: String::from("COVERAGE_PASS_COUNT"),
                    sortie_index: None,
                    segment_index: None,
                    row_id: Some(rr.row_id),
                    message: format!(
                        "row {} pass {} covered in {} segments without cross-aisles",
                        rr.row_id,
                        pass_i + 1,
                        ivs.len()
                    ),
                });
                continue;
            }
            ivs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
            let mut cursor = 0.0;
            let mut bad = false;
            for &(lo, hi) in ivs.iter() {
                if lo > cursor + tol {
                    violations.push(ValidationViolation {
                        code: String::from("COVERAGE_GAP"),
                        sortie_index: None,
                        segment_index: None,
                        row_id: Some(rr.row_id),
                        message: format!(
                            "row {} pass {} has uncovered gap [{cursor:.2}, {lo:.2}] m",
                            rr.row_id,
                            pass_i + 1
                        ),
                    });
                    bad = true;
                    break;
                }
                if lo < cursor - tol {
                    violations.push(ValidationViolation {
                        code: String::from("COVERAGE_OVERLAP"),
                        sortie_index: None,
                        segment_index: None,
                        row_id: Some(rr.row_id),
                        message: format!(
                            "row {} pass {} has overlapping coverage at {lo:.2} m (cursor {cursor:.2} m)",
                            rr.row_id,
                            pass_i + 1
                        ),
                    });
                    bad = true;
                    break;
                }
                cursor = cursor.max(hi);
            }
            if !bad && cursor + tol < len {
                violations.push(ValidationViolation {
                    code: String::from("COVERAGE_LENGTH_MISMATCH"),
                    sortie_index: None,
                    segment_index: None,
                    row_id: Some(rr.row_id),
                    message: format!(
                        "row {} pass {} covered to {:.2} m, expected {:.2} m",
                        rr.row_id,
                        pass_i + 1,
                        cursor,
                        len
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
