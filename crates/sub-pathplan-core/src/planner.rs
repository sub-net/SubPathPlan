use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use crate::energy::{evaluate_polyline_both_dirs, soc_pct_after_energy};
use crate::geometry::{
    angle_diff, dist_2d, heading_2d, max_polyline_curvature, validate_headland_polygon,
    HeadlandChecker,
};
use crate::headland::{
    materialize_headland_transit, materialize_headland_turn_from_spec, plan_headland_turn_checked,
    plan_headland_turn_spec_checked, DockTransitCache, TransitCost, TurnEval, TurnSpec,
};
use crate::math::{atan2, ceil, cos, fabs, hypot, sin, sqrt};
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
#[derive(Clone, Copy)]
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
        let last = t.fwd_waypoints.len() - 1;
        let z0 = t.fwd_waypoints[0][2];
        let z1 = t.fwd_waypoints[last][2];
        Self {
            entry_xy: [
                [t.fwd_entry.x_m, t.fwd_entry.y_m],
                [t.rev_entry.x_m, t.rev_entry.y_m],
            ],
            exit_xy: [
                [t.fwd_exit.x_m, t.fwd_exit.y_m],
                [t.rev_exit.x_m, t.rev_exit.y_m],
            ],
            entry_z: [z0, z1],
            exit_z: [z1, z0],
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
        match dir {
            RowDirection::Forward => self.fwd_waypoints[0][2],
            RowDirection::Reverse => self.fwd_waypoints[self.fwd_waypoints.len() - 1][2],
        }
    }

    #[inline]
    fn exit_z(&self, dir: RowDirection) -> f64 {
        match dir {
            RowDirection::Forward => self.fwd_waypoints[self.fwd_waypoints.len() - 1][2],
            RowDirection::Reverse => self.fwd_waypoints[0][2],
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
    if cfg.arc_sample_step_m <= 0.0 {
        return Err(PlanError::InvalidInput(String::from(
            "arc_sample_step_m must be positive",
        )));
    }
    if !(0.0..=1.0).contains(&cfg.turn_arc_max_step_rad) {
        return Err(PlanError::InvalidInput(String::from(
            "turn_arc_max_step_rad must be in 0..=1 rad (0 = default)",
        )));
    }
    if !(0.0..=50.0).contains(&cfg.transit_sample_step_m) {
        return Err(PlanError::InvalidInput(String::from(
            "transit_sample_step_m must be in 0..=50 m (0 = default)",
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
    let mut seen_ids: Vec<u32> = Vec::with_capacity(rows.len());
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
        let first = row.waypoints[0];
        let last = row.waypoints[row.waypoints.len() - 1];
        if checker.signed_distance([first[0], first[1]]) < -1e-6
            || checker.signed_distance([last[0], last[1]]) < -1e-6
        {
            return Err(PlanError::InvalidRowGeometry {
                row_id: row.row_id,
                reason: String::from("row endpoints must lie inside headland boundary"),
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
#[inline(always)]
fn build_task_from_waypoints(
    row_id: u32,
    pass_index: u8,
    fwd_waypoints: Vec<[f64; 3]>,
    transit_cache: &mut DockTransitCache,
    checker: HeadlandChecker<'_>,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Result<Task, PlanError> {
    if fwd_waypoints.len() < 2 {
        return Err(PlanError::InvalidRowGeometry {
            row_id,
            reason: String::from("row requires at least 2 distinct waypoints"),
        });
    }

    let (fwd_ev, rev_ev) = evaluate_polyline_both_dirs(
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

    // Each row endpoint shares geometry for `(dock -> endpoint)` and `(endpoint -> dock)`:
    // endpoint 0 = (fwd_entry == rev_exit), endpoint n-1 = (rev_entry == fwd_exit).
    let (t_dock_fwd, t_rev_dock) = transit_cache
        .eval_dock_transit_pair(fwd_waypoints[0], checker, robot, cfg)
        .map_err(map_transit_err)?;
    let (t_dock_rev, t_fwd_dock) = transit_cache
        .eval_dock_transit_pair(fwd_waypoints[n - 1], checker, robot, cfg)
        .map_err(map_transit_err)?;

    let entry_dir = [
        [cos(fwd_entry.heading_rad), sin(fwd_entry.heading_rad)],
        [cos(rev_entry.heading_rad), sin(rev_entry.heading_rad)],
    ];
    let exit_dir = [
        [cos(fwd_exit.heading_rad), sin(fwd_exit.heading_rad)],
        [cos(rev_exit.heading_rad), sin(rev_exit.heading_rad)],
    ];

    Ok(Task {
        row_id,
        pass_index,
        fwd_waypoints,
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
        entry_dir,
        exit_dir,
        midpoint,
        dock_to_entry: [t_dock_fwd, t_dock_rev],
        exit_to_dock: [t_fwd_dock, t_rev_dock],
    })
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
/// `a = rows[0..j) + turns[0..j-1)`, `ahd = turn_hd[0..j-1)`, `ex_* = exit-to-dock of row `j-1`.
#[derive(Clone, Copy, Default)]
struct ChainPos {
    a: [f64; 2],
    ahd: [f64; 2],
    ex_e: [f64; 2],
    ex_hd: [f64; 2],
}

/// Per-position sortie start entry: `k_e = dock_in_wh - (rows[0..i) + turns[0..i))`.
#[derive(Clone, Copy, Default)]
struct ChainStart {
    k_e: [f64; 2],
    k_hd: [f64; 2],
}

/// Reusable scratch buffers for zero-allocation repeated calls to `evaluate_order_prins_fast`.
struct PrinsFastScratch {
    adj_turns: Vec<[[(f64, f64); 2]; 2]>,
    dp_e: Vec<f64>,
    dp_hd: Vec<f64>,
    pos: Vec<ChainPos>,
    start: Vec<ChainStart>,
    /// Spatial rank of each task (`u32::MAX` when unset).
    rank: Vec<u32>,
    /// Memo of opposite-direction fast turn costs `[F->R, R->F]` for spatial-rank neighbours
    /// `delta in {-2, -1, +1, +2}` (`NaN` = not yet computed). Shared by all seed orders.
    opp_memo: Vec<[(f64, f64); 2]>,
}

impl PrinsFastScratch {
    fn with_capacity(m: usize) -> Self {
        Self {
            adj_turns: Vec::with_capacity(m),
            dp_e: Vec::with_capacity(m + 1),
            dp_hd: Vec::with_capacity(m + 1),
            pos: Vec::with_capacity(m + 1),
            start: Vec::with_capacity(m),
            rank: Vec::new(),
            opp_memo: Vec::new(),
        }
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
        let compute = || {
            [
                estimate_turn_cost_fast(&tasks[a], 0, &tasks[b], 1, tp),
                estimate_turn_cost_fast(&tasks[a], 1, &tasks[b], 0, tp),
            ]
        };
        if self.rank.len() != tasks.len() {
            return compute();
        }
        let slot = match self.rank[b] as i64 - self.rank[a] as i64 {
            -2 => 0,
            -1 => 1,
            1 => 2,
            2 => 3,
            _ => return compute(),
        };
        let e = &mut self.opp_memo[a * 4 + slot];
        if e[0].0.is_nan() {
            *e = compute();
        }
        *e
    }
}

/// Evaluates an ordering with Joint Direction-Aware Prins Split DP using the fast turn estimator.
///
/// Uses O(1) prefix-sum subtractions along the two alternating direction chains when no adjacent
/// same-direction endpoints lie within `40 m`, falling back to the full 2×2 transition DP on
/// short-row fields. Reuses `scratch` for zero per-candidate heap allocations.
#[inline(always)]
fn evaluate_order_prins_fast(
    tasks: &[CompactTask],
    order: &[usize],
    usable_wh: f64,
    tp: &FastTurnParams,
    scratch: &mut PrinsFastScratch,
) -> (f64, f64) {
    let m = order.len();
    if m == 0 {
        return (0.0, 0.0);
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

    scratch.dp_e.clear();
    scratch.dp_e.resize(m + 1, f64::INFINITY);
    scratch.dp_hd.clear();
    scratch.dp_hd.resize(m + 1, f64::INFINITY);
    scratch.dp_e[0] = 0.0;
    scratch.dp_hd[0] = 0.0;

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
                st.k_e[c] = t.dock_to_entry_wh[d_k] - (pe[c] + pte[c]);
                st.k_hd[c] = t.dock_to_entry_dist[d_k] - pthd[c];
                pe[c] += t.row_wh[d_k];
                ps.a[c] = pe[c] + pte[c];
                ps.ahd[c] = pthd[c];
                ps.ex_e[c] = t.exit_to_dock_wh[d_k];
                ps.ex_hd[c] = t.exit_to_dock_dist[d_k];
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
        let dp_e = &mut scratch.dp_e;
        let dp_hd = &mut scratch.dp_hd;
        let lim = usable_wh + 1e-6;
        for i in 0..m {
            let base_e = dp_e[i];
            if !base_e.is_finite() {
                continue;
            }
            let base_hd = dp_hd[i];
            let st = start[i];
            let lanes = pos[i + 1..]
                .iter()
                .zip(dp_e[i + 1..].iter_mut())
                .zip(dp_hd[i + 1..].iter_mut());
            for ((p, de), dh) in lanes {
                let sub_e0 = st.k_e[0] + p.a[0];
                let sub_e1 = st.k_e[1] + p.a[1];
                if sub_e0 > usable_wh && sub_e1 > usable_wh {
                    break;
                }
                let s0 = sub_e0 + p.ex_e[0];
                let s1 = sub_e1 + p.ex_e[1];
                let shd0 = st.k_hd[0] + p.ahd[0] + p.ex_hd[0];
                let shd1 = st.k_hd[1] + p.ahd[1] + p.ex_hd[1];
                let f0 = s0 <= lim;
                let f1 = s1 <= lim;
                let sc0 = if f0 { s0 + 1e-4 * shd0 } else { f64::INFINITY };
                let sc1 = if f1 { s1 + 1e-4 * shd1 } else { f64::INFINITY };
                let use1 = sc1 < sc0;
                let best_se = if use1 { s1 } else { s0 };
                let best_shd = if use1 { shd1 } else { shd0 };
                let cand_total_e = base_e + best_se;
                let cand_total_hd = base_hd + best_shd;
                let upd = (f0 | f1) & (cand_total_e + 1e-4 * cand_total_hd < *de + 1e-4 * *dh);
                *de = if upd { cand_total_e } else { *de };
                *dh = if upd { cand_total_hd } else { *dh };
            }
        }
        return (dp_e[m], dp_hd[m]);
    }

    let dp_e = &mut scratch.dp_e;
    let dp_hd = &mut scratch.dp_hd;
    let adj_turns = &scratch.adj_turns;
    for i in 0..m {
        if !dp_e[i].is_finite() {
            continue;
        }
        let t_first = &tasks[order[i]];
        let mut sub_e = [
            t_first.dock_to_entry_wh[0] + t_first.row_wh[0],
            t_first.dock_to_entry_wh[1] + t_first.row_wh[1],
        ];
        let mut sub_hd = [t_first.dock_to_entry_dist[0], t_first.dock_to_entry_dist[1]];

        for j in (i + 1)..=m {
            let t_last = &tasks[order[j - 1]];
            if j > i + 1 {
                let mat = &adj_turns[j - 2];
                let mut next_e = [f64::INFINITY; 2];
                let mut next_hd = [f64::INFINITY; 2];
                for di_next in 0..2 {
                    let row_e = t_last.row_wh[di_next];
                    for di_prev in 0..2 {
                        let (turn_e, turn_d) = mat[di_prev][di_next];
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
                let sortie_e = sub_e[di] + t_last.exit_to_dock_wh[di];
                if sortie_e <= usable_wh + 1e-6 {
                    let cand_total_e = dp_e[i] + sortie_e;
                    let cand_total_hd = dp_hd[i] + sub_hd[di] + t_last.exit_to_dock_dist[di];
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

fn estimate_skip_stride(tasks: &[Task], spatial: &[usize], robot: &RobotProfile) -> usize {
    let m = tasks.len();
    if m <= 1 {
        return 1;
    }
    let r = robot.min_turn_radius_m as f64;
    if r <= 1e-9 {
        return 1;
    }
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
    (ceil((2.0 * r) / row_spacing.max(0.1)) as usize).max(1)
}

/// Builds deterministic candidate row orderings including local-block skip-row Boustrophedon,
/// full-field skip-row Boustrophedon, and spatial sweep.
/// Each candidate carries a priority tag (lower = tried first when `max_seed_orders` truncates):
/// full skip-row `0`, spatial `1`, reverse spatial `2`, then block variants from largest block.
fn build_candidate_orders(
    tasks: &[Task],
    spatial: &[usize],
    stride: usize,
) -> Vec<(u8, Vec<usize>)> {
    let m = tasks.len();
    if m <= 1 {
        return vec![(0, (0..m).collect())];
    }

    let mut candidates: Vec<(u8, Vec<usize>)> = Vec::new();
    // 1. Plain spatial sweep.
    candidates.push((1, spatial.to_vec()));

    if stride > 1 {
        // 2. Race-track return-to-near-side skip-row Boustrophedon blocks (for stride == 2).
        if stride == 2 {
            for (block_sz, prio) in [(8usize, 7u8), (12, 5), (16, 3)] {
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
                candidates.push((prio, order.clone()));
                let mut rev_order = order;
                rev_order.reverse();
                candidates.push((prio + 1, rev_order));
            }
        } else {
            // 3. General local-block skip-row Boustrophedon for stride >= 3.
            for (mult, prio) in [(3usize, 5u8), (6, 3)] {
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
                candidates.push((prio, order.clone()));
                let mut rev_order = order;
                rev_order.reverse();
                candidates.push((prio + 1, rev_order));
            }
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
        candidates.push((0, full_skip));
    }

    // 5. Reverse spatial sweep.
    let mut rev_spatial = spatial.to_vec();
    rev_spatial.reverse();
    candidates.push((2, rev_spatial));

    candidates
}

/// Refines a row ordering with fast O(1)-delta 2-Opt and Or-Opt on the giant tour
/// operating on L1-resident [`CompactTask`] structs, followed by Prins-Split verification.
fn refine_order_local_search(
    tasks: &[CompactTask],
    mut order: Vec<usize>,
    seed_score: (f64, f64),
    usable_wh: f64,
    tp: &FastTurnParams,
    cfg: &PlannerConfig,
    scratch: &mut PrinsFastScratch,
) -> Vec<usize> {
    let m = order.len();
    if m <= 3 || cfg.max_local_search_iters == 0 {
        return order;
    }

    // Compact L1-resident open-addressing memo of directed edge costs.
    let memo_on = m < (1 << 15);
    let cap = if memo_on {
        (m * 16).next_power_of_two().max(512)
    } else {
        0
    };
    let memo_key: Vec<core::cell::Cell<u32>> = (0..cap).map(|_| core::cell::Cell::new(u32::MAX)).collect();
    let memo_val: Vec<core::cell::Cell<f64>> = (0..cap).map(|_| core::cell::Cell::new(0.0)).collect();
    let mask = cap.wrapping_sub(1);
    let edge_cost = |a_idx: usize, da: u8, b_idx: usize, db: u8| -> f64 {
        let compute = || {
            let (e, hd) = estimate_turn_cost_fast(
                &tasks[a_idx],
                da as usize,
                &tasks[b_idx],
                db as usize,
                tp,
            );
            e + 1e-3 * hd
        };
        if !memo_on {
            return compute();
        }
        let key = ((a_idx as u32) << 17) | ((b_idx as u32) << 2) | ((da as u32) << 1) | db as u32;
        let mut slot = (key.wrapping_mul(0x9E37_79B1) as usize) & mask;
        loop {
            let k = memo_key[slot].get();
            if k == key {
                return memo_val[slot].get();
            }
            if k == u32::MAX {
                let v = compute();
                memo_key[slot].set(key);
                memo_val[slot].set(v);
                return v;
            }
            slot = (slot + 1) & mask;
        }
    };

    let mut dirs: Vec<u8> = (0..m).map(|k| (k & 1) as u8).collect();

    // `seed_score` is the already-computed fast Prins score of `order` (no re-evaluation).
    let (best_prins_e, best_prins_hd) = seed_score;
    let orig_order = order.clone();
    let max_iters = cfg.max_local_search_iters.min(3);
    let max_window = 5usize.min(m);

    let mut cur_edge: Vec<f64> = Vec::with_capacity(m.saturating_sub(1));
    for u in 0..(m - 1) {
        cur_edge.push(edge_cost(order[u], dirs[u], order[u + 1], dirs[u + 1]));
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
                left_new = edge_cost(order[i - 1], dirs[i - 1], order[i], new_d);
                new_c += left_new;
            }
            if i + 1 < m {
                old_c += cur_edge[i];
                right_new = edge_cost(order[i], new_d, order[i + 1], dirs[i + 1]);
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

        // 2. O(1)-delta windowed 2-Opt with exact boundary-cost early pruning (all edge costs >= 0).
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
                    new_c += edge_cost(order[i - 1], dirs[i - 1], order[j - 1], dirs[j - 1]);
                    if new_c + 1e-6 >= old_c {
                        continue;
                    }
                }
                if j < m {
                    new_c += edge_cost(order[i], dirs[i], order[j], dirs[j]);
                    if new_c + 1e-6 >= old_c {
                        continue;
                    }
                }
                let mut aborted = false;
                for u in i..(j - 1) {
                    new_c += edge_cost(order[u + 1], dirs[u + 1], order[u], dirs[u]);
                    if new_c + 1e-6 >= old_c {
                        aborted = true;
                        break;
                    }
                }
                if !aborted && new_c + 1e-6 < old_c {
                    order[i..j].reverse();
                    dirs[i..j].reverse();
                    for u in lo_e..hi_e {
                        cur_edge[u] = edge_cost(order[u], dirs[u], order[u + 1], dirs[u + 1]);
                    }
                    improved = true;
                }
            }
        }

        // 3. Exact O(1) 3-edge splice delta windowed Or-Opt (relocate single task within ±3 positions).
        if m >= 4 {
            for i in 0..m {
                let oi = order[i];
                let di = dirs[i];
                let lo = i.saturating_sub(3);
                let hi = (i + 3).min(m - 1);
                // Removal delta of cutting `i` out of its current slot:
                let mut rem_old = 0.0;
                if i > 0 {
                    rem_old += cur_edge[i - 1];
                }
                if i + 1 < m {
                    rem_old += cur_edge[i];
                }
                let rem_splice = if i > 0 && i + 1 < m {
                    edge_cost(order[i - 1], dirs[i - 1], order[i + 1], dirs[i + 1])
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
                        // Adjacent swap `(i, i+1)`.
                        let mut oc = cur_edge[i];
                        if i > 0 {
                            oc += cur_edge[i - 1];
                        }
                        if i + 2 < m {
                            oc += cur_edge[i + 1];
                        }
                        let mut nc = edge_cost(order[i + 1], dirs[i + 1], oi, di);
                        if i > 0 {
                            nc += edge_cost(order[i - 1], dirs[i - 1], order[i + 1], dirs[i + 1]);
                        }
                        if i + 2 < m {
                            nc += edge_cost(oi, di, order[i + 2], dirs[i + 2]);
                        }
                        nc - oc
                    } else if dest + 1 == i {
                        // Adjacent swap `(i-1, i)`.
                        let mut oc = cur_edge[dest];
                        if dest > 0 {
                            oc += cur_edge[dest - 1];
                        }
                        if i + 1 < m {
                            oc += cur_edge[i];
                        }
                        let mut nc = edge_cost(oi, di, order[dest], dirs[dest]);
                        if dest > 0 {
                            nc += edge_cost(order[dest - 1], dirs[dest - 1], oi, di);
                        }
                        if i + 1 < m {
                            nc += edge_cost(order[dest], dirs[dest], order[i + 1], dirs[i + 1]);
                        }
                        nc - oc
                    } else if dest > i {
                        // Non-adjacent forward move: insert `i` right after `dest`.
                        let mut ins_old = 0.0;
                        let mut ins_new = edge_cost(order[dest], dirs[dest], oi, di);
                        if dest + 1 < m {
                            ins_old += cur_edge[dest];
                            ins_new += edge_cost(oi, di, order[dest + 1], dirs[dest + 1]);
                        }
                        (rem_splice + ins_new) - (rem_old + ins_old)
                    } else {
                        // Non-adjacent backward move: insert `i` right before `dest`.
                        let mut ins_old = 0.0;
                        let mut ins_new = edge_cost(oi, di, order[dest], dirs[dest]);
                        if dest > 0 {
                            ins_old += cur_edge[dest - 1];
                            ins_new += edge_cost(order[dest - 1], dirs[dest - 1], oi, di);
                        }
                        (rem_splice + ins_new) - (rem_old + ins_old)
                    };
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
                    let lo_u = i.min(best_dest).saturating_sub(1);
                    let hi_u = (i.max(best_dest) + 1).min(m - 1);
                    for u in lo_u..hi_u {
                        cur_edge[u] = edge_cost(order[u], dirs[u], order[u + 1], dirs[u + 1]);
                    }
                    improved = true;
                }
            }
        }

        if !improved {
            break;
        }
    }

    let (pe, phd) = evaluate_order_prins_fast(tasks, &order, usable_wh, tp, scratch);
    if pe + 1e-4 * phd < best_prins_e + 1e-4 * best_prins_hd {
        order
    } else {
        orig_order
    }
}

/// Exact turn evaluation plus its compact `Copy` maneuver specification (zero arena writes).
type SpecTurn = (TurnEval, TurnSpec);
/// Exact turns between two consecutive rows, indexed `[from_dir][to_dir]`.
type PairTurns = [[Option<SpecTurn>; 2]; 2];

/// Evaluates the exact headland turns between two consecutive rows (`F->R`, `R->F`, and the
/// same-direction transitions when the endpoints are within `40 m`) purely in scalar/register
/// state without allocating or writing waypoint buffers.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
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
    // Opposite-direction U-turns first; same-direction transitions only when both U-turns fail
    // or the endpoints are within `40 m`.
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

/// Named `WithSimd` op for sequential `eval_pair_turns` loop (direct inlining into AVX2+FMA).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_all_pairs_seq(
    tasks: &[Task],
    order: &[usize],
    checker: HeadlandChecker<'_>,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    turns: &mut Vec<PairTurns>,
) -> bool {
    let mut scratch_wps: Vec<[f64; 3]> = Vec::new();
    let mut scratch_rev: Vec<bool> = Vec::new();
    let mut has_same_dir = false;
    for u in 0..order.len().saturating_sub(1) {
        let (mat, same) = eval_pair_turns(
            &tasks[order[u]],
            &tasks[order[u + 1]],
            checker,
            robot,
            cfg,
            &mut scratch_wps,
            &mut scratch_rev,
        );
        turns.push(mat);
        has_same_dir |= same;
    }
    has_same_dir
}

#[cfg(feature = "simd")]
struct EvalAllPairsOp<'a> {
    tasks: &'a [Task],
    order: &'a [usize],
    checker: HeadlandChecker<'a>,
    robot: &'a RobotProfile,
    cfg: &'a PlannerConfig,
    turns: &'a mut Vec<PairTurns>,
}

#[cfg(feature = "simd")]
impl pulp::WithSimd for EvalAllPairsOp<'_> {
    type Output = bool;
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> bool {
        eval_all_pairs_seq(
            self.tasks,
            self.order,
            self.checker,
            self.robot,
            self.cfg,
            self.turns,
        )
    }
}

#[cfg(all(feature = "simd", feature = "parallel"))]
struct EvalOnePairOp<'a> {
    a: &'a Task,
    b: &'a Task,
    checker: HeadlandChecker<'a>,
    robot: &'a RobotProfile,
    cfg: &'a PlannerConfig,
    scratch_wps: &'a mut Vec<[f64; 3]>,
    scratch_rev: &'a mut Vec<bool>,
}

#[cfg(all(feature = "simd", feature = "parallel"))]
impl pulp::WithSimd for EvalOnePairOp<'_> {
    type Output = (PairTurns, bool);
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> (PairTurns, bool) {
        eval_pair_turns(
            self.a,
            self.b,
            self.checker,
            self.robot,
            self.cfg,
            self.scratch_wps,
            self.scratch_rev,
        )
    }
}

/// Runs exact Joint Direction-Aware Prins Split DP using scalar-only [`TurnEval`] + [`TurnSpec`]
/// precomputation (zero waypoint arena writes during DP), materializing [`HeadlandTurn`]
/// waypoints only once for the winning sortie turns.
fn solve_exact_prins_split(
    tasks: &[Task],
    order: &[usize],
    checker: HeadlandChecker<'_>,
    usable_wh: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    parallel: bool,
) -> Result<RawSorties, PlanError> {
    let m = order.len();
    let dirs = [RowDirection::Forward, RowDirection::Reverse];
    let n_pairs = m.saturating_sub(1);

    // Precompute exact scalar headland turns once per consecutive pair (single SIMD dispatch).
    let mut turns: Vec<PairTurns> = Vec::with_capacity(n_pairs);
    let mut has_same_dir = false;
    if parallel {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            let per_pair: Vec<(PairTurns, bool)> = (0..n_pairs)
                .into_par_iter()
                .map_init(
                    || (Vec::new(), Vec::new()),
                    |(sw, sr), u| {
                        #[cfg(feature = "simd")]
                        {
                            crate::simd::dispatch_simd(EvalOnePairOp {
                                a: &tasks[order[u]],
                                b: &tasks[order[u + 1]],
                                checker,
                                robot,
                                cfg,
                                scratch_wps: sw,
                                scratch_rev: sr,
                            })
                        }
                        #[cfg(not(feature = "simd"))]
                        {
                            eval_pair_turns(
                                &tasks[order[u]],
                                &tasks[order[u + 1]],
                                checker,
                                robot,
                                cfg,
                                sw,
                                sr,
                            )
                        }
                    },
                )
                .collect();
            for (mat, same) in per_pair {
                turns.push(mat);
                has_same_dir |= same;
            }
        }
    } else {
        #[cfg(feature = "simd")]
        {
            has_same_dir = crate::simd::dispatch_simd(EvalAllPairsOp {
                tasks,
                order,
                checker,
                robot,
                cfg,
                turns: &mut turns,
            });
        }
        #[cfg(not(feature = "simd"))]
        {
            has_same_dir = eval_all_pairs_seq(tasks, order, checker, robot, cfg, &mut turns);
        }
    }

    let mut dp_e = vec![f64::INFINITY; m + 1];
    let mut dp_hd = vec![f64::INFINITY; m + 1];
    // Store `(prev_i, end_dir_idx)` with zero per-update heap allocations.
    let mut parent: Vec<Option<(usize, u8)>> = vec![None; m + 1];
    dp_e[0] = 0.0;
    dp_hd[0] = 0.0;

    if !has_same_dir {
        // Fast O(1)-slice alternating-chain prefix-sum exact DP.
        let mut pref_e = [vec![0.0_f64; m + 1], vec![0.0_f64; m + 1]];
        let mut pref_te = [vec![0.0_f64; m], vec![0.0_f64; m]];
        let mut pref_thd = [vec![0.0_f64; m], vec![0.0_f64; m]];
        let mut pref_bad = [vec![0u32; m], vec![0u32; m]];
        for c in 0..2 {
            for k in 0..m {
                let d_k = (k ^ c) & 1;
                let t = &tasks[order[k]];
                pref_e[c][k + 1] = pref_e[c][k] + if d_k == 0 { t.fwd_wh } else { t.rev_wh };
                if k + 1 < m {
                    let d_next = ((k + 1) ^ c) & 1;
                    if let Some((ref turn, _)) = turns[k][d_k][d_next] {
                        pref_te[c][k + 1] = pref_te[c][k] + (turn.energy_wh as f64);
                        pref_thd[c][k + 1] = pref_thd[c][k] + (turn.distance_m as f64);
                        pref_bad[c][k + 1] = pref_bad[c][k];
                    } else {
                        pref_te[c][k + 1] = pref_te[c][k];
                        pref_thd[c][k + 1] = pref_thd[c][k];
                        pref_bad[c][k + 1] = pref_bad[c][k] + 1;
                    }
                }
            }
        }

        for i in 0..m {
            let base_e = dp_e[i];
            if !base_e.is_finite() {
                continue;
            }
            let base_hd = dp_hd[i];
            let t_first = &tasks[order[i]];
            let d0_c0 = i & 1;
            let d0_c1 = d0_c0 ^ 1;
            let dock_in_e0 = t_first.dock_to_entry[d0_c0].wh;
            let dock_in_e1 = t_first.dock_to_entry[d0_c1].wh;
            let dock_in_hd0 = t_first.dock_to_entry[d0_c0].dist;
            let dock_in_hd1 = t_first.dock_to_entry[d0_c1].dist;

            for j in (i + 1)..=m {
                let last_idx = j - 1;
                let t_last = &tasks[order[last_idx]];
                let ok0 = pref_bad[0][last_idx] == pref_bad[0][i];
                let ok1 = pref_bad[1][last_idx] == pref_bad[1][i];
                let sub_e0 = if ok0 {
                    dock_in_e0
                        + (pref_e[0][j] - pref_e[0][i])
                        + (pref_te[0][last_idx] - pref_te[0][i])
                } else {
                    f64::INFINITY
                };
                let sub_e1 = if ok1 {
                    dock_in_e1
                        + (pref_e[1][j] - pref_e[1][i])
                        + (pref_te[1][last_idx] - pref_te[1][i])
                } else {
                    f64::INFINITY
                };
                if sub_e0 > usable_wh && sub_e1 > usable_wh {
                    break;
                }

                let end_d0 = last_idx & 1;
                let end_d1 = end_d0 ^ 1;
                if ok0 {
                    let s0 = sub_e0 + t_last.exit_to_dock[end_d0].wh;
                    if s0 <= usable_wh + 1e-6 {
                        let cand_e = base_e + s0;
                        let cand_hd = base_hd
                            + dock_in_hd0
                            + (pref_thd[0][last_idx] - pref_thd[0][i])
                            + t_last.exit_to_dock[end_d0].dist;
                        if cand_e + 1e-4 * cand_hd < dp_e[j] + 1e-4 * dp_hd[j] {
                            dp_e[j] = cand_e;
                            dp_hd[j] = cand_hd;
                            parent[j] = Some((i, end_d0 as u8));
                        }
                    }
                }
                if ok1 {
                    let s1 = sub_e1 + t_last.exit_to_dock[end_d1].wh;
                    if s1 <= usable_wh + 1e-6 {
                        let cand_e = base_e + s1;
                        let cand_hd = base_hd
                            + dock_in_hd1
                            + (pref_thd[1][last_idx] - pref_thd[1][i])
                            + t_last.exit_to_dock[end_d1].dist;
                        if cand_e + 1e-4 * cand_hd < dp_e[j] + 1e-4 * dp_hd[j] {
                            dp_e[j] = cand_e;
                            dp_hd[j] = cand_hd;
                            parent[j] = Some((i, end_d1 as u8));
                        }
                    }
                }
            }
        }
    } else {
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
                    let mut next_e = [f64::INFINITY; 2];
                    let mut next_hd = [f64::INFINITY; 2];
                    let pair_turns = &turns[j - 2];

                    for (di_next, &d_next) in dirs.iter().enumerate() {
                        let row_e = t_last.row_wh(d_next);
                        for di_prev in 0..2 {
                            if !sub_e[di_prev].is_finite() {
                                continue;
                            }
                            if let Some((ref turn, _)) = pair_turns[di_prev][di_next] {
                                let cand_e = sub_e[di_prev] + (turn.energy_wh as f64) + row_e;
                                if cand_e < next_e[di_next] {
                                    next_e[di_next] = cand_e;
                                    next_hd[di_next] =
                                        sub_hd[di_prev] + (turn.distance_m as f64);
                                }
                            }
                        }
                    }
                    sub_e = next_e;
                    sub_hd = next_hd;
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
                            parent[j] = Some((i, di as u8));
                        }
                    }
                }
                if !any_under {
                    break;
                }
            }
        }
    }

    if !dp_e[m].is_finite() {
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

    // Reconstruct winning sorties and slice their pre-evaluated waypoints directly from `wp_arena`.
    let mut sorties_rev: RawSorties = Vec::new();
    let mut back_dir: Vec<[u8; 2]> = Vec::with_capacity(32);
    let mut cur = m;
    while cur > 0 {
        let (prev, end_di) = parent[cur].ok_or_else(|| {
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
            let mut sub_e = [
                t_first.dock_to_entry[0].wh + t_first.fwd_wh,
                t_first.dock_to_entry[1].wh + t_first.rev_wh,
            ];
            back_dir.clear();
            back_dir.push([0, 0]);
            for offset in 1..slen {
                let u = prev + offset;
                let t_cur = &tasks[order[u]];
                let pair_turns = &turns[u - 1];
                let mut next_e = [f64::INFINITY; 2];
                let mut step_back = [0u8; 2];
                for (di_next, &d_next) in dirs.iter().enumerate() {
                    let row_e = t_cur.row_wh(d_next);
                    for di_prev in 0..2 {
                        if !sub_e[di_prev].is_finite() {
                            continue;
                        }
                        if let Some((ref turn, _)) = pair_turns[di_prev][di_next] {
                            let cand_e = sub_e[di_prev] + (turn.energy_wh as f64) + row_e;
                            if cand_e < next_e[di_next] {
                                next_e[di_next] = cand_e;
                                step_back[di_next] = di_prev as u8;
                            }
                        }
                    }
                }
                sub_e = next_e;
                back_dir.push(step_back);
            }
            let mut cur_d = end_di as usize;
            for k in (0..slen).rev() {
                chosen_dirs[k] = dirs[cur_d];
                cur_d = back_dir[k][cur_d] as usize;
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
                let a = &tasks[order[u - 1]];
                let b = &tasks[order[u]];
                turns[u - 1][Task::dir_idx(d_prev)][Task::dir_idx(dir)].map(|(eval, spec)| {
                    materialize_headland_turn_from_spec(
                        &eval,
                        &spec,
                        a.exit_pose(d_prev),
                        a.exit_z(d_prev),
                        b.entry_pose(dir),
                        b.entry_z(dir),
                        robot,
                        cfg,
                    )
                })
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
            let turn = match plan_headland_turn_checked(
                t_prev.exit_pose(prev_dir),
                t_prev.exit_z(prev_dir),
                t_next.entry_pose(next_dir),
                t_next.entry_z(next_dir),
                checker,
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

#[allow(clippy::too_many_arguments)]
fn materialize_mission_plan(
    tasks: &[Task],
    raw_sorties: RawSorties,
    field_bbox: [f64; 4],
    dock_xyz_m: [f64; 3],
    robot: &RobotProfile,
    cfg: &PlannerConfig,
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
        let first_entry_pt = match first_dir {
            RowDirection::Forward => t_first.fwd_waypoints[0],
            RowDirection::Reverse => t_first.fwd_waypoints[t_first.fwd_waypoints.len() - 1],
        };
        let from_wps = materialize_headland_transit(
            dock_xyz_m,
            first_entry_pt,
            field_bbox,
            tr_from.corridor_kind,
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
                    t.fwd_waypoints.clone(),
                    t.fwd_dist,
                    t.fwd_dur,
                    t.fwd_wh,
                    t.fwd_max_long,
                    t.fwd_max_cross,
                ),
                RowDirection::Reverse => (
                    t.fwd_waypoints.iter().rev().copied().collect(),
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
            prev_row_id = t.row_id;
        }

        // 3. Transit from last row exit back to dock.
        let (last_idx, last_dir, _) = &items[items.len() - 1];
        let t_last = &tasks[*last_idx];
        let tr_to = &t_last.exit_to_dock[Task::dir_idx(*last_dir)];
        let last_exit_pt = match last_dir {
            RowDirection::Forward => t_last.fwd_waypoints[t_last.fwd_waypoints.len() - 1],
            RowDirection::Reverse => t_last.fwd_waypoints[0],
        };
        let to_wps = materialize_headland_transit(
            last_exit_pt,
            dock_xyz_m,
            field_bbox,
            tr_to.corridor_kind,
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

/// Builds the traversal tasks of one row (whole row, or cross-aisle parts when the whole row
/// exceeds the battery), appending to `tasks` and `warnings` in deterministic order.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn build_row_tasks(
    row: &RowPolyline,
    transit_cache: &mut DockTransitCache,
    checker: HeadlandChecker<'_>,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    usable_wh: f64,
    tasks: &mut Vec<Task>,
    warnings: &mut Vec<PlanWarning>,
) -> Result<(), PlanError> {
    let base_wps = prepare_waypoints(&row.waypoints, cfg.dem.as_ref(), cfg.sample_z_from_dem);
    let probe = build_task_from_waypoints(
        row.row_id,
        1,
        base_wps,
        transit_cache,
        checker,
        robot,
        cfg,
    )?;
    let req_fwd = probe.dock_to_entry[0].wh + probe.fwd_wh + probe.exit_to_dock[0].wh;
    let req_rev = probe.dock_to_entry[1].wh + probe.rev_wh + probe.exit_to_dock[1].wh;
    let min_req = req_fwd.min(req_rev);

    if min_req <= usable_wh + 1e-6 {
        if row.passes_required == 2 {
            let mut second = probe.clone();
            second.pass_index = 2;
            tasks.push(probe);
            tasks.push(second);
        } else {
            tasks.push(probe);
        }
    } else {
        let base_wps = &probe.fwd_waypoints;
        let mut split_indices: Vec<usize> = cfg
            .cross_aisles
            .iter()
            .filter(|ca| {
                ca.row_id == row.row_id
                    && ca.waypoint_index > 0
                    && ca.waypoint_index + 1 < base_wps.len()
            })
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
        let mut part_tasks: Vec<Task> = Vec::with_capacity(split_indices.len() + 1);
        let mut start = 0usize;
        for &idx in &split_indices {
            warnings.push(PlanWarning::RowSplitAtCrossAisle {
                row_id: row.row_id,
                waypoint_index: idx,
            });
            let task = build_task_from_waypoints(
                row.row_id,
                1,
                base_wps[start..=idx].to_vec(),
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
            start = idx;
        }
        let last_task = build_task_from_waypoints(
            row.row_id,
            1,
            base_wps[start..].to_vec(),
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
            for pt in &part_tasks {
                let mut t = pt.clone();
                t.pass_index = pass;
                tasks.push(t);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn build_all_rows_seq(
    rows: &[RowPolyline],
    dock_xyz_m: [f64; 3],
    field_bbox: [f64; 4],
    checker: HeadlandChecker<'_>,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    usable_wh: f64,
    tasks: &mut Vec<Task>,
    warnings: &mut Vec<PlanWarning>,
) -> Result<(), PlanError> {
    let mut transit_cache = DockTransitCache::new(dock_xyz_m, field_bbox, robot, cfg);
    for row in rows {
        build_row_tasks(
            row,
            &mut transit_cache,
            checker,
            robot,
            cfg,
            usable_wh,
            tasks,
            warnings,
        )?;
    }
    Ok(())
}

#[cfg(feature = "simd")]
struct BuildAllRowsOp<'a> {
    rows: &'a [RowPolyline],
    dock_xyz_m: [f64; 3],
    field_bbox: [f64; 4],
    checker: HeadlandChecker<'a>,
    robot: &'a RobotProfile,
    cfg: &'a PlannerConfig,
    usable_wh: f64,
    tasks: &'a mut Vec<Task>,
    warnings: &'a mut Vec<PlanWarning>,
}

#[cfg(feature = "simd")]
impl pulp::WithSimd for BuildAllRowsOp<'_> {
    type Output = Result<(), PlanError>;
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> Result<(), PlanError> {
        build_all_rows_seq(
            self.rows,
            self.dock_xyz_m,
            self.field_bbox,
            self.checker,
            self.robot,
            self.cfg,
            self.usable_wh,
            self.tasks,
            self.warnings,
        )
    }
}

#[cfg(all(feature = "simd", feature = "parallel"))]
struct BuildOneRowOp<'a> {
    row: &'a RowPolyline,
    transit_cache: &'a mut DockTransitCache,
    checker: HeadlandChecker<'a>,
    robot: &'a RobotProfile,
    cfg: &'a PlannerConfig,
    usable_wh: f64,
    tasks: &'a mut Vec<Task>,
    warnings: &'a mut Vec<PlanWarning>,
}

#[cfg(all(feature = "simd", feature = "parallel"))]
impl pulp::WithSimd for BuildOneRowOp<'_> {
    type Output = Result<(), PlanError>;
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> Result<(), PlanError> {
        build_row_tasks(
            self.row,
            self.transit_cache,
            self.checker,
            self.robot,
            self.cfg,
            self.usable_wh,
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
) -> (Vec<usize>, (f64, f64)) {
    let mut best_fast_score = f64::INFINITY;
    let mut best_seed_score = (f64::INFINITY, f64::INFINITY);
    let mut best_seed = candidates[0].clone();
    for cand in candidates {
        let (e, hd) =
            evaluate_order_prins_fast(compact_tasks, &cand, usable_wh, tp, prins_scratch);
        let sc = e + 1e-4 * hd;
        if sc < best_fast_score {
            best_fast_score = sc;
            best_seed_score = (e, hd);
            best_seed = cand;
        }
    }
    (best_seed, best_seed_score)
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
    type Output = (Vec<usize>, (f64, f64));
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) -> (Vec<usize>, (f64, f64)) {
        select_best_seed_order(
            self.compact_tasks,
            self.candidates,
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

/// Row count from which `plan_mission` evaluates tasks and turns on multiple cores.
#[cfg(feature = "parallel")]
const PARALLEL_MIN_ROWS: usize = 256;

/// Plans a battery-bounded multi-sortie field coverage mission.
///
/// With the `parallel` feature, fields with `>= 256` rows evaluate tasks and headland turns on
/// multiple cores; with the `simd` feature, hot kernels use runtime CPU dispatch. Both produce
/// exactly the same plan as the single-threaded baseline.
pub fn plan_mission(
    rows: &[RowPolyline],
    headland_boundary: &[[f64; 2]],
    dock_xyz_m: [f64; 3],
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Result<MissionPlan, PlanError> {
    plan_mission_with(rows, headland_boundary, dock_xyz_m, robot, cfg, ExecOpts::AUTO)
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

pub(crate) fn plan_mission_with(
    rows: &[RowPolyline],
    headland_boundary: &[[f64; 2]],
    dock_xyz_m: [f64; 3],
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    exec: ExecOpts,
) -> Result<MissionPlan, PlanError> {
    robot.validate()?;
    validate_config(cfg)?;
    validate_headland_polygon(headland_boundary)?;
    let checker = HeadlandChecker::new(headland_boundary);
    validate_rows(rows, checker, dock_xyz_m)?;

    let field_bbox = compute_field_bbox(rows);
    let usable_wh = robot.usable_battery_wh() as f64;
    let mut warnings: Vec<PlanWarning> = Vec::new();
    let mut tasks: Vec<Task> = Vec::with_capacity(rows.len());

    let use_parallel = exec_parallel(exec, rows.len());
    if use_parallel {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            type RowTasksResult = Result<(Vec<Task>, Vec<PlanWarning>), PlanError>;
            let per_row: Vec<RowTasksResult> = rows
                .par_iter()
                .map_init(
                    || DockTransitCache::new(dock_xyz_m, field_bbox, robot, cfg),
                    |cache, row| {
                        let mut t = Vec::with_capacity(2);
                        let mut w = Vec::new();
                        let res = {
                            #[cfg(feature = "simd")]
                            {
                                crate::simd::dispatch_simd(BuildOneRowOp {
                                    row,
                                    transit_cache: cache,
                                    checker,
                                    robot,
                                    cfg,
                                    usable_wh,
                                    tasks: &mut t,
                                    warnings: &mut w,
                                })
                            }
                            #[cfg(not(feature = "simd"))]
                            {
                                build_row_tasks(
                                    row, cache, checker, robot, cfg, usable_wh, &mut t, &mut w,
                                )
                            }
                        };
                        res.map(|()| (t, w))
                    },
                )
                .collect();
            // Report the first error in row order (identical to the sequential path).
            for r in per_row {
                let (t, w) = r?;
                tasks.extend(t);
                warnings.extend(w);
            }
        }
    } else {
        #[cfg(feature = "simd")]
        {
            crate::simd::dispatch_simd(BuildAllRowsOp {
                rows,
                dock_xyz_m,
                field_bbox,
                checker,
                robot,
                cfg,
                usable_wh,
                tasks: &mut tasks,
                warnings: &mut warnings,
            })?;
        }
        #[cfg(not(feature = "simd"))]
        {
            build_all_rows_seq(
                rows,
                dock_xyz_m,
                field_bbox,
                checker,
                robot,
                cfg,
                usable_wh,
                &mut tasks,
                &mut warnings,
            )?;
        }
    }

    let raw_sorties = match cfg.strategy {
        RoutingStrategy::NaiveSequentialFishtail => {
            solve_naive_sequential_fishtail(&tasks, checker, usable_wh, robot, cfg)?
        }
        RoutingStrategy::Optimized => {
            let spatial =
                candidates_spatial_order(&tasks).unwrap_or_else(|| (0..tasks.len()).collect());
            let stride = estimate_skip_stride(&tasks, &spatial, robot);
            let mut raw_candidates = build_candidate_orders(&tasks, &spatial, stride);
            if cfg.max_seed_orders > 0 {
                // Budgeted preview search: keep the highest-priority seed orders only.
                raw_candidates.sort_by_key(|c| c.0);
                raw_candidates.truncate(cfg.max_seed_orders as usize);
            }
            // Deduplicate identical candidate orders before Prins screening.
            let mut candidates: Vec<Vec<usize>> = Vec::with_capacity(raw_candidates.len());
            for (_, cand) in raw_candidates {
                if !candidates.iter().any(|prev| prev == &cand) {
                    candidates.push(cand);
                }
            }

            let compact_tasks: Vec<CompactTask> =
                tasks.iter().map(CompactTask::from_task).collect();
            let tp = FastTurnParams::new(robot, cfg);
            let mut prins_scratch = PrinsFastScratch::with_capacity(tasks.len());
            prins_scratch.set_spatial_rank(&spatial);

            let (best_seed, best_seed_score) = {
                #[cfg(feature = "simd")]
                {
                    crate::simd::dispatch_simd(SelectBestSeedOp {
                        compact_tasks: &compact_tasks,
                        candidates,
                        usable_wh,
                        tp: &tp,
                        prins_scratch: &mut prins_scratch,
                    })
                }
                #[cfg(not(feature = "simd"))]
                {
                    select_best_seed_order(
                        &compact_tasks,
                        candidates,
                        usable_wh,
                        &tp,
                        &mut prins_scratch,
                    )
                }
            };
            let refined = refine_order_local_search(
                &compact_tasks,
                best_seed,
                best_seed_score,
                usable_wh,
                &tp,
                cfg,
                &mut prins_scratch,
            );
            solve_exact_prins_split(
                &tasks,
                &refined,
                checker,
                usable_wh,
                robot,
                cfg,
                use_parallel,
            )?
        }
    };

    Ok(materialize_mission_plan(
        &tasks,
        raw_sorties,
        field_bbox,
        dock_xyz_m,
        robot,
        cfg,
        warnings,
    ))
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
    covered_len_by_row.sort_unstable_by_key(|e| e.0);

    let r_min = robot.min_turn_radius_m as f64;
    let max_curv_limit = if r_min > 1e-9 {
        1.0 / r_min + 1e-5
    } else {
        f64::INFINITY
    };

    let checker = HeadlandChecker::new(headland_boundary);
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
                if !checker.polyline_inside(&seg.waypoints, 0.0) {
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
                    if let Ok(pos) = covered_len_by_row.binary_search_by_key(&rid, |e| e.0) {
                        covered_len_by_row[pos].1 += seg.distance_m as f64;
                        covered_len_by_row[pos].2 += 1;
                    }
                }
            }
        }
    }

    // Verify 100% row coverage and exact pass count.
    let has_cross_aisles = !cfg.cross_aisles.is_empty();
    for (rid, passes, row_len) in expected_row_len {
        let expected_total = row_len * (passes as f64);
        let Ok(pos) = covered_len_by_row.binary_search_by_key(&rid, |e| e.0) else {
            continue;
        };
        let (_, cov_len, cov_count) = covered_len_by_row[pos];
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
