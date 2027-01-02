use alloc::string::String;
use alloc::vec::Vec;
use core::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::energy::{evaluate_segment_energy, headland_scrub_energy_wh};
use crate::geometry::{
    angle_diff, dist_2d, heading_2d, max_polyline_curvature, wrap_angle, wrap_angle_2pi,
    HeadlandChecker,
};
use crate::math::{
    acos, atan2, ceil, cos, fabs, fabs_f32, hypot, sin, sincos_small, sqrt, sqrt_f32, sqrt_x4_f32,
    sqrt_x8_f32,
};
use crate::types::{
    DemGrid, HeadlandTurn, PlanError, PlannerConfig, Pose2D, RobotProfile, SegmentHazard, TurnKind,
};

/// Upper bound on sample subdivisions for any single straight or arc segment (guards against
/// unbounded allocation/execution from extreme coordinate spans).
const MAX_SAMPLES_PER_SEG: usize = 100_000;

/// Maximum cached prefix steps along a vertical headland corridor before falling back to
/// uniform subdivision (identical rule used in both evaluation and materialization).
const MAX_CORRIDOR_PREFIX_STEPS: usize = 4096;

#[derive(Clone, Copy, Debug)]
enum MotionKind {
    LeftArc,
    RightArc,
    Straight,
}

#[derive(Clone, Copy, Debug)]
struct MotionSegment {
    kind: MotionKind,
    length_m: f64,
    reverse: bool,
}

const EMPTY_SEG: MotionSegment = MotionSegment {
    kind: MotionKind::Straight,
    length_m: 0.0,
    reverse: false,
};

/// Fixed-capacity stack buffer for kinematic turn candidates (zero heap allocations).
struct CandBuf {
    items: [(TurnKind, [MotionSegment; 3]); 6],
    len: usize,
}

impl CandBuf {
    #[inline]
    fn new() -> Self {
        Self {
            items: [(TurnKind::None, [EMPTY_SEG; 3]); 6],
            len: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    fn push(&mut self, kind: TurnKind, segs: [MotionSegment; 3]) {
        if self.len < self.items.len() {
            self.items[self.len] = (kind, segs);
            self.len += 1;
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [(TurnKind, [MotionSegment; 3])] {
        &mut self.items[..self.len]
    }
}

#[inline]
fn ccw_angle_diff(from: f64, to: f64) -> f64 {
    wrap_angle_2pi(to - from)
}

#[inline]
fn cw_angle_diff(from: f64, to: f64) -> f64 {
    wrap_angle_2pi(from - to)
}

#[inline]
fn left_center(pose: Pose2D, r: f64) -> [f64; 2] {
    [
        pose.x_m - r * sin(pose.heading_rad),
        pose.y_m + r * cos(pose.heading_rad),
    ]
}

#[inline]
fn right_center(pose: Pose2D, r: f64) -> [f64; 2] {
    [
        pose.x_m + r * sin(pose.heading_rad),
        pose.y_m - r * cos(pose.heading_rad),
    ]
}

fn advance_pose(pose: Pose2D, seg: MotionSegment, s: f64, r: f64) -> Pose2D {
    let dir = if seg.reverse { -1.0 } else { 1.0 };
    match seg.kind {
        MotionKind::Straight => Pose2D {
            x_m: pose.x_m + dir * s * cos(pose.heading_rad),
            y_m: pose.y_m + dir * s * sin(pose.heading_rad),
            heading_rad: pose.heading_rad,
        },
        MotionKind::LeftArc => {
            let c = left_center(pose, r);
            let th = pose.heading_rad + dir * (s / r);
            Pose2D {
                x_m: c[0] + r * sin(th),
                y_m: c[1] - r * cos(th),
                heading_rad: wrap_angle(th),
            }
        }
        MotionKind::RightArc => {
            let c = right_center(pose, r);
            let th = pose.heading_rad - dir * (s / r);
            Pose2D {
                x_m: c[0] - r * sin(th),
                y_m: c[1] + r * cos(th),
                heading_rad: wrap_angle(th),
            }
        }
    }
}

fn integrate_end_pose(start: Pose2D, segs: &[MotionSegment], r: f64) -> Pose2D {
    let mut p = start;
    for &seg in segs {
        if seg.length_m > 1e-12 {
            p = advance_pose(p, seg, seg.length_m, r);
        }
    }
    p
}

fn candidate_matches_goal(start: Pose2D, goal: Pose2D, segs: &[MotionSegment], r: f64) -> bool {
    let end = integrate_end_pose(start, segs, r);
    let dx = end.x_m - goal.x_m;
    let dy = end.y_m - goal.y_m;
    let ang_err = fabs(angle_diff(end.heading_rad, goal.heading_rad));
    dx * dx + dy * dy <= 1e-6 && ang_err <= 1e-3
}

/// Maximum angular step (`rad`) between sampled points on a headland turn arc.
/// `PlannerConfig::turn_arc_max_step_rad <= 0` selects the exact default (`0.30 rad`).
#[inline]
/// Returns `+0.30` for the exact default, or `-turn_arc_max_step_rad` to select a purely angular
/// arc step (preview mode).
fn turn_arc_cap_rad(cfg: &PlannerConfig) -> f64 {
    if cfg.turn_arc_max_step_rad > 0.0 {
        -(cfg.turn_arc_max_step_rad as f64)
    } else {
        0.30
    }
}

/// Sample spacing (`m`) along straight headland transit legs.
/// `PlannerConfig::transit_sample_step_m <= 0` selects the exact default
/// (`16 * arc_sample_step_m`, clamped to `4..=12 m`). When a DEM is present, the step is clamped
/// to `dem.cell_size_m` so transit evaluation and materialization never skip localized ridges.
#[inline]
fn transit_step_m(cfg: &PlannerConfig) -> f64 {
    let base = if cfg.transit_sample_step_m > 0.0 {
        cfg.transit_sample_step_m as f64
    } else {
        (cfg.arc_sample_step_m as f64 * 16.0).clamp(4.0, 12.0)
    };
    if let Some(dem) = cfg.dem.as_ref() {
        base.min(dem.cell_size_m.max(0.25))
    } else {
        base
    }
}

/// Checks exact analytic containment of every circular arc segment in `segs` against `checker`.
#[inline]
fn motion_arcs_inside_checker(
    start: Pose2D,
    segs: &[MotionSegment; 3],
    r: f64,
    checker: HeadlandChecker<'_>,
    effective_clearance: f64,
) -> bool {
    let mut cur = start;
    for &seg in segs {
        if seg.length_m <= 1e-7 {
            continue;
        }
        let dir = if seg.reverse { -1.0 } else { 1.0 };
        match seg.kind {
            MotionKind::Straight => {
                cur = advance_pose(cur, seg, seg.length_m, r);
            }
            MotionKind::LeftArc | MotionKind::RightArc => {
                let sign = if matches!(seg.kind, MotionKind::LeftArc) {
                    1.0
                } else {
                    -1.0
                };
                let cx = cur.x_m - sign * r * sin(cur.heading_rad);
                let cy = cur.y_m + sign * r * cos(cur.heading_rad);
                let phi0 = cur.heading_rad - sign * FRAC_PI_2;
                let sweep = sign * dir * (seg.length_m / r);
                if !checker.arc_inside(cx, cy, r, phi0, sweep, effective_clearance) {
                    return false;
                }
                cur = advance_pose(cur, seg, seg.length_m, r);
            }
        }
    }
    true
}

/// Compact `Copy` kinematic maneuver specification retained during Prins DP so waypoints are
/// materialized only once for winning sortie turns (zero arena writes during DP).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TurnSpec {
    segs: [MotionSegment; 3],
    is_skid_steer: bool,
}

/// Scalar evaluation of a headland turn without retaining sampled waypoints.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TurnEval {
    pub(crate) kind: TurnKind,
    pub(crate) distance_m: f32,
    pub(crate) reverse_distance_m: f32,
    pub(crate) duration_s: f32,
    pub(crate) energy_wh: f32,
    pub(crate) total_turn_angle_rad: f32,
    pub(crate) max_curvature_inv_m: f32,
    pub(crate) max_long_slope_pct: f32,
    pub(crate) max_cross_slope_pct: f32,
    pub(crate) uses_reverse: bool,
}

/// Samples a sequence of motion segments into reusable buffers (`wp[2]` temporarily holds
/// cumulative arc length `s`; no DEM calls are performed here so out-of-headland candidates
/// are rejected before any elevation lookups). Returns `(total_len, end_pose)`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn sample_motion_segments_xy_into(
    start: Pose2D,
    segs: &[MotionSegment],
    r: f64,
    step_m: f64,
    arc_cap_rad: f64,
    track_reverse: bool,
    waypoints: &mut Vec<[f64; 3]>,
    edge_rev: &mut Vec<bool>,
) -> (f64, Pose2D) {
    let total_len: f64 = segs.iter().map(|s| s.length_m).sum();
    waypoints.clear();
    edge_rev.clear();
    let est_pts = ((total_len / step_m.max(0.25)) as usize)
        .saturating_add(8)
        .min(MAX_SAMPLES_PER_SEG * 3 + 16);
    if waypoints.capacity() < est_pts {
        waypoints.reserve(est_pts - waypoints.len());
    }
    if track_reverse && edge_rev.capacity() < est_pts {
        edge_rev.reserve(est_pts - edge_rev.len());
    }

    waypoints.push([start.x_m, start.y_m, 0.0]);

    let mut first_active: Option<usize> = None;
    let mut last_active: Option<usize> = None;
    for (i, s) in segs.iter().enumerate() {
        if s.length_m > 1e-7 {
            if first_active.is_none() {
                first_active = Some(i);
            }
            last_active = Some(i);
        }
    }

    let mut cur_pose = start;
    let mut cur_c = cos(start.heading_rad);
    let mut cur_s = sin(start.heading_rad);
    let mut s_acc = 0.0;
    let inv_r = 1.0 / r;

    let mut last_x = start.x_m;
    let mut last_y = start.y_m;
    let mut push_xy = |x: f64, y: f64, s_total: f64, rev: bool| {
        let dx = x - last_x;
        let dy = y - last_y;
        if dx * dx + dy * dy > 1e-14 {
            waypoints.push([x, y, s_total]);
            last_x = x;
            last_y = y;
            if track_reverse {
                edge_rev.push(rev);
            }
        }
    };

    for (seg_idx, &seg) in segs.iter().enumerate() {
        if seg.length_m <= 1e-7 {
            continue;
        }
        let dir = if seg.reverse { -1.0 } else { 1.0 };
        let c0 = cur_c;
        let s0 = cur_s;

        match seg.kind {
            MotionKind::Straight => {
                let max_step = if seg.length_m > 20.0 {
                    (step_m * 4.0).clamp(2.0, 4.0)
                } else {
                    step_m.clamp(0.25, 2.5)
                };
                let n = (ceil(seg.length_m / max_step) as usize).clamp(1, MAX_SAMPLES_PER_SEG);
                let dx_step = dir * c0 * (seg.length_m / n as f64);
                let dy_step = dir * s0 * (seg.length_m / n as f64);
                let ds_step = seg.length_m / n as f64;
                for k in 1..=n {
                    let kf = k as f64;
                    push_xy(
                        cur_pose.x_m + kf * dx_step,
                        cur_pose.y_m + kf * dy_step,
                        s_acc + kf * ds_step,
                        seg.reverse,
                    );
                }
                cur_pose = Pose2D {
                    x_m: cur_pose.x_m + dir * seg.length_m * c0,
                    y_m: cur_pose.y_m + dir * seg.length_m * s0,
                    heading_rad: cur_pose.heading_rad,
                };
            }
            MotionKind::LeftArc | MotionKind::RightArc => {
                let is_left = matches!(seg.kind, MotionKind::LeftArc);
                let sign = if is_left { 1.0 } else { -1.0 };
                let cx = cur_pose.x_m - sign * r * s0;
                let cy = cur_pose.y_m + sign * r * c0;
                let omega = sign * dir * inv_r; // d(theta) / ds

                let max_step = if arc_cap_rad > 0.0 {
                    step_m.clamp(0.15, 1.0).min(arc_cap_rad * r)
                } else {
                    // Preview mode (`turn_arc_max_step_rad > 0`): purely angular arc step.
                    -arc_cap_rad * r
                };
                let micro_s = (0.008 * r).min(0.25 * seg.length_m).max(1e-4);
                let need_start_micro = Some(seg_idx) == first_active && micro_s < seg.length_m;
                let need_end_micro = Some(seg_idx) == last_active && micro_s < seg.length_m;

                let (interior_start, mut ct, mut st) = if need_start_micro {
                    let (sm, cm) = sincos_small(omega * micro_s);
                    let c_m = c0 * cm - s0 * sm;
                    let s_m = s0 * cm + c0 * sm;
                    push_xy(
                        cx + sign * r * s_m,
                        cy - sign * r * c_m,
                        s_acc + micro_s,
                        seg.reverse,
                    );
                    (micro_s, c_m, s_m)
                } else {
                    (0.0, c0, s0)
                };
                let interior_end =
                    if need_end_micro && seg.length_m - micro_s > interior_start + 1e-6 {
                        seg.length_m - micro_s
                    } else {
                        seg.length_m
                    };
                let span = interior_end - interior_start;
                let mut last_s = interior_start;
                if span > 1e-7 {
                    let n = (ceil(span / max_step) as usize).clamp(1, MAX_SAMPLES_PER_SEG);
                    let ds = span / (n as f64);
                    let dth = omega * ds;
                    let (sd, cd) = sincos_small(dth);
                    for k in 1..=n {
                        let next_c = ct * cd - st * sd;
                        let next_s = st * cd + ct * sd;
                        ct = next_c;
                        st = next_s;
                        let s_val = interior_start + (k as f64) * ds;
                        push_xy(
                            cx + sign * r * st,
                            cy - sign * r * ct,
                            s_acc + s_val,
                            seg.reverse,
                        );
                        last_s = s_val;
                    }
                }
                let end_th = cur_pose.heading_rad + omega * seg.length_m;
                let (end_c, end_s) = if last_s < seg.length_m - 1e-7 {
                    let (se, ce) = sincos_small(omega * (seg.length_m - last_s));
                    (ct * ce - st * se, st * ce + ct * se)
                } else {
                    (ct, st)
                };
                let end_x = cx + sign * r * end_s;
                let end_y = cy - sign * r * end_c;
                if last_s < seg.length_m - 1e-7 {
                    push_xy(end_x, end_y, s_acc + seg.length_m, seg.reverse);
                }
                cur_pose = Pose2D {
                    x_m: end_x,
                    y_m: end_y,
                    heading_rad: wrap_angle(end_th),
                };
                cur_c = end_c;
                cur_s = end_s;
            }
        }
        s_acc += seg.length_m;
    }

    (total_len, cur_pose)
}

#[inline(always)]
fn fill_waypoint_z(
    waypoints: &mut [[f64; 3]],
    exit_z_m: f64,
    entry_z_m: f64,
    total_len: f64,
    dem: Option<&DemGrid>,
) {
    let n = waypoints.len();
    if n == 0 {
        return;
    }
    waypoints[0][2] = exit_z_m;
    if n == 1 {
        return;
    }
    waypoints[n - 1][2] = entry_z_m;
    if n <= 2 {
        return;
    }
    if let Some(grid) = dem {
        let oe = grid.origin_east_m;
        let on = grid.origin_north_m;
        let mut i = 1usize;
        while i + 8 < n {
            let rx = [
                (waypoints[i][0] - oe) as f32,
                (waypoints[i + 1][0] - oe) as f32,
                (waypoints[i + 2][0] - oe) as f32,
                (waypoints[i + 3][0] - oe) as f32,
                (waypoints[i + 4][0] - oe) as f32,
                (waypoints[i + 5][0] - oe) as f32,
                (waypoints[i + 6][0] - oe) as f32,
                (waypoints[i + 7][0] - oe) as f32,
            ];
            let ry = [
                (waypoints[i][1] - on) as f32,
                (waypoints[i + 1][1] - on) as f32,
                (waypoints[i + 2][1] - on) as f32,
                (waypoints[i + 3][1] - on) as f32,
                (waypoints[i + 4][1] - on) as f32,
                (waypoints[i + 5][1] - on) as f32,
                (waypoints[i + 6][1] - on) as f32,
                (waypoints[i + 7][1] - on) as f32,
            ];
            let zs = grid.sample_elevation_x8_f32(rx, ry);
            for lane in 0..8 {
                waypoints[i + lane][2] = zs[lane] as f64;
            }
            i += 8;
        }
        while i + 4 < n {
            let rx = [
                (waypoints[i][0] - oe) as f32,
                (waypoints[i + 1][0] - oe) as f32,
                (waypoints[i + 2][0] - oe) as f32,
                (waypoints[i + 3][0] - oe) as f32,
            ];
            let ry = [
                (waypoints[i][1] - on) as f32,
                (waypoints[i + 1][1] - on) as f32,
                (waypoints[i + 2][1] - on) as f32,
                (waypoints[i + 3][1] - on) as f32,
            ];
            let zs = grid.sample_elevation_x4_f32(rx, ry);
            waypoints[i][2] = zs[0] as f64;
            waypoints[i + 1][2] = zs[1] as f64;
            waypoints[i + 2][2] = zs[2] as f64;
            waypoints[i + 3][2] = zs[3] as f64;
            i += 4;
        }
        while i < n - 1 {
            let (z, _, _) = grid.sample_elev_and_grad_f32(
                (waypoints[i][0] - oe) as f32,
                (waypoints[i][1] - on) as f32,
            );
            waypoints[i][2] = z as f64;
            i += 1;
        }
    } else if total_len > 1e-9 {
        let inv_tl = 1.0 / total_len;
        let dz = entry_z_m - exit_z_m;
        for wp in &mut waypoints[1..n - 1] {
            let frac = (wp[2] * inv_tl).clamp(0.0, 1.0);
            wp[2] = exit_z_m + frac * dz;
        }
    } else {
        for wp in &mut waypoints[1..n - 1] {
            wp[2] = exit_z_m;
        }
    }
}

fn generate_dubins_csc(start: Pose2D, goal: Pose2D, r: f64, out: &mut CandBuf) {
    out.clear();
    let dx = goal.x_m - start.x_m;
    let dy = goal.y_m - start.y_m;
    let dist = sqrt(dx * dx + dy * dy);
    let d = dist / r;
    let phi = if dist > 1e-12 {
        atan2(dy, dx)
    } else {
        start.heading_rad
    };
    let alpha = wrap_angle_2pi(start.heading_rad - phi);
    let beta = wrap_angle_2pi(goal.heading_rad - phi);
    let sa = sin(alpha);
    let sb = sin(beta);
    let ca = cos(alpha);
    let cb = cos(beta);
    let cab = cos(alpha - beta);

    // LSL
    let tmp = 2.0 + d * d - 2.0 * cab + 2.0 * d * (sa - sb);
    if tmp >= 0.0 {
        let p = sqrt(tmp);
        let theta = atan2(cb - ca, d + sa - sb);
        let t = wrap_angle_2pi(-alpha + theta);
        let q = wrap_angle_2pi(beta - theta);
        let segs = [
            MotionSegment {
                kind: MotionKind::LeftArc,
                length_m: t * r,
                reverse: false,
            },
            MotionSegment {
                kind: MotionKind::Straight,
                length_m: p * r,
                reverse: false,
            },
            MotionSegment {
                kind: MotionKind::LeftArc,
                length_m: q * r,
                reverse: false,
            },
        ];
        out.push(TurnKind::DubinsLsl, segs);
    }

    // RSR
    let tmp = 2.0 + d * d - 2.0 * cab + 2.0 * d * (sb - sa);
    if tmp >= 0.0 {
        let p = sqrt(tmp);
        let theta = atan2(ca - cb, d - sa + sb);
        let t = wrap_angle_2pi(alpha - theta);
        let q = wrap_angle_2pi(-beta + theta);
        let segs = [
            MotionSegment {
                kind: MotionKind::RightArc,
                length_m: t * r,
                reverse: false,
            },
            MotionSegment {
                kind: MotionKind::Straight,
                length_m: p * r,
                reverse: false,
            },
            MotionSegment {
                kind: MotionKind::RightArc,
                length_m: q * r,
                reverse: false,
            },
        ];
        out.push(TurnKind::DubinsRsr, segs);
    }

    // LSR
    let tmp = -2.0 + d * d + 2.0 * cab + 2.0 * d * (sa + sb);
    if tmp >= 0.0 {
        let p = sqrt(tmp);
        let theta = atan2(-ca - cb, d + sa + sb) - atan2(-2.0, p);
        let t = wrap_angle_2pi(-alpha + theta);
        let q = wrap_angle_2pi(-beta + theta);
        let segs = [
            MotionSegment {
                kind: MotionKind::LeftArc,
                length_m: t * r,
                reverse: false,
            },
            MotionSegment {
                kind: MotionKind::Straight,
                length_m: p * r,
                reverse: false,
            },
            MotionSegment {
                kind: MotionKind::RightArc,
                length_m: q * r,
                reverse: false,
            },
        ];
        out.push(TurnKind::DubinsLsr, segs);
    }

    // RSL
    let tmp = -2.0 + d * d + 2.0 * cab - 2.0 * d * (sa + sb);
    if tmp >= 0.0 {
        let p = sqrt(tmp);
        let theta = atan2(ca + cb, d - sa - sb) - atan2(2.0, p);
        let t = wrap_angle_2pi(alpha - theta);
        let q = wrap_angle_2pi(beta - theta);
        let segs = [
            MotionSegment {
                kind: MotionKind::RightArc,
                length_m: t * r,
                reverse: false,
            },
            MotionSegment {
                kind: MotionKind::Straight,
                length_m: p * r,
                reverse: false,
            },
            MotionSegment {
                kind: MotionKind::LeftArc,
                length_m: q * r,
                reverse: false,
            },
        ];
        out.push(TurnKind::DubinsRsl, segs);
    }
}

fn generate_omega_ccc(start: Pose2D, goal: Pose2D, r: f64, out: &mut CandBuf) {
    out.clear();

    // LRL: C1 = left(start), C3 = left(goal), C2 tangent right circle
    let c1 = left_center(start, r);
    let c3 = left_center(goal, r);
    let vx = c3[0] - c1[0];
    let vy = c3[1] - c1[1];
    let dist = sqrt(vx * vx + vy * vy);
    if dist > 1e-6 && dist < 4.0 * r - 1e-6 {
        let h2 = 4.0 * r * r - 0.25 * dist * dist;
        if h2 >= 0.0 {
            let h = sqrt(h2);
            let ux = vx / dist;
            let uy = vy / dist;
            let mx = 0.5 * (c1[0] + c3[0]);
            let my = 0.5 * (c1[1] + c3[1]);
            for sign in [-1.0_f64, 1.0_f64] {
                let c2 = [mx + sign * h * (-uy), my + sign * h * ux];
                let t1 = [0.5 * (c1[0] + c2[0]), 0.5 * (c1[1] + c2[1])];
                let t2 = [0.5 * (c2[0] + c3[0]), 0.5 * (c2[1] + c3[1])];
                let a1 = ccw_angle_diff(
                    atan2(start.y_m - c1[1], start.x_m - c1[0]),
                    atan2(t1[1] - c1[1], t1[0] - c1[0]),
                );
                let a2 = cw_angle_diff(
                    atan2(t1[1] - c2[1], t1[0] - c2[0]),
                    atan2(t2[1] - c2[1], t2[0] - c2[0]),
                );
                let a3 = ccw_angle_diff(
                    atan2(t2[1] - c3[1], t2[0] - c3[0]),
                    atan2(goal.y_m - c3[1], goal.x_m - c3[0]),
                );
                let segs = [
                    MotionSegment {
                        kind: MotionKind::LeftArc,
                        length_m: a1 * r,
                        reverse: false,
                    },
                    MotionSegment {
                        kind: MotionKind::RightArc,
                        length_m: a2 * r,
                        reverse: false,
                    },
                    MotionSegment {
                        kind: MotionKind::LeftArc,
                        length_m: a3 * r,
                        reverse: false,
                    },
                ];
                out.push(TurnKind::OmegaBulb, segs);
            }
        }
    }

    // RLR: C1 = right(start), C3 = right(goal), C2 tangent left circle
    let c1 = right_center(start, r);
    let c3 = right_center(goal, r);
    let vx = c3[0] - c1[0];
    let vy = c3[1] - c1[1];
    let dist = sqrt(vx * vx + vy * vy);
    if dist > 1e-6 && dist < 4.0 * r - 1e-6 {
        let h2 = 4.0 * r * r - 0.25 * dist * dist;
        if h2 >= 0.0 {
            let h = sqrt(h2);
            let ux = vx / dist;
            let uy = vy / dist;
            let mx = 0.5 * (c1[0] + c3[0]);
            let my = 0.5 * (c1[1] + c3[1]);
            for sign in [-1.0_f64, 1.0_f64] {
                let c2 = [mx + sign * h * (-uy), my + sign * h * ux];
                let t1 = [0.5 * (c1[0] + c2[0]), 0.5 * (c1[1] + c2[1])];
                let t2 = [0.5 * (c2[0] + c3[0]), 0.5 * (c2[1] + c3[1])];
                let a1 = cw_angle_diff(
                    atan2(start.y_m - c1[1], start.x_m - c1[0]),
                    atan2(t1[1] - c1[1], t1[0] - c1[0]),
                );
                let a2 = ccw_angle_diff(
                    atan2(t1[1] - c2[1], t1[0] - c2[0]),
                    atan2(t2[1] - c2[1], t2[0] - c2[0]),
                );
                let a3 = cw_angle_diff(
                    atan2(t2[1] - c3[1], t2[0] - c3[0]),
                    atan2(goal.y_m - c3[1], goal.x_m - c3[0]),
                );
                let segs = [
                    MotionSegment {
                        kind: MotionKind::RightArc,
                        length_m: a1 * r,
                        reverse: false,
                    },
                    MotionSegment {
                        kind: MotionKind::LeftArc,
                        length_m: a2 * r,
                        reverse: false,
                    },
                    MotionSegment {
                        kind: MotionKind::RightArc,
                        length_m: a3 * r,
                        reverse: false,
                    },
                ];
                out.push(TurnKind::OmegaBulb, segs);
            }
        }
    }
}

/// Generates Reeds-Shepp 3-point fishtail K-turn candidates (`C+ | S- | C+`) into a stack buffer.
fn generate_fishtail_k_turns(start: Pose2D, goal: Pose2D, r: f64, out: &mut CandBuf) {
    out.clear();
    let mut fallback = CandBuf::new();
    let min_rev_leg = 0.75 * r;

    // R+ | S- | R+
    {
        let c1 = right_center(start, r);
        let c3 = right_center(goal, r);
        let vx = c3[0] - c1[0];
        let vy = c3[1] - c1[1];
        let len = sqrt(vx * vx + vy * vy);
        if len > 1e-6 {
            let phi = atan2(vy, vx);
            let psi = wrap_angle(phi + PI);
            let a1 = cw_angle_diff(start.heading_rad, psi);
            let a3 = cw_angle_diff(psi, goal.heading_rad);
            let segs = [
                MotionSegment {
                    kind: MotionKind::RightArc,
                    length_m: a1 * r,
                    reverse: false,
                },
                MotionSegment {
                    kind: MotionKind::Straight,
                    length_m: len,
                    reverse: true,
                },
                MotionSegment {
                    kind: MotionKind::RightArc,
                    length_m: a3 * r,
                    reverse: false,
                },
            ];
            if candidate_matches_goal(start, goal, &segs, r) {
                if len >= min_rev_leg {
                    out.push(TurnKind::FishtailKTurn, segs);
                } else {
                    fallback.push(TurnKind::FishtailKTurn, segs);
                }
            }
        }
    }

    // L+ | S- | L+
    {
        let c1 = left_center(start, r);
        let c3 = left_center(goal, r);
        let vx = c3[0] - c1[0];
        let vy = c3[1] - c1[1];
        let len = sqrt(vx * vx + vy * vy);
        if len > 1e-6 {
            let phi = atan2(vy, vx);
            let psi = wrap_angle(phi + PI);
            let a1 = ccw_angle_diff(start.heading_rad, psi);
            let a3 = ccw_angle_diff(psi, goal.heading_rad);
            let segs = [
                MotionSegment {
                    kind: MotionKind::LeftArc,
                    length_m: a1 * r,
                    reverse: false,
                },
                MotionSegment {
                    kind: MotionKind::Straight,
                    length_m: len,
                    reverse: true,
                },
                MotionSegment {
                    kind: MotionKind::LeftArc,
                    length_m: a3 * r,
                    reverse: false,
                },
            ];
            if candidate_matches_goal(start, goal, &segs, r) {
                if len >= min_rev_leg {
                    out.push(TurnKind::FishtailKTurn, segs);
                } else {
                    fallback.push(TurnKind::FishtailKTurn, segs);
                }
            }
        }
    }

    // R+ | S- | L+
    {
        let c1 = right_center(start, r);
        let c3 = left_center(goal, r);
        let vx = c3[0] - c1[0];
        let vy = c3[1] - c1[1];
        let dist = sqrt(vx * vx + vy * vy);
        if dist >= 2.0 * r + 1e-6 {
            let phi = atan2(vy, vx);
            let beta = acos((2.0 * r / dist).clamp(-1.0, 1.0));
            let s_len = sqrt((dist * dist - 4.0 * r * r).max(0.0));
            for psi_cand in [
                wrap_angle(phi + PI + (PI * 0.5 - beta)),
                wrap_angle(phi + PI - (PI * 0.5 - beta)),
            ] {
                let a1 = cw_angle_diff(start.heading_rad, psi_cand);
                let a3 = ccw_angle_diff(psi_cand, goal.heading_rad);
                let segs = [
                    MotionSegment {
                        kind: MotionKind::RightArc,
                        length_m: a1 * r,
                        reverse: false,
                    },
                    MotionSegment {
                        kind: MotionKind::Straight,
                        length_m: s_len,
                        reverse: true,
                    },
                    MotionSegment {
                        kind: MotionKind::LeftArc,
                        length_m: a3 * r,
                        reverse: false,
                    },
                ];
                if candidate_matches_goal(start, goal, &segs, r) {
                    if s_len >= min_rev_leg {
                        out.push(TurnKind::FishtailKTurn, segs);
                    } else {
                        fallback.push(TurnKind::FishtailKTurn, segs);
                    }
                }
            }
        }
    }

    // L+ | S- | R+
    {
        let c1 = left_center(start, r);
        let c3 = right_center(goal, r);
        let vx = c3[0] - c1[0];
        let vy = c3[1] - c1[1];
        let dist = sqrt(vx * vx + vy * vy);
        if dist >= 2.0 * r + 1e-6 {
            let phi = atan2(vy, vx);
            let beta = acos((2.0 * r / dist).clamp(-1.0, 1.0));
            let s_len = sqrt((dist * dist - 4.0 * r * r).max(0.0));
            for psi_cand in [
                wrap_angle(phi + PI + (PI * 0.5 - beta)),
                wrap_angle(phi + PI - (PI * 0.5 - beta)),
            ] {
                let a1 = ccw_angle_diff(start.heading_rad, psi_cand);
                let a3 = cw_angle_diff(psi_cand, goal.heading_rad);
                let segs = [
                    MotionSegment {
                        kind: MotionKind::LeftArc,
                        length_m: a1 * r,
                        reverse: false,
                    },
                    MotionSegment {
                        kind: MotionKind::Straight,
                        length_m: s_len,
                        reverse: true,
                    },
                    MotionSegment {
                        kind: MotionKind::RightArc,
                        length_m: a3 * r,
                        reverse: false,
                    },
                ];
                if candidate_matches_goal(start, goal, &segs, r) {
                    if s_len >= min_rev_leg {
                        out.push(TurnKind::FishtailKTurn, segs);
                    } else {
                        fallback.push(TurnKind::FishtailKTurn, segs);
                    }
                }
            }
        }
    }

    if out.len == 0 {
        *out = fallback;
    }
}

/// Mutable accumulator state for the register-streaming 8-wide relative-`f32` turn evaluator.
struct StreamTurnState {
    prev_x: f32,
    prev_y: f32,
    prev_z: f32,
    prev_gx: f32,
    prev_gy: f32,
    total_dist: f64,
    total_dur: f64,
    total_wh: f64,
    max_long: f32,
    max_cross: f32,
}

/// Constant parameters hoisted once per turn for `flush_turn_chunk_8` / `flush_turn_chunk_4`.
#[derive(Clone, Copy)]
struct StreamTurnCtx {
    rx0: f32,
    rx1: f32,
    ry0: f32,
    ry1: f32,
    c_rr: f32,
    inv_v: f32,
    inv_drive: f32,
    regen: f32,
    aux: f32,
    mg_v: f32,
    max_long_lim: f32,
    max_cross_lim: f32,
    inv_3600: f32,
    inv_tl: f32,
    z_ref: f64,
    ez0: f32,
    ez1: f32,
    dz_tot: f32,
    max_long_pct: f32,
    max_cross_pct: f32,
}

/// Always-inlined 8-wide relative-`f32` chunk evaluator (single 256-bit `ymm` vector under
/// runtime AVX2 dispatch, two pipelined 128-bit `xmm` vectors under baseline SSE2).
#[inline(always)]
fn flush_turn_chunk_8(
    bx: [f32; 8],
    by: [f32; 8],
    bs: [f32; 8],
    is_final_last: bool,
    ctx: &StreamTurnCtx,
    dem: Option<&DemGrid>,
    st: &mut StreamTurnState,
) -> Result<(), SegmentHazard> {
    let mut inside = true;
    for l in 0..8 {
        inside &= bx[l] >= ctx.rx0 && bx[l] <= ctx.rx1 && by[l] >= ctx.ry0 && by[l] <= ctx.ry1;
    }
    if !inside {
        return Err(SegmentHazard::SlopeExceeded {
            long_slope_pct: f32::NAN,
            max_long_slope_pct: ctx.max_long_pct,
            cross_slope_pct: f32::NAN,
            max_cross_slope_pct: ctx.max_cross_pct,
        });
    }

    let has_dem = dem.is_some();
    let (mut zs, gxs, gys) = if let Some(grid) = dem {
        let (mut gz, gx, gy) = grid.sample_elev_and_grad_x8_f32(bx, by);
        for z in &mut gz {
            *z = (*z as f64 - ctx.z_ref) as f32;
        }
        (gz, gx, gy)
    } else {
        let mut lz = [ctx.ez0; 8];
        if ctx.inv_tl > 0.0 {
            for l in 0..8 {
                lz[l] = ctx.ez0 + (bs[l] * ctx.inv_tl).clamp(0.0, 1.0) * ctx.dz_tot;
            }
        }
        (lz, [0.0; 8], [0.0; 8])
    };
    if is_final_last {
        zs[7] = ctx.ez1;
    }

    let px = [st.prev_x, bx[0], bx[1], bx[2], bx[3], bx[4], bx[5], bx[6]];
    let py = [st.prev_y, by[0], by[1], by[2], by[3], by[4], by[5], by[6]];
    let pz = [st.prev_z, zs[0], zs[1], zs[2], zs[3], zs[4], zs[5], zs[6]];
    let pgx = [
        st.prev_gx, gxs[0], gxs[1], gxs[2], gxs[3], gxs[4], gxs[5], gxs[6],
    ];
    let pgy = [
        st.prev_gy, gys[0], gys[1], gys[2], gys[3], gys[4], gys[5], gys[6],
    ];

    let mut dxs = [0.0_f32; 8];
    let mut dys = [0.0_f32; 8];
    let mut dzs = [0.0_f32; 8];
    let mut horiz2 = [0.0_f32; 8];
    let mut len2 = [0.0_f32; 8];
    for l in 0..8 {
        let dx = bx[l] - px[l];
        let dy = by[l] - py[l];
        let dz = zs[l] - pz[l];
        dxs[l] = dx;
        dys[l] = dy;
        dzs[l] = dz;
        let h2 = dx * dx + dy * dy;
        horiz2[l] = h2;
        len2[l] = h2 + dz * dz;
    }
    let ds_horiz = sqrt_x8_f32(horiz2);
    let dss = sqrt_x8_f32(len2);

    let mut flag = false;
    let mut l_wh = [0.0_f32; 8];
    let mut l_al = [0.0_f32; 8];
    let mut l_ac = [0.0_f32; 8];
    for l in 0..8 {
        let s = dss[l];
        let sh = ds_horiz[l];
        let inv_h = 1.0_f32 / sh;
        let gx = 0.5_f32 * (pgx[l] + gxs[l]);
        let gy = 0.5_f32 * (pgy[l] + gys[l]);
        let cross_pct = if has_dem {
            100.0_f32 * (gx * (-dys[l] * inv_h) + gy * (dxs[l] * inv_h))
        } else {
            0.0
        };
        let abs_c = fabs_f32(cross_pct);
        let abs_l = fabs_f32(100.0_f32 * dzs[l] * inv_h);
        let ok = (sh > 1e-6)
            & (s > 1e-6)
            & (abs_l <= ctx.max_long_lim)
            & (abs_c <= ctx.max_cross_lim);
        flag |= !ok;
        let inv_s = 1.0_f32 / s;
        let p_mech = ctx.mg_v * (ctx.c_rr * (sh * inv_s) + (dzs[l] * inv_s));
        let p_drive = if p_mech >= 0.0 {
            p_mech * ctx.inv_drive
        } else {
            p_mech * ctx.regen
        };
        l_wh[l] = (p_drive + ctx.aux).max(0.0) * (s * ctx.inv_v) * ctx.inv_3600;
        l_al[l] = abs_l;
        l_ac[l] = abs_c;
    }

    if flag {
        for l in 0..8 {
            let s = dss[l];
            let sh = ds_horiz[l];
            let cross_pct = if sh > 1e-6 && has_dem {
                let gx = 0.5_f32 * (pgx[l] + gxs[l]);
                let gy = 0.5_f32 * (pgy[l] + gys[l]);
                100.0_f32 * (gx * (-dys[l] / sh) + gy * (dxs[l] / sh))
            } else {
                0.0
            };
            let abs_c = fabs_f32(cross_pct);
            if s <= 1e-6 {
                if abs_c > ctx.max_cross_lim {
                    return Err(SegmentHazard::SlopeExceeded {
                        long_slope_pct: 0.0,
                        max_long_slope_pct: ctx.max_long_pct,
                        cross_slope_pct: cross_pct,
                        max_cross_slope_pct: ctx.max_cross_pct,
                    });
                }
                if abs_c > st.max_cross {
                    st.max_cross = abs_c;
                }
                continue;
            }
            let long_pct = if sh > 1e-6 {
                100.0_f32 * dzs[l] / sh
            } else {
                f32::INFINITY
            };
            let abs_l = fabs_f32(long_pct);
            if abs_l > ctx.max_long_lim || abs_c > ctx.max_cross_lim {
                return Err(SegmentHazard::SlopeExceeded {
                    long_slope_pct: long_pct,
                    max_long_slope_pct: ctx.max_long_pct,
                    cross_slope_pct: cross_pct,
                    max_cross_slope_pct: ctx.max_cross_pct,
                });
            }
            let inv_s = 1.0_f32 / s;
            let p_mech = ctx.mg_v * (ctx.c_rr * (sh * inv_s) + (dzs[l] * inv_s));
            let p_drive = if p_mech >= 0.0 {
                p_mech * ctx.inv_drive
            } else {
                p_mech * ctx.regen
            };
            let dur = s * ctx.inv_v;
            st.total_dist += s as f64;
            st.total_dur += dur as f64;
            st.total_wh += ((p_drive + ctx.aux).max(0.0) * dur * ctx.inv_3600) as f64;
            if abs_l > st.max_long {
                st.max_long = abs_l;
            }
            if abs_c > st.max_cross {
                st.max_cross = abs_c;
            }
        }
    } else {
        let s_sum = ((dss[0] + dss[1]) + (dss[2] + dss[3]))
            + ((dss[4] + dss[5]) + (dss[6] + dss[7]));
        let w_sum = ((l_wh[0] + l_wh[1]) + (l_wh[2] + l_wh[3]))
            + ((l_wh[4] + l_wh[5]) + (l_wh[6] + l_wh[7]));
        st.total_dist += s_sum as f64;
        st.total_dur += (s_sum * ctx.inv_v) as f64;
        st.total_wh += w_sum as f64;
        let ml = l_al[0]
            .max(l_al[1])
            .max(l_al[2].max(l_al[3]))
            .max(l_al[4].max(l_al[5]).max(l_al[6].max(l_al[7])));
        let mc = l_ac[0]
            .max(l_ac[1])
            .max(l_ac[2].max(l_ac[3]))
            .max(l_ac[4].max(l_ac[5]).max(l_ac[6].max(l_ac[7])));
        if ml > st.max_long {
            st.max_long = ml;
        }
        if mc > st.max_cross {
            st.max_cross = mc;
        }
    }

    st.prev_x = bx[7];
    st.prev_y = by[7];
    st.prev_z = zs[7];
    st.prev_gx = gxs[7];
    st.prev_gy = gys[7];
    Ok(())
}

/// Always-inlined 4-wide relative-`f32` tail chunk evaluator.
#[inline(always)]
fn flush_turn_chunk_4(
    bx: [f32; 4],
    by: [f32; 4],
    bs: [f32; 4],
    is_final_last: bool,
    ctx: &StreamTurnCtx,
    dem: Option<&DemGrid>,
    st: &mut StreamTurnState,
) -> Result<(), SegmentHazard> {
    let mut inside = true;
    for l in 0..4 {
        inside &= bx[l] >= ctx.rx0 && bx[l] <= ctx.rx1 && by[l] >= ctx.ry0 && by[l] <= ctx.ry1;
    }
    if !inside {
        return Err(SegmentHazard::SlopeExceeded {
            long_slope_pct: f32::NAN,
            max_long_slope_pct: ctx.max_long_pct,
            cross_slope_pct: f32::NAN,
            max_cross_slope_pct: ctx.max_cross_pct,
        });
    }

    let has_dem = dem.is_some();
    let (mut zs, gxs, gys) = if let Some(grid) = dem {
        let (mut gz, gx, gy) = grid.sample_elev_and_grad_x4_f32(bx, by);
        for z in &mut gz {
            *z = (*z as f64 - ctx.z_ref) as f32;
        }
        (gz, gx, gy)
    } else {
        let mut lz = [ctx.ez0; 4];
        if ctx.inv_tl > 0.0 {
            for l in 0..4 {
                lz[l] = ctx.ez0 + (bs[l] * ctx.inv_tl).clamp(0.0, 1.0) * ctx.dz_tot;
            }
        }
        (lz, [0.0; 4], [0.0; 4])
    };
    if is_final_last {
        zs[3] = ctx.ez1;
    }

    let px = [st.prev_x, bx[0], bx[1], bx[2]];
    let py = [st.prev_y, by[0], by[1], by[2]];
    let pz = [st.prev_z, zs[0], zs[1], zs[2]];
    let pgx = [st.prev_gx, gxs[0], gxs[1], gxs[2]];
    let pgy = [st.prev_gy, gys[0], gys[1], gys[2]];

    let mut dxs = [0.0_f32; 4];
    let mut dys = [0.0_f32; 4];
    let mut dzs = [0.0_f32; 4];
    let mut horiz2 = [0.0_f32; 4];
    let mut len2 = [0.0_f32; 4];
    for l in 0..4 {
        let dx = bx[l] - px[l];
        let dy = by[l] - py[l];
        let dz = zs[l] - pz[l];
        dxs[l] = dx;
        dys[l] = dy;
        dzs[l] = dz;
        let h2 = dx * dx + dy * dy;
        horiz2[l] = h2;
        len2[l] = h2 + dz * dz;
    }
    let ds_horiz = sqrt_x4_f32(horiz2);
    let dss = sqrt_x4_f32(len2);

    let mut flag = false;
    let mut l_wh = [0.0_f32; 4];
    let mut l_al = [0.0_f32; 4];
    let mut l_ac = [0.0_f32; 4];
    for l in 0..4 {
        let s = dss[l];
        let sh = ds_horiz[l];
        let inv_h = 1.0_f32 / sh;
        let gx = 0.5_f32 * (pgx[l] + gxs[l]);
        let gy = 0.5_f32 * (pgy[l] + gys[l]);
        let cross_pct = if has_dem {
            100.0_f32 * (gx * (-dys[l] * inv_h) + gy * (dxs[l] * inv_h))
        } else {
            0.0
        };
        let abs_c = fabs_f32(cross_pct);
        let abs_l = fabs_f32(100.0_f32 * dzs[l] * inv_h);
        let ok = (sh > 1e-6)
            & (s > 1e-6)
            & (abs_l <= ctx.max_long_lim)
            & (abs_c <= ctx.max_cross_lim);
        flag |= !ok;
        let inv_s = 1.0_f32 / s;
        let p_mech = ctx.mg_v * (ctx.c_rr * (sh * inv_s) + (dzs[l] * inv_s));
        let p_drive = if p_mech >= 0.0 {
            p_mech * ctx.inv_drive
        } else {
            p_mech * ctx.regen
        };
        l_wh[l] = (p_drive + ctx.aux).max(0.0) * (s * ctx.inv_v) * ctx.inv_3600;
        l_al[l] = abs_l;
        l_ac[l] = abs_c;
    }

    if flag {
        for l in 0..4 {
            let s = dss[l];
            let sh = ds_horiz[l];
            let cross_pct = if sh > 1e-6 && has_dem {
                let gx = 0.5_f32 * (pgx[l] + gxs[l]);
                let gy = 0.5_f32 * (pgy[l] + gys[l]);
                100.0_f32 * (gx * (-dys[l] / sh) + gy * (dxs[l] / sh))
            } else {
                0.0
            };
            let abs_c = fabs_f32(cross_pct);
            if s <= 1e-6 {
                if abs_c > ctx.max_cross_lim {
                    return Err(SegmentHazard::SlopeExceeded {
                        long_slope_pct: 0.0,
                        max_long_slope_pct: ctx.max_long_pct,
                        cross_slope_pct: cross_pct,
                        max_cross_slope_pct: ctx.max_cross_pct,
                    });
                }
                if abs_c > st.max_cross {
                    st.max_cross = abs_c;
                }
                continue;
            }
            let long_pct = if sh > 1e-6 {
                100.0_f32 * dzs[l] / sh
            } else {
                f32::INFINITY
            };
            let abs_l = fabs_f32(long_pct);
            if abs_l > ctx.max_long_lim || abs_c > ctx.max_cross_lim {
                return Err(SegmentHazard::SlopeExceeded {
                    long_slope_pct: long_pct,
                    max_long_slope_pct: ctx.max_long_pct,
                    cross_slope_pct: cross_pct,
                    max_cross_slope_pct: ctx.max_cross_pct,
                });
            }
            let inv_s = 1.0_f32 / s;
            let p_mech = ctx.mg_v * (ctx.c_rr * (sh * inv_s) + (dzs[l] * inv_s));
            let p_drive = if p_mech >= 0.0 {
                p_mech * ctx.inv_drive
            } else {
                p_mech * ctx.regen
            };
            let dur = s * ctx.inv_v;
            st.total_dist += s as f64;
            st.total_dur += dur as f64;
            st.total_wh += ((p_drive + ctx.aux).max(0.0) * dur * ctx.inv_3600) as f64;
            if abs_l > st.max_long {
                st.max_long = abs_l;
            }
            if abs_c > st.max_cross {
                st.max_cross = abs_c;
            }
        }
    } else {
        let s_sum = (dss[0] + dss[1]) + (dss[2] + dss[3]);
        st.total_dist += s_sum as f64;
        st.total_dur += (s_sum * ctx.inv_v) as f64;
        st.total_wh += ((l_wh[0] + l_wh[1]) + (l_wh[2] + l_wh[3])) as f64;
        let ml = l_al[0].max(l_al[1]).max(l_al[2].max(l_al[3]));
        let mc = l_ac[0].max(l_ac[1]).max(l_ac[2].max(l_ac[3]));
        if ml > st.max_long {
            st.max_long = ml;
        }
        if mc > st.max_cross {
            st.max_cross = mc;
        }
    }

    st.prev_x = bx[3];
    st.prev_y = by[3];
    st.prev_z = zs[3];
    st.prev_gx = gxs[3];
    st.prev_gy = gys[3];
    Ok(())
}

/// Evaluates a forward-only turn polyline in a single fused 8-wide relative-`f32` SIMD pass
/// without storing any waypoints (zero heap allocations, zero arena writes).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_forward_turn_streaming_f32(
    start: Pose2D,
    goal: Pose2D,
    exit_z_m: f64,
    entry_z_m: f64,
    segs: &[MotionSegment; 3],
    check_goal: bool,
    rect: [f64; 4],
    effective_clearance: f64,
    r: f64,
    step_m: f64,
    arc_cap_rad: f64,
    robot: &RobotProfile,
    dem: Option<&DemGrid>,
) -> Result<(f64, f64, f64, f64, f64), SegmentHazard> {
    let total_len: f64 = segs[0].length_m + segs[1].length_m + segs[2].length_m;
    let c = effective_clearance - 1e-6;
    let x0 = rect[0] + c;
    let x1 = rect[1] - c;
    let y0 = rect[2] + c;
    let y1 = rect[3] - c;

    let nan_hazard = || SegmentHazard::SlopeExceeded {
        long_slope_pct: f32::NAN,
        max_long_slope_pct: robot.max_long_slope_pct,
        cross_slope_pct: f32::NAN,
        max_cross_slope_pct: robot.max_cross_slope_pct,
    };

    if start.x_m < x0 || start.x_m > x1 || start.y_m < y0 || start.y_m > y1 {
        return Err(nan_hazard());
    }

    let (ox, oy) = dem.map_or((start.x_m, start.y_m), |g| {
        (g.origin_east_m, g.origin_north_m)
    });
    let v = robot.headland_speed_m_s.max(1e-6);
    let ctx = StreamTurnCtx {
        rx0: (x0 - ox) as f32,
        rx1: (x1 - ox) as f32,
        ry0: (y0 - oy) as f32,
        ry1: (y1 - oy) as f32,
        c_rr: robot.rolling_coeff,
        inv_v: 1.0_f32 / v,
        inv_drive: 1.0_f32 / robot.drive_efficiency,
        regen: robot.regen_efficiency,
        aux: robot.aux_power_w,
        mg_v: robot.mass_kg * (crate::types::GRAVITY_M_S2 as f32) * v,
        max_long_lim: robot.max_long_slope_pct + 1e-5,
        max_cross_lim: robot.max_cross_slope_pct + 1e-5,
        inv_3600: 1.0_f32 / 3600.0,
        inv_tl: if total_len > 1e-9 {
            (1.0 / total_len) as f32
        } else {
            0.0
        },
        z_ref: exit_z_m,
        ez0: 0.0_f32,
        ez1: (entry_z_m - exit_z_m) as f32,
        dz_tot: (entry_z_m - exit_z_m) as f32,
        max_long_pct: robot.max_long_slope_pct,
        max_cross_pct: robot.max_cross_slope_pct,
    };

    let init_x = (start.x_m - ox) as f32;
    let init_y = (start.y_m - oy) as f32;
    let (init_gx, init_gy) = if let Some(grid) = dem {
        let (_, gx, gy) = grid.sample_elev_and_grad_f32(init_x, init_y);
        (gx, gy)
    } else {
        (0.0_f32, 0.0_f32)
    };
    let mut state = StreamTurnState {
        prev_x: init_x,
        prev_y: init_y,
        prev_z: ctx.ez0,
        prev_gx: init_gx,
        prev_gy: init_gy,
        total_dist: 0.0,
        total_dur: 0.0,
        total_wh: 0.0,
        max_long: 0.0,
        max_cross: 0.0,
    };

    let mut buf_x = [0.0_f32; 8];
    let mut buf_y = [0.0_f32; 8];
    let mut buf_s = [0.0_f32; 8];
    let mut buf_len = 0usize;

    let mut first_active: Option<usize> = None;
    let mut last_active: Option<usize> = None;
    for (i, s) in segs.iter().enumerate() {
        if s.length_m > 1e-7 {
            if first_active.is_none() {
                first_active = Some(i);
            }
            last_active = Some(i);
        }
    }

    let mut cur_pose = start;
    let mut cur_c = cos(start.heading_rad);
    let mut cur_s = sin(start.heading_rad);
    let mut s_acc = 0.0_f64;
    let inv_r = 1.0 / r;
    let mut last_x = start.x_m;
    let mut last_y = start.y_m;

    macro_rules! push_pt {
        ($x:expr, $y:expr, $st:expr) => {{
            let px_v: f64 = $x;
            let py_v: f64 = $y;
            let dx_chk = px_v - last_x;
            let dy_chk = py_v - last_y;
            if dx_chk * dx_chk + dy_chk * dy_chk > 1e-14 {
                if buf_len == 8 {
                    flush_turn_chunk_8(buf_x, buf_y, buf_s, false, &ctx, dem, &mut state)?;
                    buf_len = 0;
                }
                buf_x[buf_len] = (px_v - ox) as f32;
                buf_y[buf_len] = (py_v - oy) as f32;
                buf_s[buf_len] = ($st) as f32;
                buf_len += 1;
                last_x = px_v;
                last_y = py_v;
            }
        }};
    }

    for (seg_idx, &seg) in segs.iter().enumerate() {
        if seg.length_m <= 1e-7 {
            continue;
        }
        let c0 = cur_c;
        let s0 = cur_s;

        match seg.kind {
            MotionKind::Straight => {
                let max_step = if seg.length_m > 20.0 {
                    (step_m * 4.0).clamp(2.0, 4.0)
                } else {
                    step_m.clamp(0.25, 2.5)
                };
                let n = (ceil(seg.length_m / max_step) as usize).clamp(1, MAX_SAMPLES_PER_SEG);
                let ds_step = seg.length_m / n as f64;
                let dx_step = c0 * ds_step;
                let dy_step = s0 * ds_step;
                for k in 1..=n {
                    let kf = k as f64;
                    push_pt!(
                        cur_pose.x_m + kf * dx_step,
                        cur_pose.y_m + kf * dy_step,
                        s_acc + kf * ds_step
                    );
                }
                cur_pose = Pose2D {
                    x_m: cur_pose.x_m + seg.length_m * c0,
                    y_m: cur_pose.y_m + seg.length_m * s0,
                    heading_rad: cur_pose.heading_rad,
                };
            }
            MotionKind::LeftArc | MotionKind::RightArc => {
                let sign = if matches!(seg.kind, MotionKind::LeftArc) {
                    1.0
                } else {
                    -1.0
                };
                let cx = cur_pose.x_m - sign * r * s0;
                let cy = cur_pose.y_m + sign * r * c0;
                let omega = sign * inv_r;
                let phi0 = cur_pose.heading_rad - sign * FRAC_PI_2;
                let sweep = omega * seg.length_m;
                if !HeadlandChecker::arc_inside_rect(cx, cy, r, phi0, sweep, x0, x1, y0, y1) {
                    return Err(nan_hazard());
                }

                let max_step = if arc_cap_rad > 0.0 {
                    step_m.clamp(0.15, 1.0).min(arc_cap_rad * r)
                } else {
                    -arc_cap_rad * r
                };
                let micro_s = (0.008 * r).min(0.25 * seg.length_m).max(1e-4);
                let need_start_micro = Some(seg_idx) == first_active && micro_s < seg.length_m;
                let need_end_micro = Some(seg_idx) == last_active && micro_s < seg.length_m;

                let (interior_start, mut ct, mut st) = if need_start_micro {
                    let (sm, cm) = sincos_small(omega * micro_s);
                    let c_m = c0 * cm - s0 * sm;
                    let s_m = s0 * cm + c0 * sm;
                    push_pt!(cx + sign * r * s_m, cy - sign * r * c_m, s_acc + micro_s);
                    (micro_s, c_m, s_m)
                } else {
                    (0.0, c0, s0)
                };
                let interior_end =
                    if need_end_micro && seg.length_m - micro_s > interior_start + 1e-6 {
                        seg.length_m - micro_s
                    } else {
                        seg.length_m
                    };
                let span = interior_end - interior_start;
                let mut last_s = interior_start;
                if span > 1e-7 {
                    let n = (ceil(span / max_step) as usize).clamp(1, MAX_SAMPLES_PER_SEG);
                    let ds = span / (n as f64);
                    let dth = omega * ds;
                    let (sd, cd) = sincos_small(dth);
                    for k in 1..=n {
                        let next_c = ct * cd - st * sd;
                        let next_s = st * cd + ct * sd;
                        ct = next_c;
                        st = next_s;
                        let s_val = interior_start + (k as f64) * ds;
                        push_pt!(cx + sign * r * st, cy - sign * r * ct, s_acc + s_val);
                        last_s = s_val;
                    }
                }
                let end_th = cur_pose.heading_rad + omega * seg.length_m;
                let (end_c, end_s) = if last_s < seg.length_m - 1e-7 {
                    let (se, ce) = sincos_small(omega * (seg.length_m - last_s));
                    (ct * ce - st * se, st * ce + ct * se)
                } else {
                    (ct, st)
                };
                let end_x = cx + sign * r * end_s;
                let end_y = cy - sign * r * end_c;
                if last_s < seg.length_m - 1e-7 {
                    push_pt!(end_x, end_y, s_acc + seg.length_m);
                }
                cur_pose = Pose2D {
                    x_m: end_x,
                    y_m: end_y,
                    heading_rad: wrap_angle(end_th),
                };
                cur_c = end_c;
                cur_s = end_s;
            }
        }
        s_acc += seg.length_m;
    }

    if check_goal {
        let dx = cur_pose.x_m - goal.x_m;
        let dy = cur_pose.y_m - goal.y_m;
        let ang_err = fabs(angle_diff(cur_pose.heading_rad, goal.heading_rad));
        if dx * dx + dy * dy > 1e-6 || ang_err > 1e-3 {
            return Err(nan_hazard());
        }
    }

    if buf_len == 8 {
        flush_turn_chunk_8(buf_x, buf_y, buf_s, true, &ctx, dem, &mut state)?;
    } else {
        let mut tail_start = 0usize;
        if buf_len >= 4 {
            flush_turn_chunk_4(
                [buf_x[0], buf_x[1], buf_x[2], buf_x[3]],
                [buf_y[0], buf_y[1], buf_y[2], buf_y[3]],
                [buf_s[0], buf_s[1], buf_s[2], buf_s[3]],
                buf_len == 4,
                &ctx,
                dem,
                &mut state,
            )?;
            tail_start = 4;
        }
        let has_dem = dem.is_some();
        for idx in tail_start..buf_len {
            let x = buf_x[idx];
            let y = buf_y[idx];
            if x < ctx.rx0 || x > ctx.rx1 || y < ctx.ry0 || y > ctx.ry1 {
                return Err(nan_hazard());
            }
            let is_last = idx + 1 == buf_len;
            let (z, gx_cur, gy_cur) = if let Some(grid) = dem {
                let (gz, gx, gy) = grid.sample_elev_and_grad_f32(x, y);
                (
                    if is_last {
                        ctx.ez1
                    } else {
                        (gz as f64 - ctx.z_ref) as f32
                    },
                    gx,
                    gy,
                )
            } else {
                let lz = if is_last {
                    ctx.ez1
                } else if ctx.inv_tl > 0.0 {
                    ctx.ez0 + (buf_s[idx] * ctx.inv_tl).clamp(0.0, 1.0) * ctx.dz_tot
                } else {
                    ctx.ez0
                };
                (lz, 0.0, 0.0)
            };
            let dx = x - state.prev_x;
            let dy = y - state.prev_y;
            let dz = z - state.prev_z;
            let sh = sqrt_f32(dx * dx + dy * dy);
            let s = sqrt_f32(sh * sh + dz * dz);
            let cross_pct = if sh > 1e-6 && has_dem {
                let gx = 0.5_f32 * (state.prev_gx + gx_cur);
                let gy = 0.5_f32 * (state.prev_gy + gy_cur);
                100.0_f32 * (gx * (-dy / sh) + gy * (dx / sh))
            } else {
                0.0
            };
            let abs_c = fabs_f32(cross_pct);
            if s <= 1e-6 {
                if abs_c > ctx.max_cross_lim {
                    return Err(SegmentHazard::SlopeExceeded {
                        long_slope_pct: 0.0,
                        max_long_slope_pct: ctx.max_long_pct,
                        cross_slope_pct: cross_pct,
                        max_cross_slope_pct: ctx.max_cross_pct,
                    });
                }
                if abs_c > state.max_cross {
                    state.max_cross = abs_c;
                }
            } else {
                let long_pct = if sh > 1e-6 {
                    100.0_f32 * dz / sh
                } else {
                    f32::INFINITY
                };
                let abs_l = fabs_f32(long_pct);
                if abs_l > ctx.max_long_lim || abs_c > ctx.max_cross_lim {
                    return Err(SegmentHazard::SlopeExceeded {
                        long_slope_pct: long_pct,
                        max_long_slope_pct: ctx.max_long_pct,
                        cross_slope_pct: cross_pct,
                        max_cross_slope_pct: ctx.max_cross_pct,
                    });
                }
                let inv_s = 1.0_f32 / s;
                let p_mech = ctx.mg_v * (ctx.c_rr * (sh * inv_s) + (dz * inv_s));
                let p_drive = if p_mech >= 0.0 {
                    p_mech * ctx.inv_drive
                } else {
                    p_mech * ctx.regen
                };
                let dur = s * ctx.inv_v;
                state.total_dist += s as f64;
                state.total_dur += dur as f64;
                state.total_wh += ((p_drive + ctx.aux).max(0.0) * dur * ctx.inv_3600) as f64;
                if abs_l > state.max_long {
                    state.max_long = abs_l;
                }
                if abs_c > state.max_cross {
                    state.max_cross = abs_c;
                }
            }
            state.prev_x = x;
            state.prev_y = y;
            state.prev_z = z;
            state.prev_gx = gx_cur;
            state.prev_gy = gy_cur;
        }
    }

    Ok((
        state.total_dist,
        state.total_dur,
        state.total_wh,
        state.max_long as f64,
        state.max_cross as f64,
    ))
}

/// Evaluates a forward-only turn polyline in a single fused 4-wide relative-`f32` DEM +
/// terramechanics pass (used for non-rectangular headland polygons and skid-steer turns).
/// `waypoints[k][2]` initially holds arc length `s` and is overwritten with exact elevation `z`.
#[inline(always)]
fn eval_forward_turn_fused(
    waypoints: &mut [[f64; 3]],
    exit_z_m: f64,
    entry_z_m: f64,
    total_len: f64,
    robot: &RobotProfile,
    dem: Option<&DemGrid>,
) -> Result<(f64, f64, f64, f64, f64), SegmentHazard> {
    let n = waypoints.len();
    if n < 2 {
        return Ok((0.0, 0.0, 0.0, 0.0, 0.0));
    }

    let c_rr = robot.rolling_coeff;
    let v = robot.headland_speed_m_s.max(1e-6);
    let inv_v = 1.0_f32 / v;
    let inv_drive = 1.0_f32 / robot.drive_efficiency;
    let regen = robot.regen_efficiency;
    let aux = robot.aux_power_w;
    let mg_v = robot.mass_kg * (crate::types::GRAVITY_M_S2 as f32) * v;
    let max_long_lim = robot.max_long_slope_pct + 1e-5;
    let max_cross_lim = robot.max_cross_slope_pct + 1e-5;
    let inv_3600 = 1.0_f32 / 3600.0;
    let has_dem = dem.is_some();
    let (ox, oy) = dem.map_or((waypoints[0][0], waypoints[0][1]), |g| {
        (g.origin_east_m, g.origin_north_m)
    });
    let inv_tl = if total_len > 1e-9 {
        (1.0 / total_len) as f32
    } else {
        0.0
    };
    let z_ref = exit_z_m;
    let ez0 = 0.0_f32;
    let ez1 = (entry_z_m - exit_z_m) as f32;
    let dz_tot = (entry_z_m - exit_z_m) as f32;

    let mut total_dist = 0.0_f64;
    let mut total_dur = 0.0_f64;
    let mut total_wh = 0.0_f64;
    let mut max_long = 0.0_f32;
    let mut max_cross = 0.0_f32;

    let mut prev_x = (waypoints[0][0] - ox) as f32;
    let mut prev_y = (waypoints[0][1] - oy) as f32;
    let mut prev_z = ez0;
    let (mut prev_gx, mut prev_gy) = if let Some(grid) = dem {
        let (_, gx, gy) = grid.sample_elev_and_grad_f32(prev_x, prev_y);
        (gx, gy)
    } else {
        (0.0_f32, 0.0_f32)
    };
    waypoints[0][2] = exit_z_m;

    let mut k = 1usize;
    while k + 3 < n {
        let mut xs = [0.0_f32; 4];
        let mut ys = [0.0_f32; 4];
        let mut ss = [0.0_f32; 4];
        for lane in 0..4 {
            let wp = waypoints[k + lane];
            xs[lane] = (wp[0] - ox) as f32;
            ys[lane] = (wp[1] - oy) as f32;
            ss[lane] = wp[2] as f32;
        }
        let (mut zs, gxs, gys) = if let Some(grid) = dem {
            let (mut gz, gx, gy) = grid.sample_elev_and_grad_x4_f32(xs, ys);
            for lane in 0..4 {
                waypoints[k + lane][2] = gz[lane] as f64;
                gz[lane] = (gz[lane] as f64 - z_ref) as f32;
            }
            (gz, gx, gy)
        } else {
            let mut lz = [ez0; 4];
            if inv_tl > 0.0 {
                for lane in 0..4 {
                    lz[lane] = ez0 + (ss[lane] * inv_tl).clamp(0.0, 1.0) * dz_tot;
                }
            }
            for lane in 0..4 {
                waypoints[k + lane][2] = exit_z_m + (lz[lane] as f64);
            }
            (lz, [0.0; 4], [0.0; 4])
        };
        if k + 3 == n - 1 {
            zs[3] = ez1;
            waypoints[k + 3][2] = entry_z_m;
        }

        let px = [prev_x, xs[0], xs[1], xs[2]];
        let py = [prev_y, ys[0], ys[1], ys[2]];
        let pz = [prev_z, zs[0], zs[1], zs[2]];
        let pgx = [prev_gx, gxs[0], gxs[1], gxs[2]];
        let pgy = [prev_gy, gys[0], gys[1], gys[2]];

        let mut dxs = [0.0_f32; 4];
        let mut dys = [0.0_f32; 4];
        let mut dzs = [0.0_f32; 4];
        let mut horiz2 = [0.0_f32; 4];
        let mut len2 = [0.0_f32; 4];
        for lane in 0..4 {
            let dx = xs[lane] - px[lane];
            let dy = ys[lane] - py[lane];
            let dz = zs[lane] - pz[lane];
            dxs[lane] = dx;
            dys[lane] = dy;
            dzs[lane] = dz;
            let h2 = dx * dx + dy * dy;
            horiz2[lane] = h2;
            len2[lane] = h2 + dz * dz;
        }
        let ds_horiz = sqrt_x4_f32(horiz2);
        let dss = sqrt_x4_f32(len2);

        let mut flag = false;
        let mut l_wh = [0.0_f32; 4];
        let mut l_al = [0.0_f32; 4];
        let mut l_ac = [0.0_f32; 4];
        for lane in 0..4 {
            let s = dss[lane];
            let sh = ds_horiz[lane];
            let inv_h = 1.0_f32 / sh;
            let gx = 0.5_f32 * (pgx[lane] + gxs[lane]);
            let gy = 0.5_f32 * (pgy[lane] + gys[lane]);
            let cross_pct = if has_dem {
                100.0_f32 * (gx * (-dys[lane] * inv_h) + gy * (dxs[lane] * inv_h))
            } else {
                0.0
            };
            let abs_c = fabs_f32(cross_pct);
            let abs_l = fabs_f32(100.0_f32 * dzs[lane] * inv_h);
            let ok = (sh > 1e-6)
                & (s > 1e-6)
                & (abs_l <= max_long_lim)
                & (abs_c <= max_cross_lim);
            flag |= !ok;
            let inv_s = 1.0_f32 / s;
            let p_mech = mg_v * (c_rr * (sh * inv_s) + (dzs[lane] * inv_s));
            let p_drive = if p_mech >= 0.0 {
                p_mech * inv_drive
            } else {
                p_mech * regen
            };
            l_wh[lane] = (p_drive + aux).max(0.0) * (s * inv_v) * inv_3600;
            l_al[lane] = abs_l;
            l_ac[lane] = abs_c;
        }
        if !flag {
            let s_sum = (dss[0] + dss[1]) + (dss[2] + dss[3]);
            total_dist += s_sum as f64;
            total_dur += (s_sum * inv_v) as f64;
            total_wh += ((l_wh[0] + l_wh[1]) + (l_wh[2] + l_wh[3])) as f64;
            let ml = l_al[0].max(l_al[1]).max(l_al[2].max(l_al[3]));
            let mc = l_ac[0].max(l_ac[1]).max(l_ac[2].max(l_ac[3]));
            if ml > max_long {
                max_long = ml;
            }
            if mc > max_cross {
                max_cross = mc;
            }
            prev_x = xs[3];
            prev_y = ys[3];
            prev_z = zs[3];
            prev_gx = gxs[3];
            prev_gy = gys[3];
            k += 4;
            continue;
        }

        for lane in 0..4 {
            let s = dss[lane];
            let sh = ds_horiz[lane];
            let cross_pct = if sh > 1e-6 && has_dem {
                let gx = 0.5_f32 * (pgx[lane] + gxs[lane]);
                let gy = 0.5_f32 * (pgy[lane] + gys[lane]);
                100.0_f32 * (gx * (-dys[lane] / sh) + gy * (dxs[lane] / sh))
            } else {
                0.0
            };
            let abs_c = fabs_f32(cross_pct);
            if s <= 1e-6 {
                if abs_c > max_cross_lim {
                    return Err(SegmentHazard::SlopeExceeded {
                        long_slope_pct: 0.0,
                        max_long_slope_pct: robot.max_long_slope_pct,
                        cross_slope_pct: cross_pct,
                        max_cross_slope_pct: robot.max_cross_slope_pct,
                    });
                }
                if abs_c > max_cross {
                    max_cross = abs_c;
                }
                continue;
            }
            let long_pct = if sh > 1e-6 {
                100.0_f32 * dzs[lane] / sh
            } else {
                f32::INFINITY
            };
            let abs_l = fabs_f32(long_pct);
            if abs_l > max_long_lim || abs_c > max_cross_lim {
                return Err(SegmentHazard::SlopeExceeded {
                    long_slope_pct: long_pct,
                    max_long_slope_pct: robot.max_long_slope_pct,
                    cross_slope_pct: cross_pct,
                    max_cross_slope_pct: robot.max_cross_slope_pct,
                });
            }
            let inv_s = 1.0_f32 / s;
            let p_mech = mg_v * (c_rr * (sh * inv_s) + (dzs[lane] * inv_s));
            let p_drive = if p_mech >= 0.0 {
                p_mech * inv_drive
            } else {
                p_mech * regen
            };
            let dur = s * inv_v;
            total_dist += s as f64;
            total_dur += dur as f64;
            total_wh += ((p_drive + aux).max(0.0) * dur * inv_3600) as f64;
            if abs_l > max_long {
                max_long = abs_l;
            }
            if abs_c > max_cross {
                max_cross = abs_c;
            }
        }
        prev_x = xs[3];
        prev_y = ys[3];
        prev_z = zs[3];
        prev_gx = gxs[3];
        prev_gy = gys[3];
        k += 4;
    }

    while k < n {
        let wp = waypoints[k];
        let x = (wp[0] - ox) as f32;
        let y = (wp[1] - oy) as f32;
        let is_last = k == n - 1;
        let (z, gx_cur, gy_cur) = if let Some(grid) = dem {
            let (gz, gx, gy) = grid.sample_elev_and_grad_f32(x, y);
            if is_last {
                waypoints[k][2] = entry_z_m;
                (ez1, gx, gy)
            } else {
                waypoints[k][2] = gz as f64;
                ((gz as f64 - z_ref) as f32, gx, gy)
            }
        } else {
            let lz = if is_last {
                waypoints[k][2] = entry_z_m;
                ez1
            } else if inv_tl > 0.0 {
                let rel = ez0 + ((wp[2] as f32) * inv_tl).clamp(0.0, 1.0) * dz_tot;
                waypoints[k][2] = exit_z_m + (rel as f64);
                rel
            } else {
                waypoints[k][2] = exit_z_m;
                ez0
            };
            (lz, 0.0, 0.0)
        };

        let dx = x - prev_x;
        let dy = y - prev_y;
        let dz = z - prev_z;
        let sh = sqrt_f32(dx * dx + dy * dy);
        let s = sqrt_f32(sh * sh + dz * dz);
        let cross_pct = if sh > 1e-6 && has_dem {
            let gx = 0.5_f32 * (prev_gx + gx_cur);
            let gy = 0.5_f32 * (prev_gy + gy_cur);
            100.0_f32 * (gx * (-dy / sh) + gy * (dx / sh))
        } else {
            0.0
        };
        let abs_c = fabs_f32(cross_pct);
        if s <= 1e-6 {
            if abs_c > max_cross_lim {
                return Err(SegmentHazard::SlopeExceeded {
                    long_slope_pct: 0.0,
                    max_long_slope_pct: robot.max_long_slope_pct,
                    cross_slope_pct: cross_pct,
                    max_cross_slope_pct: robot.max_cross_slope_pct,
                });
            }
            if abs_c > max_cross {
                max_cross = abs_c;
            }
        } else {
            let long_pct = if sh > 1e-6 {
                100.0_f32 * dz / sh
            } else {
                f32::INFINITY
            };
            let abs_l = fabs_f32(long_pct);
            if abs_l > max_long_lim || abs_c > max_cross_lim {
                return Err(SegmentHazard::SlopeExceeded {
                    long_slope_pct: long_pct,
                    max_long_slope_pct: robot.max_long_slope_pct,
                    cross_slope_pct: cross_pct,
                    max_cross_slope_pct: robot.max_cross_slope_pct,
                });
            }
            let inv_s = 1.0_f32 / s;
            let p_mech = mg_v * (c_rr * (sh * inv_s) + (dz * inv_s));
            let p_drive = if p_mech >= 0.0 {
                p_mech * inv_drive
            } else {
                p_mech * regen
            };
            let dur = s * inv_v;
            total_dist += s as f64;
            total_dur += dur as f64;
            total_wh += ((p_drive + aux).max(0.0) * dur * inv_3600) as f64;
            if abs_l > max_long {
                max_long = abs_l;
            }
            if abs_c > max_cross {
                max_cross = abs_c;
            }
        }
        prev_x = x;
        prev_y = y;
        prev_z = z;
        prev_gx = gx_cur;
        prev_gy = gy_cur;
        k += 1;
    }

    Ok((
        total_dist,
        total_dur,
        total_wh,
        max_long as f64,
        max_cross as f64,
    ))
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn evaluate_turn_candidate_scalar(
    kind: TurnKind,
    start: Pose2D,
    goal: Pose2D,
    exit_z_m: f64,
    entry_z_m: f64,
    segs: [MotionSegment; 3],
    check_goal: bool,
    checker: HeadlandChecker<'_>,
    effective_clearance: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    waypoints: &mut Vec<[f64; 3]>,
    edge_rev: &mut Vec<bool>,
) -> Result<TurnEval, SegmentHazard> {
    let r = robot.min_turn_radius_m as f64;
    let step_m = (cfg.arc_sample_step_m as f64).clamp(0.1, 2.0);
    let has_reverse = segs.iter().any(|s| s.reverse && s.length_m > 1e-7);
    let rev_pen = (cfg.reverse_penalty_factor as f64).max(1.0);

    let (total_dist, rev_dist, mut total_dur, mut total_wh, max_long, max_cross) =
        if !has_reverse {
            if let Some(rect) = checker.axis_rect() {
                let (td, tdur, twh, ml, mc) = eval_forward_turn_streaming_f32(
                    start,
                    goal,
                    exit_z_m,
                    entry_z_m,
                    &segs,
                    check_goal,
                    rect,
                    effective_clearance,
                    r,
                    step_m,
                    turn_arc_cap_rad(cfg),
                    robot,
                    cfg.dem.as_ref(),
                )?;
                (td, 0.0_f64, tdur, twh, ml, mc)
            } else {
                let (total_len, end_pose) = sample_motion_segments_xy_into(
                    start,
                    &segs,
                    r,
                    step_m,
                    turn_arc_cap_rad(cfg),
                    false,
                    waypoints,
                    edge_rev,
                );
                if check_goal {
                    let dx = end_pose.x_m - goal.x_m;
                    let dy = end_pose.y_m - goal.y_m;
                    let ang_err = fabs(angle_diff(end_pose.heading_rad, goal.heading_rad));
                    if dx * dx + dy * dy > 1e-6 || ang_err > 1e-3 {
                        return Err(SegmentHazard::SlopeExceeded {
                            long_slope_pct: f32::NAN,
                            max_long_slope_pct: robot.max_long_slope_pct,
                            cross_slope_pct: f32::NAN,
                            max_cross_slope_pct: robot.max_cross_slope_pct,
                        });
                    }
                }
                if !checker.polyline_inside(waypoints, effective_clearance)
                    || !motion_arcs_inside_checker(start, &segs, r, checker, effective_clearance)
                {
                    return Err(SegmentHazard::SlopeExceeded {
                        long_slope_pct: f32::NAN,
                        max_long_slope_pct: robot.max_long_slope_pct,
                        cross_slope_pct: f32::NAN,
                        max_cross_slope_pct: robot.max_cross_slope_pct,
                    });
                }
                let (td, tdur, twh, ml, mc) = eval_forward_turn_fused(
                    waypoints,
                    exit_z_m,
                    entry_z_m,
                    total_len,
                    robot,
                    cfg.dem.as_ref(),
                )?;
                (td, 0.0_f64, tdur, twh, ml, mc)
            }
        } else {
            let (total_len, end_pose) = sample_motion_segments_xy_into(
                start,
                &segs,
                r,
                step_m,
                turn_arc_cap_rad(cfg),
                true,
                waypoints,
                edge_rev,
            );
            if check_goal {
                let dx = end_pose.x_m - goal.x_m;
                let dy = end_pose.y_m - goal.y_m;
                let ang_err = fabs(angle_diff(end_pose.heading_rad, goal.heading_rad));
                if dx * dx + dy * dy > 1e-6 || ang_err > 1e-3 {
                    return Err(SegmentHazard::SlopeExceeded {
                        long_slope_pct: f32::NAN,
                        max_long_slope_pct: robot.max_long_slope_pct,
                        cross_slope_pct: f32::NAN,
                        max_cross_slope_pct: robot.max_cross_slope_pct,
                    });
                }
            }
            if !checker.polyline_inside(waypoints, effective_clearance)
                || !motion_arcs_inside_checker(start, &segs, r, checker, effective_clearance)
            {
                return Err(SegmentHazard::SlopeExceeded {
                    long_slope_pct: f32::NAN,
                    max_long_slope_pct: robot.max_long_slope_pct,
                    cross_slope_pct: f32::NAN,
                    max_cross_slope_pct: robot.max_cross_slope_pct,
                });
            }
            fill_waypoint_z(waypoints, exit_z_m, entry_z_m, total_len, cfg.dem.as_ref());
            let mut td = 0.0;
            let mut rd = 0.0;
            let mut tdur = 0.0;
            let mut twh = 0.0;
            let mut ml = 0.0_f64;
            let mut mc = 0.0_f64;
            for (idx, win) in waypoints.windows(2).enumerate() {
                let p0 = win[0];
                let p1 = win[1];
                let is_rev = edge_rev.get(idx).copied().unwrap_or(false);
                let cross_pct = if let Some(grid) = cfg.dem.as_ref() {
                    let dx = p1[0] - p0[0];
                    let dy = p1[1] - p0[1];
                    let horiz = sqrt(dx * dx + dy * dy);
                    if horiz > 1e-9 {
                        let (dz_dx, dz_dy) =
                            grid.sample_gradient(0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]));
                        (100.0 * (dz_dx * (-dy / horiz) + dz_dy * (dx / horiz))) as f32
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let speed = if is_rev {
                    (robot.headland_speed_m_s as f64 / rev_pen) as f32
                } else {
                    robot.headland_speed_m_s
                };
                let se = evaluate_segment_energy(p0, p1, speed, cross_pct, robot)?;
                td += se.distance_m;
                if is_rev {
                    rd += se.distance_m;
                }
                twh += se.energy_wh;
                tdur += se.duration_s;
                let al = fabs(se.long_slope_pct);
                let ac = fabs(se.cross_slope_pct);
                if al > ml {
                    ml = al;
                }
                if ac > mc {
                    mc = ac;
                }
            }
            (td, rd, tdur, twh, ml, mc)
        };

    let mut total_angle = 0.0;
    let mut has_arc = false;
    for s in &segs {
        if !matches!(s.kind, MotionKind::Straight) && s.length_m > 1e-7 {
            total_angle += s.length_m / r;
            has_arc = true;
        }
    }
    let uses_reverse = rev_dist > 1e-6;
    let scrub_wh = headland_scrub_energy_wh(total_angle, max_long.max(max_cross), cfg);
    total_wh += scrub_wh;
    if uses_reverse {
        let dwell_s = 3.0;
        total_dur += dwell_s;
        total_wh += (robot.aux_power_w as f64) * dwell_s / 3600.0;
    }

    let max_curv = if uses_reverse {
        max_polyline_curvature(waypoints, true)
    } else if has_arc {
        1.0 / r
    } else {
        0.0
    };

    Ok(TurnEval {
        kind,
        distance_m: total_dist as f32,
        reverse_distance_m: rev_dist as f32,
        duration_s: total_dur as f32,
        energy_wh: total_wh as f32,
        total_turn_angle_rad: total_angle as f32,
        max_curvature_inv_m: max_curv as f32,
        max_long_slope_pct: max_long as f32,
        max_cross_slope_pct: max_cross as f32,
        uses_reverse,
    })
}

/// Input record for one lane of [`eval_antiparallel_dubins_batch8`].
#[derive(Clone, Copy)]
pub(crate) struct TurnBatchItem {
    pub(crate) exit_pose: Pose2D,
    pub(crate) exit_z_m: f64,
    pub(crate) entry_pose: Pose2D,
    pub(crate) entry_z_m: f64,
    pub(crate) exit_dir: [f64; 2],
    pub(crate) entry_dir: [f64; 2],
}

impl TurnBatchItem {
    #[inline]
    pub(crate) const fn zero() -> Self {
        let z = Pose2D {
            x_m: 0.0,
            y_m: 0.0,
            heading_rad: 0.0,
        };
        Self {
            exit_pose: z,
            exit_z_m: 0.0,
            entry_pose: z,
            entry_z_m: 0.0,
            exit_dir: [1.0, 0.0],
            entry_dir: [-1.0, 0.0],
        }
    }
}

struct TurnBatch8Ctx {
    c_rr: f32,
    inv_v: f32,
    inv_drive: f32,
    regen: f32,
    aux: f32,
    mg_v: f32,
    max_long_lim: f32,
    max_cross_lim: f32,
    inv_3600: f32,
    rx0: [f32; 8],
    rx1: [f32; 8],
    ry0: [f32; 8],
    ry1: [f32; 8],
    z_ref_hi: [f32; 8],
    z_ref_lo: [f32; 8],
    ez0: [f32; 8],
    ez1: [f32; 8],
    dz_tot: [f32; 8],
    inv_tl: [f32; 8],
}

struct TurnBatch8State {
    prev_x: [f32; 8],
    prev_y: [f32; 8],
    prev_z: [f32; 8],
    prev_gx: [f32; 8],
    prev_gy: [f32; 8],
    tot_dist: [f32; 8],
    tot_wh: [f32; 8],
    max_long: [f32; 8],
    max_cross: [f32; 8],
    lane_ok: [bool; 8],
}

/// Advances all 8 turns in a cross-turn SoA batch by one lockstep sample point (full 256-bit
/// `ymm` AVX2+FMA utilization, pure `f32x8` accumulators, zero scalar spills).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn step_turn_batch8(
    nx: [f32; 8],
    ny: [f32; 8],
    ns_arc: [f32; 8],
    active: [bool; 8],
    is_final: bool,
    dem: Option<&DemGrid>,
    ctx: &TurnBatch8Ctx,
    st: &mut TurnBatch8State,
) {
    let mut sx = [0.0_f32; 8];
    let mut sy = [0.0_f32; 8];
    for l in 0..8 {
        sx[l] = if active[l] { nx[l] } else { st.prev_x[l] };
        sy[l] = if active[l] { ny[l] } else { st.prev_y[l] };
        let inside = (sx[l] >= ctx.rx0[l])
            & (sx[l] <= ctx.rx1[l])
            & (sy[l] >= ctx.ry0[l])
            & (sy[l] <= ctx.ry1[l]);
        st.lane_ok[l] &= (!active[l]) | inside;
    }

    let has_dem = dem.is_some();
    let (mut zs, gxs, gys) = if let Some(grid) = dem {
        let (mut gz, gx, gy) = grid.sample_elev_and_grad_x8_f32(sx, sy);
        for l in 0..8 {
            gz[l] = (gz[l] - ctx.z_ref_hi[l]) - ctx.z_ref_lo[l];
        }
        (gz, gx, gy)
    } else {
        let mut lz = ctx.ez0;
        for l in 0..8 {
            if ctx.inv_tl[l] > 0.0 {
                lz[l] = ctx.ez0[l] + (ns_arc[l] * ctx.inv_tl[l]).clamp(0.0, 1.0) * ctx.dz_tot[l];
            }
        }
        (lz, [0.0; 8], [0.0; 8])
    };
    if is_final {
        zs = ctx.ez1;
    }

    let mut dxs = [0.0_f32; 8];
    let mut dys = [0.0_f32; 8];
    let mut dzs = [0.0_f32; 8];
    let mut h2 = [0.0_f32; 8];
    let mut l2 = [0.0_f32; 8];
    for l in 0..8 {
        let dx = sx[l] - st.prev_x[l];
        let dy = sy[l] - st.prev_y[l];
        let dz = zs[l] - st.prev_z[l];
        dxs[l] = dx;
        dys[l] = dy;
        dzs[l] = dz;
        let ch2 = dx * dx + dy * dy;
        h2[l] = ch2;
        l2[l] = ch2 + dz * dz;
    }
    let shs = sqrt_x8_f32(h2);
    let ss = sqrt_x8_f32(l2);

    let inv_v_3600 = ctx.inv_v * ctx.inv_3600;
    for l in 0..8 {
        let act = active[l];
        let m = if act { 1.0_f32 } else { 0.0_f32 };
        let s = ss[l];
        let sh = shs[l];
        let inv_h = 1.0_f32 / sh.max(1e-12);
        let gx = 0.5_f32 * (st.prev_gx[l] + gxs[l]);
        let gy = 0.5_f32 * (st.prev_gy[l] + gys[l]);
        let cross_pct = if has_dem {
            100.0_f32 * (gx * (-dys[l] * inv_h) + gy * (dxs[l] * inv_h))
        } else {
            0.0
        };
        let abs_c = fabs_f32(cross_pct);
        let abs_l = fabs_f32(100.0_f32 * dzs[l] * inv_h);
        let l_ok = (sh > 1e-6)
            & (s > 1e-6)
            & (abs_l <= ctx.max_long_lim)
            & (abs_c <= ctx.max_cross_lim);
        st.lane_ok[l] &= (!act) | l_ok;

        let inv_s = 1.0_f32 / s.max(1e-12);
        let p_mech = ctx.mg_v * (ctx.c_rr * (sh * inv_s) + (dzs[l] * inv_s));
        let p_drive = if p_mech >= 0.0 {
            p_mech * ctx.inv_drive
        } else {
            p_mech * ctx.regen
        };
        let wh = (p_drive + ctx.aux).max(0.0) * (s * inv_v_3600);
        st.tot_dist[l] += s * m;
        st.tot_wh[l] += wh * m;
        let al = abs_l * m;
        let ac = abs_c * m;
        st.max_long[l] = st.max_long[l].max(al);
        st.max_cross[l] = st.max_cross[l].max(ac);
        st.prev_x[l] = if act { sx[l] } else { st.prev_x[l] };
        st.prev_y[l] = if act { sy[l] } else { st.prev_y[l] };
        st.prev_z[l] = if act { zs[l] } else { st.prev_z[l] };
        st.prev_gx[l] = if act { gxs[l] } else { st.prev_gx[l] };
        st.prev_gy[l] = if act { gys[l] } else { st.prev_gy[l] };
    }
}

/// Evaluates up to 8 anti-parallel Dubins `LSL`/`RSR` headland turns simultaneously in 8-wide
/// cross-turn SoA (one turn per SIMD lane) on an axis-aligned rectangular headland.
///
/// Any lane that does not satisfy the analytic anti-parallel precondition, exits the headland
/// clearance box, or trips a slope gate returns `None` so the caller falls back cleanly to exact
/// scalar [`plan_headland_turn_spec_checked`] for that individual lane.
#[inline(always)]
pub(crate) fn eval_antiparallel_dubins_batch8(
    items: &[TurnBatchItem; 8],
    active_count: usize,
    rect: [f64; 4],
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> [Option<(TurnEval, TurnSpec)>; 8] {
    let mut out = [None; 8];
    let r = robot.min_turn_radius_m as f64;
    if r <= 1e-9 || active_count == 0 {
        return out;
    }

    let dem = cfg.dem.as_ref();
    let step_m = (cfg.arc_sample_step_m as f64).clamp(0.1, 2.0);
    let arc_cap_rad = turn_arc_cap_rad(cfg);
    let max_step_arc = if arc_cap_rad > 0.0 {
        step_m.clamp(0.15, 1.0).min(arc_cap_rad * r)
    } else {
        -arc_cap_rad * r
    };
    let max_step_str = step_m.clamp(0.25, 2.5);
    let req_clear_cfg = (cfg.headland_clearance_m as f64).max(0.0);

    let mut lane_ok = [false; 8];
    let mut first_ok: Option<usize> = None;

    let mut kinds = [TurnKind::DubinsLsl; 8];
    let mut signs = [1.0_f64; 8];
    let mut len1s = [0.0_f64; 8];
    let mut len_ss = [0.0_f64; 8];
    let mut len2s = [0.0_f64; 8];
    let mut txs = [1.0_f64; 8];
    let mut tys = [0.0_f64; 8];
    let mut c_mids = [0.0_f64; 8];
    let mut s_mids = [0.0_f64; 8];
    let mut cx1s = [0.0_f32; 8];
    let mut cy1s = [0.0_f32; 8];
    let mut cx2s = [0.0_f32; 8];
    let mut cy2s = [0.0_f32; 8];
    let mut x0s = [0.0_f32; 8];
    let mut y0s = [0.0_f32; 8];
    let mut x1s = [0.0_f32; 8];
    let mut y1s = [0.0_f32; 8];
    let mut rx0s = [0.0_f32; 8];
    let mut rx1s = [0.0_f32; 8];
    let mut ry0s = [0.0_f32; 8];
    let mut ry1s = [0.0_f32; 8];
    let mut z_refs = [0.0_f64; 8];
    let mut ez0s = [0.0_f32; 8];
    let mut ez1s = [0.0_f32; 8];
    let mut dz_tots = [0.0_f32; 8];
    let mut inv_tls = [0.0_f32; 8];

    let mut n1s = [0usize; 8];
    let mut n_ss = [0usize; 8];
    let mut n2s = [0usize; 8];
    let mut micro1s = [0.0_f32; 8];
    let mut ds1s = [0.0_f32; 8];
    let mut ds_strs = [0.0_f32; 8];
    let mut ds2s = [0.0_f32; 8];
    let mut dx_strs = [0.0_f32; 8];
    let mut dy_strs = [0.0_f32; 8];
    let mut dth1s = [0.0_f64; 8];
    let mut dth2s = [0.0_f64; 8];

    let min_arc_len = (0.04 * r).max(1e-3);
    for l in 0..active_count.min(8) {
        let it = &items[l];
        let ex0 = it.exit_pose.x_m;
        let ey0 = it.exit_pose.y_m;
        let en0 = it.entry_pose.x_m;
        let en1 = it.entry_pose.y_m;
        let d_exit = (ex0 - rect[0])
            .min(rect[1] - ex0)
            .min(ey0 - rect[2])
            .min(rect[3] - ey0);
        let d_entry = (en0 - rect[0])
            .min(rect[1] - en0)
            .min(en1 - rect[2])
            .min(rect[3] - en1);
        if d_exit < -1e-6 || d_entry < -1e-6 {
            continue;
        }
        let [tx, ty] = it.exit_dir;
        let [ex, ey] = it.entry_dir;
        let dot = tx * ex + ty * ey;
        let cross = tx * ey - ty * ex;
        if dot > -0.999_999_99 || fabs(cross) > 1e-4 {
            continue;
        }
        let dx = en0 - ex0;
        let dy = en1 - ey0;
        let along = dx * tx + dy * ty;
        let lat = dx * (-ty) + dy * tx;
        let abs_lat = fabs(lat);
        if abs_lat < 2.0 * r - 1e-6 {
            continue;
        }
        let v_lat = (abs_lat - 2.0 * r).max(0.0);
        let p = sqrt(along * along + v_lat * v_lat);
        let a1 = if fabs(along) <= 1e-12 {
            FRAC_PI_2
        } else {
            atan2(v_lat, along)
        };
        let a2 = PI - a1;
        let len1 = a1 * r;
        let len2 = a2 * r;
        if len1 <= min_arc_len || len2 <= min_arc_len {
            continue;
        }

        let sign = if lat >= 0.0 { 1.0 } else { -1.0 };
        let (ca1, sa1) = if p > 1e-12 {
            (along / p, v_lat / p)
        } else {
            (0.0, 1.0)
        };
        // Exact algebraic tangent after Arc 1 (`start_h + sign * a1`), zero trig!
        let c_mid = tx * ca1 - sign * ty * sa1;
        let s_mid = ty * ca1 + sign * tx * sa1;

        let req_clear = req_clear_cfg.min(d_exit.max(0.0).min(d_entry.max(0.0)));
        let cx1 = ex0 - sign * r * ty;
        let cy1 = ey0 + sign * r * tx;
        let x_mid = cx1 + sign * r * s_mid;
        let y_mid = cy1 - sign * r * c_mid;
        let x_str_end = x_mid + p * c_mid;
        let y_str_end = y_mid + p * s_mid;
        let cx2 = x_str_end - sign * r * s_mid;
        let cy2 = y_str_end + sign * r * c_mid;

        // Exact analytic arc containment (catches cardinal extrema between sampled vertices).
        let c_lim = req_clear - 1e-6;
        let bx0 = rect[0] + c_lim;
        let bx1 = rect[1] - c_lim;
        let by0 = rect[2] + c_lim;
        let by1 = rect[3] - c_lim;
        let phi1_0 = it.exit_pose.heading_rad - sign * FRAC_PI_2;
        let phi2_0 = (it.exit_pose.heading_rad + sign * a1) - sign * FRAC_PI_2;
        if !HeadlandChecker::arc_inside_rect(cx1, cy1, r, phi1_0, sign * a1, bx0, bx1, by0, by1)
            || !HeadlandChecker::arc_inside_rect(cx2, cy2, r, phi2_0, sign * a2, bx0, bx1, by0, by1)
        {
            continue;
        }

        let (lox, loy) = dem.map_or((ex0, ey0), |g| (g.origin_east_m, g.origin_north_m));

        let micro1 = 0.008 * r;
        let micro2 = 0.008 * r;
        let span1 = len1 - micro1;
        let span2 = len2 - micro2;
        let n1 = (ceil(span1 / max_step_arc) as usize).clamp(1, MAX_SAMPLES_PER_SEG);
        let n_s = if p > 1e-7 {
            (ceil(p / max_step_str) as usize).clamp(1, MAX_SAMPLES_PER_SEG)
        } else {
            0
        };
        let n2 = (ceil(span2 / max_step_arc) as usize).clamp(1, MAX_SAMPLES_PER_SEG);
        let ds1 = span1 / (n1 as f64);
        let ds2 = span2 / (n2 as f64);

        lane_ok[l] = true;
        if first_ok.is_none() {
            first_ok = Some(l);
        }
        kinds[l] = if sign > 0.0 {
            TurnKind::DubinsLsl
        } else {
            TurnKind::DubinsRsr
        };
        signs[l] = sign;
        len1s[l] = len1;
        len_ss[l] = p;
        len2s[l] = len2;
        txs[l] = tx;
        tys[l] = ty;
        c_mids[l] = c_mid;
        s_mids[l] = s_mid;
        cx1s[l] = (cx1 - lox) as f32;
        cy1s[l] = (cy1 - loy) as f32;
        cx2s[l] = (cx2 - lox) as f32;
        cy2s[l] = (cy2 - loy) as f32;
        x0s[l] = (ex0 - lox) as f32;
        y0s[l] = (ey0 - loy) as f32;
        x1s[l] = (en0 - lox) as f32;
        y1s[l] = (en1 - loy) as f32;
        rx0s[l] = (bx0 - lox) as f32;
        rx1s[l] = (bx1 - lox) as f32;
        ry0s[l] = (by0 - loy) as f32;
        ry1s[l] = (by1 - loy) as f32;
        z_refs[l] = it.exit_z_m;
        ez0s[l] = 0.0_f32;
        ez1s[l] = (it.entry_z_m - it.exit_z_m) as f32;
        dz_tots[l] = (it.entry_z_m - it.exit_z_m) as f32;
        let tot_l = len1 + p + len2;
        inv_tls[l] = if tot_l > 1e-9 {
            (1.0 / tot_l) as f32
        } else {
            0.0
        };
        n1s[l] = n1;
        n_ss[l] = n_s;
        n2s[l] = n2;
        micro1s[l] = micro1 as f32;
        ds1s[l] = ds1 as f32;
        ds_strs[l] = if n_s > 0 { (p / (n_s as f64)) as f32 } else { 0.0 };
        ds2s[l] = ds2 as f32;
        dx_strs[l] = if n_s > 0 {
            (c_mid * (p / (n_s as f64))) as f32
        } else {
            0.0
        };
        dy_strs[l] = if n_s > 0 {
            (s_mid * (p / (n_s as f64))) as f32
        } else {
            0.0
        };
        dth1s[l] = sign * (ds1 / r);
        dth2s[l] = sign * (ds2 / r);
    }

    let Some(ref_l) = first_ok else {
        return out;
    };

    // Fill inactive lanes with valid in-bounds coordinates from `ref_l` so DEM sampling stays
    // strictly in-bounds with zero NaN/div-by-zero across all 8 vector lanes.
    for l in 0..8 {
        if !lane_ok[l] {
            signs[l] = signs[ref_l];
            txs[l] = txs[ref_l];
            tys[l] = tys[ref_l];
            c_mids[l] = c_mids[ref_l];
            s_mids[l] = s_mids[ref_l];
            cx1s[l] = cx1s[ref_l];
            cy1s[l] = cy1s[ref_l];
            cx2s[l] = cx2s[ref_l];
            cy2s[l] = cy2s[ref_l];
            x0s[l] = x0s[ref_l];
            y0s[l] = y0s[ref_l];
            x1s[l] = x1s[ref_l];
            y1s[l] = y1s[ref_l];
            rx0s[l] = rx0s[ref_l];
            rx1s[l] = rx1s[ref_l];
            ry0s[l] = ry0s[ref_l];
            ry1s[l] = ry1s[ref_l];
            z_refs[l] = z_refs[ref_l];
            ez0s[l] = ez0s[ref_l];
            ez1s[l] = ez1s[ref_l];
            dz_tots[l] = dz_tots[ref_l];
            inv_tls[l] = inv_tls[ref_l];
            dth1s[l] = dth1s[ref_l];
            dth2s[l] = dth2s[ref_l];
        }
    }

    // Deduplicated `sincos_small` for arc rotation increments (zero `libm` calls!).
    let mut cd1s = [1.0_f32; 8];
    let mut sd1s = [0.0_f32; 8];
    let mut cd2s = [1.0_f32; 8];
    let mut sd2s = [0.0_f32; 8];
    let mut last_ang = f64::NAN;
    let mut last_c = 1.0_f32;
    let mut last_s = 0.0_f32;
    for l in 0..8 {
        let a = dth1s[l];
        if a != last_ang {
            last_ang = a;
            let (s, c) = sincos_small(a);
            last_c = c as f32;
            last_s = s as f32;
        }
        cd1s[l] = last_c;
        sd1s[l] = last_s;
    }
    for l in 0..8 {
        let a = dth2s[l];
        if a != last_ang {
            last_ang = a;
            let (s, c) = sincos_small(a);
            last_c = c as f32;
            last_s = s as f32;
        }
        cd2s[l] = last_c;
        sd2s[l] = last_s;
    }

    let mut z_ref_hi = [0.0_f32; 8];
    let mut z_ref_lo = [0.0_f32; 8];
    for l in 0..8 {
        let hi = z_refs[l] as f32;
        z_ref_hi[l] = hi;
        z_ref_lo[l] = (z_refs[l] - hi as f64) as f32;
    }

    let v = robot.headland_speed_m_s.max(1e-6);
    let ctx = TurnBatch8Ctx {
        c_rr: robot.rolling_coeff,
        inv_v: 1.0_f32 / v,
        inv_drive: 1.0_f32 / robot.drive_efficiency,
        regen: robot.regen_efficiency,
        aux: robot.aux_power_w,
        mg_v: robot.mass_kg * (crate::types::GRAVITY_M_S2 as f32) * v,
        max_long_lim: robot.max_long_slope_pct + 1e-5,
        max_cross_lim: robot.max_cross_slope_pct + 1e-5,
        inv_3600: 1.0_f32 / 3600.0,
        rx0: rx0s,
        rx1: rx1s,
        ry0: ry0s,
        ry1: ry1s,
        z_ref_hi,
        z_ref_lo,
        ez0: ez0s,
        ez1: ez1s,
        dz_tot: dz_tots,
        inv_tl: inv_tls,
    };

    let (init_gx, init_gy) = if let Some(grid) = dem {
        let (_, gx, gy) = grid.sample_elev_and_grad_x8_f32(x0s, y0s);
        (gx, gy)
    } else {
        ([0.0; 8], [0.0; 8])
    };

    let mut st = TurnBatch8State {
        prev_x: x0s,
        prev_y: y0s,
        prev_z: ez0s,
        prev_gx: init_gx,
        prev_gy: init_gy,
        tot_dist: [0.0; 8],
        tot_wh: [0.0; 8],
        max_long: [0.0; 8],
        max_cross: [0.0; 8],
        lane_ok,
    };

    let mut sign_r = [0.0_f32; 8];
    let mut ct = [0.0_f32; 8];
    let mut st_ang = [0.0_f32; 8];
    let mut s_acc = [0.0_f32; 8];
    let mut max_n1 = 0usize;
    let mut max_ns = 0usize;
    let mut max_n2 = 0usize;
    for l in 0..8 {
        sign_r[l] = (signs[l] * r) as f32;
        if lane_ok[l] {
            if n1s[l] > max_n1 {
                max_n1 = n1s[l];
            }
            if n_ss[l] > max_ns {
                max_ns = n_ss[l];
            }
            if n2s[l] > max_n2 {
                max_n2 = n2s[l];
            }
        }
    }

    // Unified single-site lockstep loop across all 5 turn phases so `step_turn_batch8` is emitted
    // ONCE in machine code (keeps the entire AVX2 kernel ~3 KB inside L1 i-cache):
    //   0 -> Arc 1 micro step
    //   1 -> Arc 1 interior (`1..=max_n1`)
    //   2 -> Straight leg (`1..=max_ns`)
    //   3 -> Arc 2 interior (`1..=max_n2`)
    //   4 -> Arc 2 final endpoint (`is_final = true`)
    const COS_0008: f64 = 0.999_968_000_170_666_3;
    const SIN_0008: f64 = 0.007_999_914_666_939_732;
    let mut nx = [0.0_f32; 8];
    let mut ny = [0.0_f32; 8];
    let mut phase = 0u8;
    let mut step_k = 0usize;
    loop {
        let mut act = lane_ok;
        let mut is_final = false;
        match phase {
            0 => {
                for l in 0..8 {
                    let sm = signs[l] * SIN_0008;
                    let cm_l = (txs[l] * COS_0008 - tys[l] * sm) as f32;
                    let sm_l = (tys[l] * COS_0008 + txs[l] * sm) as f32;
                    ct[l] = cm_l;
                    st_ang[l] = sm_l;
                    nx[l] = cx1s[l] + sign_r[l] * sm_l;
                    ny[l] = cy1s[l] - sign_r[l] * cm_l;
                    s_acc[l] = micro1s[l];
                }
                phase = 1;
                step_k = 1;
            }
            1 => {
                if step_k > max_n1 {
                    if max_ns > 0 {
                        phase = 2;
                        step_k = 1;
                    } else {
                        for l in 0..8 {
                            ct[l] = c_mids[l] as f32;
                            st_ang[l] = s_mids[l] as f32;
                        }
                        phase = 3;
                        step_k = 1;
                    }
                    continue;
                }
                for l in 0..8 {
                    let a = lane_ok[l] & (step_k <= n1s[l]);
                    act[l] = a;
                    let nc = ct[l] * cd1s[l] - st_ang[l] * sd1s[l];
                    let ns = st_ang[l] * cd1s[l] + ct[l] * sd1s[l];
                    ct[l] = if a { nc } else { ct[l] };
                    st_ang[l] = if a { ns } else { st_ang[l] };
                    nx[l] = cx1s[l] + sign_r[l] * st_ang[l];
                    ny[l] = cy1s[l] - sign_r[l] * ct[l];
                    s_acc[l] += if a { ds1s[l] } else { 0.0 };
                }
                step_k += 1;
            }
            2 => {
                if step_k > max_ns {
                    for l in 0..8 {
                        ct[l] = c_mids[l] as f32;
                        st_ang[l] = s_mids[l] as f32;
                    }
                    phase = 3;
                    step_k = 1;
                    continue;
                }
                for l in 0..8 {
                    let a = lane_ok[l] & (step_k <= n_ss[l]);
                    act[l] = a;
                    nx[l] = st.prev_x[l] + dx_strs[l];
                    ny[l] = st.prev_y[l] + dy_strs[l];
                    s_acc[l] += if a { ds_strs[l] } else { 0.0 };
                }
                step_k += 1;
            }
            3 => {
                if step_k > max_n2 {
                    phase = 4;
                    continue;
                }
                for l in 0..8 {
                    let a = lane_ok[l] & (step_k <= n2s[l]);
                    act[l] = a;
                    let nc = ct[l] * cd2s[l] - st_ang[l] * sd2s[l];
                    let ns = st_ang[l] * cd2s[l] + ct[l] * sd2s[l];
                    ct[l] = if a { nc } else { ct[l] };
                    st_ang[l] = if a { ns } else { st_ang[l] };
                    nx[l] = cx2s[l] + sign_r[l] * st_ang[l];
                    ny[l] = cy2s[l] - sign_r[l] * ct[l];
                    s_acc[l] += if a { ds2s[l] } else { 0.0 };
                }
                step_k += 1;
            }
            _ => {
                nx = x1s;
                ny = y1s;
                is_final = true;
                phase = 5;
            }
        }
        step_turn_batch8(nx, ny, s_acc, act, is_final, dem, &ctx, &mut st);
        if phase == 5 || !st.lane_ok.iter().any(|&ok| ok) {
            break;
        }
    }

    let inv_r = (1.0 / r) as f32;
    let inv_v = 1.0_f64 / (v as f64);
    for l in 0..active_count.min(8) {
        if !st.lane_ok[l] {
            continue;
        }
        let ml = st.max_long[l] as f64;
        let mc = st.max_cross[l] as f64;
        let td = st.tot_dist[l] as f64;
        let total_wh = (st.tot_wh[l] as f64) + headland_scrub_energy_wh(PI, ml.max(mc), cfg);
        let arc_kind = if signs[l] > 0.0 {
            MotionKind::LeftArc
        } else {
            MotionKind::RightArc
        };
        let segs = [
            MotionSegment {
                kind: arc_kind,
                length_m: len1s[l],
                reverse: false,
            },
            MotionSegment {
                kind: MotionKind::Straight,
                length_m: len_ss[l],
                reverse: false,
            },
            MotionSegment {
                kind: arc_kind,
                length_m: len2s[l],
                reverse: false,
            },
        ];
        out[l] = Some((
            TurnEval {
                kind: kinds[l],
                distance_m: td as f32,
                reverse_distance_m: 0.0,
                duration_s: (td * inv_v) as f32,
                energy_wh: total_wh as f32,
                total_turn_angle_rad: PI as f32,
                max_curvature_inv_m: inv_r,
                max_long_slope_pct: st.max_long[l],
                max_cross_slope_pct: st.max_cross[l],
                uses_reverse: false,
            },
            TurnSpec {
                segs,
                is_skid_steer: false,
            },
        ));
    }
    out
}

/// Direct analytic shortest Dubins `LSL`/`RSR` U-turn for anti-parallel row ends with
/// lateral gap `>= 2 * R_min` (zero family search, zero sorting, exact endpoint matching).
#[inline(always)]
fn try_analytic_antiparallel_dubins(
    exit_pose: Pose2D,
    entry_pose: Pose2D,
    r: f64,
) -> Option<(TurnKind, [MotionSegment; 3])> {
    // Anti-parallel check using pure angle arithmetic (zero trig calls for `entry_pose`).
    if fabs(angle_diff(exit_pose.heading_rad + PI, entry_pose.heading_rad)) > 1e-4 {
        return None;
    }
    let tx = cos(exit_pose.heading_rad);
    let ty = sin(exit_pose.heading_rad);
    let dx = entry_pose.x_m - exit_pose.x_m;
    let dy = entry_pose.y_m - exit_pose.y_m;
    let along = dx * tx + dy * ty;
    let lat = dx * (-ty) + dy * tx;
    let abs_lat = fabs(lat);
    if abs_lat < 2.0 * r - 1e-6 {
        return None;
    }
    let v_lat = (abs_lat - 2.0 * r).max(0.0);
    let p = sqrt(along * along + v_lat * v_lat);
    let a1 = if fabs(along) <= 1e-12 {
        FRAC_PI_2
    } else {
        atan2(v_lat, along)
    };
    let a2 = PI - a1;
    if lat >= 0.0 {
        Some((
            TurnKind::DubinsLsl,
            [
                MotionSegment {
                    kind: MotionKind::LeftArc,
                    length_m: a1 * r,
                    reverse: false,
                },
                MotionSegment {
                    kind: MotionKind::Straight,
                    length_m: p,
                    reverse: false,
                },
                MotionSegment {
                    kind: MotionKind::LeftArc,
                    length_m: a2 * r,
                    reverse: false,
                },
            ],
        ))
    } else {
        Some((
            TurnKind::DubinsRsr,
            [
                MotionSegment {
                    kind: MotionKind::RightArc,
                    length_m: a1 * r,
                    reverse: false,
                },
                MotionSegment {
                    kind: MotionKind::Straight,
                    length_m: p,
                    reverse: false,
                },
                MotionSegment {
                    kind: MotionKind::RightArc,
                    length_m: a2 * r,
                    reverse: false,
                },
            ],
        ))
    }
}

/// Solves a bounded-curvature headland U-turn between an exit pose and an entry pose.
///
/// Selects among zero-turn skid-steer (`min_turn_radius_m == 0.0`), smooth forward-only Dubins
/// (`LSL`/`RSR`/`LSR`/`RSL`), forward-only Omega/Bulb (`LRL`/`RLR`), and Reeds-Shepp 3-point
/// fishtail K-turns (`C+ | S- | C+`), enforcing headland polygon containment, curvature bounds,
/// entry/exit tangent matching, and terrain slope/cross-slope safety limits.
#[allow(clippy::too_many_arguments)]
pub fn plan_headland_turn(
    exit_pose: Pose2D,
    exit_z_m: f64,
    entry_pose: Pose2D,
    entry_z_m: f64,
    headland_boundary: &[[f64; 2]],
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    force_fishtail: bool,
) -> Result<HeadlandTurn, PlanError> {
    robot.validate()?;
    crate::planner::validate_config(cfg)?;
    crate::geometry::validate_headland_polygon(headland_boundary)?;
    let vals = [
        exit_pose.x_m,
        exit_pose.y_m,
        exit_pose.heading_rad,
        exit_z_m,
        entry_pose.x_m,
        entry_pose.y_m,
        entry_pose.heading_rad,
        entry_z_m,
    ];
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(PlanError::InvalidInput(String::from(
            "headland turn pose or elevation contains non-finite value",
        )));
    }
    let exit_norm = Pose2D {
        x_m: exit_pose.x_m,
        y_m: exit_pose.y_m,
        heading_rad: wrap_angle(exit_pose.heading_rad),
    };
    let entry_norm = Pose2D {
        x_m: entry_pose.x_m,
        y_m: entry_pose.y_m,
        heading_rad: wrap_angle(entry_pose.heading_rad),
    };
    let checker = HeadlandChecker::new(headland_boundary);
    plan_headland_turn_checked(
        exit_norm,
        exit_z_m,
        entry_norm,
        entry_z_m,
        checker,
        robot,
        cfg,
        force_fishtail,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_headland_turn_checked(
    exit_pose: Pose2D,
    exit_z_m: f64,
    entry_pose: Pose2D,
    entry_z_m: f64,
    checker: HeadlandChecker<'_>,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    force_fishtail: bool,
) -> Result<HeadlandTurn, PlanError> {
    let mut scratch_wps = Vec::new();
    let mut scratch_rev = Vec::new();
    let (eval, spec) = plan_headland_turn_spec_checked(
        exit_pose,
        exit_z_m,
        entry_pose,
        entry_z_m,
        checker,
        robot,
        cfg,
        force_fishtail,
        &mut scratch_wps,
        &mut scratch_rev,
    )?;
    Ok(materialize_headland_turn_from_spec(
        &eval,
        &spec,
        exit_pose,
        exit_z_m,
        entry_pose,
        entry_z_m,
        robot,
        cfg,
    ))
}

/// Materializes 3D waypoints for a winning [`TurnEval`] + [`TurnSpec`] once after Prins DP
/// selects the optimal sortie split (zero re-search, 8/4-wide relative-`f32` elevation lookup).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn materialize_headland_turn_from_spec(
    eval: &TurnEval,
    spec: &TurnSpec,
    exit_pose: Pose2D,
    exit_z_m: f64,
    entry_pose: Pose2D,
    entry_z_m: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> HeadlandTurn {
    let step_m = (cfg.arc_sample_step_m as f64).clamp(0.1, 2.0);
    let mut waypoints = Vec::new();
    if spec.is_skid_steer {
        let dist = dist_2d([exit_pose.x_m, exit_pose.y_m], [entry_pose.x_m, entry_pose.y_m]);
        let n = if dist > 1e-6 {
            (ceil(dist / step_m) as usize).clamp(1, MAX_SAMPLES_PER_SEG)
        } else {
            1
        };
        waypoints.reserve(n + 1);
        for k in 0..=n {
            let t = (k as f64) / (n as f64);
            let x = exit_pose.x_m + t * (entry_pose.x_m - exit_pose.x_m);
            let y = exit_pose.y_m + t * (entry_pose.y_m - exit_pose.y_m);
            waypoints.push([x, y, t * dist]);
        }
        fill_waypoint_z(&mut waypoints, exit_z_m, entry_z_m, dist, cfg.dem.as_ref());
    } else {
        let r = robot.min_turn_radius_m as f64;
        let mut dummy_rev = Vec::new();
        let (total_len, _) = sample_motion_segments_xy_into(
            exit_pose,
            &spec.segs,
            r,
            step_m,
            turn_arc_cap_rad(cfg),
            false,
            &mut waypoints,
            &mut dummy_rev,
        );
        fill_waypoint_z(&mut waypoints, exit_z_m, entry_z_m, total_len, cfg.dem.as_ref());
    }
    HeadlandTurn {
        kind: eval.kind,
        waypoints,
        distance_m: eval.distance_m,
        reverse_distance_m: eval.reverse_distance_m,
        duration_s: eval.duration_s,
        energy_wh: eval.energy_wh,
        total_turn_angle_rad: eval.total_turn_angle_rad,
        max_curvature_inv_m: eval.max_curvature_inv_m,
        max_long_slope_pct: eval.max_long_slope_pct,
        max_cross_slope_pct: eval.max_cross_slope_pct,
        uses_reverse: eval.uses_reverse,
    }
}

/// Evaluates the optimal headland turn purely in scalar/register state without writing to a
/// waypoint arena, returning `(TurnEval, TurnSpec)` (`Copy`, zero heap allocations on
/// rectangular headlands). Call [`materialize_headland_turn_from_spec`] only for winning turns.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn plan_headland_turn_spec_checked(
    exit_pose: Pose2D,
    exit_z_m: f64,
    entry_pose: Pose2D,
    entry_z_m: f64,
    checker: HeadlandChecker<'_>,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    force_fishtail: bool,
    scratch_wps: &mut Vec<[f64; 3]>,
    scratch_rev: &mut Vec<bool>,
) -> Result<(TurnEval, TurnSpec), PlanError> {
    let d_exit = checker.signed_distance([exit_pose.x_m, exit_pose.y_m]);
    let d_entry = checker.signed_distance([entry_pose.x_m, entry_pose.y_m]);
    if d_exit < -1e-6 || d_entry < -1e-6 {
        return Err(PlanError::InfeasibleHeadlandTurn {
            from_row_id: 0,
            to_row_id: 0,
            reason: String::from("turn endpoints lie outside headland boundary"),
        });
    }
    let req_clearance = (cfg.headland_clearance_m as f64)
        .max(0.0)
        .min(d_exit.max(0.0).min(d_entry.max(0.0)));

    let r = robot.min_turn_radius_m as f64;
    if r <= 1e-9 {
        let eval = plan_skid_steer_turn_eval(
            exit_pose,
            exit_z_m,
            entry_pose,
            entry_z_m,
            checker,
            req_clearance,
            robot,
            cfg,
            scratch_wps,
        )?;
        return Ok((
            eval,
            TurnSpec {
                segs: [EMPTY_SEG; 3],
                is_skid_steer: true,
            },
        ));
    }

    let max_curv_limit = 1.0 / r + 1e-5;

    // Fast path: direct analytic anti-parallel Dubins LSL/RSR (`total_angle == PI`, globally
    // shortest CSC path) when `|lat_gap| >= 2 * R_min` — skips all 4-family Dubins algebra/sorting.
    if !force_fishtail {
        if let Some((kind, segs)) = try_analytic_antiparallel_dubins(exit_pose, entry_pose, r) {
            if let Ok(turn) = evaluate_turn_candidate_scalar(
                kind,
                exit_pose,
                entry_pose,
                exit_z_m,
                entry_z_m,
                segs,
                false,
                checker,
                req_clearance,
                robot,
                cfg,
                scratch_wps,
                scratch_rev,
            ) {
                if (turn.max_curvature_inv_m as f64) <= max_curv_limit {
                    return Ok((
                        turn,
                        TurnSpec {
                            segs,
                            is_skid_steer: false,
                        },
                    ));
                }
            }
        }
    }

    let mut best_forward: Option<(TurnEval, TurnSpec)> = None;
    let mut best_reverse: Option<(TurnEval, TurnSpec)> = None;
    let mut saw_hazard: Option<SegmentHazard> = None;
    let chord_gap = dist_2d([exit_pose.x_m, exit_pose.y_m], [entry_pose.x_m, entry_pose.y_m]);

    let family_order: [u8; 3] = if force_fishtail {
        [2, 0, 255]
    } else if chord_gap >= 2.0 * r - 1e-3 {
        [0, 1, 2]
    } else {
        [1, 0, 2]
    };

    let mut cand_buf = CandBuf::new();
    for fam in family_order {
        match fam {
            0 => generate_dubins_csc(exit_pose, entry_pose, r, &mut cand_buf),
            1 => generate_omega_ccc(exit_pose, entry_pose, r, &mut cand_buf),
            2 => generate_fishtail_k_turns(exit_pose, entry_pose, r, &mut cand_buf),
            _ => continue,
        }
        let group = cand_buf.as_mut_slice();
        if group.is_empty() {
            continue;
        }
        group.sort_by(|a, b| {
            let la = a.1[0].length_m + a.1[1].length_m + a.1[2].length_m;
            let lb = b.1[0].length_m + b.1[1].length_m + b.1[2].length_m;
            la.total_cmp(&lb)
        });
        let need_goal_check = fam != 2;
        for &(kind, segs) in group.iter() {
            let cand_len = segs[0].length_m + segs[1].length_m + segs[2].length_m;
            if let Some((ref cur_best, _)) = best_forward {
                if !force_fishtail && cand_len > (cur_best.distance_m as f64) * 1.25 + 0.5 {
                    break;
                }
            }
            if force_fishtail {
                if let Some((ref cur_best, _)) = best_reverse {
                    if cand_len > (cur_best.distance_m as f64) * 1.25 + 0.5 {
                        break;
                    }
                }
            }
            let total_ang: f64 = segs
                .iter()
                .map(|s| match s.kind {
                    MotionKind::Straight => 0.0,
                    MotionKind::LeftArc | MotionKind::RightArc => s.length_m / r,
                })
                .sum();
            if total_ang > 1.9 * TAU {
                continue;
            }
            match evaluate_turn_candidate_scalar(
                kind,
                exit_pose,
                entry_pose,
                exit_z_m,
                entry_z_m,
                segs,
                need_goal_check,
                checker,
                req_clearance,
                robot,
                cfg,
                scratch_wps,
                scratch_rev,
            ) {
                Ok(turn) => {
                    if (turn.max_curvature_inv_m as f64) > max_curv_limit {
                        continue;
                    }
                    let slot = if turn.uses_reverse {
                        &mut best_reverse
                    } else {
                        &mut best_forward
                    };
                    let better = match slot {
                        None => true,
                        Some((cur, _)) => {
                            let score_new =
                                turn.energy_wh as f64 + 0.002 * (turn.distance_m as f64);
                            let score_cur =
                                cur.energy_wh as f64 + 0.002 * (cur.distance_m as f64);
                            score_new < score_cur
                        }
                    };
                    if better {
                        *slot = Some((
                            turn,
                            TurnSpec {
                                segs,
                                is_skid_steer: false,
                            },
                        ));
                    }
                }
                Err(h) => {
                    let SegmentHazard::SlopeExceeded { long_slope_pct, .. } = h;
                    if !long_slope_pct.is_nan() {
                        saw_hazard = Some(h);
                    }
                }
            }
        }
        if best_forward.is_some() || (force_fishtail && best_reverse.is_some()) {
            break;
        }
    }

    match (best_forward, best_reverse) {
        (Some(fwd), Some(rev)) => {
            let rev_eff = (rev.0.energy_wh as f64) * (cfg.reverse_penalty_factor as f64).max(1.0);
            if (fwd.0.energy_wh as f64) <= rev_eff * 1.15 {
                Ok(fwd)
            } else {
                Ok(rev)
            }
        }
        (Some(fwd), None) => Ok(fwd),
        (None, Some(rev)) => Ok(rev),
        (None, None) => {
            if let Some(hazard) = saw_hazard {
                Err(PlanError::HazardDetected {
                    row_id: None,
                    segment_index: 0,
                    hazard,
                })
            } else {
                Err(PlanError::InfeasibleHeadlandTurn {
                    from_row_id: 0,
                    to_row_id: 0,
                    reason: String::from(
                        "no kinematic turn stays within headland boundary and slope limits",
                    ),
                })
            }
        }
    }
}

/// Closed-form maximum lateral cross-slope (`%`) experienced during an in-place skid-steer
/// pivot at `xy` sweeping from `h_from` to `h_to` along the shortest angular arc.
#[inline]
pub(crate) fn skid_steer_pivot_max_cross_slope(
    xy: [f64; 2],
    h_from: f64,
    h_to: f64,
    dem: Option<&DemGrid>,
) -> f64 {
    let Some(grid) = dem else {
        return 0.0;
    };
    let (gx, gy) = grid.sample_gradient(xy[0], xy[1]);
    let grad_mag = hypot(gx, gy);
    if grad_mag <= 1e-12 {
        return 0.0;
    }
    let c0 = fabs(100.0 * (-gx * sin(h_from) + gy * cos(h_from)));
    let c1 = fabs(100.0 * (-gx * sin(h_to) + gy * cos(h_to)));
    let mut best = c0.max(c1);
    let delta = angle_diff(h_to, h_from);
    if fabs(delta) > 1e-9 {
        let th_max = atan2(-gx, gy);
        let th_min = wrap_angle(th_max + PI);
        for cand in [th_max, th_min] {
            let in_span = if delta > 0.0 {
                wrap_angle_2pi(cand - h_from) <= delta + 1e-9
            } else {
                wrap_angle_2pi(h_from - cand) <= (-delta) + 1e-9
            };
            if in_span {
                best = best.max(100.0 * grad_mag);
            }
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn plan_skid_steer_turn_eval(
    exit_pose: Pose2D,
    exit_z_m: f64,
    entry_pose: Pose2D,
    entry_z_m: f64,
    checker: HeadlandChecker<'_>,
    effective_clearance: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
    waypoints: &mut Vec<[f64; 3]>,
) -> Result<TurnEval, PlanError> {
    let dist = dist_2d([exit_pose.x_m, exit_pose.y_m], [entry_pose.x_m, entry_pose.y_m]);
    let step_m = (cfg.arc_sample_step_m as f64).clamp(0.1, 2.0);
    let n = if dist > 1e-6 {
        (ceil(dist / step_m) as usize).clamp(1, MAX_SAMPLES_PER_SEG)
    } else {
        1
    };

    waypoints.clear();
    if waypoints.capacity() < n + 1 {
        waypoints.reserve(n + 1 - waypoints.len());
    }
    for k in 0..=n {
        let t = (k as f64) / (n as f64);
        let x = exit_pose.x_m + t * (entry_pose.x_m - exit_pose.x_m);
        let y = exit_pose.y_m + t * (entry_pose.y_m - exit_pose.y_m);
        waypoints.push([x, y, t * dist]);
    }

    if !checker.polyline_inside(waypoints, effective_clearance) {
        return Err(PlanError::InfeasibleHeadlandTurn {
            from_row_id: 0,
            to_row_id: 0,
            reason: String::from("skid-steer transit leaves headland clearance boundary"),
        });
    }

    let (total_dist, mut total_dur, mut total_wh, max_long, mut max_cross) =
        eval_forward_turn_fused(waypoints, exit_z_m, entry_z_m, dist, robot, cfg.dem.as_ref())
            .map_err(|hazard| PlanError::HazardDetected {
                row_id: None,
                segment_index: 0,
                hazard,
            })?;

    let (total_angle, pivot_cross) = if dist > 1e-6 {
        let seg_h = heading_2d([exit_pose.x_m, exit_pose.y_m], [entry_pose.x_m, entry_pose.y_m]);
        let p1 = skid_steer_pivot_max_cross_slope(
            [exit_pose.x_m, exit_pose.y_m],
            exit_pose.heading_rad,
            seg_h,
            cfg.dem.as_ref(),
        );
        let p2 = skid_steer_pivot_max_cross_slope(
            [entry_pose.x_m, entry_pose.y_m],
            seg_h,
            entry_pose.heading_rad,
            cfg.dem.as_ref(),
        );
        (
            fabs(angle_diff(seg_h, exit_pose.heading_rad))
                + fabs(angle_diff(entry_pose.heading_rad, seg_h)),
            p1.max(p2),
        )
    } else {
        let p = skid_steer_pivot_max_cross_slope(
            [exit_pose.x_m, exit_pose.y_m],
            exit_pose.heading_rad,
            entry_pose.heading_rad,
            cfg.dem.as_ref(),
        );
        (fabs(angle_diff(entry_pose.heading_rad, exit_pose.heading_rad)), p)
    };

    if pivot_cross > (robot.max_cross_slope_pct as f64) + 1e-5 {
        return Err(PlanError::HazardDetected {
            row_id: None,
            segment_index: 0,
            hazard: SegmentHazard::SlopeExceeded {
                long_slope_pct: 0.0,
                max_long_slope_pct: robot.max_long_slope_pct,
                cross_slope_pct: pivot_cross as f32,
                max_cross_slope_pct: robot.max_cross_slope_pct,
            },
        });
    }
    if pivot_cross > max_cross {
        max_cross = pivot_cross;
    }

    total_wh += headland_scrub_energy_wh(total_angle, max_long.max(max_cross), cfg);
    let spin_dur = total_angle / 0.8;
    total_dur += spin_dur;
    total_wh += (robot.aux_power_w as f64) * spin_dur / 3600.0;

    Ok(TurnEval {
        kind: TurnKind::SkidSteer,
        distance_m: total_dist as f32,
        reverse_distance_m: 0.0,
        duration_s: total_dur as f32,
        energy_wh: total_wh as f32,
        total_turn_angle_rad: total_angle as f32,
        max_curvature_inv_m: 0.0,
        max_long_slope_pct: max_long as f32,
        max_cross_slope_pct: max_cross as f32,
        uses_reverse: false,
    })
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TransitCost {
    pub(crate) dist: f64,
    pub(crate) dur: f64,
    pub(crate) wh: f64,
    pub(crate) max_long: f64,
    pub(crate) max_cross: f64,
    pub(crate) max_curv: f64,
    /// `0` = direct, `1` = west corridor, `2` = east corridor.
    pub(crate) corridor_kind: u8,
}

/// Deterministic X coordinate of the West (`kind == 1`) or East (`kind == 2`) perimeter
/// corridor, adjusted when `R_min > 0` so Corner 1 is either eliminated (`L0 == 0`) or has
/// `L0 >= R_min` for an exact radius-`R_min` quarter-circle fillet.
#[inline]
fn corridor_side_x(
    dock_x: f64,
    field_bbox: [f64; 4],
    margin: f64,
    r: f64,
    corridor_kind: u8,
) -> f64 {
    match corridor_kind {
        1 => {
            let mut wx = field_bbox[0] - margin;
            if r > 1e-9 {
                if dock_x < wx && wx - dock_x < r {
                    wx = dock_x;
                } else if dock_x > wx && dock_x - wx < r {
                    wx = dock_x - r;
                }
            }
            wx
        }
        2 => {
            let mut ex = field_bbox[1] + margin;
            if r > 1e-9 {
                if dock_x > ex && dock_x - ex < r {
                    ex = dock_x;
                } else if dock_x < ex && ex - dock_x < r {
                    ex = dock_x + r;
                }
            }
            ex
        }
        _ => dock_x,
    }
}

#[inline]
fn build_transit_corners(
    p_from: [f64; 3],
    p_to: [f64; 3],
    side_x: f64,
    corridor_kind: u8,
) -> ([[f64; 2]; 4], usize) {
    match corridor_kind {
        1 | 2 => (
            [
                [p_from[0], p_from[1]],
                [side_x, p_from[1]],
                [side_x, p_to[1]],
                [p_to[0], p_to[1]],
            ],
            4,
        ),
        _ => (
            [[p_from[0], p_from[1]], [p_to[0], p_to[1]], [0.0, 0.0], [0.0, 0.0]],
            2,
        ),
    }
}

#[inline]
fn fillet_arc_steps(r: f64, cfg: &PlannerConfig) -> usize {
    let arc_step = (cfg.arc_sample_step_m as f64)
        .clamp(0.1, 2.0)
        .min(0.25 * r)
        .max(0.05);
    (ceil(FRAC_PI_2 * r / arc_step) as usize).clamp(4, 256)
}

#[derive(Clone, Copy, Debug)]
struct BiLegEval {
    dist: f64,
    dur: f64,
    wh_fwd: f64,
    wh_rev: f64,
    max_long: f64,
    max_cross: f64,
}

impl BiLegEval {
    #[inline]
    fn zero() -> Self {
        Self {
            dist: 0.0,
            dur: 0.0,
            wh_fwd: 0.0,
            wh_rev: 0.0,
            max_long: 0.0,
            max_cross: 0.0,
        }
    }

    #[inline]
    fn combine(self, next: Self) -> Self {
        Self {
            dist: self.dist + next.dist,
            dur: self.dur + next.dur,
            wh_fwd: self.wh_fwd + next.wh_fwd,
            wh_rev: self.wh_rev + next.wh_rev,
            max_long: self.max_long.max(next.max_long),
            max_cross: self.max_cross.max(next.max_cross),
        }
    }
}

/// Evaluates BOTH `a -> b` (`wh_fwd`) and `b -> a` (`wh_rev`) along one straight headland leg
/// in a single 8/4-wide relative-`f32` SIMD DEM + terramechanics pass with pure `f32x8`
/// accumulators reduced once after the 8-wide loop.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_single_leg_both_dirs(
    a: [f64; 2],
    z_a: f64,
    b: [f64; 2],
    z_b: f64,
    step_m: f64,
    robot: &RobotProfile,
    dem: Option<&DemGrid>,
) -> Result<BiLegEval, SegmentHazard> {
    let d = dist_2d(a, b);
    if !d.is_finite() {
        return Err(SegmentHazard::SlopeExceeded {
            long_slope_pct: f32::INFINITY,
            max_long_slope_pct: robot.max_long_slope_pct,
            cross_slope_pct: 0.0,
            max_cross_slope_pct: robot.max_cross_slope_pct,
        });
    }
    if d <= 1e-9 {
        return Ok(BiLegEval::zero());
    }

    // Exact `f64` evaluation when no DEM is present (single linear leg, full precision at any
    // altitude — prevents `f32` cancellation in `z_b - z_a` at `>= 1000 m`).
    if dem.is_none() {
        let dz = z_b - z_a;
        let long_pct = 100.0 * dz / d;
        let abs_l = fabs(long_pct);
        if abs_l > (robot.max_long_slope_pct as f64) + 1e-5 {
            return Err(SegmentHazard::SlopeExceeded {
                long_slope_pct: long_pct as f32,
                max_long_slope_pct: robot.max_long_slope_pct,
                cross_slope_pct: 0.0,
                max_cross_slope_pct: robot.max_cross_slope_pct,
            });
        }
        let v = (robot.headland_speed_m_s as f64).max(1e-6);
        let mg_v = (robot.mass_kg as f64) * crate::types::GRAVITY_M_S2 * v;
        let inv_drive = 1.0 / (robot.drive_efficiency as f64);
        let regen = robot.regen_efficiency as f64;
        let aux = robot.aux_power_w as f64;
        let ds = sqrt(d * d + dz * dz);
        let inv_ds = 1.0 / ds;
        let roll_t = (robot.rolling_coeff as f64) * (d * inv_ds);
        let grade_t = dz * inv_ds;
        let p_fwd = mg_v * (roll_t + grade_t);
        let p_rev = mg_v * (roll_t - grade_t);
        let pd_fwd = if p_fwd >= 0.0 {
            p_fwd * inv_drive
        } else {
            p_fwd * regen
        };
        let pd_rev = if p_rev >= 0.0 {
            p_rev * inv_drive
        } else {
            p_rev * regen
        };
        let dur = ds / v;
        let dur_h = dur / 3600.0;
        return Ok(BiLegEval {
            dist: ds,
            dur,
            wh_fwd: (pd_fwd + aux).max(0.0) * dur_h,
            wh_rev: (pd_rev + aux).max(0.0) * dur_h,
            max_long: abs_l,
            max_cross: 0.0,
        });
    }

    let c_rr = robot.rolling_coeff;
    let v = robot.headland_speed_m_s.max(1e-6);
    let inv_v = 1.0_f32 / v;
    let inv_drive = 1.0_f32 / robot.drive_efficiency;
    let regen = robot.regen_efficiency;
    let aux = robot.aux_power_w;
    let max_long_lim = robot.max_long_slope_pct + 1e-5;
    let max_cross_lim = robot.max_cross_slope_pct + 1e-5;
    let mg_v = robot.mass_kg * (crate::types::GRAVITY_M_S2 as f32) * v;
    let inv_3600 = 1.0_f32 / 3600.0;

    let n = (ceil(d / step_m) as usize).clamp(1, MAX_SAMPLES_PER_SEG);
    let ux = ((b[0] - a[0]) / d) as f32;
    let uy = ((b[1] - a[1]) / d) as f32;
    let ds_horiz = (d / (n as f64)) as f32;
    let ds_h2 = ds_horiz * ds_horiz;
    if !ds_horiz.is_finite() || ds_horiz <= 0.0 || !ds_h2.is_finite() {
        return Err(SegmentHazard::SlopeExceeded {
            long_slope_pct: f32::INFINITY,
            max_long_slope_pct: robot.max_long_slope_pct,
            cross_slope_pct: 0.0,
            max_cross_slope_pct: robot.max_cross_slope_pct,
        });
    }
    let inv_ds_horiz = 1.0_f32 / ds_horiz;
    let dx_step_f64 = (b[0] - a[0]) / (n as f64);
    let dy_step_f64 = (b[1] - a[1]) / (n as f64);

    let mut total_dist = 0.0_f64;
    let mut total_dur = 0.0_f64;
    let mut total_fwd_wh = 0.0_f64;
    let mut total_rev_wh = 0.0_f64;
    let mut max_long = 0.0_f32;
    let mut max_cross = 0.0_f32;

    let (oe, on) = dem.map_or((a[0], a[1]), |g| (g.origin_east_m, g.origin_north_m));
    let ax_rel_f64 = a[0] - oe;
    let ay_rel_f64 = a[1] - on;
    let ax_rel = ax_rel_f64 as f32;
    let ay_rel = ay_rel_f64 as f32;
    let z_ref = z_a;
    let z_ref_hi = z_ref as f32;
    let z_ref_lo = (z_ref - z_ref_hi as f64) as f32;
    let ez_a = 0.0_f32;
    let ez_b = (z_b - z_ref) as f32;

    let mut prev_z = ez_a;
    let mut prev_grad = if let Some(grid) = dem {
        let (_, gx, gy) = grid.sample_elev_and_grad_f32(ax_rel, ay_rel);
        (gx, gy)
    } else {
        (0.0_f32, 0.0_f32)
    };

    let mut k = 1usize;
    if let Some(grid) = dem {
        // 8-wide relative-`f32` main loop keeping accumulators in 256-bit `ymm` registers and
        // reducing once after the loop (zero per-iteration horizontal sums or `f32 -> f64` casts).
        let inv_v_3600 = inv_v * inv_3600;
        let mut v_dist = [0.0_f32; 8];
        let mut v_fwd = [0.0_f32; 8];
        let mut v_rev = [0.0_f32; 8];
        let mut v_ml = [0.0_f32; 8];
        let mut v_mc = [0.0_f32; 8];
        while k + 7 <= n {
            let kf0 = k as f64;
            let xs = [
                (ax_rel_f64 + kf0 * dx_step_f64) as f32,
                (ax_rel_f64 + (kf0 + 1.0) * dx_step_f64) as f32,
                (ax_rel_f64 + (kf0 + 2.0) * dx_step_f64) as f32,
                (ax_rel_f64 + (kf0 + 3.0) * dx_step_f64) as f32,
                (ax_rel_f64 + (kf0 + 4.0) * dx_step_f64) as f32,
                (ax_rel_f64 + (kf0 + 5.0) * dx_step_f64) as f32,
                (ax_rel_f64 + (kf0 + 6.0) * dx_step_f64) as f32,
                (ax_rel_f64 + (kf0 + 7.0) * dx_step_f64) as f32,
            ];
            let ys = [
                (ay_rel_f64 + kf0 * dy_step_f64) as f32,
                (ay_rel_f64 + (kf0 + 1.0) * dy_step_f64) as f32,
                (ay_rel_f64 + (kf0 + 2.0) * dy_step_f64) as f32,
                (ay_rel_f64 + (kf0 + 3.0) * dy_step_f64) as f32,
                (ay_rel_f64 + (kf0 + 4.0) * dy_step_f64) as f32,
                (ay_rel_f64 + (kf0 + 5.0) * dy_step_f64) as f32,
                (ay_rel_f64 + (kf0 + 6.0) * dy_step_f64) as f32,
                (ay_rel_f64 + (kf0 + 7.0) * dy_step_f64) as f32,
            ];
            let (mut zs, gxs, gys) = grid.sample_elev_and_grad_x8_f32(xs, ys);
            for z in &mut zs {
                *z = (*z - z_ref_hi) - z_ref_lo;
            }
            if k + 7 == n {
                zs[7] = ez_b;
            }
            let z_prevs = [
                prev_z, zs[0], zs[1], zs[2], zs[3], zs[4], zs[5], zs[6],
            ];
            let gx_prevs = [
                prev_grad.0,
                gxs[0],
                gxs[1],
                gxs[2],
                gxs[3],
                gxs[4],
                gxs[5],
                gxs[6],
            ];
            let gy_prevs = [
                prev_grad.1,
                gys[0],
                gys[1],
                gys[2],
                gys[3],
                gys[4],
                gys[5],
                gys[6],
            ];
            let mut dzs = [0.0_f32; 8];
            let mut ds2 = [0.0_f32; 8];
            for lane in 0..8 {
                let dz = zs[lane] - z_prevs[lane];
                dzs[lane] = dz;
                ds2[lane] = ds_h2 + dz * dz;
            }
            let dss = sqrt_x8_f32(ds2);
            let mut flag = false;
            for lane in 0..8 {
                let dz = dzs[lane];
                let long_pct = 100.0_f32 * dz * inv_ds_horiz;
                let gx = 0.5_f32 * (gx_prevs[lane] + gxs[lane]);
                let gy = 0.5_f32 * (gy_prevs[lane] + gys[lane]);
                let cross_pct = 100.0_f32 * (gx * (-uy) + gy * ux);
                let abs_long = fabs_f32(long_pct);
                let abs_cross = fabs_f32(cross_pct);
                let ok = (abs_long <= max_long_lim) & (abs_cross <= max_cross_lim);
                flag |= !ok;
                let ds = dss[lane];
                let inv_ds = 1.0_f32 / ds;
                let roll_t = c_rr * (ds_horiz * inv_ds);
                let grade_t = dz * inv_ds;
                let p_fwd = mg_v * (roll_t + grade_t);
                let p_rev = mg_v * (roll_t - grade_t);
                let pd_fwd = if p_fwd >= 0.0 {
                    p_fwd * inv_drive
                } else {
                    p_fwd * regen
                };
                let pd_rev = if p_rev >= 0.0 {
                    p_rev * inv_drive
                } else {
                    p_rev * regen
                };
                let dur_h = ds * inv_v_3600;
                v_dist[lane] += ds;
                v_fwd[lane] += (pd_fwd + aux).max(0.0) * dur_h;
                v_rev[lane] += (pd_rev + aux).max(0.0) * dur_h;
                v_ml[lane] = v_ml[lane].max(abs_long);
                v_mc[lane] = v_mc[lane].max(abs_cross);
            }
            if flag {
                for lane in 0..8 {
                    let long_pct = 100.0_f32 * dzs[lane] * inv_ds_horiz;
                    let gx = 0.5_f32 * (gx_prevs[lane] + gxs[lane]);
                    let gy = 0.5_f32 * (gy_prevs[lane] + gys[lane]);
                    let cross_pct = 100.0_f32 * (gx * (-uy) + gy * ux);
                    if fabs_f32(long_pct) > max_long_lim || fabs_f32(cross_pct) > max_cross_lim {
                        return Err(SegmentHazard::SlopeExceeded {
                            long_slope_pct: long_pct,
                            max_long_slope_pct: robot.max_long_slope_pct,
                            cross_slope_pct: cross_pct,
                            max_cross_slope_pct: robot.max_cross_slope_pct,
                        });
                    }
                }
            }
            prev_z = zs[7];
            prev_grad = (gxs[7], gys[7]);
            k += 8;
        }
        let s_sum = ((v_dist[0] + v_dist[1]) + (v_dist[2] + v_dist[3]))
            + ((v_dist[4] + v_dist[5]) + (v_dist[6] + v_dist[7]));
        let f_sum = ((v_fwd[0] + v_fwd[1]) + (v_fwd[2] + v_fwd[3]))
            + ((v_fwd[4] + v_fwd[5]) + (v_fwd[6] + v_fwd[7]));
        let r_sum = ((v_rev[0] + v_rev[1]) + (v_rev[2] + v_rev[3]))
            + ((v_rev[4] + v_rev[5]) + (v_rev[6] + v_rev[7]));
        total_dist += s_sum as f64;
        total_dur += (s_sum as f64) / (v as f64);
        total_fwd_wh += f_sum as f64;
        total_rev_wh += r_sum as f64;
        let ml = v_ml[0]
            .max(v_ml[1])
            .max(v_ml[2].max(v_ml[3]))
            .max(v_ml[4].max(v_ml[5]).max(v_ml[6].max(v_ml[7])));
        let mc = v_mc[0]
            .max(v_mc[1])
            .max(v_mc[2].max(v_mc[3]))
            .max(v_mc[4].max(v_mc[5]).max(v_mc[6].max(v_mc[7])));
        if ml > max_long {
            max_long = ml;
        }
        if mc > max_cross {
            max_cross = mc;
        }
        while k + 3 <= n {
            let kf0 = k as f64;
            let xs = [
                (ax_rel_f64 + kf0 * dx_step_f64) as f32,
                (ax_rel_f64 + (kf0 + 1.0) * dx_step_f64) as f32,
                (ax_rel_f64 + (kf0 + 2.0) * dx_step_f64) as f32,
                (ax_rel_f64 + (kf0 + 3.0) * dx_step_f64) as f32,
            ];
            let ys = [
                (ay_rel_f64 + kf0 * dy_step_f64) as f32,
                (ay_rel_f64 + (kf0 + 1.0) * dy_step_f64) as f32,
                (ay_rel_f64 + (kf0 + 2.0) * dy_step_f64) as f32,
                (ay_rel_f64 + (kf0 + 3.0) * dy_step_f64) as f32,
            ];
            let (mut zs, gxs, gys) = grid.sample_elev_and_grad_x4_f32(xs, ys);
            for z in &mut zs {
                *z = (*z - z_ref_hi) - z_ref_lo;
            }
            if k + 3 == n {
                zs[3] = ez_b;
            }
            let z_prevs = [prev_z, zs[0], zs[1], zs[2]];
            let gx_prevs = [prev_grad.0, gxs[0], gxs[1], gxs[2]];
            let gy_prevs = [prev_grad.1, gys[0], gys[1], gys[2]];
            let mut dzs = [0.0_f32; 4];
            let mut ds2 = [0.0_f32; 4];
            for lane in 0..4 {
                let dz = zs[lane] - z_prevs[lane];
                dzs[lane] = dz;
                ds2[lane] = ds_h2 + dz * dz;
            }
            let dss = sqrt_x4_f32(ds2);
            let mut flag = false;
            let mut l_fwd = [0.0_f32; 4];
            let mut l_rev = [0.0_f32; 4];
            let mut l_al = [0.0_f32; 4];
            let mut l_ac = [0.0_f32; 4];
            for lane in 0..4 {
                let dz = dzs[lane];
                let long_pct = 100.0_f32 * dz * inv_ds_horiz;
                let gx = 0.5_f32 * (gx_prevs[lane] + gxs[lane]);
                let gy = 0.5_f32 * (gy_prevs[lane] + gys[lane]);
                let cross_pct = 100.0_f32 * (gx * (-uy) + gy * ux);
                let abs_long = fabs_f32(long_pct);
                let abs_cross = fabs_f32(cross_pct);
                let ok = (abs_long <= max_long_lim) & (abs_cross <= max_cross_lim);
                flag |= !ok;
                let ds = dss[lane];
                let inv_ds = 1.0_f32 / ds;
                let roll_t = c_rr * (ds_horiz * inv_ds);
                let grade_t = dz * inv_ds;
                let p_fwd = mg_v * (roll_t + grade_t);
                let p_rev = mg_v * (roll_t - grade_t);
                let pd_fwd = if p_fwd >= 0.0 {
                    p_fwd * inv_drive
                } else {
                    p_fwd * regen
                };
                let pd_rev = if p_rev >= 0.0 {
                    p_rev * inv_drive
                } else {
                    p_rev * regen
                };
                let dur_h = ds * inv_v * inv_3600;
                l_fwd[lane] = (pd_fwd + aux).max(0.0) * dur_h;
                l_rev[lane] = (pd_rev + aux).max(0.0) * dur_h;
                l_al[lane] = abs_long;
                l_ac[lane] = abs_cross;
            }
            if flag {
                for lane in 0..4 {
                    let long_pct = 100.0_f32 * dzs[lane] * inv_ds_horiz;
                    let gx = 0.5_f32 * (gx_prevs[lane] + gxs[lane]);
                    let gy = 0.5_f32 * (gy_prevs[lane] + gys[lane]);
                    let cross_pct = 100.0_f32 * (gx * (-uy) + gy * ux);
                    if fabs_f32(long_pct) > max_long_lim || fabs_f32(cross_pct) > max_cross_lim {
                        return Err(SegmentHazard::SlopeExceeded {
                            long_slope_pct: long_pct,
                            max_long_slope_pct: robot.max_long_slope_pct,
                            cross_slope_pct: cross_pct,
                            max_cross_slope_pct: robot.max_cross_slope_pct,
                        });
                    }
                }
            }
            let s_sum = (dss[0] + dss[1]) + (dss[2] + dss[3]);
            total_dist += s_sum as f64;
            total_dur += (s_sum * inv_v) as f64;
            total_fwd_wh += ((l_fwd[0] + l_fwd[1]) + (l_fwd[2] + l_fwd[3])) as f64;
            total_rev_wh += ((l_rev[0] + l_rev[1]) + (l_rev[2] + l_rev[3])) as f64;
            let ml = l_al[0].max(l_al[1]).max(l_al[2].max(l_al[3]));
            let mc = l_ac[0].max(l_ac[1]).max(l_ac[2].max(l_ac[3]));
            if ml > max_long {
                max_long = ml;
            }
            if mc > max_cross {
                max_cross = mc;
            }
            prev_z = zs[3];
            prev_grad = (gxs[3], gys[3]);
            k += 4;
        }
    }

    while k <= n {
        let kf = k as f64;
        let x = (a[0] + kf * dx_step_f64 - oe) as f32;
        let y = (a[1] + kf * dy_step_f64 - on) as f32;
        let is_final = k == n;
        let (z, cur_grad) = if let Some(grid) = dem {
            let (gz, gx, gy) = grid.sample_elev_and_grad_f32(x, y);
            (
                if is_final {
                    ez_b
                } else {
                    (gz as f64 - z_ref) as f32
                },
                (gx, gy),
            )
        } else {
            let lz = if is_final {
                ez_b
            } else {
                ez_a + ((kf as f32) / (n as f32)) * (ez_b - ez_a)
            };
            (lz, (0.0_f32, 0.0_f32))
        };

        let dz = z - prev_z;
        let long_pct = 100.0_f32 * dz * inv_ds_horiz;
        let cross_pct = if dem.is_some() {
            let gx = 0.5_f32 * (prev_grad.0 + cur_grad.0);
            let gy = 0.5_f32 * (prev_grad.1 + cur_grad.1);
            100.0_f32 * (gx * (-uy) + gy * ux)
        } else {
            0.0
        };
        let abs_long = fabs_f32(long_pct);
        let abs_cross = fabs_f32(cross_pct);
        if abs_long > max_long_lim || abs_cross > max_cross_lim {
            return Err(SegmentHazard::SlopeExceeded {
                long_slope_pct: long_pct,
                max_long_slope_pct: robot.max_long_slope_pct,
                cross_slope_pct: cross_pct,
                max_cross_slope_pct: robot.max_cross_slope_pct,
            });
        }
        let ds = sqrt_f32(ds_h2 + dz * dz);
        let inv_ds = 1.0_f32 / ds;
        let roll_t = c_rr * (ds_horiz * inv_ds);
        let grade_t = dz * inv_ds;
        let p_fwd = mg_v * (roll_t + grade_t);
        let p_rev = mg_v * (roll_t - grade_t);
        let pd_fwd = if p_fwd >= 0.0 {
            p_fwd * inv_drive
        } else {
            p_fwd * regen
        };
        let pd_rev = if p_rev >= 0.0 {
            p_rev * inv_drive
        } else {
            p_rev * regen
        };
        let dur = ds * inv_v;
        let dur_h = dur * inv_3600;
        total_dist += ds as f64;
        total_dur += dur as f64;
        total_fwd_wh += ((pd_fwd + aux).max(0.0) * dur_h) as f64;
        total_rev_wh += ((pd_rev + aux).max(0.0) * dur_h) as f64;
        if abs_long > max_long {
            max_long = abs_long;
        }
        if abs_cross > max_cross {
            max_cross = abs_cross;
        }
        prev_z = z;
        prev_grad = cur_grad;
        k += 1;
    }

    Ok(BiLegEval {
        dist: total_dist,
        dur: total_dur,
        wh_fwd: total_fwd_wh,
        wh_rev: total_rev_wh,
        max_long: max_long as f64,
        max_cross: max_cross as f64,
    })
}

/// Out-of-line cold wrapper for `eval_single_leg_both_dirs` (called once per mission for
/// `leg0`, or on `dem == None` multi-corner paths) so `BuildRowsChunkOp` only inlines ONE copy.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn eval_single_leg_both_dirs_cold(
    a: [f64; 2],
    z_a: f64,
    b: [f64; 2],
    z_b: f64,
    step_m: f64,
    robot: &RobotProfile,
    dem: Option<&DemGrid>,
) -> Result<BiLegEval, SegmentHazard> {
    eval_single_leg_both_dirs(a, z_a, b, z_b, step_m, robot, dem)
}

/// Evaluates a single short straight sub-step (`d <= step_m`, `n = 1`) in both directions
/// without duplicating the 8-wide loop (used for vertical corridor prefix extension, fillets,
/// and remainders).
#[inline(always)]
fn eval_one_step_both_dirs(
    a: [f64; 2],
    z_a: f64,
    b: [f64; 2],
    z_b: f64,
    robot: &RobotProfile,
    dem: &DemGrid,
) -> Result<BiLegEval, SegmentHazard> {
    let d = dist_2d(a, b);
    if !d.is_finite() {
        return Err(SegmentHazard::SlopeExceeded {
            long_slope_pct: f32::INFINITY,
            max_long_slope_pct: robot.max_long_slope_pct,
            cross_slope_pct: 0.0,
            max_cross_slope_pct: robot.max_cross_slope_pct,
        });
    }
    if d <= 1e-9 {
        return Ok(BiLegEval::zero());
    }
    let ux = ((b[0] - a[0]) / d) as f32;
    let uy = ((b[1] - a[1]) / d) as f32;
    let dsh = d as f32;
    let dz_f64 = z_b - z_a;
    let dz = dz_f64 as f32;
    let long_pct_f64 = 100.0 * dz_f64 / d;
    let long_pct = long_pct_f64 as f32;
    let (_, gx0, gy0) = dem.sample_elev_and_grad_f32(
        (a[0] - dem.origin_east_m) as f32,
        (a[1] - dem.origin_north_m) as f32,
    );
    let (_, gx1, gy1) = dem.sample_elev_and_grad_f32(
        (b[0] - dem.origin_east_m) as f32,
        (b[1] - dem.origin_north_m) as f32,
    );
    let cross_pct = 100.0_f32 * (0.5_f32 * (gx0 + gx1) * (-uy) + 0.5_f32 * (gy0 + gy1) * ux);
    let abs_l = fabs(long_pct_f64);
    let abs_c = fabs_f32(cross_pct);
    if abs_l > (robot.max_long_slope_pct as f64) + 1e-5 || abs_c > robot.max_cross_slope_pct + 1e-5
    {
        return Err(SegmentHazard::SlopeExceeded {
            long_slope_pct: long_pct,
            max_long_slope_pct: robot.max_long_slope_pct,
            cross_slope_pct: cross_pct,
            max_cross_slope_pct: robot.max_cross_slope_pct,
        });
    }
    let v = robot.headland_speed_m_s.max(1e-6);
    let mg_v = robot.mass_kg * (crate::types::GRAVITY_M_S2 as f32) * v;
    let inv_drive = 1.0_f32 / robot.drive_efficiency;
    let regen = robot.regen_efficiency;
    let aux = robot.aux_power_w;
    let ds = sqrt_f32(dsh * dsh + dz * dz);
    let inv_ds = 1.0_f32 / ds;
    let roll_t = robot.rolling_coeff * (dsh * inv_ds);
    let grade_t = dz * inv_ds;
    let p_fwd = mg_v * (roll_t + grade_t);
    let p_rev = mg_v * (roll_t - grade_t);
    let pd_fwd = if p_fwd >= 0.0 {
        p_fwd * inv_drive
    } else {
        p_fwd * regen
    };
    let pd_rev = if p_rev >= 0.0 {
        p_rev * inv_drive
    } else {
        p_rev * regen
    };
    let dur = (ds as f64) / (v as f64);
    let dur_h = dur / 3600.0;
    Ok(BiLegEval {
        dist: ds as f64,
        dur,
        wh_fwd: ((pd_fwd + aux).max(0.0) as f64) * dur_h,
        wh_rev: ((pd_rev + aux).max(0.0) as f64) * dur_h,
        max_long: abs_l,
        max_cross: abs_c as f64,
    })
}

/// Samples a DEM elevation using the exact same relative-`f32` bilinear kernel as
/// `fill_waypoint_z` and `eval_single_leg_both_dirs`, ensuring bit-identical interior elevations
/// between prefix evaluation and materialized transit waypoints.
#[inline(always)]
fn sample_dem_z_matched(dem: &DemGrid, x: f64, y: f64) -> f64 {
    let (z, _, _) = dem.sample_elev_and_grad_f32(
        (x - dem.origin_east_m) as f32,
        (y - dem.origin_north_m) as f32,
    );
    z as f64
}

/// Evaluates a single 90° quarter-circle corridor fillet in BOTH directions (`a -> b` and
/// `b -> a`) against `dem` using the exact same angular discretization emitted by
/// `push_quarter_fillet_xy`.
///
/// - `is_corner1 == true`: horizontal (`sx` along X) turning into vertical (`sy` along Y)
///   around center `(corner_x - sx * r, corner_y + sy * r)`.
/// - `is_corner1 == false`: vertical (`sy` along Y) turning into horizontal (`sx` along X)
///   around center `(corner_x + sx * r, corner_y - sy * r)`.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn eval_quarter_fillet_both_dirs_dem(
    corner_x: f64,
    corner_y: f64,
    sx: f64,
    sy: f64,
    r: f64,
    is_corner1: bool,
    n_arc: usize,
    z_start: f64,
    z_end: f64,
    robot: &RobotProfile,
    dem: &DemGrid,
) -> Result<BiLegEval, SegmentHazard> {
    let mut acc = BiLegEval::zero();
    let (mut prev_p, mut prev_z) = if is_corner1 {
        ([corner_x - sx * r, corner_y], z_start)
    } else {
        ([corner_x, corner_y - sy * r], z_start)
    };
    let du = FRAC_PI_2 / (n_arc as f64);
    for k in 1..=n_arc {
        let u = (k as f64) * du;
        let next_p = if is_corner1 {
            [
                (corner_x - sx * r) + sx * r * sin(u),
                (corner_y + sy * r) - sy * r * cos(u),
            ]
        } else {
            [
                (corner_x + sx * r) - sx * r * cos(u),
                (corner_y - sy * r) + sy * r * sin(u),
            ]
        };
        let next_z = if k == n_arc {
            z_end
        } else {
            sample_dem_z_matched(dem, next_p[0], next_p[1])
        };
        let step = eval_one_step_both_dirs(prev_p, prev_z, next_p, next_z, robot, dem)?;
        acc = acc.combine(step);
        prev_p = next_p;
        prev_z = next_z;
    }
    Ok(acc)
}

/// Evaluates BOTH directions of a filleted perimeter corridor when `dem.is_none()` using the
/// exact same waypoint discretization as [`materialize_headland_transit`].
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn eval_corridor_no_dem_both_dirs(
    dock_xyz_m: [f64; 3],
    row_pt: [f64; 3],
    side_x: f64,
    t1: f64,
    t2: f64,
    step_m: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Result<(BiLegEval, f64), SegmentHazard> {
    let wps = build_corridor_waypoints_xy_z(
        dock_xyz_m,
        row_pt,
        side_x,
        t1,
        t2,
        step_m,
        robot,
        cfg,
        None,
    );
    let mut acc = BiLegEval::zero();
    for win in wps.windows(2) {
        let step = eval_single_leg_both_dirs_cold(
            [win[0][0], win[0][1]],
            win[0][2],
            [win[1][0], win[1][1]],
            win[1][2],
            step_m,
            robot,
            None,
        )?;
        acc = acc.combine(step);
    }
    let l0 = fabs(side_x - dock_xyz_m[0]);
    let l2 = fabs(row_pt[0] - side_x);
    let bend_ang = (if l0 > 1e-6 { FRAC_PI_2 } else { 0.0 })
        + (if l2 > 1e-6 { FRAC_PI_2 } else { 0.0 });
    let scrub = headland_scrub_energy_wh(bend_ang, acc.max_long.max(acc.max_cross), cfg);
    Ok((acc, scrub))
}

/// 1D cumulative prefix table along one vertical perimeter corridor (`x = side_x`), indexed by
/// integer `step_m` increments from `y_start1 = dock_y + sign * t1` in `+Y` (`pos`) and `-Y`
/// (`neg`). Base entries store `Leg 0 (trimmed) + Fillet 1` for each vertical direction so
/// evaluation and materialization share the exact same filleted trajectory and vertex grid.
#[derive(Default, Debug)]
struct VertCorridorPrefix {
    pos_base: Option<(f64, Result<BiLegEval, SegmentHazard>)>,
    neg_base: Option<(f64, Result<BiLegEval, SegmentHazard>)>,
    pos: Vec<(f64, Result<BiLegEval, SegmentHazard>)>,
    neg: Vec<(f64, Result<BiLegEval, SegmentHazard>)>,
}

impl VertCorridorPrefix {
    fn clear(&mut self) {
        self.pos_base = None;
        self.neg_base = None;
        self.pos.clear();
        self.neg.clear();
    }
}

/// Mission-scoped cache for shared `dock <-> headland_corner` perimeter transit legs.
///
/// Precomputes the shared West/East dock-to-corridor legs (including radius-`R_min` Corner 1
/// fillets when `R_min > 0`) once and extends 1D vertical corridor prefix tables lazily in
/// `step_m` increments so per-row vertical prefix evaluation is O(1) + 1 short remainder step
/// even when every row has a distinct endpoint `y`.
#[derive(Default, Debug)]
pub(crate) struct DockTransitCache {
    dock_xyz_m: [f64; 3],
    field_bbox: [f64; 4],
    margin: f64,
    r_min: f64,
    step_m: f64,
    west_x: f64,
    east_x: f64,
    has_dem: bool,
    west: VertCorridorPrefix,
    east: VertCorridorPrefix,
}

impl DockTransitCache {
    #[cfg(feature = "parallel")]
    pub(crate) fn new(
        dock_xyz_m: [f64; 3],
        field_bbox: [f64; 4],
        robot: &RobotProfile,
        cfg: &PlannerConfig,
    ) -> Self {
        let mut s = Self::default();
        s.reset(dock_xyz_m, field_bbox, robot, cfg);
        s
    }

    pub(crate) fn reset(
        &mut self,
        dock_xyz_m: [f64; 3],
        field_bbox: [f64; 4],
        robot: &RobotProfile,
        cfg: &PlannerConfig,
    ) {
        let r_min = robot.min_turn_radius_m as f64;
        let margin = r_min.max(1.5);
        self.dock_xyz_m = dock_xyz_m;
        self.field_bbox = field_bbox;
        self.margin = margin;
        self.r_min = r_min;
        self.step_m = transit_step_m(cfg);
        self.west_x = corridor_side_x(dock_xyz_m[0], field_bbox, margin, r_min, 1);
        self.east_x = corridor_side_x(dock_xyz_m[0], field_bbox, margin, r_min, 2);
        self.has_dem = cfg.dem.is_some();
        self.west.clear();
        self.east.clear();
    }

    /// Evaluates `Leg 0 (trimmed) + Fillet 1 + Vertical Leg 1 (to y_end1)` on `x = side_x`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn get_or_eval_prefix(
        &mut self,
        corridor_kind: u8,
        sign_y: f64,
        t1: f64,
        y_end1: f64,
        robot: &RobotProfile,
        cfg: &PlannerConfig,
        dem: &DemGrid,
    ) -> (f64, Result<BiLegEval, SegmentHazard>) {
        let side_x = if corridor_kind == 1 {
            self.west_x
        } else {
            self.east_x
        };
        let dock_x = self.dock_xyz_m[0];
        let dock_y = self.dock_xyz_m[1];
        let dock_z = self.dock_xyz_m[2];
        let step_m = self.step_m;
        let y_start1 = dock_y + sign_y * t1;
        let vp = if corridor_kind == 1 {
            &mut self.west
        } else {
            &mut self.east
        };
        let base_slot = if sign_y >= 0.0 {
            &mut vp.pos_base
        } else {
            &mut vp.neg_base
        };

        let (z_start1, base_res) = *base_slot.get_or_insert_with(|| {
            let z_s1 = if t1 <= 1e-9 && fabs(side_x - dock_x) <= 1e-9 {
                dock_z
            } else {
                sample_dem_z_matched(dem, side_x, y_start1)
            };
            let sx0 = if side_x >= dock_x { 1.0 } else { -1.0 };
            let p1_in_x = side_x - sx0 * t1;
            let l0_len = fabs(p1_in_x - dock_x);
            let (z_p1_in, l0_res) = if l0_len > 1e-9 {
                let z_in = if t1 > 1e-9 {
                    sample_dem_z_matched(dem, p1_in_x, dock_y)
                } else {
                    z_s1
                };
                let ev = eval_single_leg_both_dirs_cold(
                    [dock_x, dock_y],
                    dock_z,
                    [p1_in_x, dock_y],
                    z_in,
                    step_m,
                    robot,
                    Some(dem),
                );
                (z_in, ev)
            } else {
                (dock_z, Ok(BiLegEval::zero()))
            };
            let combined = match l0_res {
                Err(h) => Err(h),
                Ok(l0) => {
                    if t1 > 1e-9 {
                        let n_arc = fillet_arc_steps(t1, cfg);
                        eval_quarter_fillet_both_dirs_dem(
                            side_x,
                            dock_y,
                            sx0,
                            sign_y,
                            t1,
                            true,
                            n_arc,
                            z_p1_in,
                            z_s1,
                            robot,
                            dem,
                        )
                        .map(|f1| l0.combine(f1))
                    } else {
                        Ok(l0)
                    }
                }
            };
            (z_s1, combined)
        });

        let z_end1 = sample_dem_z_matched(dem, side_x, y_end1);
        let Ok(base) = base_res else {
            return (z_end1, base_res);
        };

        let dy = y_end1 - y_start1;
        let abs_dy = fabs(dy);
        if abs_dy <= 1e-9 {
            return (z_start1, Ok(base));
        }

        let steps_f = abs_dy / step_m;
        let k = if steps_f.is_finite() && (0.0..=(MAX_CORRIDOR_PREFIX_STEPS as f64)).contains(&steps_f) {
            steps_f as usize
        } else {
            let res = eval_single_leg_both_dirs_cold(
                [side_x, y_start1],
                z_start1,
                [side_x, y_end1],
                z_end1,
                step_m,
                robot,
                Some(dem),
            )
            .map(|l1| base.combine(l1));
            return (z_end1, res);
        };

        let table = if sign_y >= 0.0 {
            &mut vp.pos
        } else {
            &mut vp.neg
        };
        if table.is_empty() {
            table.push((z_start1, Ok(BiLegEval::zero())));
        }
        while table.len() <= k {
            let prev_idx = table.len() - 1;
            let (prev_z, prev_res) = table[prev_idx];
            let next_y = y_start1 + sign_y * (table.len() as f64) * step_m;
            let next_z = sample_dem_z_matched(dem, side_x, next_y);
            let next_res = match prev_res {
                Err(h) => Err(h),
                Ok(acc) => {
                    let prev_y = y_start1 + sign_y * (prev_idx as f64) * step_m;
                    eval_one_step_both_dirs(
                        [side_x, prev_y],
                        prev_z,
                        [side_x, next_y],
                        next_z,
                        robot,
                        dem,
                    )
                    .map(|seg| acc.combine(seg))
                }
            };
            table.push((next_z, next_res));
        }

        let (z_mid, pref_res) = table[k];
        let y_mid = y_start1 + sign_y * (k as f64) * step_m;
        let res = match pref_res {
            Err(h) => Err(h),
            Ok(v_acc) => {
                let acc = base.combine(v_acc);
                if fabs(y_end1 - y_mid) <= 1e-9 {
                    Ok(acc)
                } else {
                    eval_one_step_both_dirs(
                        [side_x, y_mid],
                        z_mid,
                        [side_x, y_end1],
                        z_end1,
                        robot,
                        dem,
                    )
                    .map(|rem| acc.combine(rem))
                }
            }
        };
        (z_end1, res)
    }

    /// Evaluates BOTH `(dock -> row_pt, row_pt -> dock)` transits in a single fused along-leg
    /// 8-wide SIMD pass, reusing O(1) vertical corridor prefix tables via ONE unified call site
    /// to `eval_single_leg_both_dirs`.
    #[inline(always)]
    pub(crate) fn eval_dock_transit_pair(
        &mut self,
        row_pt: [f64; 3],
        checker: HeadlandChecker<'_>,
        robot: &RobotProfile,
        cfg: &PlannerConfig,
    ) -> Result<(TransitCost, TransitCost), PlanError> {
        let [_, _, min_y, max_y] = self.field_bbox;
        let mid_y = 0.5 * (min_y + max_y);
        let crosses_field = (self.dock_xyz_m[1] < mid_y && row_pt[1] > mid_y)
            || (self.dock_xyz_m[1] > mid_y && row_pt[1] < mid_y);

        let d_dock = checker
            .signed_distance([self.dock_xyz_m[0], self.dock_xyz_m[1]])
            .max(0.0);
        let d_row = checker.signed_distance([row_pt[0], row_pt[1]]).max(0.0);
        let transit_clear = (cfg.headland_clearance_m as f64)
            .max(0.0)
            .min(d_dock.min(d_row));

        let (cand_kinds, cand_count): ([u8; 3], usize) = if !crosses_field {
            ([0, 0, 0], 1)
        } else {
            let west_lat = fabs(self.dock_xyz_m[0] - self.west_x) + fabs(row_pt[0] - self.west_x);
            let east_lat = fabs(self.dock_xyz_m[0] - self.east_x) + fabs(row_pt[0] - self.east_x);
            if west_lat <= east_lat {
                ([1, 2, 0], 3)
            } else {
                ([2, 1, 0], 3)
            }
        };

        let mut best_to: Option<TransitCost> = None;
        let mut best_from: Option<TransitCost> = None;
        let mut saw_hazard: Option<SegmentHazard> = None;
        let dem = cfg.dem.as_ref();
        let r = self.r_min;

        for (idx, &kind) in cand_kinds[..cand_count].iter().enumerate() {
            if crosses_field && kind == 0 && best_to.is_some() && best_from.is_some() {
                break;
            }
            if crosses_field && idx == 1 && best_to.is_some() && best_from.is_some() {
                let west_lat =
                    fabs(self.dock_xyz_m[0] - self.west_x) + fabs(row_pt[0] - self.west_x);
                let east_lat =
                    fabs(self.dock_xyz_m[0] - self.east_x) + fabs(row_pt[0] - self.east_x);
                if fabs(west_lat - east_lat) > 40.0 {
                    break;
                }
            }

            let side_x = if kind == 1 {
                self.west_x
            } else if kind == 2 {
                self.east_x
            } else {
                self.dock_xyz_m[0]
            };

            let (buf, len) = build_transit_corners(self.dock_xyz_m, row_pt, side_x, kind);
            let corners = &buf[..len];
            if !checker.corners_inside(corners, transit_clear) {
                continue;
            }

            let l0 = if kind == 0 {
                0.0
            } else {
                fabs(side_x - self.dock_xyz_m[0])
            };
            let l1 = if kind == 0 {
                0.0
            } else {
                fabs(row_pt[1] - self.dock_xyz_m[1])
            };
            let l2 = if kind == 0 {
                0.0
            } else {
                fabs(row_pt[0] - side_x)
            };
            let t1 = if kind != 0 && r > 1e-9 && l0 > 1e-6 {
                r
            } else {
                0.0
            };
            let t2 = if kind != 0 && r > 1e-9 && l2 > 1e-6 {
                r
            } else {
                0.0
            };
            if kind != 0 && (l1 < t1 + t2 - 1e-9 || (t1 > 0.0 && l0 < t1 - 1e-9) || (t2 > 0.0 && l2 < t2 - 1e-9)) {
                continue;
            }

            // For non-rectangular polygons, verify filleted corridor arcs stay inside clearance.
            if kind != 0 && checker.axis_rect().is_none() && (t1 > 0.0 || t2 > 0.0) {
                let sign_y = if row_pt[1] >= self.dock_xyz_m[1] { 1.0 } else { -1.0 };
                let sx0 = if side_x >= self.dock_xyz_m[0] { 1.0 } else { -1.0 };
                let sx2 = if row_pt[0] >= side_x { 1.0 } else { -1.0 };
                let mut arcs_ok = true;
                if t1 > 0.0 {
                    let cx1 = side_x - sx0 * t1;
                    let cy1 = self.dock_xyz_m[1] + sign_y * t1;
                    let phi0 = if sign_y > 0.0 { -FRAC_PI_2 } else { FRAC_PI_2 };
                    let sweep = sx0 * sign_y * FRAC_PI_2;
                    arcs_ok &= checker.arc_inside(cx1, cy1, t1, phi0, sweep, transit_clear);
                }
                if t2 > 0.0 && arcs_ok {
                    let cx2 = side_x + sx2 * t2;
                    let cy2 = row_pt[1] - sign_y * t2;
                    let phi0 = if sx2 > 0.0 { PI } else { 0.0 };
                    let sweep = -sx2 * sign_y * FRAC_PI_2;
                    arcs_ok &= checker.arc_inside(cx2, cy2, t2, phi0, sweep, transit_clear);
                }
                if !arcs_ok {
                    continue;
                }
            }

            // For skid-steer robots (`R_min == 0`) using sharp 90-degree corridor corners, verify
            // worst-case lateral cross-slope over both in-place corner pivots against the DEM.
            let mut skid_corridor_pivot_cross = 0.0_f64;
            if kind != 0 && r <= 1e-9 && dem.is_some() {
                let sign_y = if row_pt[1] >= self.dock_xyz_m[1] { 1.0 } else { -1.0 };
                let h_vert = if sign_y > 0.0 { FRAC_PI_2 } else { -FRAC_PI_2 };
                if l0 > 1e-6 && l1 > 1e-6 {
                    let h0 = if side_x >= self.dock_xyz_m[0] { 0.0 } else { PI };
                    skid_corridor_pivot_cross = skid_corridor_pivot_cross.max(
                        skid_steer_pivot_max_cross_slope(
                            [side_x, self.dock_xyz_m[1]],
                            h0,
                            h_vert,
                            dem,
                        ),
                    );
                }
                if l1 > 1e-6 && l2 > 1e-6 {
                    let h2 = if row_pt[0] >= side_x { 0.0 } else { PI };
                    skid_corridor_pivot_cross = skid_corridor_pivot_cross.max(
                        skid_steer_pivot_max_cross_slope(
                            [side_x, row_pt[1]],
                            h_vert,
                            h2,
                            dem,
                        ),
                    );
                }
                if skid_corridor_pivot_cross > (robot.max_cross_slope_pct as f64) + 1e-5 {
                    saw_hazard = Some(SegmentHazard::SlopeExceeded {
                        long_slope_pct: 0.0,
                        max_long_slope_pct: robot.max_long_slope_pct,
                        cross_slope_pct: skid_corridor_pivot_cross as f32,
                        max_cross_slope_pct: robot.max_cross_slope_pct,
                    });
                    continue;
                }
            }

            let eval_res = if kind == 0 || self.has_dem {
                let (pref_res, leg_a, leg_za) = if kind == 0 {
                    (
                        Ok(BiLegEval::zero()),
                        [self.dock_xyz_m[0], self.dock_xyz_m[1]],
                        self.dock_xyz_m[2],
                    )
                } else {
                    let grid = dem.unwrap();
                    let sign_y = if row_pt[1] >= self.dock_xyz_m[1] {
                        1.0
                    } else {
                        -1.0
                    };
                    let sx2 = if row_pt[0] >= side_x { 1.0 } else { -1.0 };
                    let y_end1 = row_pt[1] - sign_y * t2;
                    let (z_end1, pr) =
                        self.get_or_eval_prefix(kind, sign_y, t1, y_end1, robot, cfg, grid);
                    let p2_out_x = side_x + sx2 * t2;
                    let (pr_after_f2, z_p2_out) = if t2 > 1e-9 {
                        let z_out = if fabs(row_pt[0] - p2_out_x) <= 1e-9 {
                            row_pt[2]
                        } else {
                            sample_dem_z_matched(grid, p2_out_x, row_pt[1])
                        };
                        let combined = match pr {
                            Err(h) => Err(h),
                            Ok(acc) => {
                                let n_arc = fillet_arc_steps(t2, cfg);
                                eval_quarter_fillet_both_dirs_dem(
                                    side_x,
                                    row_pt[1],
                                    sx2,
                                    sign_y,
                                    t2,
                                    false,
                                    n_arc,
                                    z_end1,
                                    z_out,
                                    robot,
                                    grid,
                                )
                                .map(|f2| acc.combine(f2))
                            }
                        };
                        (combined, z_out)
                    } else {
                        (pr, z_end1)
                    };
                    (pr_after_f2, [p2_out_x, row_pt[1]], z_p2_out)
                };
                match pref_res {
                    Err(h) => Err(h),
                    Ok(pref) => eval_single_leg_both_dirs(
                        leg_a,
                        leg_za,
                        [row_pt[0], row_pt[1]],
                        row_pt[2],
                        self.step_m,
                        robot,
                        dem,
                    )
                    .map(|leg| {
                        let mut acc = if kind == 0 { leg } else { pref.combine(leg) };
                        if skid_corridor_pivot_cross > acc.max_cross {
                            acc.max_cross = skid_corridor_pivot_cross;
                        }
                        let scrub = if kind == 0 {
                            0.0
                        } else {
                            let bend_ang = (if l0 > 1e-6 { FRAC_PI_2 } else { 0.0 })
                                + (if l2 > 1e-6 { FRAC_PI_2 } else { 0.0 });
                            headland_scrub_energy_wh(
                                bend_ang,
                                acc.max_long.max(acc.max_cross),
                                cfg,
                            )
                        };
                        (acc, scrub)
                    }),
                }
            } else {
                eval_corridor_no_dem_both_dirs(
                    self.dock_xyz_m,
                    row_pt,
                    side_x,
                    t1,
                    t2,
                    self.step_m,
                    robot,
                    cfg,
                )
            };

            let max_curv = if kind != 0 && r > 1e-9 && (t1 > 0.0 || t2 > 0.0) {
                1.0 / r
            } else {
                0.0
            };

            match eval_res {
                Ok((acc, scrub)) => {
                    let to_cost = TransitCost {
                        dist: acc.dist,
                        dur: acc.dur,
                        wh: acc.wh_fwd + scrub,
                        max_long: acc.max_long,
                        max_cross: acc.max_cross,
                        max_curv,
                        corridor_kind: kind,
                    };
                    let from_cost = TransitCost {
                        dist: acc.dist,
                        dur: acc.dur,
                        wh: acc.wh_rev + scrub,
                        max_long: acc.max_long,
                        max_cross: acc.max_cross,
                        max_curv,
                        corridor_kind: kind,
                    };
                    if best_to.as_ref().is_none_or(|cur| to_cost.wh < cur.wh) {
                        best_to = Some(to_cost);
                    }
                    if best_from.as_ref().is_none_or(|cur| from_cost.wh < cur.wh) {
                        best_from = Some(from_cost);
                    }
                }
                Err(h) => {
                    saw_hazard = Some(h);
                }
            }
        }

        match (best_to, best_from) {
            (Some(t), Some(f)) => Ok((t, f)),
            _ => {
                if let Some(hazard) = saw_hazard {
                    Err(PlanError::HazardDetected {
                        row_id: None,
                        segment_index: 0,
                        hazard,
                    })
                } else {
                    Err(PlanError::DockTransitInfeasible {
                        row_id: 0,
                        reason: String::from(
                            "no headland transit stays inside headland clearance boundary",
                        ),
                    })
                }
            }
        }
    }
}

/// Builds canonical `dock -> row_pt` waypoints for a perimeter corridor using the EXACT same
/// fillet arcs and `step_m` + remainder vertical partition evaluated by [`DockTransitCache`].
#[allow(clippy::too_many_arguments)]
fn build_corridor_waypoints_xy_z(
    dock_xyz_m: [f64; 3],
    row_pt: [f64; 3],
    side_x: f64,
    t1: f64,
    t2: f64,
    step_m: f64,
    _robot: &RobotProfile,
    cfg: &PlannerConfig,
    dem: Option<&DemGrid>,
) -> Vec<[f64; 3]> {
    let mut out: Vec<[f64; 3]> = Vec::with_capacity(48);
    let mut s_acc = 0.0_f64;
    let dock_x = dock_xyz_m[0];
    let dock_y = dock_xyz_m[1];
    let row_x = row_pt[0];
    let row_y = row_pt[1];
    let sign_y = if row_y >= dock_y { 1.0 } else { -1.0 };
    let sx0 = if side_x >= dock_x { 1.0 } else { -1.0 };
    let sx2 = if row_x >= side_x { 1.0 } else { -1.0 };

    out.push([dock_x, dock_y, 0.0]);
    let mut last = [dock_x, dock_y];

    let push_pt = |out: &mut Vec<[f64; 3]>, last: &mut [f64; 2], s_acc: &mut f64, p: [f64; 2]| {
        let d = dist_2d(*last, p);
        if d > 1e-9 {
            *s_acc += d;
            out.push([p[0], p[1], *s_acc]);
            *last = p;
        }
    };

    // 1. Trimmed Leg 0: `[dock_x, dock_y] -> [side_x - sx0 * t1, dock_y]`
    let p1_in = [side_x - sx0 * t1, dock_y];
    let d0 = dist_2d(last, p1_in);
    if d0 > 1e-9 {
        let n0 = (ceil(d0 / step_m) as usize).clamp(1, MAX_SAMPLES_PER_SEG);
        let dx = (p1_in[0] - last[0]) / (n0 as f64);
        let dy = (p1_in[1] - last[1]) / (n0 as f64);
        let a = last;
        for k in 1..=n0 {
            let kf = k as f64;
            push_pt(&mut out, &mut last, &mut s_acc, [a[0] + kf * dx, a[1] + kf * dy]);
        }
    }

    // 2. Corner 1 fillet (if `t1 > 0`).
    if t1 > 1e-9 {
        let n_arc = fillet_arc_steps(t1, cfg);
        let du = FRAC_PI_2 / (n_arc as f64);
        for k in 1..=n_arc {
            let u = (k as f64) * du;
            let p = [
                (side_x - sx0 * t1) + sx0 * t1 * sin(u),
                (dock_y + sign_y * t1) - sign_y * t1 * cos(u),
            ];
            push_pt(&mut out, &mut last, &mut s_acc, p);
        }
    }

    // 3. Vertical Leg 1: exact same `step_m` + remainder partition as `VertCorridorPrefix`!
    let y_start1 = dock_y + sign_y * t1;
    let y_end1 = row_y - sign_y * t2;
    let abs_dy = fabs(y_end1 - y_start1);
    if abs_dy > 1e-9 {
        let steps_f = abs_dy / step_m;
        if steps_f.is_finite() && (0.0..=(MAX_CORRIDOR_PREFIX_STEPS as f64)).contains(&steps_f) {
            let k_steps = steps_f as usize;
            for step_i in 1..=k_steps {
                let y = y_start1 + sign_y * (step_i as f64) * step_m;
                push_pt(&mut out, &mut last, &mut s_acc, [side_x, y]);
            }
            push_pt(&mut out, &mut last, &mut s_acc, [side_x, y_end1]);
        } else {
            let n1 = (ceil(abs_dy / step_m) as usize).clamp(1, MAX_SAMPLES_PER_SEG);
            let dy = (y_end1 - y_start1) / (n1 as f64);
            for k in 1..=n1 {
                push_pt(
                    &mut out,
                    &mut last,
                    &mut s_acc,
                    [side_x, y_start1 + (k as f64) * dy],
                );
            }
        }
    }

    // 4. Corner 2 fillet (if `t2 > 0`).
    if t2 > 1e-9 {
        let n_arc = fillet_arc_steps(t2, cfg);
        let du = FRAC_PI_2 / (n_arc as f64);
        for k in 1..=n_arc {
            let u = (k as f64) * du;
            let p = [
                (side_x + sx2 * t2) - sx2 * t2 * cos(u),
                (row_y - sign_y * t2) + sign_y * t2 * sin(u),
            ];
            push_pt(&mut out, &mut last, &mut s_acc, p);
        }
    }

    // 5. Trimmed Leg 2: `[side_x + sx2 * t2, row_y] -> [row_x, row_y]`
    let p2_out = [side_x + sx2 * t2, row_y];
    let d2 = dist_2d(p2_out, [row_x, row_y]);
    if d2 > 1e-9 {
        let n2 = (ceil(d2 / step_m) as usize).clamp(1, MAX_SAMPLES_PER_SEG);
        let dx = (row_x - p2_out[0]) / (n2 as f64);
        let dy = (row_y - p2_out[1]) / (n2 as f64);
        for k in 1..=n2 {
            let kf = k as f64;
            push_pt(
                &mut out,
                &mut last,
                &mut s_acc,
                [p2_out[0] + kf * dx, p2_out[1] + kf * dy],
            );
        }
    }

    if out.len() < 2 {
        out.push(row_pt);
    }
    fill_waypoint_z(&mut out, dock_xyz_m[2], row_pt[2], s_acc, dem);
    out
}

/// Materializes 3D waypoints for a previously selected headland transit corridor (called only
/// for emitted sortie dock transits). Always constructs the canonical `dock -> row_pt` path so
/// evaluation and materialization share identical vertices, reversing when `to_dock == true`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn materialize_headland_transit(
    dock_xyz_m: [f64; 3],
    row_pt: [f64; 3],
    field_bbox: [f64; 4],
    corridor_kind: u8,
    to_dock: bool,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Vec<[f64; 3]> {
    let r = robot.min_turn_radius_m as f64;
    let margin = r.max(1.5);
    let step_m = transit_step_m(cfg);
    let dem = cfg.dem.as_ref();

    let mut out = if corridor_kind == 0 {
        let d = dist_2d([dock_xyz_m[0], dock_xyz_m[1]], [row_pt[0], row_pt[1]]);
        let n = if d > 1e-9 && dem.is_some() {
            (ceil(d / step_m) as usize).clamp(1, MAX_SAMPLES_PER_SEG)
        } else {
            1
        };
        let mut pts = Vec::with_capacity(n + 1);
        pts.push([dock_xyz_m[0], dock_xyz_m[1], 0.0]);
        if d > 1e-9 {
            let dx = (row_pt[0] - dock_xyz_m[0]) / (n as f64);
            let dy = (row_pt[1] - dock_xyz_m[1]) / (n as f64);
            let ds = d / (n as f64);
            for k in 1..=n {
                let kf = k as f64;
                pts.push([
                    dock_xyz_m[0] + kf * dx,
                    dock_xyz_m[1] + kf * dy,
                    kf * ds,
                ]);
            }
        } else {
            // Preserve a valid 2-point segment when dock coincides with row endpoint.
            pts.push([row_pt[0], row_pt[1], 0.0]);
        }
        fill_waypoint_z(&mut pts, dock_xyz_m[2], row_pt[2], d, dem);
        pts
    } else {
        let side_x = corridor_side_x(dock_xyz_m[0], field_bbox, margin, r, corridor_kind);
        let l0 = fabs(side_x - dock_xyz_m[0]);
        let l2 = fabs(row_pt[0] - side_x);
        let t1 = if r > 1e-9 && l0 > 1e-6 { r } else { 0.0 };
        let t2 = if r > 1e-9 && l2 > 1e-6 { r } else { 0.0 };
        build_corridor_waypoints_xy_z(
            dock_xyz_m,
            row_pt,
            side_x,
            t1,
            t2,
            step_m,
            robot,
            cfg,
            dem,
        )
    };

    if to_dock {
        out.reverse();
    }
    out
}
