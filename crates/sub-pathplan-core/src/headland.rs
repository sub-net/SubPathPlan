use alloc::string::String;
use alloc::vec::Vec;
use core::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::energy::{evaluate_segment_energy, headland_scrub_energy_wh};
use crate::geometry::{
    angle_diff, dist_2d, heading_2d, max_polyline_curvature, wrap_angle, wrap_angle_2pi,
    HeadlandChecker,
};
use crate::math::{
    acos, atan2, ceil, cos, fabs, fabs_f32, sin, sqrt, sqrt_f32, sqrt_x4_f32, sqrt_x8_f32,
};
use crate::types::{
    DemGrid, HeadlandTurn, PlanError, PlannerConfig, Pose2D, RobotProfile, SegmentHazard, TurnKind,
};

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
/// (`16 * arc_sample_step_m`, clamped to `4..=12 m`).
#[inline]
fn transit_step_m(cfg: &PlannerConfig) -> f64 {
    if cfg.transit_sample_step_m > 0.0 {
        cfg.transit_sample_step_m as f64
    } else {
        (cfg.arc_sample_step_m as f64 * 16.0).clamp(4.0, 12.0)
    }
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
    let est_pts = ((total_len / step_m.max(0.25)) as usize) + 8;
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
                let max_step = step_m.clamp(0.25, 2.5);
                let n = (ceil(seg.length_m / max_step) as usize).max(1);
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
                    let th = cur_pose.heading_rad + omega * micro_s;
                    let c_m = cos(th);
                    let s_m = sin(th);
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
                    let n = (ceil(span / max_step) as usize).max(1);
                    let ds = span / (n as f64);
                    let dth = omega * ds;
                    let cd = cos(dth);
                    let sd = sin(dth);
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
                    (cos(end_th), sin(end_th))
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
            waypoints[i][2] = grid.sample_elevation(waypoints[i][0], waypoints[i][1]);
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
        grid.sample_elev_and_grad_x8_f32(bx, by)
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
        grid.sample_elev_and_grad_x4_f32(bx, by)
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
        ez0: exit_z_m as f32,
        ez1: entry_z_m as f32,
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
                let max_step = step_m.clamp(0.25, 2.5);
                let n = (ceil(seg.length_m / max_step) as usize).max(1);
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

                let max_step = if arc_cap_rad > 0.0 {
                    step_m.clamp(0.15, 1.0).min(arc_cap_rad * r)
                } else {
                    -arc_cap_rad * r
                };
                let micro_s = (0.008 * r).min(0.25 * seg.length_m).max(1e-4);
                let need_start_micro = Some(seg_idx) == first_active && micro_s < seg.length_m;
                let need_end_micro = Some(seg_idx) == last_active && micro_s < seg.length_m;

                let (interior_start, mut ct, mut st) = if need_start_micro {
                    let th = cur_pose.heading_rad + omega * micro_s;
                    let c_m = cos(th);
                    let s_m = sin(th);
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
                    let n = (ceil(span / max_step) as usize).max(1);
                    let ds = span / (n as f64);
                    let dth = omega * ds;
                    let cd = cos(dth);
                    let sd = sin(dth);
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
                    (cos(end_th), sin(end_th))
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
                (if is_last { ctx.ez1 } else { gz }, gx, gy)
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
    let ez0 = exit_z_m as f32;
    let ez1 = entry_z_m as f32;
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
            grid.sample_elev_and_grad_x4_f32(xs, ys)
        } else {
            let mut lz = [ez0; 4];
            if inv_tl > 0.0 {
                for lane in 0..4 {
                    lz[lane] = ez0 + (ss[lane] * inv_tl).clamp(0.0, 1.0) * dz_tot;
                }
            }
            (lz, [0.0; 4], [0.0; 4])
        };
        if k + 3 == n - 1 {
            zs[3] = ez1;
        }
        for lane in 0..4 {
            waypoints[k + lane][2] = zs[lane] as f64;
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
            (if is_last { ez1 } else { gz }, gx, gy)
        } else {
            let lz = if is_last {
                ez1
            } else if inv_tl > 0.0 {
                ez0 + ((wp[2] as f32) * inv_tl).clamp(0.0, 1.0) * dz_tot
            } else {
                ez0
            };
            (lz, 0.0, 0.0)
        };
        waypoints[k][2] = z as f64;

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
                if !checker.polyline_inside(waypoints, effective_clearance) {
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
            if !checker.polyline_inside(waypoints, effective_clearance) {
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
                    twh += se.energy_wh * rev_pen;
                } else {
                    twh += se.energy_wh;
                }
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
    let scrub_wh = headland_scrub_energy_wh(total_angle, max_long.max(max_cross), cfg)
        * if uses_reverse { rev_pen } else { 1.0 };
    total_wh += scrub_wh;
    if uses_reverse {
        let dwell_s = 3.0 * rev_pen;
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
    crate::geometry::validate_headland_polygon(headland_boundary)?;
    let checker = HeadlandChecker::new(headland_boundary);
    plan_headland_turn_checked(
        exit_pose,
        exit_z_m,
        entry_pose,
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
/// selects the optimal sortie split (zero re-search, 4-wide relative-`f32` elevation lookup).
#[allow(clippy::too_many_arguments)]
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
            (ceil(dist / step_m) as usize).max(1)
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
        .min(d_exit.min(d_entry) * 0.95)
        .max(0.0);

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
        for clearance in [req_clearance, 0.0_f64] {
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
                    clearance,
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
            if best_forward.is_some() || best_reverse.is_some() {
                break;
            }
            if clearance <= 0.0 {
                break;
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
        (ceil(dist / step_m) as usize).max(1)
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

    if !checker.polyline_inside(waypoints, effective_clearance)
        && !checker.polyline_inside(waypoints, 0.0)
    {
        return Err(PlanError::InfeasibleHeadlandTurn {
            from_row_id: 0,
            to_row_id: 0,
            reason: String::from("skid-steer transit leaves headland boundary"),
        });
    }

    let (total_dist, mut total_dur, mut total_wh, max_long, max_cross) =
        eval_forward_turn_fused(waypoints, exit_z_m, entry_z_m, dist, robot, cfg.dem.as_ref())
            .map_err(|hazard| PlanError::HazardDetected {
                row_id: None,
                segment_index: 0,
                hazard,
            })?;

    let total_angle = if dist > 1e-6 {
        let seg_h = heading_2d([exit_pose.x_m, exit_pose.y_m], [entry_pose.x_m, entry_pose.y_m]);
        fabs(angle_diff(seg_h, exit_pose.heading_rad))
            + fabs(angle_diff(entry_pose.heading_rad, seg_h))
    } else {
        fabs(angle_diff(entry_pose.heading_rad, exit_pose.heading_rad))
    };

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
    /// `0` = direct, `1` = west corridor, `2` = east corridor.
    pub(crate) corridor_kind: u8,
}

#[inline]
fn build_transit_corners(
    p_from: [f64; 3],
    p_to: [f64; 3],
    field_bbox: [f64; 4],
    margin: f64,
    corridor_kind: u8,
) -> ([[f64; 2]; 4], usize) {
    match corridor_kind {
        1 => {
            let west_x = field_bbox[0] - margin;
            (
                [
                    [p_from[0], p_from[1]],
                    [west_x, p_from[1]],
                    [west_x, p_to[1]],
                    [p_to[0], p_to[1]],
                ],
                4,
            )
        }
        2 => {
            let east_x = field_bbox[1] + margin;
            (
                [
                    [p_from[0], p_from[1]],
                    [east_x, p_from[1]],
                    [east_x, p_to[1]],
                    [p_to[0], p_to[1]],
                ],
                4,
            )
        }
        _ => ([[p_from[0], p_from[1]], [p_to[0], p_to[1]], [0.0, 0.0], [0.0, 0.0]], 2),
    }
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
/// in a single 4-wide relative-`f32` SIMD DEM + terramechanics pass with `f64` totals.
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
    if d <= 1e-9 {
        return Ok(BiLegEval::zero());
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

    let n = if dem.is_some() {
        (ceil(d / step_m) as usize).max(1)
    } else {
        1
    };
    let ux = ((b[0] - a[0]) / d) as f32;
    let uy = ((b[1] - a[1]) / d) as f32;
    let ds_horiz = (d / (n as f64)) as f32;
    let inv_ds_horiz = 1.0_f32 / ds_horiz;
    let ds_h2 = ds_horiz * ds_horiz;
    let dx_step = ((b[0] - a[0]) / (n as f64)) as f32;
    let dy_step = ((b[1] - a[1]) / (n as f64)) as f32;

    let mut total_dist = 0.0_f64;
    let mut total_dur = 0.0_f64;
    let mut total_fwd_wh = 0.0_f64;
    let mut total_rev_wh = 0.0_f64;
    let mut max_long = 0.0_f32;
    let mut max_cross = 0.0_f32;

    let (oe, on) = dem.map_or((a[0], a[1]), |g| (g.origin_east_m, g.origin_north_m));
    let ax_rel = (a[0] - oe) as f32;
    let ay_rel = (a[1] - on) as f32;
    let ez_a = z_a as f32;
    let ez_b = z_b as f32;

    let mut prev_z = ez_a;
    let mut prev_grad = if let Some(grid) = dem {
        let (_, gx, gy) = grid.sample_elev_and_grad_f32(ax_rel, ay_rel);
        (gx, gy)
    } else {
        (0.0_f32, 0.0_f32)
    };

    let mut k = 1usize;
    if let Some(grid) = dem {
        // 8-wide relative-`f32` main loop (single 256-bit `ymm` vector under AVX2 dispatch).
        while k + 7 <= n {
            let kf0 = k as f32;
            let xs = [
                ax_rel + kf0 * dx_step,
                ax_rel + (kf0 + 1.0) * dx_step,
                ax_rel + (kf0 + 2.0) * dx_step,
                ax_rel + (kf0 + 3.0) * dx_step,
                ax_rel + (kf0 + 4.0) * dx_step,
                ax_rel + (kf0 + 5.0) * dx_step,
                ax_rel + (kf0 + 6.0) * dx_step,
                ax_rel + (kf0 + 7.0) * dx_step,
            ];
            let ys = [
                ay_rel + kf0 * dy_step,
                ay_rel + (kf0 + 1.0) * dy_step,
                ay_rel + (kf0 + 2.0) * dy_step,
                ay_rel + (kf0 + 3.0) * dy_step,
                ay_rel + (kf0 + 4.0) * dy_step,
                ay_rel + (kf0 + 5.0) * dy_step,
                ay_rel + (kf0 + 6.0) * dy_step,
                ay_rel + (kf0 + 7.0) * dy_step,
            ];
            let (mut zs, gxs, gys) = grid.sample_elev_and_grad_x8_f32(xs, ys);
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
            let mut l_fwd = [0.0_f32; 8];
            let mut l_rev = [0.0_f32; 8];
            let mut l_al = [0.0_f32; 8];
            let mut l_ac = [0.0_f32; 8];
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
                let dur_h = ds * inv_v * inv_3600;
                l_fwd[lane] = (pd_fwd + aux).max(0.0) * dur_h;
                l_rev[lane] = (pd_rev + aux).max(0.0) * dur_h;
                l_al[lane] = abs_long;
                l_ac[lane] = abs_cross;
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
            let s_sum = ((dss[0] + dss[1]) + (dss[2] + dss[3]))
                + ((dss[4] + dss[5]) + (dss[6] + dss[7]));
            let f_sum = ((l_fwd[0] + l_fwd[1]) + (l_fwd[2] + l_fwd[3]))
                + ((l_fwd[4] + l_fwd[5]) + (l_fwd[6] + l_fwd[7]));
            let r_sum = ((l_rev[0] + l_rev[1]) + (l_rev[2] + l_rev[3]))
                + ((l_rev[4] + l_rev[5]) + (l_rev[6] + l_rev[7]));
            total_dist += s_sum as f64;
            total_dur += (s_sum * inv_v) as f64;
            total_fwd_wh += f_sum as f64;
            total_rev_wh += r_sum as f64;
            let ml = l_al[0]
                .max(l_al[1])
                .max(l_al[2].max(l_al[3]))
                .max(l_al[4].max(l_al[5]).max(l_al[6].max(l_al[7])));
            let mc = l_ac[0]
                .max(l_ac[1])
                .max(l_ac[2].max(l_ac[3]))
                .max(l_ac[4].max(l_ac[5]).max(l_ac[6].max(l_ac[7])));
            if ml > max_long {
                max_long = ml;
            }
            if mc > max_cross {
                max_cross = mc;
            }
            prev_z = zs[7];
            prev_grad = (gxs[7], gys[7]);
            k += 8;
        }
        while k + 3 <= n {
            let kf0 = k as f32;
            let xs = [
                ax_rel + kf0 * dx_step,
                ax_rel + (kf0 + 1.0) * dx_step,
                ax_rel + (kf0 + 2.0) * dx_step,
                ax_rel + (kf0 + 3.0) * dx_step,
            ];
            let ys = [
                ay_rel + kf0 * dy_step,
                ay_rel + (kf0 + 1.0) * dy_step,
                ay_rel + (kf0 + 2.0) * dy_step,
                ay_rel + (kf0 + 3.0) * dy_step,
            ];
            let (mut zs, gxs, gys) = grid.sample_elev_and_grad_x4_f32(xs, ys);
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
        let kf = k as f32;
        let x = ax_rel + kf * dx_step;
        let y = ay_rel + kf * dy_step;
        let is_final = k == n;
        let (z, cur_grad) = if let Some(grid) = dem {
            let (gz, gx, gy) = grid.sample_elev_and_grad_f32(x, y);
            (if is_final { ez_b } else { gz }, (gx, gy))
        } else {
            let lz = if is_final {
                ez_b
            } else {
                ez_a + (kf / (n as f32)) * (ez_b - ez_a)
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

#[inline]
fn corners_bend_angle(corners: &[[f64; 2]]) -> f64 {
    let mut bend_ang = 0.0;
    for w in corners.windows(3) {
        if dist_2d(w[0], w[1]) > 1e-6 && dist_2d(w[1], w[2]) > 1e-6 {
            let h1 = heading_2d(w[0], w[1]);
            let h2 = heading_2d(w[1], w[2]);
            bend_ang += fabs(angle_diff(h2, h1));
        }
    }
    bend_ang
}

/// Evaluates BOTH directions of a multi-corner headland path in a single pass.
#[inline(always)]
fn eval_corner_path_both_dirs(
    corners: &[[f64; 2]],
    z_start: f64,
    z_end: f64,
    step_m: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Result<(BiLegEval, f64), SegmentHazard> {
    let dem = cfg.dem.as_ref();
    let mut total_horiz = 0.0;
    for win in corners.windows(2) {
        total_horiz += dist_2d(win[0], win[1]);
    }
    let mut acc = BiLegEval::zero();
    let mut s_acc = 0.0;
    let last_leg_idx = corners.len().saturating_sub(2);
    let mut cur_z = z_start;
    for (leg_idx, win) in corners.windows(2).enumerate() {
        let d = dist_2d(win[0], win[1]);
        if d <= 1e-9 {
            continue;
        }
        let next_z = if leg_idx == last_leg_idx {
            z_end
        } else if let Some(grid) = dem {
            grid.sample_elevation(win[1][0], win[1][1])
        } else if total_horiz > 1e-9 {
            z_start + ((s_acc + d) / total_horiz) * (z_end - z_start)
        } else {
            z_start
        };
        let leg = eval_single_leg_both_dirs(win[0], cur_z, win[1], next_z, step_m, robot, dem)?;
        acc = acc.combine(leg);
        cur_z = next_z;
        s_acc += d;
    }
    let bend_ang = corners_bend_angle(corners);
    let scrub = headland_scrub_energy_wh(bend_ang, acc.max_long.max(acc.max_cross), cfg);
    Ok((acc, scrub))
}

/// Mission-scoped cache for shared `dock <-> headland_corner` perimeter transit legs.
///
/// Precomputes the shared West/East dock-to-corridor legs once and memoizes the vertical
/// perimeter legs `(side_x, dock_y) <-> (side_x, y_end)` so per-row dock transit evaluation
/// only integrates the final horizontal leg `(side_x, y_end) <-> (row_x, y_end)` in both
/// directions in a single pass.
pub(crate) struct DockTransitCache {
    dock_xyz_m: [f64; 3],
    field_bbox: [f64; 4],
    margin: f64,
    step_m: f64,
    west_x: f64,
    east_x: f64,
    has_dem: bool,
    /// Lazily computed Leg 0: `dock -> (west_x, dock_y)` and `dock -> (east_x, dock_y)` plus corner `z`.
    west_leg0: Option<(f64, Result<BiLegEval, SegmentHazard>)>,
    east_leg0: Option<(f64, Result<BiLegEval, SegmentHazard>)>,
    /// Memoized 2-leg prefix `(corridor_kind, y_bits, z_corner2, Result<BiLegEval, SegmentHazard>)`.
    prefix_cache: Vec<(u8, u64, f64, Result<BiLegEval, SegmentHazard>)>,
}

impl DockTransitCache {
    pub(crate) fn new(
        dock_xyz_m: [f64; 3],
        field_bbox: [f64; 4],
        robot: &RobotProfile,
        cfg: &PlannerConfig,
    ) -> Self {
        let margin = (robot.min_turn_radius_m as f64).max(1.5);
        let step_m = transit_step_m(cfg);
        let west_x = field_bbox[0] - margin;
        let east_x = field_bbox[1] + margin;
        Self {
            dock_xyz_m,
            field_bbox,
            margin,
            step_m,
            west_x,
            east_x,
            has_dem: cfg.dem.is_some(),
            west_leg0: None,
            east_leg0: None,
            prefix_cache: Vec::with_capacity(8),
        }
    }

#[inline(always)]
    fn get_or_eval_prefix(
        &mut self,
        corridor_kind: u8,
        y_to: f64,
        robot: &RobotProfile,
        dem: &DemGrid,
    ) -> (f64, Result<BiLegEval, SegmentHazard>) {
        let y_bits = y_to.to_bits();
        for &(ck, yb, z2, res) in &self.prefix_cache {
            if ck == corridor_kind && yb == y_bits {
                return (z2, res);
            }
        }
        let side_x = if corridor_kind == 1 {
            self.west_x
        } else {
            self.east_x
        };
        let slot = if corridor_kind == 1 {
            &mut self.west_leg0
        } else {
            &mut self.east_leg0
        };
        let (z1, leg0_res) = *slot.get_or_insert_with(|| {
            let z_side = dem.sample_elevation(side_x, self.dock_xyz_m[1]);
            let l0 = eval_single_leg_both_dirs(
                [self.dock_xyz_m[0], self.dock_xyz_m[1]],
                self.dock_xyz_m[2],
                [side_x, self.dock_xyz_m[1]],
                z_side,
                self.step_m,
                robot,
                Some(dem),
            );
            (z_side, l0)
        });
        let z2 = dem.sample_elevation(side_x, y_to);
        let res = match leg0_res {
            Err(h) => Err(h),
            Ok(l0) => eval_single_leg_both_dirs(
                [side_x, self.dock_xyz_m[1]],
                z1,
                [side_x, y_to],
                z2,
                self.step_m,
                robot,
                Some(dem),
            )
            .map(|l1| l0.combine(l1)),
        };
        self.prefix_cache.push((corridor_kind, y_bits, z2, res));
        (z2, res)
    }

    /// Evaluates BOTH `(dock -> row_pt, row_pt -> dock)` transits in a single fused pass,
    /// reusing precomputed shared perimeter corridor legs.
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
            let (buf, len) = build_transit_corners(
                self.dock_xyz_m,
                row_pt,
                self.field_bbox,
                self.margin,
                kind,
            );
            let corners = &buf[..len];
            if !checker.corners_inside(corners, 0.0) {
                continue;
            }

            let eval_res = if self.has_dem && (kind == 1 || kind == 2) {
                let grid = cfg.dem.as_ref().unwrap();
                let side_x = if kind == 1 { self.west_x } else { self.east_x };
                let (z2, pref_res) = self.get_or_eval_prefix(kind, row_pt[1], robot, grid);
                match pref_res {
                    Err(h) => Err(h),
                    Ok(pref) => eval_single_leg_both_dirs(
                        [side_x, row_pt[1]],
                        z2,
                        [row_pt[0], row_pt[1]],
                        row_pt[2],
                        self.step_m,
                        robot,
                        Some(grid),
                    )
                    .map(|leg2| {
                        let acc = pref.combine(leg2);
                        let bend_ang = corners_bend_angle(corners);
                        let scrub = headland_scrub_energy_wh(
                            bend_ang,
                            acc.max_long.max(acc.max_cross),
                            cfg,
                        );
                        (acc, scrub)
                    }),
                }
            } else {
                eval_corner_path_both_dirs(
                    corners,
                    self.dock_xyz_m[2],
                    row_pt[2],
                    self.step_m,
                    robot,
                    cfg,
                )
            };

            match eval_res {
                Ok((acc, scrub)) => {
                    let to_cost = TransitCost {
                        dist: acc.dist,
                        dur: acc.dur,
                        wh: acc.wh_fwd + scrub,
                        max_long: acc.max_long,
                        max_cross: acc.max_cross,
                        corridor_kind: kind,
                    };
                    let from_cost = TransitCost {
                        dist: acc.dist,
                        dur: acc.dur,
                        wh: acc.wh_rev + scrub,
                        max_long: acc.max_long,
                        max_cross: acc.max_cross,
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
                        reason: String::from("no headland transit stays inside headland boundary"),
                    })
                }
            }
        }
    }
}

/// Materializes 3D waypoints for a previously selected headland transit corridor (called only
/// for emitted sortie dock transits).
pub(crate) fn materialize_headland_transit(
    p_from: [f64; 3],
    p_to: [f64; 3],
    field_bbox: [f64; 4],
    corridor_kind: u8,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Vec<[f64; 3]> {
    let margin = (robot.min_turn_radius_m as f64).max(1.5);
    let (buf, len) = build_transit_corners(p_from, p_to, field_bbox, margin, corridor_kind);
    let step_m = transit_step_m(cfg);
    sample_corner_path(&buf[..len], p_from[2], p_to[2], step_m, cfg.dem.as_ref())
}

fn sample_corner_path(
    corners: &[[f64; 2]],
    z_start: f64,
    z_end: f64,
    step_m: f64,
    dem: Option<&DemGrid>,
) -> Vec<[f64; 3]> {
    let mut pts_2d = Vec::new();
    let mut cum_s = Vec::new();
    let mut s_acc = 0.0;
    pts_2d.push(corners[0]);
    cum_s.push(0.0);

    for win in corners.windows(2) {
        let a = win[0];
        let b = win[1];
        let d = dist_2d(a, b);
        if d <= 1e-9 {
            continue;
        }
        let n = (ceil(d / step_m) as usize).max(1);
        for k in 1..=n {
            let t = (k as f64) / (n as f64);
            pts_2d.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
            cum_s.push(s_acc + t * d);
        }
        s_acc += d;
    }

    let n = pts_2d.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let z = if i == 0 {
            z_start
        } else if i + 1 == n {
            z_end
        } else if let Some(grid) = dem {
            grid.sample_elevation(pts_2d[i][0], pts_2d[i][1])
        } else if s_acc > 1e-9 {
            z_start + (cum_s[i] / s_acc) * (z_end - z_start)
        } else {
            z_start
        };
        out.push([pts_2d[i][0], pts_2d[i][1], z]);
    }
    out
}
