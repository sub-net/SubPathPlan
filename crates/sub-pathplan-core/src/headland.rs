use alloc::string::String;
use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};

use crate::energy::{evaluate_polyline, evaluate_segment_energy, headland_scrub_energy_wh};
use crate::geometry::{
    angle_diff, dist_2d, heading_2d, max_polyline_curvature, wrap_angle, wrap_angle_2pi,
    HeadlandChecker,
};
use crate::math::{acos, atan2, ceil, cos, fabs, sin, sqrt, sqrt_x4};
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

/// Samples a sequence of motion segments into 3D waypoints and per-edge reverse flags
/// using precomputed arc centers and rotational recurrence (2 trig calls per arc).
///
/// Uses a tight initial/final micro-step on boundary arcs so even the first and last discrete chords
/// match the exact analytical entry/exit tangents within `< 0.005 rad`.
#[allow(clippy::too_many_arguments)]
fn sample_motion_segments(
    start: Pose2D,
    exit_z_m: f64,
    entry_z_m: f64,
    segs: &[MotionSegment],
    r: f64,
    step_m: f64,
    dem: Option<&DemGrid>,
    track_reverse: bool,
) -> (Vec<[f64; 3]>, Vec<bool>) {
    let total_len: f64 = segs.iter().map(|s| s.length_m).sum();
    let est_pts = ((total_len / step_m.max(0.25)) as usize) + 8;
    // Temporarily store cumulative arc length `s` in `wp[2]`, then fill `z` in-place.
    let mut waypoints: Vec<[f64; 3]> = Vec::with_capacity(est_pts);
    let mut edge_rev: Vec<bool> = if track_reverse {
        Vec::with_capacity(est_pts)
    } else {
        Vec::new()
    };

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
    let mut s_acc = 0.0;
    let inv_r = 1.0 / r;

    let mut push_xy = |x: f64, y: f64, s_total: f64, rev: bool| {
        let last = *waypoints.last().unwrap();
        let dx = x - last[0];
        let dy = y - last[1];
        if dx * dx + dy * dy > 1e-14 {
            waypoints.push([x, y, s_total]);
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
        let c0 = cos(cur_pose.heading_rad);
        let s0 = sin(cur_pose.heading_rad);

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

                let max_step = step_m.clamp(0.15, 1.0).min(0.30 * r);
                let micro_s = (0.008 * r).min(0.25 * seg.length_m).max(1e-4);
                let need_start_micro = Some(seg_idx) == first_active && micro_s < seg.length_m;
                let need_end_micro = Some(seg_idx) == last_active && micro_s < seg.length_m;

                let interior_start = if need_start_micro {
                    let th = cur_pose.heading_rad + omega * micro_s;
                    push_xy(
                        cx + sign * r * sin(th),
                        cy - sign * r * cos(th),
                        s_acc + micro_s,
                        seg.reverse,
                    );
                    micro_s
                } else {
                    0.0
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
                    let th_start = cur_pose.heading_rad + omega * interior_start;
                    let mut ct = cos(th_start);
                    let mut st = sin(th_start);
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
                let end_x = cx + sign * r * sin(end_th);
                let end_y = cy - sign * r * cos(end_th);
                if last_s < seg.length_m - 1e-7 {
                    push_xy(end_x, end_y, s_acc + seg.length_m, seg.reverse);
                }
                cur_pose = Pose2D {
                    x_m: end_x,
                    y_m: end_y,
                    heading_rad: wrap_angle(end_th),
                };
            }
        }
        s_acc += seg.length_m;
    }

    let n = waypoints.len();
    for (i, wp) in waypoints.iter_mut().enumerate() {
        let s_here = wp[2];
        wp[2] = if i == 0 {
            exit_z_m
        } else if i + 1 == n {
            entry_z_m
        } else if let Some(grid) = dem {
            grid.sample_elevation(wp[0], wp[1])
        } else if total_len > 1e-9 {
            let frac = (s_here / total_len).clamp(0.0, 1.0);
            exit_z_m + frac * (entry_z_m - exit_z_m)
        } else {
            exit_z_m
        };
    }
    (waypoints, edge_rev)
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
        if candidate_matches_goal(start, goal, &segs, r) {
            out.push(TurnKind::DubinsLsl, segs);
        }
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
        if candidate_matches_goal(start, goal, &segs, r) {
            out.push(TurnKind::DubinsRsr, segs);
        }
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
        if candidate_matches_goal(start, goal, &segs, r) {
            out.push(TurnKind::DubinsLsr, segs);
        }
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
        if candidate_matches_goal(start, goal, &segs, r) {
            out.push(TurnKind::DubinsRsl, segs);
        }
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
                if candidate_matches_goal(start, goal, &segs, r) {
                    out.push(TurnKind::OmegaBulb, segs);
                }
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
                if candidate_matches_goal(start, goal, &segs, r) {
                    out.push(TurnKind::OmegaBulb, segs);
                }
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

#[allow(clippy::too_many_arguments)]
fn evaluate_turn_candidate(
    kind: TurnKind,
    start: Pose2D,
    exit_z_m: f64,
    entry_z_m: f64,
    segs: &[MotionSegment],
    checker: HeadlandChecker<'_>,
    effective_clearance: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Result<HeadlandTurn, SegmentHazard> {
    let r = robot.min_turn_radius_m as f64;
    let step_m = (cfg.arc_sample_step_m as f64).clamp(0.1, 2.0);
    let has_reverse = segs.iter().any(|s| s.reverse && s.length_m > 1e-7);
    let (waypoints, edge_rev) = sample_motion_segments(
        start,
        exit_z_m,
        entry_z_m,
        segs,
        r,
        step_m,
        cfg.dem.as_ref(),
        has_reverse,
    );

    if !checker.polyline_inside(&waypoints, effective_clearance) {
        return Err(SegmentHazard::SlopeExceeded {
            long_slope_pct: f32::NAN,
            max_long_slope_pct: robot.max_long_slope_pct,
            cross_slope_pct: f32::NAN,
            max_cross_slope_pct: robot.max_cross_slope_pct,
        });
    }

    let rev_pen = (cfg.reverse_penalty_factor as f64).max(1.0);

    let (total_dist, rev_dist, mut total_dur, mut total_wh, max_long, max_cross) = if !has_reverse {
        // Fast vectorized 4-wide path for all forward-only turns (Dubins / Omega).
        let ev = evaluate_polyline(&waypoints, robot.headland_speed_m_s, cfg.dem.as_ref(), robot)
            .map_err(|(_, h)| h)?;
        (ev.dist, 0.0_f64, ev.dur, ev.wh, ev.max_long, ev.max_cross)
    } else {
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
    for s in segs {
        if !matches!(s.kind, MotionKind::Straight) && s.length_m > 1e-7 {
            total_angle += s.length_m / r;
            has_arc = true;
        }
    }
    let uses_reverse = rev_dist > 1e-6;
    let scrub_wh = headland_scrub_energy_wh(total_angle, max_long.max(max_cross), cfg)
        * if uses_reverse { rev_pen } else { 1.0 };
    total_wh += scrub_wh;
    // Extra gear-shift dwell for 3-point fishtail reversals.
    if uses_reverse {
        let dwell_s = 3.0 * rev_pen;
        total_dur += dwell_s;
        total_wh += (robot.aux_power_w as f64) * dwell_s / 3600.0;
    }

    // All sampled points lie analytically on circles of radius `r` and straight tangents,
    // so curvature is exact `1/r` (or `0` for straight-only) for forward-only curves.
    let max_curv = if uses_reverse {
        max_polyline_curvature(&waypoints, true)
    } else if has_arc {
        1.0 / r
    } else {
        0.0
    };

    Ok(HeadlandTurn {
        kind,
        waypoints,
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
        return plan_skid_steer_turn(
            exit_pose,
            exit_z_m,
            entry_pose,
            entry_z_m,
            checker,
            req_clearance,
            robot,
            cfg,
        );
    }

    let mut best_forward: Option<HeadlandTurn> = None;
    let mut best_reverse: Option<HeadlandTurn> = None;
    let mut saw_hazard: Option<SegmentHazard> = None;
    let max_curv_limit = 1.0 / r + 1e-5;
    let chord_gap = dist_2d([exit_pose.x_m, exit_pose.y_m], [entry_pose.x_m, entry_pose.y_m]);

    // Lazily generate one kinematic family at a time into a stack buffer (zero heap allocs)
    // and stop immediately once a valid forward turn is found.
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
        // Sort candidates shortest-first so the optimal maneuver is evaluated first and
        // wrap-around candidates can be pruned immediately without sampling.
        group.sort_by(|a, b| {
            let la = a.1[0].length_m + a.1[1].length_m + a.1[2].length_m;
            let lb = b.1[0].length_m + b.1[1].length_m + b.1[2].length_m;
            la.total_cmp(&lb)
        });
        for clearance in [req_clearance, 0.0_f64] {
            for &(kind, ref segs) in group.iter() {
                let cand_len = segs[0].length_m + segs[1].length_m + segs[2].length_m;
                if let Some(ref cur_best) = best_forward {
                    if !force_fishtail && cand_len > (cur_best.distance_m as f64) * 1.25 + 0.5 {
                        break;
                    }
                }
                if force_fishtail {
                    if let Some(ref cur_best) = best_reverse {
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
                match evaluate_turn_candidate(
                    kind,
                    exit_pose,
                    exit_z_m,
                    entry_z_m,
                    segs,
                    checker,
                    clearance,
                    robot,
                    cfg,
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
                            Some(cur) => {
                                let score_new =
                                    turn.energy_wh as f64 + 0.002 * (turn.distance_m as f64);
                                let score_cur =
                                    cur.energy_wh as f64 + 0.002 * (cur.distance_m as f64);
                                score_new < score_cur
                            }
                        };
                        if better {
                            *slot = Some(turn);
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
            // Prefer forward-only turns whenever they are reasonably close in energy;
            // reverse fishtail is only chosen when forward-only is unavailable or vastly costlier.
            let rev_eff = (rev.energy_wh as f64) * (cfg.reverse_penalty_factor as f64).max(1.0);
            if (fwd.energy_wh as f64) <= rev_eff * 1.15 {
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
fn plan_skid_steer_turn(
    exit_pose: Pose2D,
    exit_z_m: f64,
    entry_pose: Pose2D,
    entry_z_m: f64,
    checker: HeadlandChecker<'_>,
    effective_clearance: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Result<HeadlandTurn, PlanError> {
    let dist = dist_2d([exit_pose.x_m, exit_pose.y_m], [entry_pose.x_m, entry_pose.y_m]);
    let step_m = (cfg.arc_sample_step_m as f64).clamp(0.1, 2.0);
    let n = if dist > 1e-6 {
        (ceil(dist / step_m) as usize).max(1)
    } else {
        1
    };

    let mut waypoints = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let t = (k as f64) / (n as f64);
        let x = exit_pose.x_m + t * (entry_pose.x_m - exit_pose.x_m);
        let y = exit_pose.y_m + t * (entry_pose.y_m - exit_pose.y_m);
        let z = if k == 0 {
            exit_z_m
        } else if k == n {
            entry_z_m
        } else if let Some(grid) = cfg.dem.as_ref() {
            grid.sample_elevation(x, y)
        } else {
            exit_z_m + t * (entry_z_m - exit_z_m)
        };
        waypoints.push([x, y, z]);
    }

    if !checker.polyline_inside(&waypoints, effective_clearance)
        && !checker.polyline_inside(&waypoints, 0.0)
    {
        return Err(PlanError::InfeasibleHeadlandTurn {
            from_row_id: 0,
            to_row_id: 0,
            reason: String::from("skid-steer transit leaves headland boundary"),
        });
    }

    let mut total_dist = 0.0;
    let mut total_dur = 0.0;
    let mut total_wh = 0.0;
    let mut max_long = 0.0_f64;
    let mut max_cross = 0.0_f64;

    for (idx, win) in waypoints.windows(2).enumerate() {
        let p0 = win[0];
        let p1 = win[1];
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
        let se = evaluate_segment_energy(p0, p1, robot.headland_speed_m_s, cross_pct, robot)
            .map_err(|hazard| PlanError::HazardDetected {
                row_id: None,
                segment_index: idx,
                hazard,
            })?;
        total_dist += se.distance_m;
        total_dur += se.duration_s;
        total_wh += se.energy_wh;
        max_long = max_long.max(fabs(se.long_slope_pct));
        max_cross = max_cross.max(fabs(se.cross_slope_pct));
    }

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

    Ok(HeadlandTurn {
        kind: TurnKind::SkidSteer,
        waypoints,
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

/// Evaluates scalar transit cost along straight corner segments without heap allocations.
fn eval_corner_path_scalar(
    corners: &[[f64; 2]],
    z_start: f64,
    z_end: f64,
    step_m: f64,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Result<(f64, f64, f64, f64, f64), SegmentHazard> {
    let mut total_horiz = 0.0;
    for win in corners.windows(2) {
        total_horiz += dist_2d(win[0], win[1]);
    }

    let dem = cfg.dem.as_ref();
    let mass = robot.mass_kg as f64;
    let c_rr = robot.rolling_coeff as f64;
    let v = (robot.headland_speed_m_s as f64).max(1e-6);
    let inv_v = 1.0 / v;
    let inv_drive = 1.0 / (robot.drive_efficiency as f64);
    let regen = robot.regen_efficiency as f64;
    let aux = robot.aux_power_w as f64;
    let max_long_lim = (robot.max_long_slope_pct as f64) + 1e-6;
    let max_cross_lim = (robot.max_cross_slope_pct as f64) + 1e-6;
    let mg = mass * crate::types::GRAVITY_M_S2;

    let mut total_dist = 0.0;
    let mut total_dur = 0.0;
    let mut total_wh = 0.0;
    let mut max_long = 0.0_f64;
    let mut max_cross = 0.0_f64;

    let mut prev_pt = [corners[0][0], corners[0][1], z_start];
    let mut prev_grad = if let Some(grid) = dem {
        let (_, gx, gy) = grid.sample_elev_and_grad(prev_pt[0], prev_pt[1]);
        (gx, gy)
    } else {
        (0.0, 0.0)
    };
    let mut s_acc = 0.0;
    let last_leg_idx = corners.len().saturating_sub(2);

    for (leg_idx, win) in corners.windows(2).enumerate() {
        let a = win[0];
        let b = win[1];
        let d = dist_2d(a, b);
        if d <= 1e-9 {
            continue;
        }
        let n = if dem.is_some() {
            (ceil(d / step_m) as usize).max(1)
        } else {
            1
        };
        let ux = (b[0] - a[0]) / d;
        let uy = (b[1] - a[1]) / d;
        let ds_horiz = d / (n as f64);
        let inv_ds_horiz = 1.0 / ds_horiz;
        let ds_h2 = ds_horiz * ds_horiz;
        let dx_step = (b[0] - a[0]) / (n as f64);
        let dy_step = (b[1] - a[1]) / (n as f64);
        let inv_3600 = 1.0 / 3600.0;

        let mut k = 1usize;
        if let Some(grid) = dem {
            // 4-wide SoA batch DEM + terramechanics loop for LLVM auto-vectorization.
            while k + 3 <= n {
                let mut xs = [0.0_f64; 4];
                let mut ys = [0.0_f64; 4];
                for lane in 0..4 {
                    let kf = (k + lane) as f64;
                    xs[lane] = a[0] + kf * dx_step;
                    ys[lane] = a[1] + kf * dy_step;
                }
                let (mut zs, gxs, gys) = grid.sample_elev_and_grad_x4(xs, ys);
                if leg_idx == last_leg_idx && k + 3 == n {
                    zs[3] = z_end;
                }
                let z_prevs = [prev_pt[2], zs[0], zs[1], zs[2]];
                let gx_prevs = [prev_grad.0, gxs[0], gxs[1], gxs[2]];
                let gy_prevs = [prev_grad.1, gys[0], gys[1], gys[2]];
                let mut dzs = [0.0_f64; 4];
                let mut ds2 = [0.0_f64; 4];
                for lane in 0..4 {
                    let dz = zs[lane] - z_prevs[lane];
                    dzs[lane] = dz;
                    ds2[lane] = ds_h2 + dz * dz;
                }
                let dss = sqrt_x4(ds2);
                for lane in 0..4 {
                    let dz = dzs[lane];
                    let long_pct = 100.0 * dz * inv_ds_horiz;
                    let gx = 0.5 * (gx_prevs[lane] + gxs[lane]);
                    let gy = 0.5 * (gy_prevs[lane] + gys[lane]);
                    let cross_pct = 100.0 * (gx * (-uy) + gy * ux);
                    let abs_long = fabs(long_pct);
                    let abs_cross = fabs(cross_pct);
                    if abs_long > max_long_lim || abs_cross > max_cross_lim {
                        return Err(SegmentHazard::SlopeExceeded {
                            long_slope_pct: long_pct as f32,
                            max_long_slope_pct: robot.max_long_slope_pct,
                            cross_slope_pct: cross_pct as f32,
                            max_cross_slope_pct: robot.max_cross_slope_pct,
                        });
                    }
                    let ds = dss[lane];
                    let inv_ds = 1.0 / ds;
                    let p_mech = mg * (c_rr * (ds_horiz * inv_ds) + (dz * inv_ds)) * v;
                    let p_drive = if p_mech >= 0.0 {
                        p_mech * inv_drive
                    } else {
                        p_mech * regen
                    };
                    let p_total = (p_drive + aux).max(0.0);
                    let dur = ds * inv_v;
                    total_dist += ds;
                    total_dur += dur;
                    total_wh += p_total * dur * inv_3600;
                    if abs_long > max_long {
                        max_long = abs_long;
                    }
                    if abs_cross > max_cross {
                        max_cross = abs_cross;
                    }
                }
                prev_pt = [xs[3], ys[3], zs[3]];
                prev_grad = (gxs[3], gys[3]);
                k += 4;
            }
        }

        while k <= n {
            let x = a[0] + (k as f64) * dx_step;
            let y = a[1] + (k as f64) * dy_step;
            let is_final = leg_idx == last_leg_idx && k == n;
            let (z, cur_grad) = if let Some(grid) = dem {
                let (gz, gx, gy) = grid.sample_elev_and_grad(x, y);
                (if is_final { z_end } else { gz }, (gx, gy))
            } else {
                let lz = if is_final {
                    z_end
                } else if total_horiz > 1e-9 {
                    z_start + ((s_acc + (k as f64) * ds_horiz) / total_horiz) * (z_end - z_start)
                } else {
                    z_start
                };
                (lz, (0.0, 0.0))
            };

            let dz = z - prev_pt[2];
            let long_pct = 100.0 * dz * inv_ds_horiz;
            let cross_pct = if dem.is_some() {
                let gx = 0.5 * (prev_grad.0 + cur_grad.0);
                let gy = 0.5 * (prev_grad.1 + cur_grad.1);
                100.0 * (gx * (-uy) + gy * ux)
            } else {
                0.0
            };

            let abs_long = fabs(long_pct);
            let abs_cross = fabs(cross_pct);
            if abs_long > max_long_lim || abs_cross > max_cross_lim {
                return Err(SegmentHazard::SlopeExceeded {
                    long_slope_pct: long_pct as f32,
                    max_long_slope_pct: robot.max_long_slope_pct,
                    cross_slope_pct: cross_pct as f32,
                    max_cross_slope_pct: robot.max_cross_slope_pct,
                });
            }

            let ds = sqrt(ds_h2 + dz * dz);
            let p_mech = mg * (c_rr * (ds_horiz / ds) + (dz / ds)) * v;
            let p_drive = if p_mech >= 0.0 {
                p_mech * inv_drive
            } else {
                p_mech * regen
            };
            let p_total = (p_drive + aux).max(0.0);
            let dur = ds * inv_v;

            total_dist += ds;
            total_dur += dur;
            total_wh += p_total * dur * inv_3600;
            if abs_long > max_long {
                max_long = abs_long;
            }
            if abs_cross > max_cross {
                max_cross = abs_cross;
            }
            prev_pt = [x, y, z];
            prev_grad = cur_grad;
            k += 1;
        }
        s_acc += d;
    }

    let mut bend_ang = 0.0;
    for w in corners.windows(3) {
        if dist_2d(w[0], w[1]) > 1e-6 && dist_2d(w[1], w[2]) > 1e-6 {
            let h1 = heading_2d(w[0], w[1]);
            let h2 = heading_2d(w[1], w[2]);
            bend_ang += fabs(angle_diff(h2, h1));
        }
    }
    total_wh += headland_scrub_energy_wh(bend_ang, max_long.max(max_cross), cfg);
    Ok((total_dist, total_dur, total_wh, max_long, max_cross))
}

/// Evaluates headland transit scalar cost without allocating sampled waypoints.
pub(crate) fn eval_headland_transit_cost(
    p_from: [f64; 3],
    p_to: [f64; 3],
    field_bbox: [f64; 4],
    checker: HeadlandChecker<'_>,
    robot: &RobotProfile,
    cfg: &PlannerConfig,
) -> Result<TransitCost, PlanError> {
    let [min_x, max_x, min_y, max_y] = field_bbox;
    let margin = (robot.min_turn_radius_m as f64).max(1.5);
    let mid_y = 0.5 * (min_y + max_y);
    let crosses_field = (p_from[1] < mid_y && p_to[1] > mid_y)
        || (p_from[1] > mid_y && p_to[1] < mid_y);

    // Order candidate corridors shortest-first to skip obviously longer opposite-side corridors.
    let (cand_kinds, cand_count): ([u8; 3], usize) = if !crosses_field {
        ([0, 0, 0], 1)
    } else {
        let west_x = min_x - margin;
        let east_x = max_x + margin;
        let west_lat = fabs(p_from[0] - west_x) + fabs(p_to[0] - west_x);
        let east_lat = fabs(p_from[0] - east_x) + fabs(p_to[0] - east_x);
        if west_lat <= east_lat {
            ([1, 2, 0], 3)
        } else {
            ([2, 1, 0], 3)
        }
    };

    let step_m = (cfg.arc_sample_step_m as f64 * 16.0).clamp(4.0, 12.0);
    let mut best: Option<TransitCost> = None;
    let mut saw_hazard: Option<SegmentHazard> = None;

    for (idx, &kind) in cand_kinds[..cand_count].iter().enumerate() {
        if crosses_field && kind == 0 && best.is_some() {
            break;
        }
        // If the first (shorter) perimeter corridor already succeeded and is much shorter than
        // the opposite side (> 40 m shorter), skip evaluating the far side.
        if crosses_field && idx == 1 && best.is_some() {
            let west_x = min_x - margin;
            let east_x = max_x + margin;
            let west_lat = fabs(p_from[0] - west_x) + fabs(p_to[0] - west_x);
            let east_lat = fabs(p_from[0] - east_x) + fabs(p_to[0] - east_x);
            if fabs(west_lat - east_lat) > 40.0 {
                break;
            }
        }
        let (buf, len) = build_transit_corners(p_from, p_to, field_bbox, margin, kind);
        let corners = &buf[..len];
        if !checker.corners_inside(corners, 0.0) {
            continue;
        }
        match eval_corner_path_scalar(corners, p_from[2], p_to[2], step_m, robot, cfg) {
            Ok((dist, dur, wh, max_long, max_cross)) => {
                let replace = match best {
                    None => true,
                    Some(cur) => wh < cur.wh,
                };
                if replace {
                    best = Some(TransitCost {
                        dist,
                        dur,
                        wh,
                        max_long,
                        max_cross,
                        corridor_kind: kind,
                    });
                }
            }
            Err(h) => {
                saw_hazard = Some(h);
            }
        }
    }

    match best {
        Some(res) => Ok(res),
        None => {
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
    let step_m = (cfg.arc_sample_step_m as f64 * 16.0).clamp(4.0, 12.0);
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
