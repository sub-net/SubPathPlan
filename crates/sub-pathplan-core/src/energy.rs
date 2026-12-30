use alloc::vec::Vec;

use crate::math::{fabs, fabs_f32, sqrt, sqrt_x4_f32, sqrt_x8_f32};
use crate::types::{
    DemGrid, EnergySample, MissionPlan, PlannerConfig, RobotProfile, SegmentEnergy, SegmentHazard,
    GRAVITY_M_S2,
};

/// Evaluates directional terramechanics power and energy for a single straight segment `p0 -> p1`.
///
/// Enforces longitudinal and lateral cross-slope safety gates, returning
/// `Err(SegmentHazard::SlopeExceeded { .. })` when either limit is violated.
pub fn evaluate_segment_energy(
    p0: [f64; 3],
    p1: [f64; 3],
    speed_m_s: f32,
    cross_slope_pct: f32,
    robot: &RobotProfile,
) -> Result<SegmentEnergy, SegmentHazard> {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let dz = p1[2] - p0[2];
    let ds_horiz = sqrt(dx * dx + dy * dy);
    let ds = sqrt(ds_horiz * ds_horiz + dz * dz);

    let cross_pct = cross_slope_pct as f64;
    if ds <= 1e-12 {
        if fabs(cross_pct) > (robot.max_cross_slope_pct as f64) + 1e-6 {
            return Err(SegmentHazard::SlopeExceeded {
                long_slope_pct: 0.0,
                max_long_slope_pct: robot.max_long_slope_pct,
                cross_slope_pct,
                max_cross_slope_pct: robot.max_cross_slope_pct,
            });
        }
        return Ok(SegmentEnergy {
            distance_m: 0.0,
            horiz_distance_m: 0.0,
            delta_z_m: 0.0,
            long_slope_pct: 0.0,
            cross_slope_pct: cross_pct,
            mech_power_w: 0.0,
            drive_power_w: 0.0,
            total_power_w: robot.aux_power_w as f64,
            duration_s: 0.0,
            energy_wh: 0.0,
        });
    }

    let long_pct = if ds_horiz > 1e-12 {
        100.0 * dz / ds_horiz
    } else if dz >= 0.0 {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    };

    if fabs(long_pct) > (robot.max_long_slope_pct as f64) + 1e-6
        || fabs(cross_pct) > (robot.max_cross_slope_pct as f64) + 1e-6
    {
        return Err(SegmentHazard::SlopeExceeded {
            long_slope_pct: long_pct as f32,
            max_long_slope_pct: robot.max_long_slope_pct,
            cross_slope_pct,
            max_cross_slope_pct: robot.max_cross_slope_pct,
        });
    }

    // Exact trigonometric identities for `alpha = atan2(dz, ds_horiz)`:
    // `cos(alpha) = ds_horiz / ds`, `sin(alpha) = dz / ds`.
    let cos_a = ds_horiz / ds;
    let sin_a = dz / ds;
    let mass = robot.mass_kg as f64;
    let c_rr = robot.rolling_coeff as f64;
    let v = (speed_m_s as f64).max(1e-6);

    let f_roll = c_rr * mass * GRAVITY_M_S2 * cos_a;
    let f_grade = mass * GRAVITY_M_S2 * sin_a;
    let p_mech = (f_roll + f_grade) * v;
    let p_drive = if p_mech >= 0.0 {
        p_mech / (robot.drive_efficiency as f64)
    } else {
        p_mech * (robot.regen_efficiency as f64)
    };
    let p_total = (p_drive + (robot.aux_power_w as f64)).max(0.0);
    let duration_s = ds / v;
    let energy_wh = p_total * duration_s / 3600.0;

    Ok(SegmentEnergy {
        distance_m: ds,
        horiz_distance_m: ds_horiz,
        delta_z_m: dz,
        long_slope_pct: long_pct,
        cross_slope_pct: cross_pct,
        mech_power_w: p_mech,
        drive_power_w: p_drive,
        total_power_w: p_total,
        duration_s,
        energy_wh,
    })
}

#[derive(Clone, Copy)]
pub(crate) struct PolylineEval {
    pub(crate) dist: f64,
    pub(crate) dur: f64,
    pub(crate) wh: f64,
    pub(crate) max_long: f64,
    pub(crate) max_cross: f64,
}

/// Evaluates BOTH Forward (`waypoints[0..n]`) and Reverse (`waypoints[n-1..=0]`) traversals of a
/// directed 3D polyline in a single 4-wide SoA pass, halving distance, `sqrt`, and DEM gradient work.
#[inline(always)]
pub(crate) fn evaluate_polyline_both_dirs(
    waypoints: &[[f64; 3]],
    speed_m_s: f32,
    dem: Option<&DemGrid>,
    robot: &RobotProfile,
) -> Result<(PolylineEval, PolylineEval), (usize, SegmentHazard)> {
    let n_edges = waypoints.len().saturating_sub(1);
    if n_edges == 0 {
        let zero = PolylineEval {
            dist: 0.0,
            dur: 0.0,
            wh: 0.0,
            max_long: 0.0,
            max_cross: 0.0,
        };
        return Ok((
            zero,
            PolylineEval {
                dist: 0.0,
                dur: 0.0,
                wh: 0.0,
                max_long: 0.0,
                max_cross: 0.0,
            },
        ));
    }

    let c_rr = robot.rolling_coeff;
    let v = speed_m_s.max(1e-6);
    let inv_v = 1.0_f32 / v;
    let inv_drive = 1.0_f32 / robot.drive_efficiency;
    let regen = robot.regen_efficiency;
    let aux = robot.aux_power_w;
    let mg_v = robot.mass_kg * (GRAVITY_M_S2 as f32) * v;
    let max_long_lim = robot.max_long_slope_pct + 1e-5;
    let max_cross_lim = robot.max_cross_slope_pct + 1e-5;
    let inv_3600 = 1.0_f32 / 3600.0;
    let (oe, on) = dem.map_or((0.0, 0.0), |g| (g.origin_east_m, g.origin_north_m));
    let has_dem = dem.is_some();

    let mut total_dist = 0.0_f64;
    let mut total_dur = 0.0_f64;
    let mut total_fwd_wh = 0.0_f64;
    let mut total_rev_wh = 0.0_f64;
    let mut max_long = 0.0_f64;
    let mut max_cross = 0.0_f64;

    let mut idx = 0usize;
    while idx + 8 <= n_edges {
        let mut dx = [0.0_f32; 8];
        let mut dy = [0.0_f32; 8];
        let mut dz = [0.0_f32; 8];
        let mut mx = [0.0_f32; 8];
        let mut my = [0.0_f32; 8];
        let mut horiz2 = [0.0_f32; 8];
        let mut len2 = [0.0_f32; 8];

        for lane in 0..8 {
            let p0 = waypoints[idx + lane];
            let p1 = waypoints[idx + lane + 1];
            let lx = (p1[0] - p0[0]) as f32;
            let ly = (p1[1] - p0[1]) as f32;
            let lz = (p1[2] - p0[2]) as f32;
            dx[lane] = lx;
            dy[lane] = ly;
            dz[lane] = lz;
            mx[lane] = (0.5 * (p0[0] + p1[0]) - oe) as f32;
            my[lane] = (0.5 * (p0[1] + p1[1]) - on) as f32;
            let h2 = lx * lx + ly * ly;
            horiz2[lane] = h2;
            len2[lane] = h2 + lz * lz;
        }

        let ds_horiz = sqrt_x8_f32(horiz2);
        let ds = sqrt_x8_f32(len2);

        let (gx, gy) = if let Some(grid) = dem {
            grid.sample_gradient_x8_f32(mx, my)
        } else {
            ([0.0; 8], [0.0; 8])
        };

        let mut any_hazard = false;
        let mut lane_dist = [0.0_f32; 8];
        let mut lane_dur = [0.0_f32; 8];
        let mut lane_fwd_wh = [0.0_f32; 8];
        let mut lane_rev_wh = [0.0_f32; 8];
        let mut lane_abs_long = [0.0_f32; 8];
        let mut lane_abs_cross = [0.0_f32; 8];

        for lane in 0..8 {
            let s = ds[lane];
            let sh = ds_horiz[lane];
            let inv_h = 1.0_f32 / sh;
            let cross = if has_dem {
                100.0_f32 * (gx[lane] * (-dy[lane] * inv_h) + gy[lane] * (dx[lane] * inv_h))
            } else {
                0.0
            };
            let abs_c = fabs_f32(cross);
            let abs_l = fabs_f32(100.0_f32 * dz[lane] * inv_h);
            let ok = (sh > 1e-6)
                & (s > 1e-6)
                & (abs_l <= max_long_lim)
                & (abs_c <= max_cross_lim);
            any_hazard |= !ok;

            let inv_s = 1.0_f32 / s;
            let roll_term = c_rr * (sh * inv_s);
            let grade_term = dz[lane] * inv_s;
            let p_mech_fwd = mg_v * (roll_term + grade_term);
            let p_mech_rev = mg_v * (roll_term - grade_term);
            let p_drive_fwd = if p_mech_fwd >= 0.0 {
                p_mech_fwd * inv_drive
            } else {
                p_mech_fwd * regen
            };
            let p_drive_rev = if p_mech_rev >= 0.0 {
                p_mech_rev * inv_drive
            } else {
                p_mech_rev * regen
            };
            let dur = s * inv_v;
            let dur_h = dur * inv_3600;
            lane_dist[lane] = s;
            lane_dur[lane] = dur;
            lane_fwd_wh[lane] = (p_drive_fwd + aux).max(0.0) * dur_h;
            lane_rev_wh[lane] = (p_drive_rev + aux).max(0.0) * dur_h;
            lane_abs_long[lane] = abs_l;
            lane_abs_cross[lane] = abs_c;
        }

        if any_hazard {
            for lane in 0..8 {
                let p0 = waypoints[idx + lane];
                let p1 = waypoints[idx + lane + 1];
                let cross_pct = if let Some(grid) = dem {
                    let ldx = p1[0] - p0[0];
                    let ldy = p1[1] - p0[1];
                    let sh = sqrt(ldx * ldx + ldy * ldy);
                    if sh > 1e-9 {
                        let (dgx, dgy) =
                            grid.sample_gradient(0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]));
                        (100.0 * (dgx * (-ldy / sh) + dgy * (ldx / sh))) as f32
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let fwd_seg = evaluate_segment_energy(p0, p1, speed_m_s, cross_pct, robot)
                    .map_err(|h| (idx + lane, h))?;
                let rev_seg = evaluate_segment_energy(p1, p0, speed_m_s, -cross_pct, robot)
                    .map_err(|h| (idx + lane, h))?;
                total_dist += fwd_seg.distance_m;
                total_dur += fwd_seg.duration_s;
                total_fwd_wh += fwd_seg.energy_wh;
                total_rev_wh += rev_seg.energy_wh;
                max_long = max_long.max(fabs(fwd_seg.long_slope_pct));
                max_cross = max_cross.max(fabs(fwd_seg.cross_slope_pct));
            }
            idx += 8;
            continue;
        }

        total_dist += (((lane_dist[0] + lane_dist[1]) + (lane_dist[2] + lane_dist[3]))
            + ((lane_dist[4] + lane_dist[5]) + (lane_dist[6] + lane_dist[7]))) as f64;
        total_dur += (((lane_dur[0] + lane_dur[1]) + (lane_dur[2] + lane_dur[3]))
            + ((lane_dur[4] + lane_dur[5]) + (lane_dur[6] + lane_dur[7]))) as f64;
        total_fwd_wh += (((lane_fwd_wh[0] + lane_fwd_wh[1]) + (lane_fwd_wh[2] + lane_fwd_wh[3]))
            + ((lane_fwd_wh[4] + lane_fwd_wh[5]) + (lane_fwd_wh[6] + lane_fwd_wh[7])))
            as f64;
        total_rev_wh += (((lane_rev_wh[0] + lane_rev_wh[1]) + (lane_rev_wh[2] + lane_rev_wh[3]))
            + ((lane_rev_wh[4] + lane_rev_wh[5]) + (lane_rev_wh[6] + lane_rev_wh[7])))
            as f64;
        max_long = max_long.max(
            (lane_abs_long[0]
                .max(lane_abs_long[1])
                .max(lane_abs_long[2].max(lane_abs_long[3]))
                .max(
                    lane_abs_long[4]
                        .max(lane_abs_long[5])
                        .max(lane_abs_long[6].max(lane_abs_long[7])),
                )) as f64,
        );
        max_cross = max_cross.max(
            (lane_abs_cross[0]
                .max(lane_abs_cross[1])
                .max(lane_abs_cross[2].max(lane_abs_cross[3]))
                .max(
                    lane_abs_cross[4]
                        .max(lane_abs_cross[5])
                        .max(lane_abs_cross[6].max(lane_abs_cross[7])),
                )) as f64,
        );
        idx += 8;
    }

    while idx + 4 <= n_edges {
        let mut dx = [0.0_f32; 4];
        let mut dy = [0.0_f32; 4];
        let mut dz = [0.0_f32; 4];
        let mut mx = [0.0_f32; 4];
        let mut my = [0.0_f32; 4];
        let mut horiz2 = [0.0_f32; 4];
        let mut len2 = [0.0_f32; 4];

        for lane in 0..4 {
            let p0 = waypoints[idx + lane];
            let p1 = waypoints[idx + lane + 1];
            let lx = (p1[0] - p0[0]) as f32;
            let ly = (p1[1] - p0[1]) as f32;
            let lz = (p1[2] - p0[2]) as f32;
            dx[lane] = lx;
            dy[lane] = ly;
            dz[lane] = lz;
            mx[lane] = (0.5 * (p0[0] + p1[0]) - oe) as f32;
            my[lane] = (0.5 * (p0[1] + p1[1]) - on) as f32;
            let h2 = lx * lx + ly * ly;
            horiz2[lane] = h2;
            len2[lane] = h2 + lz * lz;
        }

        let ds_horiz = sqrt_x4_f32(horiz2);
        let ds = sqrt_x4_f32(len2);

        let (gx, gy) = if let Some(grid) = dem {
            grid.sample_gradient_x4_f32(mx, my)
        } else {
            ([0.0; 4], [0.0; 4])
        };

        let mut any_hazard = false;
        let mut lane_dist = [0.0_f32; 4];
        let mut lane_dur = [0.0_f32; 4];
        let mut lane_fwd_wh = [0.0_f32; 4];
        let mut lane_rev_wh = [0.0_f32; 4];
        let mut lane_abs_long = [0.0_f32; 4];
        let mut lane_abs_cross = [0.0_f32; 4];

        for lane in 0..4 {
            let s = ds[lane];
            let sh = ds_horiz[lane];
            let inv_h = 1.0_f32 / sh;
            let cross = if has_dem {
                100.0_f32 * (gx[lane] * (-dy[lane] * inv_h) + gy[lane] * (dx[lane] * inv_h))
            } else {
                0.0
            };
            let abs_c = fabs_f32(cross);
            let abs_l = fabs_f32(100.0_f32 * dz[lane] * inv_h);
            let ok = (sh > 1e-6)
                & (s > 1e-6)
                & (abs_l <= max_long_lim)
                & (abs_c <= max_cross_lim);
            any_hazard |= !ok;

            let inv_s = 1.0_f32 / s;
            let roll_term = c_rr * (sh * inv_s);
            let grade_term = dz[lane] * inv_s;
            let p_mech_fwd = mg_v * (roll_term + grade_term);
            let p_mech_rev = mg_v * (roll_term - grade_term);
            let p_drive_fwd = if p_mech_fwd >= 0.0 {
                p_mech_fwd * inv_drive
            } else {
                p_mech_fwd * regen
            };
            let p_drive_rev = if p_mech_rev >= 0.0 {
                p_mech_rev * inv_drive
            } else {
                p_mech_rev * regen
            };
            let dur = s * inv_v;
            let dur_h = dur * inv_3600;
            lane_dist[lane] = s;
            lane_dur[lane] = dur;
            lane_fwd_wh[lane] = (p_drive_fwd + aux).max(0.0) * dur_h;
            lane_rev_wh[lane] = (p_drive_rev + aux).max(0.0) * dur_h;
            lane_abs_long[lane] = abs_l;
            lane_abs_cross[lane] = abs_c;
        }

        if any_hazard {
            for lane in 0..4 {
                let p0 = waypoints[idx + lane];
                let p1 = waypoints[idx + lane + 1];
                let cross_pct = if let Some(grid) = dem {
                    let ldx = p1[0] - p0[0];
                    let ldy = p1[1] - p0[1];
                    let sh = sqrt(ldx * ldx + ldy * ldy);
                    if sh > 1e-9 {
                        let (dgx, dgy) =
                            grid.sample_gradient(0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]));
                        (100.0 * (dgx * (-ldy / sh) + dgy * (ldx / sh))) as f32
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let fwd_seg = evaluate_segment_energy(p0, p1, speed_m_s, cross_pct, robot)
                    .map_err(|h| (idx + lane, h))?;
                let rev_seg = evaluate_segment_energy(p1, p0, speed_m_s, -cross_pct, robot)
                    .map_err(|h| (idx + lane, h))?;
                total_dist += fwd_seg.distance_m;
                total_dur += fwd_seg.duration_s;
                total_fwd_wh += fwd_seg.energy_wh;
                total_rev_wh += rev_seg.energy_wh;
                max_long = max_long.max(fabs(fwd_seg.long_slope_pct));
                max_cross = max_cross.max(fabs(fwd_seg.cross_slope_pct));
            }
            idx += 4;
            continue;
        }

        total_dist += ((lane_dist[0] + lane_dist[1]) + (lane_dist[2] + lane_dist[3])) as f64;
        total_dur += ((lane_dur[0] + lane_dur[1]) + (lane_dur[2] + lane_dur[3])) as f64;
        total_fwd_wh +=
            ((lane_fwd_wh[0] + lane_fwd_wh[1]) + (lane_fwd_wh[2] + lane_fwd_wh[3])) as f64;
        total_rev_wh +=
            ((lane_rev_wh[0] + lane_rev_wh[1]) + (lane_rev_wh[2] + lane_rev_wh[3])) as f64;
        max_long = max_long.max(
            (lane_abs_long[0]
                .max(lane_abs_long[1])
                .max(lane_abs_long[2].max(lane_abs_long[3]))) as f64,
        );
        max_cross = max_cross.max(
            (lane_abs_cross[0]
                .max(lane_abs_cross[1])
                .max(lane_abs_cross[2].max(lane_abs_cross[3]))) as f64,
        );
        idx += 4;
    }

    // Scalar tail for remaining 0..3 edges.
    while idx < n_edges {
        let p0 = waypoints[idx];
        let p1 = waypoints[idx + 1];
        let cross_pct = if let Some(grid) = dem {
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

        let fwd_seg = evaluate_segment_energy(p0, p1, speed_m_s, cross_pct, robot)
            .map_err(|h| (idx, h))?;
        let rev_seg = evaluate_segment_energy(p1, p0, speed_m_s, -cross_pct, robot)
            .map_err(|h| (idx, h))?;
        total_dist += fwd_seg.distance_m;
        total_dur += fwd_seg.duration_s;
        total_fwd_wh += fwd_seg.energy_wh;
        total_rev_wh += rev_seg.energy_wh;
        let abs_long = fabs(fwd_seg.long_slope_pct);
        let abs_cross = fabs(fwd_seg.cross_slope_pct);
        if abs_long > max_long {
            max_long = abs_long;
        }
        if abs_cross > max_cross {
            max_cross = abs_cross;
        }
        idx += 1;
    }

    Ok((
        PolylineEval {
            dist: total_dist,
            dur: total_dur,
            wh: total_fwd_wh,
            max_long,
            max_cross,
        },
        PolylineEval {
            dist: total_dist,
            dur: total_dur,
            wh: total_rev_wh,
            max_long,
            max_cross,
        },
    ))
}

/// Computes extra headland turning scrub energy (`Wh`).
#[inline]
pub(crate) fn headland_scrub_energy_wh(
    total_turn_angle_rad: f64,
    max_abs_slope_pct: f64,
    cfg: &PlannerConfig,
) -> f64 {
    let k_turn = (cfg.turn_scrub_wh_per_rad as f64).max(0.0);
    let k_slope = (cfg.turn_slope_factor as f64).max(0.0);
    k_turn * fabs(total_turn_angle_rad) * (1.0 + k_slope * fabs(max_abs_slope_pct) / 100.0)
}

/// Computes remaining State-of-Charge (`%`) after consuming `energy_wh` with `robot.safety_margin`.
#[inline]
pub(crate) fn soc_pct_after_energy(consumed_wh: f64, robot: &RobotProfile) -> f32 {
    let effective_wh = consumed_wh * (robot.safety_margin as f64);
    let soc = 100.0 * (1.0 - effective_wh / (robot.battery_wh as f64));
    soc as f32
}

/// Simulates segment-by-segment power, cumulative energy, and State-of-Charge curve for a [`MissionPlan`].
pub fn simulate_mission_energy(
    plan: &MissionPlan,
    robot: &RobotProfile,
    _cfg: &PlannerConfig,
) -> Vec<EnergySample> {
    let mut samples = Vec::new();
    let mut cum_dist = 0.0_f64;
    let mut cum_time = 0.0_f64;

    for sortie in &plan.sorties {
        let mut sortie_energy_wh = 0.0_f64;
        for (seg_idx, seg) in sortie.segments.iter().enumerate() {
            cum_dist += seg.distance_m as f64;
            cum_time += seg.duration_s as f64;
            sortie_energy_wh += seg.energy_wh as f64;
            let avg_power_w = if seg.duration_s > 1e-6 {
                ((seg.energy_wh as f64) * 3600.0 / (seg.duration_s as f64)) as f32
            } else {
                robot.aux_power_w
            };
            let soc = soc_pct_after_energy(sortie_energy_wh, robot);
            samples.push(EnergySample {
                sortie_index: sortie.sortie_index,
                segment_index: seg_idx,
                segment_kind: seg.kind,
                cumulative_distance_m: cum_dist as f32,
                cumulative_time_s: cum_time as f32,
                power_w: avg_power_w,
                segment_energy_wh: seg.energy_wh,
                cumulative_energy_wh: sortie_energy_wh as f32,
                soc_pct: soc,
                long_slope_pct: seg.max_long_slope_pct,
                cross_slope_pct: seg.max_cross_slope_pct,
            });
        }
    }

    samples
}
