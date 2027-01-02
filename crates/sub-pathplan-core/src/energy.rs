use alloc::vec::Vec;

use crate::math::{ceil, fabs, fabs_f32, sqrt, sqrt_f32, sqrt_x4_f32, sqrt_x8_f32};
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

/// Maximum subdivision steps per polyline edge to guard against extreme inputs.
const MAX_SUBDIV_PER_EDGE: usize = 100_000;

/// Evaluates BOTH Forward (`p0 -> p1`) and Reverse (`p1 -> p0`) traversals of a single edge
/// longer than `dem.cell_size_m`, subdividing at DEM cell scale (`ceil(ds_horiz / cell_size_m)`)
/// in 8-wide relative-`f32` SIMD so intervening DEM ridges/troughs and cross-slopes are never
/// missed. Endpoints preserve supplied `p0[2]`/`p1[2]` while interior heights track DEM relief.
#[inline(always)]
fn eval_edge_dem_subdivided_both_dirs(
    p0: [f64; 3],
    p1: [f64; 3],
    speed_m_s: f32,
    dem: &DemGrid,
    robot: &RobotProfile,
) -> Result<(PolylineEval, PolylineEval), SegmentHazard> {
    let dx_tot = p1[0] - p0[0];
    let dy_tot = p1[1] - p0[1];
    let d_horiz = sqrt(dx_tot * dx_tot + dy_tot * dy_tot);
    if !d_horiz.is_finite() {
        return Err(SegmentHazard::SlopeExceeded {
            long_slope_pct: f32::INFINITY,
            max_long_slope_pct: robot.max_long_slope_pct,
            cross_slope_pct: 0.0,
            max_cross_slope_pct: robot.max_cross_slope_pct,
        });
    }
    if d_horiz <= 1e-12 {
        let f = evaluate_segment_energy(p0, p1, speed_m_s, 0.0, robot)?;
        let r = evaluate_segment_energy(p1, p0, speed_m_s, 0.0, robot)?;
        return Ok((
            PolylineEval {
                dist: f.distance_m,
                dur: f.duration_s,
                wh: f.energy_wh,
                max_long: fabs(f.long_slope_pct),
                max_cross: fabs(f.cross_slope_pct),
            },
            PolylineEval {
                dist: r.distance_m,
                dur: r.duration_s,
                wh: r.energy_wh,
                max_long: fabs(r.long_slope_pct),
                max_cross: fabs(r.cross_slope_pct),
            },
        ));
    }

    let n = (ceil(d_horiz / dem.cell_size_m.max(0.05)) as usize).clamp(1, MAX_SUBDIV_PER_EDGE);
    let ux = (dx_tot / d_horiz) as f32;
    let uy = (dy_tot / d_horiz) as f32;
    let ds_horiz = (d_horiz / (n as f64)) as f32;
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
    let dx_step = (dx_tot / (n as f64)) as f32;
    let dy_step = (dy_tot / (n as f64)) as f32;

    let c_rr = robot.rolling_coeff;
    let v = speed_m_s.max(1e-6);
    let inv_v = 1.0_f32 / v;
    let inv_drive = 1.0_f32 / robot.drive_efficiency;
    let regen = robot.regen_efficiency;
    let aux = robot.aux_power_w;
    let mg_v = robot.mass_kg * (GRAVITY_M_S2 as f32) * v;
    let inv_3600 = 1.0_f32 / 3600.0;
    let inv_v_3600 = inv_v * inv_3600;
    let max_long_lim = robot.max_long_slope_pct + 1e-5;
    let max_cross_lim = robot.max_cross_slope_pct + 1e-5;

    let oe = dem.origin_east_m;
    let on = dem.origin_north_m;
    let ax_rel = (p0[0] - oe) as f32;
    let ay_rel = (p0[1] - on) as f32;

    // Linear endpoint-offset adjustment so supplied `p0[2]`/`p1[2]` are preserved exactly while
    // interior DEM relief (`dem(x,y) - lerp(dem0, dem1, t)`) is captured faithfully.
    let (dem_z0, gx0, gy0) = dem.sample_elev_and_grad_f32(ax_rel, ay_rel);
    let (dem_z1, _, _) = dem.sample_elev_and_grad_f32((p1[0] - oe) as f32, (p1[1] - on) as f32);
    let off0 = p0[2] - (dem_z0 as f64);
    let off1 = p1[2] - (dem_z1 as f64);
    let doff_step = ((off1 - off0) / (n as f64)) as f32;
    let z_ref = p0[2];
    let ez_end = (p1[2] - z_ref) as f32;
    let dem_base_shift = (dem_z0 as f64 - z_ref + off0) as f32; // = 0.0

    let mut prev_z = 0.0_f32;
    let mut prev_gx = gx0;
    let mut prev_gy = gy0;

    let mut total_dist = 0.0_f64;
    let mut total_dur = 0.0_f64;
    let mut total_fwd_wh = 0.0_f64;
    let mut total_rev_wh = 0.0_f64;
    let mut max_long = 0.0_f32;
    let mut max_cross = 0.0_f32;

    let mut v_dist = [0.0_f32; 8];
    let mut v_fwd = [0.0_f32; 8];
    let mut v_rev = [0.0_f32; 8];
    let mut v_ml = [0.0_f32; 8];
    let mut v_mc = [0.0_f32; 8];

    let mut k = 1usize;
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
        let (gzs, gxs, gys) = dem.sample_elev_and_grad_x8_f32(xs, ys);
        let mut zs = [0.0_f32; 8];
        for lane in 0..8 {
            zs[lane] = (gzs[lane] - dem_z0) + dem_base_shift + (kf0 + lane as f32) * doff_step;
        }
        if k + 7 == n {
            zs[7] = ez_end;
        }
        let z_prevs = [prev_z, zs[0], zs[1], zs[2], zs[3], zs[4], zs[5], zs[6]];
        let gx_prevs = [
            prev_gx, gxs[0], gxs[1], gxs[2], gxs[3], gxs[4], gxs[5], gxs[6],
        ];
        let gy_prevs = [
            prev_gy, gys[0], gys[1], gys[2], gys[3], gys[4], gys[5], gys[6],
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
            let abs_l = fabs_f32(long_pct);
            let abs_c = fabs_f32(cross_pct);
            let ok = (abs_l <= max_long_lim) & (abs_c <= max_cross_lim);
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
            v_ml[lane] = v_ml[lane].max(abs_l);
            v_mc[lane] = v_mc[lane].max(abs_c);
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
        prev_gx = gxs[7];
        prev_gy = gys[7];
        k += 8;
    }

    let s_sum = ((v_dist[0] + v_dist[1]) + (v_dist[2] + v_dist[3]))
        + ((v_dist[4] + v_dist[5]) + (v_dist[6] + v_dist[7]));
    total_dist += s_sum as f64;
    total_dur += (s_sum as f64) / (v as f64);
    total_fwd_wh += (((v_fwd[0] + v_fwd[1]) + (v_fwd[2] + v_fwd[3]))
        + ((v_fwd[4] + v_fwd[5]) + (v_fwd[6] + v_fwd[7]))) as f64;
    total_rev_wh += (((v_rev[0] + v_rev[1]) + (v_rev[2] + v_rev[3]))
        + ((v_rev[4] + v_rev[5]) + (v_rev[6] + v_rev[7]))) as f64;
    max_long = max_long.max(
        v_ml[0]
            .max(v_ml[1])
            .max(v_ml[2].max(v_ml[3]))
            .max(v_ml[4].max(v_ml[5]).max(v_ml[6].max(v_ml[7]))),
    );
    max_cross = max_cross.max(
        v_mc[0]
            .max(v_mc[1])
            .max(v_mc[2].max(v_mc[3]))
            .max(v_mc[4].max(v_mc[5]).max(v_mc[6].max(v_mc[7]))),
    );

    while k <= n {
        let kf = k as f32;
        let x = ax_rel + kf * dx_step;
        let y = ay_rel + kf * dy_step;
        let (gz, gx_cur, gy_cur) = dem.sample_elev_and_grad_f32(x, y);
        let z = if k == n {
            ez_end
        } else {
            (gz - dem_z0) + dem_base_shift + kf * doff_step
        };
        let dz = z - prev_z;
        let long_pct = 100.0_f32 * dz * inv_ds_horiz;
        let gx = 0.5_f32 * (prev_gx + gx_cur);
        let gy = 0.5_f32 * (prev_gy + gy_cur);
        let cross_pct = 100.0_f32 * (gx * (-uy) + gy * ux);
        let abs_l = fabs_f32(long_pct);
        let abs_c = fabs_f32(cross_pct);
        if abs_l > max_long_lim || abs_c > max_cross_lim {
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
        let dur = (ds as f64) / (v as f64);
        let dur_h = dur / 3600.0;
        total_dist += ds as f64;
        total_dur += dur;
        total_fwd_wh += ((pd_fwd + aux).max(0.0) as f64) * dur_h;
        total_rev_wh += ((pd_rev + aux).max(0.0) as f64) * dur_h;
        if abs_l > max_long {
            max_long = abs_l;
        }
        if abs_c > max_cross {
            max_cross = abs_c;
        }
        prev_z = z;
        prev_gx = gx_cur;
        prev_gy = gy_cur;
        k += 1;
    }

    Ok((
        PolylineEval {
            dist: total_dist,
            dur: total_dur,
            wh: total_fwd_wh,
            max_long: max_long as f64,
            max_cross: max_cross as f64,
        },
        PolylineEval {
            dist: total_dist,
            dur: total_dur,
            wh: total_rev_wh,
            max_long: max_long as f64,
            max_cross: max_cross as f64,
        },
    ))
}

/// Evaluates BOTH Forward (`waypoints[0..n]`) and Reverse (`waypoints[n-1..=0]`) traversals of a
/// directed 3D polyline in a single 8/4-wide SoA pass. When a `DemGrid` is attached and any edge
/// exceeds `dem.cell_size_m`, edges are subdivided at DEM cell scale so intra-edge ridges/troughs
/// and cross-slopes cannot bypass safety gates.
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
        return Ok((zero, zero));
    }

    // When a DEM is present and any edge exceeds `cell_size_m`, subdivide long edges at DEM cell
    // scale so intervening ridges/troughs and cross-slopes are strictly gated.
    if let Some(grid) = dem {
        let cell_sq = grid.cell_size_m * grid.cell_size_m;
        let needs_subdiv = waypoints.windows(2).any(|w| {
            let dx = w[1][0] - w[0][0];
            let dy = w[1][1] - w[0][1];
            dx * dx + dy * dy > cell_sq * 1.0001
        });
        if needs_subdiv {
            let mut fwd = PolylineEval {
                dist: 0.0,
                dur: 0.0,
                wh: 0.0,
                max_long: 0.0,
                max_cross: 0.0,
            };
            let mut rev = fwd;
            for (idx, win) in waypoints.windows(2).enumerate() {
                let (fe, re) =
                    eval_edge_dem_subdivided_both_dirs(win[0], win[1], speed_m_s, grid, robot)
                        .map_err(|h| (idx, h))?;
                fwd.dist += fe.dist;
                fwd.dur += fe.dur;
                fwd.wh += fe.wh;
                fwd.max_long = fwd.max_long.max(fe.max_long);
                fwd.max_cross = fwd.max_cross.max(fe.max_cross);
                rev.dist += re.dist;
                rev.dur += re.dur;
                rev.wh += re.wh;
                rev.max_long = rev.max_long.max(re.max_long);
                rev.max_cross = rev.max_cross.max(re.max_cross);
            }
            return Ok((fwd, rev));
        }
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
