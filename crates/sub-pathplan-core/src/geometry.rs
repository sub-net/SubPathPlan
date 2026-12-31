use alloc::string::String;
use alloc::vec::Vec;
use core::f64::consts::{FRAC_PI_2, PI, TAU};

use crate::math::{atan2, cos, fabs, sin, sqrt};
use crate::types::PlanError;

/// Cached fast-path representation for a validated headland polygon.
///
/// When the headland is an axis-aligned rectangle, containment with clearance reduces to
/// four floating-point comparisons per vertex; arbitrary simple polygons use the exact
/// general segment-distance check.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeadlandChecker<'a> {
    poly: &'a [[f64; 2]],
    axis_rect: Option<[f64; 4]>, // [min_x, max_x, min_y, max_y]
}

impl<'a> HeadlandChecker<'a> {
    pub(crate) fn new(poly: &'a [[f64; 2]]) -> Self {
        let ring = normalized_polygon_ring(poly);
        let axis_rect = detect_axis_aligned_rect(ring);
        Self { poly, axis_rect }
    }

    #[inline(always)]
    pub(crate) fn axis_rect(&self) -> Option<[f64; 4]> {
        self.axis_rect
    }

    #[inline]
    pub(crate) fn signed_distance(&self, p: [f64; 2]) -> f64 {
        if let Some([min_x, max_x, min_y, max_y]) = self.axis_rect {
            let dx_lo = p[0] - min_x;
            let dx_hi = max_x - p[0];
            let dy_lo = p[1] - min_y;
            let dy_hi = max_y - p[1];
            let d_in = dx_lo.min(dx_hi).min(dy_lo).min(dy_hi);
            if d_in >= 0.0 {
                return d_in;
            }
            let ox = if p[0] < min_x {
                min_x - p[0]
            } else if p[0] > max_x {
                p[0] - max_x
            } else {
                0.0
            };
            let oy = if p[1] < min_y {
                min_y - p[1]
            } else if p[1] > max_y {
                p[1] - max_y
            } else {
                0.0
            };
            return -sqrt(ox * ox + oy * oy);
        }
        signed_distance_to_polygon(p, self.poly)
    }

    #[inline(always)]
    pub(crate) fn polyline_inside(&self, waypoints: &[[f64; 3]], min_clearance: f64) -> bool {
        if waypoints.is_empty() {
            return false;
        }
        if let Some([min_x, max_x, min_y, max_y]) = self.axis_rect {
            let c = min_clearance - 1e-6;
            let x0 = min_x + c;
            let x1 = max_x - c;
            let y0 = min_y + c;
            let y1 = max_y - c;
            let chunks = waypoints.chunks_exact(4);
            let rem = chunks.remainder();
            for chunk in chunks {
                let mut ok = true;
                for p in chunk {
                    ok &= p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1;
                }
                if !ok {
                    return false;
                }
            }
            return rem
                .iter()
                .all(|p| p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1);
        }
        polyline_inside_polygon(waypoints, self.poly, min_clearance)
    }

    #[inline]
    pub(crate) fn corners_inside(&self, corners: &[[f64; 2]], min_clearance: f64) -> bool {
        if corners.is_empty() {
            return false;
        }
        if let Some([min_x, max_x, min_y, max_y]) = self.axis_rect {
            let c = min_clearance - 1e-6;
            let x0 = min_x + c;
            let x1 = max_x - c;
            let y0 = min_y + c;
            let y1 = max_y - c;
            return corners
                .iter()
                .all(|p| p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1);
        }
        if corners.len() == 1 {
            return signed_distance_to_polygon(corners[0], self.poly) >= min_clearance - 1e-6;
        }
        for win in corners.windows(2) {
            if !segment_inside_polygon(win[0], win[1], self.poly, min_clearance) {
                return false;
            }
        }
        true
    }

    /// Exact analytic containment test for a circular arc of center `(cx, cy)`, radius `r`,
    /// starting polar angle `phi0` (from center), and signed angular sweep `sweep` (`+` CCW, `-` CW)
    /// inside an axis-aligned rectangle `[x0, x1] x [y0, y1]` (already inset by clearance).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn arc_inside_rect(
        cx: f64,
        cy: f64,
        r: f64,
        phi0: f64,
        sweep: f64,
        x0: f64,
        x1: f64,
        y0: f64,
        y1: f64,
    ) -> bool {
        let sx = cx + r * cos(phi0);
        let sy = cy + r * sin(phi0);
        if sx < x0 || sx > x1 || sy < y0 || sy > y1 {
            return false;
        }
        let phi1 = phi0 + sweep;
        let ex = cx + r * cos(phi1);
        let ey = cy + r * sin(phi1);
        if ex < x0 || ex > x1 || ey < y0 || ey > y1 {
            return false;
        }
        if angle_in_arc(0.0, phi0, sweep) && cx + r > x1 {
            return false;
        }
        if angle_in_arc(FRAC_PI_2, phi0, sweep) && cy + r > y1 {
            return false;
        }
        if angle_in_arc(PI, phi0, sweep) && cx - r < x0 {
            return false;
        }
        if angle_in_arc(-FRAC_PI_2, phi0, sweep) && cy - r < y0 {
            return false;
        }
        true
    }

    /// Exact analytic containment test for a circular arc inside the headland polygon with
    /// minimum clearance `min_clearance`.
    pub(crate) fn arc_inside(
        &self,
        cx: f64,
        cy: f64,
        r: f64,
        phi0: f64,
        sweep: f64,
        min_clearance: f64,
    ) -> bool {
        if let Some([min_x, max_x, min_y, max_y]) = self.axis_rect {
            let c = min_clearance - 1e-6;
            return Self::arc_inside_rect(
                cx,
                cy,
                r,
                phi0,
                sweep,
                min_x + c,
                max_x - c,
                min_y + c,
                max_y - c,
            );
        }
        let c_lim = min_clearance - 1e-6;
        let p_start = [cx + r * cos(phi0), cy + r * sin(phi0)];
        let p_mid = [
            cx + r * cos(phi0 + 0.5 * sweep),
            cy + r * sin(phi0 + 0.5 * sweep),
        ];
        let p_end = [cx + r * cos(phi0 + sweep), cy + r * sin(phi0 + sweep)];
        if signed_distance_to_polygon(p_start, self.poly) < c_lim
            || signed_distance_to_polygon(p_mid, self.poly) < c_lim
            || signed_distance_to_polygon(p_end, self.poly) < c_lim
        {
            return false;
        }

        let ring = normalized_polygon_ring(self.poly);
        let m = ring.len();
        if m < 3 {
            return false;
        }
        let reach = r + min_clearance.max(0.0) - 1e-6;
        for i in 0..m {
            let a = ring[i];
            let b = ring[(i + 1) % m];
            let vx = b[0] - a[0];
            let vy = b[1] - a[1];
            let len2 = vx * vx + vy * vy;
            if len2 <= 1e-18 {
                continue;
            }
            let t_proj = (((cx - a[0]) * vx + (cy - a[1]) * vy) / len2).clamp(0.0, 1.0);
            let qx = a[0] + t_proj * vx;
            let qy = a[1] + t_proj * vy;
            let dx = qx - cx;
            let dy = qy - cy;
            let dq = sqrt(dx * dx + dy * dy);
            if dq >= reach {
                continue;
            }

            // 1. Check foot of perpendicular from center to edge (if within clearance of arc).
            if min_clearance > 1e-6 && dq > 1e-12 && fabs(dq - r) < c_lim {
                let ang_q = atan2(dy, dx);
                if angle_in_arc(ang_q, phi0, sweep) {
                    return false;
                }
            }
            // 2. Check edge vertices against the arc radial band.
            if min_clearance > 1e-6 {
                for v in [a, b] {
                    let dvx = v[0] - cx;
                    let dvy = v[1] - cy;
                    let dv = sqrt(dvx * dvx + dvy * dvy);
                    if dv > 1e-12 && fabs(dv - r) < c_lim {
                        let ang_v = atan2(dvy, dvx);
                        if angle_in_arc(ang_v, phi0, sweep) {
                            return false;
                        }
                    }
                }
            }
            // 3. Check exact circle-segment intersections.
            let fx = a[0] - cx;
            let fy = a[1] - cy;
            let b_coeff = 2.0 * (fx * vx + fy * vy);
            let c_coeff = fx * fx + fy * fy - r * r;
            let disc = b_coeff * b_coeff - 4.0 * len2 * c_coeff;
            if disc >= 0.0 {
                let sd = sqrt(disc);
                let inv_2a = 0.5 / len2;
                let t1 = (-b_coeff - sd) * inv_2a;
                let t2 = (-b_coeff + sd) * inv_2a;
                let mut hit_offsets = [f64::NAN; 2];
                let mut n_hits = 0usize;
                for t in [t1, t2] {
                    if (-1e-9..=1.0 + 1e-9).contains(&t) {
                        let tc = t.clamp(0.0, 1.0);
                        let px = a[0] + tc * vx;
                        let py = a[1] + tc * vy;
                        let ang = atan2(py - cy, px - cx);
                        if let Some(off) = arc_offset(ang, phi0, sweep) {
                            if min_clearance > 1e-6 {
                                return false;
                            }
                            hit_offsets[n_hits] = off;
                            n_hits += 1;
                        }
                    }
                }
                if n_hits > 0 {
                    // At zero clearance, verify arc stays inside on both sides of any boundary touch.
                    let abs_sweep = fabs(sweep);
                    let dir = if sweep >= 0.0 { 1.0 } else { -1.0 };
                    let mut pts = [0.0_f64; 4];
                    let mut n_pts = 0usize;
                    pts[n_pts] = 0.0;
                    n_pts += 1;
                    for &h in &hit_offsets[..n_hits] {
                        pts[n_pts] = h;
                        n_pts += 1;
                    }
                    pts[n_pts] = abs_sweep;
                    n_pts += 1;
                    pts[..n_pts].sort_by(|u, v| u.total_cmp(v));
                    for w in pts[..n_pts].windows(2) {
                        if w[1] - w[0] > 1e-9 {
                            let mid_phi = phi0 + dir * 0.5 * (w[0] + w[1]);
                            let mp = [cx + r * cos(mid_phi), cy + r * sin(mid_phi)];
                            if signed_distance_to_polygon(mp, self.poly) < -1e-6 {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        true
    }
}

/// Returns `Some(offset)` in `[0, |sweep|]` if polar angle `ang` lies inside the directed circular
/// arc starting at `phi0` with signed angular sweep `sweep`.
#[inline]
fn arc_offset(ang: f64, phi0: f64, sweep: f64) -> Option<f64> {
    let abs_s = fabs(sweep);
    if abs_s >= TAU - 1e-12 {
        return Some(wrap_angle_2pi(if sweep >= 0.0 {
            ang - phi0
        } else {
            phi0 - ang
        }));
    }
    let d = if sweep >= 0.0 {
        wrap_angle_2pi(ang - phi0)
    } else {
        wrap_angle_2pi(phi0 - ang)
    };
    if d <= abs_s + 1e-9 {
        Some(d.min(abs_s))
    } else {
        None
    }
}

#[inline]
fn angle_in_arc(ang: f64, phi0: f64, sweep: f64) -> bool {
    arc_offset(ang, phi0, sweep).is_some()
}

fn detect_axis_aligned_rect(ring: &[[f64; 2]]) -> Option<[f64; 4]> {
    if ring.len() != 4 {
        return None;
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &p in ring {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    for i in 0..4 {
        let a = ring[i];
        let b = ring[(i + 1) % 4];
        let dx = fabs(b[0] - a[0]);
        let dy = fabs(b[1] - a[1]);
        if !((dx <= 1e-9 && dy > 1e-6) || (dy <= 1e-9 && dx > 1e-6)) {
            return None;
        }
    }
    let area = fabs(polygon_signed_area(ring));
    let expected = (max_x - min_x) * (max_y - min_y);
    if fabs(area - expected) <= 1e-4 * expected.max(1.0) {
        Some([min_x, max_x, min_y, max_y])
    } else {
        None
    }
}

/// Wraps an angle in radians to `(-pi, pi]` in O(1) time (never loops on huge/non-finite inputs).
#[inline]
pub(crate) fn wrap_angle(a: f64) -> f64 {
    if a > -PI && a <= PI {
        return a;
    }
    if !a.is_finite() {
        return f64::NAN;
    }
    // Single-step exact fast path for `|a| <= 3*PI` (avoids `fmod` on normal turn angles).
    if a > PI && a <= 3.0 * PI {
        return a - TAU;
    }
    if a <= -PI && a > -3.0 * PI {
        return a + TAU;
    }
    let mut r = (a + PI) % TAU;
    if r <= 0.0 {
        r += TAU;
    }
    let out = r - PI;
    if out <= -PI {
        out + TAU
    } else if out > PI {
        out - TAU
    } else {
        out
    }
}

/// Wraps an angle in radians to `[0, 2*pi)` in O(1) time.
#[inline]
pub(crate) fn wrap_angle_2pi(a: f64) -> f64 {
    if !a.is_finite() {
        return f64::NAN;
    }
    // `a % TAU` is exact; for `|a| < 2*TAU` the single subtraction below is exact too
    // (Sterbenz lemma), so this skips the `fmod` call with bit-identical results.
    let mut r = if (TAU..2.0 * TAU).contains(&a) {
        a - TAU
    } else if a < -TAU && a > -2.0 * TAU {
        a + TAU
    } else if a > -TAU && a < TAU {
        a
    } else {
        a % TAU
    };
    if r < 0.0 {
        r += TAU;
    }
    if r >= TAU {
        r -= TAU;
    }
    r
}

/// Shortest signed angular difference `a - b` in `(-pi, pi]`.
#[inline]
pub(crate) fn angle_diff(a: f64, b: f64) -> f64 {
    wrap_angle(a - b)
}

/// Heading in radians from `p0` to `p1` in local ENU (`0` = East `+X`, `+pi/2` = North `+Y`, CCW+).
#[inline]
pub(crate) fn heading_2d(p0: [f64; 2], p1: [f64; 2]) -> f64 {
    let dy = p1[1] - p0[1];
    let dx = p1[0] - p0[0];
    // Axis-aligned fast path (rows, headland corridors). IEEE 754 `atan2` returns exactly these
    // correctly rounded constants for these inputs, so results stay bit-identical.
    if dy == 0.0 && dx > 0.0 {
        return dy;
    }
    if dx == 0.0 && dy != 0.0 {
        return if dy > 0.0 {
            core::f64::consts::FRAC_PI_2
        } else {
            -core::f64::consts::FRAC_PI_2
        };
    }
    atan2(dy, dx)
}

/// 2D Euclidean distance in meters.
#[inline]
pub(crate) fn dist_2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    sqrt(dx * dx + dy * dy)
}

/// Returns the effective vertex slice of a polygon (stripping a duplicate closing vertex if present).
pub(crate) fn normalized_polygon_ring(poly: &[[f64; 2]]) -> &[[f64; 2]] {
    if poly.len() >= 2 && dist_2d(poly[0], poly[poly.len() - 1]) <= 1e-9 {
        &poly[..poly.len() - 1]
    } else {
        poly
    }
}

/// Signed area of a simple 2D polygon (positive for CCW, negative for CW).
pub(crate) fn polygon_signed_area(poly: &[[f64; 2]]) -> f64 {
    let ring = normalized_polygon_ring(poly);
    if ring.len() < 3 {
        return 0.0;
    }
    let mut area2 = 0.0;
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * area2
}

/// Validates that a headland boundary polygon is finite and has non-degenerate area.
pub(crate) fn validate_headland_polygon(poly: &[[f64; 2]]) -> Result<(), PlanError> {
    if poly.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
        return Err(PlanError::InvalidHeadlandBoundary(String::from(
            "headland polygon contains non-finite coordinate",
        )));
    }
    let ring = normalized_polygon_ring(poly);
    if ring.len() < 3 {
        return Err(PlanError::InvalidHeadlandBoundary(String::from(
            "headland polygon requires at least 3 distinct vertices",
        )));
    }
    if fabs(polygon_signed_area(ring)) < 1e-3 {
        return Err(PlanError::InvalidHeadlandBoundary(String::from(
            "headland polygon area is degenerate",
        )));
    }
    Ok(())
}

/// Shortest Euclidean distance from point `p` to closed line segment `a -> b`.
pub(crate) fn point_to_segment_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len2 = abx * abx + aby * aby;
    if len2 <= 1e-18 {
        return dist_2d(p, a);
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len2).clamp(0.0, 1.0);
    let proj = [a[0] + t * abx, a[1] + t * aby];
    dist_2d(p, proj)
}

#[inline]
fn orient_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn on_segment_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> bool {
    let min_x = a[0].min(b[0]) - 1e-9;
    let max_x = a[0].max(b[0]) + 1e-9;
    let min_y = a[1].min(b[1]) - 1e-9;
    let max_y = a[1].max(b[1]) + 1e-9;
    p[0] >= min_x && p[0] <= max_x && p[1] >= min_y && p[1] <= max_y
}

/// Returns `true` if closed segments `a-b` and `c-d` intersect (including touching endpoints).
pub(crate) fn segments_intersect(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let o1 = orient_2d(a, b, c);
    let o2 = orient_2d(a, b, d);
    let o3 = orient_2d(c, d, a);
    let o4 = orient_2d(c, d, b);

    if (o1 > 0.0 && o2 < 0.0 || o1 < 0.0 && o2 > 0.0)
        && (o3 > 0.0 && o4 < 0.0 || o3 < 0.0 && o4 > 0.0)
    {
        return true;
    }
    if fabs(o1) <= 1e-12 && on_segment_2d(c, a, b) {
        return true;
    }
    if fabs(o2) <= 1e-12 && on_segment_2d(d, a, b) {
        return true;
    }
    if fabs(o3) <= 1e-12 && on_segment_2d(a, c, d) {
        return true;
    }
    if fabs(o4) <= 1e-12 && on_segment_2d(b, c, d) {
        return true;
    }
    false
}

/// Shortest Euclidean distance between two 2D closed line segments `a-b` and `c-d`.
pub(crate) fn segment_to_segment_dist(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> f64 {
    if segments_intersect(a, b, c, d) {
        return 0.0;
    }
    point_to_segment_dist(a, c, d)
        .min(point_to_segment_dist(b, c, d))
        .min(point_to_segment_dist(c, a, b))
        .min(point_to_segment_dist(d, a, b))
}

/// Returns `true` if `p` is inside or on the boundary of simple polygon `poly`.
pub(crate) fn point_in_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let ring = normalized_polygon_ring(poly);
    if ring.len() < 3 {
        return false;
    }
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        if point_to_segment_dist(p, a, b) <= 1e-9 {
            return true;
        }
    }
    let mut inside = false;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let pi = ring[i];
        let pj = ring[j];
        let intersects = ((pi[1] > p[1]) != (pj[1] > p[1]))
            && (p[0] < (pj[0] - pi[0]) * (p[1] - pi[1]) / (pj[1] - pi[1]) + pi[0]);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Signed distance from point `p` to polygon boundary (`> 0` inside, `0` on boundary, `< 0` outside).
pub(crate) fn signed_distance_to_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> f64 {
    let ring = normalized_polygon_ring(poly);
    if ring.len() < 3 {
        return -f64::INFINITY;
    }
    let mut min_dist = f64::INFINITY;
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        let d = point_to_segment_dist(p, a, b);
        if d < min_dist {
            min_dist = d;
        }
    }
    if point_in_polygon(p, ring) {
        min_dist
    } else {
        -min_dist
    }
}

/// Returns `true` if closed segment `a-b` stays completely inside `poly` with clearance `>= min_clearance`.
pub(crate) fn segment_inside_polygon(
    a: [f64; 2],
    b: [f64; 2],
    poly: &[[f64; 2]],
    min_clearance: f64,
) -> bool {
    let ring = normalized_polygon_ring(poly);
    if ring.len() < 3 {
        return false;
    }
    let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
    if !point_in_polygon(a, ring) || !point_in_polygon(b, ring) || !point_in_polygon(mid, ring) {
        return false;
    }
    let tol = 1e-6;
    if min_clearance <= 0.0 {
        // Exact non-convex containment: reject proper edge crossings AND check every sub-interval
        // between polygon vertices/touch-points that lie on `a-b` so concave notches cannot be
        // crossed through their vertices.
        let abx = b[0] - a[0];
        let aby = b[1] - a[1];
        let ab_len2 = abx * abx + aby * aby;
        if ab_len2 <= 1e-18 {
            return true;
        }
        let mut split_ts: Vec<f64> = Vec::new();
        for i in 0..ring.len() {
            let e0 = ring[i];
            let e1 = ring[(i + 1) % ring.len()];
            let o1 = orient_2d(a, b, e0);
            let o2 = orient_2d(a, b, e1);
            let o3 = orient_2d(e0, e1, a);
            let o4 = orient_2d(e0, e1, b);
            if (o1 > 1e-9 && o2 < -1e-9 || o1 < -1e-9 && o2 > 1e-9)
                && (o3 > 1e-9 && o4 < -1e-9 || o3 < -1e-9 && o4 > 1e-9)
            {
                return false;
            }
            // Record any polygon vertex lying on the interior of `a-b` (concave notch touch).
            if point_to_segment_dist(e0, a, b) <= 1e-7 {
                let t = ((e0[0] - a[0]) * abx + (e0[1] - a[1]) * aby) / ab_len2;
                if t > 1e-7 && t < 1.0 - 1e-7 {
                    split_ts.push(t);
                }
            }
        }
        if !split_ts.is_empty() {
            split_ts.sort_by(|x, y| x.total_cmp(y));
            let mut prev_t = 0.0_f64;
            for &t in &split_ts {
                if t - prev_t > 1e-7 {
                    let tm = 0.5 * (prev_t + t);
                    if !point_in_polygon([a[0] + tm * abx, a[1] + tm * aby], ring) {
                        return false;
                    }
                    prev_t = t;
                }
            }
            if 1.0 - prev_t > 1e-7 {
                let tm = 0.5 * (prev_t + 1.0);
                if !point_in_polygon([a[0] + tm * abx, a[1] + tm * aby], ring) {
                    return false;
                }
            }
        }
        return true;
    }
    let req = min_clearance - tol;
    for i in 0..ring.len() {
        let e0 = ring[i];
        let e1 = ring[(i + 1) % ring.len()];
        if segment_to_segment_dist(a, b, e0, e1) < req {
            return false;
        }
    }
    true
}

/// Checks that an entire 3D polyline stays inside `poly` with clearance `>= min_clearance`.
pub(crate) fn polyline_inside_polygon(
    waypoints: &[[f64; 3]],
    poly: &[[f64; 2]],
    min_clearance: f64,
) -> bool {
    if waypoints.is_empty() {
        return false;
    }
    if waypoints.len() == 1 {
        return signed_distance_to_polygon([waypoints[0][0], waypoints[0][1]], poly)
            >= min_clearance - 1e-6;
    }
    for win in waypoints.windows(2) {
        let a = [win[0][0], win[0][1]];
        let b = [win[1][0], win[1][1]];
        if !segment_inside_polygon(a, b, poly, min_clearance) {
            return false;
        }
    }
    true
}

/// Computes the maximum discrete circumcircle curvature (`1/m`) along a 3D polyline's XY projection.
///
/// Direction-reversal cusps (`dot(v1, v2) < 0` when `allow_cusps == true`) are skipped because the
/// vehicle comes to a complete stop before reversing gear.
pub(crate) fn max_polyline_curvature(waypoints: &[[f64; 3]], allow_cusps: bool) -> f64 {
    if waypoints.len() < 3 {
        return 0.0;
    }
    let mut max_k = 0.0;
    for i in 1..(waypoints.len() - 1) {
        let p0 = [waypoints[i - 1][0], waypoints[i - 1][1]];
        let p1 = [waypoints[i][0], waypoints[i][1]];
        let p2 = [waypoints[i + 1][0], waypoints[i + 1][1]];
        let v1 = [p1[0] - p0[0], p1[1] - p0[1]];
        let v2 = [p2[0] - p1[0], p2[1] - p1[1]];
        let l1 = sqrt(v1[0] * v1[0] + v1[1] * v1[1]);
        let l2 = sqrt(v2[0] * v2[0] + v2[1] * v2[1]);
        if l1 <= 1e-6 || l2 <= 1e-6 {
            continue;
        }
        let dot = v1[0] * v2[0] + v1[1] * v2[1];
        if allow_cusps && dot < 0.0 {
            continue;
        }
        let sum = [v1[0] + v2[0], v1[1] + v2[1]];
        let lsum = sqrt(sum[0] * sum[0] + sum[1] * sum[1]);
        if lsum <= 1e-9 {
            continue;
        }
        let cross = fabs(v1[0] * v2[1] - v1[1] * v2[0]);
        let k = (2.0 * cross) / (l1 * l2 * lsum);
        if k > max_k {
            max_k = k;
        }
    }
    max_k
}
