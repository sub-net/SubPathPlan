use alloc::string::String;
use core::f64::consts::{PI, TAU};
use libm::{atan2, fabs, hypot};

use crate::types::PlanError;

/// Wraps an angle in radians to `(-pi, pi]`.
#[inline]
pub(crate) fn wrap_angle(mut a: f64) -> f64 {
    while a <= -PI {
        a += TAU;
    }
    while a > PI {
        a -= TAU;
    }
    a
}

/// Wraps an angle in radians to `[0, 2*pi)`.
#[inline]
pub(crate) fn wrap_angle_2pi(a: f64) -> f64 {
    let mut r = a % TAU;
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
    atan2(p1[1] - p0[1], p1[0] - p0[0])
}

/// 2D Euclidean distance in meters.
#[inline]
pub(crate) fn dist_2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    hypot(b[0] - a[0], b[1] - a[1])
}

/// 3D Euclidean distance in meters.
#[inline]
pub(crate) fn dist_3d(a: [f64; 3], b: [f64; 3]) -> f64 {
    let horiz = hypot(b[0] - a[0], b[1] - a[1]);
    hypot(horiz, b[2] - a[2])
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
        // Still verify the segment does not exit and re-enter a non-convex polygon.
        for i in 0..ring.len() {
            let e0 = ring[i];
            let e1 = ring[(i + 1) % ring.len()];
            // Check proper crossing (interior of a-b crosses edge e0-e1).
            let o1 = orient_2d(a, b, e0);
            let o2 = orient_2d(a, b, e1);
            let o3 = orient_2d(e0, e1, a);
            let o4 = orient_2d(e0, e1, b);
            if (o1 > 1e-9 && o2 < -1e-9 || o1 < -1e-9 && o2 > 1e-9)
                && (o3 > 1e-9 && o4 < -1e-9 || o3 < -1e-9 && o4 > 1e-9)
            {
                return false;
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
        let l1 = hypot(v1[0], v1[1]);
        let l2 = hypot(v2[0], v2[1]);
        if l1 <= 1e-6 || l2 <= 1e-6 {
            continue;
        }
        let dot = v1[0] * v2[0] + v1[1] * v2[1];
        if allow_cusps && dot < 0.0 {
            continue;
        }
        let sum = [v1[0] + v2[0], v1[1] + v2[1]];
        let lsum = hypot(sum[0], sum[1]);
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
