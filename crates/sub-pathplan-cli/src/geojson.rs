//! RFC 7946 GeoJSON FeatureCollection export for SubPathPlan missions.

use serde_json::{json, Value};
use sub_pathplan_core::{MissionInput, MissionPlan, RowDirection, SegmentKind, TurnKind};

/// Converts a [`MissionPlan`] (with optional [`MissionInput`] context) into a GeoJSON `FeatureCollection`.
///
/// Emits:
/// - Dock `Point` feature (`feature_kind = "dock"`)
/// - Headland boundary `Polygon` feature when available (`feature_kind = "headland_boundary"`)
/// - Planned segment `LineString` features (`RowScan`, `HeadlandTurn`, `TransitFromDock`, `TransitToDock`)
///   with properties including `sortie_index`, `segment_kind`, `energy_wh`, `soc_pct`, and `slope_pct`.
pub fn build_geojson(plan: &MissionPlan, input: Option<&MissionInput>) -> Value {
    let mut features = Vec::new();

    // 1. Dock point (prefer MissionInput dock; fallback to first sortie origin waypoint).
    let dock_xyz = input.map(|inp| inp.dock_xyz_m).or_else(|| {
        plan.sorties
            .first()
            .and_then(|s| s.segments.first())
            .and_then(|seg| seg.waypoints.first().copied())
    });
    if let Some([x, y, z]) = dock_xyz {
        features.push(json!({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [x, y, z],
            },
            "properties": {
                "feature_kind": "dock",
                "sortie_index": Value::Null,
                "segment_kind": "Dock",
                "energy_wh": 0.0,
                "soc_pct": 100.0,
                "slope_pct": 0.0,
            }
        }));
    }

    // 2. Headland boundary polygon (closed RFC 7946 linear ring).
    if let Some(inp) = input {
        if inp.headland_boundary.len() >= 3 {
            let mut ring: Vec<[f64; 2]> = inp.headland_boundary.clone();
            if ring.first() != ring.last() {
                ring.push(ring[0]);
            }
            features.push(json!({
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [ring],
                },
                "properties": {
                    "feature_kind": "headland_boundary",
                    "sortie_index": Value::Null,
                    "segment_kind": "HeadlandBoundary",
                    "energy_wh": 0.0,
                    "soc_pct": Value::Null,
                    "slope_pct": 0.0,
                }
            }));
        }
    }

    // 3. Per-sortie planned segments (row scans, headland turn arcs, dock transits).
    for sortie in &plan.sorties {
        for (segment_index, seg) in sortie.segments.iter().enumerate() {
            if seg.waypoints.is_empty() {
                continue;
            }
            let mut coords = seg.waypoints.clone();
            if coords.len() == 1 {
                coords.push(coords[0]);
            }
            features.push(json!({
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": coords,
                },
                "properties": {
                    "feature_kind": "planned_segment",
                    "sortie_index": sortie.sortie_index,
                    "segment_index": segment_index,
                    "segment_kind": segment_kind_str(seg.kind),
                    "row_id": seg.row_id,
                    "pass_index": seg.pass_index,
                    "direction": seg.direction.map(row_direction_str),
                    "turn_kind": turn_kind_str(seg.turn_kind),
                    "distance_m": seg.distance_m,
                    "duration_s": seg.duration_s,
                    "energy_wh": seg.energy_wh,
                    "start_soc_pct": seg.start_soc_pct,
                    "soc_pct": seg.end_soc_pct,
                    "slope_pct": seg.max_long_slope_pct,
                    "cross_slope_pct": seg.max_cross_slope_pct,
                    "max_curvature_inv_m": seg.max_curvature_inv_m,
                }
            }));
        }
    }

    json!({
        "type": "FeatureCollection",
        "features": features,
    })
}

pub fn segment_kind_str(kind: SegmentKind) -> &'static str {
    match kind {
        SegmentKind::TransitFromDock => "TransitFromDock",
        SegmentKind::RowScan => "RowScan",
        SegmentKind::HeadlandTurn => "HeadlandTurn",
        SegmentKind::TransitToDock => "TransitToDock",
    }
}

fn row_direction_str(dir: RowDirection) -> &'static str {
    match dir {
        RowDirection::Forward => "Forward",
        RowDirection::Reverse => "Reverse",
    }
}

fn turn_kind_str(kind: TurnKind) -> &'static str {
    match kind {
        TurnKind::None => "None",
        TurnKind::SkidSteer => "SkidSteer",
        TurnKind::DubinsLsl => "DubinsLsl",
        TurnKind::DubinsRsr => "DubinsRsr",
        TurnKind::DubinsLsr => "DubinsLsr",
        TurnKind::DubinsRsl => "DubinsRsl",
        TurnKind::OmegaBulb => "OmegaBulb",
        TurnKind::FishtailKTurn => "FishtailKTurn",
    }
}
