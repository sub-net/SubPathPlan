use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// Standard gravitational acceleration in `m/s^2`.
pub const GRAVITY_M_S2: f64 = 9.80665;

/// Physical, kinematic, and battery parameters of an autonomous field robot.
///
/// All units are strictly metric/SI (`kg`, `Wh`, `m`, `m/s`, `W`, `%`).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct RobotProfile {
    pub mass_kg: f32,
    pub battery_wh: f32,
    /// Minimum remaining battery State-of-Charge (`%`, in `[0.0, 99.0]`) guaranteed at all times.
    pub reserve_soc_pct: f32,
    /// Conservative multiplier (`>= 1.0`) applied to predicted sortie energy when checking capacity.
    pub safety_margin: f32,
    /// Nominal travel speed inside rows (`m/s`).
    pub nominal_speed_m_s: f32,
    /// Reduced travel speed during headland turns and dock transits (`m/s`).
    pub headland_speed_m_s: f32,
    /// Minimum turning radius (`m`). Set to `0.0` for zero-turn skid-steer platforms.
    pub min_turn_radius_m: f32,
    /// Constant auxiliary hotel load (compute, LiDAR, cameras, RTK, cooling) in Watts.
    pub aux_power_w: f32,
    /// Dimensionless rolling resistance coefficient `c_rr` (e.g., `0.08` for grass/soil).
    pub rolling_coeff: f32,
    /// Motor/drivetrain electrical-to-mechanical efficiency in `(0.0, 1.0]`.
    pub drive_efficiency: f32,
    /// Regenerative braking recovery fraction in `[0.0, drive_efficiency]`. `0.0` disables regen.
    pub regen_efficiency: f32,
    /// Maximum allowed absolute longitudinal grade (`%`, `100 * |dz / ds_horiz|`).
    pub max_long_slope_pct: f32,
    /// Maximum allowed absolute lateral cross-slope (`%`) perpendicular to heading.
    pub max_cross_slope_pct: f32,
}

impl Default for RobotProfile {
    fn default() -> Self {
        Self {
            mass_kg: 320.0,
            battery_wh: 1200.0,
            reserve_soc_pct: 20.0,
            safety_margin: 1.15,
            nominal_speed_m_s: 1.2,
            headland_speed_m_s: 0.6,
            min_turn_radius_m: 1.8,
            aux_power_w: 65.0,
            rolling_coeff: 0.08,
            drive_efficiency: 0.78,
            regen_efficiency: 0.0,
            max_long_slope_pct: 30.0,
            max_cross_slope_pct: 18.0,
        }
    }
}

impl RobotProfile {
    /// Usable predicted energy budget per sortie (`Wh`) after reserving `reserve_soc_pct`
    /// and dividing by `safety_margin`.
    #[must_use]
    pub fn usable_battery_wh(&self) -> f32 {
        let reserve_frac = (self.reserve_soc_pct as f64) / 100.0;
        let usable = (self.battery_wh as f64) * (1.0 - reserve_frac) / (self.safety_margin as f64);
        usable as f32
    }

    /// Validates all physical and numerical invariants of the robot profile.
    pub fn validate(&self) -> Result<(), PlanError> {
        let vals = [
            self.mass_kg,
            self.battery_wh,
            self.reserve_soc_pct,
            self.safety_margin,
            self.nominal_speed_m_s,
            self.headland_speed_m_s,
            self.min_turn_radius_m,
            self.aux_power_w,
            self.rolling_coeff,
            self.drive_efficiency,
            self.regen_efficiency,
            self.max_long_slope_pct,
            self.max_cross_slope_pct,
        ];
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(PlanError::InvalidInput(String::from(
                "robot profile contains non-finite value",
            )));
        }
        if self.mass_kg <= 0.0 {
            return Err(PlanError::InvalidInput(String::from(
                "mass_kg must be positive",
            )));
        }
        if self.battery_wh <= 0.0 {
            return Err(PlanError::InvalidInput(String::from(
                "battery_wh must be positive",
            )));
        }
        if !(0.0..100.0).contains(&self.reserve_soc_pct) {
            return Err(PlanError::InvalidInput(String::from(
                "reserve_soc_pct must be in [0.0, 100.0)",
            )));
        }
        if self.safety_margin < 1.0 {
            return Err(PlanError::InvalidInput(String::from(
                "safety_margin must be >= 1.0",
            )));
        }
        if self.nominal_speed_m_s <= 0.0 || self.headland_speed_m_s <= 0.0 {
            return Err(PlanError::InvalidInput(String::from(
                "travel speeds must be positive",
            )));
        }
        if self.min_turn_radius_m < 0.0 {
            return Err(PlanError::InvalidInput(String::from(
                "min_turn_radius_m must be non-negative",
            )));
        }
        if self.aux_power_w < 0.0 {
            return Err(PlanError::InvalidInput(String::from(
                "aux_power_w must be non-negative",
            )));
        }
        if self.rolling_coeff < 0.0 {
            return Err(PlanError::InvalidInput(String::from(
                "rolling_coeff must be non-negative",
            )));
        }
        if self.drive_efficiency <= 0.0 || self.drive_efficiency > 1.0 {
            return Err(PlanError::InvalidInput(String::from(
                "drive_efficiency must be in (0.0, 1.0]",
            )));
        }
        if self.regen_efficiency < 0.0 || self.regen_efficiency > self.drive_efficiency {
            return Err(PlanError::InvalidInput(String::from(
                "regen_efficiency must be in [0.0, drive_efficiency]",
            )));
        }
        if self.max_long_slope_pct <= 0.0 || self.max_cross_slope_pct <= 0.0 {
            return Err(PlanError::InvalidInput(String::from(
                "slope limits must be positive",
            )));
        }
        Ok(())
    }
}

/// Directed row polyline in local metric ENU coordinates `(x_east_m, y_north_m, z_up_m)`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RowPolyline {
    pub row_id: u32,
    pub waypoints: Vec<[f64; 3]>,
    pub width_m: f32,
    /// Number of required traversal passes (`1` or `2`).
    pub passes_required: u8,
}

/// Regular metric Digital Elevation Model (DEM) in local ENU coordinates.
///
/// Elevations are stored in row-major order `elevations_m[row * cols + col]`, where
/// `col` increases East (`+X`) and `row` increases North (`+Y`).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DemGrid {
    pub origin_east_m: f64,
    pub origin_north_m: f64,
    pub cell_size_m: f64,
    pub cols: usize,
    pub rows: usize,
    pub elevations_m: Vec<f32>,
}

/// Optional mid-row cross-aisle split point allowing long steep rows to be divided across sorties.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CrossAisle {
    pub row_id: u32,
    pub waypoint_index: usize,
}

/// High-level routing strategy used by [`plan_mission`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RoutingStrategy {
    /// Energy-weighted skip-row Boustrophedon seed + 2-Opt/Or-Opt/Direction-Flip + exact Prins Split DP.
    #[default]
    Optimized,
    /// Baseline sequential adjacent row traversal with fishtail turns and greedy sortie splitting.
    NaiveSequentialFishtail,
}

/// Solver configuration controlling headland turn penalties, boundary clearances, and search budget.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PlannerConfig {
    /// Extra turning scrub energy coefficient (`Wh / rad`).
    pub turn_scrub_wh_per_rad: f32,
    /// Slope amplification factor on headland turn scrub (`1 + turn_slope_factor * |slope_pct| / 100`).
    pub turn_slope_factor: f32,
    /// Cost multiplier for reverse segments in fishtail K-turns (`>= 1.0`).
    pub reverse_penalty_factor: f32,
    /// Minimum required clearance inside the headland boundary polygon (`m`).
    pub headland_clearance_m: f32,
    /// Sample spacing along generated headland arcs and transit paths (`m`).
    pub arc_sample_step_m: f32,
    /// Maximum angular step between sampled points on headland turn arcs (`rad`, `0 < x <= 1`).
    /// `0.0` selects the exact default (`0.30 rad`).
    pub turn_arc_max_step_rad: f32,
    /// Sample spacing along straight headland transit legs (`m`, `0 < x <= 50`).
    /// `0.0` selects the exact default (`16 * arc_sample_step_m`, clamped to `4..=12 m`).
    pub transit_sample_step_m: f32,
    /// Maximum iterations for local search refinement.
    pub max_local_search_iters: u32,
    /// Maximum number of seed row orders screened before the exact split (`0` = all).
    /// When set, the full skip-row, spatial, and reverse spatial orders are kept first.
    pub max_seed_orders: u32,
    /// Optional terrain DEM grid for elevation and cross-slope sampling.
    pub dem: Option<DemGrid>,
    /// When `true` and `dem` is `Some`, sample waypoint `z_up_m` from the DEM.
    pub sample_z_from_dem: bool,
    /// Optional cross-aisle waypoints where oversized rows may be split.
    pub cross_aisles: Vec<CrossAisle>,
    /// Routing strategy (`Optimized` or `NaiveSequentialFishtail`).
    pub strategy: RoutingStrategy,
}

impl Default for PlannerConfig {
    fn default() -> Self {
        Self {
            turn_scrub_wh_per_rad: 0.35,
            turn_slope_factor: 2.5,
            reverse_penalty_factor: 1.45,
            headland_clearance_m: 0.25,
            arc_sample_step_m: 0.5,
            turn_arc_max_step_rad: 0.0,
            transit_sample_step_m: 0.0,
            max_local_search_iters: 64,
            max_seed_orders: 0,
            dem: None,
            sample_z_from_dem: false,
            cross_aisles: Vec::new(),
            strategy: RoutingStrategy::Optimized,
        }
    }
}

impl PlannerConfig {
    /// Coarse-integration preset for interactive previews and rapid parameter sweeps.
    ///
    /// Uses `2.5 m` straight turn-leg sample spacing, `1.0 rad` maximum arc step, `50 m` transit
    /// sample spacing, the 5 highest-priority seed orders, and no local-search pass. Plans
    /// still pass [`crate::validate_mission`] (containment, curvature, tangent, State-of-Charge,
    /// and coverage invariants), but the coarser terrain integration can miss slope features
    /// shorter than the sample spacing. Use [`PlannerConfig::default`] for final mission plans.
    ///
    /// Only the integration and search knobs differ from [`PlannerConfig::default`]. To keep an
    /// existing `dem`, `cross_aisles`, and `strategy`, use [`PlannerConfig::with_fast_preview`].
    #[must_use]
    pub fn fast_preview() -> Self {
        Self::default().with_fast_preview()
    }

    /// Applies the [`PlannerConfig::fast_preview`] integration and search knobs to an existing
    /// configuration, keeping its `dem`, `cross_aisles`, `strategy`, and turn penalties.
    #[must_use]
    pub fn with_fast_preview(mut self) -> Self {
        self.arc_sample_step_m = 2.5;
        self.turn_arc_max_step_rad = 1.0;
        self.transit_sample_step_m = 50.0;
        self.max_local_search_iters = 0;
        self.max_seed_orders = 5;
        self
    }
}

/// Complete self-contained mission planning input payload (convenient for JSON/CLI/WASM).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MissionInput {
    pub rows: Vec<RowPolyline>,
    pub headland_boundary: Vec<[f64; 2]>,
    pub dock_xyz_m: [f64; 3],
    pub robot: RobotProfile,
    #[cfg_attr(feature = "serde", serde(default))]
    pub config: PlannerConfig,
}

/// Planar pose in local metric ENU coordinates (`heading_rad = atan2(dy, dx)`, `0` = East `+X`, CCW+).
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pose2D {
    pub x_m: f64,
    pub y_m: f64,
    pub heading_rad: f64,
}

/// Traversal direction along a [`RowPolyline`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RowDirection {
    /// Vertex `0 .. k-1`.
    Forward,
    /// Vertex `k-1 .. 0`.
    Reverse,
}

/// Kinematic family chosen for a headland turn maneuver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TurnKind {
    None,
    SkidSteer,
    DubinsLsl,
    DubinsRsr,
    DubinsLsr,
    DubinsRsl,
    OmegaBulb,
    FishtailKTurn,
}

/// Role of a planned trajectory segment within a sortie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SegmentKind {
    TransitFromDock,
    RowScan,
    HeadlandTurn,
    TransitToDock,
}

/// Single kinematic headland turn solution connecting an exit pose to an entry pose.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HeadlandTurn {
    pub kind: TurnKind,
    pub waypoints: Vec<[f64; 3]>,
    pub distance_m: f32,
    pub reverse_distance_m: f32,
    pub duration_s: f32,
    pub energy_wh: f32,
    pub total_turn_angle_rad: f32,
    pub max_curvature_inv_m: f32,
    pub max_long_slope_pct: f32,
    pub max_cross_slope_pct: f32,
    pub uses_reverse: bool,
}

/// Single segment within a [`SortiePlan`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PlannedSegment {
    pub kind: SegmentKind,
    pub row_id: Option<u32>,
    pub pass_index: Option<u8>,
    pub direction: Option<RowDirection>,
    pub turn_kind: TurnKind,
    pub waypoints: Vec<[f64; 3]>,
    pub distance_m: f32,
    pub duration_s: f32,
    pub energy_wh: f32,
    pub max_long_slope_pct: f32,
    pub max_cross_slope_pct: f32,
    pub max_curvature_inv_m: f32,
    pub start_soc_pct: f32,
    pub end_soc_pct: f32,
}

/// Single battery-bounded mission sortie starting and ending at the charging dock.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SortiePlan {
    pub sortie_index: u32,
    pub segments: Vec<PlannedSegment>,
    pub total_distance_m: f32,
    pub productive_distance_m: f32,
    pub headland_distance_m: f32,
    pub estimated_duration_s: f32,
    pub estimated_energy_wh: f32,
    pub min_soc_pct: f32,
    pub max_slope_pct: f32,
    pub max_cross_slope_pct: f32,
}

/// Complete multi-sortie field coverage plan.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MissionPlan {
    pub sorties: Vec<SortiePlan>,
    pub total_distance_m: f32,
    pub productive_distance_m: f32,
    pub headland_distance_m: f32,
    pub total_energy_wh: f32,
    pub total_duration_s: f32,
    pub field_efficiency_pct: f32,
    pub warnings: Vec<PlanWarning>,
}

/// Detailed terramechanics energy evaluation for a single directed polyline edge.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SegmentEnergy {
    pub distance_m: f64,
    pub horiz_distance_m: f64,
    pub delta_z_m: f64,
    pub long_slope_pct: f64,
    pub cross_slope_pct: f64,
    pub mech_power_w: f64,
    pub drive_power_w: f64,
    pub total_power_w: f64,
    pub duration_s: f64,
    pub energy_wh: f64,
}

/// Time-series energy and State-of-Charge sample along a [`MissionPlan`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EnergySample {
    pub sortie_index: u32,
    pub segment_index: usize,
    pub segment_kind: SegmentKind,
    pub cumulative_distance_m: f32,
    pub cumulative_time_s: f32,
    pub power_w: f32,
    pub segment_energy_wh: f32,
    pub cumulative_energy_wh: f32,
    pub soc_pct: f32,
    pub long_slope_pct: f32,
    pub cross_slope_pct: f32,
}

/// Hard physical safety hazard detected on a segment.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SegmentHazard {
    SlopeExceeded {
        long_slope_pct: f32,
        max_long_slope_pct: f32,
        cross_slope_pct: f32,
        max_cross_slope_pct: f32,
    },
}

/// Non-fatal operational warning attached to a [`MissionPlan`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PlanWarning {
    NearSlopeLimit {
        row_id: Option<u32>,
        slope_pct: f32,
        limit_pct: f32,
    },
    NearCrossSlopeLimit {
        row_id: Option<u32>,
        cross_slope_pct: f32,
        limit_pct: f32,
    },
    ReverseManeuverUsed {
        from_row_id: u32,
        to_row_id: u32,
    },
    RowSplitAtCrossAisle {
        row_id: u32,
        waypoint_index: usize,
    },
    /// Emitted when an input row endpoint or dock lies closer to the headland boundary than
    /// `PlannerConfig::headland_clearance_m`, clamping clearance locally to the endpoint inset.
    HeadlandClearanceClamped {
        requested_m: f32,
        effective_m: f32,
    },
}

/// Deterministic error returned when a mission cannot be safely planned.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PlanError {
    InvalidInput(String),
    EmptyField,
    DuplicateRowId {
        row_id: u32,
    },
    InvalidRowGeometry {
        row_id: u32,
        reason: String,
    },
    InvalidHeadlandBoundary(String),
    HazardDetected {
        row_id: Option<u32>,
        segment_index: usize,
        hazard: SegmentHazard,
    },
    InfeasibleHeadlandTurn {
        from_row_id: u32,
        to_row_id: u32,
        reason: String,
    },
    RowExceedsBattery {
        row_id: u32,
        required_wh: f32,
        usable_wh: f32,
    },
    DockTransitInfeasible {
        row_id: u32,
        reason: String,
    },
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::EmptyField => write!(f, "field contains no rows"),
            Self::DuplicateRowId { row_id } => write!(f, "duplicate row_id {row_id}"),
            Self::InvalidRowGeometry { row_id, reason } => {
                write!(f, "invalid geometry for row {row_id}: {reason}")
            }
            Self::InvalidHeadlandBoundary(msg) => {
                write!(f, "invalid headland boundary: {msg}")
            }
            Self::HazardDetected {
                row_id,
                segment_index,
                hazard,
            } => match hazard {
                SegmentHazard::SlopeExceeded {
                    long_slope_pct,
                    max_long_slope_pct,
                    cross_slope_pct,
                    max_cross_slope_pct,
                } => write!(
                    f,
                    "slope hazard on row {row_id:?} segment {segment_index}: long={long_slope_pct:.2}% (limit {max_long_slope_pct:.2}%), cross={cross_slope_pct:.2}% (limit {max_cross_slope_pct:.2}%)"
                ),
            },
            Self::InfeasibleHeadlandTurn {
                from_row_id,
                to_row_id,
                reason,
            } => write!(
                f,
                "infeasible headland turn from row {from_row_id} to row {to_row_id}: {reason}"
            ),
            Self::RowExceedsBattery {
                row_id,
                required_wh,
                usable_wh,
            } => write!(
                f,
                "row {row_id} requires {required_wh:.2} Wh, exceeding usable battery budget {usable_wh:.2} Wh"
            ),
            Self::DockTransitInfeasible { row_id, reason } => {
                write!(f, "dock transit infeasible for row {row_id}: {reason}")
            }
        }
    }
}

impl core::error::Error for PlanError {}

/// Single invariant violation reported by [`validate_mission`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ValidationViolation {
    pub code: String,
    pub sortie_index: Option<u32>,
    pub segment_index: Option<usize>,
    pub row_id: Option<u32>,
    pub message: String,
}

/// Structured output of [`validate_mission`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ValidationReport {
    pub is_valid: bool,
    pub violations: Vec<ValidationViolation>,
}
