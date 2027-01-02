//! Panic-safe C99 FFI bindings for `sub-pathplan-core`.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::mem::{align_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_pathplan_core::{
    plan_mission, MissionInput, MissionPlan, PlanError, PlannerConfig, RobotProfile,
    RoutingStrategy, RowPolyline,
};

/// Operation succeeded.
pub const SUB_PATHPLAN_OK: i32 = 0;
/// A required pointer argument was NULL.
pub const SUB_PATHPLAN_ERR_NULL_POINTER: i32 = -1;
/// An argument value (NaN/Inf, length, index, strategy, geometry, etc.) was invalid.
pub const SUB_PATHPLAN_ERR_INVALID_ARG: i32 = -2;
/// The field contained no rows to cover.
pub const SUB_PATHPLAN_ERR_EMPTY_FIELD: i32 = -3;
/// A segment exceeded longitudinal or lateral cross-slope safety limits.
pub const SUB_PATHPLAN_ERR_HAZARD: i32 = -4;
/// No feasible kinematic headland turn could be constructed.
pub const SUB_PATHPLAN_ERR_INFEASIBLE_TURN: i32 = -5;
/// A single row exceeded the usable battery budget.
pub const SUB_PATHPLAN_ERR_ROW_EXCEEDS_BATTERY: i32 = -6;
/// Transit between the charging dock and a row was infeasible.
pub const SUB_PATHPLAN_ERR_DOCK_TRANSIT: i32 = -7;
/// JSON input parsing or output serialization failed.
pub const SUB_PATHPLAN_ERR_JSON: i32 = -8;
/// An internal Rust panic was caught at the FFI boundary.
pub const SUB_PATHPLAN_ERR_PANIC: i32 = -9;

/// Optimized energy-weighted skip-row Boustrophedon + Prins Split strategy.
pub const SUB_PATHPLAN_STRATEGY_OPTIMIZED: u32 = 0;
/// Baseline sequential adjacent row fishtail strategy.
pub const SUB_PATHPLAN_STRATEGY_NAIVE_FISHTAIL: u32 = 1;
/// Optimized strategy using the fast-preview preset (`PlannerConfig::with_fast_preview`).
pub const SUB_PATHPLAN_STRATEGY_OPTIMIZED_FAST: u32 = 2;
/// Baseline sequential fishtail strategy using the fast-preview preset.
pub const SUB_PATHPLAN_STRATEGY_NAIVE_FISHTAIL_FAST: u32 = 3;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const EMPTY_CSTR: &[u8] = b"\0";
const PANIC_FALLBACK_CSTR: &[u8] = b"internal panic\0";
/// Maximum accepted JSON payload size in bytes (16 MiB), matching `sub-pathplan-wasm`.
const MAX_INPUT_JSON_BYTES: usize = 16 * 1024 * 1024;

enum ErrorSlot {
    None,
    Static(&'static [u8]),
    Owned(CString),
}

thread_local! {
    static LAST_ERROR: RefCell<ErrorSlot> = const { RefCell::new(ErrorSlot::None) };
    static LAST_CODE: RefCell<i32> = const { RefCell::new(SUB_PATHPLAN_OK) };
}

fn set_code(code: i32) {
    let _ = LAST_CODE.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = code;
        }
    });
}

fn clear_last_error() {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = ErrorSlot::None;
        }
    });
    set_code(SUB_PATHPLAN_OK);
}

fn set_static_error(code: i32, msg: &'static [u8]) {
    set_code(code);
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = ErrorSlot::Static(msg);
        }
    });
}

fn set_last_error(code: i32, msg: impl Into<String>) {
    set_code(code);
    let mut text = msg.into();
    if text.as_bytes().contains(&0) {
        text = text.replace('\0', " ");
    }
    let val = match CString::new(text) {
        Ok(cstr) => ErrorSlot::Owned(cstr),
        Err(_) => ErrorSlot::Static(b"SubPathPlan FFI error\0"),
    };
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = val;
        }
    });
}

fn record_panic(payload: Box<dyn std::any::Any + Send>) {
    set_static_error(SUB_PATHPLAN_ERR_PANIC, PANIC_FALLBACK_CSTR);
    let _ = catch_unwind(AssertUnwindSafe(move || {
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            format!("internal panic: {s}")
        } else if let Some(s) = payload.downcast_ref::<String>() {
            format!("internal panic: {s}")
        } else {
            "internal panic".to_string()
        };
        set_last_error(SUB_PATHPLAN_ERR_PANIC, msg);
        drop(payload);
    }));
}

fn map_plan_error(err: &PlanError) -> i32 {
    match err {
        PlanError::EmptyField => SUB_PATHPLAN_ERR_EMPTY_FIELD,
        PlanError::HazardDetected { .. } => SUB_PATHPLAN_ERR_HAZARD,
        PlanError::InfeasibleHeadlandTurn { .. } => SUB_PATHPLAN_ERR_INFEASIBLE_TURN,
        PlanError::RowExceedsBattery { .. } => SUB_PATHPLAN_ERR_ROW_EXCEEDS_BATTERY,
        PlanError::DockTransitInfeasible { .. } => SUB_PATHPLAN_ERR_DOCK_TRANSIT,
        PlanError::InvalidInput(_)
        | PlanError::DuplicateRowId { .. }
        | PlanError::InvalidRowGeometry { .. }
        | PlanError::InvalidHeadlandBoundary(_) => SUB_PATHPLAN_ERR_INVALID_ARG,
    }
}

fn ranges_overlap(a_start: usize, a_len: usize, b_start: usize, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_end = a_start.saturating_add(a_len);
    let b_end = b_start.saturating_add(b_len);
    a_start < b_end && b_start < a_end
}

fn check_aligned<T>(ptr: *const T, label: &'static str) -> Result<(), (i32, String)> {
    let align = align_of::<T>();
    if (ptr as usize) & (align - 1) != 0 {
        return Err((
            SUB_PATHPLAN_ERR_INVALID_ARG,
            format!("misaligned pointer for {label} (requires {align}-byte alignment)"),
        ));
    }
    Ok(())
}

unsafe fn checked_slice<'a, T>(
    ptr: *const T,
    len: usize,
    label: &'static str,
) -> Result<&'a [T], (i32, String)> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err((
            SUB_PATHPLAN_ERR_NULL_POINTER,
            format!("null pointer for {label} with non-zero length {len}"),
        ));
    }
    check_aligned(ptr, label)?;
    let byte_len = len.checked_mul(size_of::<T>()).ok_or_else(|| {
        (
            SUB_PATHPLAN_ERR_INVALID_ARG,
            format!("{label} byte length overflow"),
        )
    })?;
    if byte_len > isize::MAX as usize {
        return Err((
            SUB_PATHPLAN_ERR_INVALID_ARG,
            format!("{label} length exceeds addressable range"),
        ));
    }
    if (ptr as usize).checked_add(byte_len).is_none() {
        return Err((
            SUB_PATHPLAN_ERR_INVALID_ARG,
            format!("{label} range overflows address space"),
        ));
    }
    // SAFETY: Caller guarantees `ptr` is readable for `len` initialized elements; alignment and bounds checked above.
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

/// Opaque mission plan handle exposed to C callers.
pub struct SubMissionPlan {
    inner: MissionPlan,
}

/// Local metric ENU 2D point matching `SubPoint2D` in `sub_pathplan.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubPoint2D {
    pub x_m: f64,
    pub y_m: f64,
}

/// Local metric ENU 3D point matching `SubPoint3D` in `sub_pathplan.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubPoint3D {
    pub x_m: f64,
    pub y_m: f64,
    pub z_m: f64,
}

/// Robot profile matching `SubRobotProfile` in `sub_pathplan.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubRobotProfile {
    pub mass_kg: f32,
    pub battery_wh: f32,
    pub reserve_soc_pct: f32,
    pub safety_margin: f32,
    pub nominal_speed_m_s: f32,
    pub headland_speed_m_s: f32,
    pub min_turn_radius_m: f32,
    pub aux_power_w: f32,
    pub rolling_coeff: f32,
    pub drive_efficiency: f32,
    pub regen_efficiency: f32,
    pub max_long_slope_pct: f32,
    pub max_cross_slope_pct: f32,
}

impl From<RobotProfile> for SubRobotProfile {
    fn from(p: RobotProfile) -> Self {
        Self {
            mass_kg: p.mass_kg,
            battery_wh: p.battery_wh,
            reserve_soc_pct: p.reserve_soc_pct,
            safety_margin: p.safety_margin,
            nominal_speed_m_s: p.nominal_speed_m_s,
            headland_speed_m_s: p.headland_speed_m_s,
            min_turn_radius_m: p.min_turn_radius_m,
            aux_power_w: p.aux_power_w,
            rolling_coeff: p.rolling_coeff,
            drive_efficiency: p.drive_efficiency,
            regen_efficiency: p.regen_efficiency,
            max_long_slope_pct: p.max_long_slope_pct,
            max_cross_slope_pct: p.max_cross_slope_pct,
        }
    }
}

impl TryFrom<&SubRobotProfile> for RobotProfile {
    type Error = (i32, String);

    fn try_from(c: &SubRobotProfile) -> Result<Self, Self::Error> {
        let profile = Self {
            mass_kg: c.mass_kg,
            battery_wh: c.battery_wh,
            reserve_soc_pct: c.reserve_soc_pct,
            safety_margin: c.safety_margin,
            nominal_speed_m_s: c.nominal_speed_m_s,
            headland_speed_m_s: c.headland_speed_m_s,
            min_turn_radius_m: c.min_turn_radius_m,
            aux_power_w: c.aux_power_w,
            rolling_coeff: c.rolling_coeff,
            drive_efficiency: c.drive_efficiency,
            regen_efficiency: c.regen_efficiency,
            max_long_slope_pct: c.max_long_slope_pct,
            max_cross_slope_pct: c.max_cross_slope_pct,
        };
        profile
            .validate()
            .map_err(|e| (map_plan_error(&e), e.to_string()))?;
        Ok(profile)
    }
}

/// Directed row polyline matching `SubRowPolyline` in `sub_pathplan.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SubRowPolyline {
    pub waypoints: *const SubPoint3D,
    pub waypoint_count: usize,
    pub row_id: u32,
    pub width_m: f32,
    pub passes_required: u8,
    pub _reserved: [u8; 3],
}

/// Planner configuration matching the 32-byte `SubPlannerConfig` in `sub_pathplan.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubPlannerConfig {
    pub turn_scrub_wh_per_rad: f32,
    pub turn_slope_factor: f32,
    pub reverse_penalty_factor: f32,
    pub headland_clearance_m: f32,
    pub arc_sample_step_m: f32,
    pub max_local_search_iters: u32,
    pub strategy: u32,
    pub _reserved: u32,
}

const _: () = assert!(size_of::<SubPlannerConfig>() == 32);

impl From<&PlannerConfig> for SubPlannerConfig {
    fn from(cfg: &PlannerConfig) -> Self {
        let strategy = match cfg.strategy {
            RoutingStrategy::Optimized => SUB_PATHPLAN_STRATEGY_OPTIMIZED,
            RoutingStrategy::NaiveSequentialFishtail => SUB_PATHPLAN_STRATEGY_NAIVE_FISHTAIL,
        };
        Self {
            turn_scrub_wh_per_rad: cfg.turn_scrub_wh_per_rad,
            turn_slope_factor: cfg.turn_slope_factor,
            reverse_penalty_factor: cfg.reverse_penalty_factor,
            headland_clearance_m: cfg.headland_clearance_m,
            arc_sample_step_m: cfg.arc_sample_step_m,
            max_local_search_iters: cfg.max_local_search_iters,
            strategy,
            _reserved: 0,
        }
    }
}

impl TryFrom<&SubPlannerConfig> for PlannerConfig {
    type Error = (i32, String);

    fn try_from(c: &SubPlannerConfig) -> Result<Self, Self::Error> {
        let vals = [
            c.turn_scrub_wh_per_rad,
            c.turn_slope_factor,
            c.reverse_penalty_factor,
            c.headland_clearance_m,
            c.arc_sample_step_m,
        ];
        if vals.iter().any(|v| !v.is_finite()) {
            return Err((
                SUB_PATHPLAN_ERR_INVALID_ARG,
                "planner config contains non-finite value".to_string(),
            ));
        }
        if c.turn_scrub_wh_per_rad < 0.0
            || c.turn_slope_factor < 0.0
            || c.reverse_penalty_factor < 1.0
            || c.headland_clearance_m < 0.0
            || !(0.05..=20.0).contains(&c.arc_sample_step_m)
        {
            return Err((
                SUB_PATHPLAN_ERR_INVALID_ARG,
                "planner config parameter out of valid range".to_string(),
            ));
        }
        let (strategy, fast_preview) = match c.strategy {
            SUB_PATHPLAN_STRATEGY_OPTIMIZED => (RoutingStrategy::Optimized, false),
            SUB_PATHPLAN_STRATEGY_NAIVE_FISHTAIL => {
                (RoutingStrategy::NaiveSequentialFishtail, false)
            }
            SUB_PATHPLAN_STRATEGY_OPTIMIZED_FAST => (RoutingStrategy::Optimized, true),
            SUB_PATHPLAN_STRATEGY_NAIVE_FISHTAIL_FAST => {
                (RoutingStrategy::NaiveSequentialFishtail, true)
            }
            other => {
                return Err((
                    SUB_PATHPLAN_ERR_INVALID_ARG,
                    format!("unknown routing strategy code {other}"),
                ));
            }
        };
        let cfg = Self {
            turn_scrub_wh_per_rad: c.turn_scrub_wh_per_rad,
            turn_slope_factor: c.turn_slope_factor,
            reverse_penalty_factor: c.reverse_penalty_factor,
            headland_clearance_m: c.headland_clearance_m,
            arc_sample_step_m: c.arc_sample_step_m,
            max_local_search_iters: c.max_local_search_iters,
            strategy,
            ..Self::default()
        };
        Ok(if fast_preview {
            cfg.with_fast_preview()
        } else {
            cfg
        })
    }
}

/// Mission summary matching `SubMissionSummary` in `sub_pathplan.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubMissionSummary {
    pub sortie_count: u32,
    pub warning_count: u32,
    pub total_distance_m: f32,
    pub productive_distance_m: f32,
    pub headland_distance_m: f32,
    pub total_energy_wh: f32,
    pub total_duration_s: f32,
    pub field_efficiency_pct: f32,
    pub min_soc_pct: f32,
    pub max_slope_pct: f32,
    pub max_cross_slope_pct: f32,
}

/// Per-sortie summary matching `SubSortieSummary` in `sub_pathplan.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubSortieSummary {
    pub sortie_index: u32,
    pub segment_count: u32,
    pub total_distance_m: f32,
    pub productive_distance_m: f32,
    pub headland_distance_m: f32,
    pub estimated_duration_s: f32,
    pub estimated_energy_wh: f32,
    pub min_soc_pct: f32,
    pub max_slope_pct: f32,
    pub max_cross_slope_pct: f32,
}

fn write_json_out(json: String, out_json: *mut *mut c_char, out_len: *mut usize) -> i32 {
    let byte_len = json.len();
    let cstr = match CString::new(json) {
        Ok(c) => c,
        Err(_) => {
            set_last_error(
                SUB_PATHPLAN_ERR_JSON,
                "serialized JSON contained interior NUL byte",
            );
            return SUB_PATHPLAN_ERR_JSON;
        }
    };
    let raw = cstr.into_raw();
    // SAFETY: Caller pointers were validated as non-null and non-overlapping.
    unsafe {
        out_json.write(raw);
        if !out_len.is_null() {
            out_len.write(byte_len);
        }
    }
    SUB_PATHPLAN_OK
}

/// Return the static NUL-terminated library version string (e.g. `"0.1.0"`).
#[no_mangle]
pub extern "C" fn sub_pathplan_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Return the thread-local NUL-terminated error message from the last failed call,
/// or `""` if the last fallible call succeeded.
#[no_mangle]
pub extern "C" fn sub_pathplan_last_error() -> *const c_char {
    let res = catch_unwind(|| {
        LAST_ERROR
            .try_with(|slot| match slot.try_borrow() {
                Ok(guard) => match &*guard {
                    ErrorSlot::None => EMPTY_CSTR.as_ptr().cast::<c_char>(),
                    ErrorSlot::Static(bytes) => bytes.as_ptr().cast::<c_char>(),
                    ErrorSlot::Owned(cstr) => cstr.as_ptr(),
                },
                Err(_) => EMPTY_CSTR.as_ptr().cast::<c_char>(),
            })
            .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
    });
    match res {
        Ok(ptr) => ptr,
        Err(payload) => {
            record_panic(payload);
            PANIC_FALLBACK_CSTR.as_ptr().cast::<c_char>()
        }
    }
}

/// Return the thread-local status code from the last fallible call.
#[no_mangle]
pub extern "C" fn sub_pathplan_last_error_code() -> i32 {
    LAST_CODE
        .try_with(|slot| {
            slot.try_borrow()
                .map(|g| *g)
                .unwrap_or(SUB_PATHPLAN_ERR_PANIC)
        })
        .unwrap_or(SUB_PATHPLAN_ERR_PANIC)
}

/// Populate `*out_profile` with the default robot profile.
///
/// # Safety
/// If `out_profile` is non-null, it must be aligned and writable for `SubRobotProfile`.
#[no_mangle]
pub unsafe extern "C" fn sub_pathplan_robot_profile_default(
    out_profile: *mut SubRobotProfile,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if out_profile.is_null() {
            set_last_error(
                SUB_PATHPLAN_ERR_NULL_POINTER,
                "null out_profile pointer passed to sub_pathplan_robot_profile_default",
            );
            return SUB_PATHPLAN_ERR_NULL_POINTER;
        }
        if let Err((code, msg)) = check_aligned(out_profile, "out_profile") {
            set_last_error(code, msg);
            return code;
        }
        // SAFETY: `out_profile` is non-null, aligned, and writable.
        unsafe {
            out_profile.write(SubRobotProfile::from(RobotProfile::default()));
        }
        SUB_PATHPLAN_OK
    }));
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_PATHPLAN_ERR_PANIC
        }
    }
}

/// Populate `*out_config` with the default planner configuration.
///
/// # Safety
/// If `out_config` is non-null, it must be aligned and writable for `SubPlannerConfig`.
#[no_mangle]
pub unsafe extern "C" fn sub_pathplan_config_default(out_config: *mut SubPlannerConfig) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if out_config.is_null() {
            set_last_error(
                SUB_PATHPLAN_ERR_NULL_POINTER,
                "null out_config pointer passed to sub_pathplan_config_default",
            );
            return SUB_PATHPLAN_ERR_NULL_POINTER;
        }
        if let Err((code, msg)) = check_aligned(out_config, "out_config") {
            set_last_error(code, msg);
            return code;
        }
        let defaults = PlannerConfig::default();
        // SAFETY: `out_config` is non-null, aligned, and writable.
        unsafe {
            out_config.write(SubPlannerConfig::from(&defaults));
        }
        SUB_PATHPLAN_OK
    }));
    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_PATHPLAN_ERR_PANIC
        }
    }
}

/// Plan a battery-bounded multi-sortie field coverage mission.
///
/// # Safety
/// - `rows`, `headland_boundary`, `dock_xyz_m`, `robot`, `config` (when non-null), and `out_plan`
///   must satisfy the preconditions documented in `include/sub_pathplan.h`.
#[no_mangle]
pub unsafe extern "C" fn sub_pathplan_plan(
    rows: *const SubRowPolyline,
    row_count: usize,
    headland_boundary: *const SubPoint2D,
    headland_count: usize,
    dock_xyz_m: *const SubPoint3D,
    robot: *const SubRobotProfile,
    config: *const SubPlannerConfig,
    out_plan: *mut *mut SubMissionPlan,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if out_plan.is_null() {
            set_last_error(
                SUB_PATHPLAN_ERR_NULL_POINTER,
                "null out_plan pointer passed to sub_pathplan_plan",
            );
            return SUB_PATHPLAN_ERR_NULL_POINTER;
        }
        if let Err((code, msg)) = check_aligned(out_plan, "out_plan") {
            set_last_error(code, msg);
            return code;
        }
        if dock_xyz_m.is_null() || robot.is_null() {
            set_last_error(
                SUB_PATHPLAN_ERR_NULL_POINTER,
                "null dock_xyz_m or robot pointer passed to sub_pathplan_plan",
            );
            return SUB_PATHPLAN_ERR_NULL_POINTER;
        }
        if let Err((code, msg)) = check_aligned(dock_xyz_m, "dock_xyz_m")
            .and_then(|()| check_aligned(robot, "robot"))
            .and_then(|()| {
                if config.is_null() {
                    Ok(())
                } else {
                    check_aligned(config, "config")
                }
            })
        {
            set_last_error(code, msg);
            return code;
        }
        let raw_rows = match unsafe { checked_slice(rows, row_count, "rows") } {
            Ok(s) => s,
            Err((code, msg)) => {
                set_last_error(code, msg);
                return code;
            }
        };
        let raw_headland =
            match unsafe { checked_slice(headland_boundary, headland_count, "headland_boundary") } {
                Ok(s) => s,
                Err((code, msg)) => {
                    set_last_error(code, msg);
                    return code;
                }
            };
        let out_addr = out_plan as usize;
        let out_size = size_of::<*mut SubMissionPlan>();
        if ranges_overlap(out_addr, out_size, dock_xyz_m as usize, size_of::<SubPoint3D>())
            || ranges_overlap(out_addr, out_size, robot as usize, size_of::<SubRobotProfile>())
            || (!config.is_null()
                && ranges_overlap(
                    out_addr,
                    out_size,
                    config as usize,
                    size_of::<SubPlannerConfig>(),
                ))
            || ranges_overlap(
                out_addr,
                out_size,
                raw_rows.as_ptr() as usize,
                std::mem::size_of_val(raw_rows),
            )
            || ranges_overlap(
                out_addr,
                out_size,
                raw_headland.as_ptr() as usize,
                std::mem::size_of_val(raw_headland),
            )
        {
            set_last_error(
                SUB_PATHPLAN_ERR_INVALID_ARG,
                "out_plan overlaps input buffer",
            );
            return SUB_PATHPLAN_ERR_INVALID_ARG;
        }
        for row in raw_rows {
            let wps = match unsafe {
                checked_slice(row.waypoints, row.waypoint_count, "row.waypoints")
            } {
                Ok(s) => s,
                Err((code, msg)) => {
                    set_last_error(code, msg);
                    return code;
                }
            };
            if ranges_overlap(
                out_addr,
                out_size,
                wps.as_ptr() as usize,
                std::mem::size_of_val(wps),
            ) {
                set_last_error(
                    SUB_PATHPLAN_ERR_INVALID_ARG,
                    "out_plan overlaps row.waypoints buffer",
                );
                return SUB_PATHPLAN_ERR_INVALID_ARG;
            }
        }
        // SAFETY: `out_plan` is non-null, aligned, disjoint from all inputs, and writable.
        unsafe {
            out_plan.write(ptr::null_mut());
        }

        // SAFETY: Checked for null and alignment above; caller guarantees readability for this call.
        let dock_c = unsafe { &*dock_xyz_m };
        if !dock_c.x_m.is_finite() || !dock_c.y_m.is_finite() || !dock_c.z_m.is_finite() {
            set_last_error(
                SUB_PATHPLAN_ERR_INVALID_ARG,
                "dock_xyz_m contains non-finite coordinate",
            );
            return SUB_PATHPLAN_ERR_INVALID_ARG;
        }
        let dock = [dock_c.x_m, dock_c.y_m, dock_c.z_m];

        // SAFETY: Checked for null and alignment above.
        let robot_core = match RobotProfile::try_from(unsafe { &*robot }) {
            Ok(p) => p,
            Err((code, msg)) => {
                set_last_error(code, msg);
                return code;
            }
        };

        let cfg_core = if config.is_null() {
            PlannerConfig::default()
        } else {
            // SAFETY: Non-null `config` is readable for this call.
            match PlannerConfig::try_from(unsafe { &*config }) {
                Ok(c) => c,
                Err((code, msg)) => {
                    set_last_error(code, msg);
                    return code;
                }
            }
        };

        let mut core_headland = Vec::with_capacity(raw_headland.len());
        for (idx, pt) in raw_headland.iter().enumerate() {
            if !pt.x_m.is_finite() || !pt.y_m.is_finite() {
                set_last_error(
                    SUB_PATHPLAN_ERR_INVALID_ARG,
                    format!("headland vertex {idx} contains non-finite coordinate"),
                );
                return SUB_PATHPLAN_ERR_INVALID_ARG;
            }
            core_headland.push([pt.x_m, pt.y_m]);
        }

        let mut core_rows = Vec::with_capacity(raw_rows.len());
        for (r_idx, row) in raw_rows.iter().enumerate() {
            if !row.width_m.is_finite() || row.width_m <= 0.0 {
                set_last_error(
                    SUB_PATHPLAN_ERR_INVALID_ARG,
                    format!("row {} (index {r_idx}) has invalid width_m", row.row_id),
                );
                return SUB_PATHPLAN_ERR_INVALID_ARG;
            }
            let wps = match unsafe {
                checked_slice(row.waypoints, row.waypoint_count, "row.waypoints")
            } {
                Ok(s) => s,
                Err((code, msg)) => {
                    set_last_error(code, msg);
                    return code;
                }
            };
            let mut core_wps = Vec::with_capacity(wps.len());
            for (w_idx, pt) in wps.iter().enumerate() {
                if !pt.x_m.is_finite() || !pt.y_m.is_finite() || !pt.z_m.is_finite() {
                    set_last_error(
                        SUB_PATHPLAN_ERR_INVALID_ARG,
                        format!(
                            "row {} waypoint {w_idx} contains non-finite coordinate",
                            row.row_id
                        ),
                    );
                    return SUB_PATHPLAN_ERR_INVALID_ARG;
                }
                core_wps.push([pt.x_m, pt.y_m, pt.z_m]);
            }
            core_rows.push(RowPolyline {
                row_id: row.row_id,
                waypoints: core_wps,
                width_m: row.width_m,
                passes_required: row.passes_required,
            });
        }

        match plan_mission(&core_rows, &core_headland, dock, &robot_core, &cfg_core) {
            Ok(plan) => {
                let handle = Box::into_raw(Box::new(SubMissionPlan { inner: plan }));
                // SAFETY: `out_plan` was validated as non-null and writable above.
                unsafe {
                    out_plan.write(handle);
                }
                SUB_PATHPLAN_OK
            }
            Err(err) => {
                let code = map_plan_error(&err);
                set_last_error(code, err.to_string());
                code
            }
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_PATHPLAN_ERR_PANIC
        }
    }
}

/// Populate mission-level summary metrics into `*out_summary`.
///
/// # Safety
/// `plan` must be a valid live handle returned by `sub_pathplan_plan` (or NULL).
/// `out_summary` must be aligned and writable for `SubMissionSummary` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn sub_pathplan_plan_summary(
    plan: *const SubMissionPlan,
    out_summary: *mut SubMissionSummary,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if plan.is_null() || out_summary.is_null() {
            set_last_error(
                SUB_PATHPLAN_ERR_NULL_POINTER,
                "null pointer passed to sub_pathplan_plan_summary",
            );
            return SUB_PATHPLAN_ERR_NULL_POINTER;
        }
        if let Err((code, msg)) =
            check_aligned(plan, "plan").and_then(|()| check_aligned(out_summary, "out_summary"))
        {
            set_last_error(code, msg);
            return code;
        }
        // SAFETY: Checked for null above.
        let inner = &(unsafe { &*plan }).inner;
        let min_soc_pct = if inner.sorties.is_empty() {
            100.0
        } else {
            inner
                .sorties
                .iter()
                .map(|s| s.min_soc_pct)
                .fold(f32::INFINITY, f32::min)
        };
        let max_slope_pct = inner
            .sorties
            .iter()
            .map(|s| s.max_slope_pct)
            .fold(0.0_f32, f32::max);
        let max_cross_slope_pct = inner
            .sorties
            .iter()
            .map(|s| s.max_cross_slope_pct)
            .fold(0.0_f32, f32::max);

        let summary = SubMissionSummary {
            sortie_count: inner.sorties.len() as u32,
            warning_count: inner.warnings.len() as u32,
            total_distance_m: inner.total_distance_m,
            productive_distance_m: inner.productive_distance_m,
            headland_distance_m: inner.headland_distance_m,
            total_energy_wh: inner.total_energy_wh,
            total_duration_s: inner.total_duration_s,
            field_efficiency_pct: inner.field_efficiency_pct,
            min_soc_pct,
            max_slope_pct,
            max_cross_slope_pct,
        };
        // SAFETY: `out_summary` is non-null, aligned, and writable.
        unsafe {
            out_summary.write(summary);
        }
        SUB_PATHPLAN_OK
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_PATHPLAN_ERR_PANIC
        }
    }
}

/// Populate per-sortie summary metrics into `*out_sortie`.
///
/// # Safety
/// `plan` must be a valid live handle returned by `sub_pathplan_plan` (or NULL).
/// `out_sortie` must be aligned and writable for `SubSortieSummary` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn sub_pathplan_sortie_summary(
    plan: *const SubMissionPlan,
    sortie_index: u32,
    out_sortie: *mut SubSortieSummary,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if plan.is_null() || out_sortie.is_null() {
            set_last_error(
                SUB_PATHPLAN_ERR_NULL_POINTER,
                "null pointer passed to sub_pathplan_sortie_summary",
            );
            return SUB_PATHPLAN_ERR_NULL_POINTER;
        }
        if let Err((code, msg)) =
            check_aligned(plan, "plan").and_then(|()| check_aligned(out_sortie, "out_sortie"))
        {
            set_last_error(code, msg);
            return code;
        }
        // SAFETY: Checked for null above.
        let inner = &(unsafe { &*plan }).inner;
        let Some(sortie) = inner.sorties.get(sortie_index as usize) else {
            set_last_error(
                SUB_PATHPLAN_ERR_INVALID_ARG,
                format!(
                    "sortie_index {sortie_index} out of range (sortie_count={})",
                    inner.sorties.len()
                ),
            );
            return SUB_PATHPLAN_ERR_INVALID_ARG;
        };
        let summary = SubSortieSummary {
            sortie_index: sortie.sortie_index,
            segment_count: sortie.segments.len() as u32,
            total_distance_m: sortie.total_distance_m,
            productive_distance_m: sortie.productive_distance_m,
            headland_distance_m: sortie.headland_distance_m,
            estimated_duration_s: sortie.estimated_duration_s,
            estimated_energy_wh: sortie.estimated_energy_wh,
            min_soc_pct: sortie.min_soc_pct,
            max_slope_pct: sortie.max_slope_pct,
            max_cross_slope_pct: sortie.max_cross_slope_pct,
        };
        // SAFETY: `out_sortie` is non-null, aligned, and writable.
        unsafe {
            out_sortie.write(summary);
        }
        SUB_PATHPLAN_OK
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_PATHPLAN_ERR_PANIC
        }
    }
}

/// Serialize a `SubMissionPlan` handle to an owned NUL-terminated UTF-8 JSON string.
///
/// # Safety
/// - `plan` must be a valid live handle (or NULL).
/// - `out_json` must be writable for `*mut c_char` (or NULL).
/// - If `out_len` is non-null, it must be writable for `usize` and must not overlap `out_json`.
#[no_mangle]
pub unsafe extern "C" fn sub_pathplan_plan_to_json(
    plan: *const SubMissionPlan,
    out_json: *mut *mut c_char,
    out_len: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if plan.is_null() || out_json.is_null() {
            set_last_error(
                SUB_PATHPLAN_ERR_NULL_POINTER,
                "null pointer passed to sub_pathplan_plan_to_json",
            );
            return SUB_PATHPLAN_ERR_NULL_POINTER;
        }
        if let Err((code, msg)) = check_aligned(plan, "plan")
            .and_then(|()| check_aligned(out_json, "out_json"))
            .and_then(|()| {
                if out_len.is_null() {
                    Ok(())
                } else {
                    check_aligned(out_len, "out_len")
                }
            })
        {
            set_last_error(code, msg);
            return code;
        }
        if ranges_overlap(
            out_json as usize,
            size_of::<*mut c_char>(),
            plan as usize,
            size_of::<SubMissionPlan>(),
        ) || (!out_len.is_null()
            && (ranges_overlap(
                out_json as usize,
                size_of::<*mut c_char>(),
                out_len as usize,
                size_of::<usize>(),
            ) || ranges_overlap(
                out_len as usize,
                size_of::<usize>(),
                plan as usize,
                size_of::<SubMissionPlan>(),
            )))
        {
            set_last_error(
                SUB_PATHPLAN_ERR_INVALID_ARG,
                "output pointers must not overlap each other or plan",
            );
            return SUB_PATHPLAN_ERR_INVALID_ARG;
        }
        // SAFETY: Validated non-null and disjoint above.
        unsafe {
            out_json.write(ptr::null_mut());
            if !out_len.is_null() {
                out_len.write(0);
            }
        }
        // SAFETY: Checked for null above.
        let inner = &(unsafe { &*plan }).inner;
        match serde_json::to_string(inner) {
            Ok(json) => write_json_out(json, out_json, out_len),
            Err(e) => {
                set_last_error(SUB_PATHPLAN_ERR_JSON, format!("JSON serialization failed: {e}"));
                SUB_PATHPLAN_ERR_JSON
            }
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_PATHPLAN_ERR_PANIC
        }
    }
}

/// Plan a mission directly from a UTF-8 JSON `MissionInput` payload and serialize the output plan.
///
/// # Safety
/// - `input_json` must be readable for `input_len` bytes.
/// - `out_json` must be writable for `*mut c_char`.
/// - If `out_len` is non-null, it must be writable for `usize` and must not overlap `out_json`.
#[no_mangle]
pub unsafe extern "C" fn sub_pathplan_plan_json(
    input_json: *const c_char,
    input_len: usize,
    out_json: *mut *mut c_char,
    out_len: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if out_json.is_null() {
            set_last_error(
                SUB_PATHPLAN_ERR_NULL_POINTER,
                "null out_json pointer passed to sub_pathplan_plan_json",
            );
            return SUB_PATHPLAN_ERR_NULL_POINTER;
        }
        if let Err((code, msg)) = check_aligned(out_json, "out_json").and_then(|()| {
            if out_len.is_null() {
                Ok(())
            } else {
                check_aligned(out_len, "out_len")
            }
        }) {
            set_last_error(code, msg);
            return code;
        }
        if input_json.is_null() {
            set_last_error(
                SUB_PATHPLAN_ERR_NULL_POINTER,
                "null input_json pointer passed to sub_pathplan_plan_json",
            );
            return SUB_PATHPLAN_ERR_NULL_POINTER;
        }
        if input_len == 0 || input_len > MAX_INPUT_JSON_BYTES {
            set_last_error(
                SUB_PATHPLAN_ERR_INVALID_ARG,
                format!("JSON input length {input_len} outside 1..={MAX_INPUT_JSON_BYTES}"),
            );
            return SUB_PATHPLAN_ERR_INVALID_ARG;
        }
        let bytes = match unsafe { checked_slice(input_json.cast::<u8>(), input_len, "input_json") }
        {
            Ok(s) => s,
            Err((code, msg)) => {
                set_last_error(code, msg);
                return code;
            }
        };
        if ranges_overlap(
            out_json as usize,
            size_of::<*mut c_char>(),
            bytes.as_ptr() as usize,
            bytes.len(),
        ) || (!out_len.is_null()
            && (ranges_overlap(
                out_json as usize,
                size_of::<*mut c_char>(),
                out_len as usize,
                size_of::<usize>(),
            ) || ranges_overlap(
                out_len as usize,
                size_of::<usize>(),
                bytes.as_ptr() as usize,
                bytes.len(),
            )))
        {
            set_last_error(
                SUB_PATHPLAN_ERR_INVALID_ARG,
                "output pointers must not overlap each other or input_json",
            );
            return SUB_PATHPLAN_ERR_INVALID_ARG;
        }
        // SAFETY: Validated non-null, aligned, and disjoint from input above.
        unsafe {
            out_json.write(ptr::null_mut());
            if !out_len.is_null() {
                out_len.write(0);
            }
        }
        let text = match std::str::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => {
                set_last_error(SUB_PATHPLAN_ERR_JSON, format!("invalid UTF-8 input: {e}"));
                return SUB_PATHPLAN_ERR_JSON;
            }
        };
        let input: MissionInput = match serde_json::from_str(text) {
            Ok(v) => v,
            Err(e) => {
                set_last_error(SUB_PATHPLAN_ERR_JSON, format!("invalid JSON input: {e}"));
                return SUB_PATHPLAN_ERR_JSON;
            }
        };
        match plan_mission(
            &input.rows,
            &input.headland_boundary,
            input.dock_xyz_m,
            &input.robot,
            &input.config,
        ) {
            Ok(plan) => match serde_json::to_string(&plan) {
                Ok(json) => write_json_out(json, out_json, out_len),
                Err(e) => {
                    set_last_error(
                        SUB_PATHPLAN_ERR_JSON,
                        format!("JSON serialization failed: {e}"),
                    );
                    SUB_PATHPLAN_ERR_JSON
                }
            },
            Err(err) => {
                let code = map_plan_error(&err);
                set_last_error(code, err.to_string());
                code
            }
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_PATHPLAN_ERR_PANIC
        }
    }
}

/// Free a `SubMissionPlan` handle returned by `sub_pathplan_plan`.
/// Passing NULL is a safe no-op. Preserves `sub_pathplan_last_error()`.
///
/// # Safety
/// If `plan` is non-null, it must be a live handle returned by `sub_pathplan_plan`
/// that has not already been freed.
#[no_mangle]
pub unsafe extern "C" fn sub_pathplan_plan_free(plan: *mut SubMissionPlan) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !plan.is_null() {
            // SAFETY: `plan` was allocated via `Box::into_raw` by `sub_pathplan_plan`.
            unsafe {
                drop(Box::from_raw(plan));
            }
        }
    }));
}

/// Free a NUL-terminated string returned by `sub_pathplan_plan_to_json` or
/// `sub_pathplan_plan_json`. Passing NULL is a safe no-op. Preserves `sub_pathplan_last_error()`.
///
/// # Safety
/// If `ptr` is non-null, it must be a live pointer returned by `sub_pathplan_plan_to_json`
/// or `sub_pathplan_plan_json` that has not already been freed.
#[no_mangle]
pub unsafe extern "C" fn sub_pathplan_string_free(ptr: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() {
            // SAFETY: `ptr` was allocated via `CString::into_raw`.
            unsafe {
                drop(CString::from_raw(ptr));
            }
        }
    }));
}
