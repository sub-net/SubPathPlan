/*
 * SubPathPlan C99 FFI header
 * Copyright (c) 2026 Sub-Net e.U. and SubPathPlan contributors
 * SPDX-License-Identifier: LicenseRef-MITNC-1.1
 * License: MITNC-1.1 (MIT + No Capture; see LICENSE in repository root)
 */

#ifndef SUB_PATHPLAN_H
#define SUB_PATHPLAN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_PATHPLAN_VERSION_MAJOR 0
#define SUB_PATHPLAN_VERSION_MINOR 5
#define SUB_PATHPLAN_VERSION_PATCH 0
#define SUB_PATHPLAN_VERSION_STRING "0.5.0"

/* Return codes for functions returning int32_t. */
#define SUB_PATHPLAN_OK 0
#define SUB_PATHPLAN_ERR_NULL_POINTER -1
#define SUB_PATHPLAN_ERR_INVALID_ARG -2
#define SUB_PATHPLAN_ERR_EMPTY_FIELD -3
#define SUB_PATHPLAN_ERR_HAZARD -4
#define SUB_PATHPLAN_ERR_INFEASIBLE_TURN -5
#define SUB_PATHPLAN_ERR_ROW_EXCEEDS_BATTERY -6
#define SUB_PATHPLAN_ERR_DOCK_TRANSIT -7
#define SUB_PATHPLAN_ERR_JSON -8
#define SUB_PATHPLAN_ERR_PANIC -9

/* Routing strategy identifiers for SubPlannerConfig.strategy. */
#define SUB_PATHPLAN_STRATEGY_OPTIMIZED 0U
#define SUB_PATHPLAN_STRATEGY_NAIVE_FISHTAIL 1U
#define SUB_PATHPLAN_STRATEGY_OPTIMIZED_FAST 2U
#define SUB_PATHPLAN_STRATEGY_NAIVE_FISHTAIL_FAST 3U

/*
 * Global C99 pointer and memory preconditions:
 * - Every non-NULL pointer passed to any sub_pathplan_* entry point must be
 *   properly aligned for its pointee type; misaligned non-NULL pointers return
 *   SUB_PATHPLAN_ERR_INVALID_ARG.
 * - Input pointers must reference initialized, readable storage for the full
 *   element/byte count; output pointers must reference writable storage.
 * - Input and output pointers/buffers must be mutually disjoint (non-overlapping).
 * - NUL-terminated JSON strings returned in `*out_json` are owned by the
 *   library allocator. Callers must NOT alter their length or NUL termination
 *   (e.g., do not write interior NUL bytes or overwrite the trailing NUL)
 *   before releasing them with sub_pathplan_string_free().
 */

/* Opaque handle owning a planned multi-sortie field mission. */
typedef struct SubMissionPlan SubMissionPlan;

/* Local metric ENU 2D coordinate (x_east_m, y_north_m). */
typedef struct SubPoint2D {
    double x_m;
    double y_m;
} SubPoint2D;

/* Local metric ENU 3D coordinate (x_east_m, y_north_m, z_up_m). */
typedef struct SubPoint3D {
    double x_m;
    double y_m;
    double z_m;
} SubPoint3D;

/*
 * Physical, kinematic, and battery parameters of an autonomous field robot.
 * All quantities use metric/SI units (kg, Wh, m, m/s, W, %).
 */
typedef struct SubRobotProfile {
    float mass_kg;
    float battery_wh;
    float reserve_soc_pct;
    float safety_margin;
    float nominal_speed_m_s;
    float headland_speed_m_s;
    float min_turn_radius_m;
    float aux_power_w;
    float rolling_coeff;
    float drive_efficiency;
    float regen_efficiency;
    float max_long_slope_pct;
    float max_cross_slope_pct;
} SubRobotProfile;

/* Directed row polyline in local metric ENU coordinates. */
typedef struct SubRowPolyline {
    const SubPoint3D *waypoints;
    size_t waypoint_count;
    uint32_t row_id;
    float width_m;
    uint8_t passes_required;
    uint8_t _reserved[3];
} SubRowPolyline;

/*
 * Solver configuration for headland turns and routing optimization (32-byte ABI).
 * Select fast-preview mode via SUB_PATHPLAN_STRATEGY_OPTIMIZED_FAST or
 * SUB_PATHPLAN_STRATEGY_NAIVE_FISHTAIL_FAST in `strategy`. Fine-grained
 * `turn_arc_max_step_rad`, `transit_sample_step_m`, and `max_seed_orders`
 * customization (as well as DEM grids and cross-aisles) is available via
 * sub_pathplan_plan_json().
 */
typedef struct SubPlannerConfig {
    float turn_scrub_wh_per_rad;
    float turn_slope_factor;
    float reverse_penalty_factor;
    float headland_clearance_m;
    float arc_sample_step_m;
    uint32_t max_local_search_iters;
    uint32_t strategy;
    uint32_t _reserved;
} SubPlannerConfig;

/* Mission-level summary metrics extracted from a SubMissionPlan handle. */
typedef struct SubMissionSummary {
    uint32_t sortie_count;
    uint32_t warning_count;
    float total_distance_m;
    float productive_distance_m;
    float headland_distance_m;
    float total_energy_wh;
    float total_duration_s;
    float field_efficiency_pct;
    float min_soc_pct;
    float max_slope_pct;
    float max_cross_slope_pct;
} SubMissionSummary;

/* Per-sortie summary metrics extracted from a SubMissionPlan handle. */
typedef struct SubSortieSummary {
    uint32_t sortie_index;
    uint32_t segment_count;
    float total_distance_m;
    float productive_distance_m;
    float headland_distance_m;
    float estimated_duration_s;
    float estimated_energy_wh;
    float min_soc_pct;
    float max_slope_pct;
    float max_cross_slope_pct;
} SubSortieSummary;

/*
 * Return the static NUL-terminated library version string (e.g. "0.5.0").
 * Does not modify sub_pathplan_last_error() or sub_pathplan_last_error_code().
 */
const char *sub_pathplan_version(void);

/*
 * Return a thread-local NUL-terminated error message from the last failed call
 * on the calling thread, or "" if the most recent fallible call succeeded.
 *
 * The returned pointer remains valid until the next fallible sub_pathplan_*
 * call on the same thread. Free helpers and sub_pathplan_version() preserve
 * the recorded error.
 */
const char *sub_pathplan_last_error(void);

/* Return the last integer status code recorded on the calling thread. */
int32_t sub_pathplan_last_error_code(void);

/*
 * Populate `*out_profile` with the default robot profile.
 * Preconditions: `out_profile` must be non-NULL, aligned, and writable.
 * Returns SUB_PATHPLAN_OK, SUB_PATHPLAN_ERR_NULL_POINTER, or
 * SUB_PATHPLAN_ERR_INVALID_ARG.
 */
int32_t sub_pathplan_robot_profile_default(SubRobotProfile *out_profile);

/*
 * Populate `*out_config` with the default planner configuration.
 * Preconditions: `out_config` must be non-NULL, aligned, and writable.
 * Returns SUB_PATHPLAN_OK, SUB_PATHPLAN_ERR_NULL_POINTER, or
 * SUB_PATHPLAN_ERR_INVALID_ARG.
 */
int32_t sub_pathplan_config_default(SubPlannerConfig *out_config);

/*
 * Plan a battery-bounded multi-sortie field coverage mission.
 *
 * Preconditions:
 * - All non-NULL pointers must be aligned for their pointee types and refer to
 *   initialized readable (input) or writable (output) storage.
 * - `rows` must be readable for `row_count` entries (when `row_count > 0`),
 *   and each row's `waypoints` must be aligned and readable for `waypoint_count`
 *   entries.
 * - `headland_boundary` must be readable for `headland_count` entries
 *   (when `headland_count > 0`).
 * - `dock_xyz_m`, `robot`, and `out_plan` must be non-NULL, aligned, and
 *   mutually disjoint from all input regions.
 * - `config` may be NULL to use default planner settings.
 *
 * On success, `*out_plan` receives an owned handle that must be released once
 * via sub_pathplan_plan_free(). On failure, `*out_plan` is set to NULL and a
 * negative SUB_PATHPLAN_ERR_* code is returned.
 */
int32_t sub_pathplan_plan(
    const SubRowPolyline *rows,
    size_t row_count,
    const SubPoint2D *headland_boundary,
    size_t headland_count,
    const SubPoint3D *dock_xyz_m,
    const SubRobotProfile *robot,
    const SubPlannerConfig *config,
    SubMissionPlan **out_plan
);

/*
 * Query mission-level metrics from a planned SubMissionPlan handle.
 * Preconditions: `plan` and `out_summary` must be non-NULL, aligned, and disjoint.
 * Returns SUB_PATHPLAN_OK or a negative SUB_PATHPLAN_ERR_* code.
 */
int32_t sub_pathplan_plan_summary(
    const SubMissionPlan *plan,
    SubMissionSummary *out_summary
);

/*
 * Query per-sortie metrics for `sortie_index` (0 <= sortie_index < sortie_count).
 * Preconditions: `plan` and `out_sortie` must be non-NULL, aligned, and disjoint.
 * Returns SUB_PATHPLAN_OK or a negative SUB_PATHPLAN_ERR_* code.
 */
int32_t sub_pathplan_sortie_summary(
    const SubMissionPlan *plan,
    uint32_t sortie_index,
    SubSortieSummary *out_sortie
);

/*
 * Serialize a SubMissionPlan handle into a newly allocated NUL-terminated
 * UTF-8 JSON string.
 *
 * Preconditions: `plan` and `out_json` must be non-NULL and aligned; if
 * `out_len` is non-NULL it must be aligned and disjoint from `out_json`.
 *
 * On success, `*out_json` receives a heap-allocated NUL-terminated string that
 * must be freed via sub_pathplan_string_free() without modifying its length or
 * NUL terminator. If `out_len` is non-NULL, `*out_len` receives the byte length
 * excluding the trailing NUL byte.
 */
int32_t sub_pathplan_plan_to_json(
    const SubMissionPlan *plan,
    char **out_json,
    size_t *out_len
);

/*
 * Parse a UTF-8 JSON MissionInput payload (supporting optional DEM grids and
 * cross-aisles), plan the mission, and serialize the resulting MissionPlan to
 * a newly allocated NUL-terminated UTF-8 JSON string.
 *
 * Preconditions: `input_json` must be readable for `input_len` bytes; `out_json`
 * must be non-NULL, aligned, and disjoint from `input_json` and `out_len` (when
 * non-NULL, `out_len` must also be aligned and disjoint from `input_json`).
 *
 * On success, `*out_json` must be released via sub_pathplan_string_free()
 * without modifying its length or NUL terminator. If `out_len` is non-NULL,
 * `*out_len` receives the byte length excluding NUL.
 */
int32_t sub_pathplan_plan_json(
    const char *input_json,
    size_t input_len,
    char **out_json,
    size_t *out_len
);

/*
 * Release a SubMissionPlan handle returned by sub_pathplan_plan().
 * Passing NULL is a safe no-op. Preserves sub_pathplan_last_error().
 */
void sub_pathplan_plan_free(SubMissionPlan *plan);

/*
 * Release a NUL-terminated string returned by sub_pathplan_plan_to_json() or
 * sub_pathplan_plan_json(). Passing NULL is a safe no-op. Callers must not
 * have shortened or altered the string's NUL termination prior to freeing.
 * Preserves sub_pathplan_last_error().
 */
void sub_pathplan_string_free(char *ptr);

#ifdef __cplusplus
}
#endif

#endif /* SUB_PATHPLAN_H */
