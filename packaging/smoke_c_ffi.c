/*
 * C99 smoke test for libsub_pathplan.so.0 + sub_pathplan.h
 *
 * Compile:
 *   cc -std=c99 -Wall -Wextra -Werror -pedantic packaging/smoke_c_ffi.c \
 *      -Icrates/sub-pathplan-ffi/include -L<libdir> -Wl,-rpath,<libdir> -lsub_pathplan \
 *      -o smoke_c_ffi
 * Run:
 *   ./smoke_c_ffi
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sub_pathplan.h"

#define SMOKE_ROW_COUNT 6U

int main(void) {
    const char *ver = sub_pathplan_version();
    SubRobotProfile robot;
    SubPlannerConfig cfg;
    SubPoint3D dock;
    SubPoint2D headland[4];
    SubPoint3D row_pts[SMOKE_ROW_COUNT][2];
    SubRowPolyline rows[SMOKE_ROW_COUNT];
    SubMissionPlan *plan = NULL;
    SubMissionSummary summary;
    SubSortieSummary sortie;
    char *json_str = NULL;
    size_t json_len = 0;
    int32_t rc;
    uint32_t i;

    if (!ver || strcmp(ver, SUB_PATHPLAN_VERSION_STRING) != 0) {
        fprintf(stderr, "smoke_c_ffi: version mismatch: got '%s', expected '%s'\n",
                ver ? ver : "(null)", SUB_PATHPLAN_VERSION_STRING);
        return 1;
    }
    printf("sub_pathplan_version=%s\n", ver);

    /* Free helpers accept NULL safely. */
    sub_pathplan_plan_free(NULL);
    sub_pathplan_string_free(NULL);

    /* Null pointer validation and thread-local error reporting. */
    rc = sub_pathplan_robot_profile_default(NULL);
    if (rc != SUB_PATHPLAN_ERR_NULL_POINTER) {
        fprintf(stderr, "smoke_c_ffi: expected NULL error from default profile, got %d\n", rc);
        return 1;
    }
    if (!sub_pathplan_last_error() || sub_pathplan_last_error()[0] == '\0' ||
        sub_pathplan_last_error_code() != SUB_PATHPLAN_ERR_NULL_POINTER) {
        fprintf(stderr, "smoke_c_ffi: missing thread-local error after NULL profile call\n");
        return 1;
    }

    rc = sub_pathplan_config_default(NULL);
    if (rc != SUB_PATHPLAN_ERR_NULL_POINTER) {
        fprintf(stderr, "smoke_c_ffi: expected NULL error from default config, got %d\n", rc);
        return 1;
    }

    rc = sub_pathplan_robot_profile_default(&robot);
    if (rc != SUB_PATHPLAN_OK) {
        fprintf(stderr, "smoke_c_ffi: robot_profile_default failed: %s\n",
                sub_pathplan_last_error());
        return 1;
    }
    rc = sub_pathplan_config_default(&cfg);
    if (rc != SUB_PATHPLAN_OK) {
        fprintf(stderr, "smoke_c_ffi: config_default failed: %s\n",
                sub_pathplan_last_error());
        return 1;
    }

    /*
     * Synthetic sloped field in local metric ENU coordinates:
     * 6 parallel north-south rows, 3.2 m spacing, 80 m length, 10% northward slope.
     * Wide rectangular headland polygon encloses all turns and dock at bottom-west.
     */
    headland[0].x_m = -20.0;
    headland[0].y_m = -25.0;
    headland[1].x_m = 40.0;
    headland[1].y_m = -25.0;
    headland[2].x_m = 40.0;
    headland[2].y_m = 105.0;
    headland[3].x_m = -20.0;
    headland[3].y_m = 105.0;

    dock.x_m = -8.0;
    dock.y_m = -10.0;
    dock.z_m = 0.0;

    for (i = 0; i < SMOKE_ROW_COUNT; ++i) {
        double x = (double)i * 3.2;
        row_pts[i][0].x_m = x;
        row_pts[i][0].y_m = 0.0;
        row_pts[i][0].z_m = 0.0;

        row_pts[i][1].x_m = x;
        row_pts[i][1].y_m = 80.0;
        row_pts[i][1].z_m = 8.0; /* 10% longitudinal grade */

        rows[i].waypoints = row_pts[i];
        rows[i].waypoint_count = 2U;
        rows[i].row_id = i;
        rows[i].width_m = 3.2f;
        rows[i].passes_required = 1U;
        rows[i]._reserved[0] = 0U;
        rows[i]._reserved[1] = 0U;
        rows[i]._reserved[2] = 0U;
    }

    /* Null out_plan must fail cleanly. */
    rc = sub_pathplan_plan(rows, SMOKE_ROW_COUNT, headland, 4U, &dock, &robot, &cfg, NULL);
    if (rc != SUB_PATHPLAN_ERR_NULL_POINTER) {
        fprintf(stderr, "smoke_c_ffi: expected NULL error for NULL out_plan, got %d\n", rc);
        return 1;
    }

    /* 1. Standard mission planning with multi-sortie battery capacity (60 Wh). */
    robot.battery_wh = 60.0f;
    cfg.strategy = SUB_PATHPLAN_STRATEGY_OPTIMIZED;
    rc = sub_pathplan_plan(rows, SMOKE_ROW_COUNT, headland, 4U, &dock, &robot, &cfg, &plan);
    if (rc != SUB_PATHPLAN_OK || !plan) {
        fprintf(stderr, "smoke_c_ffi: sub_pathplan_plan failed (rc=%d): %s\n",
                rc, sub_pathplan_last_error());
        return 1;
    }

    rc = sub_pathplan_plan_summary(plan, &summary);
    if (rc != SUB_PATHPLAN_OK) {
        fprintf(stderr, "smoke_c_ffi: sub_pathplan_plan_summary failed: %s\n",
                sub_pathplan_last_error());
        sub_pathplan_plan_free(plan);
        return 1;
    }
    if (summary.sortie_count < 2U ||
        summary.total_distance_m <= 0.0f ||
        summary.productive_distance_m < 479.0f ||
        summary.total_energy_wh <= 0.0f ||
        summary.min_soc_pct < robot.reserve_soc_pct - 1e-3f ||
        summary.max_slope_pct > robot.max_long_slope_pct + 1e-3f) {
        fprintf(stderr,
                "smoke_c_ffi: unexpected mission summary: sorties=%u dist=%.2f prod=%.2f "
                "energy=%.2f min_soc=%.2f max_slope=%.2f\n",
                summary.sortie_count,
                (double)summary.total_distance_m,
                (double)summary.productive_distance_m,
                (double)summary.total_energy_wh,
                (double)summary.min_soc_pct,
                (double)summary.max_slope_pct);
        sub_pathplan_plan_free(plan);
        return 1;
    }

    printf("mission: sorties=%u total_dist=%.2fm energy=%.2fWh min_soc=%.2f%% efficiency=%.1f%%\n",
           summary.sortie_count,
           (double)summary.total_distance_m,
           (double)summary.total_energy_wh,
           (double)summary.min_soc_pct,
           (double)summary.field_efficiency_pct);

    for (i = 0; i < summary.sortie_count; ++i) {
        rc = sub_pathplan_sortie_summary(plan, i, &sortie);
        if (rc != SUB_PATHPLAN_OK) {
            fprintf(stderr, "smoke_c_ffi: sortie_summary(%u) failed: %s\n",
                    i, sub_pathplan_last_error());
            sub_pathplan_plan_free(plan);
            return 1;
        }
        if (sortie.sortie_index != i ||
            sortie.segment_count < 3U ||
            sortie.estimated_energy_wh <= 0.0f ||
            sortie.min_soc_pct < robot.reserve_soc_pct - 1e-3f) {
            fprintf(stderr,
                    "smoke_c_ffi: invalid sortie %u: segs=%u energy=%.2f min_soc=%.2f\n",
                    i,
                    sortie.segment_count,
                    (double)sortie.estimated_energy_wh,
                    (double)sortie.min_soc_pct);
            sub_pathplan_plan_free(plan);
            return 1;
        }
    }

    /* Out-of-bounds sortie index must return SUB_PATHPLAN_ERR_INVALID_ARG. */
    rc = sub_pathplan_sortie_summary(plan, summary.sortie_count, &sortie);
    if (rc != SUB_PATHPLAN_ERR_INVALID_ARG) {
        fprintf(stderr, "smoke_c_ffi: expected INVALID_ARG for out-of-range sortie, got %d\n", rc);
        sub_pathplan_plan_free(plan);
        return 1;
    }

    /* Serialize MissionPlan to JSON and verify non-empty output. */
    rc = sub_pathplan_plan_to_json(plan, &json_str, &json_len);
    if (rc != SUB_PATHPLAN_OK || !json_str || json_len == 0U ||
        strlen(json_str) != json_len || strstr(json_str, "\"sorties\"") == NULL) {
        fprintf(stderr, "smoke_c_ffi: plan_to_json failed (rc=%d len=%zu)\n", rc, json_len);
        sub_pathplan_string_free(json_str);
        sub_pathplan_plan_free(plan);
        return 1;
    }
    sub_pathplan_string_free(json_str);
    json_str = NULL;

    sub_pathplan_plan_free(plan);
    plan = NULL;

    /* 2. Hazard rejection: row exceeding max_long_slope_pct (45% > 30%). */
    {
        SubPoint3D steep_pts[2];
        SubRowPolyline steep_row;
        SubMissionPlan *hazard_plan = NULL;

        steep_pts[0].x_m = 0.0;
        steep_pts[0].y_m = 0.0;
        steep_pts[0].z_m = 0.0;
        steep_pts[1].x_m = 0.0;
        steep_pts[1].y_m = 20.0;
        steep_pts[1].z_m = 9.0; /* 45% longitudinal grade */

        steep_row.waypoints = steep_pts;
        steep_row.waypoint_count = 2U;
        steep_row.row_id = 99U;
        steep_row.width_m = 3.2f;
        steep_row.passes_required = 1U;
        steep_row._reserved[0] = 0U;
        steep_row._reserved[1] = 0U;
        steep_row._reserved[2] = 0U;

        robot.battery_wh = 1200.0f;
        rc = sub_pathplan_plan(&steep_row, 1U, headland, 4U, &dock, &robot, NULL, &hazard_plan);
        if (rc != SUB_PATHPLAN_ERR_HAZARD || hazard_plan != NULL) {
            fprintf(stderr,
                    "smoke_c_ffi: expected SUB_PATHPLAN_ERR_HAZARD (%d), got %d\n",
                    SUB_PATHPLAN_ERR_HAZARD, rc);
            sub_pathplan_plan_free(hazard_plan);
            return 1;
        }
        if (!sub_pathplan_last_error() || sub_pathplan_last_error()[0] == '\0') {
            fprintf(stderr, "smoke_c_ffi: expected error text after hazard rejection\n");
            return 1;
        }
        printf("hazard_rejection: OK (%s)\n", sub_pathplan_last_error());
    }

    /* 3. Battery-exceeded rejection: single row cannot fit in usable battery. */
    {
        SubMissionPlan *tiny_plan = NULL;
        SubPoint3D near_dock;
        near_dock.x_m = 0.0;
        near_dock.y_m = 0.0;
        near_dock.z_m = 0.0;

        robot.battery_wh = 8.0f;
        rc = sub_pathplan_plan(rows, 1U, headland, 4U, &near_dock, &robot, NULL, &tiny_plan);
        if ((rc != SUB_PATHPLAN_ERR_ROW_EXCEEDS_BATTERY && rc != SUB_PATHPLAN_ERR_DOCK_TRANSIT) ||
            tiny_plan != NULL) {
            fprintf(stderr,
                    "smoke_c_ffi: expected battery error (%d), got %d\n",
                    SUB_PATHPLAN_ERR_ROW_EXCEEDS_BATTERY, rc);
            sub_pathplan_plan_free(tiny_plan);
            return 1;
        }
        printf("battery_rejection: OK (rc=%d, %s)\n", rc, sub_pathplan_last_error());
    }

    /* 4. Malformed JSON rejection through sub_pathplan_plan_json(). */
    {
        const char bad_json[] = "{not-valid-json";
        char *out_json = NULL;
        size_t out_len = 0;

        rc = sub_pathplan_plan_json(bad_json, sizeof(bad_json) - 1U, &out_json, &out_len);
        if (rc != SUB_PATHPLAN_ERR_JSON || out_json != NULL) {
            fprintf(stderr, "smoke_c_ffi: expected SUB_PATHPLAN_ERR_JSON, got %d\n", rc);
            sub_pathplan_string_free(out_json);
            return 1;
        }
    }

    printf("smoke_c_ffi: PASS\n");
    return 0;
}
