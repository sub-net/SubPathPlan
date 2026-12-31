# SubPathPlan

SubPathPlan is a pure-Rust (`#![no_std]` + `alloc`), MITNC-1.1-licensed coverage path planner for autonomous field robots on sloped terrain. It plans bounded-curvature headland turns and battery-bounded mission sorties from row polylines, terrain elevation grids, and a charging dock.

- **Canonical repository:** <https://git.exil.es/algo/SubPathPlan>
- **GitHub mirror:** <https://github.com/sub-net/SubPathPlan> · **All Sub-Net OSS:** <https://github.com/sub-net>

## Architecture and Crates

The workspace uses Rust edition 2021 (`rust-version = "1.87"`) with four crates and zero external C solver libraries.

| Crate | Artifacts | Purpose |
|---|---|---|
| **`sub-pathplan-core`** | `sub_pathplan_core` | `#![no_std]` + `alloc` solver with `#![forbid(unsafe_code)]`, `default = ["libm"]`, optional `std`, `serde`, `simd`, and `parallel` features, terramechanics energy model, headland kinematics, and CARP sortie splitter. |
| **`sub-pathplan-cli`** | `sub-pathplan` | Command-line tool (`serde`, `std`, `simd`, `parallel`) for mission planning, invariant validation, energy simulation, GeoJSON export, and benchmarking. |
| **`sub-pathplan-ffi`** | `libsub_pathplan.so.0`, `libsub_pathplan.a` | Panic-safe C99 FFI (`cdylib`, `staticlib`, `rlib`, `serde`, `std`, `simd`, `parallel`), `include/sub_pathplan.h`, ELF SONAME `libsub_pathplan.so.0`, and `sub-pathplan.pc`. |
| **`sub-pathplan-wasm`** | `sub_pathplan_wasm` | `wasm-bindgen` bindings (`serde`, `std`, single-threaded) for browser mission previews, GeoJSON overlays, per-sortie State-of-Charge (SoC) curves, and slope heatmaps. |

### Core Feature Flags (`sub-pathplan-core` v0.5.0)

| Feature | Implies | Behavior |
|---|---|---|
| `default` (`libm`) | `dep:libm` | Pure `#![no_std]` + `alloc` with zero extra default dependencies. Compiles for `x86_64-unknown-none` and `wasm32-unknown-unknown`. |
| `std` | none | Uses hardware floating-point instructions instead of software `libm` on hosted targets. |
| `serde` | `dep:serde` | Derives `Serialize` and `Deserialize` on all public mission types. |
| `simd` | `std`, `dep:pulp` | Enables safe runtime SIMD dispatch (AVX2+FMA (`x86-v3`), NEON, SSE2) for relative-`f32` DEM, energy, turn, and transit kernels while keeping `#![forbid(unsafe_code)]`. |
| `parallel` | `std`, `dep:rayon` | Enables multi-core execution for `plan_missions_batch` and internal row/turn stages at `>= 256` rows. |

All physical quantities use metric SI units: meters (`m`), meters per second (`m/s`), radians (`rad`), kilograms (`kg`), Watts (`W`), Watt-hours (`Wh`), seconds (`s`), and percent grade (`slope_pct = 100 * dz / ds_horiz`).

## Coordinate System and Orientation

SubPathPlan operates in a right-handed local metric East-North-Up (ENU) frame `(x_east_m, y_north_m, z_up_m)`. Heading is `theta_rad = atan2(dy, dx)`, where `0` points East (`+X`), `+pi/2` points North (`+Y`), and counterclockwise rotation is positive.

Each row polyline has two directed traversal arcs:

- **Forward (`0 .. k-1`):** positive elevation change (`dz > 0`) is uphill (`slope_pct > 0`).
- **Reverse (`k-1 .. 0`):** reverses longitudinal grade so uphill and downhill segments have asymmetric energy costs.

The solver computes lateral roll grade (`cross_slope_pct`) perpendicular to the robot heading along every row segment and headland turn. Any segment that exceeds `max_long_slope_pct` or `max_cross_slope_pct` returns an explicit hazard error (`SegmentHazard::SlopeExceeded`).

## Slope-Energy Terramechanics Model

For each directed segment `(p_i -> p_{i+1})` with 3D length `ds_m`, horizontal distance `ds_horiz_m`, elevation change `dz_m`, slope angle `alpha = atan2(dz_m, ds_horiz_m)`, and speed `v_m_s`, the solver evaluates directional energy in Watt-hours (`Wh`):

- **Rolling resistance:** `F_roll = c_rr * m_kg * g * cos(alpha)` with `g = 9.80665 m/s^2`.
- **Gravitational grade force:** `F_grade = m_kg * g * sin(alpha)` (positive uphill, negative downhill).
- **Traction mechanical power:** `P_mech = (F_roll + F_grade) * v_m_s`.
- **Electrical drive power:** `P_drive = P_mech / eta_drive` when `P_mech >= 0`. Otherwise `P_drive = P_mech * eta_regen`. At `eta_regen == 0.0`, downhill segments draw zero traction power and never yield negative energy.
- **Total segment energy:** `E_seg_wh = max(0.0, P_drive + P_aux_w) * (ds_m / v_m_s) / 3600.0`. `P_aux_w` is the constant auxiliary load for compute, sensors, and cooling.
- **Headland turning scrub:** turns add `E_turn_wh = k_turn_wh_per_rad * |delta_theta_rad| * (1 + k_slope * |slope_pct| / 100)` at reduced speed `headland_speed_m_s`.

## Headland Turn Kinematics

The headland solver connects each row exit pose `(p_exit, theta_exit)` to the next row entry pose `(p_entry, theta_entry)`. Every turn curve stays inside `headland_boundary`, satisfies curvature `<= 1 / R_min_m + 1e-5`, and matches both endpoint tangents within `0.01 rad`.

- **Wide spacing (`row_gap >= 2 * R_min_m`):** forward-only Dubins curves (`LSL`, `RSR`, `LSR`, `RSL`) with zero reverse cusps.
- **Tight spacing (`row_gap < 2 * R_min_m`):** forward-only Omega or Bulb turns (`R-L-R`, `L-R-L`) when headland depth permits.
- **Constrained headlands:** 3-point Reeds-Shepp fishtail K-turns weighted by `reverse_penalty_factor` to limit localization drift under canopy.
- **Zero-turn platforms (`R_min_m == 0.0`):** skid-steer pivot transitions.

## Energy-Weighted Boustrophedon and CARP Sortie Splitting

The mission planner partitions all required row traversals (`passes_required` = `1` or `2`) into battery-bounded sorties that start and end at `dock_xyz_m`.

1. **Skip-row Boustrophedon seed:** selects stride `k = max(1, ceil(2 * R_min_m / row_spacing_m))` so headland turns stay forward-only wherever spacing permits.
2. **Asymmetric local search:** runs 2-Opt, Or-Opt, and direction-flip passes over the asymmetric directed cost matrix to reduce total energy and headland transit distance.
3. **Prins Split dynamic programming:** computes an exact shortest-path partition over the giant tour where every sortie satisfies `E_sortie_wh <= usable_battery_wh` and `min_soc_pct >= reserve_soc_pct`. Here `usable_battery_wh = battery_wh * (1 - reserve_soc_pct / 100) / safety_margin`.
4. **Hard capacity gate:** if one row exceeds `usable_battery_wh`, the planner returns `PlanError::RowExceedsBattery` unless cross-aisle waypoints allow mid-row splitting.

## Usage Examples

### Rust (`sub-pathplan-core`)

```rust
use sub_pathplan_core::{plan_mission, PlannerConfig, RobotProfile, RowPolyline};

let robot = RobotProfile::default();
let cfg = PlannerConfig::default();
let headland = [[-15.0, -20.0], [30.0, -20.0], [30.0, 120.0], [-15.0, 120.0]];
let dock = [-6.0, -8.0, 0.0];
let rows = [
    RowPolyline {
        row_id: 0,
        waypoints: vec![[0.0, 0.0, 0.0], [0.0, 100.0, 10.0]],
        width_m: 3.2,
        passes_required: 1,
    },
    RowPolyline {
        row_id: 1,
        waypoints: vec![[3.2, 0.0, 0.0], [3.2, 100.0, 10.0]],
        width_m: 3.2,
        passes_required: 1,
    },
];

let plan = plan_mission(&rows, &headland, dock, &robot, &cfg)?;
assert!(!plan.sorties.is_empty());

// Interactive fast-preview preset (keeps DEM, cross-aisles, and strategy via with_fast_preview)
let preview_cfg = PlannerConfig::fast_preview();
let preview_plan = plan_mission(&rows, &headland, dock, &robot, &preview_cfg)?;
assert!(!preview_plan.sorties.is_empty());

// Multi-field batch planning (parallel via rayon under `parallel`, sequential otherwise)
let batch_results = sub_pathplan_core::plan_missions_batch(&[
    sub_pathplan_core::synthetic_benchmark_field(),
]);
assert_eq!(batch_results.len(), 1);
```

Use `PlannerConfig::fast_preview()` for standalone fast previews, or `cfg.with_fast_preview()` to keep an existing DEM, strategy, and cross-aisle list. Fast preview uses coarser turn and transit integration steps and a capped seed budget while keeping zero validation violations and total energy within `0.5%` of `PlannerConfig::default()`. Call `plan_missions_batch(&inputs)` to plan multiple fields in parallel when `parallel` is enabled.

### CLI (`sub-pathplan`)

```bash
cargo build --release -p sub-pathplan-cli

# Plan a mission from the synthetic 12.7 ha sloped-field preset (add --fast for fast preview)
./target/release/sub-pathplan plan --preset synthetic-12ha -o mission_plan.json
./target/release/sub-pathplan plan --preset synthetic-12ha --fast -o preview_plan.json

# Validate coverage, slope, curvature, boundary, and SoC invariants
./target/release/sub-pathplan validate --preset synthetic-12ha --plan mission_plan.json

# Export per-segment power and SoC curve as CSV
./target/release/sub-pathplan simulate-energy --preset synthetic-12ha --plan mission_plan.json --format csv -o energy.csv

# Export GeoJSON FeatureCollection for GIS inspection (also supports --fast)
./target/release/sub-pathplan export-geojson --preset synthetic-12ha --plan mission_plan.json -o mission.geojson

# Run the 100-row benchmark (exact and fast preview), 500-row scaling, and 16-field parallel batch
./target/release/sub-pathplan bench --check-gates
./target/release/sub-pathplan bench --fast --check-gates
./target/release/sub-pathplan bench --rows 500 --warmup 1 --rounds 3
./target/release/sub-pathplan bench --batch 16 --warmup 1 --rounds 3
```

### C99 FFI (`libsub_pathplan`)

```c
#include <stdio.h>
#include <sub_pathplan.h>

SubRobotProfile robot;
SubPlannerConfig cfg;
SubMissionPlan *plan = NULL;
SubMissionSummary summary;

sub_pathplan_robot_profile_default(&robot);
sub_pathplan_config_default(&cfg);

if (sub_pathplan_plan(rows, row_count, headland, 4U, &dock, &robot, &cfg, &plan) == SUB_PATHPLAN_OK) {
    sub_pathplan_plan_summary(plan, &summary);
    printf("sorties=%u energy=%.2f Wh min_soc=%.1f%%\n",
           summary.sortie_count, summary.total_energy_wh, summary.min_soc_pct);
    sub_pathplan_plan_free(plan);
}
```

Compile with `pkg-config`:

```bash
cc -std=c99 -Wall -Wextra -Werror -pedantic my_app.c $(pkg-config --cflags --libs sub-pathplan) -o my_app
```

`packaging/smoke_c_ffi.c` tests default structs, multi-sortie planning, JSON export, hazard rejection, battery rejection, and clean memory release against `libsub_pathplan.so.0`.

### WebAssembly (`sub-pathplan-wasm`)

```js
import init, {
  plan_mission_json,
  synthetic_benchmark_input_json,
  validate_mission_json,
  version,
} from "./pkg/sub_pathplan_wasm.js";

await init();
const inputJson = synthetic_benchmark_input_json();
const preview = JSON.parse(plan_mission_json(inputJson));
const report = JSON.parse(validate_mission_json(inputJson, JSON.stringify(preview.plan)));
console.log(version(), preview.summary, report.is_valid);
```

### Debian Packages

`packaging/build-debs.sh` packages built release artifacts into three Debian packages and `SHA256SUMS`:

- **`sub-pathplan`**: `/usr/bin/sub-pathplan`
- **`libsubpathplan0`**: shared library `libsub_pathplan.so.0` (`Multi-Arch: same`)
- **`libsubpathplan-dev`**: `/usr/include/sub_pathplan.h`, `libsub_pathplan.a`, development symlink, and `sub-pathplan.pc`

```bash
cargo build --release -p sub-pathplan-cli -p sub-pathplan-ffi
packaging/build-debs.sh --out-dir dist/
```

## Benchmark Gates and Performance

`sub-pathplan bench --check-gates` runs a synthetic 12.7 ha sloped field (`100` rows, `150 m` average length, `3.2 m` spacing, `1.8 m` minimum turning radius, `8%` to `16%` slope). Both exact default mode and `--fast` mode enforce five gates against naive sequential adjacent fishtail routing:

- **Total mission energy reduction:** `>= 6%`
- **Headland energy reduction:** `>= 20%`
- **Headland non-productive distance reduction:** `>= 20%`
- **Fishtail turns in optimized plan:** `0`
- **Release single-core latency:** `< 50 ms`

Measured benchmark results (`v0.5.0`, `std` + `simd` + `parallel`, `0` validation violations, `min_soc_pct >= 20%`):

| Workload | Total energy reduction | Headland energy reduction | Headland distance reduction | Fishtail turns | Notes |
|---|---:|---:|---:|---:|---|
| 100 rows exact (`PlannerConfig::default()`) | `6.84%` | `26.18%` | `24.85%` | `0` (`92 -> 0`) | `1689.39 -> 1573.88 Wh`, `81.43%` efficiency |
| 100 rows fast preview (`--fast` / `fast_preview()`) | `6.85%` | `26.25%` | `24.91%` | `0` (`92 -> 0`) | `-0.08%` energy delta vs exact |
| 500 rows exact (`--rows 500`) | `>= 6%` | `>= 20%` | `>= 20%` | `0` | Multi-core scaling at `>= 256` rows |
| 32-field batch (`plan_missions_batch`, 100 rows each) | `6.84%` | `26.18%` | `24.85%` | `0` | Multi-core parallel batch execution |

## Research Basis

1. **Brown, Grimm & Davidson (2025):** *SeeTree: A modular, open-source system for tree detection and orchard localization* (`arXiv:2504.10764`). The authors recorded 99% sequential row-turn tracking across 860 trials (43 unique row changes) in commercial orchards. They used explicit headland U-turn modeling and IMU-augmented wheel odometry. That result motivates smooth, forward-preferred headland arcs over reverse-heavy fishtail maneuvers so onboard localization keeps lock across row transitions.
2. **Standard mechanics and routing foundations:** longitudinal and rolling-resistance terramechanics, Dubins and Reeds-Shepp bounded-curvature turn geometry, and Prins Split dynamic programming for the Capacitated Arc Routing Problem (CARP) with asymmetric arc costs.

## License

MITNC-1.1 (`LicenseRef-MITNC-1.1`). See [LICENSE](LICENSE).
