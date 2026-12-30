# SubPathPlan

**SubPathPlan** is a pure-Rust slope-energy and battery-aware coverage and headland-turn route planner operating over orchard row graphs and digital elevation models (DEMs).

- **Canonical repository:** <https://git.exil.es/algo/SubPathPlan>

## Overview

Coverage planning on sloped terrain cannot treat row traversals as symmetric Euclidean distances: uphill climbs, downhill regeneration or braking, soil traction limits, and finite turning radii at headlands strongly determine feasible missions and energy consumption. SubPathPlan models:

- **Directed row-graph traversal** with asymmetric uphill/downhill energy and time costs sampled from a terrain DEM.
- **Kinematic headland-turn planning** (such as Dubins, Reeds-Shepp, and bulb/fishtail maneuvers) respecting minimum turning radius and headland boundary clearances.
- **Battery-aware tour partitioning** with return-to-base charging/refill constraints and reserve-energy safety margins.
- **Deterministic pure-Rust solver** with metric/SI units (meters, radians, Joules/Wh, m/s) throughout.

## Target Crate Structure

- **`sub-pathplan-core`** (`sub_pathplan_core`): row-graph representation, DEM slope-energy cost model, headland-turn generator, and battery-constrained coverage tour planner.
- **`sub-pathplan-cli`** (`sub-pathplan`): command-line tool for route planning, mission validation, and energy-budget simulation.
- **`sub-pathplan-ffi`** (`libsub_pathplan`): panic-safe C99 FFI (`cdylib` + `staticlib` + `rlib`) for fleet managers and onboard vehicle controllers.

## Status

Initial repository bootstrap. Planner architecture and crate implementation are in progress.

## License

MIT — see [LICENSE](LICENSE).
