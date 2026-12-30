//! Batch planning API (multi-core with the `parallel` feature).

use alloc::vec::Vec;

use crate::planner::{plan_mission_in, PlannerWorkspace};
use crate::types::{MissionInput, MissionPlan, PlanError};

/// Plans many independent missions, reusing a [`PlannerWorkspace`] per worker thread.
///
/// With the `parallel` feature the inputs are planned on all cores (`rayon`); without it they are
/// planned sequentially. Both modes return the results in input order with identical values.
#[must_use]
pub fn plan_missions_batch(inputs: &[MissionInput]) -> Vec<Result<MissionPlan, PlanError>> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        inputs
            .par_iter()
            .map_init(PlannerWorkspace::new, |ws, input| plan_one(input, ws))
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        let mut ws = PlannerWorkspace::new();
        inputs.iter().map(|input| plan_one(input, &mut ws)).collect()
    }
}

fn plan_one(input: &MissionInput, ws: &mut PlannerWorkspace) -> Result<MissionPlan, PlanError> {
    plan_mission_in(
        &input.rows,
        &input.headland_boundary,
        input.dock_xyz_m,
        &input.robot,
        &input.config,
        ws,
    )
}
