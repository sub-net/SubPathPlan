//! Batch planning API (multi-core with the `parallel` feature).

use alloc::vec::Vec;

use crate::planner::plan_mission;
use crate::types::{MissionInput, MissionPlan, PlanError};

/// Plans many independent missions.
///
/// With the `parallel` feature the inputs are planned on all cores (`rayon`); without it they are
/// planned sequentially. Both modes return the results in input order with identical values.
#[must_use]
pub fn plan_missions_batch(inputs: &[MissionInput]) -> Vec<Result<MissionPlan, PlanError>> {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        inputs.par_iter().map(plan_one).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        inputs.iter().map(plan_one).collect()
    }
}

fn plan_one(input: &MissionInput) -> Result<MissionPlan, PlanError> {
    plan_mission(
        &input.rows,
        &input.headland_boundary,
        input.dock_xyz_m,
        &input.robot,
        &input.config,
    )
}
