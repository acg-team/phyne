use std::cell::RefCell;
use std::fmt::Display;
use std::num::NonZeroU64;

use argmin::core::{CostFunction, Executor, IterState, State};
use argmin::solver::brent::BrentOpt;
use log::{debug, info};

use crate::optimisers::{
    SingleValOptResult, StopCondition, TreeOptimisationResult, TreeSearchCost,
};
use crate::tree::NodeIdx;
use crate::{Result, MAX_BLEN};

pub struct BranchOptimiser<C: TreeSearchCost + Display + Clone> {
    pub(crate) stop_condition: StopCondition,
    pub(crate) max_brent_iters: Option<NonZeroU64>,
    pub(crate) c: C,
}

impl<C: TreeSearchCost + Clone + Display> BranchOptimiser<C> {
    pub fn new(cost: C) -> Self {
        Self {
            stop_condition: StopCondition::default(),
            max_brent_iters: None,
            c: cost,
        }
    }

    pub fn with_stop_condition(cost: C, stop_condition: StopCondition) -> Self {
        Self {
            stop_condition,
            max_brent_iters: None,
            c: cost,
        }
    }

    pub fn max_brent_iters(mut self, iters: NonZeroU64) -> Self {
        self.max_brent_iters = Some(iters);
        self
    }

    pub fn run(mut self) -> Result<TreeOptimisationResult<C>> {
        info!("Optimising branch lengths");
        info!("Optimisation stopping condition: {}", self.stop_condition);
        let init_cost = self.c.cost();

        info!("Initial cost: {init_cost}");
        debug!("Initial tree: \n{}", self.c.tree());

        let mut curr_cost = init_cost;
        let mut prev_cost = f64::NEG_INFINITY;
        let mut iterations = 0;
        let mut delta = curr_cost - prev_cost;
        let mut costs = vec![curr_cost];

        while self.stop_condition.should_continue(iterations, delta) {
            iterations += 1;
            info!("Iteration: {iterations}, current cost: {curr_cost}");
            prev_cost = curr_cost;
            curr_cost = self.single_optimisation_iteration()?;
            delta = curr_cost - prev_cost;
            costs.push(curr_cost);
            debug_assert_eq!(curr_cost, self.c.clone().cost());
        }

        info!("Done optimising branch lengths");
        info!("Final cost: {curr_cost}, achieved in {iterations} iteration(s)");
        Ok(TreeOptimisationResult {
            initial_cost: init_cost,
            final_cost: curr_cost,
            iterations,
            costs,
            cost: self.c,
        })
    }

    /// Performs a single iteration of branch length optimisation over all branches in the tree.
    /// Returns the cost after optimising all branches once.
    fn single_optimisation_iteration(&mut self) -> Result<f64> {
        let mut curr_cost = self.c.cost();
        let mut tree = self.c.tree().clone();
        let nodes: Vec<NodeIdx> = tree.iter().map(|node| node.idx).collect();

        for branch in &nodes {
            if tree.root == *branch {
                continue;
            }
            debug!("Node {branch:?}: optimising branch length");
            let blen_opt = optimise_branch_w_iters(&self.c, branch, self.max_brent_iters)?;
            if blen_opt.final_cost > curr_cost {
                curr_cost = blen_opt.final_cost;
                tree.set_blen(branch, blen_opt.value);
                debug!(
                    "    Optimised to {:.5} with cost {curr_cost:.5}",
                    blen_opt.value
                );
            }
            // The branch length may have changed during the optimisation attempt, so the tree
            // should be reset even if the optimisation was unsuccessful.
            self.c.update_tree(tree.clone());
        }

        Ok(curr_cost)
    }
}

pub(crate) fn optimise_branch<T: TreeSearchCost + Clone>(
    cost: &T,
    branch: &NodeIdx,
) -> Result<SingleValOptResult> {
    optimise_branch_w_iters(cost, branch, None)
}

/// Logarithmic probe ladder of strictly positive branch lengths used to locate an informative
/// bracket when an extreme starting branch length (`>= 1.0` in a flat saturation tail or `<= 1e-4`
/// pinned at its upper local bound) prevents the local `[0.1 * start, 10 * start]` Brent pass from
/// reaching the maximum-likelihood basin. Strictly positive entries avoid `-inf` indel likelihoods
/// at zero branch length in models such as TKF92.
const RESCUE_BLEN_GRID: &[f64] = &[
    1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0,
];

/// Runs Brent's 1D search on `[min, max]` starting from `init_param`, scaling the absolute
/// tolerance down only on very narrow brackets (`width < 1e-3`) where `argmin`'s `1e-5` default
/// tolerance would otherwise terminate before exploring the bracket.
fn run_brent_on_bracket<T: TreeSearchCost + Clone>(
    cost: &T,
    branch: &NodeIdx,
    min: f64,
    max: f64,
    init_param: f64,
    max_iters: Option<NonZeroU64>,
) -> Result<SingleValOptResult> {
    let optimiser = SingleBranchOptimiser {
        cost: RefCell::new(cost.clone()),
        branch: *branch,
    };
    let width = (max - min).max(0.0);
    let gss = if width < 1e-3 {
        let abs_tol = (1e-4 * width).max(1e-12);
        BrentOpt::new(min, max).set_tolerance(f64::EPSILON.sqrt(), abs_tol)
    } else {
        BrentOpt::new(min, max)
    };
    let clamped_start = init_param.clamp(min, max);

    let res = match max_iters {
        Some(iters) => Executor::new(optimiser, gss)
            .configure(|_| IterState::new().param(clamped_start).max_iters(iters.get()))
            .run()?,
        None => Executor::new(optimiser, gss)
            .configure(|_| IterState::new().param(clamped_start))
            .run()?,
    };

    let state = res.state();
    Ok(SingleValOptResult {
        final_cost: -state.best_cost,
        value: state.best_param.unwrap(),
    })
}

/// Evaluates `cost` at a single candidate branch length without mutating the caller's cost.
fn eval_branch_cost<T: TreeSearchCost + Clone>(
    probe_cost: &mut T,
    branch: &NodeIdx,
    blen: f64,
) -> f64 {
    let mut tree = probe_cost.tree().clone();
    tree.set_blen(branch, blen);
    probe_cost.update_tree(tree);
    probe_cost.cost()
}

/// Returns `true` when `bounded_start` lies in an extreme regime where the local `[0.1x, 10x]`
/// Brent bracket cannot reach the MLE basin: either a long branch (`>= 1.0`) whose `10x` upper
/// bound places Brent's golden-section probe on a flat saturation plateau, or a tiny branch
/// (`<= 1e-4`) that hit its movable upper bracket boundary.
fn needs_bracket_rescue(
    bounded_start: f64,
    start_cost: f64,
    primary: &SingleValOptResult,
    min: f64,
    max: f64,
) -> bool {
    let stalled_on_large_tail = bounded_start >= 1.0 && primary.final_cost <= start_cost;
    let width = max - min;
    let hit_tiny_upper =
        bounded_start <= 1e-4 && max < MAX_BLEN && (max - primary.value) <= 1e-3 * width;
    stalled_on_large_tail || hit_tiny_upper
}

/// Probes a logarithmic grid of positive branch lengths to locate the highest-likelihood basin and
/// refines it with Brent's method when an exterior basin improves over `best_so_far`.
fn rescue_branch_outside_local_bracket<T: TreeSearchCost + Clone>(
    cost: &T,
    branch: &NodeIdx,
    start_blen: f64,
    start_cost: f64,
    best_so_far: SingleValOptResult,
    max_iters: Option<NonZeroU64>,
) -> Result<SingleValOptResult> {
    let mut candidates: Vec<f64> = RESCUE_BLEN_GRID
        .iter()
        .copied()
        .filter(|&x| x <= MAX_BLEN)
        .collect();
    if start_blen > 0.0 {
        candidates.push(start_blen.min(MAX_BLEN));
    }
    candidates.sort_by(f64::total_cmp);
    candidates.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

    let mut probe = cost.clone();
    let baseline_cost = best_so_far.final_cost.max(start_cost);
    let mut best = best_so_far;
    let mut best_grid_idx = 0;
    let mut best_grid_cost = f64::NEG_INFINITY;

    for (idx, &cand) in candidates.iter().enumerate() {
        let c = if (cand - start_blen).abs() <= 1e-12 {
            start_cost
        } else {
            eval_branch_cost(&mut probe, branch, cand)
        };
        if c > best_grid_cost {
            best_grid_cost = c;
            best_grid_idx = idx;
        }
        if c > best.final_cost {
            best = SingleValOptResult {
                final_cost: c,
                value: cand,
            };
        }
    }

    // Only run a second Brent pass if the coarse grid located a strictly better basin than both
    // the starting point and the primary Brent pass.
    if best_grid_cost > baseline_cost {
        let lo = candidates[best_grid_idx.saturating_sub(1)];
        let hi = candidates[(best_grid_idx + 1).min(candidates.len() - 1)];
        if hi > lo {
            let refined =
                run_brent_on_bracket(cost, branch, lo, hi, candidates[best_grid_idx], max_iters)?;
            if refined.final_cost > best.final_cost {
                best = refined;
            }
        }
    }

    Ok(best)
}

pub(crate) fn optimise_branch_w_iters<T: TreeSearchCost + Clone>(
    cost: &T,
    branch: &NodeIdx,
    max_iters: Option<NonZeroU64>,
) -> Result<SingleValOptResult> {
    let start_blen = cost.tree().node(branch).blen;
    let start_cost = cost.cost();
    let bounded_start = start_blen.clamp(0.0, MAX_BLEN);
    let (min, max) = if bounded_start == 0.0 {
        (0.0, 1.0)
    } else {
        let lo = bounded_start * 0.1;
        let hi = MAX_BLEN.min(bounded_start * 10.0).max(lo);
        (lo, hi)
    };

    let primary = run_brent_on_bracket(cost, branch, min, max, bounded_start, max_iters)?;
    if needs_bracket_rescue(bounded_start, start_cost, &primary, min, max) {
        return rescue_branch_outside_local_bracket(
            cost,
            branch,
            bounded_start,
            start_cost,
            primary,
            max_iters,
        );
    }

    Ok(primary)
}

pub(crate) struct SingleBranchOptimiser<C: TreeSearchCost> {
    pub(crate) cost: RefCell<C>,
    pub(crate) branch: NodeIdx,
}

impl<C: TreeSearchCost> CostFunction for SingleBranchOptimiser<C> {
    type Param = f64;
    type Output = f64;

    fn cost(&self, value: &f64) -> anyhow::Result<f64> {
        let value = if value.is_nan() || value.is_sign_negative() {
            0.0
        } else {
            *value
        };
        let mut tree = self.cost.borrow().tree().clone();
        tree.set_blen(&self.branch, value);
        self.cost.borrow_mut().update_tree(tree);
        Ok(-self.cost.borrow().cost())
    }

    fn parallelize(&self) -> bool {
        true
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use std::path::Path;

    use crate::alignment::MSA;
    use crate::optimisers::TreeSearchCost;
    use crate::phylo_info::{PhyloInfo, PhyloInfoBuilder as PIB};
    use crate::pip_model::{PIPCostBuilder as PIPCB, PIPModel};
    use crate::substitution_models::{
        dna_models::*, protein_models::*, QMatrix, SubstModel, SubstitutionCostBuilder as SCB,
    };

    use super::*;

    #[cfg(test)]
    fn dna_test_data() -> PhyloInfo<MSA> {
        let fldr = Path::new("./data/sim/");
        PIB::with_attrs(fldr.join("GTR/gtr.fasta"), fldr.join("wrong_tree.newick"))
            .build()
            .unwrap()
    }

    #[cfg(test)]
    fn aa_test_data() -> PhyloInfo<MSA> {
        let fldr = Path::new("./data/phyml_protein_example/");
        PIB::with_attrs(fldr.join("seqs.fasta"), fldr.join("wrong_tree.newick"))
            .build()
            .unwrap()
    }

    #[cfg(test)]
    fn single_iter_pip_template<Q: QMatrix + Default>(info: PhyloInfo<MSA>) {
        let model = PIPModel::<Q>::default();
        let c = PIPCB::new(model.clone(), info.clone()).build().unwrap();
        let init_cost = c.cost();

        let mut optimiser = BranchOptimiser::new(c.clone());
        let optimised_cost = optimiser.single_optimisation_iteration().unwrap();

        assert!(optimised_cost > init_cost);
        assert_eq!(optimised_cost, optimiser.c.cost());

        // Check that branch lengths changed, topology is the same
        let new_info = optimiser.c.info.clone();
        assert_ne!(new_info.tree.length, info.tree.length);
        assert!(new_info.tree.robinson_foulds(&info.tree) == 0);

        // Check that the cost is the same when recomputed from the new info and same model
        let new_cost = PIPCB::new(model, new_info).build().unwrap();
        assert_eq!(new_cost.cost(), optimised_cost);
    }

    #[test]
    fn single_iter_pip_dna() {
        let info = dna_test_data();
        single_iter_pip_template::<JC69>(info.clone());
        single_iter_pip_template::<K80>(info.clone());
        single_iter_pip_template::<HKY>(info.clone());
        single_iter_pip_template::<TN93>(info.clone());
        single_iter_pip_template::<GTR>(info);
    }

    #[test]
    #[cfg_attr(feature = "ci_coverage", ignore)]
    fn single_iteration_pip_aa() {
        let info = aa_test_data();
        single_iter_pip_template::<WAG>(info.clone());
        single_iter_pip_template::<BLOSUM>(info.clone());
        single_iter_pip_template::<HIVB>(info);
    }

    #[cfg(test)]
    fn single_iter_substitution_template<Q: QMatrix + Default>(info: PhyloInfo<MSA>) {
        let model = SubstModel::<Q>::default();
        let c = SCB::new(model.clone(), info.clone()).build().unwrap();
        let init_cost = c.cost();

        let mut optimiser = BranchOptimiser::new(c.clone());
        let optimised_cost = optimiser.single_optimisation_iteration().unwrap();

        assert!(optimised_cost > init_cost);
        assert_eq!(optimised_cost, optimiser.c.cost());

        // Check that branch lengths changed, topology is the same
        let new_info = optimiser.c.info.clone();
        assert_ne!(new_info.tree.length, info.tree.length);
        assert!(new_info.tree.robinson_foulds(&info.tree) == 0);

        // Check that the cost is the same when recomputed from the new info and same model
        let new_cost = SCB::new(model, new_info).build().unwrap();
        assert_eq!(new_cost.cost(), optimised_cost);
    }

    #[test]
    fn single_iteration_substitution_dna() {
        let info = dna_test_data();
        single_iter_substitution_template::<JC69>(info.clone());
        single_iter_substitution_template::<K80>(info.clone());
        single_iter_substitution_template::<HKY>(info.clone());
        single_iter_substitution_template::<TN93>(info.clone());
        single_iter_substitution_template::<GTR>(info);
    }

    #[test]
    #[cfg_attr(feature = "ci_coverage", ignore)]
    fn single_iteration_substitution_aa() {
        let info = aa_test_data();
        single_iter_substitution_template::<WAG>(info.clone());
        single_iter_substitution_template::<BLOSUM>(info.clone());
        single_iter_substitution_template::<HIVB>(info);
    }
}
