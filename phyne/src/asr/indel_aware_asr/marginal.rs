use nalgebra::DMatrix;

use crate::alignment::{Alignment, Mapping};
use crate::asr::indel_aware_asr::upwards::{log_sum_exp, upward, Upward};
use crate::asr::indel_aware_asr::ReconstructionMode;
use crate::evolutionary_models::ProbabilityMatrix;
use crate::phylo_info::PhyloInfo;

#[derive(Debug)]
pub struct MarginalReconstruction {
    /// Indexed by node index, then `(state, site)`. Each column sums to one.
    /// For letters these are conditional on the substitution model
    pub probabilities: Vec<ProbabilityMatrix>,
    /// Log likelihood of the observations, summing over states at every node.
    pub log_likelihood: f64,
}

impl MarginalReconstruction {
    /// Returns the most probable state at each node and site.
    /// Exact ties are resolved in favour of the lowest state index.
    pub fn assign_states(&self) -> Vec<Vec<usize>> {
        self.probabilities
            .iter()
            .map(|p| {
                p.column_iter()
                    .map(|column| {
                        let mut best = 0;
                        for state in 1..column.len() {
                            if column[state] > column[best] {
                                best = state;
                            }
                        }
                        best
                    })
                    .collect()
            })
            .collect()
    }
}

pub(super) fn infer<A: Alignment>(
    phylo: &PhyloInfo<A>,
    prior: &[f64],
    transitions: &[ProbabilityMatrix],
    observations: Vec<DMatrix<f64>>,
    gaps: Option<&Vec<&Mapping>>,
) -> MarginalReconstruction {
    let tree = &phylo.tree;
    let k = prior.len();
    let sites = observations[usize::from(tree.root)].ncols();
    let Upward {
        mut subtree_scores,
        conditioned_scores,
        ..
    } = upward(
        tree,
        observations,
        transitions,
        ReconstructionMode::Marginal,
        gaps,
    );

    let root = usize::from(tree.root);
    let log_prior: Vec<f64> = prior.iter().map(|p| p.ln()).collect();

    let is_gap = |node: usize, site: usize| gaps.is_some_and(|maps| maps[node][site].is_none());

    let mut outside = vec![DMatrix::from_element(k, sites, f64::NEG_INFINITY); tree.len()];

    // The tree root starts a component wherever a state is present.
    for site in 0..sites {
        if !is_gap(root, site) {
            outside[root].column_mut(site).copy_from_slice(&log_prior);
        }
    }

    // Calculate outside scores, restarting below gaps.
    for node_idx in tree.preorder() {
        let parent = usize::from(node_idx);
        let children = tree.children(node_idx);

        if children.is_empty() {
            continue;
        }

        let left = usize::from(&children[0]);
        let right = usize::from(&children[1]);

        for (child, sibling) in [(left, right), (right, left)] {
            let p = &transitions[child];
            let context = &outside[parent] + &conditioned_scores[sibling];

            for site in 0..sites {
                if is_gap(child, site) {
                    continue;
                }

                if is_gap(parent, site) {
                    // This child starts a new component.
                    outside[child].column_mut(site).copy_from_slice(&log_prior);
                    continue;
                }

                for child_state in 0..k {
                    outside[child][(child_state, site)] = log_sum_exp((0..k).map(|parent_state| {
                        context[(parent_state, site)] + p[(parent_state, child_state)]
                    }));
                }
            }
        }
    }

    let mut log_likelihood = 0.0;

    for node_idx in tree.preorder() {
        let idx = usize::from(node_idx);
        let parent = tree.parent(node_idx).map(usize::from);

        // Combine evidence from parent, sibling and itself
        subtree_scores[idx] += &outside[idx];

        for site in 0..sites {
            if is_gap(idx, site) {
                // No letter distribution at an absent position.
                subtree_scores[idx].column_mut(site).fill(0.0);
                continue;
            }

            let normalizer = log_sum_exp(subtree_scores[idx].column(site).iter().copied());

            let starts_component = match parent {
                None => true,
                Some(parent) => is_gap(parent, site),
            };

            if starts_component {
                log_likelihood += normalizer;
            }

            subtree_scores[idx]
                .column_mut(site)
                .apply(|value| *value = (*value - normalizer).exp());
        }
    }

    MarginalReconstruction {
        probabilities: subtree_scores,
        log_likelihood,
    }
}
