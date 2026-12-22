use nalgebra::DMatrix;

use crate::alignment::AncestralAlignment;
use crate::asr::indel_aware_asr::upwards::{log_sum_exp, upward, Upward};
use crate::asr::indel_aware_asr::ReconstructionMode;
use crate::evolutionary_models::ProbabilityMatrix;
use crate::phylo_info::PhyloInfo;
use crate::tree::NodeIdx;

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

pub(super) fn infer<AA: AncestralAlignment>(
    phylo: &PhyloInfo<AA>,
    prior: &[f64],
    transitions: &[ProbabilityMatrix],
    observations: Vec<DMatrix<f64>>,
    respect_gaps: bool,
) -> MarginalReconstruction {
    let tree = &phylo.tree;
    let k = prior.len();
    let sites = observations[usize::from(tree.root)].ncols();
    let Upward {
        mut subtree_scores,
        conditioned_scores,
        ..
    } = upward(
        phylo,
        observations,
        transitions,
        ReconstructionMode::Marginal,
        respect_gaps,
    );

    let root = usize::from(tree.root);
    let log_prior: Vec<f64> = prior.iter().map(|p| p.ln()).collect();

    let mut outside = vec![DMatrix::from_element(k, sites, f64::NEG_INFINITY); tree.len()];

    let is_gap = |node: &NodeIdx, site: usize| {
        respect_gaps
            && match node {
                NodeIdx::Leaf(_) => phylo.msa.leaf_map(&node)[site].is_none(),
                NodeIdx::Internal(_) => phylo.msa.ancestral_map(&node)[site].is_none(),
            }
    };

    // The tree root starts a component wherever a state is present.
    for site in 0..sites {
        if !is_gap(&tree.root, site) {
            outside[root].column_mut(site).copy_from_slice(&log_prior);
        }
    }

    // Calculate outside scores, restarting below gaps.
    for node_idx in tree.preorder() {
        let children = tree.children(node_idx);
        let idx_parent = usize::from(node_idx);
        if children.is_empty() {
            continue;
        }

        let left = &children[0];
        let right = &children[1];

        for (child, sibling) in [(left, right), (right, left)] {
            let idx_child = usize::from(child);

            let idx_sibling = usize::from(sibling);
            let p = &transitions[idx_child];
            let context = &outside[idx_parent] + &conditioned_scores[idx_sibling];

            for site in 0..sites {
                if is_gap(child, site) {
                    continue;
                }

                if is_gap(node_idx, site) {
                    // This child starts a new component.
                    outside[idx_child]
                        .column_mut(site)
                        .copy_from_slice(&log_prior);
                    continue;
                }

                for child_state in 0..k {
                    outside[idx_child][(child_state, site)] =
                        log_sum_exp((0..k).map(|parent_state| {
                            context[(parent_state, site)] + p[(parent_state, child_state)]
                        }));
                }
            }
        }
    }

    let mut log_likelihood = 0.0;

    for node_idx in tree.preorder() {
        let idx = usize::from(node_idx);
        let parent = &tree.parent(node_idx);

        // Combine evidence from parent, sibling and itself
        subtree_scores[idx] += &outside[idx];

        for site in 0..sites {
            if is_gap(node_idx, site) {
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
