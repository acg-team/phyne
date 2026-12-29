//! Marginal inference for aligned letters and binary gap events.
//!
//! Each column represents one alignment site or one distinct gap event,
//! depending on the observations supplied to the upward pass.

use super::InferenceContext;
use crate::asr::indel_aware_asr::upwards::{log_sum_exp, Upward};
use crate::evolutionary_models::ProbabilityMatrix;
use crate::tree::Tree;
use nalgebra::DMatrix;

/// Posterior state distributions and the log likelihood of the observations.
#[derive(Debug)]
pub struct MarginalReconstruction {
    /// Indexed by node index, then `(state, site)`.
    /// Non-gap columns sum to one; gap columns contain only zeros.
    /// Letter probabilities are conditional on the substitution model.
    pub probabilities: Vec<ProbabilityMatrix>,
    /// Natural log likelihood summed once per connected component per column.
    pub log_likelihood: f64,
}

impl MarginalReconstruction {
    /// Selects the most probable state independently for each internal node and column.
    ///
    /// Use the tree that produced these matrices. Leaf vectors are empty. Ties
    /// favour the lowest index, so an all-zero masked column returns zero as a
    /// placeholder. Use the mapping to distinguish gaps from genuine state zero.
    pub fn assign_states(&self, tree: &Tree) -> Vec<Vec<usize>> {
        let mut states = vec![Vec::new(); tree.len()];

        for node in tree.internals() {
            let idx = usize::from(node.idx);

            states[idx] = self.probabilities[idx]
                .column_iter()
                .map(|column| {
                    let mut best = 0;
                    for state in 1..column.len() {
                        if column[state] > column[best] {
                            best = state;
                        }
                    }
                    best
                })
                .collect();
        }

        states
    }
}

/// Combines a marginal upward pass with evidence from outside each subtree.
pub(super) fn downwards(ctx: &InferenceContext<'_>, upward: Upward) -> MarginalReconstruction {
    let root = usize::from(ctx.tree.root);
    let n_sites = upward.subtree_scores[root].ncols();

    let outside = calculate_outside_scores(ctx, &upward.conditioned_scores, n_sites);

    normalize_marginals(ctx, upward.subtree_scores, &outside, n_sites)
}

/// Propagates outside log scores in preorder on a bifurcating tree.
///
/// At a component root the outside score is the log prior. Elsewhere, sum
/// over parent states using the parent’s outside score, the sibling’s evidence
/// and the transition to the child. Masked positions remain at negative infinity.
fn calculate_outside_scores(
    ctx: &InferenceContext<'_>,
    conditioned_scores: &[ProbabilityMatrix],
    n_sites: usize,
) -> Vec<ProbabilityMatrix> {
    let tree = ctx.tree;
    let root = usize::from(tree.root);
    let n_chars = ctx.model.states();

    let mut outside = vec![DMatrix::from_element(n_chars, n_sites, f64::NEG_INFINITY); tree.len()];

    // The root starts a component wherever a state is present.
    for site in 0..n_sites {
        if !ctx.is_gap(root, site) {
            outside[root]
                .column_mut(site)
                .copy_from_slice(ctx.model.prior(root, site));
            outside[root].column_mut(site).apply(|x| *x = x.ln());
        }
    }

    for node_idx in tree.preorder() {
        let parent = usize::from(node_idx);
        let children = tree.children(node_idx);

        if children.is_empty() {
            continue;
        }

        let left = children[0];
        let right = children[1];

        for (child, sibling) in [(left, right), (right, left)] {
            let t = tree.node(&child).blen;
            let child = usize::from(child);
            let sibling = usize::from(sibling);
            let context = &outside[parent] + &conditioned_scores[sibling];

            for site in 0..n_sites {
                if ctx.is_gap(child, site) {
                    continue;
                }

                if ctx.is_gap(parent, site) {
                    // The child starts a new component.
                    outside[child]
                        .column_mut(site)
                        .copy_from_slice(ctx.model.prior(child, site));
                    outside[child].column_mut(site).apply(|x| *x = x.ln());
                    continue;
                }

                let p = ctx.model.log_transition(child, site, t);
                for child_state in 0..n_chars {
                    outside[child][(child_state, site)] =
                        log_sum_exp((0..n_chars).map(|parent_state| {
                            context[(parent_state, site)] + p(parent_state, child_state)
                        }));
                }
            }
        }
    }

    outside
}

/// Converts inside plus outside log scores to posterior probabilities in place.
///
/// Every node in a component has the same log normalizer at a given site.
/// Counting it only at the component root avoids duplicating evidence.
/// Normalization assumes positive likelihood for each observed component.
fn normalize_marginals(
    ctx: &InferenceContext<'_>,
    mut subtree_scores: Vec<ProbabilityMatrix>,
    outside: &[ProbabilityMatrix],
    n_sites: usize,
) -> MarginalReconstruction {
    let mut log_likelihood = 0.0;

    for node_idx in ctx.tree.preorder() {
        let idx = usize::from(node_idx);
        let parent = ctx.tree.parent(node_idx).map(usize::from);

        // Combine evidence from parent, sibling and itself
        subtree_scores[idx] += &outside[idx];

        for site in 0..n_sites {
            if ctx.is_gap(idx, site) {
                // No letter distribution at an absent position.
                subtree_scores[idx].column_mut(site).fill(0.0);
                continue;
            }

            let normalizer = log_sum_exp(subtree_scores[idx].column(site).iter().copied());

            let starts_component = match parent {
                None => true,
                Some(parent) => ctx.is_gap(parent, site),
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
