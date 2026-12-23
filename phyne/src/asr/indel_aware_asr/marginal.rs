use super::InferenceContext;
use crate::asr::indel_aware_asr::upwards::{log_sum_exp, Upward};
use crate::evolutionary_models::ProbabilityMatrix;
use crate::tree::Tree;
use nalgebra::DMatrix;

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
    /// Leaf sites will remain empty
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

pub(super) fn downwards(ctx: &InferenceContext<'_>, upward: Upward) -> MarginalReconstruction {
    let conditioned_scores = upward.conditioned_scores;
    let mut subtree_scores = upward.subtree_scores;
    let tree = ctx.tree;
    let transitions = ctx.transitions;
    let n_chars = ctx.prior.len();
    let root = usize::from(tree.root);
    let n_sites = subtree_scores[root].ncols();
    let log_prior: Vec<f64> = ctx.prior.iter().map(|p| p.ln()).collect();

    let mut outside = vec![DMatrix::from_element(n_chars, n_sites, f64::NEG_INFINITY); tree.len()];

    // The tree root starts a component wherever a state is present.
    for site in 0..n_sites {
        if !ctx.is_gap(root, site) {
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

            for site in 0..n_sites {
                if ctx.is_gap(child, site) {
                    continue;
                }

                if ctx.is_gap(parent, site) {
                    // This child starts a new component.
                    outside[child].column_mut(site).copy_from_slice(&log_prior);
                    continue;
                }

                for child_state in 0..n_chars {
                    outside[child][(child_state, site)] =
                        log_sum_exp((0..n_chars).map(|parent_state| {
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
