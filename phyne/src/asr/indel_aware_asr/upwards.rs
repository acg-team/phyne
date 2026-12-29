//! Shared node-first upward traversal for joint and marginal reconstruction.
use super::InferenceContext;
use super::ReconstructionMode;
use crate::tree::NodeIdx::Leaf;
use nalgebra::DMatrix;

// These are intermediate scores, not posterior probabilities. Joint parent_scores
// keep the best internal assignment; marginal parent_scores sum over assignments.

/// Intermediate log scores and optional traceback choices, indexed by node.
pub(super) struct Upward {
    /// Inside scores indexed by `(node state, site)`. Joint inference without a
    /// gap mask discards non-root matrices once their scores reach the parent.
    pub subtree_scores: Vec<DMatrix<f64>>,
    /// Scores passed to the parent, indexed by `(parent state, site)`. The root
    /// has no parent and keeps an empty matrix.
    pub(super) conditioned_scores: Vec<DMatrix<f64>>,
    /// In joint mode, the best internal child state for each parent state and
    /// site. Traceback reads these entries only within a connected component.
    pub choices: Option<Vec<DMatrix<usize>>>,
}

/// Combines linear observation likelihoods and child evidence in log space.
///
/// Marginal inference sums over child states. Joint inference maximizes over
/// internal child states and sums over compatible leaf states. A masked gap
/// passes a log score of zero for every parent state, cutting off evidence
/// from that subtree at the site.
pub(super) fn upward(
    ctx: &InferenceContext<'_>,
    observations: Vec<DMatrix<f64>>,
    mode: ReconstructionMode,
) -> Upward {
    let tree = ctx.tree;
    let root = usize::from(tree.root);
    let n_chars = observations[root].nrows();
    let n_sites = observations[root].ncols();

    // subtree_scores[idx] contains scores of the subtree rooted at node idx, for each state and site.
    let mut subtree_scores = observations;
    for values in &mut subtree_scores {
        values.apply(|p| *p = (*p).ln());
    }

    // conditioned_scores[idx] contains scores of the subtree rooted at node idx, for each state and site, conditioned on the parent state.
    // choices contains the character pick for the joint implementation
    let mut conditioned_scores = vec![DMatrix::zeros(0, 0); tree.len()];
    let mut choices = (mode == ReconstructionMode::Joint)
        .then(|| vec![DMatrix::zeros(n_chars, n_sites); tree.len()]);

    for node_idx in tree.postorder() {
        let idx = usize::from(node_idx);
        for child in tree.children(node_idx) {
            subtree_scores[idx] += &conditioned_scores[usize::from(child)];
        }
        if *node_idx == tree.root {
            continue;
        }
        let t = tree.node(node_idx).blen;
        conditioned_scores[idx] = DMatrix::from_element(n_chars, n_sites, f64::NEG_INFINITY);

        for site in 0..n_sites {
            // If there is a gap, Log(1): this subtree contributes no character evidence
            // to the parent at this site.
            if ctx.is_gap(usize::from(node_idx), site) {
                conditioned_scores[idx].column_mut(site).fill(0.0);
                continue;
            }

            let p = ctx.model.log_transition(idx, site, t);
            for parent in 0..n_chars {
                let scores =
                    (0..n_chars).map(|state| p(parent, state) + subtree_scores[idx][(state, site)]);
                if mode == ReconstructionMode::Joint && !matches!(node_idx, Leaf(_)) {
                    // for internal nodes, best values are selected
                    for (state, score) in scores.enumerate() {
                        if score > conditioned_scores[idx][(parent, site)] {
                            conditioned_scores[idx][(parent, site)] = score;
                            choices.as_mut().expect("Joint choices")[idx][(parent, site)] = state;
                        }
                    }
                } else {
                    // for marginal or leaves in joint
                    conditioned_scores[idx][(parent, site)] = log_sum_exp(scores);
                }
            }
        }
        // Joint traceback only needs choices and the root's inside scores.
        // Releasing other inside matrices keeps the shared pass memory-efficient.
        if mode == ReconstructionMode::Joint && ctx.gaps.is_none() {
            subtree_scores[idx] = DMatrix::zeros(0, 0);
        }
    }
    Upward {
        subtree_scores,
        conditioned_scores,
        choices,
    }
}

// direct computation can cause numerical underflow

pub(crate) fn log_sum_exp(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let maximum = values.clone().fold(f64::NEG_INFINITY, f64::max);

    // prevents computing neg infinity minus neg infinity (would produce nan instead of neg infinity)
    if maximum == f64::NEG_INFINITY {
        return maximum;
    }

    // ensures that the largest value is 0, thus potentially preventing underflow during calculation
    maximum + values.map(|v| (v - maximum).exp()).sum::<f64>().ln()
}
