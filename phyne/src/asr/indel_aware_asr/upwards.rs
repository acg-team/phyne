//! Shared node-first upward traversal for joint and marginal reconstruction.
use super::ReconstructionMode;
use crate::alignment::{Alignment, AncestralAlignment};
use crate::evolutionary_models::ProbabilityMatrix;
use crate::phylo_info::PhyloInfo;
use crate::tree::{NodeIdx, NodeIdx::Leaf};
use nalgebra::DMatrix;

// These are intermediate scores, not posterior probabilities. Joint parent_scores
// keep the best internal assignment; marginal parent_scores sum over assignments.
pub(super) struct Upward {
    pub subtree_scores: Vec<DMatrix<f64>>,
    pub(super) conditioned_scores: Vec<DMatrix<f64>>,
    pub choices: Option<Vec<DMatrix<usize>>>,
}

pub(super) fn upward<AA: AncestralAlignment>(
    phylo: &PhyloInfo<AA>,
    observations: Vec<DMatrix<f64>>,
    transitions: &[ProbabilityMatrix],
    mode: ReconstructionMode,
    respect_gaps: bool,
) -> Upward {
    let tree = &phylo.tree;
    let root = usize::from(tree.root);
    let k = observations[root].nrows();
    let sites = observations[root].ncols();

    // subtree_scores[idx] contains scores of the subtree rooted at node idx, for each state and site.
    let mut subtree_scores = observations;
    for values in &mut subtree_scores {
        values.apply(|p| *p = (*p).ln());
    }

    // conditioned_scores[idx] contains scores of the subtree rooted at node idx, for each state and site, conditioned on the parent state.
    // choices contains the character pick for the joint implementation
    let mut conditioned_scores = vec![DMatrix::zeros(0, 0); tree.len()];
    let mut choices =
        (mode == ReconstructionMode::Joint).then(|| vec![DMatrix::zeros(k, sites); tree.len()]);

    let is_gap = |node: &NodeIdx, site: usize| {
        respect_gaps
            && match node {
                NodeIdx::Leaf(_) => phylo.msa.leaf_map(&node)[site].is_none(),
                NodeIdx::Internal(_) => phylo.msa.ancestral_map(&node)[site].is_none(),
            }
    };
    for node_idx in tree.postorder() {
        let idx = usize::from(node_idx);
        for child in tree.children(node_idx) {
            subtree_scores[idx] += &conditioned_scores[usize::from(child)];
        }
        if *node_idx == tree.root {
            continue;
        }
        let p = &transitions[idx];
        conditioned_scores[idx] = DMatrix::from_element(k, sites, f64::NEG_INFINITY);

        for site in 0..sites {
            // If there is a gap, Log(1): this subtree contributes no character evidence
            // to the parent at this site.
            if is_gap(node_idx, site) {
                conditioned_scores[idx].column_mut(site).fill(0.0);
                continue;
            }

            for parent in 0..k {
                let scores =
                    (0..k).map(|state| p[(parent, state)] + subtree_scores[idx][(state, site)]);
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
        if mode == ReconstructionMode::Joint && respect_gaps {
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
