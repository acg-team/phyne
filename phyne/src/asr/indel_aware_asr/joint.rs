use crate::alignment::{Alignment, AncestralAlignment};
use crate::evolutionary_models::ProbabilityMatrix;
use crate::phylo_info::PhyloInfo;
use crate::tree::NodeIdx;
use crate::tree::NodeIdx::Leaf;
use nalgebra::DMatrix;

use crate::asr::indel_aware_asr::upwards::{log_sum_exp, upward};
use crate::asr::indel_aware_asr::ReconstructionMode;

pub(super) fn infer<AA: AncestralAlignment>(
    phylo: &PhyloInfo<AA>,
    prior: &[f64],
    transitions: &[ProbabilityMatrix],
    observations: Vec<DMatrix<f64>>,
    respect_gaps: bool,
) -> (Vec<Vec<usize>>, f64) {
    let tree = &phylo.tree;
    let root = usize::from(tree.root);
    let n_char = prior.len();
    let n_sites = observations[root].ncols();

    let mut ideal_chars = vec![vec![0usize; n_sites]; tree.len()];
    let mut total_score = 0.0;

    // assign leaf states, if ambiguous will use first state.
    // TODO: figure out if this makes sense
    for idx in tree.internals().len()..observations.len() {
        ideal_chars[idx] = observations[idx]
            .column_iter()
            .map(|column| column.imax())
            .collect();
    }

    //upward pass, only root scores and characters are stored for the joint implementation
    let upward = upward(
        phylo,
        observations,
        transitions,
        ReconstructionMode::Joint,
        respect_gaps,
    );
    let choices = upward.choices.as_ref().expect("Joint pass stores choices");

    let is_gap = |node: &NodeIdx, site: usize| {
        respect_gaps
            && match node {
                NodeIdx::Leaf(_) => phylo.msa.leaf_map(&node)[site].is_none(),
                NodeIdx::Internal(_) => phylo.msa.ancestral_map(&node)[site].is_none(),
            }
    };

    for node_idx in tree.preorder() {
        let idx = usize::from(node_idx);
        let parent = tree.parent(node_idx).map(usize::from);

        for site in 0..n_sites {
            // An absent character has no letter to reconstruct.
            if is_gap(node_idx, site) {
                continue;
            }
            // A present node starts a new component if it is the tree root
            // or its parent has no character at this site.
            let starts_component = match parent {
                None => true,
                Some(parent) => is_gap(&tree.parent(node_idx).unwrap(), site),
            };

            if starts_component {
                let scores = (0..n_char)
                    .map(|state| prior[state].ln() + upward.subtree_scores[idx][(state, site)]);

                if matches!(node_idx, Leaf(_)) {
                    // Preserve the observed leaf; sum compatible leaf states.
                    total_score += log_sum_exp(scores);
                } else {
                    let mut best = f64::NEG_INFINITY;

                    for (state, score) in scores.enumerate() {
                        if score > best {
                            best = score;
                            ideal_chars[idx][site] = state;
                        }
                    }

                    total_score += best;
                }
            } else if !matches!(node_idx, Leaf(_)) {
                let parent = parent.expect("Non-root node needs a parent");
                let parent_state = ideal_chars[parent][site];

                ideal_chars[idx][site] = choices[idx][(parent_state, site)];
            }
        }
    }
    (ideal_chars, total_score)
}
