use crate::alignment::{Alignment, Mapping};
use crate::phylo_info::PhyloInfo;
use crate::tree::NodeIdx::Leaf;

use crate::asr::indel_aware_asr::upwards::{log_sum_exp, Upward};

pub(super) fn downwards<A: Alignment>(
    phylo: &PhyloInfo<A>,
    prior: &[f64],
    gaps: Option<&Vec<&Mapping>>,
    upward: Upward,
) -> (Vec<Vec<usize>>, f64) {
    let tree = &phylo.tree;
    let n_char = prior.len();
    let n_sites = phylo.msa.len();

    // leaf states will remain empty, to be reconstructed from the original sequences later
    let mut ideal_chars = vec![Vec::new(); tree.len()];
    for node in tree.internals() {
        ideal_chars[usize::from(node.idx)] = vec![0usize; n_sites];
    }

    let mut total_score = 0.0;

    let is_gap = |node: usize, site: usize| gaps.is_some_and(|maps| maps[node][site].is_none());
    let choices = upward.choices.as_ref().expect("Joint pass stores choices");

    for node_idx in tree.preorder() {
        let idx = usize::from(node_idx);
        let parent = tree.parent(node_idx).map(usize::from);

        for site in 0..n_sites {
            // An absent character has no letter to reconstruct.
            if is_gap(idx, site) {
                continue;
            }

            // A present node starts a new component if it is the tree root
            // or its parent has no character at this site.
            let starts_component = match parent {
                None => true,
                Some(parent) => is_gap(parent, site),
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
