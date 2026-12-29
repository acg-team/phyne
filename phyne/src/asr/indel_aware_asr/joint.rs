//! Preorder traceback of the best joint assignment of ancestral letters.
use crate::tree::NodeIdx::Leaf;

use super::InferenceContext;
use crate::asr::indel_aware_asr::upwards::{log_sum_exp, Upward};

/// Returns internal state indices by node and site, together with the log
/// probability of the observations and the selected internal states.
///
/// Each component starts with the prior and its root’s inside scores. An
/// isolated leaf contributes the sum over compatible states. Other internal
/// nodes follow the choice recorded for their parent state. Ties favour the
/// lowest index. Leaves have empty vectors and masked sites retain zero.
pub(super) fn downwards(ctx: &InferenceContext<'_>, upward: Upward) -> (Vec<Vec<usize>>, f64) {
    let tree = ctx.tree;
    let n_char = ctx.model.states();
    let n_sites = upward.subtree_scores[usize::from(tree.root)].ncols();

    // leaf states will remain empty, to be reconstructed from the original sequences later
    let mut ideal_chars = vec![Vec::new(); tree.len()];
    for node in tree.internals() {
        ideal_chars[usize::from(node.idx)] = vec![0usize; n_sites];
    }

    let mut total_score = 0.0;
    let choices = upward.choices.as_ref().expect("Joint pass stores choices");

    for node_idx in tree.preorder() {
        let idx = usize::from(node_idx);
        let parent = tree.parent(node_idx).map(usize::from);

        for site in 0..n_sites {
            // An absent character has no letter to reconstruct.
            if ctx.is_gap(idx, site) {
                continue;
            }

            // A present node starts a new component if it is the tree root
            // or its parent has no character at this site.
            let starts_component = match parent {
                None => true,
                Some(parent) => ctx.is_gap(parent, site),
            };

            if starts_component {
                let prior = ctx.model.prior(idx, site);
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
