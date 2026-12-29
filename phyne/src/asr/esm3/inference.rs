//! Site-dependent equal-input inference on Phyne's public tree and MASA types.
use super::{Profile, ReconstructionMode};
use crate::alignment::{Alignment, AncestralAlignment, Sequences, MASA};
use crate::alphabets::{AMINOACIDS, GAP};
use crate::phylo_info::PhyloInfo;
use crate::tree::NodeIdx::{Internal, Leaf};
use crate::{bail, Record, Result};

/// The same off-diagonal probability applies to every source except the destination itself.
struct Edge {
    diagonal: Profile,
    other: Profile,
}

impl Edge {
    fn new(pi: &Profile, length: f64) -> Self {
        let stay = (-length).exp();
        let refresh = -(-length).exp_m1();
        Self {
            diagonal: pi.map(|p| (stay + refresh * p).ln()),
            other: pi.map(|p| (refresh * p).ln()),
        }
    }

    fn log_p(&self, i: usize, j: usize) -> f64 {
        if i == j {
            self.diagonal[j]
        } else {
            self.other[j]
        }
    }
}

/// Keep the first state in a tie, as in Phyne's fixed-model decoders.
fn best(scores: &Profile) -> usize {
    (1..20).fold(0, |i, j| if scores[j] > scores[i] { j } else { i })
}

fn log_sum(scores: Profile) -> f64 {
    let high = scores[best(&scores)];
    if high == f64::NEG_INFINITY {
        return high;
    }
    high + scores.iter().map(|x| (x - high).exp()).sum::<f64>().ln()
}

/// Compute log likelihoods postorder. In preorder, propagate either the chosen
/// parent state (joint) or the outside likelihood (marginal).
pub(super) fn from_profiles(
    phylo: PhyloInfo<MASA>,
    profiles: &[Vec<Profile>],
    mode: ReconstructionMode,
    aware: bool,
) -> Result<PhyloInfo<MASA>> {
    let tree = &phylo.tree;
    let width = phylo.msa.len();
    let prior = |v: usize, s: usize| &profiles[if profiles.len() == 1 { 0 } else { v }][s];
    let maps: Vec<_> = tree
        .iter()
        .map(|node| match node.idx {
            Leaf(_) => phylo.msa.leaf_map(&node.idx),
            Internal(_) => phylo.msa.ancestral_map(&node.idx),
        })
        .collect();
    let gap = |v: usize, s: usize| aware && maps[v][s].is_none();
    let joint = mode == ReconstructionMode::Joint;
    let mut inside = vec![vec![[0.0; 20]; width]; tree.len()];
    let mut message = inside.clone();
    for idx in tree.postorder() {
        let v = usize::from(idx);
        let node = tree.node(idx);
        let tip = matches!(idx, Leaf(_)).then(|| phylo.msa.seqs().record_by_id(&node.id));
        for s in 0..width {
            if gap(v, s) {
                continue;
            }
            let mut score = [0.0; 20];
            if let Some(tip) = tip {
                if let Some(pos) = maps[v][s] {
                    let a = tip.seq()[pos].to_ascii_uppercase();
                    score = std::array::from_fn(|i| {
                        if a == AMINOACIDS[i] {
                            0.0
                        } else {
                            f64::NEG_INFINITY
                        }
                    });
                }
            } else {
                for child in &node.children {
                    for (x, y) in score.iter_mut().zip(message[usize::from(child)][s]) {
                        *x += y;
                    }
                }
            }
            inside[v][s] = score;
            if node.parent.is_some_and(|p| !gap(usize::from(p), s)) {
                let edge = Edge::new(prior(v, s), node.blen);
                message[v][s] = std::array::from_fn(|i| {
                    let terms = std::array::from_fn(|j| edge.log_p(i, j) + score[j]);
                    if joint && tip.is_none() {
                        terms[best(&terms)]
                    } else {
                        log_sum(terms)
                    }
                });
            }
        }
    }

    let mut states = vec![vec![0; width]; tree.len()];
    // Reuse each node's inside buffer for outside scores after selecting its state.
    let mut ancestors = Vec::new();
    for idx in tree.preorder() {
        let v = usize::from(idx);
        let node = tree.node(idx);
        let mut row = vec![GAP; width];
        for (s, residue) in row.iter_mut().enumerate() {
            if gap(v, s) {
                continue;
            }
            let parent = node.parent.map(usize::from).filter(|&p| !gap(p, s));
            let outside = if let Some(p) = parent {
                if matches!(idx, Leaf(_)) {
                    continue;
                }
                let edge = Edge::new(prior(v, s), node.blen);
                if joint {
                    std::array::from_fn(|j| edge.log_p(states[p][s], j))
                } else {
                    let sibling = usize::from(tree.sibling(idx).expect("binary tree"));
                    let context: Profile =
                        std::array::from_fn(|i| inside[p][s][i] + message[sibling][s][i]);
                    std::array::from_fn(|j| {
                        log_sum(std::array::from_fn(|i| context[i] + edge.log_p(i, j)))
                    })
                }
            } else {
                prior(v, s).map(f64::ln)
            };
            let scores = std::array::from_fn(|i| outside[i] + inside[v][s][i]);
            let state = best(&scores);
            if !scores[state].is_finite() {
                bail!(
                    Asr,
                    "impossible observations at node {}, column {}",
                    node.id,
                    s + 1
                );
            }
            states[v][s] = state;
            inside[v][s] = outside;
            if maps[v][s].is_some() {
                *residue = AMINOACIDS[state];
            }
        }
        if matches!(idx, Internal(_)) {
            let original = phylo.msa.ancestral_seqs().record_by_id(&node.id);
            ancestors.push(Record::with_attrs(&node.id, original.desc(), &row));
        }
    }
    let seqs = Sequences::with_alphabet(ancestors, phylo.msa.alphabet())?;
    MASA::from_msa_with_ancestral(phylo, seqs)
}
