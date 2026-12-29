use bio::io::fasta::Record;
use fixedbitset::FixedBitSet;
use hashbrown::HashMap;

use crate::alignment::{Alignment, AncestralAlignment, Sequences};
use crate::alphabets::{AMB_CHAR, GAP};
use crate::asr::AncestralSequenceReconstruction;
use crate::phylo_info::PhyloInfo;
use crate::tree::NodeIdx::{Internal, Leaf};
use crate::{aligned_seq, record};

/// Reconstructs ancestral wild card sequences, i.e. instead of the usual reconstruction that
/// returns sequences with characters of the alphabet, this just returns the presence or absence of
/// any character at a site. These are represented in an [`AncestralAlignment`] as sequences of
/// [AMB_CHAR](`crate::alphabets::AMB_CHAR`) for presence and [GAP](`crate::alphabets::GAP`)
/// for absence together with the leaf sequences.
///
/// It infers per column insertions sites to be the latest common ancestor of leaves that have a
/// character in that column, and deletion sites as nodes where there is a character
/// at the node's parent and all leaves in the subtree are gaps. The presences and absences
/// are inferred according to these indel sites.
pub struct ParsimonyPresenceAbsence {}

impl<A: Alignment, AA: AncestralAlignment> AncestralSequenceReconstruction<A, AA>
    for ParsimonyPresenceAbsence
{
    fn reconstruct_ancestral_seqs_unchecked(&self, phylo: PhyloInfo<A>) -> PhyloInfo<AA> {
        let leaf_records_by_id: HashMap<&str, &Record> = phylo
            .msa
            .seqs()
            .into_iter()
            .map(|rec| (rec.id(), rec))
            .collect();
        let mut all_records = Vec::with_capacity(phylo.tree.len());
        for leaf in phylo.tree.leaves() {
            let unaligned_record = leaf_records_by_id[leaf.id.as_str()];
            debug_assert_eq!(unaligned_record.id(), leaf.id);
            all_records.push(record!(
                &leaf.id,
                unaligned_record.desc(),
                &aligned_seq!(phylo.msa.leaf_map(&leaf.idx), unaligned_record.seq())
            ));
        }
        let alphabet = phylo.msa.seqs().alphabet();
        all_records.append(&mut get_ancestral_records(&phylo));
        let all_seqs = Sequences::with_alphabet_unchecked(all_records, alphabet);
        AA::from_aligned_with_ancestral_unchecked(all_seqs, phylo.tree)
    }
}

/// Infers ancestral presence/absence records in node-first (`nodes -> sites`) order using
/// bit-packed site masks per node:
/// - insertion location is the latest common ancestor of all non-gap leaf characters;
/// - deletion location is any node whose entire leaf subtree consists of gaps while its parent
///   carries a character.
fn get_ancestral_records<A: Alignment>(phylo: &PhyloInfo<A>) -> Vec<Record> {
    let msa_len = phylo.msa.len();
    let has_char = compute_non_empty_clade_masks(phylo, msa_len);
    let ancestral_presence = compute_ancestral_presence_masks(phylo, &has_char, msa_len);

    let num_internals = phylo.tree.len().saturating_sub(phylo.tree.n);
    let mut records = Vec::with_capacity(num_internals);
    let mut seq_buf = vec![GAP; msa_len];

    for node_idx in phylo.tree.preorder() {
        if let Internal(idx) = node_idx {
            seq_buf.fill(GAP);
            for site in ancestral_presence[*idx].ones() {
                seq_buf[site] = AMB_CHAR;
            }
            records.push(record!(phylo.tree.node_id(node_idx), None, &seq_buf));
        }
    }
    records
}

/// Computes, for each node `n` in postorder, a bitset over sites where bit `s` is set iff at
/// least one leaf in the subtree rooted at `n` has a non-gap character at site `s`.
fn compute_non_empty_clade_masks<A: Alignment>(
    phylo: &PhyloInfo<A>,
    msa_len: usize,
) -> Vec<FixedBitSet> {
    let mut has_char = vec![FixedBitSet::with_capacity(msa_len); phylo.tree.len()];
    for node_idx in phylo.tree.postorder() {
        match node_idx {
            Leaf(idx) => {
                let leaf_map = phylo.msa.leaf_map(node_idx);
                let bits = &mut has_char[*idx];
                for (site, entry) in leaf_map.iter().enumerate() {
                    if entry.is_some() {
                        bits.insert(site);
                    }
                }
            }
            Internal(idx) => {
                let children = &phylo.tree.node(node_idx).children;
                let mut clade_bits = FixedBitSet::with_capacity(msa_len);
                for child in children {
                    clade_bits.union_with(&has_char[usize::from(*child)]);
                }
                has_char[*idx] = clade_bits;
            }
        }
    }
    has_char
}

/// Computes, for each internal node in preorder, a bitset over sites indicating character
/// presence: a site is present at an internal node iff at least two child subtrees contain a
/// character, or its parent carries a character and at least one child subtree contains a
/// character.
fn compute_ancestral_presence_masks<A: Alignment>(
    phylo: &PhyloInfo<A>,
    has_char: &[FixedBitSet],
    msa_len: usize,
) -> Vec<FixedBitSet> {
    let mut ancestral_presence = vec![FixedBitSet::with_capacity(0); phylo.tree.len()];
    for node_idx in phylo.tree.preorder() {
        if let Internal(idx) = node_idx {
            let node = phylo.tree.node(node_idx);
            let mut current = at_least_two_children_mask(&node.children, has_char, msa_len);
            if let Some(parent_idx) = node.parent {
                let mut inherited = ancestral_presence[usize::from(parent_idx)].clone();
                inherited.intersect_with(&has_char[*idx]);
                current.union_with(&inherited);
            }
            ancestral_presence[*idx] = current;
        }
    }
    ancestral_presence
}

/// Returns a bitset of sites where at least two children in `children` have a non-empty clade.
fn at_least_two_children_mask(
    children: &[crate::tree::NodeIdx],
    has_char: &[FixedBitSet],
    msa_len: usize,
) -> FixedBitSet {
    if children.len() == 2 {
        let mut both = has_char[usize::from(children[0])].clone();
        both.intersect_with(&has_char[usize::from(children[1])]);
        return both;
    }
    let mut seen_once = FixedBitSet::with_capacity(msa_len);
    let mut seen_twice = FixedBitSet::with_capacity(msa_len);
    for child in children {
        let child_bits = &has_char[usize::from(*child)];
        let mut overlap = seen_once.clone();
        overlap.intersect_with(child_bits);
        seen_twice.union_with(&overlap);
        seen_once.union_with(child_bits);
    }
    seen_twice
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod tests;
