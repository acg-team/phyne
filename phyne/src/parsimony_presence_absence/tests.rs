use crate::alignment::{Alignment, AncestralAlignment, Sequences, MASA, MSA};
use crate::asr::AncestralSequenceReconstruction;
use crate::parsimony_presence_absence::ParsimonyPresenceAbsence;
use crate::phylo_info::PhyloInfo;
use crate::tree::NodeIdx::{Internal, Leaf};
use crate::{align, record_wo_desc as record, tree};

#[cfg(test)]
fn aligned_seqs_with_ancestors() -> Sequences {
    aligned_seqs_with_ancestors_subset(&["A0", "B1", "C2", "D3", "E4", "I5", "I6", "I7", "R8"])
}

#[cfg(test)]
fn aligned_seqs_with_ancestors_subset(ids: &[&str]) -> Sequences {
    Sequences::new_unchecked(
        [
            record!("A0", b"AA--AAA"),
            record!("B1", b"--A--AA"),
            record!("C2", b"-A-A-A-"),
            record!("D3", b"--A-A--"),
            record!("E4", b"---A---"),
            record!("I5", b"-XX-XXX"), // parent of A0 and B1
            record!("I6", b"--XXX--"), // parent of D3 and E4
            record!("I7", b"-XXXXX-"), // parent of C2 and I6
            record!("R8", b"-XX-XX-"), // parent of I5 and I7
        ]
        .into_iter()
        .filter(|rec| ids.contains(&rec.id()))
        .collect(),
    )
}

#[test]
fn parsimony_presence_absence() {
    // arrange
    let tree = tree!("((A0:1.0, B1:1.0) I5:1.0,(C2:1.0,(D3:1.0, E4:1.0) I6:1.0) I7:1.0) R8:1.0;");
    let aligned_s = aligned_seqs_with_ancestors_subset(&["A0", "B1", "C2", "D3", "E4"]);
    let all_seqs = aligned_seqs_with_ancestors();
    let phylo = MSA::from_aligned(aligned_s.clone(), tree).unwrap();
    let asr = ParsimonyPresenceAbsence {};

    // act
    let ancestral_phylo: PhyloInfo<MASA> = asr.reconstruct_ancestral_seqs(phylo).unwrap();
    let ancestral_msa_len = ancestral_phylo.msa.len();

    // assert
    for node_idx in ancestral_phylo.tree.postorder() {
        let true_map = &align!(all_seqs
            .record_by_id(&ancestral_phylo.tree.node(node_idx).id)
            .seq());
        let msa_map = match node_idx {
            Leaf(_) => ancestral_phylo.msa.leaf_map(node_idx),
            Internal(_) => ancestral_phylo.msa.ancestral_map(node_idx),
        };
        assert_eq!(msa_map, true_map);
    }
    let leaf_seqs = ancestral_phylo.msa.seqs();
    let true_leaf_seqs =
        aligned_seqs_with_ancestors_subset(&["A0", "B1", "C2", "D3", "E4"]).into_gapless();
    assert_eq!(leaf_seqs.s, true_leaf_seqs.s);
    let ancestral_seqs = ancestral_phylo.msa.ancestral_seqs();
    let true_ancestral_seqs =
        aligned_seqs_with_ancestors_subset(&["I5", "I6", "I7", "R8"]).into_gapless();
    assert_eq!(ancestral_seqs.s, true_ancestral_seqs.s);
    assert_eq!(ancestral_msa_len, 7);
    assert_eq!(ancestral_phylo.msa.seq_count(), 5);
}

#[test]
fn parsimony_presence_absence_multi_word_and_dollo() {
    // >64 sites so FixedBitSet exercises multi-word bitwise operations, plus verify Dollo invariant
    let tree = tree!(
        "(((A0:1.0,B1:1.0)I0:1.0,(C2:1.0,D3:1.0)I1:1.0)I2:1.0,((E4:1.0,F5:1.0)I3:1.0,G6:1.0)I4:1.0)R:1.0;"
    );
    let len = 137;
    let leaves = ["A0", "B1", "C2", "D3", "E4", "F5", "G6"];
    let records = leaves
        .iter()
        .enumerate()
        .map(|(leaf_i, &id)| {
            let seq: Vec<u8> = (0..len)
                .map(|site| {
                    // Exercise all combinations: singletons, clade pairs, deep spans, and deletions
                    if (site + leaf_i) % 5 == 0 || (site % 11 == leaf_i) {
                        b'A'
                    } else {
                        b'-'
                    }
                })
                .collect();
            record!(id, &seq)
        })
        .collect();
    let phylo = MSA::from_aligned(Sequences::new_unchecked(records), tree).unwrap();
    let expected_len = phylo.msa.len();
    assert!(expected_len > 64);

    let asr = ParsimonyPresenceAbsence {};
    let masa: PhyloInfo<MASA> = asr.reconstruct_ancestral_seqs(phylo.clone()).unwrap();
    assert_eq!(masa.msa.len(), expected_len);
    assert!(masa.check_dollos_constraint().is_ok());

    // Reference site-by-site oracle check across every node and column
    for site in 0..expected_len {
        let mut ref_has_char = vec![false; masa.tree.len()];
        for node_idx in masa.tree.postorder() {
            match node_idx {
                Leaf(idx) => {
                    ref_has_char[*idx] = phylo.msa.leaf_map(node_idx)[site].is_some();
                }
                Internal(idx) => {
                    let ch = &masa.tree.node(node_idx).children;
                    ref_has_char[*idx] =
                        ref_has_char[usize::from(ch[0])] || ref_has_char[usize::from(ch[1])];
                }
            }
        }
        let mut ref_anc = vec![false; masa.tree.len()];
        for node_idx in masa.tree.preorder() {
            if let Internal(idx) = node_idx {
                let ch = &masa.tree.node(node_idx).children;
                let both_chars =
                    ref_has_char[usize::from(ch[0])] && ref_has_char[usize::from(ch[1])];
                let both_gap =
                    !ref_has_char[usize::from(ch[0])] && !ref_has_char[usize::from(ch[1])];
                let parent_char = masa
                    .tree
                    .node(node_idx)
                    .parent
                    .is_some_and(|p| ref_anc[usize::from(p)]);
                ref_anc[*idx] = (both_chars || parent_char) && !both_gap;
                assert_eq!(
                    masa.msa.ancestral_map(node_idx)[site].is_some(),
                    ref_anc[*idx],
                    "mismatch at internal node {node_idx:?}, site {site}"
                );
            }
        }
    }
}

#[test]
fn parsimony_presence_absence_empty_alignment_and_polytomy_mask() {
    let tree = tree!("((A0:1.0,B1:1.0)I0:1.0,C2:1.0)R0:1.0;");
    let empty_phylo = MSA::from_aligned(
        Sequences::new_unchecked(vec![
            record!("A0", b"---"),
            record!("B1", b"---"),
            record!("C2", b"---"),
        ]),
        tree,
    )
    .unwrap();
    let masa: PhyloInfo<MASA> = ParsimonyPresenceAbsence {}
        .reconstruct_ancestral_seqs(empty_phylo)
        .unwrap();
    assert_eq!(masa.msa.len(), 0);
    assert_eq!(masa.msa.ancestral_seqs().len(), 2);

    // Exercise generalized (>2 children) at_least_two_children_mask path directly
    let mut b0 = fixedbitset::FixedBitSet::with_capacity(4);
    b0.insert(0);
    b0.insert(1);
    let mut b1 = fixedbitset::FixedBitSet::with_capacity(4);
    b1.insert(1);
    b1.insert(2);
    let mut b2 = fixedbitset::FixedBitSet::with_capacity(4);
    b2.insert(2);
    b2.insert(3);
    let masks = vec![b0, b1, b2];
    let out = super::at_least_two_children_mask(&[Leaf(0), Leaf(1), Leaf(2)], &masks, 4);
    assert!(!out.contains(0));
    assert!(out.contains(1));
    assert!(out.contains(2));
    assert!(!out.contains(3));
}
