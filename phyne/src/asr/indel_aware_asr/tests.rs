//! Regression tests for letter inference, event coding and gap masks.
//!
//! Small trees allow direct enumeration of ancestral states. The larger
//! fixture checks reconstructed sequences and likelihoods against reference values.

use super::*;
use crate::aligned_seq;
use crate::alignment::{Alignment, AncestralAlignment, MASA, MSA};
use crate::alphabets::Alphabet;
use crate::asr::indel_aware_asr::binary_gap_reconstruction::{GapEvent, IndelModel};
use crate::parsimony_presence_absence::ParsimonyPresenceAbsence;
use crate::substitution_models::{HKY, JC69};
use approx::assert_relative_eq;
use fixedbitset::FixedBitSet;

/// Builds the DNA tree `((A, B)I, C)R` with supplied aligned ancestral records.
#[cfg(test)]
fn example<AA: AncestralAlignment>(
    a: &[u8],
    b: &[u8],
    c: &[u8],
    i: &[u8],
    r: &[u8],
) -> PhyloInfo<AA> {
    let records = vec![
        record!("A", Some("keep me"), a),
        record!("B", None, b),
        record!("C", None, c),
        record!("I", None, i),
        record!("R", None, r),
    ];
    AA::from_aligned_with_ancestral(
        Sequences::with_alphabet_unchecked(records, Alphabet::dna()),
        crate::tree!("((A:0.01,B:0.01)I:0.01,C:0.01)R;"),
    )
    .unwrap()
}

/// Restores alignment gaps in the ancestral record identified by `id`.
#[cfg(test)]
fn ancestor<AA: AncestralAlignment>(phylo: &PhyloInfo<AA>, id: &str) -> Vec<u8> {
    let node = phylo.tree.iter().find(|node| node.id == id).unwrap();
    let record = phylo.msa.ancestral_seqs().record_by_id(id);
    aligned_seq!(phylo.msa.ancestral_map(&node.idx), record.seq())
}

#[test]
fn joint_and_marginal_match_all_sixteen_assignments() {
    let phylo: PhyloInfo<MASA> = example(b"A", b"C", b"G", b"X", b"X");
    let model = SubstModel::<HKY>::new(&[0.1, 0.2, 0.3, 0.4], &[2.0]).unwrap();
    let transitions = precompute_log_transitions(&model, &phylo.tree);
    let prior = model.freqs();

    let ctx = InferenceContext {
        tree: &phylo.tree,
        model: Kernel::Fixed {
            prior: prior.as_slice(),
            transitions: &transitions,
        },
        gaps: None,
    };

    let upwards_joint = upwards::upward(&ctx, observations(&phylo), ReconstructionMode::Joint);
    let upwards_marginal =
        upwards::upward(&ctx, observations(&phylo), ReconstructionMode::Marginal);

    let (states, score) = joint::downwards(&ctx, upwards_joint);
    let posterior = marginal::downwards(&ctx, upwards_marginal);
    let root = usize::from(phylo.tree.root);
    let inner = usize::from(phylo.tree.iter().find(|n| n.id == "I").unwrap().idx);
    let alphabet = Alphabet::dna();
    let (a, c, g) = (
        alphabet.index(&b'A'),
        alphabet.index(&b'C'),
        alphabet.index(&b'G'),
    );
    let p = model.p(0.01);
    let mut contributions = [[0.0; 4]; 4];

    // manually go through tree starting from root (r), to internal (i)
    for r in 0..4 {
        for i in 0..4 {
            contributions[r][i] = model.freqs()[r] * p[(r, i)] * p[(i, a)] * p[(i, c)] * p[(r, g)];
        }
    }

    // sum over ancestral assignments for replication of marginal reconstruction
    let total: f64 = contributions.iter().flatten().sum();
    // maximum over ancestral assignments for replication of joint reconstruction
    let best = contributions.iter().flatten().copied().fold(0.0, f64::max);

    assert_relative_eq!(score, best.ln());
    assert_relative_eq!(posterior.log_likelihood, total.ln());

    // check if the best result is saved in the actual pick for the state
    assert_relative_eq!(contributions[states[root][0]][states[inner][0]], best);

    for state in 0..4 {
        assert_relative_eq!(
            posterior.probabilities[root][(state, 0)],
            contributions[state].iter().sum::<f64>() / total,
            epsilon = 0.0001
        );
        assert_relative_eq!(
            posterior.probabilities[inner][(state, 0)],
            contributions.iter().map(|row| row[state]).sum::<f64>() / total,
            epsilon = 0.0001
        );
    }
}

/// Isolates the effect of a root gap while holding the output mask fixed.
#[test]
fn gap_conditioning_blocks_evidence_but_both_variants_keep_output_gaps() {
    let phylo: PhyloInfo<MASA> = example(b"N", b"N", b"T", b"X", b"-");
    let model = SubstModel::<HKY>::new(&[0.1, 0.2, 0.3, 0.4], &[2.0]).unwrap();
    for mode in [ReconstructionMode::Joint, ReconstructionMode::Marginal] {
        let indel_inference = IndelAwareASR::new(model.clone())
            .with_mode(mode)
            .reconstruct_ancestral_seqs(phylo.clone())
            .unwrap();
        let no_indel_inference = IndelAgnosticASR::new(model.clone())
            .with_mode(mode)
            .reconstruct_ancestral_seqs(phylo.clone())
            .unwrap();
        // With no evidence in I's component, its most probable state is the largest prior.
        assert_eq!(
            ancestor(&indel_inference, "I"),
            vec![Alphabet::dna().symbols()[3]]
        );
        assert_eq!(ancestor(&no_indel_inference, "I"), b"T");
        assert_eq!(ancestor(&indel_inference, "R"), b"-");
        assert_eq!(ancestor(&no_indel_inference, "R"), b"-");
    }
}

/// Varies ancestral placeholders and checks that leaf sequences and descriptions survive.
#[test]
fn placeholders_are_ignored_and_leaf_records_are_preserved() {
    let first: PhyloInfo<MASA> = example(b"A-C", b"ATC", b"ATC", b"A-A", b"AAA");
    let second: PhyloInfo<MASA> = example(b"A-C", b"ATC", b"ATC", b"T-T", b"TTT");
    for mode in [ReconstructionMode::Joint, ReconstructionMode::Marginal] {
        let asr = IndelAwareASR::new(SubstModel::<JC69>::default()).with_mode(mode);
        let output = asr.reconstruct_ancestral_seqs_unchecked(first.clone());
        let other = asr.reconstruct_ancestral_seqs_unchecked(second.clone());
        assert_eq!(ancestor(&output, "I"), b"A-C");
        assert_eq!(ancestor(&output, "R"), b"ATC");
        for id in ["I", "R"] {
            assert_eq!(ancestor(&output, id), ancestor(&other, id));
        }
        for leaf in first.tree.leaves() {
            assert_eq!(
                output.msa.seqs().record_by_id(&leaf.id),
                first.msa.seqs().record_by_id(&leaf.id)
            );
            assert_eq!(
                output.msa.leaf_map(&leaf.idx),
                first.msa.leaf_map(&leaf.idx)
            );
        }
    }
}

/// Checks a two-leaf event against the two possible root states.
#[test]
fn indel_event_posterior_matches_binary_formula_and_output_mask() {
    let phylo = MSA::from_aligned(
        Sequences::new_unchecked(vec![
            record!("A", None, b"A--A"),
            record!("B", None, b"AAAA"),
        ]),
        crate::tree!("(A:0.1,B:0.8)R;"),
    )
    .unwrap();
    let model = IndelModel::new(0.2, 0.8).unwrap();
    let result = model.reconstruct(&phylo);
    let root = usize::from(phylo.tree.root);
    // A has the event, B does not. Sum the two possible root states.
    let change_a = 1.0 - (-0.1_f64).exp();
    let change_b = 1.0 - (-0.8_f64).exp();
    let absent = 0.8 * (0.2 * change_a) * (1.0 - 0.2 * change_b);
    let present = 0.2 * (1.0 - 0.8 * change_a) * (0.8 * change_b);
    let probability = present / (absent + present);
    assert_eq!(result.events, vec![GapEvent { start: 1, end: 3 }]);
    assert_relative_eq!(
        result.posterior.probabilities[root][(1, 0)],
        probability,
        epsilon = 1e-12
    );
    assert_relative_eq!(
        result.posterior.log_likelihood,
        (absent + present).ln(),
        epsilon = 1e-12
    );
    let output: PhyloInfo<MASA> = model.reconstruct_ancestral_seqs(phylo).unwrap();
    assert_eq!(ancestor(&output, "R"), b"X--X");
}

/// Checks that an empty event set leaves every ancestral position ambiguous.
#[test]
fn indel_step_with_no_events_produces_placeholders() {
    let phylo = MSA::from_aligned(
        Sequences::new_unchecked(vec![record!("A", None, b"AC"), record!("B", None, b"GT")]),
        crate::tree!("(A:0.1,B:0.2)R;"),
    )
    .unwrap();
    let output: PhyloInfo<MASA> = IndelModel::new(0.2, 0.8)
        .unwrap()
        .reconstruct_ancestral_seqs(phylo)
        .unwrap();
    assert_eq!(ancestor(&output, "R"), b"XX");
}

/// Checks that an enclosing gap leaves the shorter event unknown at that leaf.
#[test]
fn nested_gap_events_have_distinct_posteriors_and_masks() {
    let phylo = MSA::from_aligned(
        Sequences::new_unchecked(vec![
            record!("A", None, b"AT-C"),
            record!("B", None, b"A--C"),
            record!("C", None, b"ATGC"),
        ]),
        crate::tree!("((A:1,B:1)I:1,C:1)R;"),
    )
    .unwrap();
    // On every edge, staying has probability 3/4 and switching has probability 1/4.
    let rate = std::f64::consts::LN_2 / 2.0;
    let model = IndelModel::new(rate, rate).unwrap();
    let result = model.reconstruct(&phylo);
    let root = usize::from(phylo.tree.root);
    let inner = usize::from(phylo.tree.iter().find(|n| n.id == "I").unwrap().idx);
    assert_eq!(
        result.events,
        vec![GapEvent { start: 1, end: 3 }, GapEvent { start: 2, end: 3 }]
    );

    // Long gap: A and B disagree, so only C informs the root.
    let probabilities: Vec<_> = result
        .posterior
        .probabilities
        .iter()
        .map(|p| p.row(1))
        .collect();
    assert_relative_eq!(probabilities[root][0], 0.25, epsilon = 1e-12);
    assert_relative_eq!(probabilities[inner][0], 0.375, epsilon = 1e-12);

    // Short gap: B is unknown. Weights for (R,I) = 00, 01, 10, 11 are 9, 9, 1, 9.
    assert_relative_eq!(probabilities[root][1], 10.0 / 28.0, epsilon = 1e-12);
    assert_relative_eq!(probabilities[inner][1], 18.0 / 28.0, epsilon = 1e-12);
    let likelihood = (3.0_f64 / 32.0) * (28.0 / 128.0);
    assert_relative_eq!(
        result.posterior.log_likelihood,
        likelihood.ln(),
        epsilon = 1e-12
    );

    let masked: PhyloInfo<MASA> = model.reconstruct_ancestral_seqs(phylo).unwrap();
    assert_eq!(ancestor(&masked, "R"), b"XXXX");
    assert_eq!(ancestor(&masked, "I"), b"XX-X");
    for mode in [ReconstructionMode::Joint, ReconstructionMode::Marginal] {
        let output = IndelAwareASR::new(SubstModel::<JC69>::default())
            .with_mode(mode)
            .reconstruct_ancestral_seqs(masked.clone())
            .unwrap();
        assert_eq!(ancestor(&output, "R"), b"ATGC");
        assert_eq!(ancestor(&output, "I"), b"AT-C");
    }
}

/// Checks that a root gap gives the isolated leaf its own prior contribution.
#[test]
fn root_gap_scores_the_inner_clade_and_single_leaf_independently() {
    let phylo: PhyloInfo<MASA> = example(b"A", b"C", b"G", b"X", b"-");
    let model = SubstModel::<HKY>::new(&[0.1, 0.2, 0.3, 0.4], &[2.0]).unwrap();
    let transitions = precompute_log_transitions(&model, &phylo.tree);
    let gaps = gap_mask(&phylo);
    let prior = model.freqs();

    let ctx = InferenceContext {
        tree: &phylo.tree,
        model: Kernel::Fixed {
            prior: prior.as_slice(),
            transitions: &transitions,
        },
        gaps: Some(&gaps),
    };

    let upwards_joint = upwards::upward(&ctx, observations(&phylo), ReconstructionMode::Joint);
    let upwards_marginal =
        upwards::upward(&ctx, observations(&phylo), ReconstructionMode::Marginal);

    let (states, score) = joint::downwards(&ctx, upwards_joint);
    let posterior = marginal::downwards(&ctx, upwards_marginal);

    // I starts with its own prior. The isolated leaf C contributes P(G).
    let alphabet = Alphabet::dna();
    let a = alphabet.index(&b'A');
    let c = alphabet.index(&b'C');
    let g = alphabet.index(&b'G');
    let p = model.p(0.01);
    let weights: Vec<_> = (0..4).map(|i| prior[i] * p[(i, a)] * p[(i, c)]).collect();
    let total: f64 = weights.iter().sum();
    let best = weights.iter().copied().fold(0.0, f64::max);
    let root = usize::from(phylo.tree.root);
    let inner = usize::from(phylo.tree.iter().find(|n| n.id == "I").unwrap().idx);

    assert_relative_eq!(score, (best * prior[g]).ln(), epsilon = 1e-12);
    assert_relative_eq!(
        posterior.log_likelihood,
        (total * prior[g]).ln(),
        epsilon = 1e-12
    );
    assert_eq!(weights[states[inner][0]], best);
    assert_eq!(posterior.probabilities[root].sum(), 0.0);
    for (state, weight) in weights.iter().enumerate() {
        assert_relative_eq!(
            posterior.probabilities[inner][(state, 0)],
            weight / total,
            epsilon = 1e-12
        );
    }
}

/// Checks that distinct overlapping events retain separate columns and share mask bits.
#[test]
fn overlapping_events_are_unioned_only_in_the_ancestral_mask() {
    let phylo = MSA::from_aligned(
        Sequences::new_unchecked(vec![
            record!("A", None, b"A--TC"),
            record!("B", None, b"AT--C"),
            record!("C", None, b"ATGTC"),
        ]),
        crate::tree!("((A:10,B:10)I:10,C:10)R;"),
    )
    .unwrap();
    // Long branches leave both ancestral event probabilities near the 0.8 prior.
    let model = IndelModel::new(0.8, 0.2).unwrap();
    let result = model.reconstruct(&phylo);
    assert_eq!(
        result.events,
        vec![GapEvent { start: 1, end: 3 }, GapEvent { start: 2, end: 4 }]
    );
    let mut expected = FixedBitSet::with_capacity(5);
    expected.insert_range(1..4);
    for node in phylo.tree.internals() {
        assert_eq!(result.gaps[usize::from(node.idx)], expected);
    }
    for leaf in phylo.tree.leaves() {
        let leaf_map = phylo.msa.leaf_map(&leaf.idx);

        let mut expected = FixedBitSet::with_capacity(leaf_map.len());

        for (i, p) in leaf_map.iter().enumerate() {
            expected.set(i, p.is_none());
        }
        assert_eq!(result.gaps[usize::from(leaf.idx)], expected);
    }
}

/// Checks independent priors and scores on both sides of an internal gap.
#[test]
fn inference_restarts_below_internal_gap() {
    let phylo: PhyloInfo<MASA> = MASA::from_aligned_with_ancestral(
        Sequences::with_alphabet_unchecked(
            vec![
                record!("A", None, b"A"),
                record!("B", None, b"C"),
                record!("C", None, b"G"),
                record!("D", None, b"T"),
                record!("J", None, b"X"),
                record!("I", None, b"-"),
                record!("R", None, b"X"),
            ],
            Alphabet::dna(),
        ),
        crate::tree!("(((A:0.1,B:0.2)J:0.1,D:0.1)I:0.1,C:0.3)R;"),
    )
    .unwrap();

    let model = SubstModel::<HKY>::new(&[0.1, 0.2, 0.3, 0.4], &[2.0]).unwrap();
    let transitions = precompute_log_transitions(&model, &phylo.tree);
    let gaps = gap_mask(&phylo);
    let prior = model.freqs();

    let ctx = InferenceContext {
        tree: &phylo.tree,
        model: Kernel::Fixed {
            prior: prior.as_slice(),
            transitions: &transitions,
        },
        gaps: Some(&gaps),
    };

    let upwards_joint = upwards::upward(&ctx, observations(&phylo), ReconstructionMode::Joint);
    let upwards_marginal =
        upwards::upward(&ctx, observations(&phylo), ReconstructionMode::Marginal);

    let (states, score) = joint::downwards(&ctx, upwards_joint);
    let posterior = marginal::downwards(&ctx, upwards_marginal);
    let idx = |id: &str| usize::from(phylo.tree.iter().find(|n| n.id == id).unwrap().idx);
    let alphabet = Alphabet::dna();
    let a = alphabet.index(&b'A');
    let c = alphabet.index(&b'C');
    let g = alphabet.index(&b'G');
    let t = alphabet.index(&b'T');

    let p_a = model.p(0.1);
    let p_b = model.p(0.2);
    let p_c = model.p(0.3);

    // R and J each start with their own stationary prior.
    let mut root = [0.0; 4];
    let mut inner = [0.0; 4];
    for s in 0..4 {
        root[s] = prior[s] * p_c[(s, g)];
        inner[s] = prior[s] * p_a[(s, a)] * p_b[(s, c)];
    }

    // Marginal likelihood sums over states within each component.
    // D is an isolated leaf and contributes its stationary probability.
    let root_sum: f64 = root.iter().sum();
    let inner_sum: f64 = inner.iter().sum();
    assert_relative_eq!(
        posterior.log_likelihood,
        (root_sum * inner_sum * prior[t]).ln(),
        epsilon = 1e-12
    );

    for s in 0..4 {
        assert_relative_eq!(
            posterior.probabilities[idx("R")][(s, 0)],
            root[s] / root_sum,
            epsilon = 1e-12
        );
        assert_relative_eq!(
            posterior.probabilities[idx("J")][(s, 0)],
            inner[s] / inner_sum,
            epsilon = 1e-12
        );
    }

    // Joint reconstruction maximizes each component independently.
    let root_max = root.into_iter().fold(0.0, f64::max);
    let inner_max = inner.into_iter().fold(0.0, f64::max);
    assert_relative_eq!(
        score,
        (root_max * inner_max * prior[t]).ln(),
        epsilon = 1e-12
    );

    assert_eq!(root[states[idx("R")][0]], root_max);
    assert_eq!(inner[states[idx("J")][0]], inner_max);
    assert_eq!(posterior.probabilities[idx("I")].sum(), 0.0);
}

fn fastml_reference_tree() -> PhyloInfo<MASA> {
    let placeholder = b"XXXXXXXXXXXXXXXX";
    let records = vec![
        record!("A", None, b"ACG--TACGATCCGTA"),
        record!("B", None, b"ACT--TACGCGTAGCA"),
        record!("C", None, b"ACGGTTA--AAGCATC"),
        record!("D", None, b"ATGGTCA--CCATGAC"),
        record!("E", None, b"GCAGATGTAC--TGCT"),
        record!("F", None, b"GCAGCAGTAT--ACGT"),
        record!("G", None, b"GTCACT--TCGAGTAA"),
        record!("H", None, b"GTCACG--TGCCGTAG"),
        record!("N1", None, placeholder),
        record!("N2", None, placeholder),
        record!("N3", None, placeholder),
        record!("N4", None, placeholder),
        record!("N5", None, placeholder),
        record!("N6", None, placeholder),
        record!("N7", None, placeholder),
    ];
    MASA::from_aligned_with_ancestral(
        Sequences::with_alphabet_unchecked(records, Alphabet::dna()),
        crate::tree!(
            "(((A:0.08,B:0.23)N3:0.17,(C:0.12,D:0.31)N4:0.29)N2:0.16,((E:0.15,F:0.36)N6:0.24,(G:0.09,H:0.27)N7:0.38)N5:0.21)N1;"
        ),
    )
    .unwrap()
}

/// Compares joint and marginal ancestral sequences in agnostic inference with FastML 3.11 output.
#[test]
fn gapped_alignment_matches_fastml_3_11() {
    let phylo = fastml_reference_tree();
    let reconstruct = |mode| {
        IndelAgnosticASR::new(SubstModel::<JC69>::default())
            .with_mode(mode)
            .reconstruct_ancestral_seqs(phylo.clone())
            .unwrap()
    };
    let joint = reconstruct(ReconstructionMode::Joint);
    let marginal = reconstruct(ReconstructionMode::Marginal);

    // Node, joint sequence, marginal sequence from the FastML FASTA files.
    for (id, expected_joint, expected_marginal) in [
        ("N1", b"ACGGCTACGCGCCGTA", b"ACGGCTACGCGCCGTA"),
        ("N2", b"ACGGCTACGCGCCGTA", b"ACGGTTACGATCCGTA"),
        ("N3", b"ACGGCTACGCGCCGTA", b"ACGGTTACGATCCGTA"),
        ("N4", b"ACGGTTACGCAGCGTC", b"ACGGTTACGAAGCGTC"),
        ("N5", b"GCGGCTACGCGCCGTA", b"GCAGCTGTACGAGGAA"),
        ("N6", b"GCAGCTGTACGCTGCT", b"GCAGCTGTACGATGCT"),
        ("N7", b"GTCACTACTCGCGTAA", b"GTCACTGTTCGAGTAA"),
    ] {
        assert_eq!(ancestor(&joint, id), expected_joint, "joint at {id}");
        assert_eq!(
            ancestor(&marginal, id),
            expected_marginal,
            "marginal at {id}"
        );
    }
}

/// Checks scores against exhaustive JC69 reference values and tests a node
/// whose descendants supply no letter evidence at one site.
#[test]
fn gapped_alignment_scores_match_exhaustive_jc69_calculation() {
    let phylo = fastml_reference_tree();
    let model = SubstModel::<JC69>::default();
    let transitions = precompute_log_transitions(&model, &phylo.tree);
    let prior = [0.25; 4];

    let ctx = InferenceContext {
        tree: &phylo.tree,
        model: Kernel::Fixed {
            prior: &prior,
            transitions: &transitions,
        },
        gaps: None,
    };

    let upwards_joint = upwards::upward(&ctx, observations(&phylo), ReconstructionMode::Joint);
    let upwards_marginal =
        upwards::upward(&ctx, observations(&phylo), ReconstructionMode::Marginal);

    let (_, score) = joint::downwards(&ctx, upwards_joint);
    let posterior = marginal::downwards(&ctx, upwards_marginal);
    // Enumerate all 4^7 assignments per site, taking the maximum or sum before logging.
    assert_relative_eq!(score, -170.666684014058, epsilon = 1e-9);
    assert_relative_eq!(posterior.log_likelihood, -148.053715894376, epsilon = 1e-9);

    // Both children of N3 are gaps at site 5. All evidence comes from outside its clade.
    let n3 = phylo.tree.iter().find(|node| node.id == "N3").unwrap();
    let probabilities = &posterior.probabilities[usize::from(n3.idx)];
    for (base, expected) in [
        (b'A', 0.144713),
        (b'C', 0.265655),
        (b'G', 0.0995235),
        (b'T', 0.490109),
    ] {
        let state = Alphabet::dna().index(&base);
        assert_relative_eq!(probabilities[(state, 4)], expected, epsilon = 1e-6);
    }
}

/// Checks that both inference modes preserve a mask inferred by parsimony.
#[test]
fn indel_aware_asr_with_parsimony_presence_absence() {
    let phylo = MSA::from_aligned(
        Sequences::new_unchecked(vec![
            record!("A", None, b"AT-C"),
            record!("B", None, b"AT-C"),
            record!("C", None, b"A-GC"),
            record!("D", None, b"A-GC"),
        ]),
        crate::tree!("((A:0.1,B:0.1)I:0.2,(C:0.1,D:0.1)J:0.2)R;"),
    )
    .unwrap();

    let masked: PhyloInfo<MASA> = ParsimonyPresenceAbsence {}
        .reconstruct_ancestral_seqs(phylo)
        .unwrap();

    assert_eq!(ancestor(&masked, "I"), b"XX-X");
    assert_eq!(ancestor(&masked, "J"), b"X-XX");
    assert_eq!(ancestor(&masked, "R"), b"X--X");

    for mode in [ReconstructionMode::Joint, ReconstructionMode::Marginal] {
        let output = IndelAwareASR::new(SubstModel::<JC69>::default())
            .with_mode(mode)
            .reconstruct_ancestral_seqs(masked.clone())
            .unwrap();

        assert_eq!(ancestor(&output, "I"), b"AT-C");
        assert_eq!(ancestor(&output, "J"), b"A-GC");
        assert_eq!(ancestor(&output, "R"), b"A--C");
    }
}

/// A shared profile must produce the same log transitions as a dense matrix.
#[test]
fn site_profiles_match_dense_probabilities() {
    use crate::asr::esm3::transition_matrix;
    let skew = std::array::from_fn(|j| (j + 1) as f64 / 210.0);
    let rows = vec![vec![[0.05; 20], skew]];
    let kernel = Kernel::Profiles(&rows);
    for (site, pi) in rows[0].iter().enumerate() {
        for t in [0.0, 0.1, 2.0] {
            let dense = transition_matrix(pi, t).unwrap();
            let log_p = kernel.log_transition(5, site, t);
            for i in 0..20 {
                for j in 0..20 {
                    assert_relative_eq!(log_p(i, j).exp(), dense[(i, j)], epsilon = 1e-12);
                }
            }
        }
    }
}
