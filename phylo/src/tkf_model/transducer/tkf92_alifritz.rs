//! TKF92 as a conditionally-normalised pair transducer, built with BAli-Phy's
//! transducer-construction technique (intermediate *silent* states eliminated by
//! `remove_silent()`), then `fragmentize`d for TKF92: the emitting states
//! (Match, Insert, Delete) get a geometric fragment-continuation self-loop `r`
//! and their other outgoing transitions are scaled by `1 - r`.
//!
//! The model itself is TKF92 (Thorne et al. 1992), the same model implemented in
//! ALIFRITZ (Fleissner et al. 2005): parameters `lambda`, `mu`, `r`. Because this
//! machine is conditionally normalised it must be composed with a parent
//! normaliser ([`FragmentLengthPrior`] or [`SeqLenPrior`]) in addition to a root
//! prior ([`FragmentAwarePrior`] or [`SeqLenPrior`]).
//!
//! BAli-Phy never built TKF92 this way: its conditional transducer is
//! TKF91-only, and its `TKF2` *joint* HMM has a stubbed-out `lengthp`. What is
//! borrowed from BAli-Phy here is only the construction technique
//! (`get_TKF1_Transducer` + `remove_silent`).

use std::fmt::Display;

use crate::transducer::{EdgeMachine, PairMachine, PairState};

// States of the initial transducer (mirrors `get_TKF1_Transducer` in BAli-Phy).
const START: usize = 0;
const MATCH: usize = 1;
const DELETE: usize = 2;
const INSERT: usize = 3;
const END: usize = 4;
const SILENT_5: usize = 5;
const WAIT: usize = 6;
const N_INITIAL_STATES: usize = 7;

/// Pair-machine strategy built with BAli-Phy's TKF91 transducer construction
/// (`get_TKF1_Transducer`), silent-state elimination and `fragmentize` (an `r`
/// self-loop on every emitting state).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AlifritzMachine;

impl PairMachine for AlifritzMachine {
    fn for_edge(&self, time: f64, params: &[f64]) -> EdgeMachine {
        machine(time, params[0], params[1], params[2])
    }
}

impl Display for AlifritzMachine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Alifritz machine")
    }
}

/// Builds the conditional TKF92 residue-level transducer (via BAli-Phy's
/// silent-state + `fragmentize` construction) for a branch of length `time`, as
/// an [`EdgeMachine`] with states Match/Insert/Delete.
fn machine(time: f64, lambda: f64, mu: f64, r: f64) -> EdgeMachine {
    let survival = (-mu * time).exp();
    let b = (1.0 - ((lambda - mu) * time).exp()) / (mu - lambda * ((lambda - mu) * time).exp());
    let mut q = vec![vec![0.0; N_INITIAL_STATES]; N_INITIAL_STATES];

    // Transition matrix before fragmentization / silent-state elimination,
    // following `get_TKF1_Transducer` in BAli-Phy.
    q[START][SILENT_5] = 1.0;
    q[MATCH][SILENT_5] = 1.0;
    let delete_to_wait = mu * b / (1.0 - survival);
    q[DELETE][WAIT] = delete_to_wait;
    q[DELETE][INSERT] = 1.0 - delete_to_wait;
    q[INSERT][INSERT] = lambda * b;
    q[INSERT][WAIT] = 1.0 - lambda * b;
    q[SILENT_5][INSERT] = lambda * b;
    q[SILENT_5][WAIT] = 1.0 - lambda * b;
    q[WAIT][MATCH] = survival;
    q[WAIT][DELETE] = 1.0 - survival;
    q[WAIT][END] = 1.0;

    // TKF92: fragmentize the emitting states (geometric continuation `r`).
    for &state in &[MATCH, DELETE, INSERT] {
        for weight in q[state].iter_mut() {
            *weight *= 1.0 - r;
        }
        q[state][state] += r;
    }

    // Eliminate the silent states.
    remove_one_state(&mut q, SILENT_5);
    remove_one_state(&mut q, WAIT);

    // Extract the {Start, M, D, I, End} submatrix. Note the order is
    // S=0, M=1, D=2, I=3, E=4.
    let keep = [START, MATCH, DELETE, INSERT, END];
    const S: usize = 0;
    const E: usize = 4;
    let mut reduced = [[0.0; 5]; 5];
    for (i, &source) in keep.iter().enumerate() {
        for (j, &destination) in keep.iter().enumerate() {
            reduced[i][j] = q[source][destination];
        }
    }

    // Convert to an EdgeMachine. Machine indices: 0=Match, 1=Insert, 2=Delete;
    // TKF state indices in the reduced matrix: M=1, D=2, I=3.
    let to_tkf = [MATCH, INSERT, DELETE];
    let class = vec![PairState::Match, PairState::Insert, PairState::Delete];
    let ln_start = to_tkf.map(|s| reduced[S][s].ln());
    let ln_end = to_tkf.map(|s| reduced[s][E].ln());
    let ln_start_to_end = reduced[S][E].ln();
    EdgeMachine::from_fn(
        class,
        ln_start.to_vec(),
        ln_end.to_vec(),
        move |src, dest| reduced[to_tkf[src]][to_tkf[dest]].ln(),
        ln_start_to_end,
    )
}

/// Eliminates state `s` from the transition matrix by folding all paths through
/// it into direct transitions (BAli-Phy's `remove_one_state`).
fn remove_one_state(q: &mut [Vec<f64>], s: usize) {
    let temp = 1.0 - q[s][s];
    assert!(temp > 0.0, "cannot eliminate state with temp = {temp}");
    for i in 0..q.len() {
        if i != s {
            for j in 0..q.len() {
                if j != s {
                    q[i][j] += q[i][s] * q[s][j] / temp;
                }
            }
        }
        q[i][s] = 0.0;
    }
    for weight in q[s].iter_mut() {
        *weight /= temp;
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use rstest::rstest;

    use approx::assert_relative_eq;

    use super::*;
    use crate::transducer::tkf::{
        logprob_of_seqlen, FragmentAwarePrior, FragmentLengthPrior, SeqLenPrior, TKF92Transducer,
    };
    use crate::transducer::{mapping_from_fragments, NodePrior, TransducerModel};

    #[test]
    fn machine_has_three_emitting_states() {
        let model = TKF92Transducer::compose(
            AlifritzMachine,
            FragmentAwarePrior,
            FragmentLengthPrior,
            &[1.0, 1.1, 0.5],
        );
        let machine = model.edge_machine(1.0);
        assert_eq!(machine.n_states(), 3);
        assert_eq!(machine.class(0), PairState::Match);
        assert_eq!(machine.class(1), PairState::Insert);
        assert_eq!(machine.class(2), PairState::Delete);
    }

    #[test]
    fn machine_weights_are_finite() {
        let model = TKF92Transducer::compose(
            AlifritzMachine,
            FragmentAwarePrior,
            FragmentLengthPrior,
            &[1.0, 1.1, 0.5],
        );
        let machine = model.edge_machine(0.7);
        for src in 0..machine.n_states() {
            assert!(machine.ln_start(src).is_finite());
            assert!(machine.ln_end(src).is_finite());
            for dest in 0..machine.n_states() {
                assert!(machine.ln_trans(src, dest).is_finite());
            }
        }
    }

    #[test]
    fn start_and_end_match_expected_formulas() {
        let model = TKF92Transducer::compose(
            AlifritzMachine,
            FragmentAwarePrior,
            FragmentLengthPrior,
            &[1.0, 1.1, 0.5],
        );
        let time = 0.7;
        let (lambda, mu, r) = (model.lambda(), model.mu(), model.r());
        let u = (-mu * time).exp();
        let b = (1.0 - ((lambda - mu) * time).exp()) / (mu - lambda * ((lambda - mu) * time).exp());
        let machine = model.edge_machine(time);
        // start -> Match = (1 - lambda b) u  (homolog survival).
        assert_relative_eq!(
            machine.ln_start(0),
            ((1.0 - lambda * b) * u).ln(),
            epsilon = 1e-12
        );
        // Match -> end = (1 - r)(1 - lambda b) (fragment termination).
        assert_relative_eq!(
            machine.ln_end(0),
            ((1.0 - r) * (1.0 - lambda * b)).ln(),
            epsilon = 1e-12
        );
        // Delete -> Delete self-loop = r + (1 - r) mu b.
        assert_relative_eq!(
            machine.ln_trans(2, 2),
            (r + (1.0 - r) * mu * b).ln(),
            epsilon = 1e-12
        );
        // Empty path = 1 - lambda b.
        assert_relative_eq!(
            machine.ln_start_to_end(),
            (1.0 - lambda * b).ln(),
            epsilon = 1e-12
        );
    }

    #[test]
    fn logl_is_computed_and_finite() {
        use crate::alignment::{AncestralAlignment, Sequences, MASA};
        use crate::phylo_info::PhyloInfo;
        use crate::transducer::TransducerIndelCostBuilder;
        use crate::{record_wo_desc as record, tree};

        let tree = tree!("(A:1.0,B:1.0)R;");
        let seqs = Sequences::new_unchecked(vec![
            record!("R", b"-A-"),
            record!("A", b"-AA"),
            record!("B", b"AA-"),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        let phylo = PhyloInfo { msa, tree };
        let cost = TransducerIndelCostBuilder::new(
            TKF92Transducer::compose(
                AlifritzMachine,
                FragmentAwarePrior,
                FragmentLengthPrior,
                &[1.0, 1.1, 0.5],
            ),
            phylo,
        )
        .build();

        let logl = cost.logl();
        println!("logl = {logl}");
        assert!(logl.is_finite());
    }

    #[test]
    fn seq_len_mode_uses_marginal_root_prior() {
        let model =
            TKF92Transducer::compose(AlifritzMachine, SeqLenPrior, SeqLenPrior, &[1.0, 1.1, 0.5]);
        let q = model.lambda() / model.mu();
        let r = model.r();
        assert_relative_eq!(
            model
                .root_prior()
                .ln_prior(&mapping_from_fragments(&[]), model.params()),
            (1.0 - q).ln(),
            epsilon = 1e-12
        );
        for fragments in [vec![6usize], vec![2, 3, 1], vec![1, 1, 1, 1, 1, 1]] {
            let len: usize = fragments.iter().sum();
            assert_relative_eq!(
                model
                    .root_prior()
                    .ln_prior(&mapping_from_fragments(&fragments), model.params()),
                logprob_of_seqlen(q, r, len),
                epsilon = 1e-12
            );
        }
    }

    #[test]
    fn seq_len_mode_uses_marginal_edge_normalizer() {
        let model =
            TKF92Transducer::compose(AlifritzMachine, SeqLenPrior, SeqLenPrior, &[1.0, 1.1, 0.5]);
        let q = model.lambda() / model.mu();
        let r = model.r();
        let fragments = vec![2usize, 1, 3];
        let len: usize = fragments.iter().sum();
        assert_relative_eq!(
            model
                .parent_prior()
                .ln_prior(&mapping_from_fragments(&fragments), model.params()),
            logprob_of_seqlen(q, r, len),
            epsilon = 1e-12
        );
    }

    #[test]
    fn fragment_aware_and_seq_len_prior_differ() {
        let frag = TKF92Transducer::compose(
            AlifritzMachine,
            FragmentAwarePrior,
            FragmentLengthPrior,
            &[1.0, 1.1, 0.5],
        );
        let len =
            TKF92Transducer::compose(AlifritzMachine, SeqLenPrior, SeqLenPrior, &[1.0, 1.1, 0.5]);
        // Fragment-aware and marginal-length priors agree only for single-fragment
        // roots of length one; for longer/fragmented roots they differ.
        for fragments in [vec![2usize, 2], vec![3, 1], vec![4]] {
            assert_ne!(
                frag.root_prior()
                    .ln_prior(&mapping_from_fragments(&fragments), frag.params()),
                len.root_prior()
                    .ln_prior(&mapping_from_fragments(&fragments), len.params())
            );
            assert_ne!(
                frag.parent_prior()
                    .ln_prior(&mapping_from_fragments(&fragments), frag.params()),
                len.parent_prior()
                    .ln_prior(&mapping_from_fragments(&fragments), len.params())
            );
        }
        // A single fragment of length one: both priors coincide.
        let fragments = vec![1usize];
        assert_relative_eq!(
            frag.root_prior()
                .ln_prior(&mapping_from_fragments(&fragments), frag.params()),
            len.root_prior()
                .ln_prior(&mapping_from_fragments(&fragments), len.params()),
            epsilon = 1e-12
        );
    }

    #[test]
    fn seq_len_logl_is_computed_and_finite() {
        use crate::alignment::{AncestralAlignment, Sequences, MASA};
        use crate::phylo_info::PhyloInfo;
        use crate::transducer::TransducerIndelCostBuilder;
        use crate::{record_wo_desc as record, tree};

        let tree = tree!("(A:1.0,B:1.0)R;");
        let seqs = Sequences::new_unchecked(vec![
            record!("R", b"-A-"),
            record!("A", b"-AA"),
            record!("B", b"AA-"),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        let phylo = PhyloInfo { msa, tree };
        let model =
            TKF92Transducer::compose(AlifritzMachine, SeqLenPrior, SeqLenPrior, &[1.0, 1.1, 0.5]);
        let cost = TransducerIndelCostBuilder::new(model, phylo).build();

        let logl = cost.logl();
        println!("seq-len logl = {logl}");
        assert!(logl.is_finite());
    }

    /// Computes `normal - variable` for the 2-leaf cherry tree `(A:1.0,B:1.0)R`,
    /// comparing the integrated [`TKF92IndelCostBuilder`] cost with the per-edge
    /// [`TKF92Transducer`] cost built on [`AlifritzMachine`] and the
    /// fragment-aware priors.
    fn normal_minus_alifritz(r: &[u8], a: &[u8], b: &[u8]) -> f64 {
        use crate::alignment::{AncestralAlignment, Sequences, MASA};
        use crate::likelihood::ModelSearchCost;
        use crate::phylo_info::PhyloInfo;
        use crate::tkf_model::TKF92IndelCostBuilder;
        use crate::transducer::TransducerIndelCostBuilder;
        use crate::{record_wo_desc as record, tree};

        let tree = tree!("(A:1.0,B:1.0)R;");
        let seqs =
            Sequences::new_unchecked(vec![record!("R", r), record!("A", a), record!("B", b)]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        let phylo = PhyloInfo { msa, tree };
        let params = [1.0, 1.1, 0.5];
        let normal = TKF92IndelCostBuilder::new(&params, phylo.clone())
            .build()
            .unwrap();
        let variable = TransducerIndelCostBuilder::new(
            TKF92Transducer::compose(
                AlifritzMachine,
                FragmentAwarePrior,
                FragmentLengthPrior,
                &params,
            ),
            phylo,
        )
        .build();
        ModelSearchCost::cost(&normal) - variable.logl()
    }

    /// The BAli-Phy-construction [`AlifritzMachine`] transducer cost is expected to
    /// agree with the integrated [`TKF92IndelCostBuilder`] cost on the same
    /// single-column, Dollo-consistent cherry MSAs.
    #[rstest]
    #[case::homolog(b"A", b"A", b"A")]
    #[case::deletion_in_b(b"A", b"A", b"-")]
    #[case::insertion_in_a(b"-", b"A", b"-")]
    #[case::eta(b"A-", b"-A", b"A-")]
    #[case::three_column(b"-A-", b"-AA", b"AA-")]
    #[case::four_column_cherry(b"-A-A", b"-AA-", b"AA--")]
    #[case::six_column_cherry(b"-A-A-A", b"-AA--A", b"AA--A-")]
    #[case::double_in_one(b"--A", b"AA-", b"--A")]
    #[case::triple_in_one(b"--A", b"AAA", b"--A")]
    fn agrees_with_integrated_tkf92_alifritz(#[case] r: &[u8], #[case] a: &[u8], #[case] b: &[u8]) {
        let diff = normal_minus_alifritz(r, a, b);
        println!("diff {diff}");
        assert_relative_eq!(diff, 0.0, epsilon = 1e-8);
    }

    /// `Z(parent) = sum over *all* child strings of W(parent -> child)`, i.e. the
    /// normalizing constant of the (unnormalised) transducer for a parent of
    /// length one. Computed by DP over `(state, remaining input)`.
    fn normalizer_z_for_length_one_parent(machine: &EdgeMachine) -> f64 {
        let t = |s: usize, d: usize| machine.ln_trans(s, d).exp();
        let end = [
            machine.ln_end(0).exp(),
            machine.ln_end(1).exp(),
            machine.ln_end(2).exp(),
        ];
        let start = [
            machine.ln_start(0).exp(),
            machine.ln_start(1).exp(),
            machine.ln_start(2).exp(),
        ];
        const M: usize = 0;
        const I: usize = 1;
        const D: usize = 2;
        // remaining == 0: only non-reading continuations (insert loops + end).
        let f_i0 = end[I] / (1.0 - t(I, I));
        let f_m0 = t(M, I) * f_i0 + end[M];
        let f_d0 = t(D, I) * f_i0 + end[D];
        // remaining == 1: read the single parent char via M or D, then finish.
        let f_i1 = (t(I, M) * f_m0 + t(I, D) * f_d0) / (1.0 - t(I, I));
        start[M] * f_m0 + start[D] * f_d0 + start[I] * f_i1
    }

    #[test]
    fn does_conditional_normalization_match_integrated() {
        use crate::alignment::{AncestralAlignment, Sequences, MASA};
        use crate::likelihood::ModelSearchCost;
        use crate::phylo_info::PhyloInfo;
        use crate::tkf_model::TKF92IndelCostBuilder;
        use crate::{record_wo_desc as record, tree};

        let model = TKF92Transducer::compose(
            AlifritzMachine,
            FragmentAwarePrior,
            FragmentLengthPrior,
            &[1.0, 1.1, 0.5],
        );
        let machine = model.edge_machine(1.0);
        let ln_z = normalizer_z_for_length_one_parent(&machine).ln();
        // Observed single-column homolog edge (parent char aligned to child char).
        let ln_w_edge = machine.ln_start(0) + machine.ln_end(0);
        let ln_root = model
            .root_prior()
            .ln_prior(&mapping_from_fragments(&[1]), model.params());
        let ln_normalized = ln_root + 2.0 * (ln_w_edge - ln_z);

        let tree = tree!("(A:1.0,B:1.0)R;");
        let seqs = Sequences::new_unchecked(vec![
            record!("R", b"A"),
            record!("A", b"A"),
            record!("B", b"A"),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        let phylo = PhyloInfo { msa, tree };
        let normal = TKF92IndelCostBuilder::new(&[1.0, 1.1, 0.5], phylo)
            .build()
            .unwrap();
        let integrated = ModelSearchCost::cost(&normal);

        println!("ln_z            = {ln_z}");
        println!("ln_w_edge       = {ln_w_edge}");
        println!("ln_root         = {ln_root}");
        println!("ln_unnormalised = {}", ln_root + 2.0 * ln_w_edge);
        println!("ln_normalized   = {ln_normalized}");
        println!("integrated      = {integrated}");
        assert_relative_eq!(ln_normalized, integrated, epsilon = 1e-8);
    }
}
