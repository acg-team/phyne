//! TKF92 pair transducer following ALIFRITZ's `indel.cc::fillP`.
//!
//! The edge machine is the **joint** TKF92 pair HMM from ALIFRITZ (Fleissner,
//! Metzler & von Haeseler 2005): the TKF1 pair-HMM weights include the parent's
//! equilibrium factors `lambda / mu` and `1 - lambda / mu`, and the emitting
//! states are then `fragmentize`d for TKF92. It is paired with [`SeqLenPrior`]
//! as both root prior and edge parent normaliser, matching ALIFRITZ's marginal
//! sequence-length prior `logprob_of_seqlen`.

use std::fmt::Display;

use crate::transducer::{logsumexp, ComposedTransducer, EdgeMachine, PairMachine, PairState};

use super::{SeqLenPrior, Tkf92Params};

/// Pair-machine strategy implementing ALIFRITZ's TKF92 `fillP` edge machine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AlifritzMachine;

impl PairMachine for AlifritzMachine {
    type Params = Tkf92Params;

    fn for_edge(&self, time: f64, params: &Tkf92Params) -> EdgeMachine {
        machine(time, params.lambda(), params.mu(), params.r())
    }
}

impl Display for AlifritzMachine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Alifritz machine")
    }
}

/// TKF92 transducer built on the ALIFRITZ `fillP` pair machine and the
/// marginal sequence-length prior for both the root and each parent edge.
pub type Tkf92Alifritz = ComposedTransducer<AlifritzMachine, SeqLenPrior, SeqLenPrior>;

impl Tkf92Alifritz {
    /// Creates the ALIFRITZ TKF92 transducer from `[lambda, mu, r]`, replacing
    /// invalid parameters by defaults.
    pub fn new(params: &[f64]) -> Self {
        ComposedTransducer::compose(AlifritzMachine, SeqLenPrior, SeqLenPrior, params)
    }
}

/// Builds ALIFRITZ's joint TKF92 edge machine (`indel.cc::fillP`) for a branch
/// of length `time`, as an [`EdgeMachine`] with states Match/Insert/Delete.
fn machine(time: f64, lambda: f64, mu: f64, r: f64) -> EdgeMachine {
    let a = (-mu * time).exp();
    let exp_term = ((lambda - mu) * time).exp();
    let b = lambda * (1.0 - exp_term) / (mu - lambda * exp_term);
    let g = 1.0 - mu * (1.0 - exp_term) / ((mu - lambda * exp_term) * (1.0 - a));
    let q = lambda / mu;

    let la = a.ln();
    let kla = (1.0 - a).ln();
    let lb = b.ln();
    let klb = (1.0 - b).ln();
    let lg = g.ln();
    let klg = (1.0 - g).ln();
    let lelong = q.ln();
    let klelong = (1.0 - q).ln();
    let klr = (1.0 - r).ln();
    let lr = r.ln();

    // Row weights before TKF92 fragmentization, in state order
    // [PAIR/Match, INSERTION/Insert, DELETION/Delete].
    let pair_insert_row = [klb + lelong + la, lb, klb + lelong + kla];
    let delete_row = [klg + lelong + la, lg, klg + lelong + kla];

    let fragmentized = |value: f64| value + klr;
    let fragmentized_diag = |value: f64| logsumexp(lr, value + klr);

    // The START row is not fragmentized in `fillP`.
    let ln_start = pair_insert_row.to_vec();
    let ln_start_to_end = klb + klelong;

    let ln_end = vec![
        fragmentized(klb + klelong),
        fragmentized(klb + klelong),
        fragmentized(klg + klelong),
    ];

    let ln_trans = vec![
        // From Match (PAIR).
        fragmentized_diag(pair_insert_row[0]),
        fragmentized(pair_insert_row[1]),
        fragmentized(pair_insert_row[2]),
        // From Insert (INSERTION).
        fragmentized(pair_insert_row[0]),
        fragmentized_diag(pair_insert_row[1]),
        fragmentized(pair_insert_row[2]),
        // From Delete (DELETION).
        fragmentized(delete_row[0]),
        fragmentized(delete_row[1]),
        fragmentized_diag(delete_row[2]),
    ];

    EdgeMachine::new(
        vec![PairState::Match, PairState::Insert, PairState::Delete],
        ln_start,
        ln_trans,
        ln_end,
        ln_start_to_end,
    )
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use rstest::rstest;

    use approx::assert_relative_eq;

    use super::*;
    use crate::tkf_model::transducer::tkf92::mapping_from_fragments;
    use crate::transducer::tkf::logprob_of_seqlen;
    use crate::transducer::Transducer;

    /// Reference implementation of ALIFRITZ `indel.cc::fillP` in log space.
    fn fill_p(time: f64, lambda: f64, mu: f64, r: f64) -> [[f64; 5]; 5] {
        const PAIR: usize = 0;
        const INSERTION: usize = 1;
        const DELETION: usize = 2;
        const START: usize = 3;
        const ENDE: usize = 4;

        let a = (-mu * time).exp();
        let exp_term = ((lambda - mu) * time).exp();
        let b = lambda * (1.0 - exp_term) / (mu - lambda * exp_term);
        let g = 1.0 - mu * (1.0 - exp_term) / ((mu - lambda * exp_term) * (1.0 - a));
        let q = lambda / mu;

        let la = a.ln();
        let kla = (1.0 - a).ln();
        let lb = b.ln();
        let klb = (1.0 - b).ln();
        let lg = g.ln();
        let klg = (1.0 - g).ln();
        let lelong = q.ln();
        let klelong = (1.0 - q).ln();
        let klr = (1.0 - r).ln();
        let lr = r.ln();

        let mut p = [[f64::NEG_INFINITY; 5]; 5];
        for row in [START, PAIR, INSERTION] {
            p[row][PAIR] = klb + lelong + la;
            p[row][INSERTION] = lb;
            p[row][DELETION] = klb + lelong + kla;
            p[row][ENDE] = klb + klelong;
        }
        p[DELETION][PAIR] = klg + lelong + la;
        p[DELETION][INSERTION] = lg;
        p[DELETION][DELETION] = klg + lelong + kla;
        p[DELETION][ENDE] = klg + klelong;

        for (i, row) in p.iter_mut().enumerate() {
            if i == START {
                continue;
            }
            for (j, value) in row.iter_mut().enumerate() {
                if *value > f64::NEG_INFINITY {
                    *value += klr;
                }
                if i == j {
                    *value = logsumexp(lr, *value);
                }
            }
        }
        p
    }

    #[test]
    fn machine_matches_alifritz_fill_p() {
        let model = Tkf92Alifritz::default();
        let time = 0.7;
        let (lambda, mu, r) = (
            model.params().lambda(),
            model.params().mu(),
            model.params().r(),
        );
        let p = fill_p(time, lambda, mu, r);
        let machine = model.edge_machine(time);

        const PAIR: usize = 0;
        const INSERTION: usize = 1;
        const DELETION: usize = 2;
        const START: usize = 3;
        const ENDE: usize = 4;
        let tkf_states = [PAIR, INSERTION, DELETION];

        for (src, &tkf_src) in tkf_states.iter().enumerate() {
            assert_relative_eq!(machine.ln_start(src), p[START][tkf_src], epsilon = 1e-12);
            assert_relative_eq!(machine.ln_end(src), p[tkf_src][ENDE], epsilon = 1e-12);
            for (dest, &tkf_dest) in tkf_states.iter().enumerate() {
                assert_relative_eq!(
                    machine.ln_trans(src, dest),
                    p[tkf_src][tkf_dest],
                    epsilon = 1e-12
                );
            }
        }
        assert_relative_eq!(machine.ln_start_to_end(), p[START][ENDE], epsilon = 1e-12);
    }

    /// Golden values generated by compiling the actual ALIFRITZ 1.0 `indel.cc`
    /// and calling `fillP`, `retlnprob`, and `logprob_of_seqlen`.
    ///
    /// The source tarball came from the Wayback Machine snapshot of
    /// `http://www.cibiv.at/software/alifritz/alifritz_src_1.0.tgz`; the exact
    /// driver, compile command, and parameter grid are recorded in
    /// `data/transducer/alifritz/README.txt`.
    #[test]
    fn machine_matches_compiled_alifritz_golden_values() {
        let csv = include_str!("../../../data/transducer/alifritz/fill_p_golden.csv");
        let mut lines = csv.lines();
        let header = lines.next().expect("golden CSV has a header");
        assert_eq!(header.split(',').count(), 25);

        let mut n_rows = 0usize;
        for line in lines.filter(|line| !line.trim().is_empty()) {
            let values: Vec<f64> = line
                .split(',')
                .map(|value| value.parse().expect("valid golden value"))
                .collect();
            assert_eq!(values.len(), 25);

            let (time, lambda, mu, r) = (values[0], values[1], values[2], values[3]);
            let machine = machine(time, lambda, mu, r);
            for (state, start) in values[4..7].iter().enumerate() {
                assert_relative_eq!(machine.ln_start(state), *start, epsilon = 1e-11);
            }
            for src in 0..3 {
                for dest in 0..3 {
                    assert_relative_eq!(
                        machine.ln_trans(src, dest),
                        values[7 + src * 3 + dest],
                        epsilon = 1e-11
                    );
                }
                assert_relative_eq!(machine.ln_end(src), values[16 + src], epsilon = 1e-11);
            }
            assert_relative_eq!(machine.ln_start_to_end(), values[19], epsilon = 1e-11);

            let model = Tkf92Alifritz::new(&[lambda, mu, r]);
            for length in 0..=4 {
                let mapping = crate::alignment::Mapping::from_iter((0..length).map(Some));
                assert_relative_eq!(
                    model.root_ln_prior(&mapping),
                    values[20 + length],
                    epsilon = 1e-11
                );
            }
            n_rows += 1;
        }
        assert_eq!(n_rows, 10);
    }

    /// Full-tree indel log-likelihood from ALIFRITZ's `mult_alignment::indlik`.
    ///
    /// Includes small hand-built cases and longer MASA alignments from
    /// `data/tkf/`. ALIFRITZ subtracts the parent's marginal length prior for
    /// non-root parents but not for the root, so its likelihood includes the
    /// root prior once per root child edge. Our assembly includes it once, hence
    /// `our_logl + (root_children - 1) * root_prior == alifritz_indlik`.
    #[test]
    fn tree_logl_matches_compiled_alifritz_indlik_golden_values() {
        use std::path::Path;

        use crate::alignment::{AncestralAlignment, Sequences, MASA};
        use crate::phylo_info::{PhyloInfo, PhyloInfoBuilder};
        use crate::transducer::TransducerIndelCostBuilder;
        use crate::{record_wo_desc as record, tree};

        let csv = include_str!("../../../data/transducer/alifritz/indlik_golden.csv");
        let mut checked = 0usize;
        for line in csv.lines().skip(1).filter(|line| !line.trim().is_empty()) {
            let fields: Vec<&str> = line.split(',').collect();
            assert_eq!(fields.len(), 5);
            let dataset = fields[0];
            let lambda: f64 = fields[1].parse().unwrap();
            let mu: f64 = fields[2].parse().unwrap();
            let r: f64 = fields[3].parse().unwrap();
            let expected_alifritz: f64 = fields[4].parse().unwrap();

            let phylo: PhyloInfo<MASA> = match dataset {
                "cherry2" => {
                    let tree = tree!("(A:0.3,B:0.7)R;");
                    let seqs = Sequences::new_unchecked(vec![
                        record!("R", b"AAAA--"),
                        record!("A", b"AA--A-"),
                        record!("B", b"A-A--A"),
                    ]);
                    let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
                    PhyloInfo { msa, tree }
                }
                "cherry3" => {
                    let tree = tree!("(A:0.3,(B:0.7,C:1.1)I:0.5)R;");
                    let seqs = Sequences::new_unchecked(vec![
                        record!("R", b"AAA--A--"),
                        record!("I", b"A-AA--A-"),
                        record!("A", b"AA-A---A"),
                        record!("B", b"A---AA--"),
                        record!("C", b"A---A-AA"),
                    ]);
                    let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
                    PhyloInfo { msa, tree }
                }
                "branched4" => {
                    let tree = tree!("(A:0.25,(B:0.6,(C:0.4,D:1.2)I2:0.8)I1:0.3)R;");
                    let seqs = Sequences::new_unchecked(vec![
                        record!("R", b"A--A-A-A--"),
                        record!("I1", b"AAA--A--A-"),
                        record!("I2", b"AA--A--A-A"),
                        record!("A", b"AAA---A--A"),
                        record!("B", b"AA--AAA---"),
                        record!("C", b"AA--A-A-A-"),
                        record!("D", b"AA-----AAA"),
                    ]);
                    let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
                    PhyloInfo { msa, tree }
                }
                "branched4_params2" => {
                    let tree = tree!("(A:0.4,(B:0.2,(C:1.1,D:0.7)I2:0.9)I1:0.5)R;");
                    let seqs = Sequences::new_unchecked(vec![
                        record!("R", b"A--A-A-A-"),
                        record!("I1", b"A-A-A--AA"),
                        record!("I2", b"AAA--A--A"),
                        record!("A", b"AA-A-A--A"),
                        record!("B", b"AAAA-A---"),
                        record!("C", b"AA--AA-A-"),
                        record!("D", b"AA----AAA"),
                    ]);
                    let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
                    PhyloInfo { msa, tree }
                }
                "masa_dna_376" => {
                    let dir =
                        Path::new(env!("CARGO_MANIFEST_DIR")).join("data/tkf/fixed_fragments");
                    PhyloInfoBuilder::with_attrs(
                        dir.join("masa_dna.fasta"),
                        dir.join("tree.newick"),
                    )
                    .build_with_ancestors()
                    .unwrap()
                }
                "masa_reestimate_252" => {
                    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/tkf/reestimate");
                    PhyloInfoBuilder::with_attrs(dir.join("masa.fasta"), dir.join("tree.newick"))
                        .build_with_ancestors()
                        .unwrap()
                }
                other => panic!("unknown ALIFRITZ indlik golden dataset: {other}"),
            };
            let model = Tkf92Alifritz::new(&[lambda, mu, r]);
            let root_children = phylo.tree.children(&phylo.tree.root).len();
            let root_mapping = phylo.msa.ancestral_map(&phylo.tree.root);
            let root_prior = model.root_ln_prior(root_mapping);
            let logl = TransducerIndelCostBuilder::new(model, phylo).build().logl();
            let root_adjustment = root_children.saturating_sub(1) as f64 * root_prior;
            assert_relative_eq!(
                logl + root_adjustment,
                expected_alifritz,
                epsilon = 1e-8,
                max_relative = 1e-12
            );
            checked += 1;
        }
        assert_eq!(checked, 6);
    }

    #[test]
    fn machine_has_three_emitting_states() {
        let model = Tkf92Alifritz::default();
        let machine = model.edge_machine(1.0);
        assert_eq!(machine.n_states(), 3);
        assert_eq!(machine.class(0), PairState::Match);
        assert_eq!(machine.class(1), PairState::Insert);
        assert_eq!(machine.class(2), PairState::Delete);
    }

    #[test]
    fn machine_weights_are_finite() {
        let model = Tkf92Alifritz::default();
        let machine = model.edge_machine(0.7);
        assert!(machine.ln_start_to_end().is_finite());
        for src in 0..machine.n_states() {
            assert!(machine.ln_start(src).is_finite());
            assert!(machine.ln_end(src).is_finite());
            for dest in 0..machine.n_states() {
                assert!(machine.ln_trans(src, dest).is_finite());
            }
        }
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
        let cost = TransducerIndelCostBuilder::new(Tkf92Alifritz::default(), phylo).build();

        let logl = cost.logl();
        println!("logl = {logl}");
        assert!(logl.is_finite());
    }

    #[test]
    fn seq_len_mode_uses_marginal_root_prior() {
        let model = Tkf92Alifritz::default();
        let q = model.params().lambda() / model.params().mu();
        let r = model.params().r();
        assert_relative_eq!(
            model.root_ln_prior(&mapping_from_fragments(&[])),
            (1.0 - q).ln(),
            epsilon = 1e-12
        );
        for fragments in [vec![6usize], vec![2, 3, 1], vec![1, 1, 1, 1, 1, 1]] {
            let len: usize = fragments.iter().sum();
            assert_relative_eq!(
                model.root_ln_prior(&mapping_from_fragments(&fragments)),
                logprob_of_seqlen(q, r, len),
                epsilon = 1e-12
            );
        }
    }

    #[test]
    fn seq_len_mode_uses_marginal_edge_normalizer() {
        let model = Tkf92Alifritz::default();
        let q = model.params().lambda() / model.params().mu();
        let r = model.params().r();
        let fragments = vec![2usize, 1, 3];
        let len: usize = fragments.iter().sum();
        assert_relative_eq!(
            model.parent_ln_prior(&mapping_from_fragments(&fragments)),
            logprob_of_seqlen(q, r, len),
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
        let model = Tkf92Alifritz::default();
        let cost = TransducerIndelCostBuilder::new(model, phylo).build();

        let logl = cost.logl();
        println!("seq-len logl = {logl}");
        assert!(logl.is_finite());
    }

    /// Computes `normal - alifritz` for the 2-leaf cherry tree
    /// `(A:1.0,B:1.0)R`, comparing the integrated [`TKF92IndelCostBuilder`]
    /// cost with the per-edge ALIFRITZ transducer cost.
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
        let variable = TransducerIndelCostBuilder::new(Tkf92Alifritz::default(), phylo).build();
        ModelSearchCost::cost(&normal) - variable.logl()
    }

    /// The ALIFRITZ transducer cost is expected to agree with the integrated
    /// [`TKF92IndelCostBuilder`] cost on the same single-column,
    /// Dollo-consistent cherry MSAs.
    #[rstest]
    #[case::homolog(b"A", b"A", b"A")]
    #[case::deletion_in_b(b"A", b"A", b"-")]
    #[case::insertion_in_a(b"-", b"A", b"-")]
    #[case::eta(b"A-", b"-A", b"A-")]
    #[case::three_column(b"-A-", b"-AA", b"AA-")]
    #[case::double_in_one(b"--A", b"AA-", b"--A")]
    #[case::triple_in_one(b"--A", b"AAA", b"--A")]
    fn agrees_with_integrated_tkf92_alifritz(#[case] r: &[u8], #[case] a: &[u8], #[case] b: &[u8]) {
        let diff = normal_minus_alifritz(r, a, b);
        println!("diff {diff}");
        assert_relative_eq!(diff, 0.0, epsilon = 1e-8);
    }

    /// `Z(parent) = sum over *all* child strings of W(parent -> child)`, for a
    /// parent of length one. Computed by DP over `(state, remaining input)`.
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
    fn machine_marginal_matches_seq_len_prior() {
        let model = Tkf92Alifritz::default();
        let machine = model.edge_machine(1.0);
        let ln_z = normalizer_z_for_length_one_parent(&machine).ln();
        assert_relative_eq!(
            ln_z,
            model.parent_ln_prior(&mapping_from_fragments(&[1])),
            epsilon = 1e-12
        );
    }
}
