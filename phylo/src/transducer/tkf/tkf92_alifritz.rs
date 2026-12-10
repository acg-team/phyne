//! TKF92 as a conditionally-normalised pair transducer, built with BAli-Phy's
//! transducer-construction technique (intermediate *silent* states eliminated by
//! `remove_silent()`), then `fragmentize`d for TKF92: the emitting states
//! (Match, Insert, Delete) get a geometric fragment-continuation self-loop `r`
//! and their other outgoing transitions are scaled by `1 - r`.
//!
//! The model itself is TKF92 (Thorne et al. 1992), the same model implemented in
//! ALIFRITZ (Fleissner et al. 2005): parameters `lambda`, `mu`, `r` and a
//! fragment-aware equilibrium root prior. BAli-Phy never built TKF92 this way --
//! its conditional transducer is TKF91-only, and its `TKF2` *joint* HMM has a
//! stubbed-out `lengthp`. What is borrowed from BAli-Phy here is only the
//! construction technique (`get_TKF1_Transducer` + `remove_silent`).

use std::fmt::Display;

use super::{FragmentAwarePrior, FragmentLengthPrior, SeqLenPrior, TKF92Model};
use crate::transducer::{EdgeMachine, NodePrior, PairMachine, PairState, PotentialMode};

// States of the initial transducer (mirrors `get_TKF1_Transducer` in BAli-Phy).
const START: usize = 0;
const MATCH: usize = 1;
const DELETE: usize = 2;
const INSERT: usize = 3;
const END: usize = 4;
const SILENT_5: usize = 5;
const WAIT: usize = 6;
const N_INITIAL_STATES: usize = 7;

/// How the TKF92 root prior and per-edge normalizer are computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TKF92Prior {
    /// Uses the observed fragmentation: the root prior is the fragment-aware
    /// equilibrium `(1-q) * prod_fragments [ q (1-r) r^(L_f-1) ]`, and the
    /// per-edge normalizer removes the parent's specific fragment-length factor.
    FragmentAware,
    /// Uses the marginal sequence-length equilibrium prior (ALIFRITZ
    /// `logprob_of_seqlen`), which sums over all fragmentations of a given total
    /// length; only the parent / root sequence length matters.
    SeqLen,
}

/// Edge machine built with BAli-Phy's TKF91 transducer construction
/// (`get_TKF1_Transducer`), silent-state elimination and `fragmentize` (an `r`
/// self-loop on every emitting state).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AlifritzMachine;

impl EdgeMachine for AlifritzMachine {
    fn machine(&self, time: f64, params: &[f64]) -> PairMachine {
        machine(time, params[0], params[1], params[2])
    }
}

impl Display for AlifritzMachine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Alifritz machine")
    }
}

/// Root prior selected by [`TKF92Prior`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlifritzRootPrior {
    prior: TKF92Prior,
}

impl AlifritzRootPrior {
    /// The selected prior mode.
    pub fn prior(&self) -> TKF92Prior {
        self.prior
    }

    fn fragment_aware(&self) -> FragmentAwarePrior {
        FragmentAwarePrior
    }
}

impl NodePrior for AlifritzRootPrior {
    fn ln_prior(&self, fragments: &[usize], params: &[f64]) -> f64 {
        match self.prior {
            TKF92Prior::FragmentAware => self.fragment_aware().ln_prior(fragments, params),
            TKF92Prior::SeqLen => SeqLenPrior.ln_prior(fragments, params),
        }
    }

    fn base(&self, params: &[f64]) -> f64 {
        match self.prior {
            TKF92Prior::FragmentAware => self.fragment_aware().base(params),
            TKF92Prior::SeqLen => SeqLenPrior.base(params),
        }
    }

    fn start(&self, params: &[f64]) -> f64 {
        match self.prior {
            TKF92Prior::FragmentAware => self.fragment_aware().start(params),
            TKF92Prior::SeqLen => SeqLenPrior.start(params),
        }
    }

    fn step(&self, params: &[f64]) -> f64 {
        match self.prior {
            TKF92Prior::FragmentAware => self.fragment_aware().step(params),
            TKF92Prior::SeqLen => SeqLenPrior.step(params),
        }
    }

    fn mode(&self) -> PotentialMode {
        match self.prior {
            TKF92Prior::FragmentAware => PotentialMode::PerFragment,
            TKF92Prior::SeqLen => PotentialMode::PerLength,
        }
    }

    fn context_bits(&self) -> usize {
        match self.prior {
            TKF92Prior::FragmentAware => self.fragment_aware().context_bits(),
            TKF92Prior::SeqLen => SeqLenPrior.context_bits(),
        }
    }

    fn next_context(&self, prev_context: usize, has_char: bool) -> usize {
        match self.prior {
            TKF92Prior::FragmentAware => self.fragment_aware().next_context(prev_context, has_char),
            TKF92Prior::SeqLen => SeqLenPrior.next_context(prev_context, has_char),
        }
    }
}

impl Display for AlifritzRootPrior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "root prior ({:?})", self.prior)
    }
}

/// Edge parent prior (normaliser) selected by [`TKF92Prior`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlifritzParentPrior {
    prior: TKF92Prior,
}

impl AlifritzParentPrior {
    /// The selected prior mode.
    pub fn prior(&self) -> TKF92Prior {
        self.prior
    }

    fn fragment_aware(&self) -> FragmentLengthPrior {
        FragmentLengthPrior
    }
}

impl NodePrior for AlifritzParentPrior {
    fn ln_prior(&self, fragments: &[usize], params: &[f64]) -> f64 {
        match self.prior {
            TKF92Prior::FragmentAware => self.fragment_aware().ln_prior(fragments, params),
            TKF92Prior::SeqLen => SeqLenPrior.ln_prior(fragments, params),
        }
    }

    fn base(&self, params: &[f64]) -> f64 {
        match self.prior {
            TKF92Prior::FragmentAware => self.fragment_aware().base(params),
            TKF92Prior::SeqLen => SeqLenPrior.base(params),
        }
    }

    fn start(&self, params: &[f64]) -> f64 {
        match self.prior {
            TKF92Prior::FragmentAware => self.fragment_aware().start(params),
            TKF92Prior::SeqLen => SeqLenPrior.start(params),
        }
    }

    fn step(&self, params: &[f64]) -> f64 {
        match self.prior {
            TKF92Prior::FragmentAware => self.fragment_aware().step(params),
            TKF92Prior::SeqLen => SeqLenPrior.step(params),
        }
    }

    fn mode(&self) -> PotentialMode {
        match self.prior {
            TKF92Prior::FragmentAware => PotentialMode::PerFragment,
            TKF92Prior::SeqLen => PotentialMode::PerLength,
        }
    }

    fn context_bits(&self) -> usize {
        match self.prior {
            TKF92Prior::FragmentAware => self.fragment_aware().context_bits(),
            TKF92Prior::SeqLen => SeqLenPrior.context_bits(),
        }
    }

    fn next_context(&self, prev_context: usize, has_char: bool) -> usize {
        match self.prior {
            TKF92Prior::FragmentAware => self.fragment_aware().next_context(prev_context, has_char),
            TKF92Prior::SeqLen => SeqLenPrior.next_context(prev_context, has_char),
        }
    }
}

impl Display for AlifritzParentPrior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "parent prior ({:?})", self.prior)
    }
}

/// TKF92 model as a conditionally-normalised pair HMM whose emitting states
/// carry the geometric fragment continuation `r`, built via BAli-Phy-style
/// silent-state elimination and `fragmentize`. The root prior and per-edge
/// normalizer are governed by [`TKF92Prior`].
pub type TKF92TransducerAlifritz =
    TKF92Model<AlifritzMachine, AlifritzRootPrior, AlifritzParentPrior>;

impl TKF92Model<AlifritzMachine, AlifritzRootPrior, AlifritzParentPrior> {
    /// Creates a TKF92 model from `[lambda, mu, r]`, replacing invalid values by
    /// defaults, using the fragment-aware [`TKF92Prior::FragmentAware`] mode.
    pub fn new(params: &[f64]) -> Self {
        Self::new_with_prior(params, TKF92Prior::FragmentAware)
    }

    /// Creates a TKF92 model from `[lambda, mu, r]` and the given
    /// [`TKF92Prior`], replacing invalid values by defaults.
    pub fn new_with_prior(params: &[f64], prior: TKF92Prior) -> Self {
        TKF92Model::compose(
            AlifritzMachine,
            AlifritzRootPrior { prior },
            AlifritzParentPrior { prior },
            params,
        )
    }

    /// The prior / normalizer mode in use.
    pub fn prior(&self) -> TKF92Prior {
        self.root_prior().prior
    }
}

/// Builds the conditional TKF92 residue-level transducer (via BAli-Phy's
/// silent-state + `fragmentize` construction) for a branch of length `time`, as
/// a [`PairMachine`] with states Match/Insert/Delete.
fn machine(time: f64, lambda: f64, mu: f64, r: f64) -> PairMachine {
    let u = (-mu * time).exp();
    let b = (1.0 - ((lambda - mu) * time).exp()) / (mu - lambda * ((lambda - mu) * time).exp());
    let mut q = vec![vec![0.0; N_INITIAL_STATES]; N_INITIAL_STATES];

    // Transition matrix before fragmentization / silent-state elimination,
    // following `get_TKF1_Transducer` in BAli-Phy.
    q[START][SILENT_5] = 1.0;
    q[MATCH][SILENT_5] = 1.0;
    let delete_to_wait = mu * b / (1.0 - u);
    q[DELETE][WAIT] = delete_to_wait;
    q[DELETE][INSERT] = 1.0 - delete_to_wait;
    q[INSERT][INSERT] = lambda * b;
    q[INSERT][WAIT] = 1.0 - lambda * b;
    q[SILENT_5][INSERT] = lambda * b;
    q[SILENT_5][WAIT] = 1.0 - lambda * b;
    q[WAIT][MATCH] = u;
    q[WAIT][DELETE] = 1.0 - u;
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

    // Convert to a PairMachine. Machine indices: 0=Match, 1=Insert, 2=Delete;
    // TKF state indices in the reduced matrix: M=1, D=2, I=3.
    let to_tkf = [MATCH, INSERT, DELETE];
    let class = vec![PairState::Match, PairState::Insert, PairState::Delete];
    let ln_start = to_tkf.map(|s| reduced[S][s].ln());
    let ln_end = to_tkf.map(|s| reduced[s][E].ln());
    let ln_start_to_end = reduced[S][E].ln();
    PairMachine::from_fn(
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
    use crate::transducer::tkf::logprob_of_seqlen;
    use crate::transducer::TransducerModel;

    #[test]
    fn machine_has_three_emitting_states() {
        let model = TKF92TransducerAlifritz::new(&[1.0, 1.1, 0.5]);
        let machine = model.machine(1.0);
        assert_eq!(machine.n_states(), 3);
        assert_eq!(machine.class(0), PairState::Match);
        assert_eq!(machine.class(1), PairState::Insert);
        assert_eq!(machine.class(2), PairState::Delete);
    }

    #[test]
    fn machine_weights_are_finite() {
        let model = TKF92TransducerAlifritz::new(&[1.0, 1.1, 0.5]);
        let machine = model.machine(0.7);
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
        let model = TKF92TransducerAlifritz::new(&[1.0, 1.1, 0.5]);
        let time = 0.7;
        let (lambda, mu, r) = (model.lambda(), model.mu(), model.r());
        let u = (-mu * time).exp();
        let b = (1.0 - ((lambda - mu) * time).exp()) / (mu - lambda * ((lambda - mu) * time).exp());
        let machine = model.machine(time);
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
        let cost =
            TransducerIndelCostBuilder::new(TKF92TransducerAlifritz::new(&[1.0, 1.1, 0.5]), phylo)
                .build();

        let logl = cost.logl();
        println!("logl = {logl}");
        assert!(logl.is_finite());
    }

    #[test]
    fn seq_len_mode_uses_marginal_root_prior() {
        let model = TKF92TransducerAlifritz::new_with_prior(&[1.0, 1.1, 0.5], TKF92Prior::SeqLen);
        let q = model.lambda() / model.mu();
        let r = model.r();
        assert_relative_eq!(model.ln_root_prior(&[]), (1.0 - q).ln(), epsilon = 1e-12);
        for fragments in [vec![6usize], vec![2, 3, 1], vec![1, 1, 1, 1, 1, 1]] {
            let len: usize = fragments.iter().sum();
            assert_relative_eq!(
                model.ln_root_prior(&fragments),
                logprob_of_seqlen(q, r, len),
                epsilon = 1e-12
            );
        }
    }

    #[test]
    fn seq_len_mode_uses_marginal_edge_normalizer() {
        let model = TKF92TransducerAlifritz::new_with_prior(&[1.0, 1.1, 0.5], TKF92Prior::SeqLen);
        let q = model.lambda() / model.mu();
        let r = model.r();
        let fragments = vec![2usize, 1, 3];
        let len: usize = fragments.iter().sum();
        assert_relative_eq!(
            model.edge_normalizer(&fragments),
            logprob_of_seqlen(q, r, len),
            epsilon = 1e-12
        );
    }

    #[test]
    fn fragment_aware_and_seq_len_prior_differ() {
        let frag = TKF92TransducerAlifritz::new(&[1.0, 1.1, 0.5]);
        let len = TKF92TransducerAlifritz::new_with_prior(&[1.0, 1.1, 0.5], TKF92Prior::SeqLen);
        assert_eq!(frag.prior(), TKF92Prior::FragmentAware);
        assert_eq!(len.prior(), TKF92Prior::SeqLen);
        // Fragment-aware and marginal-length priors agree only for single-fragment
        // roots of length one; for longer/fragmented roots they differ.
        for fragments in [vec![2usize, 2], vec![3, 1], vec![4]] {
            assert_ne!(
                frag.ln_root_prior(&fragments),
                len.ln_root_prior(&fragments)
            );
            assert_ne!(
                frag.edge_normalizer(&fragments),
                len.edge_normalizer(&fragments)
            );
        }
        // A single fragment of length one: both priors coincide.
        let fragments = vec![1usize];
        assert_relative_eq!(
            frag.ln_root_prior(&fragments),
            len.ln_root_prior(&fragments),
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
        let model = TKF92TransducerAlifritz::new_with_prior(&[1.0, 1.1, 0.5], TKF92Prior::SeqLen);
        let cost = TransducerIndelCostBuilder::new(model, phylo).build();

        let logl = cost.logl();
        println!("seq-len logl = {logl}");
        assert!(logl.is_finite());
    }

    /// Computes `normal - variable` for the 2-leaf cherry tree `(A:1.0,B:1.0)R`,
    /// comparing the integrated [`TKF92IndelCostBuilder`] cost with the per-edge
    /// [`TKF92TransducerAlifritz`] cost.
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
        let variable =
            TransducerIndelCostBuilder::new(TKF92TransducerAlifritz::new(&params), phylo).build();
        ModelSearchCost::cost(&normal) - variable.logl()
    }

    /// The BAli-Phy-construction [`TKF92TransducerAlifritz`] cost is expected to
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
    fn normalizer_z_for_length_one_parent(machine: &PairMachine) -> f64 {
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

        let model = TKF92TransducerAlifritz::new(&[1.0, 1.1, 0.5]);
        let machine = model.machine(1.0);
        let ln_z = normalizer_z_for_length_one_parent(&machine).ln();
        // Observed single-column homolog edge (parent char aligned to child char).
        let ln_w_edge = machine.ln_start(0) + machine.ln_end(0);
        let ln_root = model.ln_root_prior(&[1]);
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
