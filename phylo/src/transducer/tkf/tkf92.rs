//! The TKF92 indel model expressed as an exact per-edge pair [`TransducerModel`].
//!
//! TKF92 is TKF91 on an alphabet of indivisible, geometrically-distributed
//! fragments. On a single edge the exact probability of an event run of length
//! `L` with per-site event factor `f` is `e^f * (1 + e^f)^(L-1) * r^L`, which
//! decomposes onto per-site transducer weights:
//!
//! * start a run:  `r * e^f`
//! * continue a run: `r * (1 + e^f)`
//! * start a new run of a different event: `r * e^{f'}`
//!
//! and an `eta` correction when an insertion immediately follows a deletion.
//! There is no block structure: every pairwise-alignment column contributes one
//! transition.

use std::fmt::Display;

use crate::likelihood::{ParamRange, PARAM_RANGE_UNIT_INTERVAL_EXCLUSIVE};
use crate::transducer::{PairMachine, PairState, TransducerModel};

/// Default `lambda` if an invalid value is provided.
pub const DEFAULT_LAMBDA: f64 = 1.0;
/// Default `mu` if an invalid value is provided.
pub const DEFAULT_MU: f64 = 1.1;
/// Default `r` if an invalid value is provided.
pub const DEFAULT_R: f64 = 0.5;

/// For the function [`u`]: only for shorter times than this we use the Taylor approximation.
static SHORT_TIME_U: f64 = 1e-5;
/// The critical threshold used for condition 4 of [`u`].
static X86_CRITICAL_THRESHOLD_U: f64 = 1e-11;

/// TKF92 indel model, parameterised by `lambda`, `mu` and `r`, implemented as an
/// exact per-edge pair transducer.
#[derive(Clone, Debug, PartialEq)]
pub struct TKF92Transducer {
    /// `[lambda, mu, r]`.
    params: Vec<f64>,
    /// precomputed `ln(r)`.
    ln_r: f64,
    /// precomputed `ln((1 - r) / r)`.
    ln_one_minus_r_over_r: f64,
}

impl TKF92Transducer {
    /// Creates a TKF92 transducer from `[lambda, mu, r]`. Invalid parameters are
    /// replaced by defaults.
    pub fn new(params: &[f64]) -> Self {
        let mut params = params.to_vec();
        params.resize(3, 0.0);
        validate_lambda_mu(&mut params);
        validate_r(&mut params);
        let r = params[2];
        Self {
            params,
            ln_r: r.ln(),
            ln_one_minus_r_over_r: ((-r).ln_1p()) - r.ln(),
        }
    }

    /// The insertion rate `lambda`.
    pub fn lambda(&self) -> f64 {
        self.params[0]
    }

    /// The deletion rate `mu`.
    pub fn mu(&self) -> f64 {
        self.params[1]
    }

    /// The fragment length parameter `r`.
    pub fn r(&self) -> f64 {
        self.params[2]
    }
}

impl TransducerModel for TKF92Transducer {
    fn machine(&self, time: f64) -> PairMachine {
        let lambda = self.lambda();
        let mu = self.mu();
        let ln_beta = ln_beta(lambda, mu, time);
        let ln_h1 = ln_h1(lambda, mu, ln_beta, time);
        let ln_n0 = ln_n0(mu, ln_beta);
        let ln_insertion = lambda.ln() + ln_beta + self.ln_one_minus_r_over_r;
        let ln_eta = eta(lambda, mu, ln_beta, time);
        let ln_r = self.ln_r;
        // Immortal-link factor of the child sequence (see TKF links model). It is
        // a per-edge constant, so adding it to every start (and to the empty path)
        // multiplies the whole edge score by `1 - lambda * beta` exactly once.
        let ln_immortal_link = ln_i1(lambda, ln_beta);

        // states: 0 = Match, 1 = Insert, 2 = Delete
        let factors = [ln_h1, ln_insertion, ln_n0];
        let class = vec![PairState::Match, PairState::Insert, PairState::Delete];
        // The geometric fragment factor `r` is carried only by the Insert state:
        // inserted fragments are new (so their length factor is emitted by this
        // edge), whereas Match/Delete columns belong to fragments inherited from
        // the parent, whose length factor is already accounted for in the root /
        // ancestor prior.
        let fragment_factor = |state: usize| if state == 1 { ln_r } else { 0.0 };
        let ln_start = vec![
            ln_immortal_link + fragment_factor(0) + factors[0],
            ln_immortal_link + fragment_factor(1) + factors[1],
            ln_immortal_link + fragment_factor(2) + factors[2],
        ];
        let ln_end = vec![0.0; 3];
        let ln_start_to_end = ln_immortal_link;

        PairMachine::from_fn(
            class,
            ln_start,
            ln_end,
            |src, dest| {
                let emission = if src == dest {
                    factors[src].exp().ln_1p()
                } else {
                    factors[dest]
                };
                let base = fragment_factor(dest) + emission;
                // insertion immediately following a deletion
                if src == 2 && dest == 1 {
                    base + ln_eta
                } else {
                    base
                }
            },
            ln_start_to_end,
        )
    }

    fn ln_root_prior(&self, root_fragments: &[usize]) -> f64 {
        // Fragment-aware TKF91 root prior. The number of root fragments is
        // geometric (parameter `1 - q`, `q = lambda/mu`), and each fragment of
        // length `L` has geometric length probability `(1 - r) r^(L-1)`:
        //     P(root) = (1 - q) * prod_fragments [ q * (1 - r) * r^(L_f - 1) ].
        // An empty root corresponds to the immortal link not spawning a fragment,
        // which has probability `1 - q`.
        let q = self.lambda() / self.mu();
        if root_fragments.is_empty() {
            return (1.0 - q).ln();
        }
        let ln_one_minus_r = (1.0 - self.r()).ln();
        let mut logl = (1.0 - q).ln();
        for &length in root_fragments {
            logl += q.ln() + ln_one_minus_r + (length as f64 - 1.0) * self.ln_r;
        }
        logl
    }

    fn params(&self) -> &[f64] {
        &self.params
    }

    fn set_param(&mut self, idx: usize, value: f64) {
        self.params[idx] = value;
        if idx == 2 {
            self.ln_r = value.ln();
            self.ln_one_minus_r_over_r = (-value).ln_1p() - value.ln();
        }
    }

    fn param_range(&self, idx: usize) -> ParamRange {
        match idx {
            0 => (f64::EPSILON, self.mu() - f64::EPSILON),
            1 => (self.lambda() + f64::EPSILON, f64::MAX),
            2 => PARAM_RANGE_UNIT_INTERVAL_EXCLUSIVE,
            _ => panic!("invalid TKF92 parameter index: {idx}"),
        }
    }
}

impl Display for TKF92Transducer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "TKF92 transducer with lambda = {}, mu = {}, r = {}",
            self.lambda(),
            self.mu(),
            self.r()
        )
    }
}

/// Validates `lambda` and `mu`, replacing invalid values by defaults.
fn validate_lambda_mu(params: &mut [f64]) {
    let lambda = params[0];
    let mu = params[1];
    if lambda <= 0.0 && mu <= 0.0 {
        params[0] = DEFAULT_LAMBDA;
        params[1] = DEFAULT_MU;
    } else if lambda <= 0.0 {
        params[0] = 0.9 * mu;
    } else if mu <= lambda {
        params[1] = lambda / 0.9;
    }
}

/// Validates `r`, replacing invalid values by the default.
fn validate_r(params: &mut [f64]) {
    if params[2] <= 0.0 || params[2] >= 1.0 {
        params[2] = DEFAULT_R;
    }
}

/// Returns `ln(1 - exp(x))` in a numerically stable way for `x <= 0`.
fn ln1mexp(x: f64) -> f64 {
    assert!(x <= 0.0, "ln1mexp is only defined for x <= 0 but x is {x}");
    if x < -std::f64::consts::LN_2 {
        (-x.exp()).ln_1p()
    } else {
        (-x.exp_m1()).ln()
    }
}

/// Returns `ln(beta(t))` for a branch of length `t`.
fn ln_beta(lambda: f64, mu: f64, time: f64) -> f64 {
    let expo = (lambda - mu) * time;
    let term1 = ln1mexp(expo);
    let ln_ratio = expo + lambda.ln() - mu.ln();
    let term2 = mu.ln() + ln1mexp(ln_ratio);
    term1 - term2
}

/// Returns `ln(p''_1)`, the immortal-link insertion factor.
fn ln_i1(lambda: f64, ln_beta: f64) -> f64 {
    ln1mexp(ln_beta + lambda.ln())
}

/// Returns `ln(p_1)`, the homologous character survival factor.
fn ln_h1(lambda: f64, mu: f64, ln_beta: f64, time: f64) -> f64 {
    -mu * time + ln_i1(lambda, ln_beta)
}

/// Returns `ln(p'_0)`, the deletion factor.
fn ln_n0(mu: f64, ln_beta: f64) -> f64 {
    let x = mu.ln() + ln_beta;
    if x > 0.0 {
        0.0
    } else {
        x
    }
}

/// Returns the `eta` correction used when an insertion follows a deletion.
fn eta(lambda: f64, mu: f64, ln_beta: f64, time: f64) -> f64 {
    if time == 0.0 {
        return -std::f64::consts::LN_2;
    }
    u(lambda, mu, time) + ln_i1(lambda, ln_beta) - ln_n0(mu, ln_beta) - lambda.ln() - ln_beta
}

/// Returns `ln(1 - e^{-mu*t} - mu*beta)`.
fn u(lambda: f64, mu: f64, time: f64) -> f64 {
    let critical = (-lambda * time).exp() == 1.0
        || (-mu * time).exp() == 1.0
        || ((lambda - mu) * time).exp() == 1.0
        || ((mu - lambda) - mu * (-lambda * time).exp() + lambda * (-mu * time).exp()).abs()
            <= X86_CRITICAL_THRESHOLD_U;
    if critical && time < SHORT_TIME_U {
        return lambda.ln() + mu.ln() + 2.0 * time.ln() - 2.0f64.ln()
            + (-(lambda + 4.0 * mu) * time / 3.0).ln_1p();
    }
    let term1 = (lambda - mu) * time;
    let term2 = ((mu - lambda) - mu * (-lambda * time).exp() + lambda * (-mu * time).exp()).ln();
    let term3 = -(mu - lambda * ((lambda - mu) * time).exp()).ln();
    term1 + term2 + term3
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use std::path::Path;

    use approx::assert_relative_eq;
    use rstest::rstest;

    use super::*;
    use crate::alignment::{Alignment, AncestralAlignment, Mapping, Sequences, MASA};
    use crate::likelihood::ModelSearchCost;
    use crate::phylo_info::{PhyloInfo, PhyloInfoBuilder};
    use crate::tkf_model::tkf92::blocks_of_alignment;
    use crate::tkf_model::{TKF92FixedIndelCostBuilder, TKF92IndelCostBuilder};
    use crate::transducer::{logsumexp, TransducerIndelCostBuilder};
    use crate::tree::tree_parser::from_newick;
    use crate::tree::NodeIdx;
    use crate::{record_wo_desc as record, tree};

    #[test]
    fn machine_has_three_emitting_states() {
        let model = TKF92Transducer::new(&[1.0, 1.1, 0.5]);
        let machine = model.machine(1.0);
        assert_eq!(machine.n_states(), 3);
        assert_eq!(machine.class(0), PairState::Match);
        assert_eq!(machine.class(1), PairState::Insert);
        assert_eq!(machine.class(2), PairState::Delete);
    }

    #[test]
    fn machine_weights_are_finite() {
        let model = TKF92Transducer::new(&[1.0, 1.1, 0.5]);
        let machine = model.machine(0.3);
        for src in 0..machine.n_states() {
            assert!(machine.ln_start(src).is_finite());
            assert!(machine.ln_end(src).is_finite());
            for dest in 0..machine.n_states() {
                assert!(machine.ln_trans(src, dest).is_finite());
            }
        }
    }

    #[test]
    fn insert_after_delete_includes_eta() {
        let model = TKF92Transducer::new(&[1.0, 1.1, 0.5]);
        let time = 0.7;
        let machine = model.machine(time);
        let ln_beta = ln_beta(model.lambda(), model.mu(), time);
        let ln_eta = eta(model.lambda(), model.mu(), ln_beta, time);
        // D -> I should differ from the baseline other-state transition by eta.
        assert_relative_eq!(
            machine.ln_trans(2, 1),
            machine.ln_trans(0, 1) + ln_eta,
            epsilon = 1e-12
        );
    }

    #[test]
    fn immortal_link_term_is_applied() {
        let model = TKF92Transducer::new(&[1.0, 1.1, 0.5]);
        let time = 0.7;
        let machine = model.machine(time);
        let ln_beta = ln_beta(model.lambda(), model.mu(), time);
        let ln_immortal = ln_i1(model.lambda(), ln_beta);
        assert!(ln_immortal < 0.0);
        // The empty pairwise alignment contributes exactly the immortal-link term.
        assert_relative_eq!(machine.ln_start_to_end(), ln_immortal, epsilon = 1e-12);
        // Every start includes the immortal-link term once; only the Insert start
        // carries the geometric fragment factor `r`.
        let h1 = ln_h1(model.lambda(), model.mu(), ln_beta, time);
        let ins = model.lambda().ln() + ln_beta + model.ln_one_minus_r_over_r;
        assert_relative_eq!(machine.ln_start(0), ln_immortal + h1, epsilon = 1e-12);
        assert_relative_eq!(
            machine.ln_start(1),
            ln_immortal + model.ln_r + ins,
            epsilon = 1e-12
        );
    }

    fn binomial(n: usize, k: usize) -> f64 {
        let mut result = 1.0;
        for i in 0..k {
            result *= (n - i) as f64 / (i + 1) as f64;
        }
        result
    }

    #[test]
    fn root_prior_is_fragment_aware() {
        let model = TKF92Transducer::new(&[1.0, 1.1, 0.5]);
        let q = model.lambda() / model.mu();
        let r = model.r();
        // Empty root: immortal link spawns no fragment.
        assert_relative_eq!(model.ln_root_prior(&[]).exp(), 1.0 - q, epsilon = 1e-12);
        // `m` single-column fragments: P = (1-q) * (q * (1-r))^m.
        for m in 1..8usize {
            let fragments = vec![1; m];
            let expected = (1.0 - q) * (q * (1.0 - r)).powi(m as i32);
            assert_relative_eq!(
                model.ln_root_prior(&fragments).exp(),
                expected,
                epsilon = 1e-12
            );
            // A single fragment of length m contributes the length factor (1-r) r^{m-1}.
            let one_fragment = vec![m];
            let expected_one = (1.0 - q) * q * (1.0 - r) * r.powi((m - 1) as i32);
            assert_relative_eq!(
                model.ln_root_prior(&one_fragment).exp(),
                expected_one,
                epsilon = 1e-12
            );
        }
    }

    #[test]
    fn marginal_length_distribution_matches_fragment_mixture() {
        // Pure cancellation check of the marginal identity used to derive the
        // equilibrium root length distribution:
        //   sum_n (1-q) q^n C(m-1,n-1)(1-r)^n r^{m-n} = q p (1-p)^(m-1).
        let model = TKF92Transducer::new(&[1.0, 1.1, 0.5]);
        let q = model.lambda() / model.mu();
        let r = model.r();
        let p = (1.0 - q) * (1.0 - r);
        for m in 1..8usize {
            let mut mixture = 0.0;
            for n in 1..=m {
                mixture += (1.0 - q)
                    * q.powi(n as i32)
                    * binomial(m - 1, n - 1)
                    * (1.0 - r).powi(n as i32)
                    * r.powi((m - n) as i32);
            }
            let closed = q * p * (1.0 - p).powi((m - 1) as i32);
            assert_relative_eq!(mixture, closed, epsilon = 1e-12);
        }
    }

    /// Computes `normal - variable` for the 2-leaf cherry tree `(A:1.0,B:1.0)R`,
    /// where `normal` is the integrated [`TKF92IndelCostBuilder`] cost and `variable`
    /// is the per-edge [`TKF92Transducer`] cost.
    fn tkf92_normal_minus_variable_cherry(r: &[u8], a: &[u8], b: &[u8]) -> f64 {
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
            TransducerIndelCostBuilder::new(TKF92Transducer::new(&params), phylo).build();
        ModelSearchCost::cost(&normal) - variable.logl()
    }

    /// The per-edge [`TKF92Transducer`] cost agrees with the integrated
    /// [`TKF92IndelCostBuilder`] cost for single-column-fragment cherry MSAs in
    /// which no column has insertions on more than one edge (Dollo-consistent).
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
    // #[case::triple_double(b"AAA", b"A--", b"-AA")] does not work since the root seq prior is fragmented
    // freely
    fn agrees_with_integrated_tkf92(#[case] r: &[u8], #[case] a: &[u8], #[case] b: &[u8]) {
        let diff = tkf92_normal_minus_variable_cherry(r, a, b);
        println!("diff {diff}");
        assert_relative_eq!(diff, 0.0, epsilon = 1e-8);
    }

    /// Same as [`tkf92_normal_minus_variable_cherry`] but for the three-leaf tree
    /// `((A:1.0,B:2.0)I:0.3,C:1.5)R:0.4;`, where `A`, `B` and the internal node
    /// `I` all carry the sequence previously used for `A`, and `C` the one used
    /// for `B`.
    fn tkf92_normal_minus_variable_three_leaves(r: &[u8], a: &[u8], b: &[u8]) -> f64 {
        let tree = tree!("((A:1.0,B:2.0)I:0.3,C:1.5)R:0.4;");
        let seqs = Sequences::new_unchecked(vec![
            record!("R", r),
            record!("I", a),
            record!("A", a),
            record!("B", a),
            record!("C", b),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        let phylo = PhyloInfo { msa, tree };
        let params = [1.0, 1.1, 0.5];
        let normal = TKF92IndelCostBuilder::new(&params, phylo.clone())
            .build()
            .unwrap();
        let variable =
            TransducerIndelCostBuilder::new(TKF92Transducer::new(&params), phylo).build();
        ModelSearchCost::cost(&normal) - variable.logl()
    }

    /// Same as [`agrees_with_integrated_tkf92`] but on the three-leaf tree
    /// `((A:1.0,B:2.0)I:0.3,C:1.5)R:0.4;`, reusing the cherry sequences on
    /// `A`, `B`, `I` (cherry `A`) and `C` (cherry `B`).
    #[rstest]
    #[case::homolog(b"A", b"A", b"A")]
    #[case::deletion_in_b(b"A", b"A", b"-")]
    #[case::insertion_in_a(b"-", b"A", b"-")]
    #[case::eta(b"A-", b"-A", b"A-")]
    fn agrees_with_integrated_tkf92_three_leaves(
        #[case] r: &[u8],
        #[case] a: &[u8],
        #[case] b: &[u8],
    ) {
        let diff = tkf92_normal_minus_variable_three_leaves(r, a, b);
        println!("diff {diff}");
        assert_relative_eq!(diff, 0.0, epsilon = 1e-8);
    }

    /// Presence row of `node` over the full MSA, as `A` for a character and `-`
    /// for a gap.
    fn node_row(phylo: &PhyloInfo<MASA>, node: &NodeIdx) -> Vec<u8> {
        let mapping: &Mapping = match node {
            NodeIdx::Internal(_) => phylo.msa.ancestral_map(node),
            NodeIdx::Leaf(_) => phylo.msa.leaf_map(node),
        };
        mapping
            .iter()
            .map(|position| if position.is_some() { b'A' } else { b'-' })
            .collect()
    }

    /// All fragmentations of an edge helper's pairwise alignment: the observed
    /// borders plus every subset of the silent internal boundaries.
    fn pairwise_fragmentations(edge: &PhyloInfo<MASA>) -> Vec<Vec<usize>> {
        let borders = blocks_of_alignment(&edge.msa);
        let n = edge.msa.len();
        let silent: Vec<usize> = (1..n).filter(|i| !borders.contains(i)).collect();
        (0..(1u32 << silent.len()))
            .map(|mask| {
                let mut fragmentation = borders.clone();
                for (k, &position) in silent.iter().enumerate() {
                    if (mask >> k) & 1 == 1 {
                        fragmentation.push(position);
                    }
                }
                fragmentation.sort_unstable();
                fragmentation
            })
            .collect()
    }

    /// Helper cherry for the prior of `row`'s fragments under `fragmentation` (an
    /// empty fragmentation means the observed runs): both children are
    /// zero-length copies of the concatenated fragments, so the fixed cost is a
    /// pure prior. Also returns the fragmentation with one cut at each fragment
    /// end.
    fn prior_helper(row: &[u8], fragmentation: &[usize]) -> (PhyloInfo<MASA>, Vec<usize>) {
        let mut fragment_ends = Vec::new();
        let mut total_length = 0;
        let mut run = 0;
        for (i, &c) in row.iter().enumerate() {
            if c != b'-' {
                run += 1;
                if fragmentation.contains(&(i + 1)) {
                    total_length += run;
                    fragment_ends.push(total_length);
                    run = 0;
                }
            } else if run > 0 {
                total_length += run;
                fragment_ends.push(total_length);
                run = 0;
            }
        }
        if run > 0 {
            total_length += run;
            fragment_ends.push(total_length);
        }

        let concatenated = vec![b'A'; total_length];
        let tree = from_newick("(C:0.0,D:0.0)P;").unwrap().pop().unwrap();
        let seqs = Sequences::new_unchecked(vec![
            record!("P", &concatenated),
            record!("C", &concatenated),
            record!("D", &concatenated),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        (PhyloInfo { msa, tree }, fragment_ends)
    }

    /// Helper cherry for the edge above `node`: `P` is the parent, `C` the child,
    /// and `D` a copy of the parent on a zero-length branch (inert in the fixed
    /// cost). `from_aligned_with_ancestral` drops the columns where parent and
    /// child are both gaps, i.e. exactly the transducer's pairwise projection.
    fn edge_helper(phylo: &PhyloInfo<MASA>, node: &NodeIdx) -> PhyloInfo<MASA> {
        let parent = phylo.tree.parent(node).expect("non-root node has a parent");
        let blen = phylo.tree.node(node).blen;
        let parent_row = node_row(phylo, &parent);
        let child_row = node_row(phylo, node);

        let tree = from_newick(&format!("(C:{blen},D:0.0)P;"))
            .unwrap()
            .pop()
            .unwrap();
        let seqs = Sequences::new_unchecked(vec![
            record!("P", &parent_row),
            record!("C", &child_row),
            record!("D", &parent_row),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        PhyloInfo { msa, tree }
    }

    /// Per-edge transducer factor, obtained by summing `TKF92FixedIndelCostBuilder`
    /// over every fragmentation of the edge's pairwise alignment and dividing out
    /// the parent's fragment prior for the same fragmentation.
    fn fixed_fragmentation_sum(edge: &PhyloInfo<MASA>, params: &[f64]) -> f64 {
        let parent = edge.tree.by_id("P").idx;

        let mut acc = f64::NEG_INFINITY;
        for fragmentation in pairwise_fragmentations(edge) {
            let fixed =
                TKF92FixedIndelCostBuilder::new(params, fragmentation.clone(), edge.clone())
                    .build()
                    .unwrap();
            let parent_prior = fixed_prior(edge, &parent, &fragmentation, params);
            acc = logsumexp(acc, ModelSearchCost::cost(&fixed) - parent_prior);
        }
        acc
    }

    /// Fragment-aware prior of `node` under `fragmentation`, reconstructed from
    /// the fixed-fragmentation cost.
    fn fixed_prior(
        phylo: &PhyloInfo<MASA>,
        node: &NodeIdx,
        fragmentation: &[usize],
        params: &[f64],
    ) -> f64 {
        let (helper, fragment_ends) = prior_helper(&node_row(phylo, node), fragmentation);
        fixed_prior_from_helper(&helper, &fragment_ends, params)
    }

    /// Root prior reconstructed from the fixed-fragmentation cost. Uses the
    /// observed root runs only; there is no integration over fragmentations.
    fn ln_root_prior(phylo: &PhyloInfo<MASA>, params: &[f64]) -> f64 {
        let (helper, fragment_ends) = prior_helper(&node_row(phylo, &phylo.tree.root), &[]);
        fixed_prior_from_helper(&helper, &fragment_ends, params)
    }

    /// Prior reconstructed from a prior helper phylo and its fragmentation.
    fn fixed_prior_from_helper(
        prior: &PhyloInfo<MASA>,
        fragment_ends: &[usize],
        params: &[f64],
    ) -> f64 {
        let fixed = TKF92FixedIndelCostBuilder::new(params, fragment_ends.to_vec(), prior.clone())
            .build()
            .unwrap();
        ModelSearchCost::cost(&fixed)
    }

    /// Whole-tree transducer logl reconstructed from the per-edge
    /// fixed-fragmentation sums plus the root's observed-run prior.
    fn predicted_transducer_logl(phylo: &PhyloInfo<MASA>, params: &[f64]) -> f64 {
        let mut total = ln_root_prior(phylo, params);
        for node in phylo.tree.preorder() {
            if *node == phylo.tree.root {
                continue;
            }
            let edge = edge_helper(phylo, node);
            total += fixed_fragmentation_sum(&edge, params);
        }
        total
    }

    /// Builds the MSA and checks the transducer against the per-edge
    /// fixed-fragmentation reconstruction.
    fn check_transducer_matches_fixed_fragmentation_sum(
        ids: &[&str],
        rows: &[&[u8]],
        newick: &str,
    ) {
        let params = [1.0, 1.1, 0.5];
        let tree = from_newick(newick).unwrap().pop().unwrap();
        let seqs = Sequences::new_unchecked(
            ids.iter()
                .zip(rows.iter())
                .map(|(id, row)| record!(*id, *row))
                .collect(),
        );
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        let phylo = PhyloInfo { msa, tree };
        let transducer =
            TransducerIndelCostBuilder::new(TKF92Transducer::new(&params), phylo.clone()).build();
        let predicted = predicted_transducer_logl(&phylo, &params);
        println!(
            "{newick}: transducer = {}, predicted = {}",
            transducer.logl(),
            predicted
        );
        assert_relative_eq!(predicted, transducer.logl(), epsilon = 1e-8);
    }

    /// An all-present block of length `seq.len()` on every edge.
    #[rstest]
    #[case(b"A")]
    #[case(b"AA")]
    #[case(b"AAA")]
    #[case(b"AAAA")]
    fn all_present_long_block_matches_fixed_fragmentation_sum(#[case] seq: &[u8]) {
        check_transducer_matches_fixed_fragmentation_sum(
            &["R", "A", "B"],
            &[seq, seq, seq],
            "(A:1.0,B:1.0)R;",
        );
    }

    /// Long blocks on the same pairwise alignment: a homolog run, a deletion run
    /// and an insertion run (the deletion is immediately followed by the
    /// insertion, so `eta` fires), with the parent also carrying a long run.
    #[test]
    fn long_homolog_deletion_insertion_with_eta_matches_fixed_fragmentation_sum() {
        check_transducer_matches_fixed_fragmentation_sum(
            &["R", "A", "B"],
            &[b"AAAA----", b"AA----AA", b"----AA--"],
            "(A:1.0,B:1.0)R;",
        );
    }

    /// On each edge: a long deletion block, then a long block in which the edge
    /// is absent, then a long insertion block. The intervening both-gap columns
    /// are dropped from the pairwise alignment, so the edge scores as a deletion
    /// run followed by an insertion run (`eta`).
    #[test]
    fn eta_after_deletion_across_nothing_block() {
        check_transducer_matches_fixed_fragmentation_sum(
            &["R", "A", "B"],
            &[b"AA----", b"----AA", b"--AA--"],
            "(A:1.0,B:1.0)R;",
        );
    }

    /// Mixed tree with an internal edge, different branch lengths, and homolog,
    /// deletion and insertion columns.
    #[test]
    fn arbitrary_tree_and_msa_match_fixed_fragmentation_sum() {
        check_transducer_matches_fixed_fragmentation_sum(
            &["R", "I1", "A", "B", "C"],
            &[b"AA--A", b"AA---", b"A-A--", b"--AA-", b"----A"],
            "((A:1.0,B:2.0)I1:0.7,C:1.5)R:0.4;",
        );
    }

    /// An edge whose endpoints are both all-gap must contribute only its
    /// immortal-link factor; here `R` and `C` are empty on that edge.
    #[test]
    fn empty_pairwise_alignment_matches_fixed_fragmentation_sum() {
        check_transducer_matches_fixed_fragmentation_sum(
            &["R", "I", "A", "B", "C"],
            &[b"--", b"AA", b"AA", b"AA", b"--"],
            "((A:1.0,B:1.0)I:1.0,C:1.0)R:0.4;",
        );
    }

    /// Asserts that the per-edge fixed-fragmentation reconstruction matches the
    /// transducer for one phylo, and returns the absolute difference.
    fn check_phylo_against_fixed_fragmentation_sum(phylo: &PhyloInfo<MASA>, params: &[f64]) -> f64 {
        let actual = TransducerIndelCostBuilder::new(TKF92Transducer::new(params), phylo.clone())
            .build()
            .logl();
        let predicted = predicted_transducer_logl(phylo, params);
        let diff = (predicted - actual).abs();
        assert_relative_eq!(predicted, actual, epsilon = 1e-8);
        diff
    }

    /// Cross-check on the AliSim datasets used by the re-estimation brute-force
    /// tests. These MSAs contain long blocks with several contributors, where the
    /// transducer cannot be compared to a single global fixed/unfixed cost, but
    /// the per-edge fixed-fragmentation sum must still match exactly.
    #[test]
    fn simulated_msas_match_fixed_fragmentation_sum() {
        let params = [1.0, 1.1, 0.5];
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/transducer/simulated");
        let mut n_datasets = 0usize;
        let mut max_abs_diff = 0.0f64;

        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("fa") {
                continue;
            }
            let tree_path = path.with_extension("full.treefile");
            let phylo = PhyloInfoBuilder::with_attrs(&path, &tree_path)
                .build_with_ancestors()
                .unwrap();
            max_abs_diff =
                max_abs_diff.max(check_phylo_against_fixed_fragmentation_sum(&phylo, &params));
            n_datasets += 1;
        }

        assert!(
            n_datasets >= 64,
            "expected at least 64 simulated datasets, found {n_datasets}"
        );
        println!("checked {n_datasets} simulated datasets; max |diff| = {max_abs_diff:.3e}");
    }

    /// Same check on the exponentially-branched AliSim datasets.
    #[test]
    fn simulated_exp_msas_match_fixed_fragmentation_sum() {
        let params = [1.0, 1.1, 0.5];
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/transducer/simulated_exp");
        let mut n_datasets = 0usize;
        let mut max_abs_diff = 0.0f64;

        for entry in std::fs::read_dir(&root).unwrap() {
            let dir = entry.unwrap().path();
            if !dir.is_dir() {
                continue;
            }
            let path = dir.join("sim.fa");
            let tree_path = dir.join("sim.full.treefile");
            if !path.exists() || !tree_path.exists() {
                continue;
            }
            let phylo = PhyloInfoBuilder::with_attrs(&path, &tree_path)
                .build_with_ancestors()
                .unwrap();
            max_abs_diff =
                max_abs_diff.max(check_phylo_against_fixed_fragmentation_sum(&phylo, &params));
            n_datasets += 1;
        }

        assert!(
            n_datasets >= 24,
            "expected at least 24 simulated datasets, found {n_datasets}"
        );
        println!(
            "checked {n_datasets} exponentially-branched datasets; max |diff| = {max_abs_diff:.3e}"
        );
    }
}
