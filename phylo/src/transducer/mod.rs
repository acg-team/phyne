//! Pluggable evolutionary indel models expressed as finite pair transducers.
//!
//! The alignment likelihood factorises over the edges of a (rooted) phylogenetic
//! tree: given an [ancestral alignment](crate::alignment::AncestralAlignment) all
//! internal sequences are observed, so
//!
//! ```text
//! ln P(alignment, tree) = ln_root_prior(root_len) + sum_edges ln P(child | parent, t_edge)
//! ```
//!
//! Each edge conditional `P(child | parent, t)` is the score of a
//! [pair transducer](PairMachine) built by a [`TransducerModel`] for the branch
//! length `t` and evaluated column by column with [`ln_path_score`].
//!
//! Models live in submodules (e.g. [`tkf`]) and implement [`TransducerModel`],
//! which keeps the scoring code independent of any particular indel model
//! (TKF91/TKF92, cumulative indel model, finite-state continuous-time machines,
//! ...).

use std::fmt::Display;

use crate::likelihood::ParamRange;

mod cost;
pub use cost::*;
mod dp;
pub use dp::{ln_path_score, logsumexp, Accum};
mod machine;
pub use machine::{PairMachine, PairState};

mod reestimate;
pub mod tkf;
pub use reestimate::ReestimateResult;

/// How a model's root prior and edge normalizer decompose over a sequence.
///
/// Both are linear potentials: an empty sequence contributes `base`, the first
/// character contributes `start`, and every further character contributes
/// `step`. The two modes differ only in what counts as a "first character".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PotentialMode {
    /// `start` is paid at the beginning of every run of characters (fragment),
    /// `step` for every additional character in that run.
    PerFragment,
    /// `start` is paid once, for the very first character of the sequence,
    /// `step` for every additional character regardless of gaps.
    PerLength,
}

/// A pluggable evolutionary indel model represented as a conditionally-normalised
/// pair transducer (a pair HMM that reads a parent sequence and emits a child
/// sequence).
///
/// Implementors only need to describe the model: how to build the transducer for
/// a given branch length, the root-sequence prior, and the model parameters for
/// optimisation. Scoring of a pairwise alignment is done generically by
/// [`ln_path_score`].
pub trait TransducerModel: Clone + Display {
    /// Builds the pair transducer for a branch of the given length.
    ///
    /// The returned [`PairMachine`] is conditionally normalised, i.e. it models
    /// `P(child | parent)`. This is where a model may need to do real work (for
    /// example numerically integrating transition-probability ODEs); the resulting
    /// machine can be cached per edge.
    fn machine(&self, time: f64) -> PairMachine;

    /// Log prior of the root sequence, expressed as a function of the lengths of
    /// the root's fragments (the observed/fixed fragmentation of the root). The
    /// sum of `root_fragments` is the root sequence length; an empty slice means
    /// an empty root. The transducer is content-independent (indel-only), and
    /// substitutions are scored separately.
    fn ln_root_prior(&self, root_fragments: &[usize]) -> f64;

    /// The model parameters, in the order used by the optimisers.
    fn params(&self) -> &[f64];

    /// Sets the parameter at `idx`.
    fn set_param(&mut self, idx: usize, value: f64);

    /// Returns the valid range for the parameter at `idx`, inclusive.
    fn param_range(&self, idx: usize) -> ParamRange;

    /// Log-normalizer applied to each edge score given the *parent*'s fragment
    /// lengths, so that `P(child | parent)` is properly conditioned. The edge
    /// score becomes `ln P(child | parent) = path_score - edge_normalizer(...)`.
    /// Defaults to no normalization.
    ///
    /// Models whose per-edge scoring re-counts the parent's fragment-length
    /// factors (e.g. the BAli-Phy-style TKF transducer adds `(1-r) r^(L-1)` for
    /// every inherited Match/Delete fragment) should subtract the same factors
    /// here, since the parent sequence was already charged for them by its own
    /// prior / ancestral edge.
    fn edge_normalizer(&self, _parent_fragments: &[usize]) -> f64 {
        0.0
    }

    /// How [`TransducerModel::ln_root_prior`] and
    /// [`TransducerModel::edge_normalizer`] decompose over a sequence, used by
    /// the single-node re-estimation DP to score a candidate sequence
    /// incrementally.
    ///
    /// The default is [`PotentialMode::PerFragment`], which matches the
    /// fragment-aware TKF92 priors.
    fn potential_mode(&self) -> PotentialMode {
        PotentialMode::PerFragment
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use super::*;

    #[derive(Clone, Debug)]
    struct Dummy {
        params: Vec<f64>,
    }

    impl Display for Dummy {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "Dummy")
        }
    }

    impl TransducerModel for Dummy {
        fn machine(&self, time: f64) -> PairMachine {
            PairMachine::from_fn(
                vec![PairState::Match, PairState::Insert, PairState::Delete],
                vec![0.0; 3],
                vec![0.0; 3],
                |_, _| -time,
                0.0,
            )
        }

        fn ln_root_prior(&self, _root_fragments: &[usize]) -> f64 {
            0.0
        }

        fn params(&self) -> &[f64] {
            &self.params
        }

        fn set_param(&mut self, idx: usize, value: f64) {
            self.params[idx] = value;
        }

        fn param_range(&self, _idx: usize) -> ParamRange {
            crate::likelihood::PARAM_RANGE_POSITIVE
        }
    }

    #[test]
    fn trait_is_implementable_and_usable() {
        let model = Dummy { params: vec![1.0] };
        let machine = model.machine(0.5);
        assert_eq!(machine.n_states(), 3);
        let score = ln_path_score(
            &machine,
            &[PairState::Match, PairState::Insert],
            Accum::Forward,
        );
        assert!(score.is_finite());
        assert_eq!(model.ln_root_prior(&[]), 0.0);
        assert_eq!(model.ln_root_prior(&[2, 2]), 0.0);
        assert_eq!(model.params(), &[1.0]);
    }
}
