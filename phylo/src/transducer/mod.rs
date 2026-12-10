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
//! [edge machine](EdgeMachine) built by a [`TransducerModel`] for the branch
//! length `t` and evaluated column by column with [`ln_path_score`].
//!
//! Models implement [`TransducerModel`] and live in submodules, e.g. the TKF
//! transducers in [`crate::tkf_model::transducer`] (re-exported here as [`tkf`]).
//! That keeps the scoring code independent of any particular indel model
//! (TKF91/TKF92, cumulative indel model, finite-state continuous-time machines,
//! ...).

use std::fmt::Display;

use crate::alignment::Mapping;
use crate::likelihood::ParamRange;

mod cost;
pub use cost::*;
mod dp;
pub use dp::{ln_path_score, logsumexp, Accum};
mod machine;
pub use machine::{EdgeMachine, PairState};

mod reestimate;
pub use reestimate::ReestimateResult;

/// Compatibility re-export of the TKF transducers, which now live next to the
/// rest of the TKF models in [`crate::tkf_model::transducer`].
pub use crate::tkf_model::transducer as tkf;

/// Strategy that builds the [`EdgeMachine`] for a branch of a given length.
///
/// Implementors describe a family of pair transducers and hold only model-level
/// configuration; the built [`EdgeMachine`] holds the weights of one concrete
/// branch.
pub trait PairMachine: Clone + Display {
    /// Builds the conditional [`EdgeMachine`] for a branch of length `time`.
    fn for_edge(&self, time: f64, params: &[f64]) -> EdgeMachine;
}

/// A prior (or normaliser) over a node's sequence, expressed as a linear
/// potential: an empty sequence contributes `base`, the first character of a
/// "unit" contributes `start`, and every further character contributes `step`.
///
/// The same trait is used for the root prior and for the edge parent prior
/// (normaliser); the two are independent, so they can be different types.
pub trait NodePrior: Clone + Display {
    /// Prior of a complete observed sequence, given the node's mapping.
    ///
    /// The mapping encodes the node's presence pattern (`Some` = a character at
    /// that alignment column); each prior decides how to summarise it, e.g. via
    /// [`fragment_lengths`] or the sequence length.
    fn ln_prior(&self, mapping: &Mapping, params: &[f64]) -> f64;

    /// Contribution of an empty sequence.
    fn base(&self, params: &[f64]) -> f64;

    /// Contribution of the first character of a unit.
    fn start(&self, params: &[f64]) -> f64;

    /// Contribution of every further character of a unit.
    fn step(&self, params: &[f64]) -> f64;

    /// `(base, start, step)` in one value.
    fn coefficients(&self, params: &[f64]) -> PriorCoefficients {
        PriorCoefficients {
            base: self.base(params),
            start: self.start(params),
            step: self.step(params),
        }
    }

    /// Number of persistent context bits this prior needs across columns.
    /// Stateless priors override this to `0`.
    fn context_bits(&self) -> usize {
        1
    }

    /// Advances the persistent context by one column and returns the new value.
    ///
    /// The prior decides what the bit means: the previous column's presence
    /// (fragment-based priors) or whether any character has been placed yet
    /// (sequence-length priors).
    fn next_context(&self, prev_context: usize, has_char: bool) -> usize;

    /// Per-column increment given the previous context and current presence.
    fn increment(&self, prev_context: usize, has_char: bool, params: &[f64]) -> f64 {
        self.coefficients(params).increment(prev_context, has_char)
    }
}

/// The linear coefficients of a [`NodePrior`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PriorCoefficients {
    pub base: f64,
    pub start: f64,
    pub step: f64,
}

impl PriorCoefficients {
    /// Per-column increment for these coefficients, given the current presence
    /// and the prior's persistent `context` bit (bit 0: start vs continue).
    pub fn increment(&self, prev_context: usize, has_char: bool) -> f64 {
        if !has_char {
            return 0.0;
        }
        if prev_context & 1 == 0 {
            self.start
        } else {
            self.step
        }
    }
}

/// A stateless prior that contributes nothing.
///
/// Used as the default root prior / edge normaliser of a [`TransducerModel`];
/// it is also the edge parent prior of the plain TKF92 transducer, whose edge
/// machine is already a proper `P(child | parent)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZeroPrior;

impl NodePrior for ZeroPrior {
    fn ln_prior(&self, _mapping: &Mapping, _params: &[f64]) -> f64 {
        0.0
    }

    fn base(&self, _params: &[f64]) -> f64 {
        0.0
    }

    fn start(&self, _params: &[f64]) -> f64 {
        0.0
    }

    fn step(&self, _params: &[f64]) -> f64 {
        0.0
    }

    fn context_bits(&self) -> usize {
        0
    }

    fn next_context(&self, prev_context: usize, _has_char: bool) -> usize {
        prev_context
    }
}

impl Display for ZeroPrior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "no prior")
    }
}

/// Lengths of the maximal runs of present positions in `mapping`.
///
/// For example `[Some(0), Some(1), None, Some(2)]` has fragments `[2, 1]`.
pub fn fragment_lengths(mapping: &Mapping) -> Vec<usize> {
    let mut fragments = Vec::with_capacity(mapping.len().div_ceil(2));
    let mut run = 0usize;
    for position in mapping {
        if position.is_some() {
            run += 1;
        } else if run > 0 {
            fragments.push(run);
            run = 0;
        }
    }
    if run > 0 {
        fragments.push(run);
    }
    fragments
}

/// Builds a mapping with the given fragment lengths, e.g. `[2, 2]` becomes
/// `[Some(0), Some(1), None, Some(0), Some(1)]`. Test-only convenience.
#[cfg(test)]
pub(crate) fn mapping_from_fragments(fragments: &[usize]) -> Mapping {
    let mut mapping = Vec::with_capacity(fragments.iter().sum::<usize>() + fragments.len());
    let mut position = 0usize;
    for (idx, &length) in fragments.iter().enumerate() {
        if idx > 0 {
            mapping.push(None);
        }
        for _ in 0..length {
            mapping.push(Some(position));
            position += 1;
        }
    }
    mapping
}

/// A pluggable evolutionary indel model represented as a conditionally-normalised
/// pair transducer (a pair HMM that reads a parent sequence and emits a child
/// sequence).
///
/// Implementors only need to describe the model: how to build the edge machine
/// for a given branch length, the root-sequence prior, and the model parameters
/// for optimisation. Scoring of a pairwise alignment is done generically by
/// [`ln_path_score`].
pub trait TransducerModel: Clone + Display {
    /// Builds the edge machine for a branch of the given length.
    ///
    /// The returned [`EdgeMachine`] is conditionally normalised, i.e. it models
    /// `P(child | parent)`. This is where a model may need to do real work (for
    /// example numerically integrating transition-probability ODEs); the resulting
    /// machine can be cached per edge.
    fn edge_machine(&self, time: f64) -> EdgeMachine;

    /// The model parameters, in the order used by the optimisers.
    fn params(&self) -> &[f64];

    /// Sets the parameter at `idx`.
    fn set_param(&mut self, idx: usize, value: f64);

    /// Returns the valid range for the parameter at `idx`, inclusive.
    fn param_range(&self, idx: usize) -> ParamRange;

    /// Strategy generating the root-sequence prior. Defaults to [`ZeroPrior`].
    fn root_prior(&self) -> &impl NodePrior {
        &ZeroPrior
    }

    /// Strategy producing the edge parent prior (normaliser). Defaults to
    /// [`ZeroPrior`], i.e. no normalisation.
    fn parent_prior(&self) -> &impl NodePrior {
        &ZeroPrior
    }

    /// Log prior of the root sequence, given the root's mapping (its observed
    /// presence pattern; an empty mapping means an empty root). The transducer is
    /// content-independent (indel-only), and substitutions are scored separately.
    fn ln_root_prior(&self, root_mapping: &Mapping) -> f64 {
        self.root_prior().ln_prior(root_mapping, self.params())
    }

    /// Log-normalizer applied to each edge score given the *parent*'s mapping,
    /// so that `P(child | parent)` is properly conditioned. The edge
    /// score becomes `ln P(child | parent) = path_score - edge_normalizer(...)`.
    /// Defaults to no normalization.
    ///
    /// Models whose per-edge scoring re-counts the parent's fragment-length
    /// factors (e.g. the BAli-Phy-style TKF transducer adds `(1-r) r^(L-1)` for
    /// every inherited Match/Delete fragment) should subtract the same factors
    /// here, since the parent sequence was already charged for them by its own
    /// prior / ancestral edge.
    fn edge_normalizer(&self, parent_mapping: &Mapping) -> f64 {
        self.parent_prior().ln_prior(parent_mapping, self.params())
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
        fn edge_machine(&self, time: f64) -> EdgeMachine {
            EdgeMachine::from_fn(
                vec![PairState::Match, PairState::Insert, PairState::Delete],
                vec![0.0; 3],
                vec![0.0; 3],
                |_, _| -time,
                0.0,
            )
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
        let machine = model.edge_machine(0.5);
        assert_eq!(machine.n_states(), 3);
        let score = ln_path_score(
            &machine,
            &[PairState::Match, PairState::Insert],
            Accum::Forward,
        );
        assert!(score.is_finite());
        assert_eq!(model.ln_root_prior(&mapping_from_fragments(&[])), 0.0);
        assert_eq!(model.ln_root_prior(&mapping_from_fragments(&[2, 2])), 0.0);
        assert_eq!(model.params(), &[1.0]);
    }
}
