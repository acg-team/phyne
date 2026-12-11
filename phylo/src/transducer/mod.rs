//! Pluggable evolutionary indel models expressed as finite pair transducers.
//!
//! The alignment likelihood factorises over the edges of a (rooted) phylogenetic
//! tree: given an [ancestral alignment](crate::alignment::AncestralAlignment) all
//! internal sequences are observed, so
//!
//! ```text
//! ln P(alignment, tree) = ln P(root) + sum_edges ln P(child | parent, t_edge)
//! ```
//!
//! Each edge conditional `P(child | parent, t)` is the score of a
//! [edge machine](EdgeMachine) built by a [`Transducer`] for the branch
//! length `t` and evaluated column by column with [`ln_path_score`].
//!
//! Models implement [`Transducer`] and live in submodules, e.g. the TKF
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
pub use reestimate::{ReestimateResult, Reestimator};

/// Compatibility re-export of the TKF transducers, which now live next to the
/// rest of the TKF models in [`crate::tkf_model::transducer`].
pub use crate::tkf_model::transducer as tkf;

/// The parameters of a transducer model, in a fixed, typed layout.
///
/// Strategies ([`PairMachine`], [`NodePrior`]) are handed this typed value, so a
/// machine and its priors cannot disagree about the index layout. The optimisers
/// see the flat slice from [`ModelParams::as_slice`].
pub trait ModelParams: Clone + Display {
    /// Builds the parameters from the optimiser's flat slice, validating them.
    fn from_slice(params: &[f64]) -> Self;

    /// The flat parameter vector used by the optimisers.
    fn as_slice(&self) -> &[f64];

    /// Sets the parameter at `idx`.
    fn set(&mut self, idx: usize, value: f64);

    /// The valid range for the parameter at `idx`, inclusive.
    fn range(&self, idx: usize) -> ParamRange;
}

/// Strategy that builds the [`EdgeMachine`] for a branch of a given length.
///
/// Implementors describe a family of pair transducers; the parameters are owned
/// by the [`Transducer`] and passed in on every call, so the strategy itself is
/// usually stateless.
pub trait PairMachine: Clone + Display {
    /// The parameter layout this strategy interprets.
    type Params: ModelParams;

    /// Builds the conditional [`EdgeMachine`] for a branch of length `time`.
    fn for_edge(&self, time: f64, params: &Self::Params) -> EdgeMachine;
}

/// A prior (or normaliser) over a node's sequence, expressed as a linear
/// potential: an empty sequence contributes `base`, the first character of a
/// "unit" contributes `start`, and every further character contributes `step`.
///
/// The same trait is used for the root prior and for the edge parent prior
/// (normaliser); the two are independent, so they can be different types. The
/// parameters are owned by the [`Transducer`] and passed in on every call.
pub trait NodePrior: Clone + Display {
    /// The parameter layout this prior interprets.
    type Params: ModelParams;

    /// Prior of a complete observed sequence, given the node's mapping.
    ///
    /// The mapping encodes the node's presence pattern (`Some` = a character at
    /// that alignment column); each prior decides how to summarise it, e.g. via
    /// the fragment lengths or the sequence length.
    fn ln_prior(&self, mapping: &Mapping, params: &Self::Params) -> f64;

    /// Contribution of an empty sequence.
    fn base(&self, params: &Self::Params) -> f64;

    /// Contribution of the first character of a unit.
    fn start(&self, params: &Self::Params) -> f64;

    /// Contribution of every further character of a unit.
    fn step(&self, params: &Self::Params) -> f64;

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

    /// Weight of a character at a column, given the persistent context.
    ///
    /// Gaps contribute nothing; the empty-sequence contribution is
    /// [`NodePrior::base`]. The default pays `start` on the first character of a
    /// unit (context bit 0 clear) and `step` afterwards, but a prior with more
    /// context bits or another rule can override it.
    fn increment(&self, prev_context: usize, params: &Self::Params) -> f64 {
        if prev_context & 1 == 0 {
            self.start(params)
        } else {
            self.step(params)
        }
    }
}

/// A pluggable evolutionary indel model represented as a conditionally-normalised
/// pair transducer (a pair HMM that reads a parent sequence and emits a child
/// sequence).
///
/// The model owns the parameters; the default methods below pair them with the
/// machine/prior strategies so callers never pass parameters themselves. Scoring
/// of a pairwise alignment is done generically by [`ln_path_score`].
pub trait Transducer: Clone + Display {
    /// The model parameters, in the typed layout the strategies expect.
    type Params: ModelParams;

    /// The pair-machine strategy that builds the conditionally-normalised
    /// [`EdgeMachine`] for a branch length (`P(child | parent)`).
    fn pair_machine(&self) -> &impl PairMachine<Params = Self::Params>;

    /// The root-sequence prior strategy. It is evaluated on the root's mapping
    /// (its observed presence pattern; an empty mapping means an empty root).
    fn root_prior(&self) -> &impl NodePrior<Params = Self::Params>;

    /// The edge parent prior (normaliser). It is evaluated on the parent's
    /// mapping and its log value is subtracted from every edge score, so that
    /// `P(child | parent)` is properly conditioned. A model without normalisation
    /// returns a zero prior, e.g. the TKF92 `ZeroPrior`.
    fn parent_prior(&self) -> &impl NodePrior<Params = Self::Params>;

    /// The model parameters.
    fn params(&self) -> &Self::Params;

    /// Mutable access to the model parameters.
    fn params_mut(&mut self) -> &mut Self::Params;

    /// Builds the edge machine for a branch of length `time`.
    fn edge_machine(&self, time: f64) -> EdgeMachine {
        self.pair_machine().for_edge(time, self.params())
    }

    /// Log prior of the root sequence.
    fn root_ln_prior(&self, mapping: &Mapping) -> f64 {
        self.root_prior().ln_prior(mapping, self.params())
    }

    /// Empty-sequence contribution of the root prior.
    fn root_base(&self) -> f64 {
        self.root_prior().base(self.params())
    }

    /// Per-character root-prior weight for the given context.
    fn root_increment(&self, prev_context: usize) -> f64 {
        self.root_prior().increment(prev_context, self.params())
    }

    /// Advances the root prior's context by one column.
    fn root_next_context(&self, prev_context: usize, has_char: bool) -> usize {
        self.root_prior().next_context(prev_context, has_char)
    }

    /// Number of persistent context bits of the root prior.
    fn root_context_bits(&self) -> usize {
        self.root_prior().context_bits()
    }

    /// Log value of the edge parent normaliser.
    fn parent_ln_prior(&self, mapping: &Mapping) -> f64 {
        self.parent_prior().ln_prior(mapping, self.params())
    }

    /// Empty-sequence contribution of the parent prior.
    fn parent_base(&self) -> f64 {
        self.parent_prior().base(self.params())
    }

    /// Per-character parent-prior weight for the given context.
    fn parent_increment(&self, prev_context: usize) -> f64 {
        self.parent_prior().increment(prev_context, self.params())
    }

    /// Advances the parent prior's context by one column.
    fn parent_next_context(&self, prev_context: usize, has_char: bool) -> usize {
        self.parent_prior().next_context(prev_context, has_char)
    }

    /// Number of persistent context bits of the parent prior.
    fn parent_context_bits(&self) -> usize {
        self.parent_prior().context_bits()
    }
}

/// A transducer model composed from a pair machine, a root prior and an edge
/// parent prior, all interpreting the same typed parameters.
///
/// This is the blanket implementation of [`Transducer`]: models are usually thin
/// aliases of it with concrete strategies, e.g. the TKF92 presets.
#[derive(Clone)]
pub struct ComposedTransducer<M, R, P, S>
where
    S: ModelParams,
    M: PairMachine<Params = S>,
    R: NodePrior<Params = S>,
    P: NodePrior<Params = S>,
{
    pair_machine: M,
    root_prior: R,
    parent_prior: P,
    params: S,
}

impl<M, R, P, S> ComposedTransducer<M, R, P, S>
where
    S: ModelParams,
    M: PairMachine<Params = S>,
    R: NodePrior<Params = S>,
    P: NodePrior<Params = S>,
{
    /// Composes the three strategies and validates the parameters.
    pub fn compose(pair_machine: M, root_prior: R, parent_prior: P, params: &[f64]) -> Self {
        Self {
            pair_machine,
            root_prior,
            parent_prior,
            params: S::from_slice(params),
        }
    }

    /// The model parameters.
    pub fn params(&self) -> &S {
        &self.params
    }
}

impl<M, R, P, S> Transducer for ComposedTransducer<M, R, P, S>
where
    S: ModelParams,
    M: PairMachine<Params = S>,
    R: NodePrior<Params = S>,
    P: NodePrior<Params = S>,
{
    type Params = S;

    fn pair_machine(&self) -> &impl PairMachine<Params = S> {
        &self.pair_machine
    }

    fn root_prior(&self) -> &impl NodePrior<Params = S> {
        &self.root_prior
    }

    fn parent_prior(&self) -> &impl NodePrior<Params = S> {
        &self.parent_prior
    }

    fn params(&self) -> &S {
        &self.params
    }

    fn params_mut(&mut self) -> &mut S {
        &mut self.params
    }
}

impl<M, R, P, S> Display for ComposedTransducer<M, R, P, S>
where
    S: ModelParams,
    M: PairMachine<Params = S>,
    R: NodePrior<Params = S>,
    P: NodePrior<Params = S>,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} (machine: {}, root prior: {}, parent prior: {})",
            self.params, self.pair_machine, self.root_prior, self.parent_prior
        )
    }
}
