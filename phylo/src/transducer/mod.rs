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

mod cost;
pub use cost::*;
pub mod h20;
pub use h20::{H20Machine, H20Params, H20Transducer};
mod indel_cost;
pub use indel_cost::*;
mod dp;
pub use dp::{ln_path_score, logsumexp, Accum};
mod machine;
pub use machine::{EdgeMachine, PairState};
mod params;
pub use params::TransducerParams;
mod prior;
pub use prior::NodePrior;

mod reestimate;
pub use reestimate::{ReestimateResult, Reestimator, SetReestimateResult};

/// Compatibility re-export of the TKF transducers, which now live next to the
/// rest of the TKF models in [`crate::tkf_model::transducer`].
pub use crate::tkf_model::transducer as tkf;

/// Strategy that builds the [`EdgeMachine`] for a branch of a given length.
///
/// Implementors describe a family of pair transducers; the parameters are owned
/// by the [`Transducer`] and passed in on every call, so the strategy itself is
/// usually stateless.
pub trait PairMachine: Clone + Display {
    /// The parameter layout this strategy interprets.
    type Params: TransducerParams;

    /// Builds the conditional [`EdgeMachine`] for a branch of length `time`.
    fn for_edge(&self, time: f64, params: &Self::Params) -> EdgeMachine;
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
    type Params: TransducerParams;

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

// The trait's getters/wrappers look like a duplicate of this struct's fields.
// All trait fns could be moved to this struct, however keeping the trait is what lets the
// consumers (cost, re-estimation, optimisers) be generic over a single `T`
// (a `Transducer`) instead of repeating the `M, R, P, S` parameters everywhere.

/// A transducer model composed from a pair machine, a root prior and an edge
/// parent prior, all interpreting the same typed parameters.
///
/// This is the blanket implementation of [`Transducer`]: models are usually thin
/// aliases of it with concrete strategies, e.g. the TKF92 presets.
#[derive(Clone)]
pub struct ComposedTransducer<M, R, P>
where
    M: PairMachine,
    R: NodePrior<Params = <M as PairMachine>::Params>,
    P: NodePrior<Params = <M as PairMachine>::Params>,
{
    pair_machine: M,
    root_prior: R,
    parent_prior: P,
    params: <M as PairMachine>::Params,
}

impl<M, R, P> ComposedTransducer<M, R, P>
where
    M: PairMachine,
    R: NodePrior<Params = <M as PairMachine>::Params>,
    P: NodePrior<Params = <M as PairMachine>::Params>,
{
    /// Composes the three strategies and validates the parameters.
    pub fn compose(pair_machine: M, root_prior: R, parent_prior: P, params: &[f64]) -> Self {
        Self {
            pair_machine,
            root_prior,
            parent_prior,
            params: <M as PairMachine>::Params::from_slice(params),
        }
    }

    /// The model parameters.
    pub fn params(&self) -> &<M as PairMachine>::Params {
        &self.params
    }
}

impl<M, R, P> Transducer for ComposedTransducer<M, R, P>
where
    M: PairMachine,
    R: NodePrior<Params = <M as PairMachine>::Params>,
    P: NodePrior<Params = <M as PairMachine>::Params>,
{
    type Params = <M as PairMachine>::Params;

    fn pair_machine(&self) -> &impl PairMachine<Params = Self::Params> {
        &self.pair_machine
    }

    fn root_prior(&self) -> &impl NodePrior<Params = Self::Params> {
        &self.root_prior
    }

    fn parent_prior(&self) -> &impl NodePrior<Params = Self::Params> {
        &self.parent_prior
    }

    fn params(&self) -> &Self::Params {
        &self.params
    }

    fn params_mut(&mut self) -> &mut Self::Params {
        &mut self.params
    }
}

impl<M, R, P> Default for ComposedTransducer<M, R, P>
where
    M: PairMachine + Default,
    R: NodePrior<Params = <M as PairMachine>::Params> + Default,
    P: NodePrior<Params = <M as PairMachine>::Params> + Default,
{
    /// Composes the default strategies with the validated default parameters.
    fn default() -> Self {
        Self {
            pair_machine: M::default(),
            root_prior: R::default(),
            parent_prior: P::default(),
            params: <M as PairMachine>::Params::from_slice(&[]),
        }
    }
}

impl<M, R, P> Display for ComposedTransducer<M, R, P>
where
    M: PairMachine,
    R: NodePrior<Params = <M as PairMachine>::Params>,
    P: NodePrior<Params = <M as PairMachine>::Params>,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} (machine: {}, root prior: {}, parent prior: {})",
            self.params, self.pair_machine, self.root_prior, self.parent_prior
        )
    }
}
