//! Sequence priors used as root priors or as edge parent priors (normalisers).
//!
//! Each prior is a [`NodePrior`]: a linear potential over a node's sequence,
//! described by `base`, `start`, `step` and the way its context advances. The
//! same prior can be evaluated for a complete observed sequence
//! ([`NodePrior::ln_prior`]) and incrementally by the re-estimation DP.
//!
//! The parameters are owned by the transducer and passed to the prior on every
//! call, so the priors themselves are stateless.

use std::fmt::Display;

use crate::alignment::Mapping;
use crate::transducer::NodePrior;

use super::Tkf92Params;

fn q(params: &Tkf92Params) -> f64 {
    params.lambda() / params.mu()
}

fn r(params: &Tkf92Params) -> f64 {
    params.r()
}

/// Lengths of the maximal runs of present positions in `mapping`.
///
/// For example `[Some(0), Some(1), None, Some(2)]` has fragments `[2, 1]`.
fn fragment_lengths(mapping: &Mapping) -> Vec<usize> {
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

/// ALIFRITZ's marginal sequence-length equilibrium prior, summing over all
/// fragmentations of a sequence of total length `len`.
pub(crate) fn logprob_of_seqlen(q: f64, r: f64, len: usize) -> f64 {
    if len == 0 {
        return (1.0 - q).ln();
    }
    (1.0 - q).ln() + q.ln() + (1.0 - r).ln() + (len as f64 - 1.0) * ((1.0 - r) * q + r).ln()
}

/// Fragment-aware equilibrium prior, using the observed maximal runs:
/// `(1-q) * prod_fragments [ q (1-r) r^(L-1) ]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FragmentAwarePrior;

impl NodePrior for FragmentAwarePrior {
    type Params = Tkf92Params;

    fn ln_prior(&self, mapping: &Mapping, params: &Tkf92Params) -> f64 {
        let fragments = fragment_lengths(mapping);
        let base = self.base(params);
        if fragments.is_empty() {
            return base;
        }
        let start = self.start(params);
        let step = self.step(params);
        base + fragments
            .iter()
            .map(|&length| start + (length as f64 - 1.0) * step)
            .sum::<f64>()
    }

    fn base(&self, params: &Tkf92Params) -> f64 {
        (1.0 - q(params)).ln()
    }

    fn start(&self, params: &Tkf92Params) -> f64 {
        q(params).ln() + (1.0 - r(params)).ln()
    }

    fn step(&self, params: &Tkf92Params) -> f64 {
        r(params).ln()
    }

    fn next_context(&self, _prev_context: usize, has_char: bool) -> usize {
        usize::from(has_char)
    }
}

impl Display for FragmentAwarePrior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "fragment-aware prior")
    }
}

/// The fragment-length part of the fragment-aware prior,
/// `prod_fragments [ (1-r) r^(L-1) ]`, i.e. the factors an Alifritz-style
/// conditional transducer re-charges on inherited fragments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FragmentLengthPrior;

impl NodePrior for FragmentLengthPrior {
    type Params = Tkf92Params;

    fn ln_prior(&self, mapping: &Mapping, params: &Tkf92Params) -> f64 {
        let start = self.start(params);
        let step = self.step(params);
        fragment_lengths(mapping)
            .iter()
            .map(|&length| start + (length as f64 - 1.0) * step)
            .sum::<f64>()
    }

    fn base(&self, _params: &Tkf92Params) -> f64 {
        0.0
    }

    fn start(&self, params: &Tkf92Params) -> f64 {
        (1.0 - r(params)).ln()
    }

    fn step(&self, params: &Tkf92Params) -> f64 {
        r(params).ln()
    }

    fn next_context(&self, _prev_context: usize, has_char: bool) -> usize {
        usize::from(has_char)
    }
}

impl Display for FragmentLengthPrior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "fragment-length prior")
    }
}

/// Marginal sequence-length prior: sums over all fragmentations, so only the
/// total sequence length matters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeqLenPrior;

impl NodePrior for SeqLenPrior {
    type Params = Tkf92Params;

    fn ln_prior(&self, mapping: &Mapping, params: &Tkf92Params) -> f64 {
        let len = mapping.iter().filter(|position| position.is_some()).count();
        logprob_of_seqlen(q(params), r(params), len)
    }

    fn base(&self, params: &Tkf92Params) -> f64 {
        (1.0 - q(params)).ln()
    }

    fn start(&self, params: &Tkf92Params) -> f64 {
        q(params).ln() + (1.0 - r(params)).ln()
    }

    fn step(&self, params: &Tkf92Params) -> f64 {
        ((1.0 - r(params)) * q(params) + r(params)).ln()
    }

    fn next_context(&self, prev_context: usize, has_char: bool) -> usize {
        prev_context | usize::from(has_char)
    }
}

impl Display for SeqLenPrior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "sequence-length prior")
    }
}

/// No prior at all (used as the edge normaliser of models that do not re-charge
/// the parent's fragment factors).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZeroPrior;

impl NodePrior for ZeroPrior {
    type Params = Tkf92Params;

    fn ln_prior(&self, _mapping: &Mapping, _params: &Tkf92Params) -> f64 {
        0.0
    }

    fn base(&self, _params: &Tkf92Params) -> f64 {
        0.0
    }

    fn start(&self, _params: &Tkf92Params) -> f64 {
        0.0
    }

    fn step(&self, _params: &Tkf92Params) -> f64 {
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
