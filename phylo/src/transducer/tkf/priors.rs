//! Sequence priors used as root priors or as edge parent priors (normalisers).
//!
//! Each prior is a [`NodePrior`]: a linear potential over a node's sequence,
//! described by `base`, `start`, `step` and a [`PotentialMode`]. The same prior
//! can be evaluated for a complete observed sequence ([`NodePrior::ln_prior`])
//! and incrementally by the re-estimation DP.

use std::fmt::Display;

use crate::transducer::{NodePrior, PotentialMode};

fn q(params: &[f64]) -> f64 {
    params[0] / params[1]
}

fn r(params: &[f64]) -> f64 {
    params[2]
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
    fn ln_prior(&self, fragments: &[usize], params: &[f64]) -> f64 {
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

    fn base(&self, params: &[f64]) -> f64 {
        (1.0 - q(params)).ln()
    }

    fn start(&self, params: &[f64]) -> f64 {
        q(params).ln() + (1.0 - r(params)).ln()
    }

    fn step(&self, params: &[f64]) -> f64 {
        r(params).ln()
    }

    fn mode(&self) -> PotentialMode {
        PotentialMode::PerFragment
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
    fn ln_prior(&self, fragments: &[usize], params: &[f64]) -> f64 {
        let start = self.start(params);
        let step = self.step(params);
        fragments
            .iter()
            .map(|&length| start + (length as f64 - 1.0) * step)
            .sum::<f64>()
    }

    fn base(&self, _params: &[f64]) -> f64 {
        0.0
    }

    fn start(&self, params: &[f64]) -> f64 {
        (1.0 - r(params)).ln()
    }

    fn step(&self, params: &[f64]) -> f64 {
        r(params).ln()
    }

    fn mode(&self) -> PotentialMode {
        PotentialMode::PerFragment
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
    fn ln_prior(&self, fragments: &[usize], params: &[f64]) -> f64 {
        let len: usize = fragments.iter().sum();
        logprob_of_seqlen(q(params), r(params), len)
    }

    fn base(&self, params: &[f64]) -> f64 {
        (1.0 - q(params)).ln()
    }

    fn start(&self, params: &[f64]) -> f64 {
        q(params).ln() + (1.0 - r(params)).ln()
    }

    fn step(&self, params: &[f64]) -> f64 {
        ((1.0 - r(params)) * q(params) + r(params)).ln()
    }

    fn mode(&self) -> PotentialMode {
        PotentialMode::PerLength
    }

    fn context_bits(&self) -> usize {
        1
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
    fn ln_prior(&self, _fragments: &[usize], _params: &[f64]) -> f64 {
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

    fn mode(&self) -> PotentialMode {
        PotentialMode::PerFragment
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
