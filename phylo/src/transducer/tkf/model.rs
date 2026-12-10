//! Composed TKF92 transducer model: an edge machine, a root prior and an edge
//! parent prior (normaliser), each an independent strategy.

use std::fmt::Display;

use crate::likelihood::{ParamRange, PARAM_RANGE_UNIT_INTERVAL_EXCLUSIVE};
use crate::transducer::{EdgeMachine, NodePrior, PairMachine, TransducerModel};

pub(crate) const DEFAULT_LAMBDA: f64 = 1.0;
pub(crate) const DEFAULT_MU: f64 = 1.1;
pub(crate) const DEFAULT_R: f64 = 0.5;

/// Validates `lambda` and `mu`, replacing invalid values by defaults.
pub(crate) fn validate_lambda_mu(params: &mut [f64]) {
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
pub(crate) fn validate_r(params: &mut [f64]) {
    if params[2] <= 0.0 || params[2] >= 1.0 {
        params[2] = DEFAULT_R;
    }
}

/// TKF92 model composed from three independent strategies.
#[derive(Clone)]
pub struct TKF92Model<M: EdgeMachine, R: NodePrior, P: NodePrior> {
    machine: M,
    root_prior: R,
    parent_prior: P,
    params: Vec<f64>,
}

impl<M: EdgeMachine, R: NodePrior, P: NodePrior> TKF92Model<M, R, P> {
    /// Composes the three strategies and validates the parameters.
    pub fn compose(machine: M, root_prior: R, parent_prior: P, params: &[f64]) -> Self {
        let mut params = params.to_vec();
        params.resize(3, 0.0);
        validate_lambda_mu(&mut params);
        validate_r(&mut params);
        Self {
            machine,
            root_prior,
            parent_prior,
            params,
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

    /// The edge machine strategy.
    pub fn edge_machine(&self) -> &M {
        &self.machine
    }

    /// The root prior strategy.
    pub fn root_prior(&self) -> &R {
        &self.root_prior
    }

    /// The edge parent prior (normaliser) strategy.
    pub fn parent_prior(&self) -> &P {
        &self.parent_prior
    }
}

impl<M: EdgeMachine, R: NodePrior, P: NodePrior> TransducerModel for TKF92Model<M, R, P> {
    fn machine(&self, time: f64) -> PairMachine {
        self.machine.machine(time, &self.params)
    }

    fn ln_root_prior(&self, root_fragments: &[usize]) -> f64 {
        self.root_prior.ln_prior(root_fragments, &self.params)
    }

    fn edge_normalizer(&self, parent_fragments: &[usize]) -> f64 {
        self.parent_prior.ln_prior(parent_fragments, &self.params)
    }

    fn params(&self) -> &[f64] {
        &self.params
    }

    fn set_param(&mut self, idx: usize, value: f64) {
        self.params[idx] = value;
    }

    fn param_range(&self, idx: usize) -> ParamRange {
        match idx {
            0 => (f64::EPSILON, self.mu() - f64::EPSILON),
            1 => (self.lambda() + f64::EPSILON, f64::MAX),
            2 => PARAM_RANGE_UNIT_INTERVAL_EXCLUSIVE,
            _ => panic!("invalid TKF92 parameter index: {idx}"),
        }
    }

    fn root_prior_context_bits(&self) -> usize {
        self.root_prior.context_bits()
    }

    fn parent_prior_context_bits(&self) -> usize {
        self.parent_prior.context_bits()
    }

    fn root_prior_next_context(&self, context: usize, has_char: bool) -> usize {
        self.root_prior.next_context(context, has_char)
    }

    fn parent_prior_next_context(&self, context: usize, has_char: bool) -> usize {
        self.parent_prior.next_context(context, has_char)
    }

    fn root_prior_base(&self) -> f64 {
        self.root_prior.base(&self.params)
    }

    fn parent_prior_base(&self) -> f64 {
        self.parent_prior.base(&self.params)
    }

    fn root_prior_increment(&self, prev_context: usize, has_char: bool) -> f64 {
        self.root_prior
            .increment(prev_context, has_char, &self.params)
    }

    fn parent_prior_increment(&self, prev_context: usize, has_char: bool) -> f64 {
        self.parent_prior
            .increment(prev_context, has_char, &self.params)
    }
}

impl<M: EdgeMachine, R: NodePrior, P: NodePrior> Display for TKF92Model<M, R, P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "TKF92 with lambda = {}, mu = {}, r = {} (machine: {}, root prior: {}, parent prior: {})",
            self.lambda(),
            self.mu(),
            self.r(),
            self.machine,
            self.root_prior,
            self.parent_prior
        )
    }
}
