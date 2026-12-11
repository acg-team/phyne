//! TKF92 parameters in a fixed, typed layout.

use std::fmt::Display;

use crate::likelihood::{ParamRange, PARAM_RANGE_UNIT_INTERVAL_EXCLUSIVE};
use crate::tkf_model::tkf91::validate_lambda_mu;
use crate::tkf_model::tkf92::validate_r;
use crate::transducer::TransducerParams;

/// The TKF92 parameters `[lambda, mu, r]`.
///
/// Stored as a fixed array so the flat slice handed to the optimisers and the
/// typed accessors used by the strategies cannot disagree about the layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tkf92Params([f64; 3]);

impl Tkf92Params {
    /// The insertion rate `lambda`.
    pub fn lambda(&self) -> f64 {
        self.0[0]
    }

    /// The deletion rate `mu`.
    pub fn mu(&self) -> f64 {
        self.0[1]
    }

    /// The fragment length parameter `r`.
    pub fn r(&self) -> f64 {
        self.0[2]
    }
}

impl TransducerParams for Tkf92Params {
    /// Invalid parameters are replaced by defaults.
    fn from_slice(params: &[f64]) -> Self {
        let mut values = [0.0; 3];
        let n = params.len().min(3);
        values[..n].copy_from_slice(&params[..n]);
        validate_lambda_mu(&mut values);
        validate_r(&mut values);
        Self(values)
    }

    fn as_slice(&self) -> &[f64] {
        &self.0
    }

    fn set(&mut self, idx: usize, value: f64) {
        self.0[idx] = value;
    }

    fn range(&self, idx: usize) -> ParamRange {
        match idx {
            0 => (f64::EPSILON, self.mu() - f64::EPSILON),
            1 => (self.lambda() + f64::EPSILON, f64::MAX),
            2 => PARAM_RANGE_UNIT_INTERVAL_EXCLUSIVE,
            _ => panic!("invalid TKF92 parameter index: {idx}"),
        }
    }
}

impl Default for Tkf92Params {
    /// The validated defaults (`DEFAULT_LAMBDA`, `DEFAULT_MU`, `DEFAULT_R`).
    fn default() -> Self {
        Self::from_slice(&[])
    }
}

impl Display for Tkf92Params {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "lambda = {}, mu = {}, r = {}",
            self.lambda(),
            self.mu(),
            self.r()
        )
    }
}
