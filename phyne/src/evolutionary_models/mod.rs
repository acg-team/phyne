use std::fmt::Display;

use dyn_clone::DynClone;
use nalgebra::{DMatrix, DVector};

use crate::alphabets::Alphabet;
use crate::Result;

/// The type alias for the instantaneous rate matrix (`Q`) in evolutionary models.
pub type RateMatrix = DMatrix<f64>;
/// The type alias for the transition probability matrix (`P(t)`) in evolutionary models.
pub type ProbabilityMatrix = DMatrix<f64>;
/// The type alias for the stationary frequency vector (`π`) in evolutionary models.
pub type FreqVector = DVector<f64>;

/// The optimisation strategy for character frequencies in evolutionary models.
#[derive(Clone, clap::ValueEnum, Debug, Copy)]
pub enum FrequencyOptimisation {
    /// The empirical frequencies are calculated from the alignment.
    /// This will not necessarily increase the likelihood.
    Empirical,
    /// The frequencies are estimated using maximum likelihood during model optimisation.
    /// Currently not implemented (see issue #227).
    Estimated,
    /// The frequencies are fixed and not optimised.
    Fixed,
}

/// The epsilon value used to determine degenerate frequencies (cases when all but one frequency value is effectively
/// non-zero).
pub(crate) const FREQUENCY_EPSILON: f64 = 1e-10;

pub trait EvoModel: Display + DynClone {
    fn p(&self, time: f64) -> ProbabilityMatrix;
    fn q(&self) -> &RateMatrix;
    fn rate(&self, i: u8, j: u8) -> f64;
    fn params(&self) -> &[f64];
    fn set_param(&mut self, param: usize, value: f64);
    fn freqs(&self) -> &FreqVector;
    fn set_freqs(&mut self, pi: FreqVector) -> Result<()>;
    fn n(&self) -> usize;
    fn alphabet() -> &'static Alphabet
    where
        Self: Sized;
}

