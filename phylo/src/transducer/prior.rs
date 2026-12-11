//! Node priors: root priors and edge parent priors (normalisers).

use std::fmt::Display;

use crate::alignment::Mapping;

use super::TransducerParams;

/// A prior (or normaliser) over a node's sequence, expressed as a linear
/// potential: an empty sequence contributes `base`, the first character of a
/// "unit" contributes `start`, and every further character contributes `step`.
///
/// The same trait is used for the root prior and for the edge parent prior
/// (normaliser); the two are independent, so they can be different types. The
/// parameters are owned by the [`Transducer`](super::Transducer) and passed in
/// on every call.
pub trait NodePrior: Clone + Display {
    /// The parameter layout this prior interprets.
    type Params: TransducerParams;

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
