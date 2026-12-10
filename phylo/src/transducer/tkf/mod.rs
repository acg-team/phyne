//! TKF indel models expressed as [`TransducerModel`](crate::transducer::TransducerModel)s.
//!
//! Each model builds a three-state (Match/Insert/Delete)
//! [`PairMachine`](crate::transducer::PairMachine) for a branch length from its
//! parameters.

mod model;
pub use model::*;
mod priors;
pub use priors::*;
mod tkf92;
pub use tkf92::*;
mod tkf92_alifritz;
pub use tkf92_alifritz::*;

// I can have a trait that is pairhmm, and another that is norm
