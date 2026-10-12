//! TKF indel models expressed as [`TransducerModel`](crate::transducer::TransducerModel)s.
//!
//! Each model builds a three-state (Match/Insert/Delete)
//! [`PairMachine`](crate::transducer::PairMachine) for a branch length from its
//! parameters.

mod tkf92;
pub use tkf92::*;
