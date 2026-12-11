//! TKF indel models expressed as [`Transducer`](crate::transducer::Transducer)s.
//!
//! Each model builds a three-state (Match/Insert/Delete)
//! [`EdgeMachine`](crate::transducer::EdgeMachine) for a branch length from its
//! parameters.

mod params;
pub use params::*;
mod priors;
pub use priors::*;
mod tkf92;
pub use tkf92::*;
mod tkf92_alifritz;
pub use tkf92_alifritz::*;
