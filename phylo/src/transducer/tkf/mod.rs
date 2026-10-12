//! TKF indel models expressed as [`TransducerModel`](crate::transducer::TransducerModel)s.
//!
//! This module will hold the TKF91 and TKF92 (affine) transducers. Each model
//! builds a three-state (Match/Insert/Delete) [`PairMachine`](crate::transducer::PairMachine)
//! for a branch length from its parameters, mapping the TKF "links" quantities
//! onto transducer transition weights.
