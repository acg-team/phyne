//! Infers ancestral gap masks from maximal runs of gaps in aligned leaves.
//!
//! Each distinct interval is a binary character. State 0 means the event is
//! absent and state 1 means it is present. A single event can span several
//! alignment columns. Event probabilities remain separate even when their
//! intervals overlap in the final mask.
//!
//! Warning! This approach for gap reconstruction does not respect homology paths
//! and is included for legacy reasons only.

use fixedbitset::FixedBitSet;
use nalgebra::{DMatrix, Vector2};

use super::{InferenceContext, ReconstructionMode};
use crate::alignment::{Alignment, AncestralAlignment, Mapping, Sequences};
use crate::alphabets::{AMB_CHAR, GAP};
use crate::asr::indel_aware_asr::marginal;
use crate::asr::indel_aware_asr::marginal::MarginalReconstruction;
use crate::asr::indel_aware_asr::upwards::upward;
use crate::asr::AncestralSequenceReconstruction;
use crate::evolutionary_models::ProbabilityMatrix;
use crate::phylo_info::PhyloInfo;
use crate::record;
use crate::{bail, Result};

/// Two-state model of gap gain and loss per unit of branch length.
///
/// The stationary probability of presence is `gain / (gain + loss)`. The model
/// scores observed intervals independently and does not model sequence length.
#[derive(Clone, Copy, Debug)]
pub struct IndelModel {
    gain: f64,
    loss: f64,
}

impl IndelModel {
    /// Rates must be finite and strictly positive, with a finite sum.
    /// A stationary root prior is used: P(gap event) = gain / (gain + loss).
    pub fn new(gap_gain_rate: f64, gap_loss_rate: f64) -> Result<Self> {
        let sum_of_rates = gap_gain_rate + gap_loss_rate;

        if !sum_of_rates.is_finite() || gap_gain_rate <= 0.0 || gap_loss_rate <= 0.0 {
            bail!(
                Asr,
                "Indel rates must be finite, strictly positive, and have a finite sum"
            );
        }
        Ok(Self {
            gain: gap_gain_rate,
            loss: gap_loss_rate,
        })
    }

    fn prior(self) -> [f64; 2] {
        let total = self.gain + self.loss;
        [self.loss / total, self.gain / total]
    }

    /// Returns linear transition probabilities over a branch of length `time`.
    /// Rows index parent states and columns index child states.
    fn transition(self, time: f64) -> ProbabilityMatrix {
        let pi = self.prior();
        // expm1 retains precision on very short branches.
        let exponent = -(self.gain + self.loss) * time;
        let change = -exponent.exp_m1();
        // Avoid subtracting nearly one on long branches with unequal rates.
        let decay = exponent.exp();
        DMatrix::from_row_slice(
            2,
            2,
            &[
                pi[0] + pi[1] * decay,
                pi[1] * change,
                pi[0] * change,
                pi[1] + pi[0] * decay,
            ],
        )
    }
    pub fn reconstruct<A: Alignment>(&self, phylo: &PhyloInfo<A>) -> IndelReconstruction {
        let tree = &phylo.tree;
        let n_sites = phylo.msa.len();
        let mut runs = vec![Vec::new(); tree.len()];
        let mut gaps = vec![fixedbitset::FixedBitSet::with_capacity(n_sites); tree.len()];

        let mut events = Vec::new();
        for leaf in tree.leaves() {
            let idx = usize::from(leaf.idx);
            runs[idx] = gap_runs(phylo.msa.leaf_map(&leaf.idx));

            for &run in &runs[idx] {
                events.push(run);
                gaps[idx].set_range(run.start..run.end, true);
            }
        }
        // Each distinct gap interval is treated as a single binary character,
        // regardless of how many leaves contain it. Sorting enables deduplication
        // and ensures deterministic event ordering.
        events.sort_unstable();
        events.dedup();

        let mut observations = vec![DMatrix::from_element(2, events.len(), 1.0); tree.len()];
        for leaf in tree.leaves() {
            let idx = usize::from(leaf.idx);
            for (event_idx, &event) in events.iter().enumerate() {
                observations[idx].set_column(event_idx, &event_encoding(&runs[idx], event));
            }
        }
        let mut transitions = vec![DMatrix::zeros(0, 0); tree.len()];
        for node in tree.iter() {
            transitions[usize::from(node.idx)] = self.transition(node.blen).map(|p| p.ln());
        }
        let prior = self.prior();

        let ctx = InferenceContext {
            tree,
            model: super::Kernel::Fixed {
                prior: &prior,
                transitions: &transitions,
            },
            gaps: None,
        };

        let upward = upward(&ctx, observations, ReconstructionMode::Marginal);
        let posterior = marginal::downwards(&ctx, upward);
        let gap_states = posterior.assign_states(tree);

        for node in tree.internals() {
            let idx = usize::from(node.idx);

            for (event_idx, event) in events.iter().enumerate() {
                if gap_states[idx][event_idx] == 1 {
                    gaps[idx].set_range(event.start..event.end, true);
                }
            }
        }
        IndelReconstruction {
            events,
            gaps,
            posterior,
        }
    }
    fn get_ancestral_records<A: Alignment>(&self, phylo: &PhyloInfo<A>) -> Sequences {
        let result = self.reconstruct(phylo);
        let records = phylo
            .tree
            .internals()
            .iter()
            .map(|node| {
                let gaps = &result.gaps[usize::from(node.idx)];
                let mut sequence = vec![AMB_CHAR; gaps.len()];

                for i in gaps.ones() {
                    sequence[i] = GAP;
                }

                record!(&node.id, None, &sequence)
            })
            .collect();
        Sequences::with_alphabet_unchecked(records, phylo.msa.alphabet())
    }
}

/// A maximal observed gap run, with zero-based, half-open MSA coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct GapEvent {
    pub start: usize,
    pub end: usize,
}

/// Binary event estimates and the corresponding alignment masks.
#[derive(Debug)]
pub struct IndelReconstruction {
    /// One binary character per distinct observed gap interval.
    pub events: Vec<GapEvent>,
    /// Indexed [node][site]. Internal gaps are called when an event's posterior
    /// is strictly greater than 0.5; overlapping called intervals are unioned.
    /// Exact ties retain a letter. Leaf masks preserve the input mapping.
    pub gaps: Vec<FixedBitSet>,
    /// Marginal posterior probabilities and log likelihood of gap events.
    pub posterior: MarginalReconstruction,
}

/// Collects maximal half-open intervals of missing positions in alignment order.
fn gap_runs(present: &Mapping) -> Vec<GapEvent> {
    let mut runs = Vec::new();
    let mut site = 0;
    while site < present.len() {
        if present[site].is_some() {
            site += 1;
            continue;
        }
        let start = site;
        while site < present.len() && present[site].is_none() {
            site += 1;
        }
        runs.push(GapEvent { start, end: site });
    }
    runs
}

/// Encodes the observation of a gap event in a leaf according to simple indel coding.
///
/// Returns the conditional likelihoods for the absent and present states,
/// respectively:
/// - `[0.0, 1.0]`: an observed gap run exactly matches the event.
/// - `[1.0, 1.0]`: a longer gap run fully encloses the event, making its
///   presence or absence indistinguishable.
/// - `[1.0, 0.0]`: the event is absent.
///
/// Partially overlapping gap runs are treated as distinct events.
/// Assumes that `runs` contains maximal, non-overlapping gap runs.
fn event_encoding(runs: &[GapEvent], event: GapEvent) -> Vector2<f64> {
    for run in runs {
        if *run == event {
            return Vector2::new(0.0, 1.0); // Event present.
        }

        if run.start <= event.start && run.end >= event.end {
            return Vector2::new(1.0, 1.0); // Enclosing gap: unknown.
        }
    }

    Vector2::new(1.0, 0.0) // Event absent.
}

impl<A: Alignment, AA: AncestralAlignment> AncestralSequenceReconstruction<A, AA> for IndelModel {
    fn reconstruct_ancestral_seqs_unchecked(&self, phylo: PhyloInfo<A>) -> PhyloInfo<AA> {
        let ancestral_seqs = self.get_ancestral_records(&phylo);
        AA::from_msa_with_ancestral_unchecked(phylo, ancestral_seqs)
    }
}
