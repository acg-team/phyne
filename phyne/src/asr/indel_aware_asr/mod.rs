//! Ancestral sequence reconstruction with a supplied alignment of ancestral gaps.
//!
//! Both reconstructors preserve leaf records and write gaps wherever the ancestral
//! mapping has no position. They differ in how gaps affect letter inference.
//!
//! * [`IndelAwareASR`] re-roots sites when there is a gap present in the parent node.
//!   This site then acts as a new node. This respects homology paths and is the
//!   recommended approach
//! * [`IndelAgnosticASR`] treats leaf gaps as missing observations and uses the
//!   entire tree at every site. Equals the classical fastML approach
//!
//! [`ReconstructionMode`] controls if state selection should be done
//! using a joint or marginal approach.
//!
//! Use [`binary_gap_reconstruction::IndelModel`] to infer a gap mask based on the fastML
//! algorithm. Warning! This does not respect homology paths and should not be used for
//! accurate results.

use nalgebra::DMatrix;

use crate::alignment::{Alignment, AncestralAlignment, Mapping, Sequences};
use crate::alphabets::GAP;
use crate::asr::AncestralSequenceReconstruction;
use crate::evolutionary_models::ProbabilityMatrix;
use crate::phylo_info::PhyloInfo;
use crate::record;
use crate::substitution_models::{QMatrix, SubstModel};
use crate::tree::Tree;

pub mod binary_gap_reconstruction;
mod joint;
mod marginal;
mod upwards;

/// How to choose ancestral letters at each alignment site.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReconstructionMode {
    /// Choose the most probable combination of internal states (the default).
    #[default]
    Joint,
    /// Choose the probable state independently at each node, using full-tree posteriors.
    Marginal,
}

/// Infers letters conditional on the supplied gap mask.
///
/// A gap blocks evidence in both directions. Each present child of a gapped
/// node starts a separate component with its own prior at that site.
pub struct IndelAwareASR<Q: QMatrix> {
    /// Substitution model supplying state frequencies and branch transitions.
    model: SubstModel<Q>,
    /// Rule for selecting internal states.
    mode: ReconstructionMode,
}

/// Infers letters across the full tree and applies ancestral gaps to the output.
///
/// A missing leaf position gives every letter the same observation likelihood.
/// Equals the classical FastML approach.
pub struct IndelAgnosticASR<Q: QMatrix> {
    /// Substitution model supplying state frequencies and branch transitions.
    model: SubstModel<Q>,
    /// Rule for selecting internal states.
    mode: ReconstructionMode,
}

impl<Q: QMatrix> IndelAgnosticASR<Q> {
    pub fn new(model: SubstModel<Q>) -> Self {
        Self {
            model,
            mode: ReconstructionMode::Joint,
        }
    }

    pub fn with_mode(mut self, mode: ReconstructionMode) -> Self {
        self.mode = mode;
        self
    }
}

impl<Q: QMatrix> IndelAwareASR<Q> {
    pub fn new(model: SubstModel<Q>) -> Self {
        Self {
            model,
            mode: ReconstructionMode::Joint,
        }
    }

    pub fn with_mode(mut self, mode: ReconstructionMode) -> Self {
        self.mode = mode;
        self
    }
}

/// Inputs shared by the upward and downward passes.
struct InferenceContext<'a> {
    tree: &'a Tree,
    model: Kernel<'a>,
    /// Optional node mappings in case of IndelAwareASR.
    /// A missing position disconnects the site at that node.
    gaps: Option<&'a [&'a Mapping]>,
}

/// Fixed substitution models and binary gap events share a prior across sites.
/// Equal-input profiles have either one shared row or one row per node.
enum Kernel<'a> {
    Fixed {
        prior: &'a [f64],
        transitions: &'a [ProbabilityMatrix],
    },
    Profiles(&'a [Vec<super::esm3::Profile>]),
}

impl Kernel<'_> {
    fn states(&self) -> usize {
        match self {
            Self::Fixed { prior, .. } => prior.len(),
            Self::Profiles(_) => 20,
        }
    }

    fn prior(&self, node: usize, site: usize) -> &[f64] {
        match self {
            Self::Fixed { prior, .. } => prior,
            Self::Profiles(rows) => &rows[if rows.len() == 1 { 0 } else { node }][site],
        }
    }

    /// Compute only 20 diagonal and 20 off-diagonal values per edge/site.
    /// The returned accessor also supports the existing dense log matrices.
    fn log_transition(
        &self,
        node: usize,
        site: usize,
        t: f64,
    ) -> impl Fn(usize, usize) -> f64 + '_ {
        let mut diagonal = [0.0; 20];
        let mut other = [0.0; 20];
        let fixed = match self {
            Self::Fixed { transitions, .. } => Some(&transitions[node]),
            Self::Profiles(_) => {
                let stay = (-t).exp();
                let change = -(-t).exp_m1();
                for (j, &p) in self.prior(node, site).iter().enumerate() {
                    other[j] = (change * p).ln();
                    diagonal[j] = (stay + change * p).ln();
                }
                None
            }
        };
        move |i, j| match fixed {
            Some(matrix) => matrix[(i, j)],
            None if i == j => diagonal[j],
            None => other[j],
        }
    }
}

impl InferenceContext<'_> {
    /// Returns false at every position when inference uses the full tree.
    fn is_gap(&self, node: usize, site: usize) -> bool {
        self.gaps.is_some_and(|maps| maps[node][site].is_none())
    }
}

/// Runs both passes and returns state indices by internal node and site.
/// Leaf entries are empty. The output mapping fills in gaps if that was not
/// done during inference.
fn selected_states<Q: QMatrix, AA: AncestralAlignment>(
    model: &SubstModel<Q>,
    mode: ReconstructionMode,
    phylo: &PhyloInfo<AA>,
    gaps: Option<&[&Mapping]>,
) -> Vec<Vec<usize>> {
    let transitions = precompute_log_transitions(model, &phylo.tree);
    let freqs = model.freqs();

    let ctx = InferenceContext {
        tree: &phylo.tree,
        model: Kernel::Fixed {
            prior: freqs.as_slice(),
            transitions: &transitions,
        },
        gaps,
    };

    let upward = upwards::upward(&ctx, observations(phylo), mode);

    match mode {
        ReconstructionMode::Joint => joint::downwards(&ctx, upward).0,
        ReconstructionMode::Marginal => marginal::downwards(&ctx, upward).assign_states(ctx.tree),
    }
}

/// Apply site-specific priors and transitions through the same pruning,
/// traceback, posterior and output code as the fixed models.
pub(super) fn from_profiles(
    phylo: PhyloInfo<crate::alignment::MASA>,
    profiles: &[Vec<super::esm3::Profile>],
    mode: ReconstructionMode,
    aware: bool,
) -> crate::Result<PhyloInfo<crate::alignment::MASA>> {
    let gaps = aware.then(|| gap_mask(&phylo));
    let ctx = InferenceContext {
        tree: &phylo.tree,
        model: Kernel::Profiles(profiles),
        gaps: gaps.as_deref(),
    };
    let upward = upwards::upward(&ctx, observations(&phylo), mode);
    let (states, score) = match mode {
        ReconstructionMode::Joint => joint::downwards(&ctx, upward),
        ReconstructionMode::Marginal => {
            let result = marginal::downwards(&ctx, upward);
            (result.assign_states(ctx.tree), result.log_likelihood)
        }
    };
    if !score.is_finite() {
        crate::bail!(Asr, "zero or invalid likelihood under ESM3 profiles");
    }
    Ok(build_alignment(phylo, states))
}

/// Converts gaps in AA to be used during inference
fn gap_mask<AA: AncestralAlignment>(phylo: &PhyloInfo<AA>) -> Vec<&Mapping> {
    use crate::tree::NodeIdx;

    phylo
        .tree
        .iter()
        .map(|node| match node.idx {
            NodeIdx::Leaf(_) => phylo.msa.leaf_map(&node.idx),
            NodeIdx::Internal(_) => phylo.msa.ancestral_map(&node.idx),
        })
        .collect()
}

/// Replaces ancestral placeholders with alphabet symbols, preserving mapped
/// gaps, ancestral descriptions and the original leaf records.
fn build_alignment<AA: AncestralAlignment>(
    phylo: PhyloInfo<AA>,
    states: Vec<Vec<usize>>,
) -> PhyloInfo<AA> {
    let mut records = Vec::with_capacity(phylo.tree.len());
    let alphabet = phylo.msa.seqs().alphabet();
    for node in phylo.tree.internals() {
        let idx = usize::from(node.idx);
        let sequence: Vec<u8> = phylo
            .msa
            .ancestral_map(&node.idx)
            .iter()
            .enumerate()
            .map(|(site, position)| {
                if position.is_none() {
                    GAP
                } else {
                    alphabet.symbols()[states[idx][site]]
                }
            })
            .collect();
        let original = phylo.msa.ancestral_seqs().record_by_id(&node.id);
        records.push(record!(&node.id, original.desc(), &sequence));
    }
    let sequences = Sequences::with_alphabet_unchecked(records, alphabet);
    AA::from_msa_with_ancestral_unchecked(phylo, sequences)
}

/// Computes log transition probabilities for each branch length.
/// Entry `(i, j)` describes a change from parent state `i` to child state `j`.
fn precompute_log_transitions<Q: QMatrix>(
    model: &SubstModel<Q>,
    tree: &Tree,
) -> Vec<ProbabilityMatrix> {
    let mut transitions = vec![DMatrix::zeros(0, 0); tree.len()];
    for node in tree.iter() {
        transitions[usize::from(node.idx)] = model.p(node.blen).map(|p| p.ln());
    }
    transitions
}

/// Builds linear likelihood matrices with states in rows and sites in columns.
/// Only mapped leaf positions receive alphabet encodings. All other entries
/// remain one, so ancestral placeholders supply no evidence.
fn observations<A: Alignment>(phylo: &PhyloInfo<A>) -> Vec<DMatrix<f64>> {
    let k = phylo.msa.alphabet().len();
    let mut observations = vec![DMatrix::from_element(k, phylo.msa.len(), 1.0); phylo.tree.len()];
    for leaf in phylo.tree.leaves() {
        let idx = usize::from(leaf.idx);
        let record = phylo.msa.seqs().record_by_id(&leaf.id);
        for (site, position) in phylo.msa.leaf_map(&leaf.idx).iter().enumerate() {
            if let Some(position) = position {
                observations[idx]
                    .column_mut(site)
                    .copy_from(phylo.msa.alphabet().char_encoding(record.seq()[*position]));
            }
        }
    }
    observations
}

/// Uses gap characters in AA during inference to evaluate independent trees.
impl<Q: QMatrix, AA: AncestralAlignment> AncestralSequenceReconstruction<AA, AA>
    for IndelAwareASR<Q>
{
    fn reconstruct_ancestral_seqs_unchecked(&self, phylo: PhyloInfo<AA>) -> PhyloInfo<AA> {
        let gaps = gap_mask(&phylo);
        let states = selected_states(&self.model, self.mode, &phylo, Some(&gaps));
        build_alignment(phylo, states)
    }
}

/// will still apply gaps if they exist in the AncestralALignment, but not consider them during inference.
/// Instead it treats gaps in leaves as missing characters and then applies the mask afterwards.
/// This is equivalent to the FastML implementation
impl<Q: QMatrix, AA: AncestralAlignment> AncestralSequenceReconstruction<AA, AA>
    for IndelAgnosticASR<Q>
{
    fn reconstruct_ancestral_seqs_unchecked(&self, phylo: PhyloInfo<AA>) -> PhyloInfo<AA> {
        let states = selected_states(&self.model, self.mode, &phylo, None);
        build_alignment(phylo, states)
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod tests;
