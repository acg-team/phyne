//TODO: add gamma rates / branch-and-bound
// allow rates to vary among gap events
// fastml also includes optimizing branch lengths
// also offers posterior sequence sampling and lists of alternative ancestral sequences
// implement parsimony_presence_absence implementation for indel handling
// test against FastML paper's example data and results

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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReconstructionMode {
    // Most probable assignment to all internal nodes together.
    #[default]
    Joint,
    // Most probable state independently at each node, using full-tree posteriors.
    Marginal,
}

pub struct IndelAwareASR<Q: QMatrix> {
    model: SubstModel<Q>,
    mode: ReconstructionMode,
}

pub struct IndelAgnosticASR<Q: QMatrix> {
    model: SubstModel<Q>,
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

struct InferenceContext<'a> {
    tree: &'a Tree,
    prior: &'a [f64],
    transitions: &'a [ProbabilityMatrix],
    gaps: Option<&'a [&'a Mapping]>,
}

impl InferenceContext<'_> {
    fn is_gap(&self, node: usize, site: usize) -> bool {
        self.gaps.is_some_and(|maps| maps[node][site].is_none())
    }
}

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
        prior: freqs.as_slice(),
        transitions: &transitions,
        gaps,
    };

    let upward = upwards::upward(&ctx, observations(phylo), mode);

    match mode {
        ReconstructionMode::Joint => joint::downwards(&ctx, upward).0,
        ReconstructionMode::Marginal => marginal::downwards(&ctx, upward).assign_states(ctx.tree),
    }
}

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

// Even thought he character states include the leaves, they are not used here, may be good, may be bad, definitely is confusing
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

// only considers the gaps from the AA.
impl<Q: QMatrix, AA: AncestralAlignment> AncestralSequenceReconstruction<AA, AA>
    for IndelAwareASR<Q>
{
    fn reconstruct_ancestral_seqs_unchecked(&self, phylo: PhyloInfo<AA>) -> PhyloInfo<AA> {
        let gaps = gap_mask(&phylo);
        let states = selected_states(&self.model, self.mode, &phylo, Some(&gaps));
        build_alignment(phylo, states)
    }
}

// will still apply gaps if they exist in the AncestralALignment, but not consider them during inference.
// Instead it treats gaps in leaves as missing characters and then applies the mask afterwards.
// This does not respect the homology assumption and should only be used for model comparison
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
