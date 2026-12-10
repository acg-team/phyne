//! Log-likelihood computation for indel models expressed as pair transducers.
//!
//! Given an [ancestral alignment](crate::alignment::AncestralAlignment), all
//! internal sequences are observed, so the tree likelihood factorises over the
//! edges:
//!
//! ```text
//! ln P(alignment, tree) = ln_root_prior(root_len) + sum_edges ln P(child | parent, t_edge)
//! ```
//!
//! Every edge conditional is the score of the transducer built by the model for
//! that edge's branch length, evaluated over the (both-gap removed) pairwise
//! alignment columns.

use std::cell::RefCell;

use fixedbitset::FixedBitSet;
use lazy_static::lazy_static;
use nalgebra::DVector;

use crate::alignment::AncestralAlignment;
use crate::likelihood::{ModelSearchCost, ParamRange, TreeSearchCost};
use crate::phylo_info::PhyloInfo;
use crate::substitution_models::FreqVector;
use crate::transducer::{
    ln_path_score, Accum, PairMachine, PairState, ReestimateResult, TransducerModel,
};
use crate::tree::NodeIdx;
use crate::tree::NodeIdx::{Internal, Leaf};
use crate::tree::Tree;

lazy_static! {
    static ref DUMMY_FREQS: DVector<f64> = DVector::<f64>::zeros(0);
}

/// Cached temporary values for [`TransducerIndelCost`].
///
/// All values are indexed by node, where the entry for a node describes the edge
/// above it (the root has no edge, so its entry is unused). Values are recomputed
/// lazily when the model parameters change (all nodes invalidated) or when a
/// branch changes (the affected nodes invalidated).
#[derive(Clone, Debug)]
pub struct TransducerModelInfo {
    /// The transducer built for the edge above each node (cached because e.g.
    /// finite-state continuous-time models may need ODE integration).
    machines: Vec<Option<PairMachine>>,
    /// The both-gap-removed pairwise alignment columns of the edge above each node.
    columns: Vec<Vec<PairState>>,
    /// Log conditional `P(child | parent)` of the edge above each node.
    ln_edge: Vec<f64>,
    /// Lengths of the root's fragments (from the root's character runs in the
    /// observed alignment), passed to [`TransducerModel::ln_root_prior`].
    root_fragments: Vec<usize>,
    /// Whether the cached temporary values for a node are up to date.
    valid: FixedBitSet,
}

impl TransducerModelInfo {
    fn new<AA: AncestralAlignment>(phylo: &PhyloInfo<AA>) -> Self {
        let n_nodes = phylo.tree.len();
        TransducerModelInfo {
            machines: vec![None; n_nodes],
            columns: vec![Vec::new(); n_nodes],
            ln_edge: vec![0.0; n_nodes],
            root_fragments: fragment_lengths(phylo, &phylo.tree.root),
            valid: FixedBitSet::with_capacity(n_nodes),
        }
    }
}

/// Returns the lengths of the maximal runs of characters in `node`'s sequence,
/// i.e. its observed fragmentation.
pub(crate) fn fragment_lengths<AA: AncestralAlignment>(
    phylo: &PhyloInfo<AA>,
    node: &NodeIdx,
) -> Vec<usize> {
    let mut fragments = Vec::with_capacity(phylo.msa.len().div_ceil(2));
    let mut run = 0usize;
    for site in 0..phylo.msa.len() {
        if has_char(phylo, node, site) {
            run += 1;
        } else if run > 0 {
            fragments.push(run);
            run = 0;
        }
    }
    if run > 0 {
        fragments.push(run);
    }
    fragments
}

/// Computes the ln likelihood of an [ancestral alignment](`AncestralAlignment`)
/// and tree under a [`TransducerModel`], i.e., as a product of per-edge
/// conditional pair-transducer scores (no substitutions).
#[derive(Debug)]
pub struct TransducerIndelCost<T: TransducerModel, AA: AncestralAlignment> {
    model: T,
    phylo: PhyloInfo<AA>,
    info: RefCell<TransducerModelInfo>,
}

impl<T: TransducerModel, AA: AncestralAlignment + Clone> Clone for TransducerIndelCost<T, AA> {
    fn clone(&self) -> Self {
        TransducerIndelCost {
            model: self.model.clone(),
            phylo: self.phylo.clone(),
            info: RefCell::new(self.info.borrow().clone()),
        }
    }
}

impl<T: TransducerModel, AA: AncestralAlignment> std::fmt::Display for TransducerIndelCost<T, AA> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.model)
    }
}

impl<T: TransducerModel, AA: AncestralAlignment> TransducerIndelCost<T, AA> {
    /// Returns a reference to the phylo info (tree and ancestral alignment).
    pub fn phylo(&self) -> &PhyloInfo<AA> {
        &self.phylo
    }

    /// Returns the model.
    pub fn model(&self) -> &T {
        &self.model
    }

    fn ensure_node(&self, node: &NodeIdx) {
        let node_id = usize::from(node);
        if self.info.borrow().valid[node_id] {
            return;
        }
        if node == &self.phylo.tree.root {
            self.info.borrow_mut().valid.set(node_id, true);
            return;
        }
        let parent = self
            .phylo
            .tree
            .parent(node)
            .expect("only the root has no parent");
        let time = self.phylo.tree.node(node).blen;
        let machine = self.model.machine(time);
        let columns = pairwise_columns(&self.phylo, node, &parent);
        let parent_fragments = fragment_lengths(&self.phylo, &parent);
        let ln_edge = ln_path_score(&machine, &columns, Accum::Forward)
            - self.model.edge_normalizer(&parent_fragments);

        let mut info = self.info.borrow_mut();
        info.ln_edge[node_id] = ln_edge;
        info.columns[node_id] = columns;
        info.machines[node_id] = Some(machine);
        info.valid.set(node_id, true);
    }

    /// Computes the ln likelihood by summing the root prior and every edge
    /// conditional, recomputing any invalidated temporary values.
    pub fn logl(&self) -> f64 {
        for node in self.phylo.tree.postorder() {
            self.ensure_node(node);
        }
        let info = self.info.borrow();
        let root_logl = self.model.ln_root_prior(&info.root_fragments);
        root_logl + info.ln_edge.iter().sum::<f64>()
    }

    /// Re-estimates the ancestral sequence at `node` by Viterbi over the
    /// alignment columns, using the single-node transducer DP.
    ///
    /// The returned log-likelihood is the conditional objective of `node`'s
    /// incident edges (root prior plus the edges to the parent and children),
    /// not the full tree log-likelihood. The MSA is updated in place and the
    /// per-edge cache is invalidated.
    pub fn reestimate_node(&mut self, node: &NodeIdx) -> crate::Result<ReestimateResult> {
        let result =
            crate::transducer::reestimate::reestimate_node(&mut self.phylo, &self.model, node)?;
        self.info.borrow_mut().valid.clear();
        Ok(result)
    }
}

/// Returns whether `node` has a character at `site` in the alignment.
pub(crate) fn has_char<AA: AncestralAlignment>(
    phylo: &PhyloInfo<AA>,
    node: &NodeIdx,
    site: usize,
) -> bool {
    match node {
        Internal(_) => phylo.msa.ancestral_map(node)[site].is_some(),
        Leaf(_) => phylo.msa.leaf_map(node)[site].is_some(),
    }
}

/// Projects the alignment onto the edge `parent -> child`, returning the sequence
/// of [`PairState`] columns and dropping both-gap columns.
fn pairwise_columns<AA: AncestralAlignment>(
    phylo: &PhyloInfo<AA>,
    child: &NodeIdx,
    parent: &NodeIdx,
) -> Vec<PairState> {
    let len = phylo.msa.len();
    let mut columns = Vec::with_capacity(len);
    for site in 0..len {
        let state =
            PairState::from_presence(has_char(phylo, parent, site), has_char(phylo, child, site));
        if let Some(state) = state {
            columns.push(state);
        }
    }
    columns
}

impl<T: TransducerModel, AA: AncestralAlignment> ModelSearchCost for TransducerIndelCost<T, AA> {
    fn cost(&self) -> f64 {
        self.logl()
    }

    fn param_count(&self) -> usize {
        self.model.params().len()
    }

    fn param(&self, param: usize) -> f64 {
        self.model.params()[param]
    }

    fn set_param(&mut self, param: usize, value: f64) {
        self.model.set_param(param, value);
        self.info.borrow_mut().valid.clear();
    }

    fn param_range(&self, param: usize) -> ParamRange {
        self.model.param_range(param)
    }

    fn set_freqs(&mut self, _: FreqVector) {}

    fn empirical_freqs(&self) -> FreqVector {
        self.phylo.freqs()
    }

    fn freqs(&self) -> &FreqVector {
        &DUMMY_FREQS
    }
}

impl<T: TransducerModel, AA: AncestralAlignment> TreeSearchCost for TransducerIndelCost<T, AA> {
    fn cost(&self) -> f64 {
        self.logl()
    }

    fn update_tree(&mut self, tree: Tree) {
        let mut info = self.info.borrow_mut();
        for idx in tree.dirty.ones() {
            info.valid.set(idx, false);
        }
        drop(info);
        self.phylo.tree = tree;
        self.phylo.tree.clean();
    }

    fn tree(&self) -> &Tree {
        &self.phylo.tree
    }
}

/// Builder for [`TransducerIndelCost`].
pub struct TransducerIndelCostBuilder<T: TransducerModel, AA: AncestralAlignment> {
    model: T,
    phylo: PhyloInfo<AA>,
}

impl<T: TransducerModel, AA: AncestralAlignment> TransducerIndelCostBuilder<T, AA> {
    pub fn new(model: T, phylo: PhyloInfo<AA>) -> Self {
        Self { model, phylo }
    }

    pub fn build(self) -> TransducerIndelCost<T, AA> {
        let info = TransducerModelInfo::new(&self.phylo);
        TransducerIndelCost {
            model: self.model,
            phylo: self.phylo,
            info: RefCell::new(info),
        }
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use super::*;
    use crate::alignment::{AncestralAlignment, Sequences, MASA};
    use crate::likelihood::ModelSearchCost;
    use crate::phylo_info::PhyloInfo;
    use crate::tkf_model::transducer::MyTKFTransducer;
    use crate::{record_wo_desc as record, tree};

    fn test_phylo() -> PhyloInfo<MASA> {
        let tree = tree!("((A0:1.0,B1:1.0)I1:1.0);");
        let seqs = Sequences::new_unchecked(vec![
            record!("A0", b"AAB---D"),
            record!("B1", b"-ARAAAW"),
            record!("I1", b"AAA---A"),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        PhyloInfo { msa, tree }
    }

    fn test_cost() -> TransducerIndelCost<MyTKFTransducer, MASA> {
        TransducerIndelCostBuilder::new(MyTKFTransducer::new(&[1.0, 1.1, 0.5]), test_phylo())
            .build()
    }

    #[test]
    fn logl_is_computed_and_finite() {
        let logl = test_cost().logl();
        assert!(logl.is_finite(), "logl = {logl}");
    }

    #[test]
    fn logl_is_stable_across_repeated_calls() {
        let cost = test_cost();
        let first = cost.logl();
        let second = cost.logl();
        assert_eq!(first, second);
    }

    #[test]
    fn parameter_change_invalidates_cached_values() {
        let mut cost = test_cost();
        let before = cost.logl();
        cost.set_param(2, 0.3);
        let after = cost.logl();
        assert!(after.is_finite());
        assert_ne!(before, after);
    }
}
