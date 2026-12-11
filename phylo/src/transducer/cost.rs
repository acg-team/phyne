//! Log-likelihood computation for indel models expressed as pair transducers.
//!
//! Given an [ancestral alignment](crate::alignment::AncestralAlignment), all
//! internal sequences are observed, so the tree likelihood factorises over the
//! edges:
//!
//! ```text
//! ln P(alignment, tree) = ln P(root) + sum_edges ln P(child | parent, t_edge)
//! ```
//!
//! Every edge conditional is the score of the transducer built by the model for
//! that edge's branch length, evaluated over the (both-gap removed) pairwise
//! alignment columns.

use std::cell::RefCell;
use std::fmt::Display;

use fixedbitset::FixedBitSet;
use lazy_static::lazy_static;
use nalgebra::DVector;

use crate::alignment::{AncestralAlignment, Mapping};
use crate::likelihood::{ModelSearchCost, ParamRange, TreeSearchCost};
use crate::phylo_info::PhyloInfo;
use crate::substitution_models::{
    FreqVector, QMatrix, SubstModel, SubstitutionCost, SubstitutionCostBuilder,
};
use crate::transducer::{
    ln_path_score, Accum, EdgeMachine, PairState, ReestimateResult, Transducer, TransducerParams,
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
/// above it (the root has no edge, so its entry is unused).
///
/// Two validity sets keep the caches independent:
/// - `machines_valid` depends only on the model parameters and branch lengths,
///   so re-estimating a sequence keeps the machine cache intact;
/// - `ln_edge_valid` additionally depends on the MSA (the edge columns and the
///   parent's mapping), so sequence changes invalidate it.
#[derive(Clone, Debug)]
pub struct TransducerModelInfo {
    /// The edge machine built for the branch above each node (cached because
    /// e.g. finite-state continuous-time models may need ODE integration).
    machines: Vec<Option<EdgeMachine>>,
    /// Whether the cached machine for a node is current (params + branch length).
    machines_valid: FixedBitSet,
    /// Log conditional `P(child | parent)` of the edge above each node.
    ln_edge: Vec<f64>,
    /// Whether the cached edge score for a node is current (MSA + params + blen).
    ln_edge_valid: FixedBitSet,
}

impl TransducerModelInfo {
    fn new<AA: AncestralAlignment>(phylo: &PhyloInfo<AA>) -> Self {
        let n_nodes = phylo.tree.len();
        TransducerModelInfo {
            machines: vec![None; n_nodes],
            machines_valid: FixedBitSet::with_capacity(n_nodes),
            ln_edge: vec![0.0; n_nodes],
            ln_edge_valid: FixedBitSet::with_capacity(n_nodes),
        }
    }

    /// Marks all cached edge scores as stale (the MSA changed).
    pub(super) fn invalidate(&mut self) {
        self.ln_edge_valid.clear();
    }

    /// Returns the `(node, machine)` pairs needed to re-estimate `node`, reusing
    /// cached machines and building (and caching) the missing ones.
    ///
    /// A node keys the machine of the edge above it, because that edge uses the
    /// node's branch length.
    pub(super) fn machines_for<T: Transducer, AA: AncestralAlignment>(
        &mut self,
        phylo: &PhyloInfo<AA>,
        model: &T,
        node: &NodeIdx,
    ) -> Vec<(NodeIdx, EdgeMachine)> {
        let is_root = node == &phylo.tree.root;
        let children = phylo.tree.children(node);
        let mut keys = Vec::with_capacity(children.len() + usize::from(!is_root));
        if !is_root {
            keys.push(*node);
        }
        keys.extend(children.iter().copied());

        keys.into_iter()
            .map(|key| {
                let key_id = usize::from(key);
                if !self.machines_valid[key_id] {
                    self.machines[key_id] = Some(model.edge_machine(phylo.tree.node(&key).blen));
                    self.machines_valid.set(key_id, true);
                }
                (
                    key,
                    self.machines[key_id]
                        .clone()
                        .expect("machine was built above"),
                )
            })
            .collect()
    }
}

/// Computes the ln likelihood of an [ancestral alignment](`AncestralAlignment`)
/// and tree under a [`Transducer`], i.e., as a product of per-edge
/// conditional pair-transducer scores (no substitutions).
#[derive(Debug)]
pub struct TransducerIndelCost<T: Transducer, AA: AncestralAlignment> {
    pub(super) model: T,
    pub(super) phylo: PhyloInfo<AA>,
    pub(super) info: RefCell<TransducerModelInfo>,
}

impl<T: Transducer, AA: AncestralAlignment + Clone> Clone for TransducerIndelCost<T, AA> {
    fn clone(&self) -> Self {
        TransducerIndelCost {
            model: self.model.clone(),
            phylo: self.phylo.clone(),
            info: RefCell::new(self.info.borrow().clone()),
        }
    }
}

impl<T: Transducer, AA: AncestralAlignment> std::fmt::Display for TransducerIndelCost<T, AA> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.model)
    }
}

impl<T: Transducer, AA: AncestralAlignment> TransducerIndelCost<T, AA> {
    /// Returns a reference to the phylo info (tree and ancestral alignment).
    pub fn phylo(&self) -> &PhyloInfo<AA> {
        &self.phylo
    }

    /// Returns the model.
    pub fn model(&self) -> &T {
        &self.model
    }

    fn set_node(&self, node: &NodeIdx) {
        let node_id = usize::from(node);
        if self.info.borrow().ln_edge_valid[node_id] {
            return;
        }
        if node == &self.phylo.tree.root {
            self.info.borrow_mut().ln_edge_valid.set(node_id, true);
            return;
        }
        let parent = self
            .phylo
            .tree
            .parent(node)
            .expect("only the root has no parent");
        let columns = pairwise_columns(&self.phylo, node, &parent);
        let parent_mapping = self.phylo.msa.ancestral_map(&parent);

        let mut info = self.info.borrow_mut();
        if !info.machines_valid[node_id] {
            info.machines[node_id] = Some(self.model.edge_machine(self.phylo.tree.node(node).blen));
            info.machines_valid.set(node_id, true);
        }
        let ln_edge = {
            let machine = info.machines[node_id]
                .as_ref()
                .expect("the machine was built above");
            ln_path_score(machine, &columns, Accum::Forward)
                - self.model.parent_ln_prior(parent_mapping)
        };
        info.ln_edge[node_id] = ln_edge;
        info.ln_edge_valid.set(node_id, true);
    }

    /// Computes the ln likelihood by summing the root prior and every edge
    /// conditional, recomputing any invalidated temporary values.
    pub fn logl(&self) -> f64 {
        for node in self.phylo.tree.postorder() {
            self.set_node(node);
        }
        let info = self.info.borrow();
        let root_mapping = self.phylo.msa.ancestral_map(&self.phylo.tree.root);
        self.model.root_ln_prior(root_mapping) + info.ln_edge.iter().sum::<f64>()
    }

    /// Re-estimates the ancestral sequence at `node` by Viterbi over the
    /// alignment columns, using the single-node transducer DP.
    ///
    /// The returned log-likelihood is the conditional objective of `node`'s
    /// incident edges (root prior plus the edges to the parent and children),
    /// not the full tree log-likelihood. The MSA is updated in place and the
    /// per-edge cache is invalidated.
    pub fn reestimate_node(&mut self, node: &NodeIdx) -> crate::Result<ReestimateResult> {
        crate::transducer::reestimate::Reestimator::new(self).reestimate(node)
    }
}

/// Returns the mapping of `node` (its ancestral mapping for internal nodes, its
/// leaf mapping otherwise).
pub(crate) fn mapping<'a, AA: AncestralAlignment>(
    phylo: &'a PhyloInfo<AA>,
    node: &NodeIdx,
) -> &'a Mapping {
    match node {
        Internal(_) => phylo.msa.ancestral_map(node),
        Leaf(_) => phylo.msa.leaf_map(node),
    }
}

/// Projects the alignment onto the edge `parent -> child`, returning the sequence
/// of [`PairState`] columns and dropping both-gap columns.
fn pairwise_columns<AA: AncestralAlignment>(
    phylo: &PhyloInfo<AA>,
    child: &NodeIdx,
    parent: &NodeIdx,
) -> Vec<PairState> {
    mapping(phylo, parent)
        .iter()
        .zip(mapping(phylo, child))
        .filter_map(|(parent, child)| PairState::from_presence(parent.is_some(), child.is_some()))
        .collect()
}

impl<T: Transducer, AA: AncestralAlignment> ModelSearchCost for TransducerIndelCost<T, AA> {
    fn cost(&self) -> f64 {
        self.logl()
    }

    fn param_count(&self) -> usize {
        self.model.params().as_slice().len()
    }

    fn param(&self, param: usize) -> f64 {
        self.model.params().as_slice()[param]
    }

    fn set_param(&mut self, param: usize, value: f64) {
        self.model.params_mut().set(param, value);
        let mut info = self.info.borrow_mut();
        info.ln_edge_valid.clear();
        info.machines_valid.clear();
    }

    fn param_range(&self, param: usize) -> ParamRange {
        self.model.params().range(param)
    }

    fn set_freqs(&mut self, _: FreqVector) {}

    fn empirical_freqs(&self) -> FreqVector {
        self.phylo.freqs()
    }

    fn freqs(&self) -> &FreqVector {
        &DUMMY_FREQS
    }
}

impl<T: Transducer, AA: AncestralAlignment> TreeSearchCost for TransducerIndelCost<T, AA> {
    fn cost(&self) -> f64 {
        self.logl()
    }

    fn update_tree(&mut self, tree: Tree) {
        // A topology change (e.g. NNI) also changes which nodes are adjacent, so
        // the ancestral sequences would have to be re-estimated before the edge
        // scores can be refreshed. That is not implemented yet.
        if self
            .phylo
            .tree
            .postorder()
            .iter()
            .any(|node| self.phylo.tree.parent(node) != tree.parent(node))
        {
            unimplemented!(
                "TransducerIndelCost does not support tree updates that change the \
                 topology (e.g. NNI): the ancestral sequences would have to be re-estimated"
            );
        }

        let mut info = self.info.borrow_mut();
        for idx in tree.dirty.ones() {
            info.ln_edge_valid.set(idx, false);
            info.machines_valid.set(idx, false);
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
pub struct TransducerIndelCostBuilder<T: Transducer, AA: AncestralAlignment> {
    model: T,
    phylo: PhyloInfo<AA>,
}

impl<T: Transducer, AA: AncestralAlignment> TransducerIndelCostBuilder<T, AA> {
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

/// A [`TransducerIndelCost`] combined with a substitution model.
///
/// The total log-likelihood is the sum of the transducer indel log-likelihood and
/// the substitution log-likelihood on the same ancestral alignment.
#[derive(Clone, Debug)]
pub struct TransducerCost<Q: QMatrix + Display, T: Transducer, AA: AncestralAlignment> {
    indel_cost: TransducerIndelCost<T, AA>,
    subst_cost: SubstitutionCost<Q, AA>,
}

impl<Q: QMatrix, T: Transducer, AA: AncestralAlignment> Display for TransducerCost<Q, T, AA> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} and {}",
            self.indel_cost.model(),
            self.subst_cost.model.qmatrix
        )
    }
}

impl<Q: QMatrix, T: Transducer, AA: AncestralAlignment> ModelSearchCost
    for TransducerCost<Q, T, AA>
{
    fn cost(&self) -> f64 {
        ModelSearchCost::cost(&self.indel_cost) + ModelSearchCost::cost(&self.subst_cost)
    }

    fn param_count(&self) -> usize {
        self.indel_cost.param_count() + self.subst_cost.param_count()
    }

    fn param(&self, idx: usize) -> f64 {
        let n_indel = self.indel_cost.param_count();
        if idx < n_indel {
            return self.indel_cost.param(idx);
        }
        self.subst_cost.param(idx - n_indel)
    }

    fn set_param(&mut self, idx: usize, value: f64) {
        let n_indel = self.indel_cost.param_count();
        if idx < n_indel {
            self.indel_cost.set_param(idx, value);
            return;
        }
        self.subst_cost.set_param(idx - n_indel, value);
    }

    fn param_range(&self, idx: usize) -> ParamRange {
        let n_indel = self.indel_cost.param_count();
        if idx < n_indel {
            return self.indel_cost.param_range(idx);
        }
        self.subst_cost.param_range(idx - n_indel)
    }

    fn set_freqs(&mut self, freqs: FreqVector) {
        self.subst_cost.set_freqs(freqs);
    }

    fn empirical_freqs(&self) -> FreqVector {
        self.subst_cost.info.freqs()
    }

    fn freqs(&self) -> &FreqVector {
        self.subst_cost.freqs()
    }
}

impl<Q: QMatrix, T: Transducer, AA: AncestralAlignment> TreeSearchCost
    for TransducerCost<Q, T, AA>
{
    fn cost(&self) -> f64 {
        TreeSearchCost::cost(&self.indel_cost) + TreeSearchCost::cost(&self.subst_cost)
    }

    fn update_tree(&mut self, tree: Tree) {
        self.indel_cost.update_tree(tree.clone());
        self.subst_cost.update_tree(tree);
    }

    fn tree(&self) -> &Tree {
        self.indel_cost.tree()
    }
}

impl<Q: QMatrix, T: Transducer, AA: AncestralAlignment> TransducerCost<Q, T, AA> {
    /// The transducer (indel) model.
    pub fn model(&self) -> &T {
        self.indel_cost.model()
    }

    /// The tree and ancestral alignment.
    pub fn phylo(&self) -> &PhyloInfo<AA> {
        self.indel_cost.phylo()
    }
}

/// Builder for [`TransducerCost`].
pub struct TransducerCostBuilder<T: Transducer, Q: QMatrix, AA: AncestralAlignment> {
    model: T,
    subst_model: SubstModel<Q>,
    phylo: PhyloInfo<AA>,
}

impl<T: Transducer, Q: QMatrix, AA: AncestralAlignment> TransducerCostBuilder<T, Q, AA> {
    pub fn new(model: T, subst_model: SubstModel<Q>, phylo: PhyloInfo<AA>) -> Self {
        Self {
            model,
            subst_model,
            phylo,
        }
    }

    pub fn build(self) -> crate::Result<TransducerCost<Q, T, AA>> {
        let indel_cost = TransducerIndelCostBuilder::new(self.model, self.phylo.clone()).build();
        let subst_cost = SubstitutionCostBuilder::new(self.subst_model, self.phylo).build()?;
        Ok(TransducerCost {
            indel_cost,
            subst_cost,
        })
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use approx::assert_relative_eq;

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

    #[test]
    fn combined_cost_is_indel_plus_substitution() {
        use crate::substitution_models::dna_models::JC69;
        use crate::substitution_models::{SubstModel, SubstitutionCostBuilder};

        let tree = tree!("((A:1.0,B:1.0)I:1.0);");
        let seqs = Sequences::new_unchecked(vec![
            record!("A", b"ACGT"),
            record!("B", b"AC-T"),
            record!("I", b"ACGT"),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        let phylo = PhyloInfo { msa, tree };

        let model = MyTKFTransducer::new(&[1.0, 1.1, 0.5]);
        let subst = SubstModel::<JC69>::new(&[], &[]);
        let combined = TransducerCostBuilder::new(model.clone(), subst.clone(), phylo.clone())
            .build()
            .unwrap();
        let indel = TransducerIndelCostBuilder::new(model, phylo.clone()).build();
        let subst_cost = SubstitutionCostBuilder::new(subst, phylo).build().unwrap();

        assert_relative_eq!(
            ModelSearchCost::cost(&combined),
            indel.logl() + ModelSearchCost::cost(&subst_cost),
            epsilon = 1e-10
        );
    }

    #[test]
    fn sequence_reestimation_keeps_the_machine_cache() {
        let mut cost = test_cost();
        cost.logl();
        let n_machines = cost.info.borrow().machines_valid.ones().count();
        assert!(n_machines > 0, "logl must populate the machine cache");

        // The MSA changes, the branch lengths and parameters do not.
        let internal = cost.phylo().tree.by_id("I1").idx;
        cost.reestimate_node(&internal).unwrap();
        assert_eq!(cost.info.borrow().ln_edge_valid.ones().count(), 0);
        assert_eq!(cost.info.borrow().machines_valid.ones().count(), n_machines);

        // Parameters affect the machines themselves.
        cost.set_param(2, 0.3);
        assert_eq!(cost.info.borrow().ln_edge_valid.ones().count(), 0);
        assert_eq!(cost.info.borrow().machines_valid.ones().count(), 0);
    }
}
