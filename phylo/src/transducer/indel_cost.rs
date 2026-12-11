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

use fixedbitset::FixedBitSet;
use lazy_static::lazy_static;
use nalgebra::DVector;

use crate::alignment::{AncestralAlignment, Mapping};
use crate::likelihood::{ModelSearchCost, ParamRange, TreeSearchCost};
use crate::phylo_info::PhyloInfo;
use crate::substitution_models::FreqVector;
use crate::transducer::{
    ln_path_score, Accum, EdgeMachine, PairState, ReestimateResult, Reestimator,
    SetReestimateResult, Transducer, TransducerParams,
};
use crate::tree::NodeIdx;
use crate::tree::NodeIdx::{Internal, Leaf};
use crate::tree::Tree;
use crate::Result;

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

    /// Marks the edge scores that can change when `node`'s sequence changes: the
    /// edge above `node` and the edges to `node`'s children. All other edges only
    /// depend on their own (unchanged) endpoints and stay valid.
    pub(super) fn invalidate_incident(&mut self, node: &NodeIdx, children: &[NodeIdx]) {
        self.ln_edge_valid.set(usize::from(node), false);
        for child in children {
            self.ln_edge_valid.set(usize::from(child), false);
        }
    }

    /// Returns the `(node, machine)` pairs needed to re-estimate `nodes`, reusing
    /// cached machines and building (and caching) the missing ones.
    ///
    /// A key is the child of the edge it describes, because that edge uses the
    /// child's branch length. For a set of nodes this is the union of the edges
    /// above each node and the edges to their children.
    pub(super) fn machines_for_set<T: Transducer, AA: AncestralAlignment>(
        &mut self,
        phylo: &PhyloInfo<AA>,
        model: &T,
        nodes: &[NodeIdx],
    ) -> Vec<(NodeIdx, EdgeMachine)> {
        let mut keys: Vec<NodeIdx> = Vec::new();
        for node in nodes {
            if node != &phylo.tree.root && !keys.contains(node) {
                keys.push(*node);
            }
            for child in phylo.tree.children(node) {
                if !keys.contains(child) {
                    keys.push(*child);
                }
            }
        }
        keys.sort_unstable();
        keys.dedup();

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
    pub fn reestimate_node(&mut self, node: &NodeIdx) -> Result<ReestimateResult> {
        Reestimator::new(self).reestimate(node)
    }

    /// Re-estimates the ancestral sequences of `nodes` jointly by Viterbi over
    /// the alignment columns, holding every other sequence fixed.
    ///
    /// The returned log-likelihood is the part of the tree log-likelihood that
    /// depends on `nodes`. The MSA is updated in place and only the incident edge
    /// scores are invalidated.
    pub fn reestimate_nodes(&mut self, nodes: &[NodeIdx]) -> Result<SetReestimateResult> {
        Reestimator::new(self).reestimate_nodes(nodes)
    }

    /// Re-estimates the adjacent nodes `v1` and `v2` jointly.
    pub fn reestimate_pair(&mut self, v1: &NodeIdx, v2: &NodeIdx) -> Result<SetReestimateResult> {
        Reestimator::new(self).reestimate_pair(v1, v2)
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
        let dirty: Vec<usize> = tree.dirty.ones().collect();
        let topology_changed = self
            .phylo
            .tree
            .postorder()
            .iter()
            .any(|node| self.phylo.tree.parent(node) != tree.parent(node));
        // The only supported topology change is a single rooted NNI, which marks
        // exactly the node whose children changed as dirty.
        let is_nni = topology_changed && dirty.len() == 1 && {
            let index = dirty[0];
            let mut old_children = self.phylo.tree.nodes[index].children.clone();
            let mut new_children = tree.nodes[index].children.clone();
            old_children.sort_unstable();
            new_children.sort_unstable();
            old_children != new_children
        };
        if topology_changed && !is_nni {
            unimplemented!(
                "TransducerIndelCost only supports topology updates that are a single \
                 rooted NNI"
            );
        }

        if topology_changed {
            // An NNI swaps one child of the dirty node with one of its siblings:
            // the two moved subtrees keep their mappings but change parents, so
            // their edge scores (and the dirty node's) must be recomputed. Only
            // the dirty node and its old and new children can be affected.
            let mut info = self.info.borrow_mut();
            for &index in &dirty {
                info.ln_edge_valid.set(index, false);
                let node = self.phylo.tree.nodes[index].idx;
                for child in self
                    .phylo
                    .tree
                    .children(&node)
                    .iter()
                    .chain(tree.children(&node))
                {
                    info.ln_edge_valid.set(usize::from(*child), false);
                }
            }
            drop(info);
            self.phylo.tree = tree;
            self.phylo.tree.clean();

            let node = self.phylo.tree.nodes[dirty[0]].idx;
            match self.phylo.tree.parent(&node) {
                Some(parent) => {
                    self.reestimate_pair(&parent, &node)
                        .expect("joint re-estimation after an NNI should succeed");
                }
                None => {
                    self.reestimate_node(&node)
                        .expect("re-estimation of the root after an NNI should succeed");
                }
            }
        } else {
            let mut info = self.info.borrow_mut();
            for idx in dirty {
                info.ln_edge_valid.set(idx, false);
                info.machines_valid.set(idx, false);
            }
            drop(info);
            self.phylo.tree = tree;
            self.phylo.tree.clean();
        }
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
        TransducerIndelCostBuilder::new(MyTKFTransducer::default(), test_phylo()).build()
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

    #[test]
    fn reestimation_only_invalidates_incident_edges() {
        let tree = tree!("(((A:1.0,B:1.0)I1:1.0,C:1.0)I2:1.0,D:1.0)R;");
        let seqs = Sequences::new_unchecked(vec![
            record!("R", b"-AA-"),
            record!("I2", b"AAAA"),
            record!("I1", b"AAAA"),
            record!("A", b"A-A-"),
            record!("B", b"-AA-"),
            record!("C", b"AA--"),
            record!("D", b"-A-A"),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        let phylo = PhyloInfo { msa, tree };
        let mut cost = TransducerIndelCostBuilder::new(MyTKFTransducer::default(), phylo).build();
        cost.logl();

        let i1 = cost.phylo().tree.by_id("I1").idx;
        cost.reestimate_node(&i1).unwrap();

        let id = |name: &str| usize::from(cost.phylo().tree.by_id(name).idx);
        let info = cost.info.borrow();
        // `I1` and its children `A`, `B` depend on `I1`'s sequence.
        for name in ["I1", "A", "B"] {
            assert!(!info.ln_edge_valid[id(name)], "{name} should be invalid");
        }
        // Everything else only depends on its own unchanged endpoints.
        for name in ["I2", "C", "D"] {
            assert!(info.ln_edge_valid[id(name)], "{name} should stay valid");
        }
    }

    #[test]
    fn nni_update_reestimates_the_moved_pair() {
        use approx::assert_relative_eq;

        use crate::likelihood::TreeSearchCost;
        use crate::optimisers::rooted_nni;

        let tree = tree!("(((A:1.0,B:1.0)I1:1.0,C:1.0)I2:1.0,D:1.0)R;");
        let seqs = Sequences::new_unchecked(vec![
            record!("R", b"-AA-"),
            record!("I2", b"AAAA"),
            record!("I1", b"AAAA"),
            record!("A", b"A-A-"),
            record!("B", b"-AA-"),
            record!("C", b"AA--"),
            record!("D", b"-A-A"),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        let phylo = PhyloInfo { msa, tree };
        let model = MyTKFTransducer::default();
        let mut cost = TransducerIndelCostBuilder::new(model.clone(), phylo).build();
        let before = cost.logl();

        // Swap `A` with `I1`'s sibling `C`; the dirty node is `I1` and the
        // re-estimated pair is `(I2, I1)`.
        let i1 = cost.phylo().tree.by_id("I1").idx;
        let a = cost.phylo().tree.by_id("A").idx;
        let new_tree = rooted_nni(&cost.phylo().tree, &i1, &a).unwrap();
        cost.update_tree(new_tree);

        let after = cost.logl();
        assert!(
            after >= before - 1e-8,
            "NNI update decreased the total logl: {before} -> {after}"
        );
        // The cached, partially invalidated cost agrees with a fresh one.
        let fresh = TransducerIndelCostBuilder::new(model, cost.phylo().clone()).build();
        assert_relative_eq!(after, fresh.logl(), epsilon = 1e-10);
    }
}
