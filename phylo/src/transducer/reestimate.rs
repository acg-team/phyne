//! Single-node ancestral-sequence re-estimation under a [`Transducer`].
//!
//! Given a node `v` whose neighbours are fixed, the objective is the product of
//! the conditional edge probabilities of every edge incident to `v`:
//!
//! ```text
//! non-root v:  J(parent, v) * prod_children [ J(v, child) / Z(v) ]
//! root v:      R(v)         * prod_children [ J(v, child) / Z(v) ]
//! ```
//!
//! (`Z(parent)` of the parent edge is constant while `v` changes and is
//! dropped.) The DP is a Viterbi pass over the alignment columns whose state is
//! one edge-machine state per incident edge, plus `v`'s gap/presence bit and a
//! "has emitted any character yet" bit used by sequence-length potentials.
//!
//! Dollo's principle is enforced locally: `v` may not be a gap in a column in
//! which two or more of its adjacent nodes (parent and children) have a
//! character.

use fixedbitset::FixedBitSet;

use crate::alignment::{AncestralAlignment, Mapping};
use crate::phylo_info::PhyloInfo;
use crate::transducer::{EdgeMachine, PairState, Transducer, TransducerIndelCost};
use crate::tree::NodeIdx;
use crate::{bail, Result};

/// Sentinel machine state meaning "this edge has not emitted a column yet".
const NOT_STARTED: usize = 3;
const N_PAIR_STATES: usize = 3;
const N_MACHINE_STATES: usize = N_PAIR_STATES + 1;

/// Result of re-estimating a single ancestral node.
#[derive(Clone, Debug, PartialEq)]
pub struct ReestimateResult {
    /// Conditional log-likelihood of the node's incident edges under the
    /// re-estimated sequence.
    pub logl: f64,
    /// The new gap/presence mapping of the node.
    pub mapping: Mapping,
}

#[derive(Clone)]
struct IncidentEdge {
    neighbor: NodeIdx,
    /// `true` when `v` is the parent side of the edge (a child edge), `false`
    /// when `v` is the child side (the edge to `v`'s parent).
    v_is_parent: bool,
    machine: EdgeMachine,
}

/// Per-context weight of a character, from the model's increment wrapper.
fn prior_increments(context_bits: usize, increment: impl Fn(usize) -> f64) -> Vec<f64> {
    (0..1 << context_bits).map(increment).collect()
}

/// Everything about the local neighbourhood of the node being re-estimated that
/// is constant across alignment columns.
///
/// This includes the per-edge machines, the neighbours' presence patterns and the
/// cached prior weights that the DP reuses for every column.
struct NodeContext<'a> {
    edges: Vec<IncidentEdge>,
    /// Mapping of the fixed neighbour of each edge (same order as `edges`).
    neighbour_mappings: Vec<&'a Mapping>,
    /// Number of adjacent nodes with a character in each column (Dollo rule).
    adjacent_count: Vec<usize>,
    is_root: bool,
    /// Multiplier of the root prior (1 at the root, 0 otherwise).
    root_prior_scale: f64,
    /// Multiplier of the edge parent prior (`-k_children`).
    parent_prior_scale: f64,
    /// `root_prior_increment[context]`: weight of a character in that context, as
    /// reported by the root prior.
    root_prior_increment: Vec<f64>,
    /// Same for the edge parent prior.
    parent_prior_increment: Vec<f64>,
    /// Constant part of the objective (empty-sequence prior contributions).
    potential_base: f64,
}

impl<'a> NodeContext<'a> {
    fn new<T: Transducer, AA: AncestralAlignment>(
        phylo: &'a PhyloInfo<AA>,
        model: &T,
        node: &NodeIdx,
        machines: &[(NodeIdx, EdgeMachine)],
    ) -> Result<Self> {
        if let NodeIdx::Leaf(_) = node {
            bail!(AncestralAlignment, "cannot re-estimate a leaf node: {node}");
        }

        let tree = &phylo.tree;
        let n_columns = phylo.msa.len();
        let is_root = node == &tree.root;

        // Reuse an already-built machine when the caller provides one (the edge
        // above a node is keyed by that node, since it uses the node's blen).
        let machine_for = |key: &NodeIdx, blen: f64| {
            machines
                .iter()
                .find(|(cached, _)| cached == key)
                .map(|(_, machine)| machine.clone())
                .unwrap_or_else(|| model.edge_machine(blen))
        };

        let mut edges = Vec::with_capacity(tree.children(node).len() + usize::from(!is_root));
        if !is_root {
            let parent = tree.parent(node).expect("non-root node has a parent");
            edges.push(IncidentEdge {
                neighbor: parent,
                v_is_parent: false,
                machine: machine_for(node, tree.node(node).blen),
            });
        }
        for child in tree.children(node) {
            edges.push(IncidentEdge {
                neighbor: *child,
                v_is_parent: true,
                machine: machine_for(child, tree.node(child).blen),
            });
        }
        if edges.is_empty() {
            bail!(AncestralAlignment, "node {node} has no incident edges");
        }

        let neighbour_mappings: Vec<&Mapping> = edges
            .iter()
            .map(|edge| crate::transducer::indel_cost::mapping(phylo, &edge.neighbor))
            .collect();
        let adjacent_count: Vec<usize> = (0..n_columns)
            .map(|site| {
                neighbour_mappings
                    .iter()
                    .filter(|mapping| mapping[site].is_some())
                    .count()
            })
            .collect();

        let k_children = tree.children(node).len();
        let root_prior_scale = if is_root { 1.0 } else { 0.0 };
        let parent_prior_scale = -(k_children as f64);
        let potential_base =
            root_prior_scale * model.root_base() + parent_prior_scale * model.parent_base();
        // Cache the per-character prior weights: they depend only on the model
        // parameters and the persistent context, so they are computed once per
        // re-estimation instead of once per DP transition.
        let root_prior_increment =
            prior_increments(model.root_context_bits(), |ctx| model.root_increment(ctx));
        let parent_prior_increment = prior_increments(model.parent_context_bits(), |ctx| {
            model.parent_increment(ctx)
        });

        Ok(Self {
            edges,
            neighbour_mappings,
            adjacent_count,
            is_root,
            root_prior_scale,
            parent_prior_scale,
            root_prior_increment,
            parent_prior_increment,
            potential_base,
        })
    }

    fn n_edges(&self) -> usize {
        self.edges.len()
    }
}

/// Encoding of the DP state: one edge-machine state per incident edge and the
/// persistent contexts of the root and parent priors.
struct StateSpace {
    n_edges: usize,
    root_bits: usize,
    parent_bits: usize,
}

impl StateSpace {
    fn new(n_edges: usize, root_bits: usize, parent_bits: usize) -> Self {
        Self {
            n_edges,
            root_bits,
            parent_bits,
        }
    }

    fn len(&self) -> usize {
        N_MACHINE_STATES.pow(self.n_edges as u32)
            * (1usize << self.root_bits)
            * (1usize << self.parent_bits)
    }

    fn initial_state(&self) -> usize {
        self.encode(&vec![NOT_STARTED; self.n_edges], 0, 0)
    }

    fn encode(&self, machine_states: &[usize], root_ctx: usize, parent_ctx: usize) -> usize {
        let mut tuple = 0usize;
        for &state in machine_states {
            tuple = tuple * N_MACHINE_STATES + state;
        }
        let root_mask = (1usize << self.root_bits) - 1;
        let parent_mask = (1usize << self.parent_bits) - 1;
        ((tuple << self.root_bits) | (root_ctx & root_mask)) << self.parent_bits
            | (parent_ctx & parent_mask)
    }

    fn decode(&self, state: usize) -> (Vec<usize>, usize, usize) {
        let parent_mask = (1usize << self.parent_bits) - 1;
        let parent_ctx = state & parent_mask;
        let mut rest = state >> self.parent_bits;
        let root_mask = (1usize << self.root_bits) - 1;
        let root_ctx = rest & root_mask;
        rest >>= self.root_bits;
        let mut machine_states = vec![0usize; self.n_edges];
        for slot in machine_states.iter_mut().rev() {
            *slot = rest % N_MACHINE_STATES;
            rest /= N_MACHINE_STATES;
        }
        (machine_states, root_ctx, parent_ctx)
    }
}

/// Incremental score and next state of one Viterbi move, or `None` if a
/// required machine transition is forbidden.
struct Step<'a> {
    site: usize,
    machine_states: &'a [usize],
    prev_root_ctx: usize,
    prev_parent_ctx: usize,
    v_has_char: bool,
}

fn transition<T: Transducer>(
    context: &NodeContext<'_>,
    space: &StateSpace,
    model: &T,
    step: &Step<'_>,
) -> Option<(f64, usize)> {
    let mut score = 0.0;
    let mut new_machine_states = step.machine_states.to_vec();
    for (edge_idx, edge) in context.edges.iter().enumerate() {
        let neighbor_has_char = context.neighbour_mappings[edge_idx][step.site].is_some();
        let (parent_has_char, child_has_char) = if edge.v_is_parent {
            (step.v_has_char, neighbor_has_char)
        } else {
            (neighbor_has_char, step.v_has_char)
        };
        let Some(pair_state) = PairState::from_presence(parent_has_char, child_has_char) else {
            continue;
        };
        let state_idx = pair_state as usize;
        let weight = if step.machine_states[edge_idx] == NOT_STARTED {
            edge.machine.ln_start(state_idx)
        } else {
            edge.machine
                .ln_trans(step.machine_states[edge_idx], state_idx)
        };
        if weight == f64::NEG_INFINITY {
            return None;
        }
        score += weight;
        new_machine_states[edge_idx] = state_idx;
    }
    if step.v_has_char {
        score += context.root_prior_scale * context.root_prior_increment[step.prev_root_ctx];
        score += context.parent_prior_scale * context.parent_prior_increment[step.prev_parent_ctx];
    }
    let next_root_ctx = model.root_next_context(step.prev_root_ctx, step.v_has_char);
    let next_parent_ctx = model.parent_next_context(step.prev_parent_ctx, step.v_has_char);
    Some((
        score,
        space.encode(&new_machine_states, next_root_ctx, next_parent_ctx),
    ))
}

/// Runs one Viterbi column, filling `next` and the backpointers for `site`.
fn viterbi_step<T: Transducer>(
    context: &NodeContext<'_>,
    space: &StateSpace,
    model: &T,
    site: usize,
    prev: &[f64],
    next: &mut [f64],
    back: &mut [(u32, bool)],
) {
    for (prev_state, &prev_score) in prev.iter().enumerate() {
        if prev_score == f64::NEG_INFINITY {
            continue;
        }
        let (machine_states, root_ctx, parent_ctx) = space.decode(prev_state);
        for v_has_char in [false, true] {
            // Dollo: a gap is forbidden between two adjacent characters.
            if !v_has_char && context.adjacent_count[site] >= 2 {
                continue;
            }
            let step = Step {
                site,
                machine_states: &machine_states,
                prev_root_ctx: root_ctx,
                prev_parent_ctx: parent_ctx,
                v_has_char,
            };
            let Some((increment, next_state)) = transition(context, space, model, &step) else {
                continue;
            };
            let total = prev_score + increment;
            if total > next[next_state] {
                next[next_state] = total;
                back[site * space.len() + next_state] = (prev_state as u32, v_has_char);
            }
        }
    }
}

/// Adds the per-edge end weights and the potential base to every final state,
/// returning the best score and state.
fn finalize(context: &NodeContext<'_>, space: &StateSpace, scores: &[f64]) -> Option<(f64, usize)> {
    let mut best_score = f64::NEG_INFINITY;
    let mut best_state = usize::MAX;
    for (state, &score) in scores.iter().enumerate() {
        if score == f64::NEG_INFINITY {
            continue;
        }
        let (machine_states, _, _) = space.decode(state);
        let mut total = score + context.potential_base;
        for (edge_idx, edge) in context.edges.iter().enumerate() {
            let machine_state = machine_states[edge_idx];
            total += if machine_state == NOT_STARTED {
                edge.machine.ln_start_to_end()
            } else {
                edge.machine.ln_end(machine_state)
            };
        }
        if total > best_score {
            best_score = total;
            best_state = state;
        }
    }
    (best_state != usize::MAX).then_some((best_score, best_state))
}

/// Follows the backpointers from `best_state` to recover `v`'s presence bit per
/// column.
fn backtrack(
    space: &StateSpace,
    back: &[(u32, bool)],
    best_state: usize,
    n_columns: usize,
) -> FixedBitSet {
    let mut has_char = FixedBitSet::with_capacity(n_columns);
    let mut state = best_state;
    for site in (0..n_columns).rev() {
        let (prev_state, chosen_v_has_char) = back[site * space.len() + state];
        if chosen_v_has_char {
            has_char.insert(site);
        }
        state = prev_state as usize;
    }
    has_char
}

/// Runs the Viterbi DP over all columns, returning the best score and `v`'s
/// presence bit per column.
fn viterbi<T: Transducer>(
    context: &NodeContext<'_>,
    space: &StateSpace,
    model: &T,
    n_columns: usize,
) -> Option<(f64, FixedBitSet)> {
    let mut prev = vec![f64::NEG_INFINITY; space.len()];
    prev[space.initial_state()] = 0.0;
    let mut back = vec![(u32::MAX, false); n_columns * space.len()];

    for site in 0..n_columns {
        let mut next = vec![f64::NEG_INFINITY; space.len()];
        viterbi_step(context, space, model, site, &prev, &mut next, &mut back);
        prev = next;
    }

    let (best_score, best_state) = finalize(context, space, &prev)?;
    Some((best_score, backtrack(space, &back, best_state, n_columns)))
}

/// Converts a per-column presence pattern into an ancestral [`Mapping`].
fn mapping_from_presence(has_char: &FixedBitSet) -> Mapping {
    let mut mapping = Vec::with_capacity(has_char.len());
    let mut next_position = 0usize;
    for site in 0..has_char.len() {
        if has_char.contains(site) {
            mapping.push(Some(next_position));
            next_position += 1;
        } else {
            mapping.push(None);
        }
    }
    mapping
}

/// Re-estimates the ancestral sequence at `node` and updates the MSA in place,
/// building the incident edge machines from the model.
///
/// Only used by the tests; the cost re-estimation path reuses its machine cache.
#[cfg(test)]
pub(crate) fn reestimate_node<T: Transducer, AA: AncestralAlignment>(
    phylo: &mut PhyloInfo<AA>,
    model: &T,
    node: &NodeIdx,
) -> Result<ReestimateResult> {
    reestimate_with_machines(phylo, model, node, &[])
}

/// Re-estimates nodes of a [`TransducerIndelCost`], borrowing it so the cost's
/// edge-machine cache can be reused (analogous to the TKF
/// `EdgeSeqsReestimator`).
///
/// [`TransducerIndelCost`]: crate::transducer::TransducerIndelCost
pub struct Reestimator<'a, T: Transducer, AA: AncestralAlignment> {
    cost: &'a mut TransducerIndelCost<T, AA>,
}

impl<'a, T: Transducer, AA: AncestralAlignment> Reestimator<'a, T, AA> {
    /// Creates a re-estimator for the given cost.
    pub fn new(cost: &'a mut TransducerIndelCost<T, AA>) -> Self {
        Self { cost }
    }

    /// Re-estimates the ancestral sequence at `node` in place, reusing the
    /// cost's cached machines where possible.
    pub fn reestimate(&mut self, node: &NodeIdx) -> Result<ReestimateResult> {
        let machines = {
            let mut info = self.cost.info.borrow_mut();
            info.machines_for(&self.cost.phylo, &self.cost.model, node)
        };
        let result =
            reestimate_with_machines(&mut self.cost.phylo, &self.cost.model, node, &machines)?;
        let children = self.cost.phylo.tree.children(node);
        self.cost
            .info
            .borrow_mut()
            .invalidate_incident(node, children);
        Ok(result)
    }
}

/// Re-estimation core: like [`reestimate_node`], but reuses the given
/// `(node, machine)` pairs. A pair applies to the edge whose branch length
/// belongs to the keyed node.
fn reestimate_with_machines<T: Transducer, AA: AncestralAlignment>(
    phylo: &mut PhyloInfo<AA>,
    model: &T,
    node: &NodeIdx,
    machines: &[(NodeIdx, EdgeMachine)],
) -> Result<ReestimateResult> {
    let context = NodeContext::new(phylo, model, node, machines)?;
    let root_bits = if context.is_root {
        model.root_context_bits()
    } else {
        0
    };
    let space = StateSpace::new(context.n_edges(), root_bits, model.parent_context_bits());
    let Some((logl, has_char)) = viterbi(&context, &space, model, phylo.msa.len()) else {
        bail!(
            AncestralAlignment,
            "no valid re-estimation path for node {node}"
        );
    };

    let mapping = mapping_from_presence(&has_char);
    phylo.msa.update_ancestral_map(node, mapping.clone())?;
    Ok(ReestimateResult { logl, mapping })
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use std::path::Path;

    use approx::assert_relative_eq;
    use rstest::rstest;

    use super::*;
    use crate::alignment::{Alignment, Sequences, MASA};
    use crate::phylo_info::PhyloInfoBuilder;
    use crate::tkf_model::transducer::{
        AlifritzMachine, FragmentAwarePrior, FragmentLengthPrior, InsertOnlyMachine,
        MyTKFTransducer, SeqLenPrior, Tkf92Alifritz, ZeroPrior,
    };
    use crate::transducer::{
        ln_path_score, Accum, ComposedTransducer, PairState, Transducer, TransducerIndelCostBuilder,
    };
    use crate::{record_wo_desc as record, tree};

    /// Alifritz machine with the fragment-aware priors.
    fn alifritz(params: &[f64]) -> Tkf92Alifritz<FragmentAwarePrior, FragmentLengthPrior> {
        Tkf92Alifritz::with_priors(FragmentAwarePrior, FragmentLengthPrior, params)
    }

    /// Alifritz machine with the marginal sequence-length priors.
    fn alifritz_seq_len(params: &[f64]) -> Tkf92Alifritz<SeqLenPrior, SeqLenPrior> {
        Tkf92Alifritz::with_priors(SeqLenPrior, SeqLenPrior, params)
    }

    fn edge_columns(phylo: &PhyloInfo<MASA>, parent: &NodeIdx, child: &NodeIdx) -> Vec<PairState> {
        use crate::transducer::indel_cost::mapping;
        mapping(phylo, parent)
            .iter()
            .zip(mapping(phylo, child))
            .filter_map(|(parent, child)| {
                PairState::from_presence(parent.is_some(), child.is_some())
            })
            .collect()
    }

    /// The node-local objective the re-estimation DP maximises, recomputed from
    /// scratch from the (public) model API and the current MSA.
    fn clean_objective<T: Transducer>(model: &T, phylo: &PhyloInfo<MASA>, node: &NodeIdx) -> f64 {
        let tree = &phylo.tree;
        let node_mapping = crate::transducer::indel_cost::mapping(phylo, node);
        let mut total = 0.0;
        if node == &tree.root {
            total += model.root_ln_prior(node_mapping);
        }
        let children = tree.children(node);
        total -= children.len() as f64 * model.parent_ln_prior(node_mapping);
        if let Some(parent) = tree.parent(node) {
            let columns = edge_columns(phylo, &parent, node);
            total += ln_path_score(
                &model.edge_machine(tree.node(node).blen),
                &columns,
                Accum::Forward,
            );
        }
        for child in children {
            let columns = edge_columns(phylo, node, child);
            total += ln_path_score(
                &model.edge_machine(tree.node(child).blen),
                &columns,
                Accum::Forward,
            );
        }
        total
    }

    fn check_clean_objective(model: &impl Transducer, mut phylo: PhyloInfo<MASA>) {
        let nodes: Vec<NodeIdx> = phylo
            .tree
            .postorder()
            .iter()
            .copied()
            .filter(|node| matches!(node, NodeIdx::Internal(_)))
            .collect();
        for node in nodes {
            let old = clean_objective(model, &phylo, &node);
            let result = reestimate_node(&mut phylo, model, &node).unwrap();
            let new = clean_objective(model, &phylo, &node);
            assert_relative_eq!(result.logl, new, epsilon = 1e-8);
            assert!(
                new >= old - 1e-9,
                "re-estimation decreased the objective at {node}: {old} -> {new}"
            );
        }
    }

    fn cherry_phylo() -> PhyloInfo<MASA> {
        let tree = tree!("((A:1.0,B:1.0)I:1.0,C:1.0)R;");
        let seqs = Sequences::new_unchecked(vec![
            record!("R", b"-AA-"),
            record!("I", b"AAAA"),
            record!("A", b"A-A-"),
            record!("B", b"-AA-"),
            record!("C", b"AA--"),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        PhyloInfo { msa, tree }
    }

    fn caterpillar_phylo() -> PhyloInfo<MASA> {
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
        PhyloInfo { msa, tree }
    }

    fn mapping_from_assignment(assignment: &FixedBitSet) -> Mapping {
        let mut mapping = Vec::with_capacity(assignment.len());
        let mut next_position = 0usize;
        for site in 0..assignment.len() {
            if assignment.contains(site) {
                mapping.push(Some(next_position));
                next_position += 1;
            } else {
                mapping.push(None);
            }
        }
        mapping
    }

    fn bitset_from_mapping(mapping: &Mapping) -> FixedBitSet {
        let mut bits = FixedBitSet::with_capacity(mapping.len());
        for (site, position) in mapping.iter().enumerate() {
            if position.is_some() {
                bits.insert(site);
            }
        }
        bits
    }

    fn neighbours<AA: AncestralAlignment>(phylo: &PhyloInfo<AA>, node: &NodeIdx) -> Vec<NodeIdx> {
        let children = phylo.tree.children(node);
        let parent = phylo.tree.parent(node);
        let mut neighbours = Vec::with_capacity(children.len() + usize::from(parent.is_some()));
        if let Some(parent) = parent {
            neighbours.push(parent);
        }
        neighbours.extend(children.iter().copied());
        neighbours
    }

    fn presence_bits<AA: AncestralAlignment>(phylo: &PhyloInfo<AA>, node: &NodeIdx) -> FixedBitSet {
        crate::transducer::indel_cost::mapping(phylo, node)
            .iter()
            .enumerate()
            .filter_map(|(site, position)| position.is_some().then_some(site))
            .collect()
    }

    /// Presence of the fixed neighbours of `node`, computed once per node.
    fn neighbour_presence<AA: AncestralAlignment>(
        phylo: &PhyloInfo<AA>,
        node: &NodeIdx,
    ) -> Vec<(NodeIdx, FixedBitSet)> {
        neighbours(phylo, node)
            .into_iter()
            .map(|neighbor| {
                let bits = presence_bits(phylo, &neighbor);
                (neighbor, bits)
            })
            .collect()
    }

    fn is_dollo_feasible(assignment: &FixedBitSet, presence: &[(NodeIdx, FixedBitSet)]) -> bool {
        for site in 0..assignment.len() {
            if !assignment.contains(site) {
                let adjacent_chars = presence
                    .iter()
                    .filter(|(_, has)| has.contains(site))
                    .count();
                if adjacent_chars >= 2 {
                    return false;
                }
            }
        }
        true
    }

    fn brute_force_objective<AA: AncestralAlignment>(
        phylo: &PhyloInfo<AA>,
        model: &impl Transducer,
        node: &NodeIdx,
        assignment: &FixedBitSet,
        presence: &[(NodeIdx, FixedBitSet)],
    ) -> f64 {
        let tree = &phylo.tree;
        let is_root = node == &tree.root;
        let mapping = mapping_from_presence(assignment);
        let mut total = 0.0;
        if is_root {
            total += model.root_ln_prior(&mapping);
        }
        let k_children = tree.children(node).len();
        total -= (k_children as f64) * model.parent_ln_prior(&mapping);

        let mut edges = Vec::with_capacity(tree.children(node).len() + usize::from(!is_root));
        if !is_root {
            edges.push((tree.parent(node).unwrap(), *node, tree.node(node).blen));
        }
        for child in tree.children(node) {
            edges.push((*node, *child, tree.node(child).blen));
        }

        for (parent, child, blen) in edges {
            let machine = model.edge_machine(blen);
            // `None` means the endpoint is the node being re-estimated.
            let parent_bits = presence
                .iter()
                .find(|(idx, _)| idx == &parent)
                .map(|(_, bits)| bits);
            let child_bits = presence
                .iter()
                .find(|(idx, _)| idx == &child)
                .map(|(_, bits)| bits);
            let mut columns = Vec::with_capacity(assignment.len());
            for site in 0..assignment.len() {
                let has_char = assignment.contains(site);
                let parent_has_char = parent_bits.map_or(has_char, |bits| bits.contains(site));
                let child_has_char = child_bits.map_or(has_char, |bits| bits.contains(site));
                if let Some(pair_state) = PairState::from_presence(parent_has_char, child_has_char)
                {
                    columns.push(pair_state);
                }
            }
            total += ln_path_score(&machine, &columns, Accum::Viterbi);
        }
        total
    }

    fn brute_force<AA: AncestralAlignment>(
        phylo: &PhyloInfo<AA>,
        model: &impl Transducer,
        node: &NodeIdx,
    ) -> (f64, Mapping, usize) {
        let n_columns = phylo.msa.len();
        let presence = neighbour_presence(phylo, node);
        let mut best_logl = f64::NEG_INFINITY;
        let mut best_mapping = vec![None; n_columns];
        let mut n_optimal = 0usize;
        for mask in 0..(1u64 << n_columns) {
            let mut assignment = FixedBitSet::with_capacity(n_columns);
            for site in 0..n_columns {
                if (mask >> site) & 1 == 1 {
                    assignment.insert(site);
                }
            }
            if !is_dollo_feasible(&assignment, &presence) {
                continue;
            }
            let logl = brute_force_objective(phylo, model, node, &assignment, &presence);
            if logl > best_logl + 1e-9 {
                best_logl = logl;
                best_mapping = mapping_from_assignment(&assignment);
                n_optimal = 1;
            } else if (logl - best_logl).abs() <= 1e-9 {
                n_optimal += 1;
            }
        }
        (best_logl, best_mapping, n_optimal)
    }

    #[derive(Clone, Debug)]
    struct IterationInfo {
        iteration: usize,
        node_id: String,
        logl: f64,
    }

    fn load_precalculated_brute_force_maxes(
        file_path: &Path,
        iteration_info: &mut Vec<IterationInfo>,
    ) {
        let contents = match std::fs::read_to_string(file_path) {
            Ok(contents) => contents,
            Err(_) => {
                println!(
                    "Precalculated brute force maxes file not found at {file_path:?}. \
                     Not loading any precalculated values."
                );
                return;
            }
        };
        iteration_info.reserve(contents.lines().count());
        let rerun_hint = "Consider rerunning with recompute-brute-force-asr feature";
        for line in contents.lines() {
            let mut parts = Vec::with_capacity(3);
            parts.extend(line.trim().split(','));
            if parts.len() != 3 {
                panic!(
                    "Invalid line in precalculated brute force maxes file: {line}. \
                     It should contain 3 ',' separated columns. {rerun_hint}"
                );
            }
            let iteration = parts[0]
                .parse::<usize>()
                .expect("Could not parse iteration number. {rerun_hint}");
            let node_id = parts[1].to_string();
            let logl = parts[2]
                .parse::<f64>()
                .expect("Could not parse logl value. {rerun_hint}");
            iteration_info.push(IterationInfo {
                iteration,
                node_id,
                logl,
            });
        }
    }

    fn append_brute_force_max(path: &std::path::Path, iteration: usize, node: String, logl: f64) {
        use std::io::Write;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .expect("Could not open precalculated brute force maxes file");
        let mut writer = std::io::BufWriter::new(file);
        writeln!(writer, "{iteration},{node},{logl}")
            .expect("Could not append brute force max to file");
    }

    fn delete_existing_brute_force_max_file(file_path: &std::path::Path) {
        if file_path.exists() {
            std::fs::remove_file(file_path)
                .expect("Could not delete existing brute force max file");
        }
    }

    fn calc_or_lookup_brute_force_max(
        iteration: usize,
        iteration_info: &[IterationInfo],
        precalculated_file: &std::path::Path,
        phylo: &PhyloInfo<MASA>,
        model: &impl Transducer,
        node: &NodeIdx,
    ) -> f64 {
        if iteration < iteration_info.len() {
            let saved = &iteration_info[iteration];
            let hint = "Consider rerunning with recompute-brute-force-asr feature";
            assert_eq!(
                saved.iteration, iteration,
                "Mismatched iteration number in save file {precalculated_file:?} \
                 at iteration {iteration}. {hint}"
            );
            assert_eq!(
                saved.node_id,
                phylo.tree.node(node).id,
                "Mismatched node id in save file {precalculated_file:?} \
                 at iteration {iteration}. {hint}"
            );
            saved.logl
        } else {
            let max = brute_force(phylo, model, node).0;
            append_brute_force_max(
                precalculated_file,
                iteration,
                phylo.tree.node(node).id.clone(),
                max,
            );
            max
        }
    }

    fn check(model: impl Transducer, phylo: PhyloInfo<MASA>, node_id: &str) {
        let node = phylo.tree.by_id(node_id).idx;
        let _ = check_node(model, phylo, node);
    }

    #[derive(Clone, Copy, Debug, Default)]
    struct CheckOutcome {
        assignment_changed: bool,
        logl_changed: bool,
        dp_matches_brute: bool,
        unique_optimum: bool,
    }

    /// Checks one DP-vs-brute-force case and reports whether the assignment /
    /// logl changed and whether the DP picked the same argmax as the brute force.
    fn check_node(model: impl Transducer, phylo: PhyloInfo<MASA>, node: NodeIdx) -> CheckOutcome {
        let original_assignment = bitset_from_mapping(phylo.msa.ancestral_map(&node));
        let presence = neighbour_presence(&phylo, &node);
        let input_feasible = is_dollo_feasible(&original_assignment, &presence);
        let initial_logl =
            brute_force_objective(&phylo, &model, &node, &original_assignment, &presence);
        let (brute_logl, brute_mapping, n_optimal) = brute_force(&phylo, &model, &node);

        let mut reestimated = phylo.clone();
        let result = reestimate_node(&mut reestimated, &model, &node).unwrap();

        assert_relative_eq!(result.logl, brute_logl, epsilon = 1e-8);
        let assignment = bitset_from_mapping(&result.mapping);
        assert!(
            is_dollo_feasible(&assignment, &presence),
            "DP assignment violates Dollo: {assignment:?}"
        );
        let dp_objective = brute_force_objective(&phylo, &model, &node, &assignment, &presence);
        assert_relative_eq!(dp_objective, brute_logl, epsilon = 1e-8);
        // The MSA was updated to the DP mapping.
        assert_eq!(reestimated.msa.ancestral_map(&node), &result.mapping);
        // Sanity: the brute-force mapping is also optimal.
        assert_relative_eq!(
            brute_force_objective(
                &phylo,
                &model,
                &node,
                &bitset_from_mapping(&brute_mapping),
                &presence
            ),
            brute_logl,
            epsilon = 1e-8
        );

        let assignment_changed = original_assignment != assignment;
        let logl_changed = (initial_logl - brute_logl).abs() > 1e-9;
        assert!(
            !input_feasible || initial_logl <= brute_logl + 1e-8,
            "brute-force optimum {brute_logl} is worse than the feasible initial assignment {initial_logl}"
        );
        // A logl change implies an assignment change.
        assert!(
            !logl_changed || assignment_changed,
            "logl changed but the gap/presence assignment did not"
        );
        let dp_matches_brute = result.mapping == brute_mapping;
        // With a unique optimum the two argmaxes must be identical; with ties
        // either optimal assignment is valid, but both are scored above.
        if n_optimal == 1 {
            assert_eq!(
                result.mapping, brute_mapping,
                "unique optimum but DP argmax differs from brute-force argmax"
            );
        }
        CheckOutcome {
            assignment_changed,
            logl_changed,
            dp_matches_brute,
            unique_optimum: n_optimal == 1,
        }
    }

    #[test]
    fn reestimate_internal_node_matches_brute_force_tkf92() {
        check(MyTKFTransducer::new(&[1.0, 1.1, 0.5]), cherry_phylo(), "I");
    }

    #[test]
    fn reestimate_root_matches_brute_force_tkf92() {
        check(MyTKFTransducer::new(&[1.0, 1.1, 0.5]), cherry_phylo(), "R");
    }

    #[test]
    fn reestimate_deep_internal_node_matches_brute_force_tkf92() {
        check(
            MyTKFTransducer::new(&[1.0, 1.1, 0.5]),
            caterpillar_phylo(),
            "I1",
        );
    }

    #[test]
    fn reestimate_deep_root_child_matches_brute_force_tkf92() {
        check(
            MyTKFTransducer::new(&[1.0, 1.1, 0.5]),
            caterpillar_phylo(),
            "I2",
        );
    }

    #[test]
    fn reestimate_internal_node_matches_brute_force_alifritz_fragment_aware() {
        check(alifritz(&[1.0, 1.1, 0.5]), cherry_phylo(), "I");
    }

    #[test]
    fn reestimate_internal_node_matches_brute_force_alifritz_seq_len() {
        check(alifritz_seq_len(&[1.0, 1.1, 0.5]), cherry_phylo(), "I");
    }

    /// Root prior and parent prior from different families: exercises the
    /// generalised potential (fragment-aware root + length-only parent).
    #[test]
    fn reestimate_internal_node_matches_brute_force_mixed_priors() {
        check(
            Tkf92Alifritz::with_priors(FragmentAwarePrior, SeqLenPrior, &[1.0, 1.1, 0.5]),
            cherry_phylo(),
            "I",
        );
    }

    #[test]
    fn reestimate_root_matches_brute_force_alifritz() {
        check(alifritz(&[1.0, 1.1, 0.5]), cherry_phylo(), "R");
    }

    #[test]
    fn reestimating_a_node_does_not_decrease_the_total_logl_and_is_idempotent() {
        let model = MyTKFTransducer::new(&[1.0, 1.1, 0.5]);
        let mut cost = TransducerIndelCostBuilder::new(model, cherry_phylo()).build();
        let before = cost.logl();
        let node = cost.phylo().tree.by_id("I").idx;

        let first = cost.reestimate_node(&node).unwrap();
        let after = cost.logl();
        assert!(
            after >= before - 1e-9,
            "re-estimation decreased the total logl: before = {before}, after = {after}"
        );

        let second = cost.reestimate_node(&node).unwrap();
        assert_relative_eq!(second.logl, first.logl, epsilon = 1e-9);
        assert_eq!(second.mapping, first.mapping);
    }

    /// The root prior is evaluated from the root's *current* mapping, so
    /// re-estimating the root must not leave a stale cached prior behind.
    #[test]
    fn reestimating_the_root_keeps_the_cached_logl_consistent() {
        let model = MyTKFTransducer::new(&[1.0, 1.1, 0.5]);
        let mut cost = TransducerIndelCostBuilder::new(model.clone(), cherry_phylo()).build();
        let before_mapping = cost
            .phylo()
            .msa
            .ancestral_map(&cost.phylo().tree.root)
            .clone();
        let before = cost.logl();

        let root = cost.phylo().tree.root;
        let result = cost.reestimate_node(&root).unwrap();
        assert_ne!(
            result.mapping, before_mapping,
            "dataset chosen for this test does not change the root"
        );
        let after = cost.logl();

        let fresh = TransducerIndelCostBuilder::new(model, cost.phylo().clone()).build();
        assert_relative_eq!(after, fresh.logl(), epsilon = 1e-9);
        assert!(
            after >= before - 1e-9,
            "root re-estimation decreased the total logl: before = {before}, after = {after}"
        );
    }

    /// Differential test on IQ-TREE AliSim datasets (see `generate.sh` in the
    /// data directory). Every internal node of every simulated MASA is
    /// re-estimated with the DP and cross-checked against the brute force.
    #[test]
    fn simulated_msas_match_brute_force() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/transducer/simulated");
        let mut n_datasets = 0usize;
        let mut n_nodes = 0usize;
        let mut n_checks = 0usize;
        let mut n_assignment_changed = 0usize;
        let mut n_logl_changed = 0usize;
        let mut n_dp_matches_brute = 0usize;
        let mut n_unique_optima = 0usize;

        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("fa") {
                continue;
            }
            let tree_path = path.with_extension("full.treefile");
            let phylo = PhyloInfoBuilder::with_attrs(&path, &tree_path)
                .build_with_ancestors()
                .unwrap();

            for node in phylo.tree.preorder() {
                if matches!(node, NodeIdx::Leaf(_)) {
                    continue;
                }
                let node = *node;
                let outcomes = [
                    check_node(MyTKFTransducer::new(&[1.0, 1.1, 0.5]), phylo.clone(), node),
                    check_node(alifritz(&[1.0, 1.1, 0.5]), phylo.clone(), node),
                    check_node(alifritz_seq_len(&[1.0, 1.1, 0.5]), phylo.clone(), node),
                ];
                for outcome in outcomes {
                    n_assignment_changed += usize::from(outcome.assignment_changed);
                    n_logl_changed += usize::from(outcome.logl_changed);
                    n_dp_matches_brute += usize::from(outcome.dp_matches_brute);
                    n_unique_optima += usize::from(outcome.unique_optimum);
                }
                n_checks += 3;
                n_nodes += 1;
            }
            n_datasets += 1;
        }

        assert!(
            n_datasets >= 64,
            "expected at least 64 simulated datasets, found {n_datasets}"
        );
        assert!(
            n_nodes >= 224,
            "expected at least 224 internal-node checks, found {n_nodes}"
        );
        assert!(
            n_assignment_changed > 0,
            "re-estimation never changed an assignment in the uniform-branch data"
        );
        assert!(
            n_unique_optima > 0,
            "no unique optimum found; the argmax-equality check is vacuous"
        );
        assert!(
            n_dp_matches_brute >= n_unique_optima,
            "DP argmax differed from the brute-force argmax despite a unique optimum"
        );
        println!(
            "checked {n_datasets} simulated datasets / {n_nodes} internal nodes; \
             {n_assignment_changed}/{n_checks} assignments changed, \
             {n_logl_changed}/{n_checks} logls changed, \
             DP argmax == brute force in {n_dp_matches_brute}/{n_checks} cases \
             ({n_unique_optima} unique optima)"
        );
    }

    /// Differential test on the exponential-branch AliSim datasets (see
    /// `data/transducer/simulated_exp/generate.sh`). Covers four topologies,
    /// branch-length means 0.05/0.1/0.2, two random replicates each, every
    /// internal node and all three models.
    #[test]
    fn simulated_exp_msas_match_brute_force() {
        use std::path::Path;

        use crate::phylo_info::PhyloInfoBuilder;

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/transducer/simulated_exp");
        let mut n_datasets = 0usize;
        let mut n_nodes = 0usize;
        let mut n_columns_total = 0usize;
        let mut n_checks = 0usize;
        let mut n_assignment_changed = 0usize;
        let mut n_logl_changed = 0usize;
        let mut n_dp_matches_brute = 0usize;
        let mut n_unique_optima = 0usize;

        for entry in std::fs::read_dir(&root).unwrap() {
            let dir = entry.unwrap().path();
            let fa = dir.join("sim.fa");
            if !fa.is_file() {
                continue;
            }
            let tree_path = dir.join("sim.full.treefile");
            let phylo = PhyloInfoBuilder::with_attrs(&fa, &tree_path)
                .build_with_ancestors()
                .unwrap();
            n_columns_total += phylo.msa.len();

            for node in phylo.tree.preorder() {
                if matches!(node, NodeIdx::Leaf(_)) {
                    continue;
                }
                let node = *node;
                let outcomes = [
                    check_node(MyTKFTransducer::new(&[1.0, 1.1, 0.5]), phylo.clone(), node),
                    check_node(alifritz(&[1.0, 1.1, 0.5]), phylo.clone(), node),
                    check_node(alifritz_seq_len(&[1.0, 1.1, 0.5]), phylo.clone(), node),
                ];
                for outcome in outcomes {
                    n_assignment_changed += usize::from(outcome.assignment_changed);
                    n_logl_changed += usize::from(outcome.logl_changed);
                    n_dp_matches_brute += usize::from(outcome.dp_matches_brute);
                    n_unique_optima += usize::from(outcome.unique_optimum);
                }
                n_checks += 3;
                n_nodes += 1;
            }
            n_datasets += 1;
        }

        assert!(
            n_datasets >= 24,
            "expected at least 24 exponential-branch datasets, found {n_datasets}"
        );
        assert!(
            n_nodes >= 114,
            "expected at least 114 internal-node checks, found {n_nodes}"
        );
        assert!(
            n_assignment_changed > 0,
            "re-estimation never changed an assignment in the exponential-branch data"
        );
        assert!(
            n_unique_optima > 0,
            "no unique optimum found; the argmax-equality check is vacuous"
        );
        assert!(
            n_dp_matches_brute >= n_unique_optima,
            "DP argmax differed from the brute-force argmax despite a unique optimum"
        );
        println!(
            "checked {n_datasets} exponential-branch datasets / {n_nodes} internal nodes \
             (avg {:.1} columns); {n_assignment_changed}/{n_checks} assignments changed, \
             {n_logl_changed}/{n_checks} logls changed, \
             DP argmax == brute force in {n_dp_matches_brute}/{n_checks} cases \
             ({n_unique_optima} unique optima)",
            n_columns_total as f64 / n_datasets as f64
        );
    }

    /// File-backed brute-force cache: reads precomputed maxima from
    /// `data/transducer/reestimate/precalculated_brute_force_maxes.csv`,
    /// recomputes and appends any missing values, and checks the DP against
    /// them. Force a full recomputation with:
    /// `cargo test --lib transducer --features recompute-brute-force-asr`
    #[test]
    #[cfg_attr(feature = "ci_coverage", ignore)]
    fn transducer_reestimate_precalculated_brute_force() {
        use crate::phylo_info::PhyloInfoBuilder;
        use crate::transducer::TransducerIndelCostBuilder;

        let dir = std::path::Path::new("data/transducer/reestimate");
        let fa = dir.join("masa.fa");
        let tree_file = dir.join("masa.full.treefile");
        let mut phylo = PhyloInfoBuilder::with_attrs(fa, tree_file)
            .build_with_ancestors()
            .unwrap();
        let model = MyTKFTransducer::new(&[1.0, 1.1, 0.5]);
        let precalculated_file = dir.join("precalculated_brute_force_maxes.csv");

        if cfg!(feature = "recompute-brute-force-asr") {
            delete_existing_brute_force_max_file(&precalculated_file);
        }
        let mut iteration_info = Vec::new();
        load_precalculated_brute_force_maxes(&precalculated_file, &mut iteration_info);

        let repeat = 5;
        let nodes: Vec<NodeIdx> = phylo
            .tree
            .postorder()
            .iter()
            .filter(|node| matches!(node, NodeIdx::Internal(_)))
            .copied()
            .collect::<Vec<_>>()
            .repeat(repeat);
        let n_total = nodes.len();
        let n_cached = iteration_info.len().min(n_total);
        let mut n_computed = 0usize;

        for (iteration, node) in nodes.into_iter().enumerate() {
            let input = phylo.clone();
            let brute_max = calc_or_lookup_brute_force_max(
                iteration,
                &iteration_info,
                &precalculated_file,
                &input,
                &model,
                &node,
            );
            if iteration >= iteration_info.len() {
                n_computed += 1;
            }

            let before = TransducerIndelCostBuilder::new(model.clone(), input)
                .build()
                .logl();
            let result = reestimate_node(&mut phylo, &model, &node).unwrap();
            let after = TransducerIndelCostBuilder::new(model.clone(), phylo.clone())
                .build()
                .logl();

            assert_relative_eq!(result.logl, brute_max, epsilon = 1e-8);
            assert!(
                after >= before - 1e-9,
                "total logl decreased: {before} -> {after}"
            );
        }
        println!(
            "precalculated brute force maxes: {n_cached} cached, {n_computed} computed, \
             {n_total} total"
        );
    }

    #[derive(Clone, Copy, Debug, Default)]
    struct ChangeCounts {
        checks: usize,
        assignment_changed: usize,
        logl_changed: usize,
    }

    /// Counts how often re-estimation changes the assignment/logl, using only
    /// the DP (cheap; no `2^n` brute force).
    fn count_changes(
        model: impl Transducer,
        datasets: &[(std::path::PathBuf, std::path::PathBuf)],
    ) -> ChangeCounts {
        use crate::phylo_info::PhyloInfoBuilder;

        let mut counts = ChangeCounts::default();
        for (fa, tree) in datasets {
            let phylo = PhyloInfoBuilder::with_attrs(fa, tree)
                .build_with_ancestors()
                .unwrap();
            for node in phylo.tree.preorder() {
                if matches!(node, NodeIdx::Leaf(_)) {
                    continue;
                }
                let node = *node;
                let original = bitset_from_mapping(phylo.msa.ancestral_map(&node));
                let presence = neighbour_presence(&phylo, &node);
                let initial_logl =
                    brute_force_objective(&phylo, &model, &node, &original, &presence);
                let mut reestimated = phylo.clone();
                let result = reestimate_node(&mut reestimated, &model, &node).unwrap();
                let assignment = bitset_from_mapping(&result.mapping);
                counts.checks += 1;
                counts.assignment_changed += usize::from(original != assignment);
                counts.logl_changed += usize::from((initial_logl - result.logl).abs() > 1e-9);
            }
        }
        counts
    }

    /// Prints assignment/logl change counts for the datasets in
    /// `TRANSDUCER_SIM_DIR` without running the brute force.
    #[test]
    #[ignore = "analysis; set TRANSDUCER_SIM_DIR"]
    fn reestimate_assignment_change_counts() {
        use std::path::Path;

        let dir = std::env::var("TRANSDUCER_SIM_DIR").expect("set TRANSDUCER_SIM_DIR");
        let dir = Path::new(&dir);
        let mut datasets = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                let fa = path.join("sim.fa");
                if fa.is_file() {
                    datasets.push((fa, path.join("sim.full.treefile")));
                }
            } else if path.extension().and_then(|ext| ext.to_str()) == Some("fa") {
                datasets.push((path.clone(), path.with_extension("full.treefile")));
            }
        }

        let mut total = ChangeCounts::default();
        let per_model = [
            (
                "TKF92",
                count_changes(MyTKFTransducer::new(&[1.0, 1.1, 0.5]), &datasets),
            ),
            (
                "Alifritz FragmentAware",
                count_changes(alifritz(&[1.0, 1.1, 0.5]), &datasets),
            ),
            (
                "Alifritz SeqLen",
                count_changes(alifritz_seq_len(&[1.0, 1.1, 0.5]), &datasets),
            ),
        ];
        for (label, counts) in per_model {
            println!(
                "{label}: {}/{} assignments changed, {}/{} logls changed",
                counts.assignment_changed, counts.checks, counts.logl_changed, counts.checks
            );
            total.checks += counts.checks;
            total.assignment_changed += counts.assignment_changed;
            total.logl_changed += counts.logl_changed;
        }
        println!(
            "TOTAL ({} datasets): {}/{} assignments changed, {}/{} logls changed",
            datasets.len(),
            total.assignment_changed,
            total.checks,
            total.logl_changed,
            total.checks
        );
    }

    /// Scaling harness for the brute-force oracle. Run explicitly with
    /// `TRANSDUCER_SIM_DIR=<dir> cargo test --lib brute_force_scaling -- --ignored --nocapture`.
    #[test]
    #[ignore = "scaling study; set TRANSDUCER_SIM_DIR"]
    fn brute_force_scaling() {
        use std::path::Path;
        use std::time::Instant;

        use crate::phylo_info::PhyloInfoBuilder;

        let dir = std::env::var("TRANSDUCER_SIM_DIR").expect("set TRANSDUCER_SIM_DIR");
        let dir = Path::new(&dir);
        let started = Instant::now();
        let mut n_datasets = 0usize;
        let mut n_nodes = 0usize;
        let mut max_columns = 0usize;
        let mut total_columns = 0usize;

        // Accept either a flat directory of `*.fa` files or one subdirectory
        // per dataset containing `sim.fa` + `sim.full.treefile`.
        let mut datasets = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                let fa = path.join("sim.fa");
                if fa.is_file() {
                    datasets.push((fa, path.join("sim.full.treefile")));
                }
            } else if path.extension().and_then(|ext| ext.to_str()) == Some("fa") {
                datasets.push((path.clone(), path.with_extension("full.treefile")));
            }
        }

        for (fa, tree_path) in datasets {
            let phylo = PhyloInfoBuilder::with_attrs(&fa, &tree_path)
                .build_with_ancestors()
                .unwrap();
            let n_columns = phylo.msa.len();
            max_columns = max_columns.max(n_columns);
            total_columns += n_columns;

            for node in phylo.tree.preorder() {
                if matches!(node, NodeIdx::Leaf(_)) {
                    continue;
                }
                let node = *node;
                check_node(MyTKFTransducer::new(&[1.0, 1.1, 0.5]), phylo.clone(), node);
                check_node(alifritz(&[1.0, 1.1, 0.5]), phylo.clone(), node);
                check_node(alifritz_seq_len(&[1.0, 1.1, 0.5]), phylo.clone(), node);
                n_nodes += 1;
            }
            n_datasets += 1;
        }

        println!(
            "SCALING datasets={n_datasets} nodes={n_nodes} max_columns={max_columns} \
             avg_columns={:.1} elapsed={:.3}s",
            total_columns as f64 / n_datasets as f64,
            started.elapsed().as_secs_f64()
        );
    }

    #[test]
    fn dp_value_matches_clean_objective() {
        check_clean_objective(&MyTKFTransducer::new(&[1.0, 1.1, 0.5]), cherry_phylo());
        check_clean_objective(&MyTKFTransducer::new(&[1.0, 1.1, 0.5]), caterpillar_phylo());
        check_clean_objective(&alifritz(&[1.0, 1.1, 0.5]), cherry_phylo());
        check_clean_objective(&alifritz(&[1.0, 1.1, 0.5]), caterpillar_phylo());
        check_clean_objective(&alifritz_seq_len(&[1.0, 1.1, 0.5]), caterpillar_phylo());
    }

    /// With the re-estimated node at the root of a cherry, every edge of the
    /// tree is incident to it, so the node-local DP objective is the whole-tree
    /// log-likelihood (including any root prior and per-child parent normaliser)
    /// and must equal a clean cost built from the updated alignment.
    fn check_root_equals_clean_logl<T: Transducer>(model: &T, rows: (&[u8], &[u8], &[u8])) {
        let (root_row, a_row, b_row) = rows;
        let tree = tree!("(A:1.0,B:1.0)I;");
        let seqs = Sequences::new_unchecked(vec![
            record!("I", root_row),
            record!("A", a_row),
            record!("B", b_row),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        let mut phylo = PhyloInfo { msa, tree };

        let node = phylo.tree.root;
        let result = reestimate_node(&mut phylo, model, &node).unwrap();
        let cost = TransducerIndelCostBuilder::new(model.clone(), phylo).build();
        assert_relative_eq!(result.logl, cost.logl(), epsilon = 1e-8);
    }

    #[rstest]
    #[case::baseline(b"AAAA", b"A-A-", b"-AA-")]
    #[case::fragmented(b"A-A-A-A-", b"A-A-----", b"A-A-A-A-")]
    #[case::runs(b"-AAAA---AA-", b"-AA-----A--", b"--AA---AA--")]
    #[case::empty_leaf(b"AAAA", b"----", b"-AA-")]
    // Deletion on `A` immediately followed by an insertion on `A` (D -> I),
    // so the eta correction is exercised on that edge.
    #[case::deletion_then_insertion(b"AAAA----", b"AA----AA", b"----AA--")]
    fn dp_value_equals_clean_logl_for_root_of_cherry(
        #[case] root_row: &[u8],
        #[case] a_row: &[u8],
        #[case] b_row: &[u8],
    ) {
        let params = [1.0, 1.1, 0.5];
        let plain = MyTKFTransducer::new(&params);
        let no_priors =
            ComposedTransducer::compose(InsertOnlyMachine, ZeroPrior, ZeroPrior, &params);
        let seq_len =
            ComposedTransducer::compose(InsertOnlyMachine, SeqLenPrior, SeqLenPrior, &params);
        let alifritz_frag = alifritz(&params);
        let alifritz_len = alifritz_seq_len(&params);
        let mixed_frag_root =
            ComposedTransducer::compose(AlifritzMachine, FragmentAwarePrior, SeqLenPrior, &params);
        let mixed_len_root =
            ComposedTransducer::compose(AlifritzMachine, SeqLenPrior, FragmentLengthPrior, &params);

        let rows = (root_row, a_row, b_row);
        check_root_equals_clean_logl(&plain, rows);
        check_root_equals_clean_logl(&no_priors, rows);
        check_root_equals_clean_logl(&seq_len, rows);
        check_root_equals_clean_logl(&alifritz_frag, rows);
        check_root_equals_clean_logl(&alifritz_len, rows);
        check_root_equals_clean_logl(&mixed_frag_root, rows);
        check_root_equals_clean_logl(&mixed_len_root, rows);
    }
}
