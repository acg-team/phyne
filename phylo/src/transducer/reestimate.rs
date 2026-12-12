//! Ancestral-sequence re-estimation under a [`Transducer`].
//!
//! Re-estimation maximises the product of the conditional edge probabilities of
//! every edge incident to a set `S` of nodes, holding all other sequences fixed:
//!
//! ```text
//! sum_{v in S} [ (v == root) * ln P_root(v)
//!                - children(v).len() * ln Z(v) ]
//! + sum_{e incident to S} ln P(child(e) | parent(e), t_e)
//! ```
//!
//! Terms of the full-tree likelihood that do not depend on `S` (edges with no
//! endpoint in `S`, and parent priors of edges whose parent is outside `S`) are
//! constant and dropped. For `|S| = 1` this is the single-node objective; for a
//! parent-child pair it is the joint two-node objective used after an NNI move.
//!
//! The DP is a Viterbi pass over the alignment columns. Its state is the last
//! emitted [`PairState`] of every incident edge (the "carry") plus the persistent
//! contexts of the per-node priors. Only *reachable* states are stored: since a
//! machine has exactly one state per [`PairState`], the new state of an emitting
//! edge is forced by the column's presence mask, so the reachable set stays small
//! and the `4^edges` encoding is never enumerated.
//!
//! Dollo's principle is enforced per column and per candidate presence mask: the
//! set of present nodes in the induced neighbourhood `S ∪ N(S)` must be
//! connected (an empty set is allowed). For `|S| = 1` this reduces to the usual
//! "a gap is forbidden between two adjacent characters"; for a pair it is the
//! connectivity rule used by the TKF92 quartet DP.

use fixedbitset::FixedBitSet;

use crate::alignment::{AncestralAlignment, Mapping};
use crate::phylo_info::PhyloInfo;
use crate::transducer::indel_cost::mapping;
use crate::transducer::{EdgeMachine, PairState, Transducer, TransducerIndelCost};
use crate::tree::{NodeIdx, Tree};
use crate::{bail, Result};

/// Sentinel machine state meaning "this edge has not emitted a column yet".
const NOT_STARTED: u8 = 3;
/// Sentinel pair state for a both-gap column, which emits nothing on the edge.
const NO_PAIR_STATE: u8 = u8::MAX;
/// Number of `PairState` classes: `Match`, `Insert`, `Delete`.
const N_PAIR_STATES: usize = 3;
/// Number of machine states: the three `PairState` classes and [`NOT_STARTED`].
const N_MACHINE_STATES: u64 = 4;
/// Upper bound on the number of jointly re-estimated nodes.
const MAX_SET_NODES: usize = 16;
/// Upper bound on the size of the Dollo neighbourhood `S ∪ N(S)` (bitmask).
const MAX_LOCAL_NODES: usize = 64;

/// Result of re-estimating a single ancestral node.
#[derive(Clone, Debug, PartialEq)]
pub struct ReestimateResult {
    /// Conditional log-likelihood of the node's incident edges under the
    /// re-estimated sequence.
    pub logl: f64,
    /// The new gap/presence mapping of the node.
    pub mapping: Mapping,
}

/// Result of re-estimating a set of ancestral nodes jointly.
#[derive(Clone, Debug, PartialEq)]
pub struct SetReestimateResult {
    /// Conditional log-likelihood of the set's incident edges (and priors) under
    /// the re-estimated sequences, i.e. the part of the tree log-likelihood that
    /// depends on the set.
    pub logl: f64,
    /// The new gap/presence mappings, in the same order as the `nodes` argument.
    pub mappings: Vec<(NodeIdx, Mapping)>,
}

/// Flat machine weights for the hot DP loop, avoiding repeated index arithmetic
/// and bounds checks on the machine's vectors.
#[derive(Clone, Copy)]
struct MachineWeights {
    ln_start: [f64; N_PAIR_STATES],
    /// `ln_trans[previous][next]`.
    ln_trans: [[f64; N_PAIR_STATES]; N_PAIR_STATES],
    ln_end: [f64; N_PAIR_STATES],
    ln_start_to_end: f64,
}

impl MachineWeights {
    fn from_machine(machine: &EdgeMachine) -> Self {
        debug_assert_eq!(
            machine.n_states(),
            N_PAIR_STATES,
            "the re-estimation DP assumes one machine state per pair class"
        );
        let mut ln_start = [0.0; N_PAIR_STATES];
        let mut ln_trans = [[0.0; N_PAIR_STATES]; N_PAIR_STATES];
        let mut ln_end = [0.0; N_PAIR_STATES];
        for next in 0..N_PAIR_STATES {
            ln_start[next] = machine.ln_start(next);
            ln_end[next] = machine.ln_end(next);
        }
        for (previous, row) in ln_trans.iter_mut().enumerate() {
            for (next, weight) in row.iter_mut().enumerate() {
                *weight = machine.ln_trans(previous, next);
            }
        }
        Self {
            ln_start,
            ln_trans,
            ln_end,
            ln_start_to_end: machine.ln_start_to_end(),
        }
    }
}

/// Per-node prior wiring and cached per-character weights.
struct NodePriorState {
    /// Multiplier of the root prior (1 at the root, 0 otherwise).
    root_scale: f64,
    /// Multiplier of the edge parent prior (`-children(v).len()`).
    parent_scale: f64,
    /// Persistent context bits of the root prior (0 for non-root nodes).
    root_bits: usize,
    /// Persistent context bits of the parent prior.
    parent_bits: usize,
    /// `root_increment[context]`: weight of a character in that context.
    root_increment: Vec<f64>,
    /// Same for the parent prior.
    parent_increment: Vec<f64>,
    /// Contribution of a character when the root context is static.
    root_static: f64,
    /// Contribution of a character when the parent context is static.
    parent_static: f64,
}

/// Everything about the local neighbourhood of the re-estimated set that is
/// constant across alignment columns.
struct NodeSetContext {
    /// Edge machine weights (same order as the precomputed pair states).
    machines: Vec<MachineWeights>,
    priors: Vec<NodePriorState>,
    /// Constant part of the objective (empty-sequence prior contributions).
    potential_base: f64,
    /// Feasible masks of all blocks, flattened. Block `b` owns
    /// `masks[mask_starts[b]..mask_starts[b + 1]]`.
    masks: Vec<u32>,
    /// `pair_states[index * n_edges + edge]` for `masks[index]`;
    /// [`NO_PAIR_STATE`] marks an edge that emits nothing in that block.
    pair_states: Vec<u8>,
    /// Mask-only prior contribution for `masks[index]`.
    mask_prior_add: Vec<f64>,
    /// Start index of every block in `masks`, plus the total length.
    mask_starts: Vec<usize>,
    /// Start column of every block, plus the number of columns as a final entry.
    /// A block is a maximal run of columns in which the fixed neighbours (and
    /// hence, for a fixed mask, every edge) have a constant presence pattern.
    block_starts: Vec<usize>,
    /// Whether any prior has persistent context bits. When false the whole prior
    /// contribution only depends on the mask.
    has_dynamic_contexts: bool,
    n_edges: usize,
    n_columns: usize,
    n_blocks: usize,
}

/// Per-context weight of a character, from the model's increment wrapper.
fn prior_increments(context_bits: usize, increment: impl Fn(usize) -> f64) -> Vec<f64> {
    (0..1 << context_bits).map(increment).collect()
}

/// Whether the present nodes of the local neighbourhood form a single connected
/// component (an empty present set is connected).
///
/// `adjacency[i]` is the bitmask of the neighbours of local node `i`.
fn present_is_connected(present: u64, adjacency: &[u64]) -> bool {
    let mut visited = present & present.wrapping_neg();
    let mut frontier = visited;
    while frontier != 0 {
        let mut neighbours = 0u64;
        let mut bits = frontier;
        while bits != 0 {
            let index = bits.trailing_zeros() as usize;
            neighbours |= adjacency[index];
            bits &= bits - 1;
        }
        frontier = neighbours & present & !visited;
        visited |= frontier;
    }
    visited & present == present
}

/// Dollo feasibility of a column's presence pattern.
///
/// The present nodes of the local neighbourhood `S ∪ N(S)` must form a single
/// connected component. For a connected set of two or more nodes
/// (`require_fixed_anchor`) a present re-estimated node additionally needs a
/// present fixed neighbour, which is the TKF92 quartet rule: no insertion may be
/// introduced inside the re-estimated nodes independently of the fixed part.
/// Together this forbids two insertions in one column and a deletion followed by
/// a reinsertion inside `S`. For `|S| = 1` the stricter anchor is not applied,
/// which keeps the established single-node behaviour.
fn mask_is_feasible(
    present: u64,
    adjacency: &[u64],
    variable_mask: u64,
    require_fixed_anchor: bool,
) -> bool {
    if present == 0 {
        return true;
    }
    if !present_is_connected(present, adjacency) {
        return false;
    }
    !require_fixed_anchor || present & variable_mask == 0 || present & !variable_mask != 0
}

/// Number of insertions (gains) inside `S` for a presence pattern: an edge is
/// an insertion when the parent is absent and the child is present; a present
/// root also counts as an insertion because it has no parent.
fn local_insertions(
    present: u64,
    local_edges: &[(usize, usize)],
    root_local: Option<usize>,
) -> usize {
    let mut insertions = 0;
    if let Some(root) = root_local {
        if present & (1u64 << root) != 0 {
            insertions += 1;
        }
    }
    for &(parent, child) in local_edges {
        let parent_has_char = present & (1u64 << parent) != 0;
        let child_has_char = present & (1u64 << child) != 0;
        if !parent_has_char && child_has_char {
            insertions += 1;
        }
    }
    insertions
}

/// Whether the nodes induce a connected subgraph of the tree (a path or a
/// connected subtree). The Dollo rule works on the connected neighbourhood
/// `S ∪ N(S)`, so only connected sets are supported for joint re-estimation.
fn nodes_form_connected_set(tree: &Tree, nodes: &[NodeIdx]) -> bool {
    let mut reached = vec![false; nodes.len()];
    reached[0] = true;
    let mut n_reached = 1;
    while n_reached < nodes.len() {
        let mut progressed = false;
        for i in 0..nodes.len() {
            if !reached[i] {
                continue;
            }
            for j in 0..nodes.len() {
                if reached[j] {
                    continue;
                }
                if tree.parent(&nodes[i]) == Some(nodes[j])
                    || tree.parent(&nodes[j]) == Some(nodes[i])
                {
                    reached[j] = true;
                    n_reached += 1;
                    progressed = true;
                }
            }
        }
        if !progressed {
            return false;
        }
    }
    true
}

/// Candidate presence masks of `S`.
///
/// For a connected path, Dollo keeps the present nodes contiguous, so only the
/// empty mask and the `O(k^2)` intervals of the path are candidates. For a
/// branching connected set, disconnected sets or a single node, all `2^k` masks
/// are candidates (the number of nodes is capped, so this stays small).
fn candidate_masks(tree: &Tree, nodes: &[NodeIdx], connected: bool) -> Vec<u32> {
    let k = nodes.len();
    let all_masks = || (0..(1u32 << k)).collect::<Vec<_>>();
    if !connected || k < 3 {
        return all_masks();
    }
    let mut adjacency = vec![Vec::new(); k];
    for i in 0..k {
        for j in (i + 1)..k {
            if tree.parent(&nodes[i]) == Some(nodes[j]) || tree.parent(&nodes[j]) == Some(nodes[i])
            {
                adjacency[i].push(j);
                adjacency[j].push(i);
            }
        }
    }
    if adjacency.iter().any(|neighbours| neighbours.len() > 2) {
        return all_masks();
    }
    // Walk the simple path from an endpoint.
    let start = (0..k)
        .find(|&index| adjacency[index].len() <= 1)
        .unwrap_or(0);
    let mut order = Vec::with_capacity(k);
    let mut previous = usize::MAX;
    let mut current = start;
    while order.len() < k {
        order.push(current);
        let next = adjacency[current]
            .iter()
            .copied()
            .find(|&neighbour| neighbour != previous);
        match next {
            Some(neighbour) => {
                previous = current;
                current = neighbour;
            }
            None => break,
        }
    }
    if order.len() != k {
        return all_masks();
    }
    let mut masks = Vec::with_capacity(k * (k + 1) / 2 + 1);
    masks.push(0);
    for start in 0..k {
        let mut mask = 0u32;
        for &position in &order[start..] {
            mask |= 1u32 << position;
            masks.push(mask);
        }
    }
    masks
}

impl NodeSetContext {
    fn new<T: Transducer, AA: AncestralAlignment>(
        phylo: &PhyloInfo<AA>,
        model: &T,
        nodes: &[NodeIdx],
        machines: &[(NodeIdx, EdgeMachine)],
    ) -> Result<Self> {
        if nodes.is_empty() {
            bail!(AncestralAlignment, "no nodes to re-estimate");
        }
        if nodes.len() > MAX_SET_NODES {
            bail!(
                AncestralAlignment,
                "joint re-estimation supports at most {MAX_SET_NODES} nodes"
            );
        }
        for (index, node) in nodes.iter().enumerate() {
            if matches!(node, NodeIdx::Leaf(_)) {
                bail!(AncestralAlignment, "cannot re-estimate a leaf node: {node}");
            }
            if nodes[..index].contains(node) {
                bail!(
                    AncestralAlignment,
                    "node {node} appears twice in the re-estimation set"
                );
            }
        }

        let tree = &phylo.tree;
        let n_columns = phylo.msa.len();
        let connected = nodes.len() == 1 || nodes_form_connected_set(tree, nodes);

        // Every edge incident to `S`, identified (and cached) by its child.
        let mut edge_children: Vec<NodeIdx> = Vec::new();
        for node in nodes {
            if node != &tree.root && !edge_children.contains(node) {
                edge_children.push(*node);
            }
            for child in tree.children(node) {
                if !edge_children.contains(child) {
                    edge_children.push(*child);
                }
            }
        }

        // Local neighbourhood `S ∪ N(S)` for the Dollo connectivity check.
        let mut local_nodes: Vec<NodeIdx> = nodes.to_vec();
        let mut fixed_mappings: Vec<(NodeIdx, &Mapping)> = Vec::new();
        let mut endpoints: Vec<(NodeIdx, NodeIdx)> = Vec::with_capacity(edge_children.len());
        for child in &edge_children {
            let parent = tree
                .parent(child)
                .expect("only the root has no parent and the root is not an edge child");
            endpoints.push((parent, *child));
        }
        for (parent, child) in &endpoints {
            for node in [*parent, *child] {
                if !local_nodes.contains(&node) {
                    local_nodes.push(node);
                    if !nodes.contains(&node) {
                        fixed_mappings.push((node, mapping(phylo, &node)));
                    }
                }
            }
        }
        if local_nodes.len() > MAX_LOCAL_NODES {
            bail!(
                AncestralAlignment,
                "the Dollo neighbourhood of {nodes:?} has {} nodes, more than the supported \
                 {MAX_LOCAL_NODES}",
                local_nodes.len()
            );
        }

        let machine_for = |child: &NodeIdx| -> EdgeMachine {
            machines
                .iter()
                .find(|(key, _)| key == child)
                .map(|(_, machine)| machine.clone())
                .unwrap_or_else(|| model.edge_machine(tree.node(child).blen))
        };
        let edge_machines: Vec<MachineWeights> = edge_children
            .iter()
            .map(|child| MachineWeights::from_machine(&machine_for(child)))
            .collect();

        let n_edges = edge_machines.len();
        // For a pair, use the TKF92 quartet rule: the present set must be
        // connected and, if either re-estimated node is present, at least one
        // fixed neighbour must be present as well (no isolated gain inside the
        // re-estimated nodes). For a single node the established rule is just
        // connectivity.
        let require_fixed_anchor = nodes.len() > 1;
        let local_index = |node: &NodeIdx| -> usize {
            local_nodes
                .iter()
                .position(|candidate| candidate == node)
                .expect("every endpoint is a local node")
        };
        let local_edges: Vec<(usize, usize)> = endpoints
            .iter()
            .map(|(parent, child)| (local_index(parent), local_index(child)))
            .collect();
        // `local_nodes` starts with the re-estimated nodes, so mask bit `j` is
        // also local bit `j`; only the fixed part of the presence mask differs
        // between columns.
        let mut adjacency = vec![0u64; local_nodes.len()];
        for &(parent, child) in &local_edges {
            adjacency[parent] |= 1u64 << child;
            adjacency[child] |= 1u64 << parent;
        }
        let mut fixed_present = vec![0u64; n_columns];
        for column in 0..n_columns {
            let mut present = 0u64;
            for (local, node) in local_nodes.iter().enumerate() {
                if nodes.contains(node) {
                    continue;
                }
                let mapping = fixed_mappings
                    .iter()
                    .find(|(candidate, _)| candidate == node)
                    .map(|(_, mapping)| *mapping)
                    .expect("every fixed local node has a mapping");
                if mapping[column].is_some() {
                    present |= 1u64 << local;
                }
            }
            fixed_present[column] = present;
        }

        // A block boundary occurs where any fixed neighbour gains or loses a
        // character. Within a block every fixed presence bit is constant, so for
        // a fixed mask the pair state of every edge is constant too. The DP can
        // therefore apply one block transition of length `len` instead of `len`
        // identical column transitions. For a disconnected set the Dollo rule is
        // global, so blocks also need every other sequence to be constant (the
        // number of insertions in the fixed rest is then constant per block).
        let global_dollo = !connected;
        let mut block_starts: Vec<usize> = Vec::new();
        if n_columns > 0 {
            if global_dollo {
                let mut is_boundary = vec![false; n_columns + 1];
                is_boundary[0] = true;
                is_boundary[n_columns] = true;
                for map in phylo
                    .msa
                    .ancestral_maps()
                    .values()
                    .chain(phylo.msa.leaf_maps().values())
                {
                    let mut previous = map[0].is_some();
                    for column in 1..n_columns {
                        let current = map[column].is_some();
                        if current != previous {
                            is_boundary[column] = true;
                        }
                        previous = current;
                    }
                }
                block_starts = (0..=n_columns)
                    .filter(|&column| is_boundary[column])
                    .collect();
            } else {
                block_starts.push(0);
                for column in 1..n_columns {
                    if fixed_present[column] != fixed_present[column - 1] {
                        block_starts.push(column);
                    }
                }
                block_starts.push(n_columns);
            }
        }
        let n_blocks = block_starts.len().saturating_sub(1);
        let block_fixed: Vec<u64> = (0..n_blocks)
            .map(|block| fixed_present[block_starts[block]])
            .collect();

        // Insertions already present in the fixed rest (edges with no endpoint
        // in `S`, plus a fixed root) for every block. Only used by the global
        // Dollo rule for disconnected sets.
        let rest_insertions: Vec<usize> = if global_dollo {
            (0..n_blocks)
                .map(|block| {
                    let column = block_starts[block];
                    let mut insertions = 0;
                    for node in tree.postorder() {
                        let node_is_variable = nodes.contains(node);
                        if node == &tree.root {
                            if !node_is_variable && mapping(phylo, node)[column].is_some() {
                                insertions += 1;
                            }
                            continue;
                        }
                        let parent = tree.parent(node).expect("non-root node has a parent");
                        if node_is_variable || nodes.contains(&parent) {
                            continue;
                        }
                        if mapping(phylo, &parent)[column].is_none()
                            && mapping(phylo, node)[column].is_some()
                        {
                            insertions += 1;
                        }
                    }
                    insertions
                })
                .collect()
        } else {
            Vec::new()
        };
        let root_local = nodes.iter().position(|node| node == &tree.root);

        let mut priors = Vec::with_capacity(nodes.len());
        let mut potential_base = 0.0;
        for node in nodes {
            let is_root = node == &tree.root;
            let root_scale = if is_root { 1.0 } else { 0.0 };
            let parent_scale = -(tree.children(node).len() as f64);
            let root_bits = if is_root {
                model.root_context_bits()
            } else {
                0
            };
            let parent_bits = model.parent_context_bits();
            if is_root {
                potential_base += model.root_base();
            }
            potential_base += parent_scale * model.parent_base();
            priors.push(NodePriorState {
                root_scale,
                parent_scale,
                root_bits,
                parent_bits,
                root_increment: prior_increments(root_bits, |context| {
                    model.root_increment(context)
                }),
                parent_increment: prior_increments(parent_bits, |context| {
                    model.parent_increment(context)
                }),
                root_static: if root_bits == 0 {
                    root_scale * model.root_increment(0)
                } else {
                    0.0
                },
                parent_static: if parent_bits == 0 {
                    parent_scale * model.parent_increment(0)
                } else {
                    0.0
                },
            });
        }

        // The encoded DP state is a `u64`: two bits per incident edge plus the
        // prior context bits of every re-estimated node must fit.
        let state_bits = 2 * n_edges
            + priors
                .iter()
                .map(|prior| prior.root_bits + prior.parent_bits)
                .sum::<usize>();
        if state_bits > 63 {
            bail!(
                AncestralAlignment,
                "the re-estimation state space of {nodes:?} needs {state_bits} bits, more than \
                 the supported 63"
            );
        }
        let has_dynamic_contexts = priors
            .iter()
            .any(|prior| prior.root_bits > 0 || prior.parent_bits > 0);

        // Only generate Dollo-valid masks: for a path they are the contiguous
        // intervals of the path, which avoids enumerating all `2^k` masks. The
        // feasible entries of all blocks are flattened into `masks`; storing the
        // pair states and the mask-only prior contribution alongside them avoids
        // any `2^k` table.
        let candidates = candidate_masks(tree, nodes, connected);
        let variable_mask = (1u64 << nodes.len()) - 1;
        let mut masks: Vec<u32> = Vec::new();
        let mut pair_states: Vec<u8> = Vec::new();
        let mut mask_prior_add: Vec<f64> = Vec::new();
        let mut mask_starts: Vec<usize> = Vec::with_capacity(n_blocks + 1);
        for (block, &fixed) in block_fixed.iter().enumerate() {
            mask_starts.push(masks.len());
            for &mask in &candidates {
                let present = fixed | mask as u64;
                let is_feasible = if global_dollo {
                    let rest = rest_insertions[block];
                    if rest > 1 {
                        bail!(
                            AncestralAlignment,
                            "the fixed part already has {rest} insertions in a column; \
                             cannot satisfy Dollo"
                        );
                    }
                    rest + local_insertions(present, &local_edges, root_local) == 1
                } else {
                    mask_is_feasible(present, &adjacency, variable_mask, require_fixed_anchor)
                };
                if !is_feasible {
                    continue;
                }
                masks.push(mask);
                let mut static_add = 0.0;
                for (index, prior) in priors.iter().enumerate() {
                    if mask & (1 << index) != 0 {
                        static_add += prior.root_static + prior.parent_static;
                    }
                }
                mask_prior_add.push(static_add);
                for (parent, child) in &local_edges {
                    let parent_has_char = present & (1u64 << parent) != 0;
                    let child_has_char = present & (1u64 << child) != 0;
                    pair_states.push(
                        match PairState::from_presence(parent_has_char, child_has_char) {
                            Some(state) => state as u8,
                            None => NO_PAIR_STATE,
                        },
                    );
                }
            }
        }
        mask_starts.push(masks.len());

        Ok(Self {
            machines: edge_machines,
            priors,
            potential_base,
            masks,
            pair_states,
            mask_prior_add,
            mask_starts,
            block_starts,
            has_dynamic_contexts,
            n_edges,
            n_columns,
            n_blocks,
        })
    }
}

/// Encodes the carry vector and the per-node prior contexts into a DP state.
fn encode_state(carry: &[u8], contexts: &[(u16, u16)], priors: &[NodePriorState]) -> u64 {
    let mut state = 0u64;
    for &machine_state in carry {
        state = (state << 2) | machine_state as u64;
    }
    for (index, prior) in priors.iter().enumerate() {
        let (root_context, parent_context) = contexts[index];
        state = (state << prior.root_bits) | root_context as u64;
        state = (state << prior.parent_bits) | parent_context as u64;
    }
    state
}

/// Inverse of [`encode_state`], filling reusable buffers.
fn decode_state(
    mut state: u64,
    carry: &mut [u8],
    contexts: &mut [(u16, u16)],
    priors: &[NodePriorState],
) {
    for index in (0..priors.len()).rev() {
        let prior = &priors[index];
        let parent_mask = (1u64 << prior.parent_bits) - 1;
        contexts[index].1 = (state & parent_mask) as u16;
        state >>= prior.parent_bits;
        let root_mask = (1u64 << prior.root_bits) - 1;
        contexts[index].0 = (state & root_mask) as u16;
        state >>= prior.root_bits;
    }
    for slot in carry.iter_mut().rev() {
        *slot = (state & (N_MACHINE_STATES - 1)) as u8;
        state >>= 2;
    }
}

/// Largest state space for which the DP uses a dense score table instead of a
/// linear search over reachable states.
const DENSE_STATE_LIMIT: usize = 1 << 15;

/// Number of encodable states, or [`usize::MAX`] on overflow.
fn state_space_len(context: &NodeSetContext) -> usize {
    let mut len = 1usize;
    for _ in 0..context.n_edges {
        let Some(next) = len.checked_mul(N_MACHINE_STATES as usize) else {
            return usize::MAX;
        };
        len = next;
    }
    for prior in &context.priors {
        for bits in [prior.root_bits, prior.parent_bits] {
            let Some(next) = len.checked_mul(1usize << bits) else {
                return usize::MAX;
            };
            len = next;
        }
    }
    len
}

/// One reachable DP state of a column.
#[derive(Clone, Copy)]
struct Reachable {
    state: u64,
    score: f64,
    previous: u64,
    mask: u32,
}

/// Applies the context transition `len` times and returns the final context.
fn repeat_context(next: impl Fn(usize) -> usize, mut context: usize, len: usize) -> usize {
    for _ in 0..len {
        let next_context = next(context);
        if next_context == context {
            return context;
        }
        context = next_context;
    }
    context
}

/// Sum of `increment[context]` over `len` repetitions of `next`, plus the final
/// context.
fn repeat_prior_contribution(
    increment: &[f64],
    next: impl Fn(usize) -> usize,
    mut context: usize,
    len: usize,
) -> (f64, usize) {
    let mut total = 0.0;
    let mut steps = 0;
    while steps < len {
        total += increment[context];
        steps += 1;
        let next_context = next(context);
        if next_context == context {
            total += (len - steps) as f64 * increment[context];
            break;
        }
        context = next_context;
    }
    (total, context)
}

/// Runs the Viterbi DP over all columns, returning the best score and the chosen
/// presence mask of every column.
fn viterbi<T: Transducer>(context: &NodeSetContext, model: &T) -> Option<(f64, Vec<u32>)> {
    let n_edges = context.n_edges;
    let n_blocks = context.n_blocks;
    let mut carry = vec![NOT_STARTED; n_edges];
    let mut new_carry = vec![NOT_STARTED; n_edges];
    let mut contexts = vec![(0u16, 0u16); context.priors.len()];
    let mut next_contexts = contexts.clone();

    let initial = encode_state(&carry, &contexts, &context.priors);
    let mut previous = vec![Reachable {
        state: initial,
        score: 0.0,
        previous: initial,
        mask: 0,
    }];
    let mut next: Vec<Reachable> = Vec::new();
    let mut back: Vec<(u64, u64, u32)> = Vec::new();
    let mut back_starts: Vec<usize> = Vec::with_capacity(n_blocks + 1);

    // Small state spaces use a dense score table (O(1) instead of a linear scan
    // over reachable states); large ones fall back to the sparse representation.
    let space_len = state_space_len(context);
    let dense = space_len <= DENSE_STATE_LIMIT;
    let mut dense_score: Vec<f64> = if dense {
        vec![f64::NEG_INFINITY; space_len]
    } else {
        Vec::new()
    };
    let mut dense_from: Vec<(u64, u32)> = if dense {
        vec![(0, 0); dense_score.len()]
    } else {
        Vec::new()
    };
    let mut touched: Vec<u64> = Vec::new();

    for block in 0..n_blocks {
        back_starts.push(back.len());
        if dense {
            touched.clear();
        } else {
            next.clear();
        }
        let len = context.block_starts[block + 1] - context.block_starts[block];
        let len_score = len as f64;
        let mask_start = context.mask_starts[block];
        let mask_end = context.mask_starts[block + 1];
        for entry in &previous {
            decode_state(entry.state, &mut carry, &mut contexts, &context.priors);
            for index in mask_start..mask_end {
                let mask = context.masks[index] as usize;
                let base = index * n_edges;
                new_carry.copy_from_slice(&carry);
                let mut score = 0.0;
                let mut feasible_path = true;
                for edge_index in 0..n_edges {
                    let pair_state = context.pair_states[base + edge_index];
                    if pair_state == NO_PAIR_STATE {
                        continue;
                    }
                    let machine = &context.machines[edge_index];
                    let diagonal = machine.ln_trans[pair_state as usize][pair_state as usize];
                    // The pair state is constant over the block, so after the
                    // first column every further column uses the diagonal
                    // transition of the emitted state.
                    let repeat = if len > 1 {
                        (len - 1) as f64 * diagonal
                    } else {
                        0.0
                    };
                    let weight = if carry[edge_index] == NOT_STARTED {
                        machine.ln_start[pair_state as usize] + repeat
                    } else if carry[edge_index] == pair_state {
                        len_score * diagonal
                    } else {
                        machine.ln_trans[carry[edge_index] as usize][pair_state as usize] + repeat
                    };
                    if weight == f64::NEG_INFINITY {
                        feasible_path = false;
                        break;
                    }
                    score += weight;
                    new_carry[edge_index] = pair_state;
                }
                if !feasible_path {
                    continue;
                }

                score += len_score * context.mask_prior_add[index];
                if context.has_dynamic_contexts {
                    next_contexts.copy_from_slice(&contexts);
                    for (index, prior) in context.priors.iter().enumerate() {
                        let has_char = mask & (1 << index) != 0;
                        if prior.root_bits > 0 {
                            if has_char {
                                let (add, next) = repeat_prior_contribution(
                                    &prior.root_increment,
                                    |context| model.root_next_context(context, true),
                                    contexts[index].0 as usize,
                                    len,
                                );
                                score += prior.root_scale * add;
                                next_contexts[index].0 = next as u16;
                            } else {
                                next_contexts[index].0 = repeat_context(
                                    |context| model.root_next_context(context, false),
                                    contexts[index].0 as usize,
                                    len,
                                ) as u16;
                            }
                        }
                        if prior.parent_bits > 0 {
                            if has_char {
                                let (add, next) = repeat_prior_contribution(
                                    &prior.parent_increment,
                                    |context| model.parent_next_context(context, true),
                                    contexts[index].1 as usize,
                                    len,
                                );
                                score += prior.parent_scale * add;
                                next_contexts[index].1 = next as u16;
                            } else {
                                next_contexts[index].1 = repeat_context(
                                    |context| model.parent_next_context(context, false),
                                    contexts[index].1 as usize,
                                    len,
                                ) as u16;
                            }
                        }
                    }
                }

                let state = encode_state(&new_carry, &next_contexts, &context.priors);
                let total = entry.score + score;
                if dense {
                    let index = state as usize;
                    if total > dense_score[index] {
                        if dense_score[index] == f64::NEG_INFINITY {
                            touched.push(state);
                        }
                        dense_score[index] = total;
                        dense_from[index] = (entry.state, mask as u32);
                    }
                } else if let Some(reachable) =
                    next.iter_mut().find(|reachable| reachable.state == state)
                {
                    if total > reachable.score {
                        reachable.score = total;
                        reachable.previous = entry.state;
                        reachable.mask = mask as u32;
                    }
                } else {
                    next.push(Reachable {
                        state,
                        score: total,
                        previous: entry.state,
                        mask: mask as u32,
                    });
                }
            }
        }

        if dense {
            previous.clear();
            for &state in &touched {
                let index = state as usize;
                let (from, mask) = dense_from[index];
                previous.push(Reachable {
                    state,
                    score: dense_score[index],
                    previous: from,
                    mask,
                });
                dense_score[index] = f64::NEG_INFINITY;
            }
        } else {
            std::mem::swap(&mut previous, &mut next);
        }
        back.extend(
            previous
                .iter()
                .map(|reachable| (reachable.state, reachable.previous, reachable.mask)),
        );
    }
    back_starts.push(back.len());

    let mut best_score = f64::NEG_INFINITY;
    let mut best_state = u64::MAX;
    for entry in &previous {
        decode_state(entry.state, &mut carry, &mut contexts, &context.priors);
        let mut total = entry.score + context.potential_base;
        for (edge_index, machine) in context.machines.iter().enumerate() {
            let machine_state = carry[edge_index];
            total += if machine_state == NOT_STARTED {
                machine.ln_start_to_end
            } else {
                machine.ln_end[machine_state as usize]
            };
        }
        if total > best_score {
            best_score = total;
            best_state = entry.state;
        }
    }
    if best_state == u64::MAX {
        return None;
    }

    let mut block_masks = vec![0u32; n_blocks];
    let mut state = best_state;
    for block in (0..n_blocks).rev() {
        let entries = &back[back_starts[block]..back_starts[block + 1]];
        let entry = entries
            .iter()
            .find(|entry| entry.0 == state)
            .expect("every chosen state has a backpointer");
        state = entry.1;
        block_masks[block] = entry.2;
    }
    let mut masks = vec![0u32; context.n_columns];
    for (block, &mask) in block_masks.iter().enumerate() {
        let start = context.block_starts[block];
        let end = context.block_starts[block + 1];
        masks[start..end].fill(mask);
    }
    Some((best_score, masks))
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
    let result = reestimate_set_with_machines(phylo, model, std::slice::from_ref(node), &[])?;
    let (_, mapping) = result
        .mappings
        .into_iter()
        .next()
        .expect("re-estimating one node yields one mapping");
    Ok(ReestimateResult {
        logl: result.logl,
        mapping,
    })
}

/// Re-estimates the pair `v1`, `v2` jointly and updates the MSA in place,
/// building the incident edge machines from the model.
///
/// Only used by the tests; the cost re-estimation path reuses its machine cache.
#[cfg(test)]
pub(crate) fn reestimate_pair<T: Transducer, AA: AncestralAlignment>(
    phylo: &mut PhyloInfo<AA>,
    model: &T,
    v1: &NodeIdx,
    v2: &NodeIdx,
) -> Result<SetReestimateResult> {
    reestimate_set_with_machines(phylo, model, &[*v1, *v2], &[])
}

/// Re-estimates nodes of a [`TransducerIndelCost`], borrowing it so the cost's
/// edge-machine cache can be reused (analogous to the TKF92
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
        let result = self.reestimate_nodes(std::slice::from_ref(node))?;
        let (_, mapping) = result
            .mappings
            .into_iter()
            .next()
            .expect("re-estimating one node yields one mapping");
        Ok(ReestimateResult {
            logl: result.logl,
            mapping,
        })
    }

    /// Re-estimates the ancestral sequences of `nodes` jointly, holding every
    /// other sequence fixed, and updates the MSA in place.
    ///
    /// The returned objective is the part of the tree log-likelihood that depends
    /// on `nodes`. Re-estimation only invalidates the edge scores incident to the
    /// set, so cached machines and untouched edge scores are reused.
    pub fn reestimate_nodes(&mut self, nodes: &[NodeIdx]) -> Result<SetReestimateResult> {
        let machines = {
            let mut info = self.cost.info.borrow_mut();
            info.machines_for_set(&self.cost.phylo, &self.cost.model, nodes)
        };
        let result =
            reestimate_set_with_machines(&mut self.cost.phylo, &self.cost.model, nodes, &machines)?;
        let mut info = self.cost.info.borrow_mut();
        for node in nodes {
            let children = self.cost.phylo.tree.children(node);
            info.invalidate_incident(node, children);
        }
        Ok(result)
    }

    /// Re-estimates the adjacent nodes `v1` and `v2` jointly.
    ///
    /// This is the local move used after an NNI: the two sequences whose
    /// neighbourhood changed are re-optimised together, which is never worse than
    /// re-estimating them one after the other.
    pub fn reestimate_pair(&mut self, v1: &NodeIdx, v2: &NodeIdx) -> Result<SetReestimateResult> {
        self.reestimate_nodes(&[*v1, *v2])
    }
}

/// Re-estimation core: like [`reestimate_node`], but for a set of nodes and
/// reusing the given `(node, machine)` pairs. A key is the child of the edge it
/// describes, because that edge uses the child's branch length.
fn reestimate_set_with_machines<T: Transducer, AA: AncestralAlignment>(
    phylo: &mut PhyloInfo<AA>,
    model: &T,
    nodes: &[NodeIdx],
    machines: &[(NodeIdx, EdgeMachine)],
) -> Result<SetReestimateResult> {
    let context = NodeSetContext::new(phylo, model, nodes, machines)?;
    let Some((logl, masks)) = viterbi(&context, model) else {
        bail!(
            AncestralAlignment,
            "no valid re-estimation path for nodes {nodes:?}"
        );
    };
    let n_columns = phylo.msa.len();
    let mut mappings = Vec::with_capacity(nodes.len());
    for (index, node) in nodes.iter().enumerate() {
        let mut has_char = FixedBitSet::with_capacity(n_columns);
        for (column, &mask) in masks.iter().enumerate() {
            if mask & (1 << index) != 0 {
                has_char.insert(column);
            }
        }
        let new_mapping = mapping_from_presence(&has_char);
        phylo.msa.update_ancestral_map(node, new_mapping.clone())?;
        mappings.push((*node, new_mapping));
    }
    Ok(SetReestimateResult { logl, mappings })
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
        MyTKFTransducer, SeqLenPrior, Tkf92Alifritz, Tkf92Params, ZeroPrior,
    };
    use crate::transducer::{
        ln_path_score, Accum, ComposedTransducer, PairState, Transducer, TransducerIndelCostBuilder,
    };
    use crate::{record_wo_desc as record, tree};

    /// Alifritz machine with the fragment-aware priors.
    fn alifritz() -> Tkf92Alifritz<FragmentAwarePrior, FragmentLengthPrior> {
        Default::default()
    }

    /// Alifritz machine with the marginal sequence-length priors.
    fn alifritz_seq_len() -> Tkf92Alifritz<SeqLenPrior, SeqLenPrior> {
        Default::default()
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
        // The DP maximum must equal the Forward objective the cost computes on
        // the updated alignment (unique state path per edge).
        assert_relative_eq!(
            result.logl,
            clean_objective(&model, &reestimated, &node),
            epsilon = 1e-8
        );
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
        check(MyTKFTransducer::default(), cherry_phylo(), "I");
    }

    #[test]
    fn reestimate_root_matches_brute_force_tkf92() {
        check(MyTKFTransducer::default(), cherry_phylo(), "R");
    }

    #[test]
    fn reestimate_deep_internal_node_matches_brute_force_tkf92() {
        check(MyTKFTransducer::default(), caterpillar_phylo(), "I1");
    }

    #[test]
    fn reestimate_deep_root_child_matches_brute_force_tkf92() {
        check(MyTKFTransducer::default(), caterpillar_phylo(), "I2");
    }

    #[test]
    fn reestimate_internal_node_matches_brute_force_alifritz_fragment_aware() {
        check(alifritz(), cherry_phylo(), "I");
    }

    #[test]
    fn reestimate_internal_node_matches_brute_force_alifritz_seq_len() {
        check(alifritz_seq_len(), cherry_phylo(), "I");
    }

    /// Root prior and parent prior from different families: exercises the
    /// generalised potential (fragment-aware root + length-only parent).
    #[test]
    fn reestimate_internal_node_matches_brute_force_mixed_priors() {
        check(
            Tkf92Alifritz::<FragmentAwarePrior, SeqLenPrior>::default(),
            cherry_phylo(),
            "I",
        );
    }

    #[test]
    fn reestimate_root_matches_brute_force_alifritz() {
        check(alifritz(), cherry_phylo(), "R");
    }

    #[test]
    fn reestimating_a_node_does_not_decrease_the_total_logl_and_is_idempotent() {
        let model = MyTKFTransducer::default();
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
        let model = MyTKFTransducer::default();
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
                    check_node(MyTKFTransducer::default(), phylo.clone(), node),
                    check_node(alifritz(), phylo.clone(), node),
                    check_node(alifritz_seq_len(), phylo.clone(), node),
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
                    check_node(MyTKFTransducer::default(), phylo.clone(), node),
                    check_node(alifritz(), phylo.clone(), node),
                    check_node(alifritz_seq_len(), phylo.clone(), node),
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
        let model = MyTKFTransducer::default();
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
                count_changes(MyTKFTransducer::default(), &datasets),
            ),
            (
                "Alifritz FragmentAware",
                count_changes(alifritz(), &datasets),
            ),
            (
                "Alifritz SeqLen",
                count_changes(alifritz_seq_len(), &datasets),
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
                check_node(MyTKFTransducer::default(), phylo.clone(), node);
                check_node(alifritz(), phylo.clone(), node);
                check_node(alifritz_seq_len(), phylo.clone(), node);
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
        check_clean_objective(&MyTKFTransducer::default(), cherry_phylo());
        check_clean_objective(&MyTKFTransducer::default(), caterpillar_phylo());
        check_clean_objective(&alifritz(), cherry_phylo());
        check_clean_objective(&alifritz(), caterpillar_phylo());
        check_clean_objective(&alifritz_seq_len(), caterpillar_phylo());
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
        let plain = MyTKFTransducer::default();
        let no_priors =
            ComposedTransducer::<InsertOnlyMachine, ZeroPrior, ZeroPrior, Tkf92Params>::default();
        let seq_len =
            ComposedTransducer::<InsertOnlyMachine, SeqLenPrior, SeqLenPrior, Tkf92Params>::default(
            );
        let alifritz_frag = alifritz();
        let alifritz_len = alifritz_seq_len();
        let mixed_frag_root = ComposedTransducer::<
            AlifritzMachine,
            FragmentAwarePrior,
            SeqLenPrior,
            Tkf92Params,
        >::default();
        let mixed_len_root = ComposedTransducer::<
            AlifritzMachine,
            SeqLenPrior,
            FragmentLengthPrior,
            Tkf92Params,
        >::default();

        let rows = (root_row, a_row, b_row);
        check_root_equals_clean_logl(&plain, rows);
        check_root_equals_clean_logl(&no_priors, rows);
        check_root_equals_clean_logl(&seq_len, rows);
        check_root_equals_clean_logl(&alifritz_frag, rows);
        check_root_equals_clean_logl(&alifritz_len, rows);
        check_root_equals_clean_logl(&mixed_frag_root, rows);
        check_root_equals_clean_logl(&mixed_len_root, rows);
    }

    // ---- joint (multi-node) re-estimation ---------------------------------

    /// Edges incident to `nodes`, as `(parent, child)` pairs, deduplicated by
    /// child (the edge key).
    fn set_edges<AA: AncestralAlignment>(
        phylo: &PhyloInfo<AA>,
        nodes: &[NodeIdx],
    ) -> Vec<(NodeIdx, NodeIdx)> {
        let tree = &phylo.tree;
        let mut children: Vec<NodeIdx> = Vec::new();
        for node in nodes {
            if node != &tree.root && !children.contains(node) {
                children.push(*node);
            }
            for child in tree.children(node) {
                if !children.contains(child) {
                    children.push(*child);
                }
            }
        }
        children
            .into_iter()
            .map(|child| (tree.parent(&child).expect("edge child has a parent"), child))
            .collect()
    }

    /// Dollo feasibility of one column for the variable-node mask `mask`.
    fn site_is_feasible<AA: AncestralAlignment>(
        phylo: &PhyloInfo<AA>,
        nodes: &[NodeIdx],
        site: usize,
        mask: u32,
    ) -> bool {
        let edges = set_edges(phylo, nodes);
        let mut local: Vec<NodeIdx> = nodes.to_vec();
        for (parent, child) in &edges {
            for node in [*parent, *child] {
                if !local.contains(&node) {
                    local.push(node);
                }
            }
        }
        let presence = |node: &NodeIdx| -> bool {
            match nodes.iter().position(|candidate| candidate == node) {
                Some(variable) => mask & (1 << variable) != 0,
                None => crate::transducer::indel_cost::mapping(phylo, node)[site].is_some(),
            }
        };
        let connected = nodes.len() == 1 || nodes_form_connected_set(&phylo.tree, nodes);
        if !connected {
            // Disconnected sets (e.g. the two ends of an SPR move) can have two
            // insertions far apart, so the local rule cannot see the conflict.
            // Enforce the global Dollo count instead: exactly one insertion in
            // the whole tree per column.
            let mut rest = 0usize;
            for node in phylo.tree.postorder() {
                let node_is_variable = nodes.contains(node);
                if node == &phylo.tree.root {
                    if !node_is_variable && presence(node) {
                        rest += 1;
                    }
                    continue;
                }
                let parent = phylo.tree.parent(node).expect("non-root has a parent");
                if node_is_variable || nodes.contains(&parent) {
                    continue;
                }
                if !presence(&parent) && presence(node) {
                    rest += 1;
                }
            }
            let mut local_insertions = 0usize;
            if nodes.contains(&phylo.tree.root) && presence(&phylo.tree.root) {
                local_insertions += 1;
            }
            for (parent, child) in &edges {
                if !presence(parent) && presence(child) {
                    local_insertions += 1;
                }
            }
            return rest + local_insertions == 1;
        }
        let local_edges: Vec<(usize, usize)> = edges
            .iter()
            .map(|(parent, child)| {
                (
                    local.iter().position(|n| n == parent).unwrap(),
                    local.iter().position(|n| n == child).unwrap(),
                )
            })
            .collect();
        let mut adjacency = vec![0u64; local.len()];
        for &(parent, child) in &local_edges {
            adjacency[parent] |= 1u64 << child;
            adjacency[child] |= 1u64 << parent;
        }
        let mut present = 0u64;
        for (index, node) in local.iter().enumerate() {
            if presence(node) {
                present |= 1u64 << index;
            }
        }
        mask_is_feasible(
            present,
            &adjacency,
            (1u64 << nodes.len()) - 1,
            nodes.len() > 1,
        )
    }

    /// Generalised Dollo check for a complete assignment of `nodes`.
    fn is_dollo_feasible_set<AA: AncestralAlignment>(
        phylo: &PhyloInfo<AA>,
        nodes: &[NodeIdx],
        assignments: &[FixedBitSet],
    ) -> bool {
        for site in 0..phylo.msa.len() {
            let mut mask = 0u32;
            for (index, bits) in assignments.iter().enumerate() {
                if bits.contains(site) {
                    mask |= 1 << index;
                }
            }
            if !site_is_feasible(phylo, nodes, site, mask) {
                return false;
            }
        }
        true
    }

    /// The set objective of `nodes` for the given assignments, recomputed from
    /// scratch from the public model API and the current MSA.
    fn set_objective<AA: AncestralAlignment>(
        phylo: &PhyloInfo<AA>,
        model: &impl Transducer,
        nodes: &[NodeIdx],
        assignments: &[FixedBitSet],
        accum: Accum,
    ) -> f64 {
        let tree = &phylo.tree;
        let mappings: Vec<Mapping> = assignments.iter().map(mapping_from_presence).collect();
        let mut total = 0.0;
        for (index, node) in nodes.iter().enumerate() {
            if node == &tree.root {
                total += model.root_ln_prior(&mappings[index]);
            }
            total -= tree.children(node).len() as f64 * model.parent_ln_prior(&mappings[index]);
        }
        for (parent, child) in set_edges(phylo, nodes) {
            let parent_mapping = nodes
                .iter()
                .position(|node| node == &parent)
                .map(|index| &mappings[index])
                .unwrap_or_else(|| crate::transducer::indel_cost::mapping(phylo, &parent));
            let child_mapping = nodes
                .iter()
                .position(|node| node == &child)
                .map(|index| &mappings[index])
                .unwrap_or_else(|| crate::transducer::indel_cost::mapping(phylo, &child));
            let columns: Vec<PairState> = parent_mapping
                .iter()
                .zip(child_mapping)
                .filter_map(|(parent, child)| {
                    PairState::from_presence(parent.is_some(), child.is_some())
                })
                .collect();
            total += ln_path_score(&model.edge_machine(tree.node(&child).blen), &columns, accum);
        }
        total
    }

    /// Exhaustively searches all joint Dollo-feasible presence assignments of
    /// `nodes`.
    ///
    /// Like the TKF92 brute force, the search is the product of the per-column
    /// possibilities, not `2^(nodes * columns)`.
    fn brute_force_set<AA: AncestralAlignment>(
        phylo: &PhyloInfo<AA>,
        model: &impl Transducer,
        nodes: &[NodeIdx],
    ) -> (f64, Vec<Mapping>, usize) {
        let n_columns = phylo.msa.len();
        let n_nodes = nodes.len();
        let all_masks = 1u32 << n_nodes;
        let possibilities: Vec<Vec<u32>> = (0..n_columns)
            .map(|site| {
                (0..all_masks)
                    .filter(|&mask| site_is_feasible(phylo, nodes, site, mask))
                    .collect()
            })
            .collect();
        let total: usize = possibilities.iter().map(Vec::len).product();
        assert!(total > 0, "no Dollo-feasible assignment exists");
        if std::env::var("TRANSDUCER_PAIR_DEBUG").is_ok() {
            eprintln!("brute force: nodes={n_nodes} columns={n_columns} possibilities={total}");
        }

        let mut best_logl = f64::NEG_INFINITY;
        let mut best = vec![FixedBitSet::with_capacity(n_columns); n_nodes];
        let mut n_optimal = 0usize;
        for combo in 0..total {
            let mut index = combo;
            let mut assignments = vec![FixedBitSet::with_capacity(n_columns); n_nodes];
            for (site, masks) in possibilities.iter().enumerate() {
                let mask = masks[index % masks.len()];
                index /= masks.len();
                for (node_index, bits) in assignments.iter_mut().enumerate() {
                    if mask & (1 << node_index) != 0 {
                        bits.insert(site);
                    }
                }
            }
            let logl = set_objective(phylo, model, nodes, &assignments, Accum::Viterbi);
            if logl > best_logl + 1e-9 {
                best_logl = logl;
                best = assignments;
                n_optimal = 1;
            } else if (logl - best_logl).abs() <= 1e-9 {
                n_optimal += 1;
            }
        }
        (
            best_logl,
            best.iter().map(mapping_from_presence).collect(),
            n_optimal,
        )
    }

    /// Checks one joint DP-vs-brute-force case for the connected set `ids`.
    fn check_nodes(model: impl Transducer, phylo: PhyloInfo<MASA>, ids: &[&str]) {
        let nodes: Vec<NodeIdx> = ids.iter().map(|id| phylo.tree.by_id(id).idx).collect();
        let (brute_logl, brute_mappings, n_optimal) = brute_force_set(&phylo, &model, &nodes);

        let original: Vec<FixedBitSet> = nodes
            .iter()
            .map(|node| bitset_from_mapping(phylo.msa.ancestral_map(node)))
            .collect();
        let input_feasible = is_dollo_feasible_set(&phylo, &nodes, &original);
        let initial_logl = set_objective(&phylo, &model, &nodes, &original, Accum::Viterbi);

        let mut reestimated = phylo.clone();
        let result = reestimate_set_with_machines(&mut reestimated, &model, &nodes, &[]).unwrap();
        assert_relative_eq!(result.logl, brute_logl, epsilon = 1e-8);

        let result_assignments: Vec<FixedBitSet> = result
            .mappings
            .iter()
            .map(|(_, mapping)| bitset_from_mapping(mapping))
            .collect();
        assert!(
            is_dollo_feasible_set(&reestimated, &nodes, &result_assignments),
            "joint DP assignment violates Dollo"
        );
        // The DP maximum equals the Forward objective of the updated alignment.
        assert_relative_eq!(
            result.logl,
            set_objective(
                &reestimated,
                &model,
                &nodes,
                &result_assignments,
                Accum::Forward
            ),
            epsilon = 1e-8
        );
        for (node, mapping) in &result.mappings {
            assert_eq!(reestimated.msa.ancestral_map(node), mapping);
        }
        assert!(
            !input_feasible || initial_logl <= brute_logl + 1e-8,
            "brute-force optimum {brute_logl} is worse than the feasible initial assignment \
             {initial_logl}"
        );
        if n_optimal == 1 {
            let result_mappings: Vec<Mapping> = result
                .mappings
                .iter()
                .map(|(_, mapping)| mapping.clone())
                .collect();
            assert_eq!(
                result_mappings, brute_mappings,
                "unique joint optimum but DP argmax differs from brute-force argmax"
            );
        }
    }

    fn check_pair(model: impl Transducer, phylo: PhyloInfo<MASA>, v1_id: &str, v2_id: &str) {
        let v1 = phylo.tree.by_id(v1_id).idx;
        let v2 = phylo.tree.by_id(v2_id).idx;
        assert_eq!(phylo.tree.parent(&v2), Some(v1));
        check_nodes(model, phylo, &[v1_id, v2_id]);
    }

    #[test]
    fn reestimate_pair_matches_brute_force_tkf92() {
        check_pair(MyTKFTransducer::default(), caterpillar_phylo(), "I2", "I1");
        check_pair(MyTKFTransducer::default(), cherry_phylo(), "R", "I");
    }

    #[test]
    fn reestimate_pair_matches_brute_force_alifritz() {
        check_pair(alifritz(), caterpillar_phylo(), "I2", "I1");
        check_pair(alifritz_seq_len(), caterpillar_phylo(), "I2", "I1");
        check_pair(
            Tkf92Alifritz::<FragmentAwarePrior, SeqLenPrior>::default(),
            caterpillar_phylo(),
            "I2",
            "I1",
        );
    }

    #[test]
    fn pair_reestimation_does_not_decrease_the_total_logl_and_is_idempotent() {
        let model = MyTKFTransducer::default();
        let mut cost = TransducerIndelCostBuilder::new(model.clone(), caterpillar_phylo()).build();
        let before = cost.logl();
        let v1 = cost.phylo().tree.by_id("I2").idx;
        let v2 = cost.phylo().tree.by_id("I1").idx;

        let first = cost.reestimate_pair(&v1, &v2).unwrap();
        let after = cost.logl();
        assert!(
            after >= before - 1e-9,
            "joint re-estimation decreased the total logl: {before} -> {after}"
        );
        // The cached cost agrees with a fresh cost on the updated alignment.
        let fresh = TransducerIndelCostBuilder::new(model, cost.phylo().clone()).build();
        assert_relative_eq!(after, fresh.logl(), epsilon = 1e-10);

        let second = cost.reestimate_pair(&v1, &v2).unwrap();
        assert_relative_eq!(second.logl, first.logl, epsilon = 1e-9);
        assert_eq!(second.mappings, first.mappings);
    }

    #[test]
    fn joint_pair_reestimation_is_at_least_as_good_as_alternating() {
        let model = MyTKFTransducer::default();
        let base = caterpillar_phylo();
        let v1 = base.tree.by_id("I2").idx;
        let v2 = base.tree.by_id("I1").idx;
        let nodes = [v1, v2];
        let assignments = |phylo: &PhyloInfo<MASA>| -> Vec<FixedBitSet> {
            nodes
                .iter()
                .map(|node| bitset_from_mapping(phylo.msa.ancestral_map(node)))
                .collect()
        };

        let mut alternating = base.clone();
        reestimate_node(&mut alternating, &model, &v2).unwrap();
        reestimate_node(&mut alternating, &model, &v1).unwrap();
        let alternating_logl = set_objective(
            &alternating,
            &model,
            &nodes,
            &assignments(&alternating),
            Accum::Forward,
        );

        let mut joint = base;
        let result = reestimate_pair(&mut joint, &model, &v1, &v2).unwrap();
        assert!(
            result.logl >= alternating_logl - 1e-9,
            "joint optimum {} is worse than alternating {alternating_logl}",
            result.logl
        );
        assert_relative_eq!(
            result.logl,
            set_objective(&joint, &model, &nodes, &assignments(&joint), Accum::Forward),
            epsilon = 1e-8
        );
    }

    /// The caterpillar alignment with every column repeated `repeats` times.
    fn repeated_caterpillar(repeats: usize) -> PhyloInfo<MASA> {
        let tree = tree!("(((A:1.0,B:1.0)I1:1.0,C:1.0)I2:1.0,D:1.0)R;");
        let rows: [(&str, &[u8]); 7] = [
            ("R", b"-AA-"),
            ("I2", b"AAAA"),
            ("I1", b"AAAA"),
            ("A", b"A-A-"),
            ("B", b"-AA-"),
            ("C", b"AA--"),
            ("D", b"-A-A"),
        ];
        let seqs = Sequences::new_unchecked(
            rows.iter()
                .map(|(id, row)| record!(*id, &row.repeat(repeats)))
                .collect(),
        );
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        PhyloInfo { msa, tree }
    }

    fn check_long_pair<T: Transducer>(model: &T, repeats: usize) {
        let phylo = repeated_caterpillar(repeats);
        let v1 = phylo.tree.by_id("I2").idx;
        let v2 = phylo.tree.by_id("I1").idx;
        let nodes = [v1, v2];
        let mut cost = TransducerIndelCostBuilder::new(model.clone(), phylo).build();
        let before = cost.logl();
        let result = cost.reestimate_pair(&v1, &v2).unwrap();
        let after = cost.logl();
        assert!(
            after >= before - 1e-9,
            "joint re-estimation decreased the total logl on {repeats} repeats: \
             {before} -> {after}"
        );
        let fresh = TransducerIndelCostBuilder::new(model.clone(), cost.phylo().clone()).build();
        assert_relative_eq!(after, fresh.logl(), epsilon = 1e-10);
        let assignments: Vec<FixedBitSet> = result
            .mappings
            .iter()
            .map(|(_, mapping)| bitset_from_mapping(mapping))
            .collect();
        assert_relative_eq!(
            result.logl,
            set_objective(cost.phylo(), model, &nodes, &assignments, Accum::Forward),
            epsilon = 1e-8
        );
    }

    #[test]
    fn pair_reestimation_on_longer_alignments() {
        check_long_pair(&MyTKFTransducer::default(), 10);
        check_long_pair(&MyTKFTransducer::default(), 100);
        check_long_pair(&alifritz(), 50);
        check_long_pair(&alifritz_seq_len(), 50);
    }

    /// The fixed neighbours only change presence a few times, so the DP has
    /// multi-column blocks whose repeated transitions and prior increments must
    /// match the column-wise brute force exactly.
    #[test]
    fn reestimate_pair_with_multi_column_blocks_matches_brute_force() {
        let tree = tree!("((A:1.0,B:1.0)I:1.0,C:1.0)R;");
        let seqs = Sequences::new_unchecked(vec![
            record!("R", b"AAA---AA"),
            record!("I", b"AAA---AA"),
            record!("A", b"A-----A-"),
            record!("B", b"-A----A-"),
            record!("C", b"A-------"),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        let phylo = PhyloInfo { msa, tree };
        check_pair(MyTKFTransducer::default(), phylo.clone(), "R", "I");
        check_pair(alifritz(), phylo.clone(), "R", "I");
        check_pair(alifritz_seq_len(), phylo, "R", "I");
    }

    /// The pair anchor rule must reproduce the TKF92 `DOLLO_ASSIGNMENTS` table
    /// exactly on the binary quartet (`v1, v2` with neighbours `t1..t4`).
    #[test]
    fn pair_dollo_rule_matches_the_tkf92_quartet_table() {
        let mut adjacency = vec![0u64; 6];
        for &(a, b) in &[(2usize, 0usize), (0, 1), (0, 3), (1, 4), (1, 5)] {
            adjacency[a] |= 1u64 << b;
            adjacency[b] |= 1u64 << a;
        }
        #[rustfmt::skip]
        let table: [&[(bool, bool)]; 16] = [
            &[(false, false)],
            &[(true, true), (false, true), (false, false)],
            &[(true, true), (false, true), (false, false)],
            &[(true, true), (false, true)],
            &[(true, true), (true, false), (false, false)],
            &[(true, true)],
            &[(true, true)],
            &[(true, true)],
            &[(true, true), (true, false), (false, false)],
            &[(true, true)],
            &[(true, true)],
            &[(true, true)],
            &[(true, true), (true, false)],
            &[(true, true)],
            &[(true, true)],
            &[(true, true)],
        ];
        for key in 0..16u64 {
            let mut fixed = 0u64;
            for bit in 0..4 {
                if key & (1 << (3 - bit)) != 0 {
                    fixed |= 1 << (2 + bit);
                }
            }
            for v1 in [false, true] {
                for v2 in [false, true] {
                    let mut present = fixed;
                    if v1 {
                        present |= 1;
                    }
                    if v2 {
                        present |= 2;
                    }
                    let got = mask_is_feasible(present, &adjacency, 0b11, true);
                    let expected = table[key as usize].contains(&(v1, v2));
                    assert_eq!(
                        got, expected,
                        "DOLLO table mismatch for key {key:04b}, v1={v1}, v2={v2}"
                    );
                }
            }
        }
    }

    /// A caterpillar with four internal nodes on one chain: `R - I3 - I2 - I1`.
    fn path_phylo() -> PhyloInfo<MASA> {
        let tree = tree!("((((A:1.0,B:1.0)I1:1.0,C:1.0)I2:1.0,D:1.0)I3:1.0,E:1.0)R;");
        let seqs = Sequences::new_unchecked(vec![
            record!("R", b"-AAA"),
            record!("I3", b"AAAA"),
            record!("I2", b"A-AA"),
            record!("I1", b"AA-A"),
            record!("A", b"A---"),
            record!("B", b"-A--"),
            record!("C", b"A-A-"),
            record!("D", b"-AA-"),
            record!("E", b"AA-A"),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        PhyloInfo { msa, tree }
    }

    /// Joint re-estimation of a connected path of three/four nodes, including a
    /// path through the root, against exhaustive search.
    #[test]
    fn reestimate_path_matches_brute_force() {
        let phylo = path_phylo();
        check_nodes(
            MyTKFTransducer::default(),
            phylo.clone(),
            &["I1", "I2", "I3"],
        );
        check_nodes(
            MyTKFTransducer::default(),
            phylo.clone(),
            &["I2", "I3", "R"],
        );
        check_nodes(
            MyTKFTransducer::default(),
            phylo.clone(),
            &["I1", "I2", "I3", "R"],
        );
        check_nodes(alifritz(), phylo.clone(), &["I1", "I2", "I3"]);
        check_nodes(alifritz_seq_len(), phylo, &["I1", "I2", "I3"]);
    }

    /// A chain `U - X - Y - Z` with `U` and `Z` distance three apart. Column 0
    /// initially has an insertion at `U` and at the root `Z`, i.e. two
    /// insertions far apart that the local rule cannot see.
    fn disconnected_phylo() -> PhyloInfo<MASA> {
        let tree = tree!("((((A:1.0,B:1.0)U:1.0,C:1.0)X:1.0,D:1.0)Y:1.0,E:1.0)Z;");
        let seqs = Sequences::new_unchecked(vec![
            record!("Z", b"AA"),
            record!("Y", b"AA"),
            record!("X", b"--"),
            record!("U", b"A-"),
            record!("E", b"--"),
            record!("D", b"--"),
            record!("C", b"--"),
            record!("B", b"--"),
            record!("A", b"--"),
        ]);
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        PhyloInfo { msa, tree }
    }

    /// Two nodes far apart (the ends of an SPR move) are checked against the
    /// global Dollo count, because the local rule cannot see an insertion at
    /// the other end of the tree.
    #[test]
    fn disconnected_nodes_use_global_dollo() {
        let phylo = disconnected_phylo();
        let nodes = [phylo.tree.by_id("U").idx, phylo.tree.by_id("Z").idx];
        let original: Vec<FixedBitSet> = nodes
            .iter()
            .map(|node| bitset_from_mapping(phylo.msa.ancestral_map(node)))
            .collect();
        assert!(!is_dollo_feasible_set(&phylo, &nodes, &original));
        check_nodes(MyTKFTransducer::default(), phylo.clone(), &["U", "Z"]);
        check_nodes(alifritz(), phylo, &["U", "Z"]);
    }

    /// Documents the semantics of the path Dollo rule: two insertions or a
    /// deletion followed by a reinsertion are rejected, and an insertion wholly
    /// inside the path needs a fixed anchor.
    #[test]
    fn path_dollo_rule_forbids_two_insertions_and_reinsertions() {
        // Path v1 - v2 - v3 with fixed parent p of v1 and side children c1..c3.
        // Local indices: 0=v1, 1=v2, 2=v3, 3=p, 4=c1, 5=c2, 6=c3.
        let mut adjacency = vec![0u64; 7];
        for &(a, b) in &[(3usize, 0usize), (0, 1), (1, 2), (0, 4), (1, 5), (2, 6)] {
            adjacency[a] |= 1u64 << b;
            adjacency[b] |= 1u64 << a;
        }
        let variable_mask = 0b111;
        let feasible = |present: u64| mask_is_feasible(present, &adjacency, variable_mask, true);
        // p plus the whole path: one anchored component.
        assert!(feasible((1 << 3) | 0b111));
        // Two insertions: v1 (p absent) and v3 (v2 absent) with its side child.
        assert!(!feasible((1 << 0) | (1 << 2) | (1 << 6)));
        // Deletion at v2 followed by a reinsertion at v3.
        assert!(!feasible((1 << 3) | (1 << 0) | (1 << 2) | (1 << 6)));
        // Insertion wholly inside the path, with no fixed neighbour present.
        assert!(!feasible(0b111));
    }

    /// A caterpillar with `n_internal` internal nodes on one chain
    /// (`R - I_n - ... - I_1`) and an arbitrary aligned MSA on it.
    fn caterpillar_path_phylo(n_internal: usize, n_columns: usize) -> PhyloInfo<MASA> {
        let mut newick = "(L0:1.0,L1:1.0)I1".to_string();
        for index in 2..=n_internal {
            newick = format!("({newick}:1.0,L{index}:1.0)I{index}");
        }
        newick = format!("({newick}:1.0,L{}:1.0)R;", n_internal + 1);
        let tree = crate::tree::tree_parser::from_newick(&newick)
            .unwrap()
            .pop()
            .unwrap();
        let mut ids: Vec<String> = (0..=n_internal + 1)
            .map(|index| format!("L{index}"))
            .collect();
        ids.extend((1..=n_internal).map(|index| format!("I{index}")));
        ids.push("R".to_string());
        let seqs = Sequences::new_unchecked(
            ids.iter()
                .enumerate()
                .map(|(node, id)| {
                    let sequence: Vec<u8> = (0..n_columns)
                        .map(|column| {
                            if (column + node) % 5 == 0 {
                                b'-'
                            } else {
                                b"ACGT"[(column + node) % 4]
                            }
                        })
                        .collect();
                    record!(id.as_str(), &sequence)
                })
                .collect(),
        );
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        PhyloInfo { msa, tree }
    }

    #[test]
    fn path_candidate_masks_are_quadratic() {
        for k in 1..=15 {
            let phylo = caterpillar_path_phylo(k, 1);
            let nodes: Vec<NodeIdx> = (1..=k)
                .map(|index| phylo.tree.by_id(&format!("I{index}")).idx)
                .collect();
            let masks = candidate_masks(&phylo.tree, &nodes, true);
            assert_eq!(masks.len(), 1 + k * (k + 1) / 2, "path length k={k}");
        }
    }

    #[test]
    fn reestimate_long_path_matches_the_objective() {
        let model = MyTKFTransducer::default();
        let phylo = caterpillar_path_phylo(12, 40);
        let nodes: Vec<NodeIdx> = (1..=12)
            .map(|index| phylo.tree.by_id(&format!("I{index}")).idx)
            .collect();
        let mut cost = TransducerIndelCostBuilder::new(model.clone(), phylo).build();
        let initial: Vec<FixedBitSet> = nodes
            .iter()
            .map(|node| bitset_from_mapping(cost.phylo().msa.ancestral_map(node)))
            .collect();
        let input_feasible = is_dollo_feasible_set(cost.phylo(), &nodes, &initial);
        let before = cost.logl();
        let result = cost.reestimate_nodes(&nodes).unwrap();
        let after = cost.logl();
        if input_feasible {
            assert!(
                after >= before - 1e-9,
                "long path re-estimation decreased the logl: {before} -> {after}"
            );
        }
        let assignments: Vec<FixedBitSet> = result
            .mappings
            .iter()
            .map(|(_, mapping)| bitset_from_mapping(mapping))
            .collect();
        assert_relative_eq!(
            result.logl,
            set_objective(cost.phylo(), &model, &nodes, &assignments, Accum::Forward),
            epsilon = 1e-8
        );
        let second = cost.reestimate_nodes(&nodes).unwrap();
        assert_relative_eq!(second.logl, result.logl, epsilon = 1e-9);
        assert_eq!(second.mappings, result.mappings);
    }

    /// Eight-node path against exhaustive search on a two-column alignment.
    #[test]
    fn reestimate_path_with_eight_nodes_matches_brute_force() {
        let phylo = caterpillar_path_phylo(8, 2);
        let ids: Vec<String> = (1..=8).map(|index| format!("I{index}")).collect();
        let id_refs: Vec<&str> = ids.iter().map(String::as_str).collect();
        check_nodes(MyTKFTransducer::default(), phylo, &id_refs);
    }

    /// Iterative pair brute force in the spirit of the TKF92
    /// `brute_force_ancestors_tests`: after every pair re-estimation, the DP
    /// value must equal both the exhaustive maximum and the manual machine +
    /// prior calculation for the newly returned sequences.
    #[test]
    fn reestimate_pair_iterative_matches_brute_force() {
        let dir = Path::new("data/transducer/reestimate/");
        let phylo =
            PhyloInfoBuilder::with_attrs(dir.join("masa.fa"), dir.join("masa.full.treefile"))
                .build_with_ancestors()
                .unwrap();
        let model = MyTKFTransducer::default();
        let mut cost = TransducerIndelCostBuilder::new(model.clone(), phylo).build();

        let pairs: Vec<(NodeIdx, NodeIdx)> = cost
            .phylo()
            .tree
            .postorder()
            .iter()
            .copied()
            .filter(|node| matches!(node, NodeIdx::Internal(_)) && *node != cost.phylo().tree.root)
            .map(|node| (cost.phylo().tree.parent(&node).unwrap(), node))
            .collect();
        assert!(!pairs.is_empty());

        for _ in 0..2 {
            for (v1, v2) in &pairs {
                let result = cost.reestimate_pair(v1, v2).unwrap();
                let nodes = [*v1, *v2];
                let (brute_logl, _, _) = brute_force_set(cost.phylo(), &model, &nodes);
                assert_relative_eq!(result.logl, brute_logl, epsilon = 1e-8);

                let returned: Vec<FixedBitSet> = nodes
                    .iter()
                    .map(|node| bitset_from_mapping(cost.phylo().msa.ancestral_map(node)))
                    .collect();
                assert_relative_eq!(
                    result.logl,
                    set_objective(cost.phylo(), &model, &nodes, &returned, Accum::Forward),
                    epsilon = 1e-8
                );

                let clean =
                    TransducerIndelCostBuilder::new(model.clone(), cost.phylo().clone()).build();
                assert_relative_eq!(cost.logl(), clean.logl(), epsilon = 1e-10);
            }
        }
    }

    // ---- generated pair re-estimation with a brute-force cache ------------

    /// Deterministic LCG so the generated datasets and the cache are stable.
    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            ((self.next_u64() >> 33) as usize) % n
        }
    }

    /// A caterpillar with `n_leaves` leaves and `n_leaves - 1` internal nodes.
    fn generated_caterpillar(n_leaves: usize) -> (Tree, Vec<String>) {
        let n_internal = n_leaves - 2;
        let mut newick = "(L0:1.0,L1:1.0)I1".to_string();
        for index in 2..=n_internal {
            newick = format!("({newick}:1.0,L{index}:1.0)I{index}");
        }
        newick = format!("({newick}:1.0,L{}:1.0)R;", n_leaves - 1);
        let tree = crate::tree::tree_parser::from_newick(&newick)
            .unwrap()
            .pop()
            .unwrap();
        let mut ids: Vec<String> = (0..n_leaves).map(|index| format!("L{index}")).collect();
        ids.extend((1..=n_internal).map(|index| format!("I{index}")));
        ids.push("R".to_string());
        (tree, ids)
    }

    fn balanced_subtree(leaves: &[usize], next_label: &mut usize) -> String {
        if leaves.len() == 1 {
            return format!("L{}:1.0", leaves[0]);
        }
        let split = leaves.len() / 2;
        let left = balanced_subtree(&leaves[..split], next_label);
        let right = balanced_subtree(&leaves[split..], next_label);
        let label = *next_label;
        *next_label += 1;
        format!("({left},{right})I{label}:1.0")
    }

    /// A balanced binary tree with `n_leaves` leaves and `n_leaves - 1`
    /// internal nodes (the last one is the root `R`).
    fn generated_balanced(n_leaves: usize) -> (Tree, Vec<String>) {
        let leaves: Vec<usize> = (0..n_leaves).collect();
        let mut next_label = 1usize;
        let mut newick = balanced_subtree(&leaves, &mut next_label);
        let root_label = format!("I{}", next_label - 1);
        newick = newick.replace(&format!("){root_label}:1.0"), ")R");
        newick.push(';');
        let tree = crate::tree::tree_parser::from_newick(&newick)
            .unwrap()
            .pop()
            .unwrap();
        let mut ids: Vec<String> = (0..n_leaves).map(|index| format!("L{index}")).collect();
        ids.extend((1..next_label - 1).map(|index| format!("I{index}")));
        ids.push("R".to_string());
        (tree, ids)
    }

    /// A deterministic dataset: leaf count, topology, column count and gap rate
    /// all vary with `dataset`.
    fn generated_phylo(dataset: usize) -> PhyloInfo<MASA> {
        let mut rng = Lcg::new(0x9E37_79B9_7F4A_7C15 ^ dataset as u64);
        let n_leaves = [6usize, 8, 10, 12][dataset % 4];
        let (tree, ids) = if (dataset / 4).is_multiple_of(2) {
            generated_balanced(n_leaves)
        } else {
            generated_caterpillar(n_leaves)
        };
        let n_columns = 30 + (dataset / 8) % 3;
        let present_percent = 50 + (dataset / 24) % 21;
        let mut sequences: Vec<Vec<u8>> = ids.iter().map(|_| vec![b'-'; n_columns]).collect();
        for column in 0..n_columns {
            let mut any_present = false;
            for sequence in sequences.iter_mut() {
                if rng.below(100) < present_percent {
                    sequence[column] = b"ACGT"[rng.below(4)];
                    any_present = true;
                }
            }
            if !any_present {
                let node = rng.below(sequences.len());
                sequences[node][column] = b"ACGT"[rng.below(4)];
            }
        }
        let seqs = Sequences::new_unchecked(
            ids.iter()
                .zip(sequences)
                .map(|(id, sequence)| record!(id.as_str(), &sequence))
                .collect(),
        );
        let msa = MASA::from_aligned_with_ancestral(seqs, &tree).unwrap();
        PhyloInfo { msa, tree }
    }

    fn generated_internal_pairs(tree: &Tree) -> Vec<(NodeIdx, NodeIdx)> {
        tree.postorder()
            .iter()
            .copied()
            .filter(|node| matches!(node, NodeIdx::Internal(_)) && *node != tree.root)
            .map(|node| (tree.parent(&node).unwrap(), node))
            .collect()
    }

    #[derive(Clone, Debug)]
    struct PairCacheEntry {
        iteration: usize,
        dataset: usize,
        v1: String,
        v2: String,
        logl: f64,
    }

    fn load_pair_cache(path: &Path, entries: &mut Vec<PairCacheEntry>) {
        let contents = match std::fs::read_to_string(path) {
            Ok(contents) => contents,
            Err(_) => return,
        };
        entries.reserve(contents.lines().count());
        for line in contents.lines() {
            let parts: Vec<&str> = line.trim().split(',').collect();
            assert_eq!(
                parts.len(),
                5,
                "Invalid line in pair brute force cache: {line}. Expected 5 columns."
            );
            entries.push(PairCacheEntry {
                iteration: parts[0].parse().expect("invalid iteration"),
                dataset: parts[1].parse().expect("invalid dataset"),
                v1: parts[2].to_string(),
                v2: parts[3].to_string(),
                logl: parts[4].parse().expect("invalid logl"),
            });
        }
    }

    fn append_pair_cache(
        path: &Path,
        iteration: usize,
        dataset: usize,
        v1: &str,
        v2: &str,
        logl: f64,
    ) {
        use std::io::Write;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .expect("Could not open pair brute force cache");
        let mut writer = std::io::BufWriter::new(file);
        writeln!(writer, "{iteration},{dataset},{v1},{v2},{logl}")
            .expect("Could not append to pair brute force cache");
    }

    #[allow(clippy::too_many_arguments)]
    fn calc_or_lookup_pair_brute_force_max(
        iteration: usize,
        dataset: usize,
        entries: &[PairCacheEntry],
        path: &Path,
        phylo: &PhyloInfo<MASA>,
        model: &impl Transducer,
        v1: &NodeIdx,
        v2: &NodeIdx,
    ) -> f64 {
        if iteration < entries.len() {
            let saved = &entries[iteration];
            assert_eq!(saved.iteration, iteration);
            assert_eq!(saved.dataset, dataset);
            assert_eq!(saved.v1, phylo.tree.node(v1).id);
            assert_eq!(saved.v2, phylo.tree.node(v2).id);
            saved.logl
        } else {
            let max = brute_force_set(phylo, model, &[*v1, *v2]).0;
            append_pair_cache(
                path,
                iteration,
                dataset,
                &phylo.tree.node(v1).id,
                &phylo.tree.node(v2).id,
                max,
            );
            max
        }
    }

    const GENERATED_PAIR_DATASETS: usize = 320;

    /// Generated elaborate datasets: after every pair re-estimation the DP value
    /// must equal the brute-force maximum and the manual machine + prior value of
    /// the returned sequences. The brute-force maxima are cached in
    /// `data/transducer/reestimate/pair_precalculated_brute_force_maxes.csv`; the
    /// first pass populates it, later runs only read it.
    #[test]
    fn transducer_pair_reestimate_generated_brute_force() {
        use std::time::Instant;

        let dir = Path::new("data/transducer/reestimate/");
        let cache = dir.join("pair_precalculated_brute_force_maxes.csv");
        if cfg!(feature = "recompute-brute-force-asr") {
            delete_existing_brute_force_max_file(&cache);
        }
        let mut entries = Vec::new();
        load_pair_cache(&cache, &mut entries);
        let n_datasets: usize = std::env::var("TRANSDUCER_PAIR_DATASETS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(GENERATED_PAIR_DATASETS);

        let started = Instant::now();
        let mut iteration = 0usize;
        for dataset in 0..n_datasets {
            let phylo = generated_phylo(dataset);
            let model = MyTKFTransducer::default();
            let mut cost = TransducerIndelCostBuilder::new(model.clone(), phylo).build();
            let n_pairs = generated_internal_pairs(&cost.phylo().tree).len();
            for (v1, v2) in generated_internal_pairs(&cost.phylo().tree) {
                let result = cost.reestimate_pair(&v1, &v2).unwrap();
                let brute = calc_or_lookup_pair_brute_force_max(
                    iteration,
                    dataset,
                    &entries,
                    &cache,
                    cost.phylo(),
                    &model,
                    &v1,
                    &v2,
                );
                assert_relative_eq!(result.logl, brute, epsilon = 1e-8);
                let nodes = [v1, v2];
                let returned: Vec<FixedBitSet> = nodes
                    .iter()
                    .map(|node| bitset_from_mapping(cost.phylo().msa.ancestral_map(node)))
                    .collect();
                assert_relative_eq!(
                    result.logl,
                    set_objective(cost.phylo(), &model, &nodes, &returned, Accum::Forward),
                    epsilon = 1e-8
                );
                iteration += 1;
            }
            eprintln!(
                "pair cache: dataset {dataset} ({n_pairs} pairs), total {iteration} pairs, {:.1}s",
                started.elapsed().as_secs_f64()
            );
        }
        eprintln!(
            "pair cache: {iteration} pairs over {n_datasets} datasets in {:.1}s",
            started.elapsed().as_secs_f64()
        );
    }
}
