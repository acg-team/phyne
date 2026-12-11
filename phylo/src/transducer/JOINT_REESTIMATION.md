# Joint (multi-node) ancestral re-estimation

Design notes for generalising the single-node re-estimation DP in
[`reestimate.rs`](reestimate.rs) to a set of nodes `S`, in particular the
parent/child pair needed after an NNI move.

## Objective

All sequences outside `S` are held fixed. The terms of the full-tree
log-likelihood that depend on `S` are

```text
sum_{v in S} [ (v == root) * ln P_root(v)
               - children(v).len() * ln Z(v) ]        (priors, per node)
+ sum_{e: e incident to S} ln P(child(e) | parent(e), t_e)   (edge scores)
```

`ln Z(v)` is the parent-prior normaliser of `v`: every child edge of `v` is
normalised by `v`, so `v` contributes `-children(v).len() * ln Z(v)`. The edge
above `v1` is normalised by `v1`'s fixed parent and is therefore a constant; all
edges with no endpoint in `S` are constant too. For `|S| = 1` this is exactly the
current single-node objective; for `S = {v1, v2}` with `v2` a child of `v1` it is
the joint two-node objective.

## Why the joint DP is cheap

The naive state space is `4^E` (one machine state per incident edge) times the
prior contexts, which for a binary pair (`E = 5`) is `1024 * 16`. That is the
*encoding*, not the reachable set:

1. **One machine state per `PairState`.** `EdgeMachine::class(state)` is
   injective, so for an edge whose endpoints' presence is known at a column, the
   emitted machine state is forced. There is no branching over machine states.
2. **Only both-gap edges carry.** If both endpoints of an edge are absent in a
   column, the edge emits nothing and keeps its previous state. Every other
   edge's new state is determined by the column's presence mask.
3. **Dollo removes most masks.** Of the `2^{|S|}` masks per column usually only
   one or two are feasible.

Consequently the DP state is "carry for the both-gap edges + prior contexts", and
in a typical column there is exactly one reachable state per feasible mask. The
implementation therefore stores only reachable states in a sparse `Vec`; the
`4^E` table is never enumerated.

## Dollo = connectivity of the present set

A mask is feasible iff the set of nodes with a character in the induced
subgraph on `S ∪ N(S)` is connected (the empty set is allowed). This single rule
generalises both existing checks:

- `|S| = 1`: the graph is a star. If `v` is absent, its present neighbours are
  isolated, so connectivity means "at most one present neighbour" - exactly the
  current `adjacent_count >= 2` rule. If `v` is present, everything connects
  through `v`.
- `|S| = 2` (adjacent pair): it reproduces the TKF92 quartet
  `DOLLO_ASSIGNMENTS` table (e.g. for the leaf pattern `0101` only `(1, 1)` is
  feasible, because `(0, 0)` splits `t2` and `t4` into two components).

It is checked once per `(column, mask)` and cached, so it is not part of the
inner DP loop.

## Mapping the TKF92 quartet DP

| TKF92 re-estimator | transducer joint DP |
| --- | --- |
| `possible_assignments(site)` (Dollo table) | feasible masks (connectivity) |
| `possible_del_or_not` / `prev_compatible_del_or_not` | per-edge carry; free only when the edge emits nothing |
| `quartet_eta` | `ln_trans(Delete, Insert)` in the machine |
| skip `-inf` in `max_over_previous` | only reachable states are stored |

The transducer DP is simpler than the TKF92 one because the presence mask is a
per-column choice rather than part of the DP state.

## Implementation outline

```text
NodeSetContext                       // precomputed once per re-estimation
  nodes:  Vec<NodeIdx>               // S, mask bit j <-> nodes[j]
  edges:  Vec<SetEdge>               // every edge incident to S (dedup by child)
  priors: Vec<NodePriorState>        // per node: scales, context bits, increments
  pair_states: Vec<u8>               // [column][mask][edge], u8::MAX = both-gap
  feasible:    Vec<bool>             // [column][mask], Dollo connectivity
```

`End = Fixed(mapping index) | Variable(node index)` describes each edge endpoint;
edges between two variable nodes (the `v1 -> v2` edge of a pair) are supported.

The DP stores `(state, score, prev_state, mask)` per reachable state, where
`state` is the mixed-radix encoding of the carry vector and the prior contexts.
Backpointers are a flat `Vec<(state, prev_state, mask)>` with per-column ranges,
so backtracking yields one mask per column and hence one mapping per node.

## Block compression (columns -> blocks)

The TKF92 re-estimator runs over *blocks* (maximal runs between gap/character
changes) rather than columns. The joint DP does the same, using only the fixed
neighbours of `S` to define blocks: a block is a maximal run of columns in which
every fixed neighbour keeps the same presence bit. Within a block:

- for a fixed mask the pair state of every edge is constant, so the first column
  uses `ln_start(s)` (or `ln_trans(previous, s)`) and each further column uses
  the diagonal `ln_trans(s, s)`;
- a node's presence is constant, so its prior contribution is
  `sum_{i<len} increment(context_i)` with the context advanced `len` times (the
  shipped priors stabilise after the first character; a generic fallback loops
  the remaining columns);
- the mask-only prior part is multiplied by `len`.

The DP state, backtracking and the returned mappings are unchanged: the chosen
mask of a block is expanded to its columns. This removes the per-column cost on
long alignments and matches the TKF92 block-level formulation.

## Speedups over the previous implementation

- Runs over blocks, not columns (fewer DP steps on long/gappy alignments).
- No `4^E` dense table and no `-inf` scanning: only reachable states are visited.
- A dense score table is used when the state space is small (the usual case),
  avoiding the linear search over reachable states; large state spaces fall back
  to the sparse representation.
- No allocation per decoded state: `decode` fills reusable carry/context buffers
  (the old `decode` allocated a `Vec` per state per column).
- Feasible masks, per-edge pair states and both-gap sentinels are precomputed per
  `(block, mask)`, so the inner loop only does machine lookups and prior adds.
- Static prior contexts are folded into a mask-only contribution; only priors
  with persistent context bits are updated per transition.
- Machine weights are flattened into fixed-size arrays (no `n_states()` calls or
  vector indexing in the inner loop).
- The new state of an emitting edge is read from the precomputed pair state
  instead of recomputing presence and `PairState::from_presence` per transition.
- The DP buffers (`prev`, `next`, `back`) are reused across blocks.
- Re-estimation invalidates only the edge scores incident to `S`.


Cost per column is `#reachable * #feasible_masks * E` plus contexts. For a pair
on typical data this is a small multiple of a single-node pass, not `4^E`.

## API

```rust
impl Reestimator<'_, T, AA> {
    pub fn reestimate(&mut self, node: &NodeIdx) -> Result<ReestimateResult>;
    pub fn reestimate_nodes(&mut self, nodes: &[NodeIdx]) -> Result<SetReestimateResult>;
    pub fn reestimate_pair(&mut self, v1: &NodeIdx, v2: &NodeIdx)
        -> Result<SetReestimateResult>;
}
```

`ReestimateResult` stays the single-node result; `SetReestimateResult` carries
the local objective and the new mappings in the order of the `nodes` argument.

## After an NNI

`TransducerIndelCost::update_tree` detects the single-dirty-node NNI (same test
as the TKF92 cost), swaps in the tree, invalidates the edge scores of the dirty
node and of its old *and* new children (the two subtrees whose parent changed),
and re-estimates `{parent(dirty), dirty}` with the joint DP. Other topology
changes (SPR) remain unsupported.

## Validation

- Joint DP value equals a from-scratch recomputation of the set objective
  (`Accum::Forward` edge scores + per-node priors) on the updated MSA.
- Joint DP optimum equals an exhaustive search over all mask pairs on short
  alignments, including a case whose blocks are several columns long.
- Re-estimating a pair never decreases the full log-likelihood and is idempotent,
  also on alignments of hundreds/thousands of columns.
- After an NNI, `cost.logl()` equals a freshly built cost on the updated tree and
  MSA.
- Single-node behaviour is unchanged: the existing brute-force, clean-objective
  and root-of-cherry tests run through the same code path.

## Benchmark (criterion, one re-estimation call incl. setup)

`cargo bench --bench reestimate`. The pair is `(parent, child)`; both
re-estimators re-estimate the same two nodes.

| dataset | columns | transducer joint pair | TKF92 pair |
| --- | ---: | ---: | ---: |
| 381 taxa, ASR by builder | 252 | **22 µs** | 63 µs |
| TKF92 simulation | 376 | 118 µs | 92 µs |
| simulation x10 | 3 760 | 1.16 ms | 0.92 ms |
| simulation x40 | 15 040 | 4.63 ms | 3.78 ms |

On the large tree the joint DP is ~2.8x faster than the TKF92 quartet DP. On the
gap-rich simulation it is ~1.25x slower; the TKF92 quartet Dollo rule prunes more
of the `(v1, v2)` assignments than the local connectivity rule used here (which
must stay consistent with the single-node DP), so the joint DP evaluates more
feasible masks per block. Both scale linearly with the number of blocks (the TKF
DP runs over all-sequence blocks, ours over blocks of the fixed neighbourhood).

