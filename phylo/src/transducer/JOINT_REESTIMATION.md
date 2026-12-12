# Joint (multi-node) ancestral re-estimation

Design notes for the joint re-estimation DP in [`reestimate.rs`](reestimate.rs):
the objective, why the state space is small, block compression, the Dollo rules,
the API and the measured cost/benefit of each speedup.

## Objective

All sequences outside a set `S` of internal nodes are held fixed. The terms of
the full-tree log-likelihood that depend on `S` are

```text
sum_{v in S} [ (v == root) * ln P_root(v)
               - children(v).len() * ln Z(v) ]            (priors, per node)
+ sum_{e: e incident to S} ln P(child(e) | parent(e), t_e)   (edge scores)
```

`ln Z(v)` is the parent-prior normaliser of `v`: every child edge of `v` is
normalised by `v`, so `v` contributes `-children(v).len() * ln Z(v)`. The edge
above `v1` is normalised by `v1`'s fixed parent and is constant; all edges with
no endpoint in `S` are constant too. For `|S| = 1` this is the single-node
objective; for `S = {v1, v2}` with `v2` a child of `v1` it is the joint pair
objective used after an NNI move.

## Why the joint DP is cheap

The naive state space is `4^E` (one machine state per incident edge) times the
prior contexts, which for a binary pair (`E = 5`) is `1024 * 16`. That is the
*encoding*, not the reachable set:

1. **One machine state per `PairState`.** `EdgeMachine::class(state)` is
   injective, so for an edge whose endpoints' presence is known at a column, the
   emitted machine state is forced.
2. **Only both-gap edges carry.** If both endpoints of an edge are absent, the
   edge emits nothing and keeps its previous state.
3. **Dollo removes most masks.** Of the `2^{|S|}` masks per block usually only
   one or two are feasible.

The DP therefore stores only reachable states: a dense score table when the
state space is small (the usual case) and a sparse representation otherwise.

## Dollo rules

The local neighbourhood is `S ∪ N(S)`. For a **connected set** of nodes (a path
or a connected subtree) a mask is feasible iff:

1. the present set on `S ∪ N(S)` is **connected** (the empty set is allowed), and
2. for `|S| > 1`, if any re-estimated node is present, at least one fixed
   neighbour is present too.

Condition 1 forbids **two insertions** in one column: two disjoint present
components would each have to be entered by a gain. It also forbids a
**deletion followed by a reinsertion**: `p` present, `v` absent, `c` present
along the path leaves `c` disconnected from `p`. Condition 2 forbids an
insertion that lives entirely inside the re-estimated nodes, independently of the
fixed part (the analogue of the TKF92 quartet anchor). The test
`path_dollo_rule_forbids_two_insertions_and_reinsertions` documents these cases.

For `|S| = 1` condition 1 is exactly the old "a gap is forbidden between two
adjacent characters" rule (the graph is a star: if `v` is absent, its present
neighbours are isolated, so at most one may be present); the anchor is not
applied, which keeps the established single-node behaviour.

For `|S| = 2` condition 2 is the **TKF92 quartet rule**. On the binary quartet
(`v1, v2` with neighbours `t1..t4`) the two conditions reproduce the TKF92
`DOLLO_ASSIGNMENTS` table exactly; the unit test
`pair_dollo_rule_matches_the_tkf92_quartet_table` checks all 16 keys against a
copy of that table.

For a **disconnected set** the local rule cannot see a conflict at the other end
of the tree: the two ends of an SPR move, for example, can both be insertions
`O(n)` apart. Disconnected sets therefore use the **global Dollo count**: in every
column the whole tree must have exactly one insertion (an edge whose parent is
absent and child present, plus a present root). The insertions in the fixed rest
are counted per block and the masks must contribute `1 - rest`; the blocks are
then built from all sequences so the rest count is constant within a block. This
is what repairs a moved subtree and a sibling that would otherwise both be
insertions. Disconnected sets are the SPR case; their size is small (the two
affected ends).

The rule is cheap: per block and mask it is one BFS over a `u64` presence mask
plus one bit test for the anchor (or one insertion count). For a path of `k`
nodes the number of feasible masks is `O(k^2)` (contiguous present runs) rather
than `2^k`, and only those masks are generated.

## Block compression (columns -> blocks)

A block is a maximal run of columns in which every fixed neighbour keeps the
same presence bit (re-estimated nodes are an optimised variable, so a fixed mask
also keeps their presence constant). Within a block:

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

## Speedups and their cost

Measured on the 381-taxon / 252-column tree and the 7-taxon / 376-column TKF92
simulation. The snapshots are sequential, not isolated ablations, so the
individual gains are indicative; the ranking is robust.

| Speedup | Gain (381 / sim) | Math complexity | Code complexity | Effect |
| --- | --- | --- | --- | --- |
| Shift/mask state encoding + reusable decode buffers | **1.4x / ~1.0x** | trivial | small | removes dynamic `% radix` / `/ radix` and a `Vec` allocation per decoded state |
| Flattened machine weights | 1.02x / 1.09x | trivial | tiny | `[f64;3]` / `[[f64;3];3]` instead of method calls and vector indexing in the edge loop |
| Dense accumulator (sparse fallback) | 1.04x / 1.09x | trivial | small | O(1) state lookup instead of a linear scan over reachable states |
| Static prior folding | ~1.0–1.02x | low | small | `ZeroPrior` and non-root root priors disappear from the hot loop |
| Direct Dollo mask generation | 2.2x at `k=7`; removes the `2^k` factor | low | small | paths use the `O(k^2)` contiguous intervals instead of all `2^k` masks |
| Flattened feasible entries (masks, pair states, priors) | part of the above | trivial | small | no `2^k` per-block tables; only feasible entries are stored |
| Precomputed pair states + u64 presence/adjacency BFS | ~1.05–1.15x | low | medium | no per-(mask, local-node) presence recomputation; prerequisite for blocks |
| Block compression | **2.4x / 3.1x** | medium | medium-large | DP steps become blocks, not columns |
| Incident-only invalidation | not visible in one call; large in tree search | trivial | small | re-estimation only invalidates its own edge scores |

Ranking by speedup per unit of complexity:

1. **Shift/mask encoding + buffer reuse** — ~1.4x on the wide tree for ~20 lines
   and no mathematical subtlety.
2. **Flattened machine weights** — ~1.1x on gap-rich data for a tiny change.
3. **Dense accumulator** — ~1.05–1.1x; the mixed-radix encoding already makes
   the state a dense index.
4. **Static prior folding** — small direct gain, but simplifies the hot loop and
   enables the clean per-block prior repetition.
5. **Precomputed pair states / u64 presence + adjacency** — modest on its own,
   but the foundation of block compression.
6. **Block compression** — the only change that alters the scaling (per block,
   not per column); its 2.4–3.1x pays for the largest code change.
7. **Incident-only invalidation** — trivial, but its benefit is in repeated
   re-estimation (tree search/NNI), not a single-call benchmark.

The real complexity is in the correctness arguments (the block invariant, the
Dollo rules, the carry state), not in any single line of code. They are pinned by
the brute-force tests, including a multi-column-block case.

## Mapping the TKF92 quartet DP

| TKF92 re-estimator | transducer joint DP |
| --- | --- |
| `possible_assignments(site)` (Dollo table) | feasible masks (connectivity + pair anchor) |
| `possible_del_or_not` / `prev_compatible_del_or_not` | per-edge carry; free only when the edge emits nothing |
| `quartet_eta` | `ln_trans(Delete, Insert)` in the machine |
| skip `-inf` in `max_over_previous` | only reachable states are stored |

The transducer DP is simpler because the presence mask is a per-block choice
rather than part of the DP state.

## API

```rust
impl Reestimator<'_, T, AA> {
    pub fn reestimate(&mut self, node: &NodeIdx) -> Result<ReestimateResult>;
    pub fn reestimate_nodes(&mut self, nodes: &[NodeIdx]) -> Result<SetReestimateResult>;
    pub fn reestimate_pair(&mut self, v1: &NodeIdx, v2: &NodeIdx)
        -> Result<SetReestimateResult>;
}
```

`ReestimateResult` is the single-node result; `SetReestimateResult` carries the
local objective and the new mappings in the order of the `nodes` argument.
`reestimate_nodes` accepts up to `MAX_SET_NODES = 16` nodes. Connected sets use
the local Dollo rule; disconnected sets use the global insertion count. The
encoded DP state is a `u64`, so very long paths hit the `2·E + contexts ≤ 63`
guard (about 15 nodes on a caterpillar with `E ≈ 2k`).

## After an NNI

`TransducerIndelCost::update_tree` detects the single-dirty-node NNI (same test
as the TKF92 cost), swaps in the tree, invalidates the edge scores of the dirty
node and of its old *and* new children, and re-estimates `{parent(dirty), dirty}`
with the joint DP. Other topology changes (SPR) remain unsupported.

## Validation

- Joint DP value equals a from-scratch recomputation of the set objective
  (`Accum::Forward` edge scores + per-node priors) on the updated MSA.
- Joint DP optimum equals an exhaustive search over all mask pairs on short
  alignments, including a case whose blocks are several columns long, and over
  connected paths of three and four nodes (with and without the root). The
  brute force is the product of the per-column Dollo-feasible possibilities, and
  an iterative file-based test re-estimates every parent-child pair twice on
  `data/transducer/reestimate` and re-derives each DP value from the returned
  sequences with the edge machines and priors.
- A larger generated suite (240 deterministic datasets: balanced and caterpillar
  trees with 6-12 leaves and 30-32 columns) checks the same properties. Its
  brute-force maxima are cached in
  `data/transducer/reestimate/pair_precalculated_brute_force_maxes.csv`; the
  first pass takes about an hour (individual pairs can have millions of
  Dollo-feasible assignments), while later runs only read the cache.
- The path Dollo rule rejects two insertions, a deletion followed by a
  reinsertion, and an insertion wholly inside the path without a fixed anchor.
- The global Dollo rule repairs two insertions at opposite ends of the tree
  (two nodes distance three apart), and the result matches brute force.
- Paths are exhaustively checked up to eight nodes, and the candidate mask count
  is `1 + k(k+1)/2` for `k = 1..15`.
- The pair Dollo rule equals the TKF92 `DOLLO_ASSIGNMENTS` table for the binary
  quartet.
- Re-estimating a pair never decreases the full log-likelihood on feasible
  inputs and is idempotent, also on alignments of hundreds/thousands of columns.
- After an NNI, `cost.logl()` equals a freshly built cost on the updated tree and
  MSA.
- Single-node behaviour is unchanged: the existing brute-force,
  clean-objective and root-of-cherry tests run through the same code path.

## Benchmark

`cargo bench --bench reestimate`. Both re-estimators are pre-warmed and their
re-estimator/DP buffers are reused across calls.

Two modes:

- **single pair**: one representative pair (`N200` on the 381 tree, `I1` on the
  simulation);
- **all candidate pairs**: one pass over every non-root internal node that has a
  sibling and exactly two children, i.e. the TKF92 quartet shape. This is 189
  internal nodes on the 381 tree and both internal nodes of the 7-taxon tree.
  The transducer could also re-estimate other shapes, but they are excluded to
  compare the same work.

Single pair:

| dataset | columns | transducer joint pair | TKF92 pair |
| --- | ---: | ---: | ---: |
| 381 taxa, ASR by builder | 252 | **14.7 us** | 63.1 us |
| TKF92 simulation | 376 | 69.3 us | 91.6 us |
| simulation x10 | 3 760 | 689 us | 915 us |
| simulation x40 | 15 040 | 2.71 ms | 3.75 ms |

All candidate pairs (one full pass):

| dataset | pairs | transducer | TKF92 |
| --- | ---: | ---: | ---: |
| 381 taxa, ASR by builder | 189 | **3.10 ms** | 12.55 ms |
| TKF92 simulation | 2 | 57.3 us | 160 us |
| simulation x10 | 2 | 529 us | 1.59 ms |
| simulation x40 | 2 | 2.06 ms | 6.51 ms |

The joint pair DP is ~4.0–4.3x faster than the TKF92 quartet DP on the large
tree and ~2.8–3.2x faster per full pass on the simulation. Before the pair
anchor rule (connectivity only) the simulation was ~1.25x slower: the TKF92
quartet rule prunes the `(v1, v2)` assignments much more aggressively on
gap-rich data.

### Path length

A separate group re-estimates a connected path of `k` nodes on a 200-column
caterpillar with fourteen internal chain nodes (`R - I14 - ... - I1`). `k=1` is
the single-node DP, `k>=2` the joint path DP; `k=15` includes the root.

| path length `k` | time | | path length `k` | time |
| ---: | ---: | --- | ---: | ---: |
| 1 | 10.6 us | | 9 | 105 us |
| 2 | 18.4 us | | 10 | 129 us |
| 3 | 27.2 us | | 11 | 163 us |
| 4 | 30.8 us | | 12 | 197 us |
| 5 | 42.1 us | | 13 | 243 us |
| 6 | 52.0 us | | 14 | 295 us |
| 7 | 66.4 us | | 15 | 360 us |
| 8 | 83.7 us | | | |

The cost is now ~1.2–1.3x per added node (32x from `k=1` to `k=15`, where `2^15`
would be 32768x). Dollo keeps the present set contiguous, so a path has only
`1 + k(k+1)/2` assignments per column and only those are generated and stored;
the remaining growth comes from the reachable carry/context states. Longer paths
hit the `u64` state-key guard (`2·E + contexts <= 63`). The path benchmark is
transducer-only: the TKF92 re-estimator is hard-wired to a quartet.
