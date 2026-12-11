# TKF transducers in `phylo`

Notes on how TKF-style indel models are represented as transducers here, what we
learned comparing against ALIFRITZ / BAli-Phy / HandAlign, and a proposed
generalisation of the traits so different models (TKF91/TKF92, CID, H20,
Miklós long-indel, …) can be plugged in — including ancestral-sequence
re-estimation.

## 1. Two interpretations of TKF92 on a tree

`ln P(alignment, tree) = ln P(root) + Σ_edges ln P(child | parent, t)`

- **Fixed across the whole tree** (the "block" model already in `tkf_model`,
  computed by `TKF92IndelCostBuilder` / `TKF92FixedIndelCostBuilder`): one
  fragmentation is shared by *all* sequences; the probability is a sum over
  global fragmentations.
- **Variable / per-edge pHMM** ("Baliphy"/HandAlign style, and what this
  `transducer` module does): each edge is an independent conditional pHMM
  `P(child | parent)`, and the tree probability factorises over edges. Fragments
  are consistent only within a pair `(parent, child)` on an edge.

These are *different models*; they agree only when the fragmentation is
unambiguous (single-column blocks) — that is what the `agrees_with_integrated_*`
tests check. The residual differences for ambiguous cases (`##` tandem root,
shared insertions) are genuine model differences, not implementation bugs.

ALIFRITZ (Fleissner, Metzler & von Haeseler 2005) is a TKF2 model; it builds
per-edge TKF2 pair-HMMs and normalises by parent equilibrium lengths (see §4).
BAli-Phy's actual indel models are affine (`rs05`, `rs07`), not TKF92; its legacy
`TKF2` class has a stubbed-out `lengthp`.

## 2. The edge transducer (`EdgeMachine`)

A branch is a conditionally-normalised pair HMM over a small state set:

- `PairState::{Match, Insert, Delete}` — both emit / child-only / parent-only.
- `EdgeMachine { class, ln_start, ln_trans, ln_end, ln_start_to_end }`
  (dense, log-space, no silent states).
- Scoring a *fixed* pairwise alignment is the generic DP
  `ln_path_score(machine, columns, Accum::{Forward, Viterbi})`:
  - `Forward` = marginal log-prob over hidden paths (`logsumexp`);
  - `Viterbi` = best hidden path (`max`).

Two TKF92 [`PairMachine`] strategies live here:

- `MyTKFTransducer` = `Tkf92Transducer<FragmentAwarePrior, ZeroPrior>`
  (`tkf92.rs`): direct per-site machine. Fragment factor `r`
  only on Insert; immortal-link factor `ln i1` per edge added to all starts;
  `eta` correction on `D→I`. Tuned so the per-edge product reproduces the
  integrated/whole-tree model (with a fragment-aware root prior and **no**
  per-edge normaliser).
- `Tkf92Alifritz<_, _>` (`tkf92_alifritz.rs`): built the way BAli-Phy builds
  its TKF transducer — a 7-state conditional transducer with silent states,
  `fragmentize(r)` then `remove_silent`. This machine re-charges the parent's
  fragment factors, so it needs the per-edge normaliser (§4).

## 3. Likelihood assembly

```
logl = ln P(root)
     + Σ_edges [ ln_path_score(edge_machine, columns) − ln P(parent) ]
```

`TransducerModelInfo` caches, per node/edge, the built `EdgeMachine` and the
post-normalisation `ln_edge`, under two validity sets: a machine depends only on
the parameters and the branch length, so it survives sequence re-estimation,
while `ln_edge` also depends on the MSA (edge columns and the parent's mapping).
The edge columns are projected on demand and the root prior is evaluated from
the root's current mapping, so neither is cached.

## 4. Normalisation and root priors (what we learned)

### Conditional normalisation

A per-edge score is only a probability if it is conditioned on the parent.
The parent prior (the edge normaliser) removes the parent's fragment-length
factors that a machine built with joint/equilibrium factors re-charges:

- **FragmentAware** normaliser: `Σ_f [ln(1−r) + (L_f−1)·ln r]`, i.e.
  `∏(1−r) r^{L_f−1}` over the parent's fragments.
- **SeqLen** normaliser: ALIFRITZ's marginal `logprob_of_seqlen`:

```
logprob_of_seqlen(L) =
    L = 0 :  ln(1−q)
    L ≥ 1 :  ln(1−q) + ln q + ln(1−r) + (L−1)·ln(q(1−r) + r)      (q = λ/µ)
```

The true conditional normaliser `Z(parent) = Σ_child W(parent→child)` equals
`∏(1−r)r^{L−1}` (verified numerically), so dividing each edge by it yields a
proper `P(child|parent)`.

### Root priors

- **FragmentAware**: `P(root) = (1−q) · ∏_f [q·(1−r)·r^{L_f−1}]` for a given
  root fragmentation; empty root `1−q`.
- **SeqLen**: the marginal `logprob_of_seqlen(L)` (all fragmentations summed).

Both are selected by the prior values passed to `Tkf92Transducer::with_priors` /
`Tkf92Alifritz::with_priors` (`MyTKFTransducer::new` for the plain preset). The
presets are aliases of the generic
[`ComposedTransducer`](crate::transducer::ComposedTransducer), which owns the
parameters and hands them to the strategies on every call:
`FragmentAwarePrior` / `FragmentLengthPrior` (fragment-aware) or `SeqLenPrior`
(marginal). They are log-linear in `L` and `F` (#fragments):

```
potential(L, F) = α·L + β·F + γ          (+ an empty-sequence special case)
```

which is what makes them foldable into re-estimation (§6).

### What ALIFRITZ and BAli-Phy actually do

- ALIFRITZ `mult_align.cc:indlik`: for every edge add the **joint** pairwise
  HMM score, then subtract `logprob_of_seqlen(parent_len)` **once per child
  edge** — but **only if the parent is not the root** (`if(!tree->isRoot())`).
  So the root's equilibrium length is *not* cancelled; only non-root internal
  parents are divided (by the **marginal** length prior).
- BAli-Phy `PhyloAlignment.hs`: `alignment_pr = ∏_edges branch_pr /
  (∏_{internal nodes} lengthp(len))^2` — divides each internal node's length
  prior once per incident branch (`^2` for a binary tree), cancelling the root
  too. `rs07_lengthp` is a degenerate placeholder (`1−e` for all `L≥1`).

Our assembly uses the user-preferred convention: divide the parent on **every**
edge (using the selected normaliser) and add the root prior **explicitly**.

## 5. Machines as automata (general representation)

Edge, norm and root prior are all weighted automata. A single Moore machine
with per-state emission masks unifies them:

```rust
/// Which tapes emit in a state, e.g. 0b01 = input, 0b10 = output, 0b11 = both.
pub struct Emissions(u8);

pub struct Machine {
    n_tapes: usize,
    emit: Vec<Emissions>,   // per state
    ln_start: Vec<f64>,
    ln_trans: Vec<f64>,     // n_states x n_states
    ln_end: Vec<f64>,
    ln_start_to_end: f64,
}
```

- **Edge**: `n_tapes = 2` (`tape 0 = parent`, `tape 1 = child`;
  Match=`0b11`, Insert=`0b10`, Delete=`0b01`). The current `EdgeMachine` is this
  for two tapes.
- **Root prior**: `n_tapes = 1` (emit / not) — a single-sequence automaton that
  generates the root; its forward score on an observed pattern gives the scalar
  root prior.
- **Norm**: observes the edge's *tape-0 (parent) emission class* and reweights
  the edge transitions. This is an automaton over the edge's event sequence;
  SeqLen is memoryless (depends only on the current parent emission),
  FragmentAware depends on `(prev, current)` (forced fragment boundary at
  `M↔D`). For 0/1-step norms it is simply a transition reweighting; for longer
  history it is a product composition with a small event automaton.

Silent states are `Emissions(0)`; they require epsilon-closure in the DP if used
(needed for H20 / some long-indel generators). For now models should eliminate
silent states (`remove_silent`, as BAli-Phy does).

## 6. Re-estimating an ancestral sequence (single node)

Re-estimate the sequence at an internal node *v*, keeping the tree and all other
sequences fixed. Only edges incident to *v* change:

```
max over s_v:
    (parent edge)   ln P(v | p)            // or root prior if v is root
  + Σ_children c    ln P(c | v)
  + norm/root terms  (length/fragmentation of v)
```

For non-root *v* with a machine that is already conditional and **no** edge
normaliser (e.g. `tkf92.rs`), the objective is simply the sum of the incident
edge transducer scores; the root prior is constant.

### DP table

- **Rows = alignment columns** (the MSA sub-alignment over the neighbours
  p, c1, c2). The relative order of neighbour residues is fixed, so this is a
  1-D DP over columns, not a 3-D `(i_p,i_c1,i_c2)` lattice.
- **Columns = state tuple**, one state per incident machine:
  - non-root: `(s_parent, s_c1, s_c2)`;
  - root: `(s_root, s_c1, s_c2)` (root prior replaces the parent edge).
- `dp[j][state_tuple]` = best log-score through column `j`.
- Backpointer `bt[j][state_tuple] = (y, prev_state_tuple)`, where
  `y ∈ {0,1}` is whether *v* emits in column `j`.

### Recurrence

For each column, choose `y`; build the emission mask per machine (from `y` and
the neighbour presence) and advance each machine to a state whose emission mask
matches:

```
dp[j][s'] = max over y, s:
    dp[j-1][s]
  + Σ_machines w_m(s_m -> s'_m | mask_m(j, y))
```

- `w = 0` when the machine emits nothing at this column (`Nothing` event / no
  emission): state unchanged;
- `w = ln_start(s')` for the first emission; else `w = ln_trans(s, s')`;
- the shared `y` couples all machines (they read/emit the same node sequence).

Terminate by adding each machine's `ln_end` (or `ln_start_to_end` if it never
emitted), plus the root prior if *v* is root; backtrack `y_j` → `s_v`.

### Root prior as a producer (uniformity)

Represent the root prior as a 1-tape machine; then root and non-root share the
same node DP, differing only in which component is the producer:

- non-root: producer = parent edge machine (2-tape, `node_tape = 1`);
- root: producer = root-prior machine (1-tape, `node_tape = 0`);
- consumers: child edge machines (2-tape, `node_tape = 0`).

```rust
pub struct Component {
    pub machine: Machine,
    pub node_tape: usize,   // which tape is the re-estimated node
}
```

The DP is written once over `Vec<Component>`.

### Folding norms into re-estimation

- SeqLen norm/prior is memoryless → a per-column weight (α per emitted residue;
  α may be multiplied by `#children` because the norm is charged per child).
- FragmentAware norm/prior is history-dependent (forced boundary at `M→D`) →
  best expressed as a **reweighting of the edge machine's transitions**
  (`(prev_tape0, curr_tape0)`), so it is already part of the machine used by
  the DP. Alternatively, an explicit per-edge state tracking the previous event.
- Cautions: the current fixed-MASA parent prior uses runs of *present
  columns*, which does not force `M→D` boundaries; the faithful TKF92 norm must
  use the M/D event runs. Root fragmentation is ambiguous for a generative root
  prior (a free fragment prior marginalises to SeqLen).

Still open for re-estimation: v-only insertions (new chars aligned to no
neighbour — HandAlign uses a null state with geometric collapse), and
substitution-aware character re-estimation (currently indel-only / wildcards).

## 7. Proposed traits (generic, composable)

```rust
pub trait ModelParams {
    fn params(&self) -> &[f64];
    fn set_param(&mut self, idx: usize, value: f64);
    fn param_range(&self, idx: usize) -> ParamRange;
}

/// Edge = 2-tape transducer (tape 0 = parent, tape 1 = child).
pub trait EdgeProbability {
    fn machine(&self, params: &[f64], time: f64) -> Machine;
}

/// Norm = reweight the edge machine using its parent-emission classes.
/// SeqLen: depends on dest parent emission only.
/// FragmentAware: depends on (src, dest) parent emission (forces M↔D boundary).
pub trait EdgeNormalizer {
    fn reweight(&self, params: &[f64], machine: Machine) -> Machine;
}

/// Root prior = 1-tape machine emitting the node's sequence.
pub trait RootPrior {
    fn machine(&self, params: &[f64]) -> Machine;
    fn ln_root_prior(&self, params: &[f64], fragments: &[usize]) -> f64; // default: forward
}

pub trait Transducer:
    EdgeProbability + EdgeNormalizer + RootPrior + ModelParams + Clone + Display {}
impl<T: EdgeProbability + EdgeNormalizer + RootPrior + ModelParams + Clone + Display>
    Transducer for T {}
```

Composition:

```
effective_edge(params, t) = normalizer.reweight(params, edge.machine(params, t))
```

so `ln P(child|parent) − norm = forward(effective_edge, columns)`; the norm
disappears as a separate step and folds into every machine used by both the
likelihood and the re-estimation DP.

Concrete models become thin compositions, e.g.:

- `Tkf92Transducer<FragmentAwarePrior, ZeroPrior>` (insertion-only machine)
- `Tkf92Alifritz<FragmentAwarePrior|SeqLenPrior, FragmentLengthPrior|SeqLenPrior>`
- `MyTKFTransducer` is an alias for the first of those

`Machine` with arbitrary state counts already covers CID (extra boundary
states), H20 and long-indel (extra states for non-geometric length
distributions), provided silent states are eliminated or epsilon-closure is
added. Mealy machines (emissions on transitions) can be converted to Moore.

## 8. Deduplication

- `tkf_model/tkf_indel.rs`: TKF92 coefficient helpers (`ln_beta`, `ln_h1`,
  `ln_n0`, `ln_i1`, `eta`, `u`, `ln1mexp`), shared by the integrated likelihood
  and by the transducer edge machines (visible as `pub(super)` inside
  `tkf_model`).
- `transducer/tkf92.rs` / `transducer/tkf92_alifritz.rs`: the two TKF92
  [`PairMachine`](crate::transducer::PairMachine) strategies (`InsertOnlyMachine`,
  `AlifritzMachine`), each building an
  [`EdgeMachine`](crate::transducer::EdgeMachine).
- `transducer/priors.rs`: `FragmentAwarePrior`, `FragmentLengthPrior`,
  `SeqLenPrior`, `ZeroPrior`, all returning `(base, start, step)` and reused by
  every composition (root prior and edge normaliser are the same trait).

## 9. Open questions / decisions

1. Unify `EdgeMachine` + `SequenceMachine` into one `Machine` type, or keep two
   concrete types behind a shared trait?
2. Norm as a `reweight` (0/1-step history; simple) vs. a product composition
   with an event automaton (arbitrary history; larger state)?
3. Silent states: require models to eliminate them, or add epsilon-closure
   (needed for H20)?
4. Root prior semantics: keep FragmentAware specific-fragmentation for the
   fixed-MASA likelihood and SeqLen/marginal for re-estimation, or unify on the
   marginal automaton?
5. Re-estimation scope: presence-only over existing columns first, or include
   v-only insertions (null state) and substitution-aware characters?
