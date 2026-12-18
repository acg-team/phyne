use std::ops::RangeInclusive;

use crate::evolutionary_models::FreqVector;
use crate::tree::Tree;
use crate::Result;

/// The valid range for a model parameter [min, max], inclusive.
pub type ParamRange = RangeInclusive<f64>;
/// Parameter is unbounded (i.e. can take any real value).
pub static PARAM_RANGE_UNBOUNDED: ParamRange = f64::MIN..=f64::MAX;
/// Parameter is strictly positive (i.e. greater than zero).
pub static PARAM_RANGE_POSITIVE: ParamRange = f64::EPSILON..=f64::MAX;
/// Parameter is non-negative (i.e. greater than or equal to zero).
pub static PARAM_RANGE_NON_NEGATIVE: ParamRange = 0.0..=f64::MAX;
/// Parameter is in the unit interval [0, 1], inclusive.
pub static PARAM_RANGE_UNIT_INTERVAL: ParamRange = 0.0..=1.0;
/// Parameter is in the unit interval (0, 1), exclusive.
pub static PARAM_RANGE_UNIT_INTERVAL_EXCLUSIVE: ParamRange = f64::EPSILON..=1.0 - f64::EPSILON;
/// Dummy parameter range for models without parameters.
pub static PARAM_RANGE_DUMMY: ParamRange = 0.0..=0.0;

/// A cost function that the tree optimisers can evaluate and update as the tree changes with a given alignment
/// and evolutionary model.
///
/// The `TreeSearchCost` trait is the interface between a concrete objective function (e.g. the phylogenetic
/// log-likelihood under a substitution model, PIP or TKF, or a parsimony score) and the optimisers that search over
/// trees:
/// - [TopologyOptimiser](crate::optimisers::topo_optimiser::TopologyOptimiser), together with tree moves such as NNI
///   or SPR, defined by [MoveOptimiser](crate::optimisers::move_optimiser::MoveOptimiser), goes through the move
///   locations in a random order, finds the best move at each location and applies it only if it strictly improves
///   [`cost`](Self::cost). After each pass over the locations it also runs a
///   [BranchOptimiser](crate::optimisers::blen_optimiser::BranchOptimiser) if
///   [`blen_optimisation`](Self::blen_optimisation) is `true`.
/// - [BranchOptimiser](crate::optimisers::blen_optimiser::BranchOptimiser) iterates through all branches (except the
///   root), optimises each branch length on its own with Brent's method, and keeps the new length only if it strictly
///   improves [`cost`](Self::cost).
///
/// An optimiser typically clones the implementor, calls [`update_tree`](Self::update_tree) with a candidate tree,
/// reads [`cost`](Self::cost), and keeps the candidate only if it is strictly better.
/// Implementors usually cache per-node intermediate results and recompute only the nodes for which the cache is
/// invalid.
///
/// Costs that marginalise over ancestral sequences (e.g., log-likelihood under a
/// [substitution model](crate::substitution_models::SubstitutionCost) or [PIP](crate::pip_model::PIPCost) require
/// only a leaf sequence alignment. However, costs that co-estimate
/// homology paths (e.g. [TKF](crate::tkf_model::TKFCost)) may change the ancestral sequence alignment, while the leaf
/// sequence alignment stays fixed.
///
/// Cost function compatibility with specific tree moves is defined by the
/// [`Compatible`](crate::optimisers::topo_optimiser::Compatible) trait. NNI moves are compatible with all cost
/// functions implemented in `Phyne`. SPR moves are compatible with substitution, PIP and parsimony cost functions,
/// but not with the TKF cost function.
///
/// The optimisers always **maximise** the cost.
pub trait TreeSearchCost {
    /// Returns the value of the cost function for the current tree, e.g. the log-likelihood of the alignment given the
    /// model and the tree.
    ///
    /// The optimisers maximise this value, so a score that should be minimised must be negated.
    /// Likelihoods and log-likelihoods are maximised as they are, while a parsimony score is minimised and has to be
    /// returned with a flipped sign.
    fn cost(&self) -> f64;

    /// Replaces the current tree with the given `tree` where the modified parts are marked as dirty.
    ///
    /// `tree` is expected to be a valid modification of the current tree (e.g. the result of an SPR or NNI move or a
    /// branch length change). Its dirty set (`tree.dirty`) contains the nodes whose subtree or branch length changed.
    /// This is not enforced by the trait, so passing a tree that is not a valid modification of the existing tree or
    /// a tree with a wrong dirty set can result in a stale or incorrect cost.
    ///
    /// Upon the next call to [`cost`](Self::cost), the implementor should use the `tree.dirty` information to update
    /// the affected cached values, ensure that any dependent values are also updated as necessary (e.g. cached
    /// conditional probabilities in the ancestral nodes not directly affected by the move), and clear the dirty set
    /// afterwards. For [TKF](crate::tkf_model::TKFCost) models, the ancestral alignment may also change when the tree
    /// is updated, for example, to ensure that Dollo's principle of at most one insertion per column is maintained.
    fn update_tree(&mut self, tree: Tree);

    /// Returns the tree that the cost is currently computed for.
    ///
    /// This is the tree that was most recently set with [`update_tree`](Self::update_tree) (or the initial tree).
    /// Optimisers clone it to build candidate trees.
    fn tree(&self) -> &Tree;

    /// Returns whether branch lengths are meaningful for this cost and should be optimised.
    ///
    /// When `true` (the default), the topology optimisers try to re-optimise a single branch length for a proposed
    /// tree move (the branch above the NNI node or the regrafted node for SPR), but only if the move alone did not
    /// improve the cost. They also run a full [BranchOptimiser](crate::optimisers::blen_optimiser::BranchOptimiser)
    /// after every pass over the tree, and keep its result only if it improves the cost. Costs that do not depend on
    /// branch lengths, such as the Dollo parsimony score, should return `false` to skip unnecessary work.
    /// [BranchOptimiser](crate::optimisers::blen_optimiser::BranchOptimiser) itself does not check this flag.
    fn blen_optimisation(&self) -> bool {
        true
    }
}

/// A cost function that the model optimisers can evaluate and update as the model parameters change with a given fixed
/// tree and alignment.
///
/// The `ModelSearchCost` trait is the interface between a concrete parametrised objective function (e.g. the
/// phylogenetic likelihood under a substitution model, PIP or TKF) and the optimiser that searches over the model
/// parameter space:
/// - [ModelOptimiser](crate::optimisers::model_optimiser::ModelOptimiser) proposes new parameter values and keeps
///   those that improve [`cost`](Self::cost).
///
/// An optimiser typically clones the implementor, calls [`set_param`](Self::set_param) with a candidate parameter
/// value, reads [`cost`](Self::cost), and keeps the new value only if the cost is not worse than the current one.
/// The parameters are optimised one at a time, in index order, within the range given by
/// [`param_range`](Self::param_range).
///
/// Before optimising the parameters, the optimiser calls [`set_freqs`](Self::set_freqs) at most once, depending on
/// whether equilibrium frequencies are fixed or need to be set. The frequencies are either left as they are or set to
/// [`empirical_freqs`](Self::empirical_freqs) without comparing costs; maximum likelihood estimation is not
/// implemented and falls back to the empirical frequencies.
///
/// Throughout this trait, `parameters` are the axes the search moves along. They may be the model parameters
/// themselves or combinations of them (e.g. ratios), which can
/// speed up optimisation if there are constraints between parameters.
///
/// The optimisers always **maximise** the cost.
pub trait ModelSearchCost {
    /// Returns the value of the cost function for the current model parameters, e.g. the log-likelihood of the
    /// alignment given the model and the tree.
    ///
    /// The optimisers maximise this value, so a score that should be minimised must be negated.
    /// Likelihoods and log-likelihoods are maximised as they are.
    fn cost(&self) -> f64;

    /// Returns the number of parameters/axes the model is optimised over, e.g. 1 (the transition/transversion ratio)
    /// for the K80 substitution model, 2 (insertion and deletion rates) for PIP with the WAG model.
    fn param_count(&self) -> usize;

    /// Returns a parameter value or a combination of parameter values (e.g. ratio or sum) by its index (`param_idx`).
    /// The index must be in the range `[0, param_count())`.
    fn param(&self, param_idx: usize) -> f64;

    /// Sets a parameter value or a combination of parameter values (e.g. ratio or sum) by its index (`param_idx`).
    /// The index must be in the range `[0, param_count())`.
    ///
    /// Returns an error if the model does not support the given parameter index value or the parameter value provided
    /// is invalid (e.g. negative for rates).
    fn set_param(&mut self, param_idx: usize, value: f64) -> Result<()>;

    /// Returns the valid range for a model parameter [min, max], inclusive, e.g. `[f64::EPSILON, f64::MAX]`
    /// ([`PARAM_RANGE_POSITIVE`]) for rates, by its index (`param_idx`). The index must be in the range
    /// `[0, param_count())`.
    ///
    /// The model optimiser searches between `min` and the smaller of `max` and 100 times the current parameter value.
    fn param_range(&self, param_idx: usize) -> ParamRange;

    /// Returns the equilibrium frequencies of the characters in the model.
    fn freqs(&self) -> &FreqVector;

    /// Sets the equilibrium frequencies of the characters in the model.
    ///
    /// Returns an error if the model does not support the given frequencies, e.g. unequal frequencies for JC69 or K80,
    /// or any frequencies for the TKF indel model.
    fn set_freqs(&mut self, freqs: FreqVector) -> Result<()>;

    /// Returns the empirical frequencies of the characters of the alignment that is associated with the cost.
    fn empirical_freqs(&self) -> FreqVector;
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod tests;
