//! TKF (Thorne-Kishino-Felsenstein) indel models for phylogenetic likelihood calculations.
//!
//! This module implements the TKF indel models, i.e. the single-residue [`TKF91IndelModel`]
//! and the fragment-based [`TKF92IndelModel`], both implementing the [`TKFModel`] trait.
//!
//! Calculating the likelihood while marginalizing over ancestral sequences, in particular
//! over the indel history, is exponential in the number of sequences. Therefore, the joint
//! probability of the leaf sequence alignment and the ancestral indel events, given the tree
//! and model parameters, is used as the objective function.
//! Such an indel history is represented by an [ancestral alignment](`AncestralAlignment`), for
//! example an [`MASA`](`crate::alignment::MASA`).
//! As a consequence, the indel events are co-estimated during [tree inference](`crate::optimisers::TreeSearchCost`).
//! Note that this module uses the [global fragments interpretation](`crate::tkf_model#global-fragmentation-interpretation`).
//!
//! The module provides:
//! - [`TKFIndelCost`] and [`TKFIndelCostBuilder`] to compute the indel likelihood of an
//!   ancestral alignment and a tree under a [`TKFModel`], without substitutions.
//! - [`TKFCost`] and [`TKFCostBuilder`] to combine a TKF indel model with a substitution
//!   model, yielding the full likelihood of an ancestral alignment under both processes.
//! - [`EdgeSeqsReestimator`] to re-estimate the ancestral gap/non-gap patterns
//!   (the indel history) under the maximum likelihood criterion.
//! - [`TKFIndelInf`] to infer the homology paths (ancestral gap/non-gap patterns) from
//!   an alignment of leaf sequences, optionally optimising the indel model parameters.
//! - The [`simulate_msa`] module to simulate ancestral alignments under the TKF models.
//!
//! # Global Fragmentation Interpretation
//!
//! The TKF models, which are originally described on a pair of sequences, can be extended to multiple
//! sequences and a tree that relates them. Models that use unbreakable and non-overlapping
//! fragments (like TKF92) can be interpreted in two ways: either the
//! fragments are local to each edge (see upcoming transducer implementation <https://github.com/acg-team/phyne/issues/242>),
//! or global to the whole tree. The latter is implemented in this module.
//!
//! # Examples
//!
//! ```rust
//! use phyne::alignment::{Alignment, AncestralAlignment, MASA, Sequences};
//! use phyne::optimisers::ModelSearchCost;
//! use phyne::substitution_models::{dna_models::GTR, SubstModel};
//! use phyne::tkf_model::{TKF92IndelModel, TKFCostBuilder};
//! use phyne::{record_wo_desc as record, tree};
//!
//! # use phyne::Result;
//! # fn main() -> Result<()> {
//! let tree = tree!("(((A1:2.0,B2:2.0)I3:0.3,C4:2.0)R5:1.0);");
//! let phylo = MASA::from_aligned_with_ancestral(
//!     Sequences::new(vec![
//!         record!("A1", b"--GTGGA---"),
//!         record!("B2", b"-------NNA"),
//!         record!("I3", b"--T-------"),
//!         record!("C4", b"AGG-------"),
//!         record!("R5", b"--A-------"),
//!     ])?,
//!     tree,
//! )?;
//! let subst_model = SubstModel::<GTR>::default();
//! let indel_model = TKF92IndelModel::new(&[0.4, 0.5, 0.8])?;
//! let cost = TKFCostBuilder::new(subst_model, indel_model, phylo).build()?;
//! assert!(cost.cost().is_finite());
//! # Ok(()) }
//! ```

use std::fmt::Display;

use crate::alignment::AncestralAlignment;
use crate::evolutionary_models::FreqVector;
use crate::optimisers::{ModelSearchCost, ParamRange, TreeSearchCost};
use crate::phylo_info::PhyloInfo;
use crate::substitution_models::{QMatrix, SubstModel, SubstitutionCost, SubstitutionCostBuilder};
use crate::tree::Tree;
use crate::{bail, Result};

#[doc(hidden)]
pub mod tkf91;
#[doc(inline)]
pub use tkf91::*;
#[doc(hidden)]
pub mod tkf92;
#[doc(inline)]
pub use tkf92::*;
#[doc(hidden)]
pub mod reestimate;
#[doc(inline)]
pub use reestimate::*;
#[doc(hidden)]
pub mod tkf_indel;
#[doc(inline)]
pub use tkf_indel::*;
pub mod simulate_msa;
pub use simulate_msa::*;
#[doc(hidden)]
pub mod indel_inf;
#[doc(inline)]
pub use indel_inf::*;

/// Combined cost of a [`TKFModel`] and a [`SubstModel`] for an
/// [ancestral alignment](`AncestralAlignment`) and a [tree](`Tree`).
///
/// The cost is the sum of the [`TKFIndelCost`] (indel process) and the
/// [`SubstitutionCost`] (substitution process). The indel cost requires an ancestral alignment
/// representing the indel history, while the substitution cost marginalizes over the ancestral
/// sequences.
///
/// Use [`TKFCostBuilder`] to construct it.
///
/// # Example
/// ```rust
/// use phyne::alignment::{Alignment, AncestralAlignment, MASA, Sequences};
/// use phyne::optimisers::ModelSearchCost;
/// use phyne::substitution_models::{dna_models::GTR, SubstModel};
/// use phyne::tkf_model::{TKF92IndelModel, TKFCostBuilder};
/// use phyne::{record_wo_desc as record, tree};
///
/// # use phyne::Result;
/// # fn main() -> Result<()> {
/// let tree = tree!("(((A1:2.0,B2:2.0)I3:0.3,C4:2.0)R5:1.0);");
/// let phylo = MASA::from_aligned_with_ancestral(
///     Sequences::new(vec![
///         record!("A1", b"--GTGGA---"),
///         record!("B2", b"-------NNA"),
///         record!("I3", b"--T-------"),
///         record!("C4", b"AGG-------"),
///         record!("R5", b"--A-------"),
///     ])?,
///     tree,
/// )?;
/// let subst_model = SubstModel::<GTR>::default();
/// let indel_model = TKF92IndelModel::new(&[0.4, 0.5, 0.8])?;
/// let cost = TKFCostBuilder::new(subst_model, indel_model, phylo).build()?;
/// assert!(cost.cost().is_finite());
/// # Ok(()) }
/// ```
#[derive(Clone, Debug)]
pub struct TKFCost<Q: QMatrix + Display, T: TKFModel, AA: AncestralAlignment> {
    // TODO: if we have just the sum of the two costs like this, we need to keep track of the
    // phylo (which is tree and alignment) twice, which might be too big of a downside, since the
    // cost is copied often. Alternatively we could implement the substitution cost inside the
    // tkf92 cost, which would duplicate some code.
    // See issue #152 https://github.com/acg-team/phyne/issues/152
    /// Cost of the indel process under the [`TKFModel`].
    indel_cost: TKFIndelCost<T, AA>,
    /// Cost of the substitution process under the substitution model.
    subst_cost: SubstitutionCost<Q, AA>,
}

impl<Q: QMatrix, T: TKFModel, AA: AncestralAlignment> Display for TKFCost<Q, T, AA> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} and {}",
            self.indel_cost.model, self.subst_cost.model.qmatrix
        )
    }
}

impl<Q: QMatrix, T: TKFModel, AA: AncestralAlignment> ModelSearchCost for TKFCost<Q, T, AA> {
    fn cost(&self) -> f64 {
        ModelSearchCost::cost(&self.subst_cost) + ModelSearchCost::cost(&self.indel_cost)
    }

    fn param_count(&self) -> usize {
        self.indel_cost.param_count() + self.subst_cost.param_count()
    }

    fn param(&self, idx: usize) -> f64 {
        let num_params_indel_model = self.indel_cost.param_count();
        if idx < num_params_indel_model {
            return self.indel_cost.param(idx);
        }
        let idx = idx - num_params_indel_model;
        self.subst_cost.param(idx)
    }

    fn set_param(&mut self, idx: usize, value: f64) {
        let num_params_indel_model = self.indel_cost.param_count();
        if idx < num_params_indel_model {
            self.indel_cost.set_param(idx, value);
            return;
        }
        let idx = idx - num_params_indel_model;
        self.subst_cost.set_param(idx, value);
    }

    fn param_range(&self, idx: usize) -> ParamRange {
        let num_params_indel_model = self.indel_cost.param_count();
        if idx < num_params_indel_model {
            return self.indel_cost.param_range(idx);
        }
        let idx = idx - num_params_indel_model;
        self.subst_cost.param_range(idx)
    }

    fn freqs(&self) -> &FreqVector {
        self.subst_cost.freqs()
    }

    fn set_freqs(&mut self, freqs: FreqVector) -> Result<()> {
        self.subst_cost.set_freqs(freqs)
    }

    fn empirical_freqs(&self) -> FreqVector {
        self.subst_cost.info.freqs()
    }
}

impl<Q: QMatrix, T: TKFModel, AA: AncestralAlignment> TreeSearchCost for TKFCost<Q, T, AA> {
    fn cost(&self) -> f64 {
        TreeSearchCost::cost(&self.subst_cost) + TreeSearchCost::cost(&self.indel_cost)
    }

    fn update_tree(&mut self, tree: Tree) {
        self.indel_cost.update_tree(tree.clone());
        self.subst_cost.update_tree(tree.clone());
    }

    fn tree(&self) -> &Tree {
        self.indel_cost.tree()
    }
}

impl<Q: QMatrix, T: TKFModel, AA: AncestralAlignment> TKFCost<Q, T, AA> {
    /// Returns a reference to the multiple ancestral sequence alignment.
    ///
    /// # Example
    /// ```rust
    /// use phyne::substitution_models::{SubstModel, dna_models::GTR};
    /// use phyne::alignment::{Alignment, AncestralAlignment, Sequences, MASA};
    /// use phyne::tkf_model::{TKF92IndelModel, TKFCostBuilder};
    /// use phyne::{tree, record_wo_desc as record};
    ///
    /// # use phyne::Result;
    /// # fn main() -> Result<()> {
    /// let tree = tree!("(((A1:2.0,B2:2.0)I3:0.3,C4:2.0)R5:1.0);");
    /// let phylo = MASA::from_aligned_with_ancestral(
    ///     Sequences::new(vec![
    ///         record!("A1", b"--GTGGA---"),
    ///         record!("B2", b"-------NNA"),
    ///         record!("I3", b"--T-------"),
    ///         record!("C4", b"AGG-------"),
    ///         record!("R5", b"--A-------"),
    ///     ])?,
    ///     tree,
    /// )?;
    /// let subst_model = SubstModel::<GTR>::default();
    /// let tkf_indel_model = TKF92IndelModel::new(&[0.4, 0.5, 0.8])?;
    /// let cost = TKFCostBuilder::new(subst_model, tkf_indel_model, phylo).build()?;
    /// assert_eq!(cost.masa().seqs().len(), 3);
    /// assert_eq!(cost.masa().ancestral_seqs().len(), 2);
    /// # Ok(()) }
    pub fn masa(&self) -> &impl AncestralAlignment {
        &self.indel_cost.phylo.msa
    }

    /// Returns the TKF blocks of the alignment, see [`TKFModel::get_blocks`].
    ///
    /// # Example
    /// ```rust
    /// use phyne::substitution_models::{SubstModel, dna_models::GTR};
    /// use phyne::alignment::{Alignment, AncestralAlignment, Sequences, MASA};
    /// use phyne::tkf_model::{TKFCostBuilder, TKF92IndelModel};
    /// use phyne::{tree, record_wo_desc as record};
    ///
    /// # use phyne::Result;
    /// # fn main() -> Result<()> {
    /// let tree = tree!("(((A1:2.0,B2:2.0)I3:0.3,C4:2.0)R5:1.0);");
    /// let phylo = MASA::from_aligned_with_ancestral(
    ///     Sequences::new(vec![
    ///         record!("A1", b"--GTGGA---"),
    ///         record!("B2", b"-------NNA"),
    ///         record!("I3", b"--T-------"),
    ///         record!("C4", b"AGG-------"),
    ///         record!("R5", b"--A-------"),
    ///     ])?,
    ///     tree,
    /// )?;
    /// let subst_model = SubstModel::<GTR>::default();
    /// let tkf_indel_model = TKF92IndelModel::new(&[0.4, 0.5, 0.8])?;
    /// let cost = TKFCostBuilder::new(subst_model, tkf_indel_model, phylo).build()?;
    /// // under the TKF92 model the blocks are the positions in the alignment where there is
    /// // a sequence that changes from gap to non-gap or vice versa (always including the last
    /// // position of the alignment).
    /// assert_eq!(cost.blocks(), vec![2, 3, 7, 10]);
    /// # Ok(()) }
    pub fn blocks(&self) -> Vec<usize> {
        self.indel_cost.model.get_blocks(&self.indel_cost.phylo.msa)
    }
}

/// Builder for [`TKFCost`], i.e., the combined TKF indel and substitution model cost of an
/// [ancestral alignment](`AncestralAlignment`) and a [tree](`Tree`).
///
/// # Example
/// ```rust
/// use phyne::alignment::{Alignment, AncestralAlignment, Sequences, MASA};
/// use phyne::optimisers::ModelSearchCost;
/// use phyne::substitution_models::{dna_models::GTR, SubstModel};
/// use phyne::tkf_model::{TKF92IndelModel, TKFCostBuilder};
/// use phyne::{record_wo_desc as record, tree};
///
/// # use phyne::Result;
/// # fn main() -> Result<()> {
/// let tree = tree!("(((A1:2.0,B2:2.0)I3:0.3,C4:2.0)R5:1.0);");
/// let phylo = MASA::from_aligned_with_ancestral(
///     Sequences::new(vec![
///         record!("A1", b"--GTGGA---"),
///         record!("B2", b"-------NNA"),
///         record!("I3", b"--T-------"),
///         record!("C4", b"AGG-------"),
///         record!("R5", b"--A-------"),
///     ])?,
///     tree,
/// )?;
/// let subst_model = SubstModel::<GTR>::default();
/// let tkf_indel_model = TKF92IndelModel::new(&[0.4, 0.5, 0.8])?;
/// let cost = TKFCostBuilder::new(subst_model, tkf_indel_model, phylo).build()?;
/// assert!(cost.cost().is_finite());
/// # Ok(()) }
/// ```
pub struct TKFCostBuilder<Q: QMatrix, T: TKFModel, AA: AncestralAlignment> {
    /// The substitution model used for the substitution part of the cost.
    subst_model: SubstModel<Q>,
    /// The TKF indel model used for the indel part of the cost.
    tkf_indel_model: T,
    /// The ancestral alignment and tree for which the cost is computed.
    phylo: PhyloInfo<AA>,
}

impl<Q: QMatrix, T: TKFModel, AA: AncestralAlignment> TKFCostBuilder<Q, T, AA> {
    /// Creates a new [`TKFCostBuilder`] from the given substitution model, TKF indel model,
    /// and ancestral alignment with its tree.
    pub fn new(subst_model: SubstModel<Q>, tkf_indel_model: T, phylo: PhyloInfo<AA>) -> Self {
        Self {
            subst_model,
            tkf_indel_model,
            phylo,
        }
    }

    /// Builds the [`TKFCost`] from the provided substitution and TKF indel models and the
    /// ancestral alignment.
    ///
    /// # Errors
    /// Bails if the alphabet of the ancestral alignment does not match the alphabet of the
    /// substitution model.
    pub fn build(self) -> Result<TKFCost<Q, T, AA>> {
        if self.phylo.msa.alphabet() != Q::alphabet() {
            bail!(Alphabet, "alphabet mismatch between model and alignment");
        }
        let indel_cost = TKFIndelCostBuilder::new(self.tkf_indel_model, self.phylo.clone()).build();
        let subst_cost = SubstitutionCostBuilder::new(self.subst_model, self.phylo).build()?;
        Ok(TKFCost {
            indel_cost,
            subst_cost,
        })
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod tests;

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod tkf92_fixed_fragmentation;

#[cfg(test)]
pub use tkf92_fixed_fragmentation::*;

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod tkf_numerical_tests;
