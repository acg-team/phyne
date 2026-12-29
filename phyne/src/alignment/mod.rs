//! Alignment module for handling sequences and alignments in phylogenetic analyses.
//!
//! This module provides the [`Sequences`] object for representing collections of sequences.
//! The sequence IDs must be unique within the collection.
//! The sequences stored in the object can be aligned or unaligned.
//!
//! Contains the [`Alignment`] and [`AncestralAlignment`] traits for representing and manipulating
//! sequence alignments with or without ancestral sequences.
//!
//! Additionally, provides the [`MSA`] struct that implements [`Alignment`] and the [`MASA`] struct that implements
//! [`AncestralAlignment`]. The [`MSA`] and [`MASA`] structs use [`Sequences`] to store the gapless sequence data
//! and [`Mapping`] to store the alignment information.
//!
//! Both [`MSA`] and [`MASA`] structures are usually coupled with a [`Tree`] that represents the phylogenetic
//! relationships among the sequences. Internally, the structures use tree node indices ([`NodeIdx`]) to associate
//! sequences with tree nodes for faster lookup. Consequently, all methods that return an alignment will return
//! [`PhyloInfo`] objects to maintain the association between sequences and tree nodes.
//!
//! Finally, this module includes the [`Aligner`] trait that can be implemented for sequence alignment algorithms.
//!
//! # Examples
//!
//! ```rust
//! use phyne::alignment::{Aligner, Alignment, Sequences, MSA};
//! use phyne::parsimony::ParsimonyAligner;
//! use phyne::phylo_info::PhyloInfo;
//! use phyne::{record, tree};
//!
//! # use phyne::Result;
//! # fn main() -> Result<()> {
//! let seqs = Sequences::new(vec![
//!         record!("A", None, b"AACT"),
//!         record!("B", None, b"AC"),
//!         record!("C", None, b"AACT"),
//!     ])?;
//! let tree = tree!("((A:1.0, B:1.0):1.0, C:2.0);");
//! let aligner = ParsimonyAligner::default();
//! let phylo_info: PhyloInfo<MSA> = aligner.align(seqs, tree)?;
//! let alignment = phylo_info.msa;
//! assert_eq!(alignment.seq_count(), 3);
//! assert!(alignment.len() >= 4);
//! # Ok(()) }
//! ```

use std::fmt::{Debug, Display};

use fixedbitset::FixedBitSet;
use hashbrown::{HashMap, HashSet};
use itertools::Itertools;
use log::warn;
use rand::{Rng, SeedableRng};

use crate::alphabets::{Alphabet, AMB_CHAR};
use crate::asr::AncestralSequenceReconstruction;
use crate::parsimony_presence_absence::ParsimonyPresenceAbsence;
use crate::phylo_info::{
    set_missing_tree_node_ids, validate_ancestor_ids, validate_ids_with_ancestors,
    validate_taxa_ids, PhyloInfo,
};
use crate::random::RandomGenerator;
use crate::tree::{NodeIdx, NodeIdx::Internal, NodeIdx::Leaf, Tree};
use crate::{align, aligned_seq, bail, bug, record, Result};

#[doc(hidden)]
pub mod sequences;
#[doc(inline)]
pub use sequences::*;
#[doc(hidden)]
pub mod aligner;
#[doc(inline)]
pub use aligner::*;

/// Represents an aligned position in a sequence. Used in [`Mapping`].
pub type Position = Option<usize>;
/// Represents a mapping of an ungapped sequence to its aligned positions in the alignment.
/// E.g. if the ungapped sequence is `AT` and the aligned sequence is `A--T-`, the `Mapping` would be
/// `[Some(0), None, None, Some(1), None]`.
pub type Mapping = Vec<Position>;
/// For an internal node of the tree, represents the pairwise alignment of the two sub MSAs that correspond to the two
/// children of that node.
pub type InternalAlignments = HashMap<NodeIdx, PairwiseAlignment>;
/// Represents the mapping of sequences for nodes in the tree as a `hashbrown::HashMap` where the key is the node index
/// (of type [`NodeIdx`], associated with a node in the [`Tree`] struct) and the value is the [`Mapping`] of the
/// sequence for that node.
pub type SeqMaps = HashMap<NodeIdx, Mapping>;

/// Translates a `Mapping` to a `FixedBitSet` where positions that are `Some` are set to `true`.
/// E.g. for the mapping `[Some(0), None, Some(1)]`, the resulting `FixedBitSet` will have bits `101`.
pub(crate) fn mapping_to_bits(mapping: &Mapping) -> FixedBitSet {
    let mut bits = FixedBitSet::with_capacity(mapping.len());
    for (i, pos) in mapping.iter().enumerate() {
        if pos.is_some() {
            bits.set(i, true);
        }
    }
    bits
}

/// Represents a pairwise alignment of two sequences or MSAs using [`Mapping`], which represents the
/// aligned positions of the sequences or MSAs.
/// Used in [`InternalAlignments`].
#[derive(Clone, Debug, PartialEq)]
pub struct PairwiseAlignment {
    /// [`Mapping`] of the first child sequence or MSA in the pairwise alignment.
    pub(crate) map_x: Mapping,
    /// [`Mapping`] of the second child sequence or MSA in the pairwise alignment.
    pub(crate) map_y: Mapping,
}

impl PairwiseAlignment {
    /// Creates a new `PairwiseAlignment` with the given mappings for the two sequences or MSAs.
    ///
    /// # Panics
    /// Panics if the lengths of the provided mappings are not equal.
    pub fn new(map_x: Mapping, map_y: Mapping) -> PairwiseAlignment {
        assert_eq!(
            map_x.len(),
            map_y.len(),
            "Mappings must have the same length"
        );
        PairwiseAlignment { map_x, map_y }
    }

    /// Returns the mapping of the first sequence or MSA in the pairwise alignment.
    pub fn map_x(&self) -> &Mapping {
        &self.map_x
    }

    /// Returns the mapping of the second sequence or MSA in the pairwise alignment.
    pub fn map_y(&self) -> &Mapping {
        &self.map_y
    }

    /// Returns the length of the pairwise alignment, which is the number of aligned positions.
    pub fn len(&self) -> usize {
        debug_assert_eq!(self.map_x.len(), self.map_y.len());
        self.map_x.len()
    }

    /// Checks if the pairwise alignment is empty (i.e. length is zero).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Represents an alignment of sequences that are associated with the leaves of a phylogenetic tree.
/// See also [`AncestralAlignment`].
#[allow(clippy::len_without_is_empty)]
pub trait Alignment: Display + Clone + Debug {
    /// Returns the alphabet of the sequences in the alignment.
    fn alphabet(&self) -> &'static Alphabet;

    /// Returns the sequences without gaps.
    fn seqs(&self) -> &Sequences;

    /// Returns the length of the alignment (number of columns).
    fn len(&self) -> usize;

    /// Returns the number of sequences in the alignment. Should be equal to the number of leaves in the tree.
    fn seq_count(&self) -> usize;

    /// Returns the [`Mapping`] of the leaf sequence corresponding to the given node index.
    fn leaf_map(&self, node: &NodeIdx) -> &Mapping;

    /// Returns the [`Mapping`]s of all leaves in the alignment as a [`SeqMaps`] (`HashMap` of node indices to
    /// mappings).
    fn leaf_maps(&self) -> &SeqMaps;

    /// Returns a map of all the [`PairwiseAlignment`]s at the internal nodes.
    fn internal_alignments(&self) -> &InternalAlignments;

    /// Checks if inputs are compatible, removes columns with only gaps and calls [`Self::from_aligned_unchecked`].
    ///
    /// The [`Tree`] object is consumed and stored together with the alignment as a [`PhyloInfo`] object.
    ///
    /// # Errors
    ///
    /// - bails if sequences are not aligned
    /// - bails if sequence IDs do not match the taxa IDs in the tree ([`validate_taxa_ids`])
    fn from_aligned(mut sequences: Sequences, tree: Tree) -> Result<PhyloInfo<Self>> {
        if !sequences.aligned {
            bail!(Alignment, "sequences must be aligned")
        }
        validate_taxa_ids(&tree, &sequences)?;
        sequences.remove_gap_cols();
        Ok(Self::from_aligned_unchecked(sequences, tree))
    }

    /// Constructs a [`PhyloInfo`] from aligned sequences and a phylogenetic tree. Is called by
    /// [`Alignment::from_aligned`]. The caller must ensure that the sequences are aligned, that the sequence IDs are
    /// unique, and that the sequence IDs match the taxa IDs in the tree.
    ///
    /// The [`Tree`] object is consumed and stored together with the alignment as a [`PhyloInfo`] object.
    fn from_aligned_unchecked(sequences: Sequences, tree: Tree) -> PhyloInfo<Self>;
}

/// Represents an alignment of sequences that are associated with all nodes of a phylogenetic tree,
/// i.e. both leaves (modern sequences) and internal nodes (ancestral sequences).
///
/// The default implementation of [`Alignment::from_aligned`] only ensures
/// prerequisites to build an alignment, not an ancestral alignment. Please overwrite this default
/// implementation and make sure to call [`Tree::node_ids_are_unique`] in addition to checks
/// your implementation requires.
pub trait AncestralAlignment: Alignment {
    /// Returns the ancestral sequences (sequences associated with internal nodes) without gaps.
    fn ancestral_seqs(&self) -> &Sequences;

    /// Returns the [`Mapping`] of the ancestral sequence corresponding to the given internal node index.
    fn ancestral_map(&self, node_idx: &NodeIdx) -> &Mapping;

    /// Returns the [`Mapping`]s of all ancestral sequences in the alignment as a [`SeqMaps`] (`HashMap` of node
    /// indices to mappings).
    fn ancestral_maps(&self) -> &SeqMaps;

    /// Updates the [`Mapping`] of the ancestral sequence associated with the given internal node by
    /// its node index. Is used by likelihood functions such as the [TKF models](`crate::tkf_model::TKFModel`) that
    /// co-estimate homology paths.
    fn update_ancestral_map(&mut self, node_idx: &NodeIdx, map: Mapping) -> Result<()>;

    /// Checks if inputs are compatible and calls [`Self::from_aligned_with_ancestral_unchecked`].
    /// Checks:
    /// - if sequences are aligned
    /// - if sequence IDs match the node IDs in the tree ([`validate_ids_with_ancestors`])
    /// - removes columns with only gaps ([`Sequences::remove_gap_cols`])
    ///
    /// The [`Tree`] object is consumed and stored together with the ancestral alignment as a [`PhyloInfo`] object, as
    /// the ancestral sequences are only meaningful in the context of the tree they were reconstructed on (ancestral
    /// sequences are associated with the internal nodes of the tree).
    ///
    /// Only overwrite this method if absolutely necessary. The default implementation
    /// ensures that prerequisites are met. Overwriting and not ensuring these checks
    /// may lead to unexpected panics or wrong results.
    fn from_aligned_with_ancestral(mut all_seqs: Sequences, tree: Tree) -> Result<PhyloInfo<Self>> {
        if !all_seqs.aligned {
            bail!(Alignment, "sequences must be aligned")
        }
        validate_ids_with_ancestors(&tree, &all_seqs)?;
        all_seqs.remove_gap_cols();
        let ancestral_alignment = Self::from_aligned_with_ancestral_unchecked(all_seqs, tree);
        warn_on_extinct_columns(&ancestral_alignment.msa);

        Ok(ancestral_alignment)
    }

    /// Constructs a [`PhyloInfo`] with ancestral sequences from aligned sequences and a
    /// phylogenetic tree. Is called by the default implementation of
    /// [`AncestralAlignment::from_aligned_with_ancestral`].
    ///
    /// The [`Tree`] object is consumed and stored together with the ancestral alignment as a [`PhyloInfo`] object, as
    /// the ancestral sequences are only meaningful in the context of the tree they were reconstructed on (ancestral
    /// sequences are associated with the internal nodes of the tree).
    fn from_aligned_with_ancestral_unchecked(all_seqs: Sequences, tree: Tree) -> PhyloInfo<Self>;

    /// Removes columns from the alignment where the ancestral character goes extinct, i.e. columns
    /// where all leaf sequences have a gap, updating all sequence mappings accordingly.
    /// Use [`surviving_columns_mask`] to inspect which columns survive before removal.
    fn remove_extinct_columns(&mut self);

    /// Constructs a [`PhyloInfo`] with ancestral sequences from a [`PhyloInfo`] with an [`Alignment`] and
    /// aligned ancestral sequences.
    /// Checks if inputs are compatible and calls [`Self::from_msa_with_ancestral_unchecked`].
    /// Checks:
    /// - if ancestral sequences have the same alphabet as the alignment
    /// - if ancestral sequences are aligned
    /// - if ancestral sequences have the same length as the alignment
    /// - if internal node IDs are set and match the ancestralsequence IDs ([`validate_ancestor_ids`])
    ///
    /// The [`PhyloInfo`] object (i.e., [`Tree`] and associated [`Alignment`]) is consumed, and stored together with
    /// the ancestral alignment as a resulting [`PhyloInfo`] object, as the ancestral sequences are only meaningful
    /// in the context of the tree they were reconstructed on (ancestral sequences are associated with the internal
    /// nodes of the tree).
    ///
    /// Only overwrite this method if absolutely necessary. The default implementation
    /// ensures that prerequisites are met. Overwriting and not ensuring these checks
    /// may lead to unexpected panics or wrong results.
    fn from_msa_with_ancestral(
        phylo: PhyloInfo<impl Alignment>,
        ancestral_seqs: Sequences,
    ) -> Result<PhyloInfo<Self>> {
        if ancestral_seqs.alphabet() != (phylo.msa.alphabet()) {
            bail!(
                AncestralAlignment,
                "ancestral sequences must have the same alphabet as the provided alignment"
            );
        }
        if !ancestral_seqs.aligned {
            bail!(AncestralAlignment, "ancestral sequences must be aligned")
        }
        if !ancestral_seqs
            .into_iter()
            .all(|r| r.seq().len() == phylo.msa.len())
        {
            bail!(
                AncestralAlignment,
                "ancestral sequences must have the same length as the provided alignment"
            );
        }
        validate_ancestor_ids(&phylo.tree, &ancestral_seqs)?;

        // No extinct leaf columns are allowed in the MSA, so no warning is necessary
        Ok(Self::from_msa_with_ancestral_unchecked(
            phylo,
            ancestral_seqs,
        ))
    }

    /// Constructs a [`PhyloInfo`] with ancestral sequences from a [`PhyloInfo`] with an [`Alignment`] and
    /// aligned ancestral sequences. Is called by the default implementation of
    /// [`AncestralAlignment::from_msa_with_ancestral`].
    ///
    /// The [`PhyloInfo`] object (i.e., [`Tree`] and associated [`Alignment`]) is consumed, and stored together with
    /// the ancestral alignment as a resulting [`PhyloInfo`] object, as the ancestral sequences are only meaningful
    /// in the context of the tree they were reconstructed on (ancestral sequences are associated with the internal
    /// nodes of the tree).
    fn from_msa_with_ancestral_unchecked(
        phylo: PhyloInfo<impl Alignment>,
        ancestral_seqs: Sequences,
    ) -> PhyloInfo<Self>;
}

/// Returns a [`FixedBitSet`] mask over alignment columns indicating which do not go extinct.
///
/// See also [`AncestralAlignment::remove_extinct_columns`].
///
/// # Example
/// ```
/// use phyne::alignment::{surviving_columns_mask, Alignment, AncestralAlignment, MASA, Sequences};
/// use phyne::{record, tree};
/// # use phyne::Result;
///
/// # fn main() -> Result<()> {
/// let tree = tree!("(((A0:1.0,B1:1.0)I1:1.0,C2:1.0)I2:1.0);");
/// let seqs = Sequences::new(vec![
///     record!("A0", Some("A0 sequence"), b"--T"),
///     record!("B1", Some("B1 sequence"), b"--T"),
///     record!("C2", Some("C2 sequence"), b"-C-"),
///     record!("I1", Some("I1 sequence"), b"A-T"),
///     record!("I2", Some("I2 sequence"), b"A-T"),
/// ])?;
/// let phylo = MASA::from_aligned_with_ancestral(seqs, tree)?;
///
/// // column 0 only has characters in the ancestral sequences and thus goes extinct
/// // columns 1 and 2 survive, so the mask has set bits at indices 1 and 2
/// assert_eq!(surviving_columns_mask(&phylo.msa).ones().collect::<Vec<_>>(), vec![1, 2]);
/// # Ok(()) }
/// ```
pub fn surviving_columns_mask(ancestral_alignment: &impl AncestralAlignment) -> FixedBitSet {
    let mut surviving = FixedBitSet::with_capacity(ancestral_alignment.len());
    for map in ancestral_alignment.leaf_maps().values() {
        for (col_idx, site) in map.iter().enumerate() {
            if site.is_some() {
                surviving.insert(col_idx);
            }
        }
    }
    surviving
}

/// Represents a multiple sequence alignment (MSA) with associated leaf mappings and internal alignments.
///
/// This structure stores the sequences and their corresponding mappings for leaf nodes, as well as the internal
/// alignments and a mapping from node indices in the tree to sequence IDs.
/// Only valid for phylogenetic inference in the context of the corresponding phylogenetic tree and should always
/// be stored with it as a [`PhyloInfo`] instance.
#[derive(Debug, Clone)]
pub struct MSA {
    /// The gapless sequences corresponding to the leaf nodes in the phylogenetic tree.
    seqs: Sequences,
    /// The `[Mapping]`s of leaf node sequences to their positions in the alignment (gap or character).
    leaf_maps: SeqMaps,
    /// The `[PairwiseAlignment]`s corresponding to internal nodes in the tree, mapping the sequences or alignments of
    /// the child nodes to gap/non-gap positions.
    internal_alignments: InternalAlignments,
    /// The mapping from node indices in the tree to sequence IDs for faster sequence lookup.
    idx_to_id: Vec<String>,
}

impl Display for MSA {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut aligned_records = Vec::with_capacity(self.seqs.len());
        for (node_idx, seq_map) in &self.leaf_maps {
            let id = &self.idx_to_id[usize::from(node_idx)];
            let record = self.seqs.record_by_id(id);
            let aligned_seq = aligned_seq!(seq_map, record.seq());
            aligned_records.push(record!(id, record.desc(), &aligned_seq));
        }
        write!(
            f,
            "{}",
            Sequences::with_alphabet_unchecked(aligned_records, self.seqs.alphabet())
        )
    }
}

impl MSA {
    /// Stacks two mappings into a single mapping for the MSA.
    ///
    /// This function takes two mappings, and returns a new mapping where gaps in both input mappings are represented
    /// as `None`, and positions that are present in either mapping are counted as a character in the resulting
    /// mapping.
    ///
    /// The mappings should be of equal length.
    ///
    /// E.g. for a `map_x = [None, Some(0), None, Some(1)]` and `map_y = [None, None, Some(0), Some(1)]`, the
    /// resulting stacked map will be `[None, Some(0), Some(1), Some(2)]`.
    fn stack_maps(map_x: &Mapping, map_y: &Mapping) -> Mapping {
        assert_eq!(map_x.len(), map_y.len());
        let mut map = Vec::with_capacity(map_x.len());
        let mut ind = 0usize;
        for (x, y) in map_x.iter().zip(map_y.iter()) {
            if x.is_none() && y.is_none() {
                map.push(None);
            } else {
                map.push(Some(ind));
                ind += 1;
            }
        }
        map
    }

    /// Clears columns in the MSA where both input mappings have gaps.
    ///
    /// The mappings should be of equal length.
    ///
    /// This function takes two [`Mapping`]s, and returns a [`PairwiseAlignment`] where columns that are gaps in both
    /// input mappings are removed.
    fn clear_common_gaps(map_x: &Mapping, map_y: &Mapping) -> PairwiseAlignment {
        assert_eq!(map_x.len(), map_y.len());
        let mut upd_map_x = Vec::with_capacity(map_x.len());
        let mut upd_map_y = Vec::with_capacity(map_x.len());
        for (x, y) in map_x.iter().zip(map_y.iter()) {
            if x.is_some() || y.is_some() {
                upd_map_x.push(*x);
                upd_map_y.push(*y);
            }
        }
        PairwiseAlignment::new(upd_map_x, upd_map_y)
    }
}

impl Alignment for MSA {
    /// Returns the alphabet of the MSA.
    ///
    /// # Example
    /// ```
    /// use phyne::alignment::{Alignment, MSA, Sequences};
    /// use phyne::alphabets::Alphabet;
    /// use phyne::{record, tree};
    /// # use phyne::Result;
    ///
    /// # fn main() -> Result<()> {
    /// let tree = tree!("(((A0:1.0,B1:1.0):1.0,C2:1.0):1.0);");
    /// let seqs = Sequences::with_alphabet(vec![
    ///     record!("A0", Some("A0 sequence"), b"AAAA"),
    ///     record!("B1", Some("B1 sequence"), b"---A"),
    ///     record!("C2", Some("C2 sequence"), b"AA--"),
    /// ], Alphabet::dna())?;
    /// let phylo = MSA::from_aligned(seqs, tree)?;
    /// assert_eq!(phylo.msa.alphabet(), Alphabet::dna());
    /// # Ok(()) }
    ///
    fn alphabet(&self) -> &'static Alphabet {
        self.seqs.alphabet()
    }

    fn seqs(&self) -> &Sequences {
        &self.seqs
    }

    /// Returns the length of the MSA, i.e. the number of sites/columns.
    ///
    /// # Example
    /// ```
    /// use phyne::alignment::{Alignment, MSA, Sequences};
    /// use phyne::{record, tree};
    /// # use phyne::Result;
    ///
    /// # fn main() -> Result<()> {
    /// let tree = tree!("(((A0:1.0,B1:1.0):1.0,C2:1.0):1.0);");
    /// let seqs = Sequences::new(vec![
    ///     record!("A0", Some("A0 sequence"), b"AAAA"),
    ///     record!("B1", Some("B1 sequence"), b"---A"),
    ///     record!("C2", Some("C2 sequence"), b"AA--"),
    /// ])?;
    /// let phylo = MSA::from_aligned(seqs, tree)?;
    /// assert_eq!(phylo.msa.len(), 4);
    /// # Ok(()) }
    /// ```
    #[allow(clippy::len_without_is_empty)]
    fn len(&self) -> usize {
        self.leaf_maps
            .values()
            .next()
            .map(|map| map.len())
            .unwrap_or(0)
    }

    /// Returns the number of sequences in the MSA, i.e. the number of rows.
    ///
    /// # Example
    /// ```
    /// use phyne::alignment::{Alignment, MSA, Sequences};
    /// use phyne::{record, tree};
    /// # use phyne::Result;
    ///
    /// # fn main() -> Result<()> {
    /// let tree = tree!("(((A0:1.0,B1:1.0):1.0,C2:1.0):1.0);");
    /// let seqs = Sequences::new(vec![
    ///     record!("A0", Some("A0 sequence"), b"AAAA"),
    ///     record!("B1", Some("B1 sequence"), b"---A"),
    ///     record!("C2", Some("C2 sequence"), b"AA--"),
    /// ])?;
    /// let phylo = MSA::from_aligned(seqs, tree)?;
    /// assert_eq!(phylo.msa.seq_count(), 3);
    /// # Ok(()) }
    /// ```
    fn seq_count(&self) -> usize {
        self.leaf_maps.len()
    }

    fn leaf_map(&self, node: &NodeIdx) -> &Mapping {
        self.leaf_maps.get(node).unwrap()
    }

    fn leaf_maps(&self) -> &SeqMaps {
        &self.leaf_maps
    }

    fn internal_alignments(&self) -> &InternalAlignments {
        &self.internal_alignments
    }

    /// Constructs a [`PhyloInfo`] from aligned sequences and a phylogenetic tree without
    /// performing any checks.
    ///
    /// # Example
    /// ```
    /// use phyne::alignment::{Alignment, MSA, Sequences};
    /// use phyne::{record, tree};
    ///
    /// # use phyne::Result;
    /// # fn main() -> Result<()> {
    /// let tree = tree!("(((A0:1.0,B1:1.0):1.0,C2:1.0):1.0);");
    /// let seqs = Sequences::new(vec![
    ///     record!("A0", Some("A0 sequence"), b"AAAA"),
    ///     record!("B1", Some("B1 sequence"), b"---A"),
    ///     record!("C2", Some("C2 sequence"), b"AA--"),
    /// ])?;
    /// let phylo = MSA::from_aligned_unchecked(seqs.clone(), tree);
    /// let aligned_seqs = phylo.compile_alignment(None)?;
    /// assert_eq!(aligned_seqs, seqs);
    /// # Ok(()) }
    /// ```
    fn from_aligned_unchecked(seqs: Sequences, tree: Tree) -> PhyloInfo<MSA> {
        let mut stack = HashMap::<NodeIdx, Mapping>::with_capacity(tree.len());
        let mut internal_alignments = InternalAlignments::with_capacity(tree.n);
        let mut idx_to_id = vec![String::new(); tree.len()];
        for node_idx in tree.postorder() {
            match node_idx {
                Internal(_) => {
                    let childs = tree.children(node_idx);
                    let map_x = stack[&childs[0]].clone();
                    let map_y = stack[&childs[1]].clone();
                    stack.insert(*node_idx, Self::stack_maps(&map_x, &map_y));
                    internal_alignments.insert(*node_idx, Self::clear_common_gaps(&map_x, &map_y));
                }
                Leaf(_) => {
                    let seq = seqs.record_by_id(tree.node_id(node_idx)).seq();
                    stack.insert(*node_idx, align!(seq).clone());
                    idx_to_id[usize::from(node_idx)] = tree.node_id(node_idx).to_string();
                }
            }
        }
        let leaf_maps = stack
            .iter()
            .filter_map(|(idx, map)| match idx {
                Leaf(_) => Some((*idx, map.clone())),
                _ => None,
            })
            .collect();

        let seqs = seqs.into_gapless();
        PhyloInfo {
            msa: MSA {
                seqs,
                leaf_maps,
                internal_alignments,
                idx_to_id,
            },
            tree,
        }
    }
}

/// Represents a multiple ancestral sequence alignment (MASA) with associated leaf mappings and ancestral mappings.
///
/// This structure stores the sequences and their corresponding mappings for all tree nodes and a mapping from node
/// indices in the tree to sequence IDs. Only valid for phylogenetic inference in the context of the corresponding
/// phylogenetic tree and should always be stored with it as a [`PhyloInfo`] instance.
#[derive(Debug, Clone)]
pub struct MASA {
    /// The gapless sequences corresponding to the leaf nodes in the phylogenetic tree.
    leaf_seqs: Sequences,
    /// The gapless sequences corresponding to the internal/ancestral nodes in the phylogenetic tree.
    ancestral_seqs: Sequences,
    /// The `[Mapping]`s of leaf node sequences to their positions in the alignment (gap or character).
    leaf_maps: SeqMaps,
    /// The `[Mapping]`s of internal/ancestral node sequences to their positions in the alignment (gap or character).
    ancestral_maps: SeqMaps,
    /// The `[PairwiseAlignment]`s corresponding to internal nodes in the tree, mapping the sequences or alignments of
    /// the child nodes to gap/non-gap positions.
    // TODO: this needs to be implemented
    //       see issue #150 https://github.com/acg-team/phyne/issues/150
    internal_alignments: InternalAlignments,
    /// The mapping from node indices in the tree to sequence IDs for faster sequence lookup.
    idx_to_id: Vec<String>,
}

impl Display for MASA {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let both_maps = self.leaf_maps.iter().chain(self.ancestral_maps.iter());
        // sort by node id
        let both_maps = both_maps.sorted_by(|(node_idx_a, _), (node_idx_b, _)| {
            self.idx_to_id[usize::from(*node_idx_a)].cmp(&self.idx_to_id[usize::from(*node_idx_b)])
        });
        for (node_idx, seq_map) in both_maps {
            let id = &self.idx_to_id[usize::from(node_idx)];
            let record = match node_idx {
                Internal(_) => self.ancestral_seqs.record_by_id(id),
                Leaf(_) => self.leaf_seqs.record_by_id(id),
            };
            let aligned_seq = aligned_seq!(seq_map, record.seq());
            write!(f, "{}", record!(id, record.desc(), &aligned_seq))?;
        }
        Ok(())
    }
}

impl Alignment for MASA {
    fn alphabet(&self) -> &'static Alphabet {
        self.leaf_seqs.alphabet()
    }

    fn seqs(&self) -> &Sequences {
        &self.leaf_seqs
    }

    /// Returns the length of the MSA, i.e. the number of sites/columns.
    #[allow(clippy::len_without_is_empty)]
    fn len(&self) -> usize {
        self.leaf_maps
            .values()
            .next()
            .map(|map| map.len())
            .unwrap_or(0)
    }

    fn seq_count(&self) -> usize {
        self.leaf_maps.len()
    }

    fn leaf_map(&self, node: &NodeIdx) -> &Mapping {
        self.leaf_maps.get(node).unwrap()
    }

    fn leaf_maps(&self) -> &SeqMaps {
        &self.leaf_maps
    }

    /// Returns a map of all the [`PairwiseAlignment`]s at the internal nodes.
    ///
    /// Currently returns an empty map because the internal alignments for `MASA` are not implemented (see issue #150
    /// <https://github.com/acg-team/phyne/issues/150>).
    fn internal_alignments(&self) -> &InternalAlignments {
        &self.internal_alignments
    }

    /// Constructs a [`PhyloInfo`] from aligned leaf sequences and a phylogenetic tree, inferring
    /// ancestral sequences using the ASR method [`ParsimonyPresenceAbsence`].
    ///
    /// # Example
    /// ```
    /// use phyne::alignment::{Alignment, AncestralAlignment, MASA, Sequences};
    /// use phyne::phylo_info::PhyloInfo;
    /// use phyne::{record, tree};
    /// # use phyne::Result;
    ///
    /// # fn main() -> Result<()> {
    /// let tree = tree!("(((A0:1.0,B1:1.0)I1:1.0,C2:1.0)I2:1.0);");
    /// let seqs = Sequences::new(vec![
    ///     record!("A0", Some("A0 sequence"), b"AAAA"),
    ///     record!("B1", Some("B1 sequence"), b"---A"),
    ///     record!("C2", Some("C2 sequence"), b"AA--"),
    /// ])?;
    /// let phylo = MASA::from_aligned(seqs.clone(), tree)?;
    /// let aligned_seqs = phylo.compile_alignment(None)?;
    ///
    /// // checking leaf sequences
    /// assert_eq!(aligned_seqs, seqs);
    /// // checking ancestral sequences
    /// let root_seq = phylo.msa.ancestral_seqs().record_by_id("I2").seq();
    /// let root_seq = String::from_utf8_lossy(root_seq);
    /// assert_eq!(root_seq, "XX");
    /// let root_map = phylo.msa.ancestral_map(&phylo.tree.root);
    /// assert_eq!(root_map, &vec![Some(0), Some(1), None, None]);
    /// // Ancestral sequences are inferred by (hard coded) ParsimonyPresenceAbsence.
    /// // Alternatively, you may call MSA::from_aligned and then call ASR on that.
    /// let i1_seq = phylo.msa.ancestral_seqs().record_by_id("I1").seq();
    /// let i1_seq = String::from_utf8_lossy(i1_seq);
    /// assert_eq!(i1_seq, "XXX");
    /// let i1_map = phylo.msa.ancestral_map(&phylo.tree.by_id("I1").idx);
    /// assert_eq!(i1_map, &vec![Some(0), Some(1), None, Some(2)]);
    /// // or use the align_seq macro to test seq and map at the same time
    /// # Ok(()) }
    /// ```
    fn from_aligned(sequences: Sequences, mut tree: Tree) -> Result<PhyloInfo<Self>> {
        set_missing_tree_node_ids(&mut tree)?;
        let phylo = MSA::from_aligned(sequences, tree)?;
        // TODO: Do the internal_alignments, built in the line above, conform with adding ancestral seqs?
        //       see also from_aligned_with_ancestral
        //       See issue #150 https://github.com/acg-team/phyne/issues/150
        // If the user wants to use a different ASR method to build the MASA, they can call
        // MSA::from_aligned and then call their desired ASR method on the MSA.
        let asr = ParsimonyPresenceAbsence {};
        asr.reconstruct_ancestral_seqs(phylo)
    }

    /// Constructs a [`PhyloInfo`] from aligned leaf sequences and a phylogenetic tree, inferring
    /// ancestral sequences using the ASR method [`ParsimonyPresenceAbsence`]. Does not perform any
    /// checks on the inputs.
    fn from_aligned_unchecked(sequences: Sequences, tree: Tree) -> PhyloInfo<Self> {
        let phylo = MSA::from_aligned_unchecked(sequences, tree);
        // TODO: do the internal alignments, built in the above line, conform with adding ancestral seqs?
        //       see also from_aligned_with_ancestral
        //       See issue #150 https://github.com/acg-team/phyne/issues/150
        // If the user wants to use a different ASR method to build the MASA, they can call
        // MSA::from_aligned and then call their desired ASR method on the MSA.
        let asr = ParsimonyPresenceAbsence {};
        asr.reconstruct_ancestral_seqs_unchecked(phylo)
    }
}

impl AncestralAlignment for MASA {
    fn ancestral_seqs(&self) -> &Sequences {
        &self.ancestral_seqs
    }

    fn ancestral_map(&self, node: &NodeIdx) -> &Mapping {
        self.ancestral_maps.get(node).unwrap()
    }

    fn ancestral_maps(&self) -> &SeqMaps {
        &self.ancestral_maps
    }

    /// This is needed because with the [TKF models](`crate::tkf_model::TKFModel`),
    /// we need to [re-estimate](`crate::tkf_model::reestimate::EdgeSeqsReestimator::reestimate`)
    /// the ancestral maps after a [tree move](crate::optimisers::TreeSearchCost::update_tree) was applied.
    /// Iterating through the aligned sequence (i.e., the old and new mappings), if the
    /// presence of a character is maintained the actual character from the old sequence is
    /// taken. If a character is newly introduced (i.e., was a gap before), an ambiguous
    /// character is inserted.
    fn update_ancestral_map(&mut self, node_idx: &NodeIdx, map: Mapping) -> Result<()> {
        if map.len() != self.len() {
            bail!(
                AncestralAlignment,
                "Mapping length {} does not match MSA length {}",
                map.len(),
                self.len()
            );
        }
        if self.ancestral_maps.get(node_idx).is_some() {
            self.update_ancestral_map_unchecked(node_idx, map);
            Ok(())
        } else {
            match node_idx {
                Internal(_) => bail!(
                    AncestralAlignment,
                    "{node_idx} is not a valid internal node in the tree"
                ),
                Leaf(_) => bail!(
                    AncestralAlignment,
                    "ancestral map cannot be set for a leaf node like {node_idx}"
                ),
            }
        }
    }

    /// See [`AncestralAlignment::from_aligned_with_ancestral_unchecked`] for more details.
    ///
    /// # Example
    /// ```
    /// use phyne::alignment::{Alignment, AncestralAlignment, MASA, Sequences};
    /// use phyne::{record, tree};
    /// # use phyne::Result;
    ///
    /// # fn main() -> Result<()> {
    /// let tree = tree!("(((A0:1.0,B1:1.0)I1:1.0,C2:1.0)I2:1.0);");
    /// let seqs = Sequences::new(vec![
    ///     record!("A0", Some("A0 sequence"), b"AG-T"),
    ///     record!("B1", Some("B1 sequence"), b"---T"),
    ///     record!("C2", Some("C2 sequence"), b"AC--"),
    ///     record!("I1", Some("I1 sequence"), b"AA-A"),
    ///     record!("I2", Some("I2 sequence"), b"ACGT"),
    /// ])?;
    /// let phylo = MASA::from_aligned_with_ancestral_unchecked(seqs.clone(), tree);
    ///
    /// assert_eq!(phylo.msa.seqs().len(), 3);
    /// assert_eq!(phylo.msa.ancestral_seqs().len(), 2);
    /// # Ok(()) }
    /// ```
    fn from_aligned_with_ancestral_unchecked(all_seqs: Sequences, tree: Tree) -> PhyloInfo<MASA> {
        let mut leaf_maps = HashMap::<NodeIdx, Mapping>::with_capacity(tree.n);
        let mut ancestral_maps = HashMap::<NodeIdx, Mapping>::with_capacity(tree.len() - tree.n);
        let mut leaf_records = Vec::with_capacity(tree.n);
        let mut ancestral_records = Vec::with_capacity(tree.len() - tree.n);
        let mut idx_to_id = vec![String::new(); tree.len()];
        for node_idx in tree.postorder() {
            let record = all_seqs.record_by_id(tree.node_id(node_idx));
            let mapping = align!(record.seq());
            match node_idx {
                Internal(_) => {
                    ancestral_maps.insert(*node_idx, mapping);
                    ancestral_records.push(record.clone());
                }
                Leaf(_) => {
                    leaf_maps.insert(*node_idx, mapping);
                    leaf_records.push(record.clone());
                }
            };
            idx_to_id[usize::from(node_idx)] = record.id().to_string();
        }
        let leaf_seqs = Sequences {
            s: leaf_records,
            aligned: true,
            alphabet: all_seqs.alphabet,
        };
        let leaf_seqs = leaf_seqs.into_gapless();
        let ancestral_seqs = Sequences {
            s: ancestral_records,
            aligned: true,
            alphabet: all_seqs.alphabet,
        };
        let ancestral_seqs = ancestral_seqs.into_gapless();

        // TODO: internal_alignments still missing. How do they work if there are seqs at internal nodes?
        //       see also MASA::from_aligned
        //       See issue #150 https://github.com/acg-team/phyne/issues/150
        PhyloInfo {
            msa: MASA {
                leaf_seqs,
                ancestral_seqs,
                leaf_maps,
                ancestral_maps,
                idx_to_id,
                internal_alignments: HashMap::<NodeIdx, PairwiseAlignment>::new(),
            },
            tree,
        }
    }

    /// Removes alignment columns where the ancestral character has gone extinct, i.e. columns
    /// where every leaf sequence has a gap.
    ///
    /// # Example
    /// ```
    /// use phyne::alignment::{Alignment, AncestralAlignment, MASA, Sequences};
    /// use phyne::{aligned_seq, record_wo_desc, tree};
    /// # use phyne::Result;
    ///
    /// # fn main() -> Result<()> {
    /// let tree = tree!("((A:1.0,B:1.0)I:1.0,C:1.0)R:1.0;");
    /// let records = vec![
    ///     record_wo_desc!("A", b"A--T--"),
    ///     record_wo_desc!("B", b"C-CT--"),
    ///     record_wo_desc!("C", b"G-CT-G"),
    ///     record_wo_desc!("I", b"T-CTAG"),
    ///     record_wo_desc!("R", b"AAATGG"),
    /// ];
    /// let mut phylo = MASA::from_aligned_with_ancestral(Sequences::new(records)?, tree)?;
    ///
    /// assert_eq!(phylo.msa.len(), 6);
    ///
    /// // remove the two columns (indices 1 and 4) that go extinct in all leaves
    /// phylo.msa.remove_extinct_columns();
    /// assert_eq!(phylo.msa.len(), 4);
    ///
    /// let seqA = phylo.msa.seqs().record_by_id("A").seq();
    /// let mappingA = phylo.msa.leaf_map(&phylo.tree.by_id("A").idx);
    /// assert_eq!(aligned_seq!(mappingA, seqA), b"A-T-");
    /// # Ok(()) }
    /// ```
    fn remove_extinct_columns(&mut self) {
        // Determine columns where the ancestral character did not go extinct
        let keep_cols = surviving_columns_mask(self);
        // If no character goes extinct, we don't have to update the alignment
        if keep_cols.is_full() {
            return;
        }
        if keep_cols.is_clear() {
            warn!(
                "All columns go extinct in all leaf sequences. \
                The resulting alignment after this call to remove_extinct_columns() will be empty."
            );
        }

        // Remove the columns that go extinct from all mappings and all sequences
        for (node_idx, map) in self
            .leaf_maps
            .iter_mut()
            .chain(self.ancestral_maps.iter_mut())
        {
            let node_id = &self.idx_to_id[usize::from(*node_idx)];
            let original_record = match node_idx {
                Internal(_) => self.ancestral_seqs.record_by_id(node_id),
                Leaf(_) => self.leaf_seqs.record_by_id(node_id),
            };
            let original_seq = original_record.seq();

            let mut new_seq = Vec::with_capacity(original_seq.len());
            let mut new_map_vec = Vec::with_capacity(keep_cols.count_ones(..));

            for col_idx in keep_cols.ones() {
                if let Some(pos) = map[col_idx] {
                    new_map_vec.push(Some(new_seq.len()));
                    new_seq.push(original_seq[pos]);
                } else {
                    new_map_vec.push(None);
                }
            }

            *map = new_map_vec;
            let new_record = record!(node_id, original_record.desc(), &new_seq);
            match node_idx {
                Internal(_) => self.ancestral_seqs.update_record(node_id, new_record),
                Leaf(_) => self.leaf_seqs.update_record(node_id, new_record),
            }
            .unwrap_or_else(|e| bug!("updating record failed", e));
        }
    }

    /// See [`AncestralAlignment::from_msa_with_ancestral_unchecked`] for more details.
    ///
    /// # Example
    /// ```
    /// use phyne::alignment::{Alignment, AncestralAlignment, Sequences, MASA, MSA};
    /// use phyne::{record, tree};
    /// # use phyne::Result;
    ///
    /// # fn main() -> Result<()> {
    /// let tree = tree!("(((A0:1.0,B1:1.0)I1:1.0,C2:1.0)I2:1.0);");
    /// let seqs = Sequences::new(vec![
    ///     record!("A0", Some("A0 sequence"), b"AG-T"),
    ///     record!("B1", Some("B1 sequence"), b"---T"),
    ///     record!("C2", Some("C2 sequence"), b"AC--"),
    /// ])?;
    /// let ancestral_seqs = Sequences::new(vec![
    ///     record!("I1", Some("I1 sequence"), b"AA-A"),
    ///     record!("I2", Some("I2 sequence"), b"ACGT"),
    /// ])?;
    /// let phylo = MSA::from_aligned(seqs.clone(), tree)?;
    /// let phylo = MASA::from_msa_with_ancestral_unchecked(phylo, ancestral_seqs.clone());
    ///
    /// assert_eq!(phylo.msa.seqs(), &seqs.into_gapless());
    /// assert_eq!(phylo.msa.ancestral_seqs(), &ancestral_seqs.into_gapless());
    /// # Ok(()) }
    /// ```
    fn from_msa_with_ancestral_unchecked(
        phylo: PhyloInfo<impl Alignment>,
        ancestral_seqs: Sequences,
    ) -> PhyloInfo<Self> {
        let tree = &phylo.tree;

        let mut ancestral_maps = HashMap::<NodeIdx, Mapping>::with_capacity(tree.len() - tree.n);
        let mut idx_to_id = vec![String::new(); tree.len()];

        for node_idx in tree.postorder() {
            let id = tree.node_id(node_idx);
            idx_to_id[usize::from(node_idx)] = id.to_string();
            match node_idx {
                Internal(_) => {
                    let record = ancestral_seqs.record_by_id(id);
                    let mapping = align!(record.seq());
                    ancestral_maps.insert(*node_idx, mapping);
                }
                Leaf(_) => {}
            };
        }

        let ancestral_seqs = ancestral_seqs.into_gapless();

        let masa = MASA {
            leaf_seqs: phylo.msa.seqs().clone(),
            leaf_maps: phylo.msa.leaf_maps().clone(),
            ancestral_seqs,
            ancestral_maps,
            idx_to_id,
            internal_alignments: HashMap::<NodeIdx, PairwiseAlignment>::new(),
        };

        PhyloInfo {
            msa: masa,
            tree: phylo.tree,
        }
    }
}

impl MASA {
    /// This is needed because with the [TKF models](`crate::tkf_model::TKFModel`),
    /// we need to [re-estimate](`crate::tkf_model::reestimate::EdgeSeqsReestimator::reestimate`)
    /// the ancestral maps after a [tree move](crate::optimisers::TreeSearchCost::update_tree) was applied.
    /// Iterating through the aligned sequence (i.e., the old and new mappings), if the
    /// presence of a character is maintained the actual character from the old sequence is
    /// taken. If a character is newly introduced (i.e., was a gap before), an ambiguous
    /// character is inserted.
    ///
    /// Called by [`MASA::update_ancestral_map`].
    fn update_ancestral_map_unchecked(&mut self, node_idx: &NodeIdx, new_map: Mapping) {
        let old_map = self.ancestral_maps.get_mut(node_idx).unwrap();
        let id = &self.idx_to_id[usize::from(*node_idx)];
        let old_record = self.ancestral_seqs.record_by_id(id);
        let old_seq = old_record.seq();
        // The length of this 'new_seq' vector will be equal to the number 'of Some(_)' in 'map'
        // which indicates the presence of characters. We can therefore pre-allocate memory that is
        // needed in the maximal case and then shrink later.
        let mut new_seq = Vec::with_capacity(new_map.len());
        for (old_site, new_site) in old_map.iter_mut().zip(new_map.iter()) {
            if let Some(old_site_id) = old_site {
                // The presence of the character is maintained
                if new_site.is_some() {
                    // Character is kept
                    new_seq.push(old_seq[*old_site_id]);
                }
                // The presence of the character is not maintained, no character is added to new_seq
            }
            // A character is newly introduced
            else if new_site.is_some() {
                // Through the parameter 'map' we only know that a character is introduced, but
                // not which. Therefore, we insert an ambiguous character.
                new_seq.push(AMB_CHAR);
            }
        }
        *old_map = new_map;
        new_seq.shrink_to_fit();
        // TODO: avoid creating a new record here, see issue #143 https://github.com/acg-team/phyne/issues/143
        let new_record = record!(id, old_record.desc(), &new_seq);
        // Since we got the 'id' from the internal 'idx_to_id' vector, we can be sure that the
        // record exists in the ancestral_seqs, unless we have a bug in our code
        self.ancestral_seqs
            .update_record(id, new_record)
            .unwrap_or_else(|e| bug!("udating ancestral record failed", e));
    }
}

/// For a given ancestral alignment, prints a warning if there are columns that go extinct in all leaf sequences.
fn warn_on_extinct_columns(masa: &impl AncestralAlignment) {
    let surviving = surviving_columns_mask(masa);
    if !surviving.is_full() {
        warn!(
            "Columns {} go extinct in all leaf sequences. \
                    Consider calling `remove_extinct_columns` on the alignment.",
            surviving.ones().format(", ")
        );
    }
}

/// For given [`Mapping`] iterator returns the sorted indices where any of the maps changes
/// from `Some(_)` to `None` or vice versa.
/// Used in [`blocks_of_alignment`] and [`blocks_of_ancestral_alignment`].
fn blocks_for_maps<'a, I: Iterator<Item = &'a Mapping>>(maps: I) -> Vec<usize> {
    let mut blocks: HashSet<usize> = HashSet::new();
    for map in maps {
        if map.is_empty() {
            return vec![];
        }
        let mut previous_is_char = map[0].is_some();
        for (i, c) in map.iter().skip(1).enumerate() {
            let current_is_char = c.is_some();
            // whenever there is a change from gap to not gap or vice versa, we have a block border
            if previous_is_char ^ current_is_char {
                blocks.insert(i + 1);
            }
            previous_is_char = current_is_char;
        }
        blocks.insert(map.len());
    }
    let mut blocks: Vec<usize> = blocks.iter().copied().collect();
    blocks.sort();
    blocks
}

/// Determines the block borders from the ancestral alignment. A block border is defined as a
/// position where any sequence (leaf or internal) changes from gap to non-gap or vice versa.
/// Returns a sorted vector of the right exclusive block borders.
///
/// # Example
/// ```
/// use phyne::alignment::{blocks_of_ancestral_alignment, blocks_of_alignment, AncestralAlignment, MASA, Sequences};
/// use phyne::{record, tree};
/// # use phyne::Result;
///
/// # fn main() -> Result<()> {
/// // A two-leaf cherry tree with leaves A and B and their ancestor R.
/// let tree = tree!("(A:1.0,B:1.0)R:1.0;");
/// let seqs = Sequences::new(vec![
///     record!("A", None, b"ACGTA"),
///     record!("B", None, b"A--TT"),
///     record!("R", None, b"A-GTA"),
/// ])?;
/// let phylo = MASA::from_aligned_with_ancestral(seqs, tree)?;
///
/// assert_eq!(blocks_of_alignment(&phylo.msa), vec![1, 3, 5]);
/// // The ancestral sequence R also changes from a gap to a character at position 2,
/// // which adds a block border at 2.
/// assert_eq!(blocks_of_ancestral_alignment(&phylo.msa), vec![1, 2, 3, 5]);
/// # Ok(()) }
/// ```
///
/// # See
/// * [`blocks_of_alignment`]
/// * [`block_borders_enforced_by_ancestral_seqs`]
pub fn blocks_of_ancestral_alignment<AA: AncestralAlignment>(msa: &AA) -> Vec<usize> {
    blocks_for_maps(
        msa.ancestral_maps()
            .values()
            .chain(msa.leaf_maps().values()),
    )
}

/// Determines the block borders from the alignment. A block border is defined as a
/// position where any sequence (at the leaf nodes) changes from gap to non-gap or vice versa.
/// Returns a sorted vector of the right exclusive block borders.
///
/// # Example
/// ```
/// use phyne::alignment::{blocks_of_alignment, Alignment, MSA, Sequences};
/// use phyne::{record, tree};
/// # use phyne::Result;
///
/// # fn main() -> Result<()> {
/// // A two-leaf cherry tree with leaves A and B.
/// let tree = tree!("(A:1.0,B:1.0)R:1.0;");
/// let seqs = Sequences::new(vec![
///     record!("A", None, b"ACGTA"),
///     record!("B", None, b"A--TT"),
/// ])?;
/// let phylo = MSA::from_aligned(seqs, tree)?;
///
/// // Sequence B changes between gap and non-gap at positions 1 and 3, and the last
/// // right-exclusive border is always the alignment length (5).
/// assert_eq!(blocks_of_alignment(&phylo.msa), vec![1, 3, 5]);
/// # Ok(()) }
/// ```
///
/// # See
/// * [`blocks_of_ancestral_alignment`]
/// * [`block_borders_enforced_by_ancestral_seqs`]
pub fn blocks_of_alignment<A: Alignment>(msa: &A) -> Vec<usize> {
    blocks_for_maps(msa.leaf_maps().values())
}

/// Returns whether there are block borders that are only enforced by the ancestral sequences.
/// See [`blocks_of_ancestral_alignment`] and [`blocks_of_alignment`].
///
/// # Example
/// ```
/// use phyne::alignment::{block_borders_enforced_by_ancestral_seqs, AncestralAlignment, MASA, Sequences};
/// use phyne::{record, tree};
/// # use phyne::Result;
///
/// # fn main() -> Result<()> {
/// // A two-leaf cherry tree with leaves A and B and their ancestor R.
/// let tree = tree!("(A:1.0,B:1.0)R:1.0;");
/// let seqs = Sequences::new(vec![
///     record!("A", None, b"ACGTA"),
///     record!("B", None, b"A--TT"),
///     record!("R", None, b"A-GTA"),
/// ])?;
/// let phylo = MASA::from_aligned_with_ancestral(seqs, tree)?;
///
/// // The ancestral sequence R introduces a block border at position 2 that is not
/// // enforced by the leaf sequences alone.
/// assert!(block_borders_enforced_by_ancestral_seqs(&phylo.msa));
/// # Ok(()) }
/// ```
pub fn block_borders_enforced_by_ancestral_seqs<AA: AncestralAlignment>(msa: &AA) -> bool {
    let blocks_of_ancestral = blocks_of_ancestral_alignment(msa);
    let blocks_of_leaves = blocks_of_alignment(msa);
    blocks_of_ancestral != blocks_of_leaves
}

/// Simulates sequences along a tree producing an alignment.
///
/// Simulates sequences along a [`Tree`] according to some evolutionary model
/// (e.g. substitutions only, or a TKF indel + substitution process) and produces
/// either an ancestral alignment or an alignment of only the leaf sequences.
pub trait AlignmentSimulation<R: Rng + SeedableRng> {
    /// Simulates an ancestral alignment, i.e. an alignment that also contains sequences for
    /// the ancestral nodes of the tree. By pure chance, some columns may go extinct, i.e.,
    /// the homology path in that column reaches no leaf, consider calling
    /// [`AncestralAlignment::remove_extinct_columns`] on the resulting alignment.
    fn simulate_ancestral_alignment<AA: AncestralAlignment>(
        &self,
        rng: &mut RandomGenerator<R>,
    ) -> PhyloInfo<AA>;
    /// Simulates an alignment, i.e., returns only the leaf sequences (without ancestral sequences).
    /// Its default implementation calls [`Self::simulate_ancestral_alignment`] and discards the
    /// ancestral sequences.
    fn simulate_alignment<A: Alignment>(&self, rng: &mut RandomGenerator<R>) -> PhyloInfo<A> {
        // Since we are calling A::from_aligned_unchecked in discard_ancestral_seqs on the sequences
        // that are simulated we return type A. It does not really matter which AA type was simulated first
        // and then transformed to A, since the user never sees the MASA/AA.
        self.simulate_ancestral_alignment::<MASA>(rng)
            .discard_ancestral_seqs()
    }
}

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod tests;

#[cfg(test)]
#[cfg_attr(coverage, coverage(off))]
mod private_tests {
    use super::*;

    #[test]
    fn stack_maps_simple() {
        let map_x = align!(b"01-2");
        let map_y = align!(b"-012");
        let stacked = MSA::stack_maps(&map_x, &map_y);
        assert_eq!(stacked, align!(b"0123"));
    }

    #[test]
    fn stack_maps_all_present_in_both() {
        let map_x = align!(b"01234567");
        let map_y = align!(b"01234567");
        let stacked = MSA::stack_maps(&map_x, &map_y);
        assert_eq!(stacked, align!(b"01234567"));
    }

    #[test]
    fn stack_maps_all_present_in_one() {
        let map_x = align!(b"01234567");
        let map_y = align!(b"--------");
        let stacked = MSA::stack_maps(&map_x, &map_y);
        assert_eq!(stacked, align!(b"01234567"));
    }

    #[test]
    fn stack_maps_all_present_in_one_or_other() {
        let map_x = align!(b"0123----");
        let map_y = align!(b"----0123");
        let stacked = MSA::stack_maps(&map_x, &map_y);
        assert_eq!(stacked, align!(b"01234567"));
    }

    #[test]
    fn stack_maps_common_gaps() {
        let map_x = align!(b"012-----");
        let map_y = align!(b"-----012");
        let stacked = MSA::stack_maps(&map_x, &map_y);
        assert_eq!(stacked, align!(b"012--345"));
    }

    #[should_panic]
    #[test]
    fn stack_maps_mismatched_lengths() {
        let map_x = align!(b"012---");
        let map_y = align!(b"-----012");
        MSA::stack_maps(&map_x, &map_y);
    }

    #[test]
    fn stack_maps_example() {
        let map_x = Mapping::from_iter([None, Some(0), None, Some(1)]);
        let map_y = Mapping::from_iter([None, None, Some(0), Some(1)]);
        let stacked = MSA::stack_maps(&map_x, &map_y);
        assert_eq!(stacked, [None, Some(0), Some(1), Some(2)]);
    }

    #[test]
    fn clear_common_gaps_no_gaps() {
        let map_x = align!(b"01-2");
        let map_y = align!(b"-012");
        let cleared = MSA::clear_common_gaps(&map_x, &map_y);
        let expected = PairwiseAlignment::new(map_x, map_y);
        assert_eq!(cleared, expected);
    }

    #[test]
    fn clear_common_gaps_with_gaps() {
        let map_x = align!(b"-01--2");
        let map_y = align!(b"--01-2");
        let cleared = MSA::clear_common_gaps(&map_x, &map_y);
        let expected = PairwiseAlignment::new(align!(b"01-2"), align!(b"-012"));
        assert_eq!(cleared, expected);
    }

    #[should_panic]
    #[test]
    fn clear_common_gaps_mismatched_lengths() {
        let map_x = align!(b"-01--");
        let map_y = align!(b"--01-2");
        MSA::clear_common_gaps(&map_x, &map_y);
    }
}
