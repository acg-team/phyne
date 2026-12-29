//! Joint and marginal ancestral reconstruction with masked ESM3 amino-acid profiles.
//!
//! ESM3 supplies conditional preferences. We assume an equal-input process
//! with P(i,j,t) = exp(-t) δ(i,j) + (1-exp(-t)) π(j). Branch lengths are
//! expected refresh events, including silent ones. MSA inputs use parsimony gaps.
//! MASA inputs preserve their supplied gap mask. Only tips supply residues.
//!
//! ```no_run
//! use phyne::alignment::{MASA, MSA};
//! use phyne::asr::AncestralSequenceReconstruction;
//! use phyne::asr::esm3::Esm3;
//! use phyne::phylo_info::PhyloInfo;
//!
//! fn reconstruct(input: PhyloInfo<MSA>) -> phyne::Result<PhyloInfo<MASA>> {
//!     Esm3 { average_per_site: true, ..Default::default() }
//!         .reconstruct_ancestral_seqs(input)
//! }
//! ```
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use crate::alignment::{Alignment, AncestralAlignment, MASA, MSA};
use crate::alphabets::{Alphabet, AMINOACIDS, GAP};
pub use crate::asr::indel_aware_asr::ReconstructionMode;
mod inference;
use crate::asr::AncestralSequenceReconstruction;
use crate::evolutionary_models::ProbabilityMatrix;
use crate::parsimony_presence_absence::ParsimonyPresenceAbsence;
use crate::phylo_info::{set_missing_tree_node_ids, PhyloInfo};
use crate::tree::NodeIdx::{Internal, Leaf};
use crate::{aligned_seq, bail, Error, Record, Result};
use inference::from_profiles;

/// A distribution in Phyne's [AMINOACIDS] order.
pub type Profile = [f64; 20];

/// Local ESM3 inference. Use the checked trait method to propagate worker errors.
/// The unchecked trait method panics on inference or input errors.
#[derive(Debug, Clone)]
pub struct Esm3 {
    /// Interpreter with PyTorch, esm and access to esm3-open weights.
    pub python: PathBuf,
    /// Optional persistent SQLite file for per-sequence masked profiles.
    pub cache: Option<PathBuf>,
    /// Pool all observed tips at each site instead of pooling within each clade.
    pub average_per_site: bool,
    /// Select joint traceback or marginal posterior decoding.
    pub mode: ReconstructionMode,
    /// If false, apply ancestral gaps only after full-tree inference.
    pub indel_aware: bool,
}

impl Default for Esm3 {
    fn default() -> Self {
        Self {
            python: "python3".into(),
            cache: None,
            average_per_site: false,
            mode: ReconstructionMode::Joint,
            indel_aware: true,
        }
    }
}

impl AncestralSequenceReconstruction<MSA, MASA> for Esm3 {
    fn reconstruct_ancestral_seqs(&self, phylo: PhyloInfo<MSA>) -> Result<PhyloInfo<MASA>> {
        let mask: PhyloInfo<MASA> =
            ParsimonyPresenceAbsence {}.reconstruct_ancestral_seqs(phylo)?;
        self.run(mask, |tips| self.predict(tips))
    }

    fn reconstruct_ancestral_seqs_unchecked(&self, phylo: PhyloInfo<MSA>) -> PhyloInfo<MASA> {
        let mask = ParsimonyPresenceAbsence {}.reconstruct_ancestral_seqs_unchecked(phylo);
        self.run(mask, |tips| self.predict(tips))
            .expect("ESM3 reconstruction failed")
    }
}

impl AncestralSequenceReconstruction<MASA, MASA> for Esm3 {
    fn reconstruct_ancestral_seqs(&self, mut phylo: PhyloInfo<MASA>) -> Result<PhyloInfo<MASA>> {
        if phylo.tree.len() <= 1 {
            bail!(AncestralAlignment, "ESM3 requires at least two leaves");
        }
        set_missing_tree_node_ids(&mut phylo.tree)?;
        self.run(phylo, |tips| self.predict(tips))
    }

    fn reconstruct_ancestral_seqs_unchecked(&self, phylo: PhyloInfo<MASA>) -> PhyloInfo<MASA> {
        self.run(phylo, |tips| self.predict(tips))
            .expect("ESM3 reconstruction failed")
    }
}

impl Esm3 {
    /// Choose the same inference mode as the branch's fixed substitution models.
    pub fn with_mode(mut self, mode: ReconstructionMode) -> Self {
        self.mode = mode;
        self
    }

    /// Score a single ungapped protein. Returns one profile per residue.
    /// Lowercase residues are accepted. Ambiguous symbols are rejected.
    pub fn profiles(&self, sequence: &[u8]) -> Result<Vec<Profile>> {
        let seq = sequence.to_ascii_uppercase();
        if seq.is_empty() || !seq.iter().all(|a| AMINOACIDS.contains(a)) {
            bail!(Asr, "expected a nonempty canonical protein");
        }
        let profiles = self.predict(&[Record::with_attrs("query", None, &seq)])?;
        if profiles.len() != seq.len() {
            bail!(Asr, "incorrect ESM3 prediction count");
        }
        Ok(profiles)
    }

    /// Run a single worker for the entire alignment. The worker reads all input
    /// before writing predictions so the two pipes cannot block each other.
    fn predict(&self, tips: &[Record]) -> Result<Vec<Profile>> {
        let mode = if self.average_per_site {
            "mean"
        } else {
            "full"
        };
        let mut worker = Command::new(&self.python);
        if let Some(path) = &self.cache {
            worker.env("PHYNE_ESM3_CACHE", path);
        }
        let mut child = worker
            .args(["-c", include_str!("score.py"), mode])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let written = {
            let mut input = child.stdin.take().expect("piped stdin");
            tips.iter().try_for_each(|tip| {
                input.write_all(tip.seq())?;
                input.write_all(b"\n")
            })
        };
        let output = child.wait_with_output()?;
        if !output.status.success() {
            bail!(Asr, "ESM3 worker failed ({}), see stderr", output.status);
        }
        written?;
        let text = std::str::from_utf8(&output.stdout)
            .map_err(|_| Error::Asr("invalid worker output".into()))?;
        text.lines().map(parse_profile).collect()
    }

    /// Match the order used to send tips to the worker with the pruning order.
    fn run(
        &self,
        phylo: PhyloInfo<MASA>,
        predict: impl FnOnce(&[Record]) -> Result<Vec<Profile>>,
    ) -> Result<PhyloInfo<MASA>> {
        if phylo.msa.seqs().alphabet() != Alphabet::protein() {
            bail!(Alphabet, "ESM3 requires a protein alignment");
        }
        let width = phylo.msa.len();
        let mut occupied = vec![false; width];
        let mut records = Vec::new();
        for idx in phylo.tree.postorder() {
            let node = phylo.tree.node(idx);
            if node.parent.is_some() && (!node.blen.is_finite() || node.blen < 0.0) {
                bail!(Asr, "invalid branch length at {}", node.id);
            }
            if let Leaf(_) = idx {
                let rec = phylo.msa.seqs().record_by_id(&node.id);
                let mut row = aligned_seq!(phylo.msa.leaf_map(idx), rec.seq());
                row.make_ascii_uppercase();
                for (site, &a) in row.iter().enumerate() {
                    if a != GAP {
                        if !AMINOACIDS.contains(&a) {
                            bail!(
                                Asr,
                                "noncanonical amino acid in {} at column {}",
                                node.id,
                                site + 1
                            );
                        }
                        occupied[site] = true;
                    }
                }
                records.push(Record::with_attrs(rec.id(), rec.desc(), &row));
            }
        }
        if !occupied.contains(&true) {
            bail!(Asr, "no observed residues");
        }
        let mut profiles = predict(&records)?.into_iter();
        let mut next = || {
            profiles
                .next()
                .ok_or_else(|| Error::Asr("missing ESM3 profile".into()))
        };
        let rows = if self.average_per_site {
            1
        } else {
            phylo.tree.len()
        };
        // A component with no observed residues has no ESM3 context.
        let mut pi = vec![vec![[0.05; 20]; width]; rows];
        if self.average_per_site {
            for (site, present) in occupied.into_iter().enumerate() {
                if present {
                    pi[0][site] = next()?;
                }
            }
        } else {
            let mut counts = vec![vec![0usize; width]; rows];
            let mut tips = records.iter();
            for idx in phylo.tree.postorder() {
                let v = usize::from(idx);
                match idx {
                    Leaf(_) => {
                        let tip = tips.next().expect("one record per leaf");
                        for (s, &a) in tip.seq().iter().enumerate() {
                            if a != GAP {
                                pi[v][s] = next()?;
                                counts[v][s] = 1;
                            }
                        }
                    }
                    Internal(_) => {
                        for (s, pos) in phylo.msa.ancestral_map(idx).iter().enumerate() {
                            // A masked node cannot relay a profile from a separate insertion.
                            if self.indel_aware && pos.is_none() {
                                continue;
                            }
                            let mut total = [0.0; 20];
                            let mut n = 0;
                            for child in phylo.tree.children(idx) {
                                let c = usize::from(child);
                                let weight = counts[c][s];
                                n += weight;
                                for (x, p) in total.iter_mut().zip(pi[c][s]) {
                                    *x += p * weight as f64;
                                }
                            }
                            if n > 0 {
                                counts[v][s] = n;
                                pi[v][s] = total.map(|x| x / n as f64);
                            }
                        }
                    }
                }
            }
        }
        if profiles.next().is_some() {
            bail!(Asr, "extra ESM3 profiles");
        }
        from_profiles(phylo, &pi, self.mode, self.indel_aware)
    }
}

/// Validate and decode a canonical amino-acid distribution.
fn parse_profile(line: &str) -> Result<Profile> {
    let mut p = [0.0_f64; 20];
    let mut fields = line.split_whitespace();
    for x in &mut p {
        *x = fields
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| Error::Asr("malformed ESM3 profile".into()))?;
    }
    if fields.next().is_some() {
        bail!(Asr, "extra ESM3 probabilities");
    }
    validate(&p)?;
    Ok(p)
}

/// Materialize a transition matrix for a profile and branch length.
/// Rows are source residues and columns are destinations in [AMINOACIDS] order.
/// Pruning stores only the diagonal and off-diagonal terms.
pub fn transition_matrix(pi: &Profile, length: f64) -> Result<ProbabilityMatrix> {
    validate(pi)?;
    if !length.is_finite() || length < 0.0 {
        bail!(Asr, "invalid branch length");
    }
    let stay = (-length).exp();
    let change = -(-length).exp_m1();
    Ok(ProbabilityMatrix::from_fn(20, 20, |i, j| {
        change * pi[j] + if i == j { stay } else { 0.0 }
    }))
}

/// Reject invalid probabilities before taking logarithms.
fn validate(p: &Profile) -> Result<()> {
    if p.iter().any(|x| !x.is_finite() || *x < 0.0) || (p.iter().sum::<f64>() - 1.0).abs() > 1e-6 {
        bail!(Asr, "invalid ESM3 probabilities");
    }
    Ok(())
}

#[cfg(test)]
mod tests;
