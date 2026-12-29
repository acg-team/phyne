//! Reconstruct aligned proteins using the same gap mask for every model.
use std::io::{self, Write};
use std::path::PathBuf;

use clap::{Parser, ValueEnum};
use phyne::alignment::{AncestralAlignment, MASA};
use phyne::alphabets::Alphabet;
use phyne::asr::esm3::Esm3;
use phyne::asr::indel_aware_asr::{IndelAgnosticASR, IndelAwareASR, ReconstructionMode};
use phyne::asr::AncestralSequenceReconstruction;
use phyne::parsimony_presence_absence::ParsimonyPresenceAbsence;
use phyne::phylo_info::{PhyloInfo, PhyloInfoBuilder};
use phyne::substitution_models::{QMatrix, SubstModel, BLOSUM, WAG};
use phyne::{aligned_seq, Result};

#[derive(Clone, ValueEnum)]
enum Model {
    Esm3,
    Wag,
    Blosum,
}

#[derive(Parser)]
struct Args {
    alignment: PathBuf,
    tree: PathBuf,
    #[arg(long, value_enum, default_value = "esm3")]
    model: Model,
    /// Pool ESM3 profiles per column.
    #[arg(long)]
    average_per_site: bool,
    /// Use marginal decoding instead of joint traceback.
    #[arg(long)]
    marginal: bool,
    /// Apply gaps only after decoding (FastML-style).
    #[arg(long)]
    agnostic: bool,
    #[arg(long, default_value = "python3")]
    python: PathBuf,
    /// Reuse raw ESM3 predictions from this SQLite file, filling misses on demand.
    #[arg(long)]
    cache: Option<PathBuf>,
}

fn fixed<Q: QMatrix + Default>(
    mask: PhyloInfo<MASA>,
    mode: ReconstructionMode,
    agnostic: bool,
) -> Result<PhyloInfo<MASA>> {
    let model = SubstModel::<Q>::default();
    if agnostic {
        IndelAgnosticASR::new(model)
            .with_mode(mode)
            .reconstruct_ancestral_seqs(mask)
    } else {
        IndelAwareASR::new(model)
            .with_mode(mode)
            .reconstruct_ancestral_seqs(mask)
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let input = PhyloInfoBuilder::with_attrs(args.alignment, args.tree)
        .alphabet(Some(Alphabet::protein()))
        .build()?;
    let mask: PhyloInfo<MASA> = ParsimonyPresenceAbsence {}.reconstruct_ancestral_seqs(input)?;
    let mode = if args.marginal {
        ReconstructionMode::Marginal
    } else {
        ReconstructionMode::Joint
    };
    let result = match args.model {
        Model::Wag => fixed::<WAG>(mask, mode, args.agnostic)?,
        Model::Blosum => fixed::<BLOSUM>(mask, mode, args.agnostic)?,
        Model::Esm3 => Esm3 {
            python: args.python,
            cache: args.cache,
            average_per_site: args.average_per_site,
            mode,
            indel_aware: !args.agnostic,
        }
        .reconstruct_ancestral_seqs(mask)?,
    };
    let mut output = io::stdout().lock();
    for node in result.tree.internals() {
        let rec = result.msa.ancestral_seqs().record_by_id(&node.id);
        let seq = aligned_seq!(result.msa.ancestral_map(&node.idx), rec.seq());
        writeln!(output, ">{}", node.id)?;
        output.write_all(&seq)?;
        writeln!(output)?;
    }
    Ok(())
}
