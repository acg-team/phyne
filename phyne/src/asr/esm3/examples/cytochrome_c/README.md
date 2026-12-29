# Vertebrate cytochrome c

## Question

Can a protein language model help choose between residues when close homologs
disagree? The four natural proteins share a fold and a conserved heme-binding
CXXCH motif at positions 15–19. The motif is an easy case for all methods.
The primary comparison therefore scores columns where the three available
proteins disagree. See [the review of cytochrome c structure and function](https://pmc.ncbi.nlm.nih.gov/articles/PMC11113841/).

## Reproduce

From the Phyne crate directory, with Cargo and Python 3.10 or later, run

```sh
cargo build --release --example esm3_asr
python3 src/asr/esm3/examples/cytochrome_c/compare.py
```

The default uses the included ESM3 predictions. To compute the profiles
again, use the Python environment containing PyTorch and esm, run with
`--rescore` and choose a fresh path with `--cache /path/to/new.json`.
The original run used esm 3.5.1, torch 2.16.0+cpu, float32 and
[biohub/esm3-sm-open-v1](https://huggingface.co/biohub/esm3-sm-open-v1/tree/8a058b3477b2e03f5871cad06a8ead1c66077441).
The model is loaded once. Each residue is individually masked in its
full-length protein. This costs 420 forward passes. No structure or
functional tracks are supplied. Each profile contains the softmax over
the 20 canonical amino acids in Phyne order.

The benchmark worker reads frozen profiles when `PHYNE_ESM3_PROFILES` is set. The comparison
sets it for subprocesses with a temporary file keyed by the three complete
input sequences. No held-out sequence or prediction is included in that file.
The worker rejects mismatched alphabet order, model name, sequence keys,
profile lengths and malformed probabilities. Cached scores remove repeated
neural inference from the benchmark, so timings would not represent the
cost of a fresh analysis.

## Data

The four complete 105-residue records in `vertebrates.fa` come from
[UniProtKB](https://www.uniprot.org/), retrieved 2026-12-28 and distributed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The records
retain their initiating methionines and use one-based UniProt numbering.
No sequences were edited or gapped.

| Protein | Accession |
| --- | --- |
| Horse | [P00004](https://www.uniprot.org/uniprotkb/P00004/entry) |
| Human | [P99999](https://www.uniprot.org/uniprotkb/P99999/entry) |
| Chicken | [P67881](https://www.uniprot.org/uniprotkb/P67881/entry) |
| American bullfrog | [P00024](https://www.uniprot.org/uniprotkb/P00024/entry) |

## Design

For each fold, withhold one protein and estimate the letter at its attachment
point using only the other three. In the unrooted four-species split
(horse, human) | (chicken, bullfrog), call the remaining tip on the held-out
side A and the tips on the opposite side B and C. This is an unrooted split,
not a claim that chicken and bullfrog form a rooted clade.

Compute distances as minus the natural log of pairwise identity. The limb
length for A is (dAB + dAC − dBC)/2, and likewise for B and C. Place the
reconstruction root R at the midpoint of the limb leading to A. Also score
placements 25% and 75% along that limb, measured from A, to check sensitivity.
The same tree goes to all methods. No fit uses the withheld sequence.
The branch-length convention is approximate. WAG and BLOSUM use expected
substitutions, while ESM3 uses expected refresh events, including silent
draws. There is no per-model rate tuning.

The compiled Phyne example reconstructs R and the other internal node in
joint and marginal modes. Only R is compared against the held-out sequence.
The ESM3 contextual model pools descendant profiles separately on each edge.
The averaged version shares one profile per column. Both control baselines
use only the retained tips. One copies A. The other uses a majority vote
and chooses A when all three letters differ.

- `results/scores.csv` contains integer scores and exact Newick trees for
  every protein, root placement, model and decoding mode.
- `results/sites.csv` contains the individual predictions for the midpoint
  analysis. Tip order follows the tree in the corresponding scores row.
- `profiles.json` contains the raw normalized predictions before any pooling.

## Interpretation

This is a held-out modern protein benchmark. The ancestral state at the
attachment point is unknown. Evolution on the missing terminal branch
can make a correct ancestral prediction differ from the modern residue.
The inputs are gapless, so this does not compare gap models. The four folds
share homologs and columns. Their 420 predictions are correlated, and the
same proteins or close homologs may have occurred in ESM3 pretraining.
Use differences as descriptive results for one family.

## Measured results

The CPU scoring run took 19 minutes 53 seconds for all four proteins.
The Rust example was built with the dev profile. All methods used the same
105 columns per fold. Of the 420 predictions, 73 involve disagreement across
the retained tips, covering 22 distinct positions. The 12 three-way ties are
a subset of these 73. At only four of those 12 was the target among the
observed alternatives.

| Method | All / 420 | Disagreement / 73 | Three-way ties / 12 |
| --- | ---: | ---: | ---: |
| WAG joint | 376 | 44 | 2 |
| WAG marginal | 377 | 45 | 4 |
| BLOSUM joint | 381 | 49 | 3 |
| BLOSUM marginal | 380 | 48 | 4 |
| ESM3 contextual joint | 378 | 46 | 2 |
| ESM3 contextual marginal | 381 | 49 | 4 |
| ESM3 averaged joint | 379 | 47 | 3 |
| ESM3 averaged marginal | 376 | 44 | 4 |
| Copy A | 374 | 42 | 4 |
| Majority, ties resolved by A | 381 | 49 | 4 |

Contextual ESM3 marginal recovered three letters missed by BLOSUM joint
(horse 101, chicken 21 and chicken 104) but lost three others. At chicken
21 it recovered valine, while both WAG and BLOSUM modes selected cysteine.
The simple majority also recovered valine. Contextual marginal gained five
and lost five against majority vote. Averaging cost five correct marginal
calls but gained one joint call relative to contextual inference.

The placement sensitivity check in [summary.csv](results/summary.csv)
matters. At 25% of the anchor limb all eight model settings recovered 42
of 73 variable positions. At 75% all joint settings recovered 45 and all
marginal settings recovered 47. The midpoint result provides no robust
accuracy reason to pay for ESM3 on this family. BLOSUM joint is a reasonable
default for a tree-based reconstruction here.

The machine-readable summary lists the midpoint overall, disagreement and
tie scores and the two additional placements. The raw cache SHA256 is
`722dfe1bf7c1358f34a55b468d04eca5876dd4edbbf46b15c010259758d96068`.
