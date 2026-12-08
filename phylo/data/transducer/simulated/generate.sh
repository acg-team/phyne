#!/usr/bin/env bash
# Regenerates the simulated MSAs used by the transducer re-estimation test.
# Usage: IQTREE=/path/to/iqtree3 ./generate.sh [seeds...]
set -euo pipefail
IQTREE="${IQTREE:-/Users/mrzi/Documents/software/iqtree3/iqtree3/build/iqtree3}"
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
seeds=("$@")
if [ ${#seeds[@]} -eq 0 ]; then seeds=(1); fi
for tree in trees/*.nwk; do
  name="$(basename "$tree" .nwk)"
  for seed in "${seeds[@]}"; do
    "$IQTREE" --alisim "${name}_s${seed}" -m JC -t "$tree" \
      --indel 0.2,0.2 --indel-size "GEO{1},GEO{1}" \
      --length 8 --seed "$seed" -af fasta --no-unaligned --write-all \
      >/dev/null 2>&1
  done
done
rm -f trees/*.log
