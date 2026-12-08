#!/usr/bin/env bash
# Generates exponential-branch trees and AliSim MSAs for the transducer
# re-estimation brute-force test. Branch lengths ~ Exp(mean), one MSA per tree.
# Usage: IQTREE=/path/to/iqtree3 ./generate.sh
set -euo pipefail
IQTREE="${IQTREE:-/Users/mrzi/Documents/software/iqtree3/iqtree3/build/iqtree3}"
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

python3 - <<'PY'
import random

def gen(topo, rng, mean, counter, is_root=False):
    if isinstance(topo, str):
        return topo
    left, right = topo
    lstr = gen(left, rng, mean, counter)
    rstr = gen(right, rng, mean, counter)
    if is_root:
        name = "R"
    else:
        counter[0] += 1
        name = f"I{counter[0]}"
    l = max(0.005, round(rng.expovariate(1.0 / mean), 4))
    r = max(0.005, round(rng.expovariate(1.0 / mean), 4))
    return f"({lstr}:{l},{rstr}:{r}){name}"

topos = {
    "t4": (("A", "B"), ("C", "D")),
    "t5": (("A", "B"), (("C", "D"), "E")),
    "t6": (("A", "B"), (("C", "D"), ("E", "F"))),
    "t8": (("A", "B"), (("C", "D"), (("E", "F"), ("G", "H")))),
}
for name, topo in topos.items():
    for mean in (0.05, 0.1, 0.2):
        for rep in (1, 2):
            rng = random.Random(f"{name}_{mean}_{rep}")
            counter = [0]
            nwk = gen(topo, rng, mean, counter, is_root=True) + ";"
            with open(f"trees/{name}_m{mean}_r{rep}.nwk", "w") as f:
                f.write(nwk + "\n")
PY

for tree in trees/*.nwk; do
  name="$(basename "$tree" .nwk)"
  dir="${name}"
  mkdir -p "$dir"
  cp "$tree" "$dir/tree.nwk"
  "$IQTREE" --alisim "$dir/sim" -m JC -t "$dir/tree.nwk" \
    --indel 0.1,0.1 --indel-size "GEO{1},GEO{1}" \
    --length 8 --seed 1 -af fasta --no-unaligned --write-all \
    >/dev/null 2>&1
done
rm -f trees/*.log */tree.nwk.log
