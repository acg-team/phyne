"""Compare Phyne reconstructions with one unseen vertebrate cytochrome c at a time."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
CRATE = HERE.parents[4]
WORKER = CRATE / "src/asr/esm3/score.py"
AA = "ARNDCQEGHILKMFPSTWYV"
NAMES = {"P00004": "Horse", "P99999": "Human", "P67881": "Chicken", "P00024": "Bullfrog"}
PAIRS = (("Horse", "Human"), ("Chicken", "Bullfrog"))
METHODS = ("wag", "blosum", "esm3", "esm3-mean")


def sequences():
    seqs = {}
    for text in (HERE / "vertebrates.fa").read_text().split(">")[1:]:
        header, *lines = text.splitlines()
        name = NAMES[header.split("|")[1]]
        seq = "".join(lines)
        if len(seq) != 105 or set(seq) - set(AA):
            raise ValueError(f"unexpected sequence for {name}")
        seqs[name] = seq
    if len(seqs) != 4:
        raise ValueError("expected four distinct species")
    return seqs


def prepare_cache(seqs, path):
    """Each masked prediction conditions only on one ungapped protein."""
    env = os.environ.copy()
    env.pop("PHYNE_ESM3_PROFILES", None)
    raw = subprocess.check_output(
        [sys.executable, str(WORKER), "full"], text=True,
        input="".join(seq + "\n" for seq in seqs.values()), env=env)
    save_cache(seqs, raw, path)


def save_cache(seqs, raw, path):
    values = [list(map(float, row.split())) for row in raw.splitlines()]
    if len(values) != sum(map(len, seqs.values())):
        raise ValueError("incomplete worker output")
    predictions = {}
    offset = 0
    for seq in seqs.values():
        predictions[seq] = values[offset:offset + len(seq)]
        offset += len(seq)
    data = {"model": "esm3-open", "alphabet": AA, "predictions": predictions}
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


def tree_for(tips, fraction):
    """Fit three additive limbs only from the retained sequences."""
    a, b, c = tips

    def distance(i, j):
        identity = sum(x == y for x, y in zip(tips[i], tips[j])) / len(tips[i])
        return -math.log(identity)

    da = (distance(a, b) + distance(a, c) - distance(b, c)) / 2
    db, dc = distance(a, b) - da, distance(a, c) - da
    if min(da, db, dc) < 0:
        raise ValueError("negative fitted limb")
    return f"({a}:{da*fraction:.10f},({b}:{db:.10f},{c}:{dc:.10f})I:{da*(1-fraction):.10f})R:0.0;"


def infer(binary, folder, method, mode, env):
    cmd = [str(binary), str(folder / "tips.fa"), str(folder / "tree.nwk"),
           "--model", method.split("-")[0], "--python", sys.executable]
    if method == "esm3-mean":
        cmd.append("--average-per-site")
    if mode == "marginal":
        cmd.append("--marginal")
    lines = subprocess.check_output(cmd, text=True, env=env).splitlines()
    result = dict(zip(lines[::2], lines[1::2], strict=True))
    if len(result[">R"]) != 105 or set(result[">R"]) - set(AA):
        raise ValueError("invalid reconstruction")
    return result[">R"]


def run(binary, cache, output):
    seqs = sequences()
    data = json.loads(cache.read_text())
    output.mkdir(exist_ok=True, parents=True)
    scores, sites = [], []
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for target, truth in seqs.items():
            pair = next(pair for pair in PAIRS if target in pair)
            other = next(pair for pair in PAIRS if target not in pair)
            anchor = next(name for name in pair if name != target)
            tips = {k: seqs[k] for k in (anchor, *other)}
            (folder / "tips.fa").write_text("".join(f">{k}\n{v}\n" for k, v in tips.items()))
            # Do not expose even the held-out profile to the inference subprocess.
            subset = {seq: data["predictions"][seq] for seq in tips.values()}
            if truth in subset:
                raise ValueError("held-out sequence leaked")
            profile_file = folder / "fold.json"
            profile_file.write_text(json.dumps(dict(data, predictions=subset)))
            env = dict(os.environ, PHYNE_ESM3_PROFILES=str(profile_file))
            columns = list(zip(*tips.values(), strict=True))
            variable = [len(set(col)) > 1 for col in columns]
            for fraction in (0.25, 0.5, 0.75):
                tree = tree_for(tips, fraction)
                (folder / "tree.nwk").write_text(tree + "\n")
                predictions = {(method, mode): infer(binary, folder, method, mode, env)
                               for method in METHODS for mode in ("joint", "marginal")}
                predictions["anchor", "copy"] = tips[anchor]
                predictions["majority", "anchor-tie"] = "".join(
                    max(col, key=col.count) for col in columns)
                for (method, mode), pred in predictions.items():
                    hits = [x == y for x, y in zip(pred, truth, strict=True)]
                    scores.append([target, fraction, method, mode, sum(hits), len(truth),
                                   sum(hit and var for hit, var in zip(hits, variable)),
                                   sum(variable), tree])
                if fraction == 0.5:
                    for i, col in enumerate(columns):
                        sites.append([target, i + 1, truth[i], *col, int(variable[i]),
                                      *[seq[i] for seq in predictions.values()]])
    for name, rows, header in [
        ("scores", scores, ["held_out", "anchor_fraction", "model", "mode", "correct",
                            "total", "variable_correct", "variable_total", "tree"]),
        ("sites", sites, ["held_out", "position", "reference", "anchor_tip", "tip_b",
                          "tip_c", "variable", *[f"{m}_{d}" for m, d in predictions]])]:
        with (output / (name + ".csv")).open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
    print("Profile cache SHA256", hashlib.sha256(cache.read_bytes()).hexdigest())
    ties = [row for row in sites if len(set(row[3:6])) == 3]
    with (output / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "mode", "correct", "total", "variable_correct",
                         "variable_total", "tie_correct", "tie_total",
                         "variable_correct_25pct", "variable_correct_75pct"])
        for idx, key in enumerate(predictions, start=7):
            def totals(fraction):
                cells = [r[4:8] for r in scores if r[1] == fraction and tuple(r[2:4]) == key]
                return list(map(sum, zip(*cells)))

            values = [*key, *totals(0.5), sum(r[idx] == r[2] for r in ties), len(ties),
                      totals(0.25)[2], totals(0.75)[2]]
            writer.writerow(values)
            print(*values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=CRATE / "target/release/examples/esm3_asr")
    parser.add_argument("--cache", type=Path, default=HERE / "profiles.json")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--rescore", action="store_true", help="regenerate cache with ESM3")
    args = parser.parse_args()
    if args.rescore or not args.cache.exists():
        prepare_cache(sequences(), args.cache)
    run(args.binary.resolve(), args.cache, args.output)
