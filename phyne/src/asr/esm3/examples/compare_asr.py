"""Paired protein ASR benchmark. Only --reference-only bypasses the Rust binary."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.linalg import expm

AA = "ARNDCQEGHILKMFPSTWYV"
TREE = "((A:0.14,B:0.30)I:0.21,C:0.42)R:0.0;"
MODELS = ("wag", "blosum")
SOURCE = Path(__file__).resolve().parents[3] / "substitution_models/protein_models/protein_generics.rs"


def parameters(model):
    text = SOURCE.read_text()

    def values(key):
        data = text.split(model.upper() + key + ":", 1)[1].split("=", 1)[1]
        return np.fromstring(data.split("[", 1)[1].split("]", 1)[0].strip().rstrip(","), sep=",")

    pi = values("_PI")
    pi /= pi.sum()
    q = values("_EXCH").reshape(20, 20) * pi
    np.fill_diagonal(q, -q.sum(axis=1))
    q /= -pi @ q.diagonal()
    matrices = [expm(t * q) for t in (0.14, 0.30, 0.21, 0.42)]
    for p in matrices:
        np.testing.assert_allclose(p.sum(axis=1), 1)
        np.testing.assert_allclose(pi @ p, pi)
    return pi, *matrices


def simulate(generator, n, seed):
    rng = np.random.default_rng(seed)
    pi, pa, pb, branch, pc = parameters(generator)

    def evolve(parent, transition):
        cdf = transition[parent].cumsum(axis=1)
        return (rng.random((n, 1)) > cdf).sum(axis=1)

    root = rng.choice(20, size=n, p=pi)
    inner = evolve(root, branch)
    return (evolve(inner, pa), evolve(inner, pb), evolve(root, pc)), np.stack([root, inner])


def enumerate_states(model, tips):
    """Explicitly evaluate all 400 (R,I) assignments per column in small blocks."""
    pi, pa, pb, branch, pc = parameters(model)
    joint, marginal = [], []
    for start in range(0, len(tips[0]), 512):
        a, b, c = (row[start:start+512] for row in tips)
        weights = ((pi * pc[:, c].T)[:, :, None] * branch[None, :, :]
                   * (pa[:, a] * pb[:, b]).T[:, None, :])
        best = weights.reshape(len(a), 400).argmax(axis=1)
        joint.append(np.stack([best // 20, best % 20]))
        marginal.append(np.stack([weights.sum(axis=2).argmax(axis=1),
                                  weights.sum(axis=1).argmax(axis=1)]))
    return {"joint": np.concatenate(joint, axis=1),
            "marginal": np.concatenate(marginal, axis=1)}


def run(binary, folder, model, mode, agnostic):
    cmd = [str(binary.resolve()), str(folder / "tips.fa"), str(folder / "tree.nwk"),
           "--model", model.split("-")[0], "--python", sys.executable]
    if model == "esm3-mean":
        cmd.append("--average-per-site")
    if mode == "marginal":
        cmd.append("--marginal")
    if agnostic:
        cmd.append("--agnostic")
    start = perf_counter()
    lines = subprocess.check_output(cmd, text=True).splitlines()
    elapsed = perf_counter() - start
    if len(lines) != 4 or set(lines[::2]) != {">R", ">I"}:
        raise ValueError(f"Unexpected FASTA output from {model}")
    records = dict(zip(lines[::2], lines[1::2]))
    return np.array([[AA.index(a) for a in records[node]] for node in (">R", ">I")]), elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=64)
    parser.add_argument("--seed", type=int, default=701)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/esm3_asr"))
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--fixed-only", action="store_true")
    parser.add_argument("--agnostic", action="store_true")
    args = parser.parse_args()
    if args.sites < 1:
        parser.error("sites must be positive")
    if not args.reference_only and not args.binary.is_file():
        parser.error("build with cargo build --release --example esm3_asr")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["engine", "generator", "seed", "sites", "model", "mode",
                  "root_accuracy", "inner_accuracy", "residue_accuracy", "joint_column_accuracy", "seconds"])
    for k, generator in enumerate(MODELS):
        seed = args.seed + k
        tips, truth = simulate(generator, args.sites, seed)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "tree.nwk").write_text(TREE + "\n")
            (folder / "tips.fa").write_text("".join(
                f">{name}\n{''.join(AA[i] for i in seq)}\n" for name, seq in zip("ABC", tips)))
            models = list(MODELS)
            if not (args.fixed_only or args.reference_only):
                models.extend(["esm3", "esm3-mean"])
            for model in models:
                reference = enumerate_states(model, tips) if model in MODELS else {}
                for mode in ("joint", "marginal"):
                    if args.reference_only:
                        pred, elapsed = reference[mode], ""
                    else:
                        pred, elapsed = run(args.binary, folder, model, mode, args.agnostic)
                        if reference:
                            np.testing.assert_array_equal(pred, reference[mode])
                    if pred.shape != truth.shape:
                        raise ValueError("unaligned prediction")
                    hits = pred == truth
                    out.writerow(["numpy" if args.reference_only else "phyne", generator, seed,
                                  args.sites, model, mode, *hits.mean(axis=1), hits.mean(),
                                  hits.all(axis=0).mean(), elapsed])
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
