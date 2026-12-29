"""One aligned protein per line. Return one canonical profile per observed residue."""
from collections import Counter
import contextlib
import json
import math
import os
import sys

AA = "ARNDCQEGHILKMFPSTWYV"


def profiles(rows, predict, average):
    sums = None
    # Identical aligned tips have identical contexts. Retain their statistical weight.
    grouped = Counter(rows).items() if average else ((r, 1) for r in rows)
    for row, weight in grouped:
        if sums is None:
            sums = [[0.0] * 20 for _ in row]
        seq = row.replace("-", "")
        if not seq:
            continue
        scores = iter(predict(seq))
        for site, residue in enumerate(row):
            if residue == "-":
                continue
            p = next(scores)
            if average:
                sums[site] = [x + weight * y for x, y in zip(sums[site], p, strict=True)]
            else:
                yield p
        if next(scores, None) is not None:
            raise ValueError("extra predictions")
    if average:
        for total in sums or []:
            mass = sum(total)
            if mass:
                yield [x / mass for x in total]


def cached_predictor(path):
    """Read a sequence-keyed cache of masked predictions for repeat analyses."""
    with open(path, encoding="utf8") as f:
        cache = json.load(f)
    if cache.get("alphabet") != AA or cache.get("model") != "esm3-open":
        raise ValueError("incompatible ESM3 cache")

    def predict(seq):
        rows = cache["predictions"][seq]
        if len(rows) != len(seq):
            raise ValueError("incorrect cached profile count")
        for row in rows:
            if (len(row) != 20 or any(not math.isfinite(x) or x < 0 for x in row)
                    or abs(sum(row) - 1) > 1e-6):
                raise ValueError("invalid cached profile")
        return rows

    return predict


def main():
    rows = [line.strip() for line in sys.stdin]
    cache = os.environ.get("PHYNE_ESM3_PROFILES")
    if cache:
        for p in profiles(rows, cached_predictor(cache), sys.argv[1] == "mean"):
            print(*p)
        return
    output = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from esm.models.esm3 import ESM3
        from esm.sdk.api import ESMProtein, LogitsConfig

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = ESM3.from_pretrained("esm3-open").to(device).eval()
        # CPU logits use float32 features without CUDA autocast. Some SDK
        # versions retain checkpoint bfloat16 weights even on CPU.
        if device == "cpu":
            model = model.float()
        tokenizer = model.tokenizers.sequence
        ids = [tokenizer.convert_tokens_to_ids(a) for a in AA]
        if len(set(ids)) != 20 or tokenizer.unk_token_id in ids:
            raise ValueError("unexpected ESM3 vocabulary")

        def predict(seq):
            encoded = model.encode(ESMProtein(sequence=seq))
            tokens = encoded.sequence
            if tokens.shape != (len(seq) + 2,):
                raise ValueError("unexpected token count")
            for i in range(1, len(seq) + 1):
                original = tokens[i].clone()
                tokens[i] = tokenizer.mask_token_id
                logits = model.logits(encoded, LogitsConfig(sequence=True)).logits.sequence
                tokens[i] = original
                if logits.ndim == 3 and logits.shape[0] == 1:
                    logits = logits[0]
                if logits.ndim != 2 or logits.shape[0] != len(seq) + 2:
                    raise ValueError("unexpected logits shape")
                yield logits[i, ids].double().softmax(-1).tolist()

        with torch.inference_mode():
            for p in profiles(rows, predict, sys.argv[1] == "mean"):
                print(*p, file=output)


if __name__ == "__main__":
    main()
