#!/usr/bin/env python3
"""Generate a verified direct-answer response dataset for the LoRA fine-tune.

Every record is an EXACT fact computed here by the Python interpreter (integer
arithmetic, exhaustive enumeration over a small domain, or a literal list), not
a model output and not a guess. The frozen evaluation suite in
qwen_learning/benchmark.py and qwen_learning/adapter_trial.py is explicitly
held out: no frozen expression/range/coefficient appears in this dataset. The
frozen suite keeps its holdout meaning; repeated tuning against its results
invalidates it, so treat one training round as final for that suite.

The training target is the *response style*: answer directly instead of a long
chain of thought, while remaining exactly correct on the same task formats.
That is a real capability edit of the model's behaviour (a learned response),
verified by the harness's paired frozen evaluation + PromotionGate before any
activation.

Usage: python scripts/export_verified_responses.py --out state/dataset-responses.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

VERSION = "verified-direct-responses-v1"
SEED = 20261206
MAX_RECORDS = 400

# The frozen evaluation cases: these exact task instances are the holdout and
# must never be generated here (qwen_learning/benchmark.py CASES).
FROZEN_ARITHMETIC = {"137 * 29 - 18"}
FROZEN_MINIMIZATION = {(1, -2, 1, -7, 1, -8, 0, 20)}
FROZEN_SQUARES = {(1, 48)}


def _arithmetic(rng: random.Random, index: int):
    while True:
        a = rng.randint(11, 97)
        b = rng.randint(7, 43)
        c = rng.randint(1, 900)
        if rng.random() < 0.5:
            prompt = "Return only the integer result of %d * %d - %d." % (a, b, c)
            answer = a * b - c
        else:
            d = rng.randint(0, 50)
            prompt = "Return only the integer result of %d + %d * %d - %d." % (a, b, c, d)
            answer = a + b * c - d
        if prompt == "Return only the integer result of 137 * 29 - 18.":
            continue
        return {"task": "arithmetic_answer", "prompt": prompt,
                "answer": str(answer), "index": index}


def _minimization(rng: random.Random, index: int):
    while True:
        # sums of squares with distinct integer centers; exhaustive small domain
        centers = [rng.randint(-6, 6) for _ in range(3)]
        hi = rng.randint(8, 18)
        if len(set(centers)) < 3:
            continue
        terms = " + ".join("(x%+d)^2" % (-center) if center else "x^2" for center in centers)
        prompt = ('For integer x from 0 to %d inclusive, minimize %s. '
                  'Return only JSON with keys "x" and "objective".' % (hi, terms))
        best = None
        for x in range(hi + 1):
            objective = sum((x - center) ** 2 for center in centers)
            if best is None or objective < best[1]:
                best = (x, objective)
        if set(centers) == {2, 7, 8} and hi == 20:
            continue
        answer = json.dumps({"x": best[0], "objective": best[1]}, sort_keys=True)
        return {"task": "integer_minimum_answer", "prompt": prompt,
                "answer": answer, "index": index}


def _squares(rng: random.Random, index: int):
    while True:
        start = rng.randint(1, 20)
        end = start + rng.randint(19, 60)
        if (start, end) == (1, 48):
            continue
        prompt = ("Return only a JSON array of the squares of the integers %d through %d "
                  "in ascending input order, no explanations." % (start, end))
        answer = json.dumps([i * i for i in range(start, end + 1)])
        return {"task": "squares_array_answer", "prompt": prompt,
                "answer": answer, "index": index}


def _record(item):
    return {
        "task": item["task"],
        "messages": [{"role": "user", "content": item["prompt"]},
                     {"role": "assistant", "content": item["answer"]}],
        "target": {"answer": item["answer"]},
        "verification": {"kind": "exact_python", "independent": True,
                         "frozen_suite_held_out": True},
        "dataset_version": VERSION,
    }


def generate(records: int = 80):
    if type(records) is not int or not 4 <= records <= MAX_RECORDS:
        raise ValueError("records must be an integer from 4 through %d" % MAX_RECORDS)
    rng = random.Random(SEED)
    items = []
    makers = (_arithmetic, _minimization, _squares)
    for index in range(records):
        items.append(makers[index % len(makers)](rng, index))
    return items


def write_dataset(path, records: int = 80):
    items = generate(records)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(_record(item), separators=(",", ":"), sort_keys=True) + "\n")
    payload = target.read_bytes()
    return {"version": VERSION, "path": str(target.resolve()),
            "records": len(items), "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload), "seed": SEED,
            "frozen_holdout": {"arithmetic": sorted(FROZEN_ARITHMETIC),
                               "minimization": [list(x) for x in FROZEN_MINIMIZATION],
                               "squares": [list(x) for x in FROZEN_SQUARES]}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--records", type=int, default=80)
    args = parser.parse_args(argv)
    summary = write_dataset(args.out, args.records)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
