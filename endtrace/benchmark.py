"""Replay seeded right-padded token fixtures with three published stop configurations."""

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import EosTokenCriteria, MaxLengthCriteria

from endtrace import audit

# The pinned generation configs and links are in BENCHMARK.md.
CONFIGS = {
    "Qwen2.5-0.5B-Instruct": ([151645, 151643], 151643),
    "Phi-3.5-mini-instruct": ([32007, 32001, 32000], 32000),
    "SmolLM2-135M-Instruct": ([2], 2),
}


def run():
    transformers_disagreements = 0
    rng = random.Random(881)
    results = {}
    for name, (eos, pad) in CONFIGS.items():
        rows = []
        width = 36
        limit = 24
        for i in range(640):
            n = rng.randint(1, 32)
            tokens = [rng.randint(40, 240) for _ in range(n)]
            if i % 4 != 0:
                tokens[rng.randrange(n)] = rng.choice(eos)
            rows.append(dict(id=str(i), ids=tokens + [pad] * (width - n), length=n))
        full = dict(eos=eos, limit=limit, drop_incomplete=True)
        report = audit(
            dict(pad=pad, reference=full, candidate=dict(full, eos=eos[0]), rows=rows)
        )
        matrix = torch.tensor([r["ids"] for r in rows])
        eos_check = EosTokenCriteria(eos)
        length_check = MaxLengthCriteria(limit)
        matches = []
        too_long = []
        for t in range(1, width + 1):
            matches.append(eos_check(matrix[:, :t], None).tolist())
            too_long.append(length_check(matrix[:, :t], None).tolist())
        false_pad = diffs = 0
        for i, rec in enumerate(report["rows"]):
            n = rows[i]["length"]

            def classify(j, length, matches=matches, too_long=too_long):
                for t in range(length):
                    if matches[t][j]:
                        return "stop", t + 1
                    if too_long[t][j]:
                        return "length", t + 1
                return "open", length

            expected = classify(i, n)
            false_pad += int(expected[0] != "stop" and classify(i, width)[0] == "stop")
            row = rec["reference"]
            transformers_disagreements += int(not (row["reason"], row["end"]) == expected)
            transformers_disagreements += int(
                not row["train_tokens"] == (expected[1] if expected[0] == "stop" else 0)
            )
            diffs += int(row["reason"] != rec["candidate"]["reason"])
        results[name] = dict(
            rows=len(rows),
            false_stops_if_padding_scanned=false_pad,
            changed_reason_with_single_eos=diffs,
            **report["summary"],
        )
    return dict(
        by_config=results, transformers_disagreements=transformers_disagreements, seed=881
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    result = run()
    if (
        args.verify
        and json.loads(Path(__file__).with_name("results.json").read_text()) != result
    ):
        raise SystemExit("reference results changed")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
