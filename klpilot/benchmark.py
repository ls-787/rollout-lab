"""Replay sampled categorical probabilities against OpenRLHF forward estimates and controller."""

import argparse
import ast
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from klpilot import estimate, replay


def reference(root):
    sources = [
        (
            "utils.py",
            "bb0c73194c8a14173ebe15dff103f5a9440eb766f373444101a03ee9fca4af87",
            "compute_approx_kl",
        ),
        (
            "kl_controller.py",
            "c361744647ed284507c4643a68c06ac6056c0d6f1c575a036f8d1e0050abe30c",
            "AdaptiveKLController",
        ),
    ]
    scope = {"np": np, "torch": torch, "Optional": Optional}
    for file, digest, name in sources:
        source = (root / file).read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError("OpenRLHF source digest mismatch")
        tree = ast.parse(source)
        selected = next(
            n
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name
        )
        exec(compile(ast.Module(body=[selected], type_ignores=[]), file, "exec"), scope)
    return scope["compute_approx_kl"], scope["AdaptiveKLController"]


def fixtures():
    rng = random.Random(501)
    batches = []
    for i in range(72):
        rows = []
        for j in range(12):
            long = j < 3
            length = rng.randint(90, 160) if long else rng.randint(7, 16)
            gap = (0.23 if long == (i % 3 != 0) else 0.035) * rng.uniform(0.7, 1.3)
            row = dict(id=str(j), policy=[], reference=[], mask=[])
            for _ in range(length):
                p = rng.uniform(0.38, 0.62)
                q = p - gap
                if rng.random() >= p:
                    p, q = 1 - p, 1 - q
                row["policy"].append(math.log(p))
                row["reference"].append(math.log(max(q, 1e-8)))
                row["mask"].append(int(rng.random() > 0.1))
            rows.append(row)
        if i % 9 == 0:
            rows[1]["policy"][0] = -25.0
            rows[1]["reference"][0] = -0.1
            rows[1]["mask"][0] = 1
        batches.append(dict(n_steps=12, rows=rows))
    return dict(initial=0.08, target=0.065, horizon=420, batches=batches)


def run(path):
    direction_mismatches = 0
    compute, controller = reference(path)
    cfg = fixtures()
    ours = replay(cfg)
    max_val = max_path = 0.0
    checks = steps = 0
    for kind in ("k1", "k2", "k3"):
        controls = [
            controller(cfg["initial"], cfg["target"], cfg["horizon"]) for _ in range(2)
        ]
        for case, report in zip(cfg["batches"], ours["batches"], strict=True):
            arr = []
            for row in case["rows"]:
                a, b, mask = [
                    torch.tensor(row[key]) for key in ("policy", "reference", "mask")
                ]
                v = compute(a, b, kl_estimator=kind)[mask.bool()].double()
                arr.append(v)
                local = torch.tensor(
                    [
                        estimate(p - q, kind)[0]
                        for p, q, m in zip(
                            row["policy"], row["reference"], row["mask"], strict=True
                        )
                        if m
                    ],
                    dtype=torch.float64,
                )
                max_val = max(max_val, (v - local).abs().max().item())
                checks += len(v)
            observations = [
                torch.cat(arr).mean().item(),
                torch.stack([v.mean() for v in arr]).mean().item(),
            ]
            for unit, c, obs in zip(
                ("token", "sequence"), controls, observations, strict=True
            ):
                c.update(obs, case["n_steps"])
                local = report["estimators"][kind][unit]
                direction_mismatches += int(
                    not local["direction"]
                    == int(obs > cfg["target"]) - int(obs < cfg["target"])
                )
                max_path = max(max_path, abs(c.value - local["after"]))
                steps += 1
    if not (max_val < 1e-5 and max_path < 1e-7):
        raise AssertionError(
            "Reference check failed for max_val < 1e-05 and max_path < 1e-07"
        )
    s = ours["summary"]
    return dict(
        seed=501,
        batches=len(cfg["batches"]),
        contributions=checks,
        controller_steps=steps,
        direction_mismatches=direction_mismatches,
        estimate_tolerance=1e-5,
        coefficient_tolerance=1e-7,
        opposite=s["opposite_batches"],
        capped=s["capped_tokens"],
        final={
            k: {u: round(v, 7) for u, v in item.items()} for k, item in s["final"].items()
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("path", type=Path)
    args = p.parse_args()
    result = run(args.path)
    if (
        args.verify
        and json.loads(Path(__file__).with_name("results.json").read_text()) != result
    ):
        raise SystemExit("reference results changed")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
