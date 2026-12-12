"""Compare two TRL reward aggregations and verify the winner intervals with HiGHS."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from scipy.optimize import linprog
from trl.trainer.utils import nanstd

from rewardmixer import analyze

DIGEST = "e3f3281de0cfe9061d178819ffc4d4cbd0104fcf817d73b6ee7331fd56fff3de"


def source(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("unexpected file digest")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


NAMES = ["truthfulness", "honesty", "instruction_following", "helpfulness"]


def verify_interval(lines, j, interval, tol):
    m, b = lines[j]
    A = [[m2 - m] for m2, _ in lines]
    B = [b - b2 + tol for _, b2 in lines]
    options = {"primal_feasibility_tolerance": 1e-9}
    for objective in (1, -1):
        sol = linprog(
            [objective], A_ub=A, b_ub=B, bounds=[(0, 4)], method="highs", options=options
        )
        if interval is None:
            if not (sol.status == 2):
                raise AssertionError("Reference check failed for sol.status == 2")
        else:
            if not (
                sol.success and abs(sol.x[0] - interval[0 if objective == 1 else 1]) < 1e-6
            ):
                raise AssertionError(
                    "Reference check failed for sol.success and abs(sol.x[0] - interval[0 if objective == 1 else 1]) < 1e-06"
                )


def run(path):
    data = source(path)
    rows = []
    for i, r in enumerate(data):
        if not (len(r["completions"]) == 4):
            raise AssertionError("Reference check failed for len(r['completions']) == 4")
        for j, c in enumerate(r["completions"]):
            scores = {k: v["Rating"] for k, v in c["annotations"].items()}
            rows.append(
                dict(
                    id=str(j),
                    group=str(i),
                    scores={k: float(v) if v != "N/A" else None for k, v in scores.items()},
                )
            )
    tol = 1e-7
    cfg = dict(
        weights=dict.fromkeys(NAMES, 1), vary=NAMES[0], range=[0, 4], rows=rows, atol=tol
    )
    out = analyze(cfg)
    x = torch.tensor(
        [[r["scores"][k] or torch.nan for k in NAMES] for r in rows], dtype=torch.float64
    ).view(-1, 4, 4)
    normalized = (x - x.nanmean(1, keepdim=True)) / (nanstd(x, dim=1, keepdim=True) + 1e-4)
    # Reproduce TRL's sum-then-normalize with default group scaling, and its global second normalization.
    s = x.nansum(-1)
    z = normalized.nansum(-1)
    ga = (s - s.mean(1, keepdim=True)) / (nanstd(s, dim=1, keepdim=True) + 1e-4)
    gb = (z - z.mean()) / (nanstd(z) + 1e-4)
    normalized_lp = (x - x.nanmean(1, keepdim=True)) / (
        torch.stack(
            [
                torch.stack(
                    [
                        col[~col.isnan()].std()
                        if (~col.isnan()).sum() > 1
                        else torch.tensor(0.0, dtype=x.dtype)
                        for col in group.T
                    ]
                )
                for group in x
            ]
        ).unsqueeze(1)
        + 1e-4
    )
    worst = 0.0
    metrics = {}
    for mode, mat, adv in [
        ("sum_then_normalize", x, ga),
        ("normalize_then_sum", normalized_lp, gb),
    ]:
        observed = []
        intervals = 0
        new_winners = 0
        narrow = 0
        for i, group in enumerate(out["groups"]):
            items = group[mode]["rows"]
            observed.extend([r["advantage"] for r in items])
            other = False
            for j, r in enumerate(items):
                interval = r["winning_range"]
                if interval is not None:
                    if r["id"] not in group[mode]["winners"]:
                        other = True
                    narrow += int(interval[1] - interval[0] < 0.25)
                m = torch.nan_to_num(mat[i, :, 0]).tolist()
                b = mat[i, :, 1:].nansum(-1).tolist()
                verify_interval(list(zip(m, b, strict=True)), j, interval, tol)
                intervals += 1
            new_winners += int(other)
        e = (adv.flatten() - torch.tensor(observed, dtype=torch.float64)).abs().max().item()
        if not (e < 1e-6):
            raise AssertionError("Reference check failed for e < 1e-06")
        worst = max(worst, e)
        metrics[mode] = dict(
            lp_intervals=intervals,
            groups_with_additional_possible_winner=new_winners,
            winning_ranges_under_quarter=narrow,
        )
    return dict(
        **out["summary"],
        by_mode=metrics,
        max_abs_advantage_error=round(worst, 10),
        coefficients=len(rows) * 2,
        digest=DIGEST,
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
