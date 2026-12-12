"""Recover corrected weights from TRL's loss derivatives on seeded binary-token rollouts."""

import argparse
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from trl.trainer.grpo_trainer import GRPOTrainer

from ratioglass import MODES, sweep


def trainer(old, mode, low, cap):
    return SimpleNamespace(
        model=SimpleNamespace(training=False),
        accelerator=SimpleNamespace(
            device=torch.device("cpu"), gather=lambda x: x, reduce=lambda x, **kw: x
        ),
        _metrics={"eval": defaultdict(list)},
        _get_per_token_logps_and_entropies=lambda *args, **kwargs: (
            old,
            torch.zeros_like(old),
            None,
        ),
        aux_loss_enabled=False,
        _entropy_bonus_enabled=False,
        top_entropy_quantile=1.0,
        vllm_importance_sampling_mode=mode,
        vllm_importance_sampling_correction=True,
        vllm_importance_sampling_clip_min=low,
        vllm_importance_sampling_clip_max=cap,
        use_vllm=True,
        off_policy_mask_threshold=None,
        importance_sampling_level="token",
        beta=0.0,
        epsilon_low=0.2,
        epsilon_high=0.2,
        loss_type="bnpo",
        args=SimpleNamespace(delta=None),
    )


def trace():
    rng = random.Random(705)
    rows = []
    for i in range(80):
        length = rng.randrange(15, 97)
        mask = [int(t < length and (t + 2) % 11 != 0) for t in range(96)]
        old, sampling = [], []
        for _ in mask:
            q = rng.uniform(0.2, 0.8)
            p = min(0.99, max(0.01, q + rng.gauss(0, 0.08)))
            pos = rng.random() < q
            old.append(math.log(p if pos else 1 - p))
            sampling.append(None if rng.random() < 0.01 else math.log(q if pos else 1 - q))
        rows.append(dict(id=str(i), old=old, sampling=sampling, mask=mask))
    return rows


def run():
    rows = trace()
    old = torch.tensor([r["old"] for r in rows], dtype=torch.float64)
    sample = torch.tensor(
        [[a if a is not None else math.nan for a in r["sampling"]] for r in rows],
        dtype=old.dtype,
    )
    mask = torch.tensor([r["mask"] for r in rows])
    ids = torch.ones_like(mask)
    results = {}
    n = 0
    floor = 0.2
    caps = [1.0, 1.5, 2.0, 3.0, 8.0, 32.0]
    for mode in MODES:
        report = sweep(
            rows, caps, mode=mode, floor=floor, min_support=0.7, min_ess=0.5, missing="unit"
        )
        cases = []
        for test in report["candidates"]:
            stub = trainer(old, mode, floor, test["cap"])
            advantages = torch.ones_like(old, requires_grad=True)
            batch = dict(
                prompt_ids=ids[:, :1],
                prompt_mask=ids[:, :1],
                completion_ids=ids,
                completion_mask=mask,
                old_per_token_logps=old,
                sampling_per_token_logps=sample,
                advantages=advantages,
            )
            loss = GRPOTrainer._compute_loss(stub, stub.model, batch)
            weights = -torch.autograd.grad(loss, advantages)[0] * mask.sum()
            w = weights[:, 0] if mode.startswith("sequence") else weights[mask.bool()]
            # The generator keeps token 0 in every sequence.
            if not (mask[:, 0].all()):
                raise AssertionError("Reference check failed for mask[:, 0].all()")
            ess = (w.sum() ** 2 / (w * w).sum()).item()
            frac = stub._metrics["eval"][
                "sampling/frac_modified_importance_sampling_ratio"
            ][0]
            if not (abs(ess - test["ess"]) < 1e-8):
                raise AssertionError(
                    "Reference check failed for abs(ess - test['ess']) < 1e-08"
                )
            if not (int((w > 0).sum()) == test["support"]):
                raise AssertionError(
                    "Reference check failed for int((w > 0).sum()) == test['support']"
                )
            if not (int((weights > 0).sum()) == test["retained_tokens"]):
                raise AssertionError(
                    "Reference check failed for int((weights > 0).sum()) == test['retained_tokens']"
                )
            if not (round(frac * w.numel()) == test["above"] + test["below"]):
                raise AssertionError(
                    "Reference check failed for round(frac * w.numel()) == test['above'] + test['below']"
                )
            if not (abs(math.log(w.sum().item()) - test["log_total_weight"]) < 1e-10):
                raise AssertionError(
                    "Reference check failed for abs(math.log(w.sum().item()) - test['log_total_weight']) < 1e-10"
                )
            if not (abs(w.max().item() / w.sum().item() - test["largest_share"]) < 1e-10):
                raise AssertionError(
                    "Reference check failed for abs(w.max().item() / w.sum().item() - test['largest_share']) < 1e-10"
                )
            n += 1
            cases.append(
                dict(
                    cap=test["cap"],
                    ess_fraction=round(test["ess_fraction"], 6),
                    support=test["support"],
                    affected=test["affected_tokens"],
                    tv=round(test["total_variation"], 6),
                )
            )
        results[mode] = dict(
            raw_ess_fraction=round(report["raw"]["ess_fraction"], 6),
            selected=report["selected_cap"],
            candidates=cases,
        )
    return dict(results=results, policies_verified=n, counts=report["counts"], seed=705)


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
