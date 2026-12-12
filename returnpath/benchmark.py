"""Check GAE against TorchRL and the masked terminal return calculation in verl."""

import argparse
import ast
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch
from torchrl.objectives.value.functional import generalized_advantage_estimate

from returnpath import replay


def load_verl(path):
    raw = path.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "6152f0bbf5af8550930cc1944dff108f0f26272f2f16d1644bfefff7f9d69d2d"
    ):
        raise ValueError("wrong verl revision")
    node = next(
        r
        for r in ast.parse(raw).body
        if isinstance(r, ast.FunctionDef) and r.name == "compute_gae_advantage_return"
    )
    node.decorator_list = []
    scope = {"torch": torch, "verl_F": SimpleNamespace(masked_whiten=lambda adv, mask: adv)}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[node.name]


def tensor(values):
    return torch.tensor(values, dtype=torch.float64).reshape(-1, 1)


def rl_control(ep, gamma, lam, clock):
    rs = []
    ds = []
    vs = []
    for m, r, v in zip(ep["mask"], ep["rewards"], ep["values"], strict=True):
        if m:
            vs.append(v)
            rs.append(r)
            ds.append(gamma)
        elif clock == "position":
            rs[-1] += ds[-1] * r
            ds[-1] *= gamma
        else:
            rs[-1] += r
    done = torch.zeros(len(vs), 1, dtype=torch.bool)
    done[-1] = True
    terminal = done if ep["end"] == "terminal" else torch.zeros_like(done)
    return generalized_advantage_estimate(
        tensor(ds),
        lam,
        tensor(vs),
        tensor(vs[1:] + [ep["bootstrap"]]),
        tensor(rs),
        done,
        terminal,
    )


def run(path):
    mismatches = 0
    baseline = load_verl(path)
    rng = random.Random(4213)
    gamma = 0.9375
    lam = 0.875
    episodes = []
    for i in range(256):
        mask = [1] + [int(rng.random() > 0.55) for _ in range(63)]
        values = [rng.uniform(-1, 1) for _ in mask]
        rewards = [
            rng.uniform(-0.5, 0.5) if (m or i >= 128) and rng.random() < 0.22 else 0.0
            for m in mask
        ]
        episodes.append(
            dict(
                id=str(i),
                end="terminal" if i < 128 else "truncated",
                bootstrap=0.0 if i < 128 else rng.uniform(-2, 2),
                mask=mask,
                rewards=rewards,
                values=values,
            )
        )
    cfg = {"gamma": gamma, "lambda": lam, "episodes": episodes}
    actions = replay(cfg)
    positions = replay(dict(cfg, clock="position"))
    rl = 0
    for clock, output in [("action", actions), ("position", positions)]:
        for e, rep in zip(episodes, output["episodes"], strict=True):
            adv, targets = rl_control(e, gamma, lam, clock)
            for field, ref in (("advantage", adv), ("target", targets)):
                mismatches += int(
                    (
                        ~torch.isclose(
                            tensor([r[field] for r in rep["actions"]]),
                            ref,
                            atol=1e-11,
                            rtol=0,
                        )
                    ).sum()
                )
                torch.testing.assert_close(
                    tensor([r[field] for r in rep["actions"]]), ref, rtol=0, atol=1e-11
                )
            rl += len(adv)
    first = episodes[:128]
    rw, v, m = [
        torch.tensor([ep[k] for ep in first], dtype=torch.float64)
        for k in ("rewards", "values", "mask")
    ]
    _, returns = baseline(rw, v, m, gamma, lam)
    expected = tensor(
        [r["target"] for ep in actions["episodes"][:128] for r in ep["actions"]]
    )
    torch.testing.assert_close(
        returns[m.bool()].reshape(-1, 1), expected, atol=1e-11, rtol=0
    )
    mismatches += int(
        (
            ~torch.isclose(returns[m.bool()].reshape(-1, 1), expected, atol=1e-11, rtol=0)
        ).sum()
    )
    summary = actions["summary"]
    summary["max_bootstrap_effect"] = round(summary["max_bootstrap_effect"], 8)
    return dict(
        seed=4213,
        action_clock=summary,
        torchrl_action_checks=rl,
        verl_return_checks=len(expected),
        atol=1e-11,
        disagreements=mismatches,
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
