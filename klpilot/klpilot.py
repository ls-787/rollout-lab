"""Replay KL penalty trajectories and isolate length- and example-sensitive decisions."""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Mapping, Optional, Sequence

ESTIMATORS = ("k1", "k2", "k3")


def numeric(v: Any, name: str, lo: float, hi: float) -> float:
    if type(v) not in (int, float) or not lo <= v <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return float(v)


def positive(v: Any, name: str) -> int:
    if type(v) is not int or not 1 <= v <= 10**15:
        raise ValueError(f"{name} must be a positive integer <= 1e15")
    return int(v)


def estimate(delta: float, kind: str = "k3", cap: float = 10.0) -> tuple[float, bool]:
    """Estimate one token's KL contribution from log policy minus log reference."""
    x = numeric(delta, "log ratio", -1e9, 1e9)
    c = numeric(cap, "cap", 1e-15, 1e30)
    if kind == "k1":
        value = x
    elif kind == "k2":
        value = x * x / 2
    elif kind == "k3":
        if x < -100:
            return c, True
        if abs(x) < 1e-4:
            value = x * x * (0.5 + x * (-1 / 6 + x * (1 / 24 - x / 120)))
        else:
            value = math.expm1(-x) + x
    else:
        raise ValueError("estimator must be k1, k2 or k3")
    return max(-c, min(c, value)), abs(value) > c


def update(beta: float, current: float, target: float, n_steps: int, horizon: int) -> float:
    """Apply one clipped proportional update. Reject nonpositive or nonfinite coefficients."""
    if (
        type(beta) not in (int, float)
        or type(current) not in (int, float)
        or not 0 < beta <= sys.float_info.max
        or not -sys.float_info.max <= current <= sys.float_info.max
    ):
        raise ValueError("invalid coefficient or observation")
    t = numeric(target, "target", 1e-15, 1e30)
    ratio = positive(n_steps, "n_steps") / positive(horizon, "horizon")
    factor = 1 + max(-0.2, min(0.2, current / t - 1)) * ratio
    after = beta * factor
    if after <= 0 or not math.isfinite(after):
        raise ValueError(
            "controller left the positive finite range, inspect n_steps and horizon"
        )
    return after


def inspect_rows(
    rows: Any, cap: float
) -> tuple[dict[str, list[tuple[str, int, float, int]]], list[str]]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("a batch needs rows")
    seen = set()
    skipped = []
    totals: dict[str, list[tuple[str, int, float, int]]] = {k: [] for k in ESTIMATORS}
    for row in rows:
        if not isinstance(row, Mapping) or set(row) - {"id", "policy", "reference", "mask"}:
            raise ValueError("unknown row fields")
        key = row.get("id")
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("unique string id required per batch")
        seen.add(key)
        p, q = row.get("policy"), row.get("reference")
        if not isinstance(p, list) or not isinstance(q, list) or len(p) != len(q):
            raise ValueError(f"{key}: unaligned log probabilities")
        mask = row.get("mask", [1] * len(p))
        if (
            not isinstance(mask, list)
            or len(mask) != len(p)
            or any(type(b) is not int or b not in (0, 1) for b in mask)
        ):
            raise ValueError("bad mask")
        values = [
            numeric(a, "policy", -1e9, 0) - numeric(b, "reference", -1e9, 0)
            for a, b, m in zip(p, q, mask)
            if m
        ]
        if not values:
            skipped.append(key)
            continue
        for kind in ESTIMATORS:
            pairs = [estimate(d, kind, cap) for d in values]
            totals[kind].append(
                (
                    key,
                    len(values),
                    math.fsum(v for v, _ in pairs),
                    sum(hit for _, hit in pairs),
                )
            )
    if not totals["k1"]:
        raise ValueError("fully masked batch")
    return totals, skipped


def aggregate(
    rows: list[tuple[str, int, float, int]], sequence: bool, target: float
) -> dict[str, Any]:
    amounts = [total / n if sequence else total for _, n, total, _ in rows]
    weights = [1 if sequence else n for _, n, _, _ in rows]
    denominator = sum(weights)
    # The denominator of every finite binary float is a power of two.
    # Align once so removing a huge term cannot discard the residual.
    ratios = [v.as_integer_ratio() for v in amounts]
    scale = max(den for _, den in ratios)
    units = [num * (scale // den) for num, den in ratios]
    whole = sum(units)
    current = (whole / scale) / denominator

    def direction(value: float) -> int:
        return (
            0
            if math.isclose(value, target, rel_tol=1e-12, abs_tol=1e-15)
            else (1 if value > target else -1)
        )

    sign = direction(current)
    pivotal = []
    if len(rows) > 1:
        for (key, tokens, subtotal, clipped), part, n, amount in zip(
            rows, units, weights, amounts
        ):
            other = ((whole - part) / scale) / (denominator - n)
            if direction(other) != sign:
                pivotal.append(
                    dict(
                        id=key,
                        tokens=tokens,
                        token_sum=subtotal,
                        contribution=amount / denominator,
                        capped=clipped,
                        without=other,
                        direction_without=direction(other),
                    )
                )
    return dict(current=current, direction=sign, pivotal=pivotal)


def replay(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping) or set(config) - {
        "initial",
        "target",
        "horizon",
        "batches",
        "cap",
    }:
        raise ValueError("invalid config")
    initial = numeric(config.get("initial"), "initial", 1e-15, 1e30)
    target = numeric(config.get("target"), "target", 1e-15, 1e30)
    horizon = positive(config.get("horizon"), "horizon")
    cap = numeric(config.get("cap", 10), "cap", 1e-15, 1e30)
    batches = config.get("batches")
    if not isinstance(batches, list) or not batches:
        raise ValueError("supply at least one batch")
    paths = {k: {a: initial for a in ("token", "sequence")} for k in ESTIMATORS}
    opposing = {k: 0 for k in ESTIMATORS}
    clipped = {k: 0 for k in ESTIMATORS}
    steps = []
    for index, batch in enumerate(batches):
        if not isinstance(batch, Mapping) or set(batch) != {"rows", "n_steps"}:
            raise ValueError("batch needs rows and n_steps")
        n_steps = positive(batch["n_steps"], "n_steps")
        totals, skipped = inspect_rows(batch["rows"], cap)
        detail: dict[str, Any] = {}
        for k, rows in totals.items():
            hits = sum(h for _, _, _, h in rows)
            clipped[k] += hits
            item: dict[str, Any] = dict(capped=hits)
            for unit, beta in paths[k].items():
                result = aggregate(rows, unit == "sequence", target)
                after = update(beta, result["current"], target, n_steps, horizon)
                item[unit] = dict(before=beta, after=after, **result)
                paths[k][unit] = after
            opposite = item["token"]["direction"] * item["sequence"]["direction"] < 0
            opposing[k] += int(opposite)
            detail[k] = dict(opposite=opposite, **item)
        steps.append(
            dict(
                batch=index,
                n_steps=n_steps,
                tokens=sum(row[1] for row in totals["k1"]),
                skipped=skipped,
                estimators=detail,
            )
        )
    return dict(
        summary=dict(final=paths, opposite_batches=opposing, capped_tokens=clipped),
        batches=steps,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", help="chronological batch JSON or - for stdin")
    p.add_argument("--summary", action="store_true")
    p.add_argument(
        "--check",
        choices=ESTIMATORS,
        help="exit 1 for an opposing direction under the named estimator",
    )
    a = p.parse_args(argv)
    try:
        if a.path == "-":
            cfg = json.load(sys.stdin)
        else:
            with open(a.path, encoding="utf-8") as f:
                cfg = json.load(f)
        r = replay(cfg)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(r["summary"] if a.summary else r, indent=2, allow_nan=False))
    return int(bool(a.check and r["summary"]["opposite_batches"][a.check]))


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with klpilot --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-klpilot")
        suffix = "share/ls787/klpilot/example.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.json"), "--summary"])


if __name__ == "__main__":
    raise SystemExit(_entry())
