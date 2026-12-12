"""Forecast full-round budgets for collecting nonconstant reward groups."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from typing import Any, Mapping, Optional, Sequence


def integer(v: Any, name: str, low: int = 1) -> int:
    if type(v) is not int or v < low:
        raise ValueError(f"{name} must be an integer >= {low}")
    return int(v)


def measure(history: Sequence[Sequence[Sequence[float]]]) -> tuple[list[int], int, int]:
    """Turn rounds of prompt groups into survivor counts without imputing missing scores."""
    if not isinstance(history, list) or not history:
        raise ValueError("empty history")
    batch = size = 0
    counts = []
    for i, block in enumerate(history):
        if not isinstance(block, list) or not block or (batch and len(block) != batch):
            raise ValueError(f"round {i} has a different batch size or is empty")
        batch = len(block)
        hits = 0
        for group in block:
            if (
                not isinstance(group, list)
                or len(group) < 2
                or (size and len(group) != size)
            ):
                raise ValueError(f"expected aligned groups of at least two in round {i}")
            size = len(group)
            if any(type(v) not in (int, float) or not -1e100 <= v <= 1e100 for v in group):
                raise ValueError(f"missing or nonfinite metric in round {i}")
            hits += int(min(group) != max(group))
        counts.append(hits)
    return counts, batch, size


def arrival(
    target: int,
    batch: int,
    rounds: int,
    p: float,
    posterior: Optional[tuple[float, float]] = None,
) -> list[float]:
    """CDF of the target-th success at batch boundaries using log waiting-time recurrences."""
    if posterior is None and p == 0:
        return [0.0] * rounds
    if posterior is None and p == 1:
        return [float(r * batch >= target) for r in range(1, rounds + 1)]
    if target > batch * rounds:
        return [0.0] * rounds
    if posterior is None:
        logprob = target * math.log(p)
    else:
        a, b = posterior
        logprob = math.fsum(math.log((a + i) / (a + b + i)) for i in range(target))
    n = target
    cumulative = 0.0
    curve = []
    for r in range(1, rounds + 1):
        masses = []
        while n <= r * batch:
            masses.append(math.exp(logprob))
            ratio = (b + n - target) / (a + b + n) if posterior is not None else 1 - p
            logprob += math.log(n / (n - target + 1)) + math.log(ratio)
            n += 1
        cumulative = min(1.0, cumulative + math.fsum(masses))
        curve.append(cumulative)
    return curve


def empirical(hist: Counter[int], target: int, rounds: int) -> list[float]:
    """Convolve the observed per-round counts with the target as an absorbing state."""
    total = sum(hist.values())
    state = {0: 1.0}
    curve = []
    for _ in range(rounds):
        nxt: dict[int, float] = {}
        for sofar, pr in state.items():
            if sofar == target:
                nxt[target] = nxt.get(target, 0.0) + pr
                continue
            for hits, count in hist.items():
                j = min(target, sofar + hits)
                nxt[j] = nxt.get(j, 0.0) + pr * (count / total)
        state = nxt
        curve.append(min(1.0, state.get(target, 0.0)))
    return curve


def forecast(
    counts: Sequence[int],
    *,
    batch: int,
    target: int,
    rounds: int,
    confidence: float = 0.95,
    prior: Sequence[float] = (1, 1),
) -> dict[str, Any]:
    """Compare independent draws, one uncertain shared rate and resampled release rounds."""
    for name, val in (("batch", batch), ("target", target), ("rounds", rounds)):
        integer(val, name)
    if (
        not isinstance(counts, (tuple, list))
        or not counts
        or any(integer(x, "count", 0) > batch for x in counts)
    ):
        raise ValueError("one valid survivor count per round required")
    if type(confidence) not in (float, int) or not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one")
    if (
        not isinstance(prior, (tuple, list))
        or len(prior) != 2
        or any(type(x) not in (int, float) or not 1e-6 <= x <= 1e6 for x in prior)
    ):
        raise ValueError("expected positive beta prior parameters in [1e-6, 1e6]")
    hist = Counter(counts)
    if (
        rounds * batch > 5_000_000
        or rounds > 100_000
        or rounds * min(target + 1, rounds * batch + 1) * len(hist) > 30_000_000
    ):
        raise ValueError("horizon too large for the exact round model")
    hits = sum(counts)
    seen = len(counts) * batch
    rate = hits / seen
    post = (hits + float(prior[0]), seen - hits + float(prior[1]))
    curves = dict(
        independent=arrival(target, batch, rounds, rate),
        shared_rate=arrival(target, batch, rounds, rate, post),
        round_resample=empirical(hist, target, rounds),
    )
    summaries = {}
    for key, curve in curves.items():
        first = next((i for i, v in enumerate(curve, 1) if v >= confidence), None)
        expected = 1 + math.fsum(1 - v for v in curve[:-1])
        summaries[key] = dict(
            first_round=first,
            groups_budget=None if first is None else first * batch,
            probability_by_cap=curve[-1],
            expected_rounds_capped=expected,
            expected_groups_capped=expected * batch,
        )
    joint = next(
        (
            r
            for r in range(1, rounds + 1)
            if all(c[r - 1] >= confidence for c in curves.values())
        ),
        None,
    )
    return dict(
        target=target,
        confidence=confidence,
        rounds=rounds,
        batch=batch,
        observed_groups=seen,
        survivors=hits,
        rate=rate,
        posterior=list(post),
        histogram={str(k): v for k, v in sorted(hist.items())},
        models=summaries,
        all_models_round=joint,
        cdf=curves,
    )


def analyze(data: Mapping[str, Any]) -> dict[str, Any]:
    if (
        not isinstance(data, Mapping)
        or not {"history", "rounds", "target"} <= set(data)
        or set(data) - {"history", "rounds", "target", "confidence", "prior"}
    ):
        raise ValueError(
            "expected history, target, rounds and optional confidence and prior"
        )
    counts, batch, size = measure(data["history"])
    result = forecast(
        counts,
        batch=batch,
        target=data["target"],
        rounds=data["rounds"],
        confidence=data.get("confidence", 0.95),
        prior=data.get("prior", (1, 1)),
    )
    joint = result["all_models_round"]
    result.update(
        group_size=size, completions_budget=None if joint is None else joint * batch * size
    )
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", help="JSON history or -")
    p.add_argument("--summary", action="store_true", help="omit probability curves")
    p.add_argument(
        "--require",
        action="store_true",
        help="exit 1 if the cap fails under any of the three models",
    )
    a = p.parse_args(argv)
    try:
        if a.path == "-":
            data = json.load(sys.stdin)
        else:
            with open(a.path, encoding="utf-8") as f:
                data = json.load(f)
        report = analyze(data)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    if a.summary:
        del report["cdf"]
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(a.require and report["all_models_round"] is None)


if __name__ == "__main__":
    raise SystemExit(main())
