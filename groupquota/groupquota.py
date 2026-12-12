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


def backtest(
    counts: Sequence[int],
    *,
    window: int,
    batch: int,
    target: int,
    rounds: int,
    confidence: float = 0.95,
    prior: Sequence[float] = (1, 1),
) -> dict[str, Any]:
    """Rolling forecasts with full holdout horizons. Budget choices never read future counts."""
    integer(window, "window")
    integer(batch, "batch")
    integer(rounds, "rounds")
    if not isinstance(counts, (tuple, list)) or len(counts) < window + rounds:
        raise ValueError("need training window plus a full holdout horizon")
    if any(integer(v, "count", 0) > batch for v in counts):
        raise ValueError("count exceeds batch")
    forecasts = []
    issued = hits = full_hits = 0
    spent = 0
    for origin in range(window, len(counts) - rounds + 1):
        train = counts[origin - window : origin]
        plan = forecast(
            train,
            batch=batch,
            target=target,
            rounds=rounds,
            confidence=confidence,
            prior=prior,
        )
        budget = plan["all_models_round"]
        actual = sum(counts[origin : origin + rounds])
        full_hits += int(actual >= target)
        success = None
        if budget is not None:
            issued += 1
            spent += budget
            success = sum(counts[origin : origin + budget]) >= target
            hits += int(success)
        forecasts.append(
            dict(origin=origin, budget=budget, hit=success, survivors_by_cap=actual)
        )
    return dict(
        window=window,
        horizon=rounds,
        target=target,
        confidence=confidence,
        windows=len(forecasts),
        issued=issued,
        without_budget=len(forecasts) - issued,
        hits=hits,
        coverage=hits / issued if issued else None,
        at_cap_hits=full_hits,
        mean_budget=spent / issued if issued else None,
        forecasts=forecasts,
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
    p.add_argument(
        "--backtest",
        type=int,
        metavar="WINDOW",
        help="estimate budgets from the preceding WINDOW rounds and score the next horizon",
    )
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
        if a.backtest is not None:
            counts, width, _ = measure(data["history"])
            report = backtest(
                counts,
                batch=width,
                window=a.backtest,
                target=data["target"],
                rounds=data["rounds"],
                confidence=data.get("confidence", 0.95),
                prior=data.get("prior", (1, 1)),
            )
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    if a.summary:
        del report["cdf" if a.backtest is None else "forecasts"]
    print(json.dumps(report, indent=2, allow_nan=False))
    if a.backtest is not None:
        return int(a.require and report["without_budget"] > 0)
    return int(a.require and report["all_models_round"] is None)


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with groupquota --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-groupquota")
        suffix = "share/ls787/groupquota/example.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.json"), "--summary"])


if __name__ == "__main__":
    raise SystemExit(_entry())
