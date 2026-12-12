"""Audit sparse reward aggregation and solve the weight interval for every potential winner."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from fractions import Fraction
from typing import Any, Mapping, Optional, Sequence


def number(x: Any) -> float:
    if type(x) not in (int, float) or not -1e30 <= x <= 1e30:
        raise ValueError("expected a bounded, finite score or weight")
    return float(x)


def center(values: Sequence[Optional[float]]) -> tuple[float, float]:
    known = [v for v in values if v is not None]
    return (
        statistics.mean(known) if known else 0.0,
        (statistics.stdev(known) if len(known) > 1 else 0.0) + 1e-4,
    )


def standard(values: Sequence[Optional[float]]) -> list[float]:
    mean, div = center(values)
    return [(v - mean) / div if v is not None else 0.0 for v in values]


def windows(
    lines: Mapping[str, tuple[float, float]], lo: float, hi: float, atol: float = 0.0
) -> dict[str, Optional[list[float]]]:
    """Solve slope * w + intercept >= each competing line minus atol."""
    if lo > hi or atol < 0 or not all(math.isfinite(x) for x in (lo, hi, atol)):
        raise ValueError("invalid interval or tolerance")
    pairs = {k: (Fraction(m), Fraction(b)) for k, (m, b) in lines.items()}
    result: dict[str, Optional[list[float]]] = {}
    for key, (m, b) in pairs.items():
        left, right = Fraction(lo), Fraction(hi)
        for m2, b2 in pairs.values():
            diff = m - m2
            rhs = b2 - b - Fraction(atol)
            if diff > 0:
                left = max(left, rhs / diff)
            elif diff < 0:
                right = min(right, rhs / diff)
            elif rhs > 0:
                left = right + 1
                break
            if left > right:
                break
        result[key] = [float(left), float(right)] if left <= right else None
    return result


def analyze(spec: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(spec, Mapping) or set(spec) - {
        "weights",
        "vary",
        "range",
        "rows",
        "atol",
    }:
        raise ValueError("unexpected request fields")
    weights = spec.get("weights")
    if (
        not isinstance(weights, Mapping)
        or not weights
        or any(not isinstance(k, str) or not k.strip() for k in weights)
    ):
        raise ValueError("provide named weights")
    w = {k: number(v) for k, v in weights.items()}
    vary = spec.get("vary")
    if not isinstance(vary, str) or vary not in w:
        raise ValueError("vary must name a weight")
    bounds = spec.get("range")
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError("provide range [min, max]")
    lo, hi = map(number, bounds)
    if not lo <= w[vary] <= hi:
        raise ValueError("base weight must be in range")
    atol = number(spec.get("atol", 1e-9))
    if atol < 0:
        raise ValueError("atol must be nonnegative")
    groups: dict[str, dict[str, dict[str, Optional[float]]]] = {}
    rows = spec.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("provide rows")
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != {"group", "id", "scores"}:
            raise ValueError("each row needs group, id and scores")
        group, key = row["group"], row["id"]
        if (
            not isinstance(group, str)
            or not group.strip()
            or not isinstance(key, str)
            or not key.strip()
        ):
            raise ValueError("group and id must be nonempty strings")
        scores = row["scores"]
        if not isinstance(scores, Mapping) or set(scores) != set(w):
            raise ValueError("supply every score, using null for missing values")
        bucket = groups.setdefault(group, {})
        if key in bucket:
            raise ValueError(f"duplicate id {key} in {group}")
        bucket[key] = {k: (number(v) if v is not None else None) for k, v in scores.items()}

    results = []
    batch = []
    unscorable = changed = singleton = switches = 0
    missing = {name: 0 for name in w}
    for group, bucket in groups.items():
        valid = [
            key for key, item in bucket.items() if any(v is not None for v in item.values())
        ]
        unscorable += len(bucket) - len(valid)
        singleton += int(len(valid) == 1)
        normalized: dict[str, dict[str, float]] = {key: {} for key in bucket}
        raw: dict[str, dict[str, float]] = {key: {} for key in bucket}
        for name in w:
            column = [item[name] for item in bucket.values()]
            missing[name] += column.count(None)
            for key, x, z in zip(bucket, column, standard(column)):
                normalized[key][name] = z
                raw[key][name] = x or 0.0
        choices: dict[str, Any] = {}
        for mode, components in (
            ("sum_then_normalize", raw),
            ("normalize_then_sum", normalized),
        ):
            lines = {
                key: (
                    components[key][vary],
                    math.fsum(components[key][k] * v for k, v in w.items() if k != vary),
                )
                for key in valid
            }
            intervals = windows(lines, lo, hi, atol)
            scores_by_id = {k: math.fsum([m * w[vary], b]) for k, (m, b) in lines.items()}
            maximum = max(scores_by_id.values(), default=0.0)
            winners = sorted(
                k for k, value in scores_by_id.items() if maximum - value <= atol
            )
            scored = [scores_by_id.get(key) for key in bucket]
            if mode == "normalize_then_sum":
                batch.extend(scored)
            coefficients = (
                standard(scored) if mode == "sum_then_normalize" else [0.0] * len(bucket)
            )
            details = [
                dict(
                    id=key,
                    score=score,
                    advantage=a,
                    winning_range=intervals.get(key),
                    contributions={k: w[k] * v for k, v in components[key].items()}
                    if key in lines
                    else None,
                )
                for key, score, a in zip(bucket, scored, coefficients)
            ]
            choices[mode] = dict(winners=winners, rows=details)
        flips = (
            choices["sum_then_normalize"]["winners"]
            != choices["normalize_then_sum"]["winners"]
        )
        changed += int(flips)
        unique = flips and all(len(mode["winners"]) == 1 for mode in choices.values())
        switches += int(unique)
        kind = "unique_switch" if unique else "tie_change" if flips else "unchanged"
        results.append(dict(group=group, changed=flips, change_type=kind, **choices))
    it = iter(standard(batch))
    sign_changes = 0
    for res in results:
        for a, b in zip(
            res["sum_then_normalize"]["rows"], res["normalize_then_sum"]["rows"]
        ):
            b["advantage"] = next(it)
            sign_changes += int(
                a["advantage"] * b["advantage"] < 0
                and min(abs(a["advantage"]), abs(b["advantage"])) > 1e-10
            )
    return dict(
        vary=vary,
        weight=w[vary],
        atol=atol,
        summary=dict(
            groups=len(groups),
            rows=len(rows),
            unscorable=unscorable,
            singleton_groups=singleton,
            missing=missing,
            winner_set_changes=changed,
            unique_switches=switches,
            tie_changes=changed - switches,
            advantage_sign_changes=sign_changes,
        ),
        groups=results,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", help="JSON request or -")
    p.add_argument("--summary", action="store_true")
    p.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if winner sets differ or a row is unscorable",
    )
    args = p.parse_args(argv)
    try:
        if args.path == "-":
            spec = json.load(sys.stdin)
        else:
            with open(args.path, encoding="utf-8") as f:
                spec = json.load(f)
        result = analyze(spec)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    summary = result["summary"]
    print(json.dumps(summary if args.summary else result, indent=2, allow_nan=False))
    return int(args.check and bool(summary["winner_set_changes"] or summary["unscorable"]))


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with rewardmixer --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-rewardmixer")
        suffix = "share/ls787/rewardmixer/example.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.json"), "--summary"])


if __name__ == "__main__":
    raise SystemExit(_entry())
