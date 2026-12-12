"""Trace group-relative reward coefficients through masking in one optimizer batch."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence


def number(value: Any, field: str) -> float:
    if type(value) not in (int, float) or not -1e100 <= value <= 1e100:
        raise ValueError(f"{field} must be a finite number of magnitude at most 1e100")
    return float(value)


def count(value: Any, field: str, upper: int = 10**12) -> int:
    if type(value) is not int or not 0 <= value <= upper:
        raise ValueError(f"{field} must be an integer in [0, {upper}]")
    return int(value)


@dataclass(frozen=True)
class Sample:
    group: str
    id: str
    reward: Optional[float]
    tokens: int
    kept: int
    truncated: bool
    logged: Optional[float]

    @classmethod
    def parse(cls, obj: Mapping[str, Any]) -> Sample:
        if not isinstance(obj, Mapping):
            raise ValueError("expected a JSON object")
        extra = set(obj) - {
            "group",
            "id",
            "tokens",
            "reward",
            "mask",
            "kept",
            "truncated",
            "logged",
        }
        if extra:
            raise ValueError(f"unexpected fields {sorted(extra)}")
        for field in ("group", "id"):
            if not isinstance(obj.get(field), str) or not obj[field].strip():
                raise ValueError(f"missing or blank {field}")
        if "reward" not in obj:
            raise ValueError("set reward to null for unscorable samples")
        reward = None if obj["reward"] is None else number(obj["reward"], "reward")
        size = count(obj.get("tokens"), "tokens")
        truncated = obj.get("truncated", False)
        if type(truncated) is not bool:
            raise ValueError("truncated must be boolean")
        if "mask" in obj:
            mask = obj["mask"]
            if "kept" in obj or not isinstance(mask, list) or len(mask) != size:
                raise ValueError(
                    "supply a mask matching tokens or a kept count, never both"
                )
            kept = sum(count(bit, "mask bit", 1) for bit in mask)
        else:
            kept = count(obj.get("kept", size), "kept", size)
        logged = number(obj["logged"], "logged") if obj.get("logged") is not None else None
        return cls(obj["group"], obj["id"], reward, size, kept, truncated, logged)


def coefficients(
    rows: Sequence[Sample], scale: str, batch_sd: float, epsilon: float = 1e-4
) -> tuple[Optional[float], list[float]]:
    values = [r.reward for r in rows if r.reward is not None]
    if not values:
        return None, [0.0] * len(rows)
    center = statistics.mean(values)
    divisor = 1.0
    if scale == "group":
        divisor = (statistics.stdev(values) if len(values) > 1 else 0.0) + epsilon
    elif scale == "batch":
        divisor = batch_sd + epsilon
    return center, [
        0.0 if row.reward is None else (row.reward - center) / divisor for row in rows
    ]


def audit(
    records: Iterable[Mapping[str, Any]],
    *,
    size: int,
    scale: str = "group",
    drop_truncated: bool = True,
    atol: float = 1e-7,
    denominator: Optional[int] = None,
    epsilon: float = 1e-4,
) -> dict[str, Any]:
    """Audit one batch. A group ID names one generation event, even for repeated prompts."""
    if count(size, "size") < 2 or scale not in ("group", "batch", "none"):
        raise ValueError("size must be >= 2 and scale must be group, batch or none")
    if type(drop_truncated) is not bool or number(atol, "atol") < 0:
        raise ValueError("invalid truncation policy or tolerance")
    if number(epsilon, "epsilon") < 1e-100:
        raise ValueError("epsilon must be at least 1e-100")
    if denominator is not None:
        count(denominator, "denominator", 10**18)
    groups: dict[str, list[Sample]] = defaultdict(list)
    seen = set()
    for i, record in enumerate(records, 1):
        try:
            row = Sample.parse(record)
        except ValueError as exc:
            raise ValueError(f"row {i}: {exc}") from exc
        key = (row.group, row.id)
        if key in seen:
            raise ValueError(f"duplicate sample {key}")
        seen.add(key)
        groups[row.group].append(row)
    if not groups:
        raise ValueError("empty batch")
    for group, rows in groups.items():
        if len(rows) != size:
            raise ValueError(f"group {group!r} has {len(rows)} rows, expected {size}")

    def kept(r: Sample) -> int:
        return 0 if drop_truncated and r.truncated else r.kept

    def sd(survivors: bool) -> float:
        vals = [
            r.reward
            for rs in groups.values()
            for r in rs
            if r.reward is not None and (not survivors or kept(r))
        ]
        return statistics.stdev(vals) if len(vals) > 1 else 0.0

    spread = sd(False)
    survivor_spread = sd(True)
    counts: Counter[str] = Counter()
    details = []
    for group, rows in groups.items():
        positive = negative = 0
        survivors = [r for r in rows if kept(r)]
        valid = [r.reward for r in rows if r.reward is not None]
        baseline, coeff = coefficients(rows, scale, spread, epsilon)
        after, alt = coefficients(survivors, scale, survivor_spread, epsilon)
        by_id = dict(zip([r.id for r in survivors], alt))
        entries = []
        for r, a in zip(rows, coeff):
            k = kept(r)
            b = by_id.get(r.id)
            mismatch = r.logged is not None and abs(a - r.logged) > atol
            counts["logged"] += int(r.logged is not None)
            counts["mismatches"] += int(mismatch)
            counts["raw_tokens"] += r.tokens
            counts["mask_excluded"] += r.tokens - r.kept
            counts["truncation_excluded"] += r.kept - k
            counts["retained_tokens"] += k
            counts["unscorable_rows"] += int(r.reward is None)
            counts["unscorable_tokens"] += k if r.reward is None else 0
            if abs(a) > atol:
                counts["nonzero_rows"] += 1
                counts["nonzero_tokens_before_mask"] += r.tokens
                if k:
                    counts["active_rows"] += 1
                    if a > 0:
                        positive += k
                    else:
                        negative += k
            if b is not None:
                if abs(b) > atol:
                    counts["recentered_active_tokens"] += k
                if abs(a) > atol and abs(b) > atol and (a < 0) != (b < 0):
                    counts["sign_flip_tokens"] += k
                if abs(a) > atol and abs(b) <= atol:
                    counts["lost_after_recentering"] += k
                if abs(a) <= atol and abs(b) > atol:
                    counts["gained_after_recentering"] += k
            entries.append(
                dict(
                    id=r.id,
                    reward=r.reward,
                    tokens=r.tokens,
                    truncated=r.truncated,
                    before_truncation_policy=r.kept,
                    logged=r.logged,
                    retained=k,
                    advantage=a,
                    recentered=b,
                    log_mismatch=mismatch,
                )
            )
        kind = (
            "unscorable"
            if not valid
            else "singleton"
            if len(valid) == 1
            else "flat"
            if len(set(valid)) == 1
            else "below_threshold"
            if not any(abs(x) > atol for x in coeff)
            else "fully_filtered"
            if not (positive or negative)
            else "one_sided"
            if not (positive and negative)
            else "two_sided"
        )
        counts[kind] += 1
        counts["positive_tokens"] += positive
        counts["negative_tokens"] += negative
        details.append(
            dict(
                group=group,
                status=kind,
                baseline=baseline,
                survivor_baseline=after,
                positive_tokens=positive,
                negative_tokens=negative,
                rows=entries,
            )
        )
    total = counts["retained_tokens"]
    active = counts["positive_tokens"] + counts["negative_tokens"]
    stats = {
        k: counts[k]
        for k in "raw_tokens mask_excluded truncation_excluded retained_tokens unscorable_rows unscorable_tokens nonzero_rows nonzero_tokens_before_mask active_rows positive_tokens negative_tokens recentered_active_tokens sign_flip_tokens lost_after_recentering gained_after_recentering logged mismatches".split()
    }
    return dict(
        scale=scale,
        drop_truncated=drop_truncated,
        epsilon=epsilon,
        atol=atol,
        summary=dict(
            groups=len(groups),
            rows=len(seen),
            **stats,
            active_tokens=active,
            active_fraction=(active / total if total else None),
            denominator_difference=None if denominator is None else denominator - total,
            statuses={
                s: counts[s]
                for s in "unscorable singleton flat below_threshold fully_filtered one_sided two_sided".split()
            },
        ),
        groups=details,
    )


def read(lines: Iterable[str]) -> Iterable[Mapping[str, Any]]:
    for n, line in enumerate(lines, 1):
        if line.strip():
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {n}: {exc}") from exc


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", help="one JSONL batch or - for stdin")
    p.add_argument("--size", type=int, required=True, help="generations per prompt event")
    p.add_argument("--scale", default="group", choices=["none", "group", "batch"])
    p.add_argument("--keep-truncated", action="store_true")
    p.add_argument(
        "--epsilon",
        type=float,
        default=1e-4,
        help="positive offset after the standard deviation",
    )
    p.add_argument("--atol", type=float, default=1e-7)
    p.add_argument("--denominator", type=int, help="reported active mask count")
    p.add_argument("--summary", action="store_true")
    p.add_argument(
        "--check",
        action="store_true",
        help="exit 1 for an empty effective batch, coefficient or denominator mismatch",
    )
    args = p.parse_args(argv)
    try:
        cfg: dict[str, Any] = dict(
            scale=args.scale,
            drop_truncated=not args.keep_truncated,
            size=args.size,
            atol=args.atol,
            epsilon=args.epsilon,
            denominator=args.denominator,
        )
        if args.path == "-":
            result = audit(read(sys.stdin), **cfg)
        else:
            with open(args.path, encoding="utf-8") as stream:
                result = audit(read(stream), **cfg)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    s = result["summary"]
    print(json.dumps(s if args.summary else result, indent=2, allow_nan=False))
    return int(
        args.check
        and (
            not s["active_tokens"]
            or bool(s["mismatches"])
            or bool(s["denominator_difference"])
        )
    )


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with grposcope --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.jsonl").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-grposcope")
        suffix = "share/ls787/grposcope/example.jsonl"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.jsonl"), "--size", "2", "--summary"])


if __name__ == "__main__":
    raise SystemExit(_entry())
