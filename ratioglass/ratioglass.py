"""Compare rollout correction policies without exponentiating raw sequence products."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence

MODES = ("token_mask", "token_truncate", "sequence_mask", "sequence_truncate")


def numeric(x: Any, lo: float, hi: float, label: str) -> float:
    if type(x) not in (int, float) or not lo <= x <= hi:
        raise ValueError(f"{label} must be in [{lo}, {hi}]")
    return float(x)


@dataclass(frozen=True)
class Unit:
    key: str
    token: Optional[int]
    log_weight: float
    length: int


def collect(
    rows: Iterable[Mapping[str, Any]], level: str, missing: str
) -> tuple[list[Unit], dict[str, int]]:
    units = []
    seen = set()
    unscored = excluded = empty = 0
    for i, row in enumerate(rows, 1):
        if not isinstance(row, Mapping) or set(row) - {"id", "old", "sampling", "mask"}:
            raise ValueError(f"invalid fields on row {i}")
        key = row.get("id")
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError(f"row {i} needs a unique, non-empty id")
        seen.add(key)
        old, sample = row.get("old"), row.get("sampling")
        if (
            not isinstance(old, list)
            or not isinstance(sample, list)
            or len(old) != len(sample)
        ):
            raise ValueError(f"{key} needs aligned old and sampling arrays")
        mask = row.get("mask", [1] * len(old))
        if (
            not isinstance(mask, list)
            or len(mask) != len(old)
            or any(type(b) is not int or b not in (0, 1) for b in mask)
        ):
            raise ValueError(f"{key} needs an aligned binary mask")
        logs = []
        for t, (a, b, keep) in enumerate(zip(old, sample, mask)):
            if not keep:
                excluded += 1
                continue
            lp = numeric(a, -1e9, 0, "old log probability")
            if b is None:
                if missing == "error":
                    raise ValueError(
                        f"missing sampling log probability for {key} at token {t}"
                    )
                unscored += 1
                delta = 0.0
            else:
                delta = lp - numeric(b, -1e9, 0, "sampling log probability")
            logs.append(delta)
            if level == "token":
                units.append(Unit(key, t, delta, 1))
        if not logs:
            empty += 1
        elif level == "sequence":
            units.append(Unit(key, None, math.fsum(logs), len(logs)))
    if not units:
        raise ValueError("no unmasked tokens")
    return units, dict(
        sequences=len(seen),
        empty_sequences=empty,
        excluded_tokens=excluded,
        unit_imputed_tokens=unscored,
        units=len(units),
        tokens=sum(u.length for u in units),
    )


def distribution(logs: Sequence[Optional[float]]) -> tuple[list[float], Optional[float]]:
    peak = max((v for v in logs if v is not None), default=None)
    if peak is None:
        return [0.0] * len(logs), None
    weights = [0.0 if v is None else math.exp(v - peak) for v in logs]
    z = math.fsum(weights)
    return [w / z for w in weights], peak + math.log(z)


def describe(
    units: list[Unit], logs: Sequence[Optional[float]], baseline: list[float]
) -> dict[str, Any]:
    mass, log_z = distribution(logs)
    kept = sum(v is not None for v in logs)
    tokens = sum(u.length for u, v in zip(units, logs) if v is not None)
    top = max(range(len(mass)), key=mass.__getitem__)
    ess = 1 / math.fsum(x * x for x in mass) if kept else 0.0
    drift = math.fsum(abs(x - y) for x, y in zip(mass, baseline)) * 0.5 if kept else None
    if kept:
        ess = min(float(kept), max(1.0, ess))
        drift = min(1.0, drift or 0.0)
    return dict(
        support=kept,
        retained_tokens=tokens,
        ess=ess,
        ess_fraction=ess / len(units),
        log_total_weight=log_z,
        total_variation=drift,
        largest_share=mass[top] if kept else None,
        largest_unit=dict(id=units[top].key, token=units[top].token) if kept else None,
    )


def sweep(
    rows: Iterable[Mapping[str, Any]],
    caps: Iterable[float],
    *,
    mode: str = "sequence_truncate",
    floor: float = 0.0,
    min_ess: float = 0.5,
    min_support: float = 0.9,
    missing: str = "error",
) -> dict[str, Any]:
    """Choose the smallest normalized weight distortion among feasible caps."""
    if mode not in MODES or missing not in ("error", "unit"):
        raise ValueError("invalid correction mode or missing-data policy")
    floor = numeric(floor, 0, 1, "floor")
    min_ess = numeric(min_ess, 0, 1, "min_ess")
    min_support = numeric(min_support, 0, 1, "min_support")
    grid = sorted(set(numeric(c, 1, 1e100, "cap") for c in caps))
    if not grid:
        raise ValueError("at least one cap is required")
    level, action = mode.split("_")
    units, stats = collect(rows, level, missing)
    raw = [u.log_weight for u in units]
    baseline, _ = distribution(raw)
    lo = math.log(floor) if floor else -math.inf
    trials = []
    for cap in grid:
        hi = math.log(cap)
        corrected: list[Optional[float]] = []
        low = high = hits = 0
        for u in units:
            v = u.log_weight
            if v < lo or v > hi:
                low += int(v < lo)
                high += int(v > hi)
                hits += u.length
                corrected.append(None if action == "mask" else max(lo, min(hi, v)))
            else:
                corrected.append(v)
        info = describe(units, corrected, baseline)
        eligible = bool(
            info["support"]
            and info["ess_fraction"] >= min_ess
            and info["support"] / len(units) >= min_support
        )
        trials.append(
            dict(
                cap=cap,
                below=low,
                above=high,
                affected_tokens=hits,
                eligible=eligible,
                **info,
            )
        )
    acceptable = [trial for trial in trials if trial["eligible"]]
    best = (
        min(acceptable, key=lambda v: (v["total_variation"], -v["cap"]))
        if acceptable
        else None
    )
    return dict(
        mode=mode,
        floor=floor,
        min_ess=min_ess,
        min_support=min_support,
        missing=missing,
        counts=stats,
        raw=describe(units, raw, baseline),
        candidates=trials,
        selected_cap=best["cap"] if best else None,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", help="JSONL log probabilities or -")
    p.add_argument("--caps", type=float, nargs="+", required=True)
    p.add_argument("--floor", type=float, default=0.0)
    p.add_argument("--mode", choices=MODES, default="sequence_truncate")
    p.add_argument("--missing", choices=("unit", "error"), default="error")
    p.add_argument(
        "--min-ess",
        type=float,
        default=0.5,
        help="minimum ESS divided by original unit count",
    )
    p.add_argument("--min-support", type=float, default=0.9)
    p.add_argument(
        "--require", action="store_true", help="exit 1 when all policies fail constraints"
    )
    a = p.parse_args(argv)
    try:

        def check(stream: Iterable[str]) -> dict[str, Any]:
            return sweep(
                (json.loads(line) for line in stream if line.strip()),
                a.caps,
                mode=a.mode,
                floor=a.floor,
                min_ess=a.min_ess,
                min_support=a.min_support,
                missing=a.missing,
            )

        if a.path == "-":
            result = check(sys.stdin)
        else:
            with open(a.path, encoding="utf-8") as f:
                result = check(f)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(result, allow_nan=False, indent=2))
    return int(a.require and result["selected_cap"] is None)


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with ratioglass --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.jsonl").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-ratioglass")
        suffix = "share/ls787/ratioglass/example.jsonl"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main(
        [
            str(samples / "example.jsonl"),
            "--mode",
            "sequence_truncate",
            "--caps",
            "1",
            "2",
            "4",
            "8",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(_entry())
