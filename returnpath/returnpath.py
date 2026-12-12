"""Reconstruct action-level GAE through tool observations, timeouts and clock choices."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence


def value(x: Any, field: str) -> float:
    if type(x) not in (int, float) or not -1e90 <= x <= 1e90:
        raise ValueError(f"invalid {field}")
    return float(x)


def rate(x: Any, field: str) -> float:
    if not 0 <= value(x, field) <= 1:
        raise ValueError(f"{field} must lie in [0,1]")
    return float(x)


@dataclass(frozen=True)
class Decision:
    start: int
    end: int
    estimate: float
    rewards: tuple[float, ...]


def extract(episode: Mapping[str, Any]) -> tuple[list[Decision], float]:
    if not isinstance(episode, Mapping) or set(episode) - {
        "id",
        "end",
        "bootstrap",
        "mask",
        "rewards",
        "values",
    }:
        raise ValueError("invalid episode fields")
    end = episode.get("end")
    if end not in ("terminal", "truncated"):
        raise ValueError("declare terminal or truncated")
    if end == "terminal":
        if "bootstrap" in episode and value(episode["bootstrap"], "bootstrap") != 0:
            raise ValueError("terminal episodes have no bootstrap")
        boot = 0.0
    else:
        boot = value(
            episode.get("bootstrap"), "final state bootstrap required on truncation"
        )
    mask, rs, vs = (episode.get(k) for k in ("mask", "rewards", "values"))
    if (
        not isinstance(mask, list)
        or not isinstance(rs, list)
        or not isinstance(vs, list)
        or not mask
        or not len(mask) == len(rs) == len(vs)
    ):
        raise ValueError("provide nonempty aligned mask, rewards and values")
    if any(type(x) is not int or x not in (0, 1) for x in mask):
        raise ValueError("mask must be binary")
    ids = [i for i, m in enumerate(mask) if m]
    if not ids:
        raise ValueError("episode has no decision")
    rewards = [value(r, "reward") for r in rs]
    if any(rewards[: ids[0]]):
        raise ValueError("reward before first decision has no owner")
    for i, m in enumerate(mask):
        if not m and vs[i] is not None:
            value(vs[i], "observation value")
    decisions = [
        Decision(i, j, value(vs[i], "decision value"), tuple(rewards[i:j]))
        for i, j in zip(ids, ids[1:] + [len(mask)])
    ]
    return decisions, boot


def compute(
    steps: Sequence[Decision], bootstrap: float, gamma: float, lam: float, clock: str
) -> list[dict[str, Any]]:
    """Decay the trace by lambda once per decision. Gamma may tick per position."""
    result = []
    nxt = bootstrap
    carry = 0.0
    for step in reversed(steps):
        count = step.end - step.start
        if clock == "action":
            effective = math.fsum(step.rewards)
            discount = gamma
        else:
            effective = math.fsum((gamma**i) * r for i, r in enumerate(step.rewards))
            discount = gamma**count
        delta = effective + discount * nxt - step.estimate
        carry = delta + discount * lam * carry
        result.append(
            dict(
                index=step.start,
                until=step.end,
                reward=effective,
                discount=discount,
                delta=delta,
                advantage=carry,
                target=carry + step.estimate,
            )
        )
        nxt = step.estimate
    return result[::-1]


def replay(data: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(data, Mapping) or set(data) - {
        "gamma",
        "lambda",
        "clock",
        "episodes",
        "atol",
    }:
        raise ValueError("unexpected request fields")
    gamma = rate(data.get("gamma"), "gamma")
    lam = rate(data.get("lambda"), "lambda")
    atol = value(data.get("atol", 1e-9), "atol")
    clock = data.get("clock", "action")
    if clock not in ("action", "position") or atol < 0:
        raise ValueError("unknown clock or negative tolerance")
    episodes = data.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("empty episodes")
    seen = set()
    details = []
    affected = opposite = timeout = changed_sign = tools = total = truncated = 0
    maximum = 0.0
    for ep in episodes:
        steps, boot = extract(ep)
        key = ep.get("id")
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("episode IDs must be unique nonempty strings")
        seen.add(key)
        selected = compute(steps, boot, gamma, lam, clock)
        other = compute(
            steps, boot, gamma, lam, "action" if clock == "position" else "position"
        )
        zero = compute(steps, 0.0, gamma, lam, clock) if boot else selected
        positions: list[Optional[float]] = [None] * len(ep["mask"])
        truncated += int(ep["end"] == "truncated")
        for r, alt, terminal, step in zip(selected, other, zero, steps):
            a, b, c = r["advantage"], alt["advantage"], terminal["advantage"]
            positions[r["index"]] = a
            r.update(
                alternate_advantage=b,
                zero_bootstrap_advantage=c,
                bootstrap_contribution=a - c,
            )
            total += 1
            tools += sum(x != 0.0 for x in step.rewards[1:])
            affected += int(abs(a - b) > atol)
            timeout += int(abs(a - c) > atol)
            maximum = max(maximum, abs(a - c))
            opposite += int((a > atol and b < -atol) or (a < -atol and b > atol))
            changed_sign += int((a > atol and c < -atol) or (a < -atol and c > atol))
        details.append(
            dict(
                id=key,
                end=ep["end"],
                bootstrap=boot,
                actions=selected,
                aligned_advantages=positions,
            )
        )
    return dict(
        clock=clock,
        summary=dict(
            episodes=len(details),
            truncated=truncated,
            decisions=total,
            observation_rewards=tools,
            clock_changes=affected,
            clock_sign_flips=opposite,
            bootstrap_changes=timeout,
            bootstrap_sign_flips=changed_sign,
            max_bootstrap_effect=maximum,
        ),
        episodes=details,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", help="JSON episodes or - for stdin")
    p.add_argument("--summary", action="store_true")
    p.add_argument(
        "--fail-on-flip",
        action="store_true",
        help="exit 1 on a clock or bootstrap sign reversal",
    )
    args = p.parse_args(argv)
    try:
        if args.path == "-":
            data = json.load(sys.stdin)
        else:
            with open(args.path, encoding="utf-8") as f:
                data = json.load(f)
        result = replay(data)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    s = result["summary"]
    print(json.dumps(s if args.summary else result, indent=2, allow_nan=False))
    return int(
        args.fail_on_flip and bool(s["clock_sign_flips"] or s["bootstrap_sign_flips"])
    )


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with returnpath --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-returnpath")
        suffix = "share/ls787/returnpath/example.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.json"), "--summary"])


if __name__ == "__main__":
    raise SystemExit(_entry())
