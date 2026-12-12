"""Replay token-level termination rules on padded completion traces."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, deque
from typing import Any, Mapping, Optional, Sequence


def integer(x: Any, field: str) -> int:
    if type(x) is not int or x < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return int(x)


def tokens(x: Any, name: str) -> list[int]:
    if not isinstance(x, list):
        raise ValueError(f"{name} must be an array")
    return [integer(v, name) for v in x]


def spans(positions: list[int]) -> list[list[int]]:
    ranges: list[list[int]] = []
    for i in positions:
        if ranges and ranges[-1][1] == i:
            ranges[-1][1] += 1
        else:
            ranges.append([i, i + 1])
    return ranges


class Policy:
    """Compiled token suffix automaton. The first completed match wins."""

    def __init__(self, spec: Mapping[str, Any]):
        if not isinstance(spec, Mapping) or set(spec) - {
            "eos",
            "stops",
            "limit",
            "include_stop",
            "drop_incomplete",
        }:
            raise ValueError("unknown policy fields")
        self.limit = integer(spec["limit"], "limit") if "limit" in spec else None
        if self.limit == 0:
            raise ValueError("limit must be positive")
        self.include = spec.get("include_stop", True)
        self.drop = spec.get("drop_incomplete", False)
        if type(self.include) is not bool or type(self.drop) is not bool:
            raise ValueError("policy switches must be booleans")
        eos = spec.get("eos", [])
        eos = tokens([eos] if type(eos) is int else eos, "eos")
        stops = spec.get("stops", {})
        if not isinstance(stops, Mapping):
            raise ValueError("stops must map names to token lists")
        patterns = {f"eos/{i}": [i] for i in eos}
        for key, values in stops.items():
            if (
                not isinstance(key, str)
                or not key.strip()
                or key.startswith("eos/")
                or not values
            ):
                raise ValueError(
                    "stop rules require a nonempty, unreserved name and sequence"
                )
            patterns[key] = tokens(values, "stop")
        if not patterns and self.limit is None:
            raise ValueError("supply eos, stops or limit")
        self.edges: list[dict[int, int]] = [{}]
        self.failure = [0]
        self.ends: list[list[tuple[int, str]]] = [[]]
        for label, pattern in patterns.items():
            state = 0
            for value in pattern:
                edges = self.edges[state]
                if value not in edges:
                    edges[value] = len(self.edges)
                    self.edges.append({})
                    self.failure.append(0)
                    self.ends.append([])
                state = edges[value]
            self.ends[state].append((len(pattern), label))
        queue = deque(self.edges[0].values())
        while queue:
            parent = queue.popleft()
            for token, child in self.edges[parent].items():
                fallback = self.advance(self.failure[parent], token)
                self.failure[child] = fallback
                self.ends[child].extend(self.ends[fallback])
                queue.append(child)

    def advance(self, state: int, token: int) -> int:
        while state and token not in self.edges[state]:
            state = self.failure[state]
        return self.edges[state].get(token, 0)

    def replay(self, ids: Sequence[int], model: Sequence[int]) -> dict[str, Any]:
        """Use unpadded completion IDs and a matching mask of model-authored tokens."""
        if len(ids) != len(model):
            raise ValueError("mask length mismatch")
        if any(integer(v, "model mask") > 1 for v in model):
            raise ValueError("mask must be binary")
        for token in ids:
            integer(token, "token id")
        state = 0
        generated = []
        labels = []
        boundary = len(ids)
        start: Optional[int] = None
        reason = "open"
        hit_limit = False
        for i, (tok, authored) in enumerate(zip(ids, model)):
            if not authored:
                state = 0
                continue
            generated.append(i)
            state = self.advance(state, tok)
            hit_limit = len(generated) == self.limit
            if self.ends[state]:
                tied = sorted(self.ends[state], key=lambda item: (-item[0], item[1]))
                labels = [name for _, name in tied]
                boundary = i + 1
                start = boundary - tied[0][0]
                reason = "stop"
                break
            if hit_limit:
                reason = "length"
                boundary = i + 1
                break
        kept = generated
        if reason != "stop" and self.drop:
            kept = []
        elif start is not None and not self.include:
            kept = [j for j in generated if j < start]
        return dict(
            reason=reason,
            stop_labels=labels,
            limit_reached=hit_limit,
            stop_start=start,
            end=boundary,
            generated=len(generated),
            trailing_model_tokens=sum(model[boundary:]),
            train_ranges=spans(kept),
            train_tokens=len(kept),
        )


def unpack(row: Mapping[str, Any], pad: Optional[int]) -> tuple[list[int], list[int]]:
    ids = tokens(row.get("ids"), "ids")
    if "length" not in row and ids and ids[-1] == pad:
        raise ValueError("ambiguous trailing pad ID, supply length even for an actual EOS")
    n = integer(row.get("length", len(ids)), "length")
    if n > len(ids) or any(t != pad for t in ids[n:]):
        raise ValueError("non-padding token outside the declared length or invalid length")
    mask = tokens(row.get("model", [1] * n), "model")
    if len(mask) != n or any(v > 1 for v in mask):
        raise ValueError("model mask must match unpadded length and be binary")
    return ids[:n], mask


def audit(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Replay a reference policy and an optional candidate. Preserve row identities."""
    if not isinstance(spec, Mapping) or set(spec) - {
        "pad",
        "reference",
        "candidate",
        "rows",
    }:
        raise ValueError("unexpected request fields")
    pad = integer(spec["pad"], "pad") if spec.get("pad") is not None else None
    reference = Policy(spec.get("reference", {}))
    candidate = Policy(spec["candidate"]) if "candidate" in spec else None
    rows = spec.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("provide nonempty rows")
    seen = set()
    outcomes = []
    counts: Counter[str] = Counter()
    for row in rows:
        if not isinstance(row, Mapping) or set(row) - {
            "id",
            "ids",
            "length",
            "model",
            "reported",
        }:
            raise ValueError("unexpected row fields")
        key = row.get("id")
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("every row needs a unique nonempty string id")
        seen.add(key)
        ids, mask = unpack(row, pad)
        a = reference.replay(ids, mask)
        reported = row.get("reported")
        if reported not in (None, "stop", "length", "open"):
            raise ValueError(f"unknown reported reason for {key}")
        mismatch = reported is not None and reported != a["reason"]
        entry: dict[str, Any] = dict(id=key, reference=a, reported_mismatch=mismatch)
        counts[a["reason"]] += 1
        counts["reported_mismatches"] += int(mismatch)
        counts["trailing_model_tokens"] += a["trailing_model_tokens"]
        counts["reference_train_tokens"] += a["train_tokens"]
        if candidate:
            b = candidate.replay(ids, mask)
            change = (a["reason"], a["end"], a["train_ranges"]) != (
                b["reason"],
                b["end"],
                b["train_ranges"],
            )
            delta = b["train_tokens"] - a["train_tokens"]
            entry.update(candidate=b, changed=change, train_delta=delta)
            counts["changed_rows"] += int(change)
            counts["candidate_train_tokens"] += b["train_tokens"]
            counts["lost"] += max(0, -delta)
            counts["gained"] += max(0, delta)
        outcomes.append(entry)
    keys = (
        "stop length open reported_mismatches trailing_model_tokens reference_train_tokens"
    )
    if candidate:
        keys += " candidate_train_tokens changed_rows lost gained"
    return dict(summary={k: counts[k] for k in keys.split()}, rows=outcomes)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", help="JSON request or - for stdin")
    p.add_argument(
        "--check",
        action="store_true",
        help="fail on reference disagreement, trailing generated tokens or a changed decision",
    )
    p.add_argument("--summary", action="store_true")
    a = p.parse_args(argv)
    try:
        if a.path == "-":
            req = json.load(sys.stdin)
        else:
            with open(a.path, encoding="utf-8") as f:
                req = json.load(f)
        result = audit(req)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    s = result["summary"]
    print(json.dumps(s if a.summary else result, indent=2))
    return int(
        a.check
        and any(
            s.get(k)
            for k in ("reported_mismatches", "trailing_model_tokens", "changed_rows")
        )
    )


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with endtrace --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-endtrace")
        suffix = "share/ls787/endtrace/example.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.json"), "--summary"])


if __name__ == "__main__":
    raise SystemExit(_entry())
