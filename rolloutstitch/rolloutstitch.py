"""Rejoin out-of-order distributed reward results with complete prompt-group isolation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from typing import Any, Iterable, Mapping, Optional, Sequence


def digest(value: Any) -> str:
    try:
        data = json.dumps(
            value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("expected finite JSON data") from exc
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def valid(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def manifest(spec: Mapping[str, Any]) -> list[list[dict[str, Any]]]:
    """Compile rank-local assignments. Repeats must be explicitly labeled as padding."""
    if not isinstance(spec, Mapping) or set(spec) != {
        "run",
        "size",
        "rows",
        "shards",
        "metrics",
    }:
        raise ValueError("expected run, size, rows, shards, metrics")
    run, size, rows, shards, metrics = (
        spec[k] for k in ("run", "size", "rows", "shards", "metrics")
    )
    if not valid(run) or type(size) is not int or size < 1:
        raise ValueError("expected a run ID and positive group size")
    if (
        not isinstance(metrics, list)
        or not metrics
        or not all(valid(k) for k in metrics)
        or len(metrics) != len(set(metrics))
    ):
        raise ValueError("metrics must be unique names")
    if not isinstance(rows, list) or not rows or not isinstance(shards, list) or not shards:
        raise ValueError("empty rows or shards")
    seen: dict[str, set[int]] = defaultdict(set)
    hashes = []
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != {"group", "slot", "payload"}:
            raise ValueError("expected group, slot and payload")
        key, slot = row["group"], row["slot"]
        if (
            not valid(key)
            or type(slot) is not int
            or not 0 <= slot < size
            or slot in seen[key]
        ):
            raise ValueError("invalid or repeated generation slot")
        seen[key].add(slot)
        hashes.append(digest(row["payload"]))
    if any(len(slots) != size for slots in seen.values()):
        raise ValueError("incomplete generation group")
    assigned = set()
    tasks = []
    for rank, indices in enumerate(shards):
        if not isinstance(indices, list):
            raise ValueError("each rank needs a list of offsets")
        local = []
        for offset, src in enumerate(indices):
            pad = isinstance(src, Mapping) and set(src) == {"pad"}
            index = src["pad"] if pad else src
            if type(index) is not int or not 0 <= index < len(rows):
                raise ValueError("bad source index")
            if not pad:
                if index in assigned:
                    raise ValueError(
                        "unexpected duplicate, flag an intentional sampler repeat with pad"
                    )
                assigned.add(index)
            row = rows[index]
            key = digest(
                [
                    run,
                    rank,
                    offset,
                    index,
                    pad,
                    row["group"],
                    row["slot"],
                    hashes[index],
                    sorted(metrics),
                ]
            )
            local.append(
                dict(
                    ticket=key,
                    rank=rank,
                    offset=offset,
                    index=index,
                    padding=pad,
                    group=row["group"],
                    slot=row["slot"],
                    fingerprint=hashes[index],
                )
            )
        tasks.append(local)
    if len(assigned) != len(rows):
        raise ValueError("every source row needs exactly one primary assignment")
    return tasks


def receipt(
    ticket: str, payload: Any, scores: Mapping[str, Optional[float]]
) -> dict[str, Any]:
    """Call at the scoring worker with the actual object that the scorer consumed."""
    if not valid(ticket) or not isinstance(scores, Mapping):
        raise ValueError("invalid ticket or scores")
    return dict(ticket=ticket, observed=digest(payload), scores=dict(scores))


def join(spec: Mapping[str, Any], receipts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Emit only complete groups in source order and a loss mask per worker."""
    tasks = manifest(spec)
    table = {t["ticket"]: t for shard in tasks for t in shard}
    expected = set(spec["metrics"])
    stored: dict[str, dict[str, Any]] = {}
    issues: dict[str, list[dict[str, Any]]] = defaultdict(list)
    flagged: set[str] = set()
    padding_errors: list[dict[str, Any]] = []
    retries = 0

    def flag(task: dict[str, Any], reason: str) -> None:
        flagged.add(task["ticket"])
        info = dict(rank=task["rank"], offset=task["offset"], reason=reason)
        if task["padding"]:
            padding_errors.append(info)
        else:
            issues[task["group"]].append(info)

    for item in receipts:
        if not isinstance(item, Mapping) or set(item) != {"ticket", "observed", "scores"}:
            raise ValueError("invalid receipt fields")
        key = item["ticket"]
        if not valid(key) or key not in table:
            raise ValueError("unknown ticket or stale run")
        task = table[key]
        if item["observed"] != task["fingerprint"]:
            flag(task, "payload_mismatch")
            continue
        values = item["scores"]
        if (
            not isinstance(values, Mapping)
            or set(values) != expected
            or any(
                x is not None and (type(x) not in (int, float) or not -1e100 <= x <= 1e100)
                for x in values.values()
            )
        ):
            flag(task, "bad_scores")
            continue
        if key in stored:
            if stored[key] != values:
                flag(task, "conflicting_retry")
            else:
                retries += 1
        else:
            stored[key] = dict(values)

    primaries = sorted(
        (t for t in table.values() if not t["padding"]), key=lambda t: t["index"]
    )
    for task in primaries:
        if task["ticket"] not in stored and task["ticket"] not in flagged:
            flag(task, "missing")
    pads = 0
    for t in table.values():
        if t["padding"] and t["ticket"] in stored:
            pads += 1
            ref = primaries[t["index"]]["ticket"]
            if ref in stored and stored[ref] != stored[t["ticket"]]:
                flag(t, "padding_disagreement")
    accepted = [
        dict(index=t["index"], group=t["group"], slot=t["slot"], scores=stored[t["ticket"]])
        for t in primaries
        if t["group"] not in issues
    ]
    mask = [
        [int(not t["padding"] and t["group"] not in issues) for t in shard]
        for shard in tasks
    ]
    return dict(
        run=spec["run"],
        summary=dict(
            primary=len(primaries),
            accepted=len(accepted),
            retries=retries,
            padding=len(table) - len(primaries),
            padding_scored=pads,
            blocked_groups=len(issues),
            padding_warnings=len(padding_errors),
        ),
        rows=accepted,
        rank_masks=mask,
        blocked=dict(issues),
        padding_warnings=padding_errors,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="verb", required=True)
    make = sub.add_parser("plan", help="print one task per rank-local assignment as JSONL")
    make.add_argument("request")
    stitch = sub.add_parser(
        "join", help="validate JSONL receipts and rebuild primary order"
    )
    stitch.add_argument("request")
    stitch.add_argument("receipts", help="file or - for stdin")
    stitch.add_argument("--summary", action="store_true")
    a = p.parse_args(argv)
    try:
        with open(a.request, encoding="utf-8") as f:
            spec = json.load(f)
        if a.verb == "plan":
            for rank in manifest(spec):
                for task in rank:
                    print(json.dumps(task))
            return 0

        def read(lines: Iterable[str]) -> dict[str, Any]:
            return join(spec, (json.loads(line) for line in lines if line.strip()))

        if a.receipts == "-":
            out = read(sys.stdin)
        else:
            with open(a.receipts, encoding="utf-8") as f:
                out = read(f)
        print(json.dumps(out["summary"] if a.summary else out, indent=2, allow_nan=False))
        return int(bool(out["blocked"]))
    except (OSError, ValueError) as exc:
        p.error(str(exc))


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with rolloutstitch --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example-results.jsonl").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-rolloutstitch")
        suffix = "share/ls787/rolloutstitch/example-results.jsonl"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main(
        [
            "join",
            str(samples / "example.json"),
            str(samples / "example-results.jsonl"),
            "--summary",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(_entry())
