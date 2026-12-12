"""Replay asynchronous rollout age and compare eviction, waiting and broadcast policies."""

from __future__ import annotations

import argparse
import heapq
import json
import sys
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence


def number(value: Any, field: str, min_value: int = 0) -> int:
    if type(value) is not int or value < min_value:
        raise ValueError(f"{field} must be an integer >= {min_value}")
    return int(value)


@dataclass(frozen=True)
class Group:
    id: str
    sent: int
    ready: int
    tokens: int


def groups(rows: Sequence[Mapping[str, Any]]) -> list[Group]:
    seen = set()
    parsed = []
    for row in rows:
        if not isinstance(row, Mapping) or set(row) - {"id", "sent", "ready", "tokens"}:
            raise ValueError("invalid group fields")
        key = row.get("id")
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("unique string group id required")
        seen.add(key)
        sent = number(row.get("sent"), "sent")
        ready = number(row.get("ready"), "ready", sent)
        size = number(row.get("tokens", 0), "tokens")
        parsed.append(Group(key, sent, ready, size))
    if not parsed:
        raise ValueError("no groups")
    return sorted(parsed, key=lambda item: (item.sent, item.id))


def replay(
    rows: Sequence[Mapping[str, Any]],
    *,
    batch: int,
    train_ticks: int,
    threshold: Optional[int] = None,
    strategy: str = "drop",
    sync_every: int = 1,
    clock: str = "dispatch",
    capacity: Optional[int] = None,
) -> dict[str, Any]:
    """Replay fixed service times, optionally delaying dispatch at a capacity bound. All times use one nonnegative integer time base."""
    number(batch, "batch", 1)
    number(train_ticks, "train_ticks", 1)
    number(sync_every, "sync_every", 1)
    if strategy not in ("drop", "wait") or clock not in ("dispatch", "published"):
        raise ValueError("invalid strategy or version clock")
    if threshold is not None:
        number(threshold, "threshold", 2 if strategy == "wait" else 1)
    schedule = groups(rows)
    inflight: OrderedDict[str, Group] = OrderedDict()
    versions: dict[str, int] = {}
    finished_at: dict[str, int] = {}
    limit = len(schedule) if capacity is None else number(capacity, "capacity", batch)
    requests = deque(schedule)
    completions: list[tuple[int, str, Group]] = []
    peak = 0
    first_sent = {g.id: g.sent for g in schedule}
    available: OrderedDict[str, Group] = OrderedDict()
    by_age: list[tuple[int, str]] = []
    train_end: Optional[int] = None
    step = 0
    waiting = 0
    n: Counter[str] = Counter()
    decisions: list[dict[str, Any]] = []
    batches = []
    now = 0

    def published(g: Group) -> int:
        at = versions[g.id]
        return at - at % sync_every

    def since(g: Group) -> int:
        return versions[g.id] if clock == "dispatch" else published(g)

    def record(g: Group, status: str) -> None:
        v = versions[g.id]
        f = finished_at[g.id]
        decisions.append(
            dict(
                id=g.id,
                status=status,
                tick=now,
                step=step,
                dispatch_step=v,
                dispatch_tick=g.sent,
                producer_delay=g.sent - first_sent[g.id],
                policy_step=published(g),
                ready_step=f,
                sync_lag=v - published(g),
                generation_lag=f - v,
                queue_lag=step - f,
                age=step - published(g),
                span=step - since(g) + 1,
                queue_ticks=now - g.ready,
                tokens=g.tokens,
            )
        )
        n[status] += 1
        n[status + "_tokens"] += g.tokens

    while requests or completions or train_end is not None:
        admission = (
            max(now, requests[0].sent)
            if requests and len(inflight) + len(available) < limit
            else None
        )
        t = min(
            x
            for x in (admission, completions[0][0] if completions else None, train_end)
            if x is not None
        )
        if train_end is None and len(available) >= batch:
            waiting += t - now
        now = t
        if train_end == now:
            step += 1
            train_end = None
        while (
            requests and requests[0].sent <= now and len(inflight) + len(available) < limit
        ):
            original = requests.popleft()
            g = Group(
                original.id, now, now + original.ready - original.sent, original.tokens
            )
            versions[g.id] = step
            inflight[g.id] = g
            heapq.heappush(completions, (g.ready, g.id, g))
        peak = max(peak, len(inflight) + len(available))
        while completions and completions[0][0] == now:
            _, key, g = heapq.heappop(completions)
            del inflight[key]
            finished_at[key] = step
            available[key] = g
            heapq.heappush(by_age, (since(g), key))
        if strategy == "drop" and threshold is not None:
            while by_age and step - by_age[0][0] + 1 > threshold:
                _, key = heapq.heappop(by_age)
                if key in available:
                    record(available.pop(key), "dropped")
        if train_end is not None or len(available) < batch:
            continue
        if strategy == "wait" and threshold is not None and inflight:
            oldest = inflight[next(iter(inflight))]
            if step - since(oldest) + 1 >= threshold:
                continue
        chosen = []
        for _ in range(batch):
            _, g = available.popitem(last=False)
            chosen.append(g.id)
            record(g, "trained")
        train_end = now + train_ticks
        batches.append(dict(start=now, end=train_end, step=step, ids=chosen))
    for g in available.values():
        record(g, "tail")
    trained = [v for v in decisions if v["status"] == "trained"]
    ages = sorted(v["age"] for v in trained)
    summary: dict[str, Any] = {
        k: n[k]
        for k in (
            "trained",
            "dropped",
            "tail",
            "trained_tokens",
            "dropped_tokens",
            "tail_tokens",
        )
    }
    summary.update(
        steps=step,
        elapsed=now,
        peak_outstanding=peak,
        producer_delay_ticks=sum(x["producer_delay"] for x in decisions),
        delayed_groups=sum(x["producer_delay"] > 0 for x in decisions),
        wait_ticks=waiting,
        busy_ticks=step * train_ticks,
        last_train_tick=batches[-1]["end"] if batches else None,
        p95_age=ages[(95 * len(ages) - 1) // 100] if ages else None,
        max_age=max(ages) if ages else None,
        lag_sums={
            k: sum(a[k] for a in trained)
            for k in ("sync_lag", "generation_lag", "queue_lag")
        },
    )
    return dict(summary=summary, batches=batches, decisions=decisions)


def compare(request: Mapping[str, Any]) -> dict[str, Any]:
    """Attribute exactly which prompt groups each alternative adds or loses."""
    if not isinstance(request, Mapping) or set(request) != {
        "groups",
        "policies",
        "batch",
        "train_ticks",
    }:
        raise ValueError("provide groups, policies, batch and train_ticks")
    options = request["policies"]
    if (
        not isinstance(options, Mapping)
        or "baseline" not in options
        or not isinstance(request["groups"], list)
    ):
        raise ValueError("groups must be a list and policies must include baseline")
    reports = {}
    for name, params in options.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(params, Mapping)
            or set(params) - {"threshold", "strategy", "sync_every", "clock", "capacity"}
        ):
            raise ValueError("unknown policy fields or invalid name")
        reports[name] = replay(
            request["groups"],
            batch=request["batch"],
            train_ticks=request["train_ticks"],
            **params,
        )

    def ids(name: str) -> set[str]:
        return {
            item["id"] for item in reports[name]["decisions"] if item["status"] == "trained"
        }

    baseline = ids("baseline")
    for name, report in reports.items():
        eligible = ids(name)
        report.update(added=sorted(eligible - baseline), lost=sorted(baseline - eligible))
    return reports


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", help="JSON comparison or -")
    p.add_argument("--summary", action="store_true")
    p.add_argument(
        "--max-age",
        type=int,
        help="fail if any policy trains above this age or trains no groups",
    )
    a = p.parse_args(argv)
    try:
        if a.max_age is not None:
            number(a.max_age, "max_age")
        if a.path == "-":
            data = json.load(sys.stdin)
        else:
            with open(a.path, encoding="utf-8") as f:
                data = json.load(f)
        result = compare(data)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    summaries = {k: v["summary"] for k, v in result.items()}
    print(json.dumps(summaries if a.summary else result, indent=2))
    return int(
        a.max_age is not None
        and any(
            s["max_age"] is None or s["max_age"] > a.max_age for s in summaries.values()
        )
    )


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with policyclock --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example.json").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-policyclock")
        suffix = "share/ls787/policyclock/example.json"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main([str(samples / "example.json"), "--summary"])


if __name__ == "__main__":
    raise SystemExit(_entry())
