"""Replay a frozen schedule using SimPy and the pinned verl V1 staleness methods."""

import argparse
import ast
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import simpy

from policyclock import replay

DIGEST = "fb20df94f500f189692a5af9ea63f3067d7b3fa4e56d98cbbd9784faacd49d83"


def methods(path, sha256, cls, targets):
    """Verify the upstream file before loading only the named methods."""
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != sha256:
        raise ValueError("upstream source digest mismatch")
    tree = ast.parse(source)
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    functions = [
        n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name in targets
    ]
    if not (
        len(functions) == len(targets) and all(not n.decorator_list for n in functions)
    ):
        raise AssertionError(
            "Reference check failed for len(functions) == len(targets) and all((not n.decorator_list for n in functions))"
        )
    scope = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    return [scope[name] for name in targets]


def simulate(rows, config, evict, enough):
    # An independent reference checks every integer tick, including idle time.
    env = simpy.Environment()
    train = []
    lost = {}
    stamps = {}
    times = {}
    versions = {}
    ready = {}
    requests = sorted(rows, key=lambda r: (r["sent"], r["id"]))
    capacity = config.get("capacity") or len(rows)
    finish = {}
    sent = {}
    state = SimpleNamespace(
        max_off_policy_threshold=config["threshold"],
        max_off_policy_strategy=config["strategy"],
        prompt_global_steps={"train": stamps},
        finished_keys={"train": set()},
        running_keys={"train": set()},
        pending_keys={"train": set()},
    )
    sync = config["sync_every"]

    def scheduler():
        busy = None
        version = 0
        while True:
            now = env.now
            if now == busy:
                busy = None
                version += 1

            def dispatch(tick, current):
                while (
                    requests
                    and requests[0]["sent"] <= tick
                    and len(finish) + len(ready) < capacity
                ):
                    row = requests.pop(0)
                    key = row["id"]
                    versions[key] = current
                    stamps[key] = (
                        current if config["clock"] == "dispatch" else current // sync * sync
                    )
                    state.running_keys["train"].add(key)
                    finish[key] = tick + row["ready"] - row["sent"]
                    sent[key] = tick

            dispatch(now, version)
            for uid in sorted(k for k, t in finish.items() if t == now):
                state.running_keys["train"].remove(uid)
                ready[uid] = finish.pop(uid)
                times[uid] = version
            state.finished_keys["train"] = set(ready)
            for uid in evict(state, version, "train"):
                del ready[uid]
                lost[uid] = now
            if busy is None and enough(state, version, "train", 6, set(ready)):
                ids = list(ready)[:6]
                for uid in ids:
                    del ready[uid]
                busy = now + 7
                train.append(dict(start=now, end=busy, step=version, ids=ids))
            # Every service time in this control is strictly positive.
            dispatch(now, version)
            if busy is None and not requests and not finish:
                break
            yield env.timeout(1)

    env.process(scheduler())
    env.run()
    return train, lost, versions, times, sent


def run(path):
    decision_mismatches = 0
    funcs = methods(
        path,
        DIGEST,
        "StreamingDataloaderAsync",
        ["_stale_terminal_keys", "_has_enough_samples"],
    )
    rng = random.Random(318)
    rows = []
    for i in range(600):
        start = i * 7 // 8
        length = rng.randrange(2, 8) if i % 10 else rng.randrange(18, 70)
        rows.append(
            dict(id=f"g{i:03d}", sent=start, ready=start + length, tokens=length * 32)
        )
    results = []
    policies = [
        ("drop", None, "dispatch", 1),
        ("drop", 1, "dispatch", 1),
        ("drop", 2, "dispatch", 1),
        ("drop", 4, "dispatch", 1),
        ("wait", 2, "dispatch", 1),
        ("wait", 4, "dispatch", 1),
        ("drop", 4, "dispatch", 3),
        ("drop", 4, "published", 3),
    ]
    for strategy, threshold, clock, sync, capacity in [
        (*p, c) for c in (None, 18) for p in policies
    ]:
        cfg = dict(
            strategy=strategy,
            threshold=threshold,
            clock=clock,
            sync_every=sync,
            capacity=capacity,
        )
        out = replay(rows, batch=6, train_ticks=7, **cfg)
        batches, lost, versions, times, sent = simulate(rows, cfg, *funcs)
        decision_mismatches += int(not batches == out["batches"])
        decision_mismatches += int(
            not lost
            == {v["id"]: v["tick"] for v in out["decisions"] if v["status"] == "dropped"}
        )
        for item in out["decisions"]:
            uid = item["id"]
            decision_mismatches += int(
                not (
                    item["dispatch_step"] == versions[uid]
                    and item["ready_step"] == times[uid]
                    and item["dispatch_tick"] == sent[uid]
                )
            )
            decision_mismatches += int(
                not item["age"] == item["step"] - versions[uid] // sync * sync
            )
        results.append(dict(**cfg, **out["summary"]))
    if decision_mismatches:
        raise ValueError(f"{decision_mismatches} schedule disagreements")
    return dict(
        rows=len(rows),
        seed=318,
        reference_sha256=DIGEST,
        scenarios=results,
        decision_mismatches=decision_mismatches,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("path", type=Path)
    args = p.parse_args()
    result = run(args.path)
    if (
        args.verify
        and json.loads(Path(__file__).with_name("results.json").read_text()) != result
    ):
        raise SystemExit("reference results changed")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
