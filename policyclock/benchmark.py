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
    assert len(functions) == len(targets) and all(not n.decorator_list for n in functions)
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
    ordered = sorted(rows, key=lambda r: (r["ready"], r["id"]))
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
            for r in ordered:
                uid = r["id"]
                if r["sent"] == now:
                    versions[uid] = version
                    stamps[uid] = (
                        version if config["clock"] == "dispatch" else version // sync * sync
                    )
                    state.running_keys["train"].add(uid)
                if r["ready"] == now:
                    state.running_keys["train"].remove(uid)
                    ready[uid] = r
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
            if busy is None and now >= ordered[-1]["ready"]:
                break
            yield env.timeout(1)

    env.process(scheduler())
    env.run()
    return train, lost, versions, times


def run(path):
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
    for strategy, threshold, clock, sync in [
        ("drop", None, "dispatch", 1),
        ("drop", 1, "dispatch", 1),
        ("drop", 2, "dispatch", 1),
        ("drop", 4, "dispatch", 1),
        ("wait", 2, "dispatch", 1),
        ("wait", 4, "dispatch", 1),
        ("drop", 4, "dispatch", 3),
        ("drop", 4, "published", 3),
    ]:
        cfg = dict(strategy=strategy, threshold=threshold, clock=clock, sync_every=sync)
        out = replay(rows, batch=6, train_ticks=7, **cfg)
        batches, lost, versions, times = simulate(rows, cfg, *funcs)
        assert batches == out["batches"]
        assert lost == {
            v["id"]: v["tick"] for v in out["decisions"] if v["status"] == "dropped"
        }
        for item in out["decisions"]:
            uid = item["id"]
            assert (
                item["dispatch_step"] == versions[uid] and item["ready_step"] == times[uid]
            )
            assert item["age"] == item["step"] - versions[uid] // sync * sync
        results.append(dict(**cfg, **out["summary"]))
    return dict(
        rows=len(rows),
        seed=318,
        reference_sha256=DIGEST,
        scenarios=results,
        decision_mismatches=0,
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
