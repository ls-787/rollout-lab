"""Compare group filtering with verl V1 and quota probabilities with SciPy."""

import argparse
import ast
import hashlib
import json
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import betabinom, binom

from groupquota import analyze, backtest

REV = "a5355e377d1e1c9bb2eda85ba6f6cbc065206725"
DIGEST = "676585a4ad5e62b304b511fc8e17bf1566f16d5f21b8a078999953b196431521"


def load_steps(folder: Path, fetch: bool):
    import pyarrow.parquet as pq

    if fetch:
        folder.mkdir(parents=True, exist_ok=True)
    files = []
    checksum = hashlib.sha256()
    for i in range(0, 200, 5):
        file = folder / f"completions_{i:05d}.parquet"
        if fetch and not file.exists():
            with tempfile.TemporaryDirectory(dir=folder) as temporary:
                dst = Path(temporary) / "download"
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--max-time",
                        "45",
                        "--retry",
                        "2",
                        f"https://huggingface.co/datasets/kashif/train_rl_agent_completions/resolve/{REV}/{file.name}",
                        "-o",
                        dst,
                    ],
                    check=True,
                )
                dst.replace(file)
        checksum.update(file.read_bytes())
        files.append(file)
    if checksum.hexdigest() != DIGEST:
        raise ValueError("trace content does not match the published sample")
    for i, file in zip(range(0, 200, 5), files, strict=True):
        data = pq.read_table(file).to_pylist()
        if not (len(data) == 16 and all(r["step"] == i for r in data)):
            raise AssertionError(
                "Reference check failed for len(data) == 16 and all((r['step'] == i for r in data))"
            )
        # Treat one exact opening prefix per step as a provisional prompt event.
        buckets = {}
        for row in data:
            prefix = json.loads(row["messages"])[:2]
            if [x["role"] for x in prefix] != ["system", "user"]:
                raise ValueError("unexpected prompt prefix")
            key = json.dumps(prefix, sort_keys=True)
            buckets.setdefault(key, []).append(row["reward"])
        if len({len(group) for group in buckets.values()}) != 1:
            raise ValueError("inconsistent prompt counts")
        yield i, list(buckets.values())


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
    scope = {"Counter": Counter, "defaultdict": defaultdict, "np": np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    return [scope[name] for name in targets]


UPSTREAM = "fb20df94f500f189692a5af9ea63f3067d7b3fa4e56d98cbbd9784faacd49d83"


def filtered(method, history):
    trajectories = {
        (i, j, k): score
        for i, block in enumerate(history)
        for j, row in enumerate(block)
        for k, score in enumerate(row)
    }
    uids = {k[:2] for k in trajectories}

    def read(keys, partition_id, select_fields):
        if not (partition_id == "train" and select_fields == ["extra_fields"]):
            raise AssertionError(
                "Reference check failed for partition_id == 'train' and select_fields == ['extra_fields']"
            )
        return {
            "extra_fields": [
                {"reward_extra_info": {"score": trajectories[k]}} for k in keys
            ]
        }

    method.__globals__.update(
        tq_schema=SimpleNamespace(uid_of=lambda key: key[:2]),
        tq=SimpleNamespace(kv_batch_get=read),
        FILTER_GROUPS_REWARD_METRIC="reward",
    )
    task = SimpleNamespace(
        filter_groups_metric="score",
        finished_keys={"train": uids},
        _dapo_classification_cache={"train": {}},
        partitions={"train": list(trajectories)},
    )
    return method(task, "train")[0]


def rolling(counts, width):
    import random

    def summarize(result):
        return {
            k: round(v, 6) if type(v) is float else v
            for k, v in result.items()
            if k != "forecasts"
        }

    data = backtest(counts, batch=width, window=12, target=1, rounds=10, confidence=0.9)
    # Intentional change in score discrimination. Every group always has
    # two binary returns [0, hit]. A constant pair fails the DAPO filter.
    rng = random.Random(134)
    sims = []
    for rate, n in [(0.45, 160), (0.08, 160)]:
        sims.extend(sum(rng.random() < rate for _ in range(8)) for _ in range(n))
    results = {}
    # Each period has 40 forecasts. Windows within a period overlap.
    for key, origin in [("before", 80), ("transition", 160), ("after", 240)]:
        subset = sims[origin - 40 : origin + 40 + 20 - 1]
        result = backtest(subset, window=40, rounds=20, batch=8, target=6, confidence=0.9)
        results[key] = summarize(result)
    return dict(prefix_reconstruction=summarize(data), synthetic_change=results)


def run(steps, source):
    (f,) = methods(source, UPSTREAM, "StreamingDataloader", ["_dapo_filtered_keys"])
    history = [buckets for _, buckets in steps]
    width = len(history[0])
    total = sum(map(len, history))
    rejected = filtered(f, history)
    if not (
        rejected
        == {
            (i, j)
            for i, rows in enumerate(history)
            for j, x in enumerate(rows)
            if min(x) == max(x)
        }
    ):
        raise AssertionError(
            "Reference check failed for rejected == {(i, j) for i, rows in enumerate(history) for j, x in enumerate(rows) if min(x) == max(x)}"
        )
    counts = [
        sum((i, j) not in rejected for j in range(width)) for i in range(len(history))
    ]
    if not (set(counts) == {0, 1}):
        raise AssertionError("Reference check failed for set(counts) == {0, 1}")
    goal = 6
    report = analyze(dict(history=history, target=goal, rounds=48, confidence=0.95))
    trials = np.arange(1, 49)
    kept = total - len(rejected)
    refs = dict(
        independent=binom.sf(goal - 1, trials * width, kept / total),
        shared_rate=betabinom.sf(goal - 1, trials * width, kept + 1, total + 1 - kept),
        round_resample=binom.sf(goal - 1, trials, kept / len(history)),
    )
    checks = 0
    for key, expected in refs.items():
        checks += len(expected)
        np.testing.assert_allclose(report["cdf"][key], expected, atol=1e-10, rtol=0)
    models = {}
    for key, stats in report["models"].items():
        models[key] = dict(
            budget=stats["groups_budget"],
            rounds=stats["first_round"],
            expected_rounds=round(stats["expected_rounds_capped"], 6),
            success_after_15=round(report["cdf"][key][14], 6),
        )
    return dict(
        models=models,
        filtered=len(rejected),
        survived=kept,
        round_counts=dict(report["histogram"]),
        target=goal,
        confidence=0.95,
        cap_rounds=48,
        completions_budget=report["completions_budget"],
        probabilities_checked=checks,
        rolling=rolling(counts, width),
        tolerance=1e-10,
        trace_sha256=DIGEST,
        source_sha256=UPSTREAM,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "folder", type=Path, help="cache directory for the pinned public parquet files"
    )
    p.add_argument("--fetch", action="store_true", help="download missing files with curl")
    p.add_argument("loader", type=Path)
    args = p.parse_args()
    result = run(load_steps(args.folder, args.fetch), args.loader)
    if (
        args.verify
        and json.loads(Path(__file__).with_name("results.json").read_text()) != result
    ):
        raise SystemExit("reference results changed")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
