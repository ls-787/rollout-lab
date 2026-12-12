# Policyclock

Replay asynchronous rollout age and separate lag from broadcasts, generation and the finished queue.

分解权重广播、采样与排队造成的版本滞后，比较等待和丢弃策略。

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python policyclock.py example.json --summary
```

To install just this tool from the repository, run the following in a virtual environment.

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git#subdirectory=policyclock'
policyclock --help
```

## A late group can strand another one

```python
import json
from policyclock import compare

with open("example.json", encoding="utf-8") as f:
    reports = compare(json.load(f))
assert reports["expire"]["lost"] == ["e", "slow"]
assert reports["expire"]["summary"]["dropped"] == 1
assert reports["expire"]["summary"]["tail"] == 1
assert reports["barrier"]["summary"]["wait_ticks"] == 8
```

Dropping **slow** leaves **e** alone in the final batch. A drop counter alone understates the loss. Inspect `decisions` for one explanation per prompt group, `batches` for the actual sequence and `added` or `lost` for membership relative to the baseline.

## Freeze a dispatch trace

Use nonnegative integer ticks from a common origin. Each group has a unique string `id`, a `sent` time, a `ready` time at or after dispatch and an optional nonnegative `tokens` count, default zero. Set positive `batch` and `train_ticks` for one serial trainer. Provide a `policies` object with a `baseline` and named alternatives.

- An empty policy never drops. A positive `threshold` enables `strategy: drop`, the default. Drop finished groups when **current step − stamp + 1** exceeds the threshold.
- `strategy: wait` requires a threshold of at least 2 when enabled. Block a full batch while any unfinished group reaches the threshold. This imposes no limit on how old finished groups can become.
- `sync_every` broadcasts every N completed updates, default 1. `clock` chooses `dispatch` or `published` as the stamp for the threshold. The age statistic always uses the published version held when the group started.
- At one tick commit the training step first, process all dispatches and then all completions, apply the policy, then take a full FIFO batch. Ties use lexical group ID. An incomplete final batch is labeled `tail`.

The API `replay(groups, batch=..., train_ticks=..., **policy)` handles a single schedule. `age` equals synchronization lag plus generation lag plus queue lag in **updates**. Time spent in the queue is measured separately in ticks. `p95_age` uses nearest rank over trained groups only. `wait_ticks` counts otherwise runnable ticks lost to the barrier. The clock runs until the last input or training completion.

`--max-age N` exits 1 if any policy trains no groups or exceeds N. Malformed data exits 2. Use `-` for stdin. The event queue takes O(n log n) time and O(n) space per policy. The simulator assumes frozen arrivals and one policy version per group. Split version-changing trajectories before using this model, or use live trainer metrics for those runs.

[Reproduce the eight-policy comparison with verl and SimPy](BENCHMARK.md).

## Background and tests

The verl V1 trainer documents partial rollout, staleness and queue limits. [Read the source context](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/advance/v1_async_trainer.md).

```sh
python -m unittest -v test_policyclock.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
