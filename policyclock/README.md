# Policyclock

Replay asynchronous rollout age and separate lag from broadcasts, generation and the finished queue.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python policyclock.py example.json --summary
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "baseline.trained": 6,
  "delayed_broadcast.trained": 4,
  "delayed_broadcast.dropped": 2
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git#subdirectory=policyclock'
policyclock --demo
```

## A late group can strand another one

The shipped six-group example measures training completion, elapsed input time and lost work separately.

| Policy | Elapsed ticks | Barrier wait | Groups trained | Tokens trained | Dropped / tail |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 17 | 0 | 6 | 105 | 0 / 0 |
| Barrier | 19 | 8 | 6 | 105 | 0 / 0 |
| Expire | 14 | 0 | 4 | 47 | 1 / 1 |
| Delayed broadcast | 14 | 0 | 4 | 47 | 2 / 0 |

Relative to the barrier, the delayed-broadcast run ends five ticks earlier and spends eight fewer ticks blocked. It also loses two groups worth 58 tokens.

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

`--max-age N` exits 1 if any policy trains no groups or exceeds N. Malformed data exits 2. Use `-` for stdin. The event queue takes O(n log n) time and O(n) space per policy. By default arrivals are frozen. Set `capacity` in a policy to bound running plus ready groups. It must fit a whole training batch. Treat the supplied send time as the earliest possible start and preserve the service duration. Release a slot on eviction or selection for training. Newly available slots can be used again in that tick. `producer_delay_ticks` sums dispatch delays across groups, so it can exceed elapsed time. `peak_outstanding` counts admitted groups before draining completions. The model assumes one policy version per group. Split version-changing trajectories before using this model, or use live trainer metrics for those runs.

[Reproduce the 16-scenario comparison with verl and SimPy](BENCHMARK.md).

## Background and tests

The verl V1 trainer documents partial rollout, staleness and queue limits. [Read the source context](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/advance/v1_async_trainer.md).

```sh
python -m unittest -v test_policyclock.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
