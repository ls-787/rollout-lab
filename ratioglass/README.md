# Ratioglass

Compare rollout correction caps by effective sample size, retained support and changes in normalized weight.

对比重要性权重裁剪与丢弃，找出满足有效样本量及覆盖要求的阈值。

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python ratioglass.py example.jsonl --mode sequence_truncate --caps 1 2 4 8
```

To install just this tool from the repository, run the following in a virtual environment.

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git#subdirectory=ratioglass'
ratioglass --help
```

## Choose a cap from recorded probabilities

```python
import json
from ratioglass import sweep

with open("example.jsonl", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]
run = sweep(rows, [1, 2, 4, 8], min_ess=0.5)
assert run["raw"]["largest_unit"]["id"] == "drift"
assert run["selected_cap"] == 4
assert run["counts"]["excluded_tokens"] == 1
```

The largest entry in this example is a product of two modest ratios. A cap of 4 meets the ESS constraint while distorting the normalized distribution less than a cap of 1 or 2.

## Input and decisions

Supply one JSON object per sequence on separate lines. `id` must be a unique nonempty string. Align `old` and `sampling` natural log probabilities to the **same chosen tokens**, with a matching optional binary `mask`. Active scores must lie in [−1e9, 0]. Excluded positions are ignored. Empty sequences remain in the counts but carry no correction unit.

1. Subtract sampling log probability from old-policy log probability. `--missing unit` substitutes zero difference at null sampling scores and records the count. The default rejects them.
2. In `token_*` modes use each retained token. In `sequence_*` modes sum differences within each sequence, giving a product of ratios. This quantity is distinct from the geometric mean used in some current-to-old policy objectives.
3. `*_mask` assigns zero outside the closed interval. `*_truncate` clamps. Set the common lower bound with `--floor` in [0,1], default 0. Upper bounds range from 1 to 1e100. Computation stays in log space until the maximum is subtracted.
4. Require `--min-ess` and `--min-support` as fractions of **all original units**, default 0.5 and 0.9. ESS equals 1 divided by the sum of squared normalized weights. Support counts mathematically positive weights, including tiny values. Total variation equals half the sum of absolute changes in normalized weights.
5. Read `selected_cap`, or null if nothing qualifies. Tied variation favors the larger cap. Empty support gives zero ESS with undefined variation. Use `--require` to return status 1 on infeasibility. Invalid inputs exit 2. Use `-` for stdin.

For T positions, U units and C candidate caps, runtime is O(T + UC + C log C). Working memory is O(U + C) plus one sequence. Floating point can round very small relative weights to zero and affect decisions near boundaries. The ranking describes concentration and redistribution within this batch. Correlated tokens make ESS an imperfect proxy for independent observations.

[See the TRL loss comparison](BENCHMARK.md).

## Background and tests

The verl rollout correction guide describes discrepancies between sampling and training policies. [Read the source context](https://github.com/verl-project/verl/blob/main/docs/algo/rollout_corr.md).

```sh
python -m unittest -v test_ratioglass.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
