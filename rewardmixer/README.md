# Rewardmixer

Find exactly where a reward weight changes the winning answer and compare two sparse GRPO aggregations.

求出各候选回答可排第一的权重区间，检查归一化顺序与评分缺失造成的变化。

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python rewardmixer.py example.json --summary
```

To install just this tool from the repository, run the following in a virtual environment.

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git#subdirectory=rewardmixer'
rewardmixer --help
```

## A weight range for every answer

```python
import json
from rewardmixer import analyze

with open("example.json", encoding="utf-8") as f:
    report = analyze(json.load(f))
p = report["groups"][0]
assert p["sum_then_normalize"]["rows"][1]["winning_range"] == [3, 5]
assert p["normalize_then_sum"]["rows"][1]["winning_range"][0] < 1.001
assert report["summary"]["winner_set_changes"] == 1
```

Answer **b** trails **a** by three quality points and gains one format point. With a raw sum it must receive at least three times the format weight to catch up. Standardizing the components first shifts that boundary close to one. The second group shows a missing score competing with a constant component.

## Use your own ratings

Supply one global batch as a JSON object. The `weights` map accepts signed finite numbers. Set `vary` to one key and `range` to a closed interval containing its base weight. Each row needs a string `group`, unique string `id` within that group and `scores` with exactly those keys. Use null for an unavailable reward. Inputs are bounded in magnitude by 1e30.

- `sum_then_normalize` adds available weighted values, then centers and scales the result within each group.
- `normalize_then_sum` centers and scales each component within each group before weighting it. The final sum is centered and scaled over the complete batch.
- All scales use sample SD plus 0.0001. Missing components contribute zero. Singleton standardized components also contribute zero. Rows with no score are excluded from winners and statistics, return null scores and carry zero advantage.
- Each method lists scores before its final normalization, individual contributions and advantages. `winners` includes all scores within `atol` of the maximum, default 1e-9. `winning_range` includes both endpoints. Null means unscorable or infeasible. The summary counts any change to a winning set, including ties. Sign changes require magnitudes above 1e-10.

Each score has the form **slope × weight + intercept**. Intersect the pairwise half-lines for each answer, allowing the same absolute tie tolerance. The solver uses exact rational comparisons for the stored binary64 slopes and intercepts. Normalization and reported endpoints are floating point. Extremely close ties may change at rounding boundaries. A group's n candidates and d components cost O(nd + n²) arithmetic operations. The full batch is held for the second normalization.

`--check` returns 1 for a changed winner set or an entirely unscorable row. Invalid inputs exit 2. Read stdin with `-`. Use the [full-shard comparison](BENCHMARK.md) to reproduce the TRL and HiGHS checks.

## Background and tests

A closed TRL issue about sparse rewards motivated the explicit reporting of missing scores. [Read the source context](https://github.com/huggingface/trl/issues/4501).

```sh
python -m unittest -v test_rewardmixer.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
