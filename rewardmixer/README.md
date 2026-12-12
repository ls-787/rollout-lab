# Rewardmixer

Find exactly where a reward weight changes the winning answer and compare two sparse GRPO aggregations.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python rewardmixer.py example.json --summary
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "groups": 2,
  "unique_switches": 0,
  "tie_changes": 1,
  "advantage_sign_changes": 2
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git#subdirectory=rewardmixer'
rewardmixer --demo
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

| Group p, format weight | Sum then normalize | Normalize then sum |
| --- | --- | --- |
| 0 to just below 1.00011546 | a | a |
| Between roughly 1.00011546 and 3 | a | b |
| Above 3 through 5 | b | b |

At each exact crossover the corresponding column ties. The table rounds the first boundary. Read the unrounded intervals for a decision near a boundary. At the bundled weight 1, group q goes from b alone to a tie between a and b. Its missing format rating contributes zero. Normalization makes the available constant format scores zero as well. `unique_switches` counts changes between two different sole winners. `tie_changes` counts all other changes to the winning set.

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
