# Groupquota

Estimate how many full generation rounds will collect a target number of variable-reward prompt groups.

对比三种采样假设，估计收集足量非恒定奖励组所需的轮数与回答预算。

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python groupquota.py example.json --summary
```

To install just this tool from the repository, run the following in a virtual environment.

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git#subdirectory=groupquota'
groupquota --help
```

## Budget for the tail

```python
import json
from groupquota import analyze, forecast

with open("example.json", encoding="utf-8") as f:
    report = analyze(json.load(f))
assert report["all_models_round"] == 8
assert report["completions_budget"] == 72

compact = forecast([1, 0, 2, 1], batch=3, target=4, rounds=12, confidence=0.9)
assert compact["models"] == report["models"]
```

There is one survivor per round on average. Four rounds give the expected count of four, yet eight rounds are needed for every model to put at least 90% probability on reaching that count. Sampling can stop earlier when the quota is met.

## Supply observations

`history[round][prompt_group][completion]` holds final finite numeric scores. Keep the same number of groups per round and at least two completions per group with a common group size. A group survives when its maximum differs from its minimum. Choose the upstream metric explicitly. Round scores beforehand if very small differences should be ignored. Missing rewards fail validation. If your trainer implements another filter, provide its per-round survivors directly with `forecast`.

Set positive integer `target` and `rounds` for the quota and maximum generation rounds. `confidence` lies strictly between zero and one, default 0.95. `prior` is an optional pair of positive beta parameters, default [1, 1]. Each entry must lie in [1e-6, 1e6].

| Output model | What it assumes |
| --- | --- |
| independent | Every group succeeds independently at the observed frequency. |
| shared_rate | One unknown rate applies to all future draws. Integrate over a beta posterior using historical successes and failures. |
| round_resample | Draw entire rounds independently from the empirical survivor histogram, preserving within-round count variability. |

`cdf` entries start at round one. The first two curves use log waiting-time recurrences. The third convolves the observed counts, absorbing all outcomes at or above the quota. `expected_rounds_capped` averages the stopping round including failures that spend the full cap. `first_round` is null when the threshold is unreachable within the cap. A prior may assign some success probability even after a completely flat run. Inspect the models separately.

The first two scans use O(rounds × batch) arithmetic. The round model uses O(rounds × target × distinct counts) in the worst case. Oversized requests fail early to bound work. Tiny tails and comparisons extremely near a cutoff are limited by floating-point precision. Use `-` for stdin. With `--require`, exit 1 if any model misses the target probability. Invalid input exits 2.

[See the recorded reward comparison with verl and SciPy](BENCHMARK.md).

## Background and tests

The verl DAPO recipe documents dynamic sampling and group filtering. [Read the source context](https://verl.readthedocs.io/en/latest/algo/dapo.html).

```sh
python -m unittest -v test_groupquota.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
