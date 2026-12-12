# Returnpath

Reconstruct GAE across tool observations and trace sign reversals caused by timeout handling or discount clocks.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python returnpath.py example.json --summary
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "truncated": 1,
  "clock_sign_flips": 1,
  "bootstrap_sign_flips": 2
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git#subdirectory=returnpath'
returnpath --demo
```

## Find the source of a sign change

```python
import json
from returnpath import replay

with open("example.json", encoding="utf-8") as f:
    report = replay(json.load(f))
timeout, tool = report["episodes"]
last = timeout["actions"][-1]
assert last["advantage"] > 0 > last["zero_bootstrap_advantage"]
assert tool["aligned_advantages"][1:] == [None, None]
assert tool["actions"][0]["alternate_advantage"] < 0
```

The timeout's final state value is 2. Removing it flips both advantages. In the other episode, a reward of 1 arrives two positions after an action valued at 0.9. Crediting it at full weight gives a positive error. Discounting it twice gives 0.81, below the estimate.

### Check the time limit in three steps

1. The last decision has value 0.8. With a truncated endpoint its residual is 0 + 0.9 × 2 − 0.8 = **1.0**. A terminal endpoint would give −0.8.
2. The first decision owns the tool observation. Its residual is 0.25 + 0.9 × 0.8 − 0.4 = **0.57**.
3. Its advantage is 0.57 + 0.9 × 0.8 × 1.0 = **1.29**. Forcing a terminal endpoint would give **−0.006**.

Preserve the separate `terminated` and `truncated` flags from the environment. When a true terminal also hits a time limit, use the terminal value convention. For autoreset environments, verify that the supplied final observation belongs to the completed episode.

## Define time explicitly

Set `gamma` and `lambda` in [0,1]. Provide separate episodes so the trace never crosses a reset. Each episode has a unique string `id`, an `end` of `terminal` or `truncated`, and aligned arrays.

| Array | Meaning |
| --- | --- |
| mask | 1 for a model decision, 0 for an environment observation |
| values | State value just before each decision. Observation values may be null and are ignored. |
| rewards | Realized reward at each position, including tool outcomes. |

Remove padding first. Leading observations must have zero reward. Each decision owns its position and all subsequent observations until the next decision. A truncated episode requires a `bootstrap` from its final observed state. Use the pre-reset state. True terminals use zero. Missing owner actions, invalid data, empty episodes and nonzero terminal bootstrap values exit 2.

- With the default `clock: action`, sum rewards in each span and discount the next decision once.
- With `clock: position`, discount span rewards starting at power zero and discount the next state by gamma to the power of span length.
- Under both clocks, the residual is the span reward plus discounted next value minus current value. Add the next advantage multiplied by the same span discount and one lambda. The target is current value plus advantage. No whitening is applied.

Read `index` and exclusive `until` in the unpadded arrays. `alternate_advantage` switches the clock. `zero_bootstrap_advantage` instead keeps the chosen clock and removes the boundary value. The summary counts changes and sign reversals outside absolute tolerance `atol`, default 1e-9. Use `--fail-on-flip` to return status 1 on a sign reversal and `-` to read stdin.

Processing is linear in positions with the full trace retained for reporting. Position time is appropriate only if every recorded position advances the chosen clock. Irregular real-time transitions require their own discounts. [See the TorchRL and verl comparisons](BENCHMARK.md).

## Background and tests

Gymnasium explains the difference between a terminal state and an external time limit. [Read the source context](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).

```sh
python -m unittest -v test_returnpath.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
