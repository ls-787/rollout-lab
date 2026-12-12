# Grposcope

Trace group-relative reward signal through tool masks, truncated completions and missing scores.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python grposcope.py example.jsonl --size 2 --summary
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "raw_tokens": 16,
  "retained_tokens": 8,
  "positive_tokens": 0,
  "negative_tokens": 3
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git#subdirectory=grposcope'
grposcope --demo
```

## What survives a mask?

In the example, group **a** has rewards 0 and 1. Its positive completion is truncated and two tool tokens on its negative completion are excluded. Group **b** has two equal rewards. Eight tokens remain, yet only three carry nonzero group-relative coefficients. All three are negative. Recenter the survivors and even those three coefficients vanish.

This local fixture differs from the four-rollout [stop-marker example](../GUIDE.md). Run `python grposcope.py example.jsonl --size 2` for all rows.

| Answer | Reward | Raw tokens | After supplied mask | Truncated | Retained | Advantage | Survivor-only |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| a / 0 | 0 | 5 | 3 | no | 3 | −0.7070 | 0 |
| a / 1 | 1 | 6 | 6 | yes | 0 | +0.7070 | excluded |

```python
from grposcope import audit, read

with open("example.jsonl", encoding="utf-8") as f:
    result = audit(read(f), size=2, denominator=8)
s = result["summary"]
assert (s["retained_tokens"], s["negative_tokens"]) == (8, 3)
assert s["recentered_active_tokens"] == 0
assert s["denominator_difference"] == 0
```

## Export one batch

[Export from a pinned TRL trainer or verl DataProto](../INTEGRATION.md) when you need verified generation IDs and an observed mask. The direct CLI below is also useful for deliberate assumptions. Each JSON line describes a completion. Rows may be interleaved. A **group** identifies the generation event, so give a repeated prompt a new group. Collect the global batch across workers first, particularly with `--scale batch`.

| Field | Contract |
| --- | --- |
| `group`, `id` | Nonempty strings. IDs must be unique within a group. |
| `reward` | Final scalar, or null to exclude an unscorable completion from statistics. |
| `tokens` | Nonnegative response length before any exclusion. Exclude padding here or encode it in the mask. |
| `mask` or `kept` | Optional binary array of that length or an integer count of surviving tokens. Default keeps all. |
| `truncated` | Optional boolean. Drops the whole remaining response unless `--keep-truncated` is passed. |
| `logged` | Optional reported advantage for comparison against the original baseline. |

`--size` requires every group to be complete. Unknown fields, duplicate identities, nonfinite scores and malformed masks fail closed with exit 2. Supply `-` for stdin. With `--check`, exit 1 flags zero active tokens across the batch, logged discrepancies or a differing `--denominator`. All other valid runs exit 0.

## Interpret both columns

- `advantage` centers all scored siblings including those later removed. `--scale none` stops there. The default divides by group sample SD plus 0.0001. Batch scaling uses the sample SD of all scored rewards with the same offset. Set `--epsilon 1e-6` for the normalized verl outcome estimator in the repository example.
- `recentered` repeats the calculation after removing fully masked rows, including recalculating batch SD. Removed rows display null. Both estimators give unscorable rows zero signal. Recomputing is a sensitivity check and changes the objective.
- `--atol` defaults to 1e-7 for both zero classification and absolute log disagreement. `denominator_difference` subtracts the retained token count from the supplied count. Check the trainer's exact accumulation window before interpreting it.
- A group can have an uninformative baseline, no surviving signal, one sign or both. `sign_flip_tokens` counts direct reversals. Gains and losses count crossings of the zero threshold.

The audit is linear in records and mask entries and holds a batch of row summaries in memory. Use scaled rewards of ordinary magnitude. Binary64 arithmetic may differ from accelerator precision near zero. Token eligibility does not quantify a parameter update.

[See the 640-answer replay and TRL comparison](BENCHMARK.md).

## Background and tests

A TRL discussion about token denominators led to the separate accounting of mask exclusions and nonzero coefficients here. [Read the source context](https://github.com/huggingface/trl/issues/6369).

```sh
python -m unittest -v test_grposcope.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
