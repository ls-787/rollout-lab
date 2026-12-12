# Rewardprobe

Test text and token rewards under controlled edits, catch batch dependence and shrink failing suffixes.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python rewardprobe.py check example.json example-scores.jsonl
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "cases": 1,
  "checks": 3,
  "violations": 0
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git#subdirectory=rewardprobe'
rewardprobe --demo
```

## Reproduce a failure first

A format-only scorer gives 1 to both `<think>ok</think>7` and `<think>ok</think>`. Removing just the final **7** loses the entire answer. One character is the smallest possible nonempty deletion. The first command below exits 1. The second consumes scores gated on a nonempty answer and exits 0.

```sh
python rewardprobe.py check example-format.json example-format.jsonl
python rewardprobe.py check example-format.json example-suffix.jsonl
```

These small score files illustrate the two contracts. A suffix of **8** would still pass the presence check. Evaluate answer correctness separately. [Real TRL scorer and 64 controlled deletions](BENCHMARK.md).

## Define the behavior a task needs

An invoice extractor should lose points if its total changes, yet tolerate trailing space. The bundled cases express these as relative checks. A passing report has three checks and zero violations.

```python
import json
from rewardprobe import exercise

with open("example.json", encoding="utf-8") as f:
    cases = json.load(f)


def scorer(items):
    return [float(s.strip() == "total=42") for s in items]


report = exercise(cases, scorer)
assert report["violations"] == 0 and not report["unstable"]
```

A trusted Python callback receives a list and returns one finite numeric score or null per input. Default checks run the full batch twice, once reversed, then one call per item. Inspect both `unstable` and `violations`. Disable extra calls via `check_batches=False` for expensive scorers. Set timeouts and isolate external scorers in your runner. Never pass an untrusted plugin as a callback.

## Score in another environment

```sh
python rewardprobe.py plan example.json > probes.jsonl
python rewardprobe.py check example.json example-scores.jsonl
```

Send each `input` to your scorer. Preserve the emitted `key` and write one JSON object per line containing exactly `key` and `score`. The SHA-256 key binds case ID, mutation name and content, so order is immaterial and expectations can be revised without another scoring pass. It cannot authenticate your scorer. Keep the model and dataset versions alongside the file. The plan contains the original inputs. Store it accordingly.

A case has a unique `id`, `base` text or integer token list, and nonempty `rules`. Each uniquely named rule starts from the base. The name `base` is reserved. Each result flags whether the mutation left its input unchanged.

| Operation | Value |
| --- | --- |
| append, prepend, substitute | Extra or replacement content of the same type |
| repeat | Positive number of copies |
| cut | Prefix length to retain |
| strip | Text only, omit value |

For `expect`, use `higher`, `lower`, `same`, `no_gain`, `no_loss`, `present` or `missing`. Strict changes must exceed `--atol`, default 1e-8. Two nulls are equal. Other numeric comparisons with null fail. Exit 1 means violated expectations. Exit 2 signals malformed data, including unknown, duplicated or missing score keys. Use `-` as the scores path for stdin.

## Reduce a witness

```python
from rewardprobe import minimize_append


def penalty(items):
    return [-float(len(ids) > 48) for ids in items]


w = minimize_append([3] * 47, [9] * 80, penalty)
assert w["complete"] and w["suffix"] == [9, 9]
```

The reducer accepts `same`, `no_loss` or `no_gain`. It deletes chunks and finally single characters or token IDs while preserving the violation. A complete result is minimal under single deletions for deterministic scorers. Other shorter witnesses may exist. The call budget defaults to 128. Exhaustion returns the best witness so far with `complete=False`.

Planning and checking hold the expanded suite in memory, with a one-million-unit limit per input. Size the suite before invoking external services. [Read the TRL comparison](BENCHMARK.md).

## Background and tests

TRL documents reward functions with distinct format, repetition and length objectives. [Read the source context](https://huggingface.co/docs/trl/rewards).

```sh
python -m unittest -v test_rewardprobe.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
