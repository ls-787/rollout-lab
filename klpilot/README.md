# Klpilot

Replay KL controllers and identify individual responses that reverse a penalty adjustment.

[中文入口](../README.zh-CN.md) · [Comparison and trade-offs](BENCHMARK.md) · [Compatibility](../CHANGELOG.md)

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python klpilot.py example.json --summary
```

Selected output from the bundled example, using dotted paths and zero-based array indices.

```json
{
  "final.k3": {
    "token": 0.098,
    "sequence": 0.10200000000000001
  },
  "opposite_batches.k3": 1
}
```

Install only this tool in a virtual environment. The installed command includes the sample files. [Pinned installation](../INSTALL.md) is available for reproducible runs.

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git#subdirectory=klpilot'
klpilot --demo
```

## Diagnose a surprising penalty change

```python
import json
from klpilot import replay

with open("example.json", encoding="utf-8") as f:
    report = replay(json.load(f))
case = report["batches"][0]["estimators"]["k3"]
assert case["opposite"]
assert case["token"]["pivotal"][0]["id"] == "long"
assert case["token"]["after"] < 0.1 < case["sequence"]["after"]
```

A long answer with identical policy and reference scores pushes the token-weighted k3 mean down to about 0.092. Weighting each answer equally gives 0.245. With a target of 0.2, the first controller reduces the penalty and the second raises it.

### Check the deletion directly

| Averaging | Omitted | Valid tokens | Contribution to original mean | Mean after deletion | Direction |
| --- | --- | ---: | ---: | ---: | --- |
| Token | long | 9 | 0 | 0.367879 | down → up |
| Response | short | 1 | 0.122626 | 0.183940 | up → down |
| Response | medium | 2 | 0.122626 | 0.183940 | up → down |

```python
import math

with open("example.json", encoding="utf-8") as f:
    source = json.load(f)
for mode in ("token", "sequence"):
    for hit in case[mode]["pivotal"]:
        original = source["batches"][0]
        trimmed = dict(original, rows=[r for r in original["rows"] if r["id"] != hit["id"]])
        physical = replay(dict(source, batches=[trimmed]))["batches"][0]["estimators"][
            "k3"
        ][mode]
        assert math.isclose(physical["current"], hit["without"], rel_tol=1e-14)
        assert physical["direction"] == hit["direction_without"]
```

## Data contract

The JSON request needs a positive `initial` penalty, `target` divergence, integer `horizon` and chronological `batches`. Supply an explicit positive integer `n_steps` in the same units as the horizon for each batch. There is no automatic conversion from token count. Each row has a string `id` unique within its batch and aligned `policy` and `reference` arrays of natural log probabilities for the selected tokens. Use an optional integer binary `mask` to exclude padding and tools.

Masked positions are skipped even when null. Unmasked log probabilities must lie in [−1e9, 0]. Empty rows are named in `skipped`. A fully masked batch or a nonpositive or nonfinite next coefficient is rejected. CLI errors exit 2. `--check k3` exits 1 if any batch has opposing k3 directions. Use `-` for stdin.

## Read the six paths

Let d be log policy minus log reference. k1 uses d, k2 uses d²/2, and k3 uses exp(−d) − 1 + d. Each term is clipped symmetrically at `cap`, default 10. k1 can have a negative sample mean. k2 is a local approximation. Sampling policy, clipping and missing support all matter for interpreting any estimate.

For each estimator we average over valid tokens and separately over response means. Each path multiplies its own prior coefficient by 1 plus the target-relative error clipped to ±0.2 times n_steps/horizon. `direction` records the comparison to the target with near ties treated as zero. `pivotal` lists every row whose omission changes that comparison, holding other scores fixed. Omission is evaluated within the current batch. It does not alter future inputs. Each pivotal row reports its valid token count, capped count, token sum, contribution to the current mean, and recomputed mean and direction after omission.

### A large outlier can hide the remaining answer

With a cap of 1e30 and target 0.2, the two K3 deltas −50 and +1 give contributions on very different scales. Subtracting the larger term from a rounded total gives zero. Deleting it and recomputing leaves exp(−1) ≈ 0.367879, still above target. The implementation aligns each rounded per-response value to a common power-of-two denominator and removes its integer numerator before division. This preserves small terms without quadratic replays. Rounding in the original log scores and per-response estimates remains. The regression compares both averaging modes against fresh deletions.

Runtime is linear in the number of tokens and responses. The CLI holds the input and report in memory. This is a forward diagnostic on frozen scores. [Compare all paths with OpenRLHF](BENCHMARK.md).

## Background and tests

OpenRLHF implements a proportional KL controller with clipped relative error. [Read the source context](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_utils/kl_controller.py).

```sh
python -m unittest -v test_klpilot.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
