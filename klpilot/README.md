# Klpilot

Replay KL controllers and identify individual responses that reverse a penalty adjustment.

复算 KL 惩罚系数路径，定位让控制器调节方向改变的具体回答。

## Try it

Run the example from this directory with Python 3.9 or later. It uses only the standard library.

```sh
python klpilot.py example.json --summary
```

To install just this tool from the repository, run the following in a virtual environment.

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git#subdirectory=klpilot'
klpilot --help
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

## Data contract

The JSON request needs a positive `initial` penalty, `target` divergence, integer `horizon` and chronological `batches`. Supply an explicit positive integer `n_steps` in the same units as the horizon for each batch. There is no automatic conversion from token count. Each row has a string `id` unique within its batch and aligned `policy` and `reference` arrays of natural log probabilities for the selected tokens. Use an optional integer binary `mask` to exclude padding and tools.

Masked positions are skipped even when null. Unmasked log probabilities must lie in [−1e9, 0]. Empty rows are named in `skipped`. A fully masked batch or a nonpositive or nonfinite next coefficient is rejected. CLI errors exit 2. `--check k3` exits 1 if any batch has opposing k3 directions. Use `-` for stdin.

## Read the six paths

Let d be log policy minus log reference. k1 uses d, k2 uses d²/2, and k3 uses exp(−d) − 1 + d. Each term is clipped symmetrically at `cap`, default 10. k1 can have a negative sample mean. k2 is a local approximation. Sampling policy, clipping and missing support all matter for interpreting any estimate.

For each estimator we average over valid tokens and separately over response means. Each path multiplies its own prior coefficient by 1 plus the target-relative error clipped to ±0.2 times n_steps/horizon. `direction` records the comparison to the target with near ties treated as zero. `pivotal` lists every row whose omission changes that comparison, holding other scores fixed. Omission is evaluated within the current batch. It does not alter future inputs. Near ties can be sensitive to floating-point subtraction.

Runtime is linear in the number of tokens and responses. The CLI holds the input and report in memory. This is a forward diagnostic on frozen scores. [Compare all paths with OpenRLHF](BENCHMARK.md).

## Background and tests

OpenRLHF implements a proportional KL controller with clipped relative error. [Read the source context](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_utils/kl_controller.py).

```sh
python -m unittest -v test_klpilot.py
```

[MIT](LICENSE) · [All tools in this collection](../README.md)
