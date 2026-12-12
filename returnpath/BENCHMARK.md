# Check two boundaries in action-level GAE

Seed 4213 generates 256 episodes, each with 64 positions. The first 128 end at a terminal state and have rewards on model actions only. The others are truncated with known final state values and may contain rewards at observation positions. There are 7,567 model decisions and 980 nonzero observation rewards. Gamma is 0.9375 and lambda is 0.875.

## Controls

1. [TorchRL's generalized advantage estimate](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/objectives/value/functional.py) receives action-level inputs built by an independent forward scan. Every episode ends a trace. Only true terminals disable the bootstrap. The control uses per-decision discounts, either one gamma or gamma raised to the span length. For both clocks together, **15,134** pairs of advantages and value targets match at absolute tolerance 1e-11.
2. [verl's masked GAE](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/trainer/ppo/core_algos.py#L216-L257) is compared only on the shared terminal, action-clock case with zero observation rewards. The script verifies the pinned source digest, loads the function without its registration decorator, and stubs whitening as identity. We compare the return tensor formed before whitening, only at model positions. All **3,753** targets match at 1e-11.

## Counterfactuals

With the action clock as reference, removing the final bootstrap changes 3,814 decisions by more than 1e-9 and reverses the sign at 326. Switching the discount clock changes 7,227 and reverses 219. These findings describe the constructed fixture, with deliberately nontrivial final states and rewards. They make no estimate of training quality. [Results](results.json).

## Reproduce

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
curl -fsSL https://raw.githubusercontent.com/verl-project/verl/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/trainer/ppo/core_algos.py -o /tmp/verl-core.py
python benchmark.py /tmp/verl-core.py --verify
```

Tested on Python 3.13 with CPU float64. The benchmark executes the indicated source definition after digest verification. Use TorchRL or verl for tensor computation and accelerator integration. This tool makes attribution, timing and reset choices inspectable by original index. It does not calculate normalized policy losses.

## 中文摘要

用两种折扣时钟重建 256 条轨迹，与 TorchRL 对照 15,134 个动作的优势和目标值。另在共同支持的终止情形下，对照 verl 的 3,753 个回报值。把截断的末状态估值置零时，合成数据中有 326 个动作的优势变号。
