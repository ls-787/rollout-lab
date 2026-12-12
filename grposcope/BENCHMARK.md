# How much of a rollout batch still has relative reward signal?

Across 40 sampled training steps in [this public agent RL trace](https://huggingface.co/datasets/kashif/train_rl_agent_completions/tree/a5355e377d1e1c9bb2eda85ba6f6cbc065206725), **143 of 160 groups** had constant reward. Just 68 of 640 answers have a nonzero recorded advantage. The associated responses account for 4,638 of 34,466 reported response tokens. The trace lacks the final loss mask. This first count assumes all reported response tokens survive.

## Check the baseline

For steps 0, 5, …, 195 the script verifies all 40 files by a combined SHA-256 before parsing them. Each step contains 16 rows. Each consecutive four share the same system and user messages, as checked on the actual JSON in the `messages` field. Within each four, centering without standardization recovers **all 640** logged advantages within 1e-7. This is evidence about the recorded values, independent of any training configuration inferred from metadata.

The second control applies the [TRL 1.20 GRPO equations](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py) with PyTorch float64 and TRL's own `nanstd`. We compare both baselines, group, batch and unscaled normalization, and both mask scenarios. Across 7,680 scalar checks, maximum absolute error was 7.8169e-8. TRL's count correction involves default floating point division. The acceptance tolerance is 1e-7 with zero relative tolerance. All nonzero classifications agreed separately at that threshold. These are repeated computations on the same trace. [Machine-readable results](results.json).

## Counterfactual, separate from the logged run

As a stress test, withhold score 9 in each step, retain up to 40 tokens per answer and drop responses over 47 tokens. These cutoffs deliberately create severe selection. Of the 17 initially variable groups, 16 lose every nonzero coefficient and one becomes one-sided. Of 8,748 retained tokens, **37** have a nonzero coefficient. If the baseline is recomputed from survivors, even these 37 lose that signal.

A batch's reward standard deviation alone cannot explain this difference. Check sampling and retention by group before changing the reward. Use the trainer's own loss computation for importance weighting, clipping, KL and optimization. There is no model, gradient calculation or GPU throughput test here.

## Reproduce

Use Python 3.13 with curl. Only `--fetch` makes network requests for data. A second run can reuse the cached files. No original conversations are bundled.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
python benchmark.py /tmp/grpo-trace --fetch --verify
```

## 中文摘要

公开样本中 160 组有 143 组奖励相同。仅做组内中心化即可复现全部 640 条已记录的优势值。另设的高强度过滤实验留下 37 个非零优势 token，若按剩余样本重新估计基线则归零。过滤策略是人为构造的压力测试，不能用于推断原训练任务的实际梯度。
