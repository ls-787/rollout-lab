# How much of a rollout batch still has relative reward signal?

Across 40 sampled training steps in [this public agent RL trace](https://huggingface.co/datasets/kashif/train_rl_agent_completions/tree/a5355e377d1e1c9bb2eda85ba6f6cbc065206725), **143 of 160 reconstructed prompt buckets** had constant reward. Just 68 of 640 answers have a nonzero recorded advantage. The associated responses account for 4,638 of 34,466 reported response tokens. The trace lacks the final loss mask. This first count assumes all reported response tokens survive.

## Check the baseline

For steps 0, 5, …, 195 the script verifies all 40 files by a combined SHA-256 before parsing them. Each step contains 16 rows. Within a step, the script assigns rows to buckets by equality of the complete opening system and user messages. All 160 buckets turn out to contain four rows. The code measures this width from the data. It rejects inconsistent bucket sizes. A repeated prompt could still combine distinct generation events. The dataset has neither event IDs nor the final loss mask, so this is a reconstruction hypothesis. Under that hypothesis, centering without standardization recovers **all 640** logged advantages within 1e-7. The output labels the all-retained projection separately from the synthetic stress test. For an instrumented run see the [per-answer exporter](../INTEGRATION.md).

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

按同一步内开头两条消息的完整内容重建了 160 组，其中 143 组奖励相同。原始日志缺少生成事件标识与最终掩码，无法确认真实分组或有效 token 数。仅做组内中心化即可复现全部 640 条已记录的优势值。另设的高强度过滤实验留下 37 个非零优势 token，若按剩余样本重新估计基线则归零。过滤策略是人为构造的压力测试，不能用于推断原训练任务的实际梯度。
