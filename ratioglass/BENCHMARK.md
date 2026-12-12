# The same log probabilities can tell different stories

The seeded experiment generates 80 sequences of binary decisions. The sampler draws from a Bernoulli distribution with p uniform from 0.2 to 0.8. An independently perturbed policy scores those decisions. Variable lengths, holes every 11 tokens and 38 missing sampler scores leave 4,066 active positions. Missing scores use the unit correction. The bulk of the example uses mild mismatches, with occasional large cumulative shifts.

## Against the actual trainer loss

The control calls [TRL 1.20's GRPOTrainer._compute_loss](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py) with fixed CPU log probabilities and a single-process accelerator stub. It sets the current policy equal to the old policy, sets KL to zero and uses BNPO reduction. This isolates the old-policy to sampler correction. The negative derivative with respect to an independent advantage at each position, multiplied by the valid position count, recovers each applied weight. For sequence weights we read the first retained token, always position zero here.

On all **24** settings, support, retained token counts and modified ratio counts matched. ESS agreed within 1e-8, log total weight and largest normalized share within 1e-10. The run uses PyTorch float64. [Full sweep](results.json).

## Decision

Every mode uses floor 0.2 and caps 1, 1.5, 2, 3, 8 and 32. Require at least 70% support and ESS of at least half the initial unit count. Among feasible options minimize normalized total variation, breaking ties in favor of a larger cap.

| Correction | Raw ESS fraction | Selected cap | ESS fraction after | Units left |
| --- | ---: | ---: | ---: | ---: |
| Token mask | 0.972212 | 32 | 0.972026 | 4,062 / 4,066 |
| Token truncate | 0.972212 | 32 | 0.972372 | 4,066 / 4,066 |
| Sequence mask | 0.219294 | none | — | — |
| Sequence truncate | 0.219294 | 2 | 0.571955 | 80 / 80 |

At the chosen sequence cap, 1,801 token positions are affected and total variation is 0.206347. Passing a concentration threshold can entail a large redistribution. A very different data set can lead to a different choice. The modes operate on different units and should be chosen by the training objective.

## Reproduce

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
python benchmark.py --verify
```

Tested with Python 3.13. No model, vLLM server or network calls are needed after installation. TRL covers actual optimization and distributed metric handling. This replay compares candidate policies on one fixed synthetic batch. It does not measure model quality, wall time or bias against a true target reward.

## 中文摘要

用同一批固定概率调用 TRL 的实际损失函数，通过优势值的导数还原修正权重。24 组配置的保留数量和有效样本量通过核对。按 token 统计时权重很均匀，按序列相乘后则高度集中，所设约束下没有可行的序列丢弃阈值。
