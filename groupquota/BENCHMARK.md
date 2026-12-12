# Budget for six informative groups

The [pinned agent training log](https://huggingface.co/datasets/kashif/train_rl_agent_completions/tree/a5355e377d1e1c9bb2eda85ba6f6cbc065206725) provides 40 sampled steps. The reader verifies the files’ SHA-256 and step numbers. Within each sampled step it buckets by the complete initial system and user messages, yielding four buckets of four. This is a reconstruction. Two independent events with identical prompts could be conflated because the trace lacks generation IDs. These data cannot measure the final loss mask. We use the reported scalar reward.

The benchmark loads the exact [_dapo_filtered_keys method from verl V1](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/trainer/ppo/v1/streaming_dataloader.py#L604-L645) after verifying the file digest. A local fixture supplies the recorded rewards through the extra-metric interface. Both implementations reject the **same 143 groups**. In 23 steps no group survives, in 17 steps one survives. We use the observed step as a hypothetical generation round.

## If the next rounds follow the chosen model

Require six survivors and 95% modeled success within 48 rounds. Each extra round generates four groups.

| Assumption | Expected rounds under cap | Probability by round 15 | First round at 95% | Generated groups at that budget |
| --- | ---: | ---: | ---: | ---: |
| Independent, fixed rate | 14.49 | 62.42% | 25 | 100 |
| Shared uncertain rate, Beta(1,1) prior | 14.57 | 63.33% | 27 | 108 |
| Resample whole rounds | 14.12 | 67.15% | 22 | 88 |

A budget of 27 complete rounds means 432 completions. This is the smallest budget meeting all three modeled thresholds. The spread is a sensitivity result. It is not an empirical coverage guarantee for a later policy. The observed ordering is structured and resampling discards that order. Refit after reward changes, curriculum shifts and policy updates. [Recorded results](results.json).

## Do the issued budgets hold up later?

On the same public log, take the preceding 12 sampled steps and ask for **one** survivor in at most 10 more sampled steps with 90% modeled confidence. This smaller goal allows 19 complete holdouts. A joint budget was available at every origin. It averaged 5.26 rounds and reached the goal in 18/19 cases (94.74%). The cap itself succeeded in 19/19. Four intervening training steps between observations are unavailable here.

A separate synthetic test changes the chance that two binary scores disagree from 45% to 8% at round 160, using eight groups per round. Each decision uses only the preceding 40 rounds. Require six survivors within 20 rounds at 90% modeled confidence.

| First held-out round, zero-based | Budgets issued | Mean allocated rounds | Actual success |
| --- | ---: | ---: | ---: |
| 80–119 | 40/40 | 3.00 | 40/40 |
| 160–199 | 40/40 | 6.25 | **9/40** |
| 240–279 | 40/40 | 15.88 | 39/40 |

All 120 holdouts could have reached the quota at the full cap. The moving estimate lags the abrupt change. Adjacent holdouts overlap, so these fractions describe the replay and cannot be read as independent trials. After a change in scoring logic, separate the regimes and collect fresh rounds before trusting the old budget. No reward implementation changed in the public log as part of this experiment.

## Controls and reproduction

Compare all 144 cumulative probabilities against SciPy survival functions with absolute tolerance 1e-10. Independent counts use a binomial with p = 17/160. Integrating the shared rate gives a beta-binomial with posterior parameters 18 and 144. Because this trace has at most one survivor per step, the round-count convolution has a separate binomial control with p = 17/40. Tests enumerate small cases with several survivors per round.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
curl -fsSL https://raw.githubusercontent.com/verl-project/verl/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/trainer/ppo/v1/streaming_dataloader.py -o /tmp/verl-loader.py
python benchmark.py /tmp/grpo-trace /tmp/verl-loader.py --fetch --verify
```

Tested on Python 3.13. The benchmark executes the named upstream definition only. Omit `--fetch` to reuse downloaded files. No training data is bundled. Use verl to apply actual scheduling, filtering and dispatch policies. This calculation assumes complete fixed-width rounds without in-flight carryover.

## 中文摘要

按每一步内的完整提示前缀重建临时分组，从公开轨迹抽取 40 步，和 verl 的真实分组过滤方法逐组核对，均保留 17 组。以获得 6 组为目标，三种模型的平均消耗相近，但达到 95% 概率分别需要预留 25、27、22 轮。144 个概率点均与 SciPy 核对。
