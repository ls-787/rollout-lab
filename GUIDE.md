# When one stop rule changes the signal

Two rollouts share prompt **a**. The first ends with EOS. The second ends with a two-token handoff marker and receives the only positive score. Two more share prompt **b**, both scoring zero. One contains a tool observation with the same numeric ID as a possible EOS. The other runs into the length limit.

```sh
python walkthrough.py
```

The [offline example](walkthrough.py) uses explicit synthetic tokens and scores. It runs under the same test command as all ten independent projects.

## Follow the data

1. [Rolloutstitch](rolloutstitch/) marks two repeated sampler slots as padding, then joins the four real scores in reverse arrival order. A missing or conflicting score would block its entire group.
2. [Endtrace](endtrace/) compares a configuration that knows the handoff marker with one that omits it. Both drop incomplete completions, count EOS and exclude tool tokens. The tool observation does not trigger a stop.
3. [Grposcope](grposcope/) uses those retained counts with the same original rewards. It also computes an alternative baseline using only surviving completions.

| Measure | With handoff | Without handoff |
| --- | ---: | ---: |
| Tokens retained by the mask | 7 | 4 |
| Retained tokens with nonzero advantage | 5 | 2 |
| Groups with signal on one side only | 0 | 1 |
| Active tokens after recentering on survivors | 5 | 0 |

Group **b** never has a reward difference. In group **a**, removing the marker discards the positive answer. The negative answer still has coefficient −0.5 under the full group mean. Its survivor-only mean equals its own reward. The coefficient becomes zero. This is a controlled sensitivity check. Training behavior also depends on other losses, clipping and gradients.

## Which experiment to run next

| What changed? | Check | When the evidence stops |
| --- | --- | --- |
| Scoring workers or sampler layout | [Assignment identity under 72 Accelerate layouts](rolloutstitch/BENCHMARK.md) | A matching receipt cannot prove that a scorer is correct. |
| Generation config or token template | [Multiple EOS and PAD IDs in three model configs](endtrace/BENCHMARK.md) | Exact ID matching cannot reconstruct stripped text. |
| Group masks or truncation | [640 logged advantages and a mask stress test](grposcope/BENCHMARK.md) | Nonzero coefficients quantify potential signal only. |
| Reward implementation | [Metamorphic tests on TRL reward functions](rewardprobe/BENCHMARK.md) | Relations encode task assumptions. |
| Weights and sparse components | [UltraFeedback ratings with analytical winning intervals](rewardmixer/BENCHMARK.md) | Ratings alone cannot select a better policy. |
| Rollout budget | [DAPO filtering and quota probabilities](groupquota/BENCHMARK.md) | Future reward rates can drift. |
| Sampler or trainer versions | [Correction thresholds from actual loss derivatives](ratioglass/BENCHMARK.md) | Concentration and quality are separate questions. |
| Broadcast frequency | [Version lag and queue replay against verl V1](policyclock/BENCHMARK.md) | Arrival times are held fixed. |
| Length distribution | [KL controller trajectories against OpenRLHF](klpilot/BENCHMARK.md) | Later score inputs are held fixed. |
| Return estimator | [TorchRL and verl comparisons on action spans](returnpath/BENCHMARK.md) | The environment defines the right clock. |

Benchmark dependencies are isolated per directory. Follow its instructions in a fresh environment. The two reports using the same agent trace describe different measurements on the same sample. Avoid treating them as independent replications.

## 中文阅读提示

直接运行根目录的示例即可看到三个工具如何配合。首先把跨进程评分放回原始位置，然后比较停止规则，最后按采样组拆解信号。案例中移除交接标记导致唯一的正向回答被过滤。保留原始基线时负向回答仍有信号，使用剩余回答重算基线后信号消失。

若只有奖励而缺少真实掩码，请区分原始响应长度和最终参与损失的 token 数。若只有历史轨迹，请将排队、采样预算和 KL 实验视为固定输入下的敏感性检查。各报告均列出独立对照、样本来源与适用范围。
