# When one stop rule changes the signal

[Use your own trainer logs](INTEGRATION.md) · [Capture points for all ten tools](#where-to-collect-evidence-in-a-real-run)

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
| Broadcast frequency | [Version lag and queue replay against verl V1](policyclock/BENCHMARK.md) | Fixed service times may change under real load. |
| Length distribution | [KL controller trajectories against OpenRLHF](klpilot/BENCHMARK.md) | Later score inputs are held fixed. |
| Return estimator | [TorchRL and verl comparisons on action spans](returnpath/BENCHMARK.md) | The environment defines the right clock. |

Benchmark dependencies are isolated per directory. Follow its instructions in a fresh environment. The two reports using the same agent trace describe different measurements on the same sample. Avoid treating them as independent replications.

## 中文阅读提示

直接运行根目录的示例即可看到三个工具如何配合。首先把跨进程评分放回原始位置，然后比较停止规则，最后按采样组拆解信号。案例中移除交接标记导致唯一的正向回答被过滤。保留原始基线时负向回答仍有信号，使用剩余回答重算基线后信号消失。

若只有奖励而缺少真实掩码，请区分原始响应长度和最终参与损失的 token 数。若只有历史轨迹，请将排队、采样预算和 KL 实验视为固定输入下的敏感性检查。各报告均列出独立对照、样本来源与适用范围。
## Where to collect evidence in a real run

The [per-answer export guide](INTEGRATION.md) links the pinned CPU training step and the separate verl DataProto path. The other tools consume the indicated intermediate records directly. Keep them private and remove prompt text when it is unnecessary. Use synthetic fixtures for bug reports.

| What to capture | Tool | What to revisit |
| --- | --- | --- |
| Before dispatch and on receipt, preserve the generation manifest, sampler padding and exact score revision | [Rolloutstitch](rolloutstitch/) | Sampler duplication, missing members or retries with different scores |
| Right before decoding, retain response IDs, original length and positions written by tools | [Endtrace](endtrace/) | Effective EOS list, PAD overlap, custom stop IDs and the actual length budget |
| At generation scoring, retain group membership, weighted reward, final mask and logged coefficient | [Grposcope](grposcope/) | Truncation policy, group size and reward scaling |
| After individual reward functions and before reduction, retain each value including missing values | [Rewardmixer](rewardmixer/) | Weights and aggregation order. Separate changes to ties from sole-winner switches. |
| During scorer tests, collect scores for controlled mutations using the same model and data revision | [Rewardprobe](rewardprobe/) | Format, answer presence and correctness as distinct expectations |
| Before filtering, record survivor counts by whole generation round in time order | [Groupquota](groupquota/) | Maximum extra generation rounds and recalibration after a scoring change |
| Before correction, align rollout and trainer log probabilities for each sampled token | [Ratioglass](ratioglass/) | Token or sequence correction, truncation or masking, support and cap |
| At dispatch, completion and policy publication, retain clock ticks and step numbers | [Policyclock](policyclock/) | Stale-group policy, outstanding capacity and broadcast period |
| Before a KL penalty update, retain policy and reference log probabilities with an eligibility mask | [Klpilot](klpilot/) | Estimator, averaging unit, cap and horizon measured in controller steps |
| Before advantage estimation, retain raw positions, tool spans and the pre-reset final state value | [Returnpath](returnpath/) | Termination, bootstrapping and the discount clock |

### A quick decision after replay

- A recorded coefficient differs from replay. Check score aggregation, batch composition and numeric precision before changing the reward.
- Replayed coefficients match but only one sign survives. Inspect the exact masked answer and its ending. Do not automatically replace the trainer's group mean with a survivor mean.
- A batch is flat before any filtering. Inspect missing scores and scorer behavior first, then estimate how many additional groups may be needed.
- No terminal token is visible. The returned text alone cannot distinguish a stripped marker, an aborted request or a generation limit.

The policy comparison includes a separate capacity-limited replay. Only that control shifts future dispatches. [Results and limits](policyclock/BENCHMARK.md).
