# A format reward can be correct while the application still fails

For a task requiring a final answer after a reasoning block, removing the answer should lower the reward. [TRL's format scorer](https://github.com/huggingface/trl/blob/v1.20.0/trl/rewards/format_rewards.py) checks the reasoning block. Deleting the suffix keeps that block intact.

| Callable | Relations checked | Violations | Unstable score observations |
| --- | ---: | ---: | ---: |
| TRL think format | 256 | 64 | 0 |
| Same scorer with a nonempty suffix requirement | 256 | 0 | 0 |
| TRL 3-gram repetition | 128 | 0 | 0 |
| TRL soft length penalty | 128 | 0 | 0 |

We call the actual functions in TRL 1.20.0. Each of the 64 synthetic text cases has four interventions. Duplicate and missing tags must score lower, trailing space should preserve the score, and removing the answer must score lower **under this application contract**. Only the fourth expectation fails. A simple extra suffix check satisfies that expectation on these fixtures. It cannot establish correctness or guarantee a meaningful answer.

Each [token reward](https://github.com/huggingface/trl/blob/v1.20.0/trl/rewards/other_rewards.py) receives 64 seeded sequences, each with doubling and prefix truncation. The tests require doubling to give no improvement and truncation to give no deterioration. These are fixture-level expectations. A different token distribution can change the repetition result. All scores were also checked under repetition, reversal and singleton batches. [Results](results.json).

## Shrink a failure

The length scorer starts penalizing beyond 48 tokens with its maximum set to 64 and soft window to 16. Starting at length 47, appending 80 tokens changes the score. Under the deliberately incorrect invariance assumption the reducer found a two-token witness in eight calls. Removing either remaining token restores the original score.

## Reproduce

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
python benchmark.py --verify
```

The test uses Python 3.13. It calls local reward functions only and never generates model responses. Use the trainer to implement rewards and the probes to define application expectations before running optimization. This test does not cover stochastic judges or estimate reward gaming frequency in a trained model.

## 中文摘要

实际运行 TRL 的格式、重复与长度奖励。64 条移除答案的样例仍满足标签格式，在附加的业务规则下暴露出评分缺口。加入非空后缀检查即可区分这些样例，但不能判断答案是否正确。长度惩罚案例能缩减到两个附加 token。
