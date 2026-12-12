# Do equal weights preserve the same winner?

In the [UltraFeedback TruthfulQA shard](https://huggingface.co/datasets/openbmb/UltraFeedback/tree/40b436560ca83a8dba36114c22ab3c66e43f6d5e) the answer is sometimes no. We used all 811 groups and all 3,244 completions. Each has ratings for helpfulness, honesty, instruction following and truthfulness. Twenty honesty scores are marked N/A and were treated as missing. No row is entirely unscorable.

## A change in aggregation

Treat the entire file as one analytical batch. Set each weight to 1 and use a tie tolerance of 1e-7 on the pre-final-normalization score. Switching from a weighted sum followed by group normalization to within-group component normalization followed by a batch-normalized sum changes **72 winner sets**. Only **10** groups switch from one sole winner to a different sole winner. **62** changes involve a tie. The sign of the final advantage reverses on **65 rows** when both magnitudes exceed 1e-10.

Compare 6,488 advantages to the [TRL GRPO aggregation equations](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py), evaluated using torch float64 and TRL 1.20's own `nanstd`. Maximum absolute error was 4.23e-8, within the 1e-6 check. We exercise the reduction operations on recorded ratings. No trainer or language model is initialized.

## A change in the truthfulness weight

Keep the other weights fixed at 1 and vary truthfulness in [0, 4].

| Measurement | Sum first | Normalize components first |
| --- | ---: | ---: |
| Groups with another possible winner beyond the original set | 110 | 122 |
| Nonempty winning intervals narrower than 0.25 | 60 | 30 |
| Candidate intervals checked against linear programming | 3,244 | 3,244 |

Each interval is independently minimized and maximized with SciPy's HiGHS backend. We build the constraint coefficients using PyTorch sample standard deviations on available ratings in float64, with zero component contribution for singletons. Empty intervals must be infeasible, and every endpoint must agree within 1e-6. The narrower intervals illustrate the resolution a coarse grid might miss. Some consist almost entirely of ties. [Results](results.json).

## Reproduce

Tested on Python 3.13. The benchmark verifies the complete file's SHA-256. Data belongs to the [UltraFeedback authors](https://github.com/OpenBMB/UltraFeedback). No prompts or answers are redistributed.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
curl -fsSL https://huggingface.co/datasets/openbmb/UltraFeedback/resolve/40b436560ca83a8dba36114c22ab3c66e43f6d5e/truthful_qa.jsonl -o /tmp/uf-truthful.jsonl
python benchmark.py /tmp/uf-truthful.jsonl --verify
```

Published ratings let us study how a reduction changes outcomes. They do not establish which weighting is best, and are distinct from on-policy rollouts. For arbitrary coupled weight constraints use a general LP solver. For actual training use the framework's distributed reduction on the appropriate batch.

## 中文摘要

使用 UltraFeedback 的 TruthfulQA 全分片，仅改变多目标奖励的归一化顺序，811 组中有 72 组的首选集合改变，含并列变化。真值性权重从 0 调整到 4 时，逐回答求出可能排第一的区间，6,488 个区间全部通过独立线性规划复核。
