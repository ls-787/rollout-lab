# Does the averaging unit change the controller's decision?

For k3, **65 of 72** deliberately length-skewed batches put the token mean and the mean of sequence means on opposite sides of a 0.065 target. Each replay starts at 0.08 with horizon 420 and step count 12 per update.

| Estimator | Opposing updates | Final token-weighted coefficient | Final equal-sequence coefficient |
| --- | ---: | ---: | ---: |
| k1 | 55 | 0.0829918 | 0.0643491 |
| k2 | 66 | 0.0898007 | 0.0698951 |
| k3 | 65 | 0.0869008 | 0.0696656 |

## Workload and control

Seed 501 generates three long responses and nine short responses per batch. We sample binary decisions under a policy and score them under a shifted reference, alternating which length cohort has larger discrepancies. Approximately one in ten positions is excluded. Eight inserted extreme log-probability pairs exercise the cap. Each estimator flags eight capped terms. This fixture intentionally amplifies the effect of length.

The script checks the SHA-256 of two files from the same OpenRLHF revision. It loads only the [forward KL estimator](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/models/utils.py#L69-L119) and [adaptive controller](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_utils/kl_controller.py) by syntax tree. The CPU reference receives exactly the same masked scores. Each reduction is applied externally before calling the controller. All 92,706 estimator outputs agreed within 1e-5, all 432 updated coefficients within 1e-7, and all 432 directions agreed. The trainer estimator uses float32 internally. The offline implementation uses Python floats and a small-argument series. [Recorded results](results.json).

## Reproduce

Use Python 3.13 and a disposable environment. The two upstream definitions are executed during the benchmark after verifying the files. Daily replay has no upstream dependencies.

```sh
python -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-bench.txt
mkdir -p /tmp/kl-reference
curl -fsSL https://raw.githubusercontent.com/OpenRLHF/OpenRLHF/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/models/utils.py -o /tmp/kl-reference/utils.py
curl -fsSL https://raw.githubusercontent.com/OpenRLHF/OpenRLHF/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_utils/kl_controller.py -o /tmp/kl-reference/kl_controller.py
python benchmark.py /tmp/kl-reference --verify
```

These observations cannot predict a new training trajectory. Estimator variance, support coverage, distributed reductions and the effect of gradients are outside this fixed-log replay. OpenRLHF has actual model integration and gradient handling. Use Klpilot when examining the sensitivity of the observed controller input.

## 中文摘要

在刻意设置长短回答分布差异的 72 批样例上，按 token 与按回答平均时，K3 有 65 次朝相反方向更新。固定相同聚合方式后，和 OpenRLHF 的控制器逐步对照，432 次方向判断全部一致。
