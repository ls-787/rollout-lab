# From a training batch to the affected answer

[中文接入](#中文接入) · [Standalone estimator](grposcope/) · [Symptom guide](GUIDE.md)

## Start with the files you have

| Available evidence | What you can do |
| --- | --- |
| One of the sanitized JSONL batches below | Replay directly from this checkout with Python 3.9+. No model packages needed. |
| Access to one training step | Capture a new local batch with the matching exporter below. |
| Only a reward average, length histogram or dashboard | Per-answer recovery is impossible. Record an event ID, answer ID, generation width, scale, scalar reward, unpadded length, truncation flag, final mask and logged advantage in the next run. |
| Individual scores and lengths without masks | Try explicitly labeled assumptions in [Grposcope](grposcope/). They cannot establish which tokens participated in the recorded loss. |

Run these commands from the checkout root. The first inspects a controlled batch generated with a real trainer. It is separate from the stop-marker demo.

```sh
python integration.py example-trl.jsonl
python integration.py example-trl.jsonl --group gbe30f23d6b34c5ba --id r583a9e50c929c262 --json
```

```console
Observed 2 groups, 6 answers, 1 truncated, 9 active of 11 kept tokens
Replay 0 disagreements in 6 logged coefficients
Counterfactual survivor-only active tokens 5
```

The terminal output continues with group and answer IDs. In the first group the score-1 answer lacks an ending token recognized by the trainer. Its logged advantage is +0.66667 and its four mask bits are zero. The two remaining answers keep four tokens with negative advantages. Check the tokenizer's EOS and PAD IDs, the generation length cap and `mask_truncated_completions` before interpreting a change in rewards. A stop marker stripped upstream would need independent evidence from the generator.

The report always calculates batch statistics before filtering the displayed groups. Use `--id` to retain the selected answer and all its siblings. `--check` exits 1 for any one-sided group, fully masked group, no active tokens in the batch or a logged disagreement. A valid flat group alone does not trigger failure in an otherwise active batch. Malformed or insufficient data exits 2. For an aggregate-only example, put `{"reward/mean":0.25}` on one line in a file and pass it to the same command.

## TRL 1.20.0

### Reproduce locally

Use a clean Python 3.13 environment. A run folder must be new. The smoke script builds a tiny random GPT-2 model and word-level tokenizer in memory. It executes a real optimizer step, requires a parameter change and compares the updated state dictionary tensor by tensor against an uninstrumented trainer. Neither run downloads a model. A local scoring function supplies deterministic fixture rewards. The default path uses TRL's experimental `rollout_func` to control lengths and one tool span per group.

```sh
python3.13 -m venv .bench
. .bench/bin/activate
python -m pip install -r requirements-trl.txt
run=$(mktemp -d)
python trl_smoke.py "$run/controlled"
python integration.py "$run/controlled/b000001.jsonl"
python trl_smoke.py "$run/native" --native
```

The `--native` variant samples directly from the random model. Its token counts can vary across platforms and versions. Other separately tested variants are `--scale group`, `--scale batch`, `--keep-truncated` and `--weighted`. The weighted fixture uses two sparse sources with weights 2 and 0.5. The controlled case with truncations retained kept 15 tokens and 13 carried nonzero logged advantages. The default kept 11 with 9 active. These observations measure a single synthetic step.

### Capture a batch from your own trainer

1. Put this checkout on the Python import path. Before repeating prompts, attach a unique string `group_id` to each source example. For a Hugging Face Dataset, `dataset.map(lambda row, i: {"group_id": str(i)}, with_indices=True)` works when each index is distinct in the generation batch. Keep this column with `remove_unused_columns=False`. Your reward callables need to accept the additional keyword, normally via `**kwargs`.
2. In the existing script, import the mixin and construct this subclass with the same arguments. The leftmost base matters. Pick a new run directory **outside** the source tree. First try a short disposable run. Export errors are propagated to the caller.
3. Run the importer on one whole generation batch. Copy a displayed ID into the lookup command. The resulting original group, slot, global step and zero-based row are private coordinates into the pre-shuffle generation batch. They are independent of the eventual optimizer microbatch position.

```python
from trl import GRPOTrainer
from trl_export import CaptureGRPO

class TracedTrainer(CaptureGRPO, GRPOTrainer):
    pass

# model, args, dataset and score come from your existing training script.
trainer = TracedTrainer(model=model, args=args, train_dataset=dataset, reward_funcs=score)
trainer.trace_to(run_directory)
trainer.train()
```

```sh
python integration.py "$run/controlled/b000001.jsonl" --json
id=$(python -c 'import json,sys; print(next(json.loads(x)["id"] for x in open(sys.argv[1]) if json.loads(x)["truncated"]))' "$run/controlled/b000001.jsonl")
python integration.py "$run/controlled/b000001.jsonl" --id "$id" --lookup "$run/controlled/private/b000001.jsonl"
```

In the controlled fixture the original slot is `slot-2` at row 2. Fresh runs generate new pseudonyms. Use the same local trace when resolving a coordinate. The sidecar contains identifiers only. To inspect the original text, use your own run log with those coordinates.

### Exact scope

The [adapter](trl_export.py) wraps two internal methods of [the pinned GRPO trainer](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py). It captures the weighted, NaN-aware sum from the reward matrix and preserves a completely unscored row as null. It obtains the length before padding and checks the final ID against TRL's EOS and PAD set. It reads the returned advantages and multiplies the returned completion mask and optional tool mask exactly once. The count must agree with the trainer's batch denominator field. Padded positions must be inactive. No extra removal is performed based on the truncation flag.

The mixin checks the configured `num_generations` against explicit IDs, equal input prompts and equal rendered prompt IDs in each group. It refuses incomplete groups, repeated labels for different blocks, distributed batches, dynamic environments, vLLM, Liger, entropy selection, off-policy filtering and normalize-then-sum aggregation. The tested loss is `grpo`. The mask reader also accepts `bnpo`, `dr_grpo` and `dapo` for inspection only. It skips evaluation passes. Use the trainer's actual loss and gradients to study weighting, clipping, extra losses, optimizer behavior or multi-step learning. The exporter adds host transfers and file writes to the training path. No throughput claim is made.

## verl outcome GRPO

The [adapter](verl_export.py) checks the digests of the [protocol](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/protocol.py) and [estimator](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/trainer/ppo/core_algos.py). This separate Python 3.13 environment uses the pinned source tree on the import path.

```sh
run=$(mktemp -d)
python3.13 -m venv "$run/env"
. "$run/env/bin/activate"
python -m pip install -r requirements-verl.txt
git clone --filter=blob:none --no-checkout https://github.com/verl-project/verl.git "$run/verl"
git -C "$run/verl" checkout --detach bb7ae42ac4a935d43973ac60b1470db97e08dc49
PYTHONPATH="$run/verl" python verl_smoke.py "$run/capture"
python integration.py "$run/capture/b000001.jsonl"
```

After `compute_grpo_outcome_advantage` and before sharding, provide a complete unpadded batch of **rows**. The tensors may contain right-padded response sequences. Keep `non_tensor_batch["uid"]` from the source generation event. Attach `response_id` (a unique string within the event), `response_length` (integer before padding) and `truncated` (boolean from the generator) to each row and carry them through reordering. Remove sampler duplicates first. The function consumes `batch["token_level_rewards"]`, `batch["response_mask"]` and `batch["advantages"]`.

```python
from integration import Trace
from verl_export import export_verl

trace = Trace(run_directory)  # once per run
path = export_verl(trace, batch, step=global_step, size=rollout_n,
                   normalize=norm_adv_by_std_in_grpo)
```

The [smoke test](verl_smoke.py) uses the actual DataProto and standard outcome estimator. It interleaves two pairs, tests both scaling modes and rejects a missing mask. Five positions survive. Three answers have observable coefficients. The fourth is fully masked, so its original advantage is unavailable and is stored as null. The scalar reward is the sum of token rewards before the response mask, exactly as in the pinned estimator. The replay uses an SD offset of 1e−6, compared with 1e−4 for TRL. A survivor-only singleton is centered on its own score in this what-if calculation. This differs from invoking verl on a new singleton group. This test does not launch a Ray cluster, run the full trainer or cover per-token GAE, dynamic filtering after export or vectorized alternatives.

## What leaves the training process

Both exporters write locally. They perform no network upload. Each JSON line contains only the following fields.

| Fields | Evidence |
| --- | --- |
| `batch`, `source`, `size`, `scale` | Generation counter, supported estimator, configured group width and normalization |
| `group`, `id` | Run-keyed, batch-specific HMAC aliases for a generation event and an answer |
| `reward`, `tokens`, `truncated` | Scalar or TRL null, unpadded length, observed or trainer-defined truncation |
| `mask`, `logged` | Binary mask of that length and recorded advantage, nullable only for fully masked verl rows |

The trace omits prompts, completions and token IDs. Lengths, scores, mask shapes and timing can still identify examples. Keep both files local by default. Never share the `private/` directory or `--lookup` output. Truncation of HMAC to 64 bits keeps labels short. It is for correlation, not authentication. The trainer itself may have independent logging settings. Review them separately.

**Observed** counts use recorded coefficients larger in absolute value than `--atol`, default 1e−6. **Replay** assumes the documented reward reduction and compares recorded values with a binary64 calculation. **Counterfactual** recomputes the baseline and applicable scale over surviving rows. The counterfactual changes the objective and cannot measure a training gain.

## 中文接入

先运行 `python integration.py example-trl.jsonl`，观察每个组的方向、回答得分、截断及保留位置。用 `--id` 或 `--group` 回看整组。首页第一条命令的停止标记示例使用另一批合成输入。

已有 TRL 1.20.0 单进程训练时，在重复采样前为每个样本填入不同的字符串 `group_id`，保留 `remove_unused_columns=False`。按上面的例子把 `CaptureGRPO` 放在训练器继承列表左边，调用 `trace_to` 指向新的本地目录。按生成批次打开 `b000001.jsonl`，用同批次 `private/` 下的对照表查回行号、原组 ID 和回答槽位。日志保留的掩码已经包含截断和工具过滤，诊断不会二次扣除。

verl 仅验证指定提交的 DataProto 与标准结果奖励 GRPO。需要保留原始 uid、回答 ID、未填充长度和真实截断标志。缺少组或最终掩码时不要靠行号或每四条分组来补齐。只有训练汇总曲线时需要重新采集。示例不含真实业务文本，接入自己的数据时仍应在本地保存两份文件。未做分布式训练或人工计时验收。
