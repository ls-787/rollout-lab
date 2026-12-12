"""CPU smoke test with a tiny random model, no downloads or API calls."""

import argparse
import copy
from integration import diagnose, read, locate
from trl_export import CaptureGRPO
import os

os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import tempfile
from pathlib import Path
from datasets import Dataset
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from trl import GRPOConfig, GRPOTrainer
from tokenizers import Tokenizer, models, pre_tokenizers
import torch


class ObservedTrainer(CaptureGRPO, GRPOTrainer):
    pass


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("folder", type=Path)
p.add_argument(
    "--native",
    action="store_true",
    help="sample from the random policy instead of supplying controlled completions",
)
p.add_argument("--keep-truncated", action="store_true")
p.add_argument("--scale", choices=["group", "batch", "none"], default="none")
p.add_argument(
    "--weighted",
    action="store_true",
    help="use two sparse weighted sources with the same final scores",
)
args_cli = p.parse_args()
torch.manual_seed(728)
torch.set_num_threads(1)
backend = Tokenizer(
    models.WordLevel(
        vocab={
            "<pad>": 0,
            "<eos>": 1,
            "<unk>": 2,
            "red": 3,
            "blue": 4,
            "green": 5,
            "prompt": 6,
            "second": 7,
        },
        unk_token="<unk>",
    )
)
backend.pre_tokenizer = pre_tokenizers.Whitespace()
tok = PreTrainedTokenizerFast(
    tokenizer_object=backend,
    pad_token="<pad>",
    unk_token="<unk>",
    eos_token="<eos>",
    model_max_length=64,
)
model = GPT2LMHeadModel(
    GPT2Config(
        vocab_size=len(tok),
        n_positions=64,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=0,
    )
)


def rollout(prompts, trainer):
    return {
        "prompt_ids": [tok.encode(p) for p in prompts],
        "completion_ids": [[3, 1], [3, 4, 1], [5, 3, 4, 5], [5, 1], [3, 4, 5, 1], [3, 1]],
        "logprobs": None,
        "env_mask": [[1, 1], [1, 0, 1], [1] * 4, [1, 1], [1, 0, 1, 1], [1, 1]],
    }


def reward(completions, **kwargs):
    return [0.0, 0.0, 1.0, 0.0, 1.0, 0.5]


def partial_a(completions, **kwargs):
    return [0.0, None, 0.25, None, 0.5, 0.0]


def partial_b(completions, **kwargs):
    return [None, 0.0, 1.0, 0.0, None, 1.0]


data = Dataset.from_list(
    [dict(prompt=p, group_id=g) for p, g in [("prompt", "g0"), ("second", "g1")]]
)
with tempfile.TemporaryDirectory() as t:
    args = GRPOConfig(
        output_dir=t,
        per_device_train_batch_size=6,
        max_completion_length=4,
        num_generations=3,
        scale_rewards=args_cli.scale,
        mask_truncated_completions=not args_cli.keep_truncated,
        bf16=False,
        fp16=False,
        use_cpu=True,
        report_to="none",
        save_strategy="no",
        activation_checkpointing=False,
        max_steps=1,
        disable_tqdm=True,
        remove_unused_columns=False,
        loss_type="grpo",
        reward_weights=[2.0, 0.5] if args_cli.weighted else None,
    )
    original = copy.deepcopy(model)

    def build(cls, network):
        return cls(
            model=network,
            args=copy.deepcopy(args),
            reward_funcs=[partial_a, partial_b] if args_cli.weighted else reward,
            train_dataset=data,
            processing_class=tok,
            rollout_func=None if args_cli.native else rollout,
        )

    trainer = build(ObservedTrainer, model)
    trainer.trace_to(args_cli.folder)
    before = model.transformer.wte.weight.detach().clone()
    trainer.train()
    if trainer.state.global_step != 1 or torch.equal(model.transformer.wte.weight, before):
        raise ValueError("expected a parameter update")
    control = build(GRPOTrainer, original)
    control.train()
    for name, value in original.state_dict().items():
        if not torch.equal(value, model.state_dict()[name]):
            raise ValueError("capture changed the model update")
    path = args_cli.folder / "b000001.jsonl"
    rows = read(path)
    report = diagnose(rows)
    if report["replay"]["disagreements"] or report["observed"]["answers"] != 6:
        raise ValueError("trainer and replay differ")
    if not args_cli.native:
        s = report["observed"]
        if s["truncated"] != 1 or s["kept_tokens"] != (15 if args_cli.keep_truncated else 11):
            raise ValueError("mask or truncation count drifted")
        match = locate(rows, read(args_cli.folder / "private" / path.name), rows[2]["id"])
        if match["original_id"] != "slot-2" or match["row"] != 2 or rows[2]["reward"] != 1:
            raise ValueError("failed to recover the source row")
        if not args_cli.keep_truncated and (
            s["one_sided"] != 1
            or s["active_tokens"] != 9
            or report["counterfactual"]["recentered_active_tokens"] != 5
        ):
            raise ValueError("wrong active counts")
    print("Matched one CPU update against the uninstrumented trainer and exported", path)
