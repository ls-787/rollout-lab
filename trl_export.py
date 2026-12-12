"""Small opt-in mixin for the pinned, single-process TRL trainer. See INTEGRATION.md."""

from importlib.metadata import version

from integration import Trace, TRL


def groups(inputs, size):
    """Validate explicit event membership against the actual TRL reshape order."""
    if type(size) is not int or size < 2 or not inputs or len(inputs) % size:
        raise ValueError("incomplete generation group")
    seen = set()
    labels = []
    for offset in range(0, len(inputs), size):
        block = inputs[offset : offset + size]
        label = block[0].get("group_id")
        if not isinstance(label, str) or not label.strip() or label in seen:
            raise ValueError(
                "provide a distinct group_id for each source example in the batch"
            )
        if any(
            r.get("group_id") != label
            or "prompt" not in r
            or r["prompt"] != block[0]["prompt"]
            for r in block
        ):
            raise ValueError("group_id or prompt disagrees with TRL generation order")
        seen.add(label)
        labels.extend((label, f"slot-{slot}") for slot in range(size))
    return labels


class CaptureGRPO:
    """Put to the left of GRPOTrainer in the class bases. No changes to TRL files."""

    _trace = None
    _recording = False

    def trace_to(self, folder):
        if version("trl") != "1.20.0":
            raise ValueError("the adapter requires trl==1.20.0")
        if self.accelerator.num_processes != 1:
            raise ValueError("requires a complete generation batch on one process")
        if (
            self.multi_objective_aggregation != "sum_then_normalize"
            or self.args.remove_unused_columns
            or self.use_vllm
            or self.off_policy_mask_threshold is not None
            or self.top_entropy_quantile != 1
            or getattr(self.args, "use_liger_kernel", False)
            or self.environment_factories is not None
            or self.args.loss_type not in {"grpo", "dapo", "bnpo", "dr_grpo"}
        ):
            raise ValueError("unsupported configuration, see INTEGRATION.md")
        self._trace = Trace(folder)

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        import torch

        values = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        if self._recording:
            if self._capture is not None:
                raise ValueError("unexpected repeated reward calculation")
            if torch.isinf(values).any() or not torch.isfinite(self.reward_weights).all():
                raise ValueError("infinite reward or invalid weight")
            total = (values * self.reward_weights.to(values.device).unsqueeze(0)).nansum(dim=1)
            absent = values.isnan().all(dim=1).tolist()
            if not torch.isfinite(total).all():
                raise ValueError("nonfinite weighted reward")
            eos_and_pad = set(self.eos_token_ids) | {self._tokenizer.pad_token_id}
            if any(len(seq) == 0 for seq in completion_ids_list):
                raise ValueError("cannot determine the end of an empty response")
            self._capture = [
                (len(seq), seq[-1] not in eos_and_pad, None if absent[i] else float(v))
                for i, (v, seq) in enumerate(
                    zip(total.tolist(), completion_ids_list, strict=True)
                )
            ]
        return values

    def _generate_and_score_completions(self, inputs):
        if self._trace is None or not self.model.training:
            return super()._generate_and_score_completions(inputs)
        if self._recording:
            raise RuntimeError("concurrent generation on one trainer is unsupported")
        labels = groups(inputs, self.num_generations)
        self._capture = None
        self._recording = True
        try:
            out = super()._generate_and_score_completions(inputs)
            if self._capture is None:
                raise ValueError("missing per-answer reward callback")
            mask = out["completion_mask"]
            if "tool_mask" in out:
                if out["tool_mask"].shape != mask.shape:
                    raise ValueError("tool mask shape mismatch")
                mask = mask * out["tool_mask"]
            if out["advantages"].ndim != 1 or int(mask.sum().item()) != int(
                out["num_items_in_batch"].item()
            ):
                raise ValueError("unexpected advantage shape or mask denominator")
            prompt_ids = out["prompt_ids"].tolist()
            rows = []
            for i, ((g, a), (n, truncated, reward), bits, adv) in enumerate(
                zip(
                    labels,
                    self._capture,
                    mask.tolist(),
                    out["advantages"].tolist(),
                    strict=True,
                )
            ):
                if prompt_ids[i] != prompt_ids[i - i % self.num_generations]:
                    raise ValueError("rendered prompts disagree inside a generation group")
                if len(bits) < n or any(bits[n:]) or any(b not in (0, 1) for b in bits):
                    raise ValueError("invalid or active padding in final mask")
                rows.append(
                    dict(
                        group=g,
                        id=a,
                        tokens=n,
                        truncated=truncated,
                        reward=reward,
                        mask=[int(b) for b in bits[:n]],
                        logged=adv,
                    )
                )
            self._trace.emit(
                TRL,
                self.num_generations,
                self.scale_rewards,
                rows,
                step=int(self.state.global_step),
            )
            return out
        finally:
            self._recording = False
            self._capture = None
