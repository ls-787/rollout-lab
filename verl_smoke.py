"""Exercise the real DataProto and GRPO estimator locally on interleaved synthetic groups."""

import argparse
import os
from pathlib import Path

os.environ["VERL_USE_EXTERNAL_PLUGINS"] = "none"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from verl import DataProto
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
from integration import Trace, read, diagnose, locate, Missing
from verl_export import export_verl

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("folder", type=Path)
args = p.parse_args()
trace = Trace(args.folder)
mask = torch.tensor([[1, 1, 0], [1, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=torch.long)
rewards = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
index = np.array(["a", "b", "a", "b"], dtype=object)
for step, norm in enumerate([True, False]):
    adv, _ = compute_grpo_outcome_advantage(
        token_level_rewards=rewards,
        response_mask=mask,
        index=index,
        norm_adv_by_std_in_grpo=norm,
    )
    batch = DataProto.from_dict(
        tensors={"response_mask": mask, "token_level_rewards": rewards, "advantages": adv},
        non_tensors={
            "uid": index,
            "response_id": np.array(["a0", "b0", "a1", "b1"], dtype=object),
            "response_length": np.array([2, 3, 2, 1]),
            "truncated": np.array([False, False, True, False]),
        },
    )
    path = export_verl(trace, batch, step=step, size=2, normalize=norm)
    rows = read(path)
    report = diagnose(rows)
    s = report["observed"]
    actual = locate(rows, read(path.parent / "private" / path.name), rows[2]["id"])
    if (
        report["replay"]["disagreements"]
        or report["replay"]["compared"] != 3
        or s["one_sided"] != 1
        or s["active_tokens"] != 5
        or report["counterfactual"]["recentered_active_tokens"] != 3
        or actual["original_id"] != "a1"
    ):
        raise ValueError("outcome estimator does not agree with exported rows")
    print("Verified", report["replay"]["scale"], path)

batch.batch.pop("response_mask")
try:
    export_verl(trace, batch, step=2, size=2, normalize=True)
except Missing as error:
    if "response_mask" not in error.fields:
        raise
else:
    raise RuntimeError("accepted a missing mask")
