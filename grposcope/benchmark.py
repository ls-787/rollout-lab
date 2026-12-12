"""Compare recorded advantages and a masked counterfactual with TRL's group estimator."""

import argparse
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import torch
from trl.trainer.utils import nanstd

from grposcope import audit

REV = "a5355e377d1e1c9bb2eda85ba6f6cbc065206725"
DIGEST = "676585a4ad5e62b304b511fc8e17bf1566f16d5f21b8a078999953b196431521"


def load_steps(folder: Path, fetch: bool):
    import pyarrow.parquet as pq

    if fetch:
        folder.mkdir(parents=True, exist_ok=True)
    files = []
    checksum = hashlib.sha256()
    for i in range(0, 200, 5):
        file = folder / f"completions_{i:05d}.parquet"
        if fetch and not file.exists():
            with tempfile.TemporaryDirectory(dir=folder) as temporary:
                dst = Path(temporary) / "download"
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--max-time",
                        "45",
                        "--retry",
                        "2",
                        f"https://huggingface.co/datasets/kashif/train_rl_agent_completions/resolve/{REV}/{file.name}",
                        "-o",
                        dst,
                    ],
                    check=True,
                )
                dst.replace(file)
        checksum.update(file.read_bytes())
        files.append(file)
    if checksum.hexdigest() != DIGEST:
        raise ValueError("trace content does not match the published sample")
    for i, file in zip(range(0, 200, 5), files, strict=True):
        data = pq.read_table(file).to_pylist()
        assert len(data) == 16 and all(r["step"] == i for r in data)
        for j in range(0, len(data), 4):
            prefixes = [json.loads(r["messages"])[:2] for r in data[j : j + 4]]
            assert all(x == prefixes[0] for x in prefixes)
            assert [msg["role"] for msg in prefixes[0]] == ["system", "user"]
        yield i, data


def reference(rs, scale, keep=None):
    x = torch.tensor(
        [float("nan") if r["reward"] is None else r["reward"] for r in rs],
        dtype=torch.float64,
    ).view(-1, 4)
    if keep is not None:
        x = x.masked_fill(~keep.view(-1, 4), torch.nan)
    delta = x - x.nanmean(dim=1, keepdim=True)
    if scale != "none":
        sd = nanstd(x, dim=1, keepdim=True) if scale == "group" else nanstd(x)
        delta = delta / (sd + 1e-4)
    return torch.nan_to_num(delta).flatten()


def run(steps):
    observed = {
        k: 0
        for k in [
            "rows",
            "groups",
            "two_sided",
            "flat",
            "raw_tokens",
            "active_rows",
            "active_tokens",
            "mismatches",
        ]
    }
    stress = {
        k: 0
        for k in [
            "one_sided",
            "two_sided",
            "fully_filtered",
            "unscorable_rows",
            "active_tokens",
            "retained_tokens",
            "lost_after_recentering",
            "gained_after_recentering",
        ]
    }
    comparisons = 0
    worst = 0.0
    for _i, data in steps:
        raw = [
            dict(
                group=str(j // 4),
                id=str(j),
                reward=r["reward"],
                tokens=r["response_tokens"],
                logged=r["advantage"],
            )
            for j, r in enumerate(data)
        ]
        shadow = [
            dict(
                group=str(j // 4),
                id=str(j),
                reward=None if j == 8 else r["reward"],
                tokens=r["response_tokens"],
                kept=min(40, r["response_tokens"]),
                truncated=r["response_tokens"] > 47,
            )
            for j, r in enumerate(data)
        ]
        for source in (raw, shadow):
            keep = torch.tensor(
                [0 if r.get("truncated") else r.get("kept", r["tokens"]) for r in source],
                dtype=torch.long,
            )
            for scale in ("none", "group", "batch"):
                out = audit(source, size=4, scale=scale)
                rows = [v for g in out["groups"] for v in g["rows"]]
                expected = reference(source, scale)
                alt = reference(source, scale, keep > 0)
                s = out["summary"]
                if s["active_tokens"] != int(keep[expected.abs() > 1e-7].sum()):
                    raise AssertionError("incorrect effective count")
                assert s["retained_tokens"] == int(keep.sum())
                for key, truth in (("advantage", expected), ("recentered", alt)):
                    actual = torch.tensor([r[key] or 0.0 for r in rows], dtype=truth.dtype)
                    worst = max(worst, (actual - truth).abs().max().item())
                    torch.testing.assert_close(actual, truth, atol=1e-7, rtol=0.0)
                    assert torch.equal(actual.abs() > 1e-7, truth.abs() > 1e-7)
                    comparisons += len(actual)
                if scale == "none":
                    agg = observed if source is raw else stress
                    for k in agg:
                        agg[k] += s[k] if k in s else s["statuses"][k]
    return dict(
        trace_sha256=DIGEST,
        observed=observed,
        synthetic_mask=stress,
        coefficient_checks=comparisons,
        max_abs_error=round(worst, 12),
        disagreements_at_1e_7=0,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "folder", type=Path, help="cache directory for the pinned public parquet files"
    )
    p.add_argument("--fetch", action="store_true", help="download missing files with curl")
    args = p.parse_args()
    result = run(load_steps(args.folder, args.fetch))
    if (
        args.verify
        and json.loads(Path(__file__).with_name("results.json").read_text()) != result
    ):
        raise SystemExit("reference results changed")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
