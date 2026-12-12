"""Export standard, outcome-only GRPO after advantage computation on the complete batch."""

from pathlib import Path
import hashlib
import math

from integration import VERL, Missing


def check_source():
    import verl

    for rel, digest in [
        ("protocol.py", "281201baa3e7f9e6fdf5a95d04e589b8f8a06dc56f8a0b3d5ee722934ab7a94b"),
        (
            "trainer/ppo/core_algos.py",
            "6152f0bbf5af8550930cc1944dff108f0f26272f2f16d1644bfefff7f9d69d2d",
        ),
    ]:
        if (
            hashlib.sha256((Path(verl.__file__).parent / rel).read_bytes()).hexdigest()
            != digest
        ):
            raise ValueError("expected the documented verl revision bb7ae42")


def export_verl(trace, batch, *, step, size, normalize):
    from verl import DataProto

    check_source()
    if not isinstance(batch, DataProto) or type(normalize) is not bool:
        raise ValueError("supply DataProto and norm_adv_by_std_in_grpo as a bool")
    cols = batch.batch
    meta = batch.non_tensor_batch
    need = {"uid", "response_id", "response_length", "truncated"}
    values = {"token_level_rewards", "response_mask", "advantages"}
    absent = (need - set(meta)) | (values - set(cols.keys() if cols is not None else []))
    if absent:
        raise Missing(absent)
    mask = cols["response_mask"]
    if mask.ndim != 2 or any(cols[k].shape != mask.shape for k in values):
        raise ValueError("expected equally shaped response tensors")
    rows = []
    scores = cols["token_level_rewards"].sum(dim=-1).tolist()
    for i, (bits, adv, rewards) in enumerate(
        zip(
            mask.tolist(),
            cols["advantages"].tolist(),
            cols["token_level_rewards"].tolist(),
            strict=True,
        )
    ):

        def value(key, i=i):
            v = meta[key][i]
            return v.item() if hasattr(v, "item") else v

        length = value("response_length")
        if type(length) is not int or not 0 < length <= len(bits):
            raise ValueError("provide the unpadded response length per row")
        if any(b not in (0, 1) for b in bits) or any(bits[length:]) or any(rewards[length:]):
            raise ValueError("non-binary response mask or active padding")
        if any(
            not math.isfinite(a) or (not b and a != 0) for b, a in zip(bits, adv, strict=True)
        ):
            raise ValueError("expected finite response-masked advantages")
        live = {v for b, v in zip(bits, adv, strict=True) if b}
        if len(live) > 1:
            raise ValueError("per-token advantage varies inside one completion")
        rows.append(
            dict(
                group=value("uid"),
                id=value("response_id"),
                tokens=length,
                truncated=value("truncated"),
                mask=list(map(int, bits[:length])),
                reward=scores[i],
                logged=next(iter(live), None),
            )
        )
    return trace.emit(VERL, size, "group" if normalize else "none", rows, step=step)
