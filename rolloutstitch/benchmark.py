"""Create rank assignments through Accelerate, perturb the scoring order, verify source identity."""

import argparse
import json
import random
from pathlib import Path

from accelerate.data_loader import BatchSamplerShard
from torch.utils.data import BatchSampler, SequentialSampler

from rolloutstitch import join, manifest, receipt


def shards(n, world, split, even):
    sampler = BatchSampler(SequentialSampler(range(n)), batch_size=12, drop_last=False)
    ranked = [
        list(
            BatchSamplerShard(
                sampler,
                num_processes=world,
                process_index=i,
                split_batches=split,
                even_batches=even,
            )
        )
        for i in range(world)
    ]
    # Sequential sampling gives an independent ground truth in global batch order.
    by_rank = [[] for _ in ranked]
    offset = 0
    for batch in range(max(len(r) for r in ranked)):
        for rank, rows in enumerate(ranked):
            if batch >= len(rows):
                continue
            for idx in rows[batch]:
                if not (idx == offset % n):
                    raise AssertionError("Reference check failed for idx == offset % n")
                by_rank[rank].append(idx if offset < n else {"pad": idx})
                offset += 1
    if not (offset >= n):
        raise AssertionError("Reference check failed for offset >= n")
    return by_rank


def run():
    rng = random.Random(12)
    settings = total = padding = misplaced = aligned = quarantined = retries = 0
    for n in (8, 20, 48, 68, 100, 164):
        rows = [
            dict(group=str(j // 4), slot=j % 4, payload=[j // 4, j % 3]) for j in range(n)
        ]
        for world in (2, 3, 4):
            for split in (False, True):
                for even in (False, True):
                    ranks = shards(n, world, split, even)
                    spec = dict(
                        run=f"trial-{settings}",
                        size=4,
                        rows=rows,
                        metrics=["sentinel"],
                        shards=ranks,
                    )
                    plan = [t for rank in manifest(spec) for t in rank]
                    replies = [
                        receipt(
                            t["ticket"],
                            rows[t["index"]]["payload"],
                            {"sentinel": t["index"]},
                        )
                        for t in plan
                    ]
                    rng.shuffle(replies)
                    misplaced += sum(
                        i != r["scores"]["sentinel"] for i, r in enumerate(replies[:n])
                    )
                    clean = join(spec, replies + [replies[0]])
                    found = [r["scores"]["sentinel"] for r in clean["rows"]]
                    if not (found == list(range(n))):
                        raise AssertionError(
                            "Reference check failed for found == list(range(n))"
                        )
                    if not (sum(map(sum, clean["rank_masks"])) == n):
                        raise AssertionError(
                            "Reference check failed for sum(map(sum, clean['rank_masks'])) == n"
                        )
                    retries += clean["summary"]["retries"]
                    aligned += len(found)
                    total += n
                    padding += len(replies) - n
                    # Missing member in group zero and a conflicting response from group one.
                    receipts = [r for r in replies if r["scores"]["sentinel"] != 0]
                    fault = next(t for t in plan if t["index"] == 4 and not t["padding"])
                    receipts.append(
                        receipt(fault["ticket"], rows[4]["payload"], {"sentinel": -1})
                    )
                    bad = join(spec, receipts)
                    if not (set(bad["blocked"]) == {"0", "1"}):
                        raise AssertionError(
                            "Reference check failed for set(bad['blocked']) == {'0', '1'}"
                        )
                    if not ([r["index"] for r in bad["rows"]] == list(range(8, n))):
                        raise AssertionError(
                            "Reference check failed for [r['index'] for r in bad['rows']] == list(range(8, n))"
                        )
                    quarantined += len(bad["blocked"])
                    settings += 1
    return dict(
        layouts=settings,
        primary_rows=total,
        sampler_padding=padding,
        arrival_order_misplaced=misplaced,
        realigned=aligned,
        identical_retries=retries,
        isolated_faulty_groups=quarantined,
        seed=12,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    result = run()
    if (
        args.verify
        and json.loads(Path(__file__).with_name("results.json").read_text()) != result
    ):
        raise SystemExit("reference results changed")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
