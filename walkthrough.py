"""What happens to the reward signal if a stop marker disappears?"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for slug in ("rolloutstitch", "endtrace", "grposcope"):
    sys.path.insert(0, str(ROOT / slug))

from endtrace import audit as boundaries
from grposcope import audit as coefficients
from rolloutstitch import join, manifest, receipt


def scenario():
    rows = [
        dict(id="a0", ids=[7, 2, 0, 0], length=2),
        dict(id="a1", ids=[7, 8, 9, 0], length=3),
        dict(id="b0", ids=[5, 0, 2, 0], length=3, model=[1, 0, 1]),
        dict(id="b1", ids=[7, 3, 6, 4], length=4),
    ]
    source = [dict(group=r["id"][0], slot=i % 2, payload=r) for i, r in enumerate(rows)]
    spec = dict(
        run="synthetic-r1",
        size=2,
        rows=source,
        metrics=["reward"],
        shards=[[0, 2, {"pad": 0}], [1, 3, {"pad": 1}]],
    )
    results = []
    for rank in manifest(spec):
        for task in rank:
            if task["padding"]:
                continue
            payload = rows[task["index"]]
            success = payload["id"] == "a1"
            results.append(receipt(task["ticket"], payload, {"reward": int(success)}))
    restored = join(spec, reversed(results))
    assert not restored["blocked"]
    assert restored["rank_masks"] == [[1, 1, 0], [1, 1, 0]]
    common = dict(eos=[0, 2], limit=4, drop_incomplete=True)
    replay = boundaries(
        dict(
            pad=0,
            rows=rows,
            reference=dict(common, stops={"handoff": [8, 9]}),
            candidate=common,
        )
    )
    output = {}
    for policy in ("reference", "candidate"):
        batch = []
        for score in restored["rows"]:
            item = replay["rows"][score["index"]]
            decision = item[policy]
            batch.append(
                dict(
                    group=score["group"],
                    id=item["id"],
                    reward=score["scores"]["reward"],
                    tokens=rows[score["index"]]["length"],
                    kept=decision["train_tokens"],
                )
            )
        report = coefficients(batch, size=2, scale="none")
        stats = report["summary"]
        output[policy] = dict(
            retained=stats["retained_tokens"],
            active=stats["active_tokens"],
            one_sided=stats["statuses"]["one_sided"],
            recentered=stats["recentered_active_tokens"],
        )
    if output != {
        "reference": dict(retained=7, active=5, one_sided=0, recentered=5),
        "candidate": dict(retained=4, active=2, one_sided=1, recentered=0),
    }:
        raise RuntimeError("unexpected replay")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    output = scenario()
    if args.json:
        print(json.dumps(output, indent=2))
        return
    a, b = output["reference"], output["candidate"]
    print("With handoff marker -> without handoff marker")
    for label, key in [
        ("Kept tokens", "retained"),
        ("Nonzero advantage, original group mean", "active"),
        ("Nonzero advantage, survivor mean", "recentered"),
    ]:
        print(f"{label:<39} {a[key]} -> {b[key]}")


if __name__ == "__main__":
    main()
