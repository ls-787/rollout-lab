"""Diagnose one sanitized generation batch. See INTEGRATION.md for the two exporters."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent / "grposcope"))
from grposcope import audit, Sample

COLUMNS = frozenset(
    "batch source size scale group id reward tokens truncated mask logged".split()
)
TRL = "trl-1.20.0"
VERL = "verl-bb7ae42"
EPSILON = {TRL: 1e-4, VERL: 1e-6}


class Missing(ValueError):
    """The exporter did not provide enough information to reconstruct the mask."""

    def __init__(self, fields):
        self.fields = sorted(fields)
        super().__init__("missing per-answer fields: " + ", ".join(self.fields))


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def read(path):
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=unique)
            except ValueError:
                raise ValueError(f"invalid JSON or duplicate key on line {n}") from None
            if type(row) is not dict:
                raise ValueError(f"expected an object on line {n}")
            rows.append(row)
    return rows


def diagnose(rows, *, group=None, answer=None, atol=1e-6):
    """Use the trainer's recorded advantage for observed counts and a separate replay for hypotheses."""
    if not rows:
        raise Missing(COLUMNS)
    missing = set()
    for row in rows:
        missing.update(COLUMNS - row.keys())
        missing.update(k for k in COLUMNS - {"reward", "logged"} if row.get(k) is None)
        if row.get("source") == TRL and row.get("logged") is None:
            missing.add("logged")
    if missing:
        raise Missing(missing)
    first = rows[0]
    source = first["source"]
    if type(source) is not str or source not in EPSILON:
        raise ValueError("unsupported source")
    batch = first["batch"]
    if not isinstance(batch, str) or not re.fullmatch(r"b[0-9]{6,}", batch):
        raise ValueError("invalid generation batch")
    if first["scale"] not in ("none", "group", "batch") or (
        source == VERL and first["scale"] == "batch"
    ):
        raise ValueError("unsupported scaling")
    ids = {}
    data = []
    for i, row in enumerate(rows, 1):
        if row.keys() != COLUMNS:
            raise ValueError(f"unexpected per-answer fields on row {i}")
        if (
            any(row[key] != first[key] for key in ["source", "batch", "size", "scale"])
            or type(row["size"]) is not int
        ):
            raise ValueError("mixed batch identifiers, scales, widths or sources")
        for key, prefix in [("group", "g"), ("id", "r")]:
            if not isinstance(row[key], str) or not re.fullmatch(
                prefix + r"[0-9a-f]{16}", row[key]
            ):
                raise ValueError(f"invalid pseudonymous {key} on row {i}")
        if row["id"] in ids:
            raise ValueError("duplicate answer ID")
        item = {
            k: row[k]
            for k in ["group", "id", "reward", "tokens", "mask", "truncated", "logged"]
        }
        parsed = Sample.parse(item)
        if parsed.tokens == 0:
            raise ValueError("missing original completion length")
        if source == VERL and (
            parsed.reward is None or (parsed.logged is None) != (parsed.kept == 0)
        ):
            raise ValueError(
                "verl requires scalar rewards and observed advantages on surviving tokens only"
            )
        ids[parsed.id] = row
        data.append(item)
    replay = audit(
        data,
        size=first["size"],
        scale=first["scale"],
        epsilon=EPSILON[source],
        atol=atol,
        drop_truncated=False,
    )
    results = []
    total = Counter()
    for g in replay["groups"]:
        members = []
        pos = neg = kept = 0
        for a in g["rows"]:
            r = ids[a["id"]]
            actual = r["logged"]
            count = a["retained"]
            kept += count
            if actual is not None and abs(actual) > atol:
                if actual > 0:
                    pos += count
                else:
                    neg += count
            members.append(
                dict(
                    id=r["id"],
                    reward=r["reward"],
                    tokens=r["tokens"],
                    truncated=r["truncated"],
                    mask=r["mask"],
                    kept=count,
                    observed_advantage=actual,
                    replay_advantage=a["advantage"],
                    mismatch=a["log_mismatch"],
                    survivor_advantage=a["recentered"],
                )
            )
        state = (
            "fully_masked"
            if not kept
            else "zero"
            if not (pos or neg)
            else "two_sided"
            if pos and neg
            else "one_sided"
        )
        total[state] += 1
        total["active"] += pos + neg
        if group is not None and group != g["group"]:
            continue
        if answer is not None and all(v["id"] != answer for v in members):
            continue
        results.append(
            dict(
                group=g["group"],
                status=state,
                positive=pos,
                negative=neg,
                replay_center=g["baseline"],
                survivor_center=g["survivor_baseline"],
                answers=members,
            )
        )
    if not results:
        raise ValueError("no group matches the requested IDs")
    s = replay["summary"]
    return dict(
        batch=batch,
        source=source,
        observed=dict(
            groups=s["groups"],
            answers=len(rows),
            truncated=sum(r["truncated"] for r in rows),
            raw_tokens=s["raw_tokens"],
            kept_tokens=s["retained_tokens"],
            active_tokens=total["active"],
            one_sided=total["one_sided"],
            fully_masked=total["fully_masked"],
            zero=total["zero"],
        ),
        replay=dict(
            scale=first["scale"],
            size=first["size"],
            epsilon=EPSILON[source],
            atol=atol,
            disagreements=s["mismatches"],
            compared=s["logged"],
        ),
        counterfactual=dict(recentered_active_tokens=s["recentered_active_tokens"]),
        groups=results,
    )


def encoded(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode(
        "utf8"
    )


def write_once(path, content):
    """Do not expose incomplete files or silently overwrite a previous run."""
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(content)
            out.flush()
            os.fsync(out.fileno())
        os.link(tmp, path)
    finally:
        os.unlink(tmp)


class Trace:
    """Create a new run folder. Never place it under a public checkout."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        (self.folder / "private").mkdir(mode=0o700)
        self.key = secrets.token_bytes(32)
        self.n = 0

    def emit(self, source, size, scale, records, *, step):
        if type(step) is not int or step < 0:
            raise ValueError("nonnegative step required")
        self.n += 1
        batch = f"b{self.n:06d}"

        def tag(prefix, *values):
            return (
                prefix
                + hmac.new(
                    self.key, encoded([prefix, batch, *values]), hashlib.sha256
                ).hexdigest()[:16]
            )

        private = []
        public = []
        for i, r in enumerate(records):
            for field in ("group", "id"):
                if not isinstance(r[field], str) or not r[field].strip():
                    raise ValueError(f"nonempty source {field} required")
            g = tag("g", r["group"])
            rid = tag("r", r["group"], r["id"])
            private.append(
                dict(
                    batch=batch,
                    group=g,
                    id=rid,
                    step=step,
                    row=i,
                    original_group=r["group"],
                    original_id=r["id"],
                )
            )
            public.append(
                dict(
                    batch=batch,
                    source=source,
                    size=size,
                    scale=scale,
                    group=g,
                    id=rid,
                    **{k: r[k] for k in ("tokens", "mask", "truncated", "reward", "logged")},
                )
            )
        diagnose(public)
        path = self.folder / (batch + ".jsonl")

        def lines(rows):
            return b"".join(encoded(r) + b"\n" for r in rows)

        write_once(self.folder / "private" / path.name, lines(private))
        write_once(path, lines(public))
        return path


def locate(rows, mapping, answer):
    """Explicit local opt-in. Do not paste this result into a public report."""

    def keys(items):
        return Counter((r["batch"], r["group"], r["id"]) for r in items)

    if keys(rows) != keys(mapping):
        raise ValueError("lookup belongs to a different capture")
    matches = [r for r in mapping if r["id"] == answer]
    if len(matches) != 1:
        raise ValueError("answer not found")
    return {k: matches[0][k] for k in ["original_group", "original_id", "step", "row"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--group")
    p.add_argument("--id", help="show one response and its siblings")
    p.add_argument(
        "--lookup",
        type=Path,
        help="private sidecar for a local --id lookup, never share this output",
    )
    p.add_argument("--json", action="store_true")
    p.add_argument(
        "--check",
        action="store_true",
        help="exit 1 on one-sided, fully masked, empty-signal batch or replay mismatch",
    )
    p.add_argument("--atol", type=float, default=1e-6)
    args = p.parse_args()
    if args.lookup and not args.id:
        p.error("--lookup requires --id")
    try:
        rows = read(args.path)
        result = diagnose(rows, group=args.group, answer=args.id, atol=args.atol)
        if args.lookup:
            result["private_lookup"] = locate(rows, read(args.lookup), args.id)
    except Missing as exc:
        print(json.dumps(dict(error="incomplete", missing=exc.fields)), file=sys.stderr)
        return 2
    except (ValueError, KeyError, OSError, TypeError, OverflowError) as exc:
        p.error(str(exc))
    s = result["observed"]
    cfg = result["replay"]
    if args.json:
        print(json.dumps(result, allow_nan=False, indent=2))
    else:
        print(
            f"Observed {s['groups']} groups, {s['answers']} answers, {s['truncated']} truncated, "
            f"{s['active_tokens']} active of {s['kept_tokens']} kept tokens"
        )
        print(
            f"Replay {cfg['disagreements']} disagreements in {cfg['compared']} logged coefficients"
        )
        print(
            "Counterfactual survivor-only active tokens",
            result["counterfactual"]["recentered_active_tokens"],
        )
        for g in result["groups"]:
            print(g["group"], g["status"])
            for a in g["answers"]:
                print(
                    f"  {a['id']} reward={a['reward']} truncated={a['truncated']} "
                    f"kept={a['kept']}/{a['tokens']} advantage={a['observed_advantage']}"
                )
        if "private_lookup" in result:
            print("PRIVATE", json.dumps(result["private_lookup"]))
    return int(
        args.check
        and bool(
            s["one_sided"]
            or s["fully_masked"]
            or not s["active_tokens"]
            or cfg["disagreements"]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
