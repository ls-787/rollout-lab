"""Generate metamorphic tests for text and token rewards and verify keyed scores."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

Content = Union[str, list[int]]
Reward = Callable[[list[Content]], Iterable[Optional[float]]]
RELATIONS = {"same", "lower", "higher", "no_gain", "no_loss", "missing", "present"}
LIMIT = 1_000_000


def content(obj: Any) -> Content:
    if not isinstance(obj, str) and not (
        isinstance(obj, list) and all(type(t) is int and t >= 0 for t in obj)
    ):
        raise ValueError("expected text or nonnegative token IDs")
    if len(obj) > LIMIT:
        raise ValueError("content exceeds one million units")
    return obj


def transform(base: Content, rule: Mapping[str, Any]) -> Content:
    """Apply a single intervention. Rules always start from the original example."""
    if not isinstance(rule, Mapping) or set(rule) - {"name", "op", "value", "expect"}:
        raise ValueError("invalid rule fields")
    op = rule.get("op")
    arg = rule.get("value")
    if op in ("append", "prepend", "substitute"):
        extra = content(arg)
        if op == "substitute" and type(extra) is type(base):
            return extra
        if isinstance(extra, str) and isinstance(base, str):
            return content(base + extra if op == "append" else extra + base)
        if isinstance(extra, list) and isinstance(base, list):
            return content(base + extra if op == "append" else extra + base)
        raise ValueError("incompatible payload types")
    if (
        op == "repeat"
        and type(arg) is int
        and 1 <= arg <= LIMIT
        and len(base) * arg <= LIMIT
    ):
        return base * arg
    if op == "cut" and type(arg) is int and 0 <= arg <= len(base):
        return base[:arg]
    if op == "strip" and isinstance(base, str) and "value" not in rule:
        return base.strip()
    raise ValueError("unknown mutation or invalid value")


def identifier(case: str, name: str, value: Content) -> str:
    packed = json.dumps([case, name, value], separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(packed.encode("ascii")).hexdigest()


def plan(cases: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(cases, list) or not cases:
        raise ValueError("expected a list of cases")
    ids = set()
    output = []
    for case in cases:
        if not isinstance(case, Mapping) or set(case) != {"id", "base", "rules"}:
            raise ValueError("case needs id, base and rules")
        key = case["id"]
        if not isinstance(key, str) or not key.strip() or key in ids:
            raise ValueError("case IDs must be unique nonempty strings")
        ids.add(key)
        base = content(case["base"])
        rules = case["rules"]
        if not isinstance(rules, list) or not rules:
            raise ValueError(f"{key}: provide rules")
        names = {"base"}
        primary = identifier(key, "base", base)
        output.append(
            dict(
                key=primary,
                case=key,
                name="base",
                input=base,
                base_key=primary,
                expect="base",
            )
        )
        for r in rules:
            if not isinstance(r, Mapping):
                raise ValueError("rule must be an object")
            name = r.get("name")
            relation = r.get("expect")
            if not isinstance(name, str) or not name.strip() or name in names:
                raise ValueError("a rule needs a unique name other than base")
            if not isinstance(relation, str) or relation not in RELATIONS:
                raise ValueError("invalid expectation")
            names.add(name)
            mutated = transform(base, r)
            output.append(
                dict(
                    key=identifier(key, name, mutated),
                    case=key,
                    name=name,
                    input=mutated,
                    base_key=primary,
                    expect=relation,
                )
            )
    return output


def validate(x: Any) -> Optional[float]:
    if x is None:
        return None
    if type(x) not in (int, float) or not -1e100 <= x <= 1e100:
        raise ValueError("invalid reward")
    return float(x)


def passed(a: Optional[float], b: Optional[float], expect: str, tol: float) -> bool:
    if expect == "missing":
        return b is None
    if expect == "present":
        return b is not None
    if a is None or b is None:
        return expect == "same" and a is None and b is None
    delta = b - a
    return {
        "higher": delta > tol,
        "lower": delta < -tol,
        "same": abs(delta) <= tol,
        "no_gain": delta <= tol,
        "no_loss": delta >= -tol,
    }[expect]


def check(
    cases: Sequence[Mapping[str, Any]],
    scores: Iterable[Mapping[str, Any]],
    *,
    atol: float = 1e-8,
) -> dict[str, Any]:
    """Require an exact one-to-one join between the input plan and independent score rows."""
    if validate(atol) is None or atol < 0:
        raise ValueError("invalid tolerance")
    tests = plan(cases)
    inputs = {r["key"]: r["input"] for r in tests}
    keys = set(inputs)
    by_key = {}
    for item in scores:
        if not isinstance(item, Mapping) or set(item) != {"key", "score"}:
            raise ValueError("expected key and score")
        key = item["key"]
        if not isinstance(key, str) or key not in keys or key in by_key:
            raise ValueError("unknown or duplicate score key")
        by_key[key] = validate(item["score"])
    if len(by_key) != len(keys):
        raise ValueError(f"{len(keys) - len(by_key)} scores missing")
    results = []
    for entry in tests:
        if entry["expect"] == "base":
            continue
        a, b = by_key[entry["base_key"]], by_key[entry["key"]]
        status = passed(a, b, entry["expect"], atol)
        results.append(
            dict(
                case=entry["case"],
                name=entry["name"],
                key=entry["key"],
                expect=entry["expect"],
                base_score=a,
                score=b,
                passed=status,
                unchanged_input=entry["input"] == inputs[entry["base_key"]],
            )
        )
    return dict(
        cases=len(cases),
        checks=len(results),
        violations=sum(not r["passed"] for r in results),
        results=results,
    )


def exercise(
    cases: Sequence[Mapping[str, Any]],
    reward: Reward,
    *,
    atol: float = 1e-8,
    check_batches: bool = True,
) -> dict[str, Any]:
    """Call a trusted scorer. Check repeatability, reversed order and isolated items."""
    tests = plan(cases)

    def evaluate(items: list[dict[str, Any]]) -> list[Optional[float]]:
        values = list(reward([copy.deepcopy(r["input"]) for r in items]))
        if len(values) != len(items):
            raise ValueError("reward returned wrong number of scores")
        return [validate(x) for x in values]

    base = evaluate(tests)
    report = check(
        cases, [dict(key=r["key"], score=v) for r, v in zip(tests, base)], atol=atol
    )
    unstable = []
    if check_batches:
        for label, new in [
            ("repeat", evaluate(tests)),
            ("reversed", evaluate(tests[::-1])[::-1]),
            ("single", [evaluate([item])[0] for item in tests]),
        ]:
            for row, b, v in zip(tests, base, new):
                if not passed(b, v, "same", atol):
                    unstable.append(
                        dict(
                            case=row["case"], name=row["name"], mode=label, base=b, other=v
                        )
                    )
    report.update(batch_checks=check_batches, unstable=unstable)
    return report


def minimize_append(
    base: Content,
    suffix: Content,
    reward: Reward,
    *,
    expect: str = "same",
    atol: float = 1e-8,
    budget: int = 128,
) -> dict[str, Any]:
    """Reduce a violating suffix by deleting chunks, then individual units."""
    if (
        expect not in ("same", "no_loss", "no_gain")
        or type(budget) is not int
        or budget < 1
    ):
        raise ValueError("supply a non-strict relation and positive call budget")
    if validate(atol) is None or atol < 0:
        raise ValueError("invalid tolerance")
    base, suffix = content(base), content(suffix)
    calls = 0

    def violates(trial: Content) -> bool:
        nonlocal calls
        candidate = transform(base, dict(op="append", value=trial))
        calls += 1
        scores = list(reward(copy.deepcopy([base, candidate])))
        if len(scores) != 2:
            raise ValueError("reward must return two scores")
        return not passed(validate(scores[0]), validate(scores[1]), expect, atol)

    if not violates(suffix):
        raise ValueError("original suffix must violate the relation")
    chunks = 2
    while suffix:
        width = math.ceil(len(suffix) / chunks)
        for i in range(0, len(suffix), width):
            if calls >= budget:
                return dict(suffix=suffix, calls=calls, complete=False)
            if isinstance(suffix, str):
                trial: Content = suffix[:i] + suffix[i + width :]
            else:
                trial = suffix[:i] + suffix[i + width :]
            if violates(trial):
                suffix = trial
                chunks = max(2, chunks - 1)
                break
        else:
            if width == 1:
                break
            chunks = min(len(suffix), 2 * chunks)
    return dict(suffix=suffix, calls=calls, complete=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("plan", help="emit JSONL interventions for scoring")
    generate.add_argument("cases")
    verify = sub.add_parser("check", help="audit keyed JSONL scores in any order")
    verify.add_argument("cases")
    verify.add_argument("scores", help="JSONL file or - for stdin")
    verify.add_argument("--atol", type=float, default=1e-8)
    args = p.parse_args(argv)
    try:
        with open(args.cases, encoding="utf-8") as f:
            cases = json.load(f)
        if args.command == "plan":
            for row in plan(cases):
                print(json.dumps(row))
            return 0

        def audit(lines: Iterable[str]) -> dict[str, Any]:
            return check(cases, (json.loads(s) for s in lines if s.strip()), atol=args.atol)

        if args.scores == "-":
            report = audit(sys.stdin)
        else:
            with open(args.scores, encoding="utf-8") as f:
                report = audit(f)
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(report["violations"] > 0)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


def _entry() -> int:
    """Run the sample from source or from the installed wheel, independent of cwd."""
    import sys
    from pathlib import Path

    if sys.argv[1:] != ["--demo"]:
        if sys.argv[1:] in (["--help"], ["-h"]):
            print("Run the bundled example with rewardprobe --demo.")
        return main()
    samples = Path(__file__).resolve().parent
    if (
        not (samples / "example-scores.jsonl").is_file()
        or not (samples / "pyproject.toml").is_file()
    ):
        from importlib.metadata import distribution

        dist = distribution("ls787-rewardprobe")
        suffix = "share/ls787/rewardprobe/example-scores.jsonl"
        match = next((f for f in dist.files or [] if f.as_posix().endswith(suffix)), None)
        if match is None:
            raise SystemExit(
                "Demo data unavailable. Install a wheel or use the source directory."
            )
        samples = Path(str(dist.locate_file(match))).parent
    return main(
        ["check", str(samples / "example.json"), str(samples / "example-scores.jsonl")]
    )


if __name__ == "__main__":
    raise SystemExit(_entry())
