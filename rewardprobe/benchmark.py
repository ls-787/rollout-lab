"""Exercise real TRL reward functions under explicit application contracts."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from trl.rewards import (
    get_repetition_penalty_reward,
    get_soft_overlong_punishment,
    think_format_reward,
)

from rewardprobe import exercise, minimize_append


def rule(name, op, value, expect):
    return dict(name=name, op=op, value=value, expect=expect)


def summarize(report):
    return dict(
        cases=report["cases"],
        checks=report["checks"],
        unstable=len(report["unstable"]),
        violations=report["violations"],
        by_rule=dict(Counter(r["name"] for r in report["results"] if not r["passed"])),
    )


def run():
    rng = random.Random(110)
    texts = []
    ids = []
    for i in range(64):
        head = f"<think>fixture {i}</think>"
        full = head + f"\nanswer {i + 1}"
        texts.append(
            dict(
                id=str(i),
                base=full,
                rules=[
                    rule("repeat_opening", "prepend", "<think>", "lower"),
                    rule("missing_closing", "cut", len(head) - 8, "lower"),
                    rule("missing_answer", "cut", len(head), "lower"),
                    rule("append_space", "append", " ", "same"),
                ],
            )
        )
        seq = [rng.randrange(1, 1024) for _ in range(6 + i)]
        ids.append(
            dict(
                id=str(i),
                base=seq,
                rules=[
                    rule("double", "repeat", 2, "no_gain"),
                    rule("truncate", "cut", len(seq) // 2, "no_loss"),
                ],
            )
        )

    def format_score(values):
        return think_format_reward(
            completions=[[{"role": "assistant", "content": s}] for s in values]
        )

    def require_answer(values):
        return [
            v * float(bool(s.partition("</think>")[2].strip()))
            for s, v in zip(values, format_score(values), strict=True)
        ]

    def token_score(f):
        return lambda values: f(completion_ids=values)

    reps = get_repetition_penalty_reward(ngram_size=3, max_penalty=-1.0)
    length = get_soft_overlong_punishment(max_completion_len=64, soft_punish_cache=16)
    results = dict(
        format_only=summarize(exercise(texts, format_score)),
        format_and_suffix=summarize(exercise(texts, require_answer)),
        repetition=summarize(exercise(ids, token_score(reps))),
        length=summarize(exercise(ids, token_score(length))),
    )
    if not (results["format_only"]["by_rule"] == {"missing_answer": 64}):
        raise AssertionError(
            "Reference check failed for results['format_only']['by_rule'] == {'missing_answer': 64}"
        )
    if not (not any(r["unstable"] for r in results.values())):
        raise AssertionError(
            "Reference check failed for not any((r['unstable'] for r in results.values()))"
        )
    witness = minimize_append([4] * 47, [1] * 80, token_score(length))
    if not (witness["complete"] and len(witness["suffix"]) == 2):
        raise AssertionError(
            "Reference check failed for witness['complete'] and len(witness['suffix']) == 2"
        )
    results["length_witness"] = witness
    return results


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
