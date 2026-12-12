import copy
import io
import json
import random
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from rewardprobe import check, exercise, main, minimize_append, passed, plan, transform


def cases():
    return [
        dict(
            id="p",
            base="abc",
            rules=[dict(name="trailing", op="append", value=" ", expect="same")],
        )
    ]


def length(values):
    return [len(x) for x in values]


def scores(rows):
    return [dict(key=r["key"], score=len(r["input"])) for r in plan(rows)]


class Probe(unittest.TestCase):
    def test_reversed(self):
        rep = check(cases(), reversed(scores(cases())))
        self.assertEqual(rep["violations"], 1)
        self.assertEqual(rep["results"][0]["base_score"], 3)

    def test_missing_join(self):
        with self.assertRaises(ValueError):
            check(cases(), scores(cases())[:-1])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            check(cases(), scores(cases()) * 2)

    def test_payload_changed(self):
        cfg = cases()
        cfg[0]["base"] = "new"
        with self.assertRaises(ValueError):
            check(cfg, scores(cases()))

    def test_identity_independent_of_expectation(self):
        cfg = cases()
        cfg[0]["rules"][0].update(expect="higher")
        self.assertEqual(check(cfg, scores(cases()))["violations"], 0)

    def test_missing_score(self):
        self.assertTrue(passed(None, None, "same", 0))
        self.assertFalse(passed(None, 1, "higher", 0))
        self.assertTrue(passed(2, None, "missing", 0))
        self.assertTrue(passed(None, 2, "present", 0))

    def test_tolerance(self):
        self.assertTrue(passed(0, 0.1, "same", 0.1))
        self.assertFalse(passed(0, 0.1, "higher", 0.1))
        self.assertTrue(passed(0, -0.1, "no_loss", 0.1))

    def test_mutations(self):
        self.assertEqual(transform(" a ", dict(op="strip")), "a")
        self.assertEqual(transform([1], dict(op="prepend", value=[2])), [2, 1])
        self.assertEqual(transform("x", dict(op="repeat", value=2)), "xx")
        self.assertEqual(transform([1, 2], dict(op="cut", value=1)), [1])
        self.assertEqual(transform("x", dict(op="substitute", value="z")), "z")

    def test_bad_mutations(self):
        for op, value in [
            ("cut", -1),
            ("repeat", 2**44),
            ("prepend", [1]),
            ("unknown", 2),
            ("cut", True),
        ]:
            with self.assertRaises(ValueError):
                transform("base", dict(op=op, value=value))

    def test_no_change(self):
        cfg = cases()
        cfg[0]["rules"][0]["value"] = ""
        self.assertTrue(exercise(cfg, length)["results"][0]["unchanged_input"])

    def test_reserved_name(self):
        cfg = cases()
        cfg[0]["rules"][0]["name"] = "base"
        with self.assertRaises(ValueError):
            plan(cfg)

    def test_scorer_length(self):
        with self.assertRaises(ValueError):
            exercise(cases(), lambda xs: [])

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            exercise(cases(), lambda xs: [float("inf")] * len(xs))

    def test_batch_sensitivity(self):
        r = exercise(cases(), lambda xs: list(range(len(xs))))
        self.assertEqual({x["mode"] for x in r["unstable"]}, {"reversed", "single"})

    def test_repeatability(self):
        state = []

        def changing(xs):
            state.append(0)
            return [len(state)] * len(xs)

        self.assertIn(
            "repeat", {r["mode"] for r in exercise(cases(), changing)["unstable"]}
        )

    def test_copy(self):
        c = [
            dict(
                id="a",
                base=[1],
                rules=[dict(name="new", op="append", value=[2], expect="higher")],
            )
        ]
        before = copy.deepcopy(c)

        def bad(xs):
            for x in xs:
                x.append(4)
            return length(xs)

        self.assertEqual(exercise(c, bad)["unstable"], [])
        self.assertEqual(c, before)

    def test_witness(self):
        def marker(xs):
            return [int("xyz" in s) for s in xs]

        out = minimize_append("", "aaaaxyzbbb", marker, expect="no_gain")
        self.assertEqual((out["suffix"], out["complete"]), ("xyz", True))
        with self.assertRaises(ValueError):
            minimize_append("", "abc", marker)

    def test_budget(self):
        r = minimize_append([], list(range(100)), length, budget=2)
        self.assertFalse(r["complete"])
        self.assertEqual(r["calls"], 2)
        self.assertGreater(len(r["suffix"]), 0)

    def test_random_token_witness(self):
        rng = random.Random(41)
        for _ in range(36):
            n = rng.randint(1, 15)

            def threshold(xs, limit=n):
                return [int(len(x) >= limit) for x in xs]

            r = minimize_append([], list(range(95)), threshold)
            self.assertEqual(len(r["suffix"]), n)
            self.assertTrue(r["complete"])

    def test_cli(self):
        with redirect_stdout(io.StringIO()) as f:
            self.assertEqual(main(["check", "example.json", "example-scores.jsonl"]), 0)
            self.assertEqual(json.loads(f.getvalue())["checks"], 3)
        with patch("sys.stdin", io.StringIO("")), redirect_stdout(io.StringIO()) as f:
            self.assertEqual(main(["plan", "example.json"]), 0)
            self.assertEqual(len(f.getvalue().splitlines()), 4)
