import io
import json
import math
import random
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from klpilot import estimate, main, replay, update


def cfg(*rows):
    return dict(
        initial=0.1,
        horizon=100,
        target=0.2,
        batches=[dict(rows=rows and list(rows), n_steps=10)],
    )


def row(k, *values):
    return dict(
        id=k, policy=[min(0, x) for x in values], reference=[min(0, -x) for x in values]
    )


class Replay(unittest.TestCase):
    def test_signed_and_squared(self):
        self.assertEqual(estimate(-2, "k1"), (-2, False))
        self.assertEqual(estimate(-2, "k2"), (2, False))

    def test_tiny(self):
        self.assertLess(abs(estimate(1e-12)[0] / 5e-25 - 1), 1e-11)
        self.assertEqual(estimate(0), (0, False))

    def test_support(self):
        for x in range(-50, 51):
            self.assertGreaterEqual(estimate(x, "k3")[0], 0)

    def test_extreme(self):
        self.assertEqual(estimate(-1e9), (10, True))
        self.assertEqual(estimate(1e9, "k1", 20), (20, True))
        self.assertEqual(estimate(-1e9, "k1", 20), (-20, True))

    def test_clipped_error(self):
        self.assertAlmostEqual(update(0.1, 10, 0.2, 10, 100), 0.102)
        self.assertAlmostEqual(update(0.1, -2, 0.2, 10, 100), 0.098)
        self.assertAlmostEqual(update(0.1, 0.21, 0.2, 10, 100), 0.1005)

    def test_zero_factor(self):
        with self.assertRaises(ValueError):
            update(0.1, 0, 0.2, 500, 100)

    def test_disagreement(self):
        result = replay(cfg(row("long", *([0] * 20)), row("short", 1)))["batches"][0][
            "estimators"
        ]["k1"]
        self.assertTrue(result["opposite"])
        self.assertEqual(result["token"]["pivotal"][0]["id"], "long")
        self.assertEqual(result["sequence"]["pivotal"][0]["id"], "short")

    def test_skip(self):
        a = row("x", 0, 0)
        a.update(mask=[0, 0], policy=[None, None])
        r = replay(cfg(a, row("b", 0.5)))["batches"][0]
        self.assertEqual((r["skipped"], r["tokens"]), (["x"], 1))

    def test_all_masked(self):
        with self.assertRaises(ValueError):
            replay(cfg(row("empty")))

    def test_invalid_values(self):
        for invalid in ([1], [True], [math.nan], [None]):
            with self.assertRaises(ValueError):
                replay(cfg({**row("a", 1), "policy": invalid}))
        with self.assertRaises(ValueError):
            estimate(0, "k4")

    def test_mask_length(self):
        with self.assertRaises(ValueError):
            replay(cfg({**row("a", 1), "mask": [0, 1]}))
        with self.assertRaises(ValueError):
            replay(cfg({**row("a", 1), "mask": [True]}))

    def test_no_duplicate(self):
        with self.assertRaises(ValueError):
            replay(cfg(row("a", 1), row("a", -1)))

    def test_reuse_between_batches(self):
        data = cfg(row("one", 1))
        data["batches"] *= 2
        out = replay(data)["batches"]
        self.assertAlmostEqual(out[1]["estimators"]["k1"]["token"]["before"], 0.102)

    def test_equal_length(self):
        data = cfg(row("a", 1, 2), row("b", 0, -0.2))
        for result in replay(data)["summary"]["final"].values():
            self.assertEqual(result["token"], result["sequence"])

    def test_naive_omission_oracle(self):
        rng = random.Random(17)
        for _ in range(40):
            rows = [
                row(str(i), *(rng.gauss(0, 0.6) for _ in range(rng.randint(1, 8))))
                for i in range(5)
            ]
            base = replay(cfg(*rows))["batches"][0]["estimators"]
            for i in range(5):
                reduced = replay(cfg(*(rows[:i] + rows[i + 1 :])))["batches"][0][
                    "estimators"
                ]
                for k in base:
                    for metric in ("token", "sequence"):
                        ids = {p["id"] for p in base[k][metric]["pivotal"]}
                        self.assertEqual(
                            str(i) in ids,
                            base[k][metric]["direction"] != reduced[k][metric]["direction"],
                        )

    def test_cli(self):
        data = cfg(row("a", 1), row("b", *([0] * 9)))
        with (
            patch("sys.stdin", io.StringIO(json.dumps(data))),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["-", "--check", "k1"]), 1)
