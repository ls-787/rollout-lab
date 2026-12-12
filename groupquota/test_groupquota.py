import io
import itertools
import json
import math
import random
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from groupquota import forecast, main, measure


def quota(counts, **kw):
    return forecast(counts, batch=3, target=4, rounds=10, **kw)


class Forecast(unittest.TestCase):
    def test_measure(self):
        self.assertEqual(measure([[[1, 2], [0, 0]], [[1, 1], [-1, 0]]]), ([1, 1], 2, 2))

    def test_always_succeed(self):
        out = quota([3, 3])
        self.assertEqual(out["cdf"]["independent"], [0] + [1] * 9)
        self.assertEqual(out["models"]["round_resample"]["expected_groups_capped"], 6)
        self.assertLess(out["cdf"]["shared_rate"][1], 1)

    def test_all_flat(self):
        out = quota([0, 0])
        self.assertIsNone(out["all_models_round"])
        self.assertEqual(out["models"]["independent"]["expected_rounds_capped"], 10)
        self.assertGreater(out["cdf"]["shared_rate"][-1], 0)

    def test_impossible_by_cap(self):
        out = forecast([1], batch=1, target=5, rounds=4)
        self.assertTrue(all(v == [0] * 4 for v in out["cdf"].values()))

    def test_one_draw_posterior(self):
        out = forecast([2], batch=2, target=1, rounds=1)
        self.assertAlmostEqual(out["cdf"]["shared_rate"][0], 0.9)

    def test_binomial(self):
        out = quota([0, 1, 3])
        p = 4 / 9
        for r, actual in enumerate(out["cdf"]["independent"], 1):
            n = 3 * r
            ref = sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(4, n + 1))
            self.assertAlmostEqual(actual, ref, places=12)

    def test_blocks_against_enumeration(self):
        hist = [0, 0, 1, 3]
        out = quota(hist)
        for r in range(1, 6):
            prob = sum(sum(v) >= 4 for v in itertools.product(hist, repeat=r)) / 4**r
            self.assertAlmostEqual(out["cdf"]["round_resample"][r - 1], prob)

    def test_first_threshold(self):
        out = forecast([1, 0], batch=1, target=1, rounds=6, confidence=0.75)
        self.assertEqual(out["models"]["independent"]["first_round"], 2)
        self.assertEqual(out["models"]["shared_rate"]["first_round"], 3)

    def test_no_zero_underflow_lock(self):
        out = forecast([0, 10], batch=10, target=1500, rounds=340)
        self.assertGreater(out["cdf"]["independent"][-1], 0.99)

    def test_mixed_lengths(self):
        for bad in (
            [],
            [[]],
            [[[0, 1], [1]]],
            [[[0, 1]], [[2, 3], [2, 3]]],
            [[[1, None]]],
            [[[True, 1]]],
        ):
            with self.assertRaises(ValueError):
                measure(bad)

    def test_bad_counts(self):
        for invalid in ([], [4], [-1], [True], [1.5]):
            with self.assertRaises(ValueError):
                quota(invalid)

    def test_bad_parameters(self):
        for invalid in (
            dict(confidence=1),
            dict(confidence=math.nan),
            dict(prior=(1, -1)),
            dict(prior=(1,)),
        ):
            with self.assertRaises(ValueError):
                quota([0, 2], **invalid)

    def test_horizon_guard(self):
        with self.assertRaises(ValueError):
            forecast([1], batch=100, target=5, rounds=1_000_000)

    def test_stochastic_dominance(self):
        rng = random.Random(331)
        for _ in range(80):
            hist = [rng.randint(0, 4) for _ in range(8)]
            a, b = [forecast(hist, batch=4, target=t, rounds=15) for t in (4, 6)]
            for k, x in a["cdf"].items():
                self.assertEqual(x, sorted(x))
                self.assertTrue(all(0 <= v <= 1 for v in x))
                for v, u in zip(x, b["cdf"][k]):
                    self.assertGreaterEqual(v + 1e-11, u)

    def test_cli(self):
        obj = dict(history=[[[0, 0]]], target=1, rounds=3)
        with (
            patch("sys.stdin", io.StringIO(json.dumps(obj))),
            redirect_stdout(io.StringIO()) as stream,
        ):
            self.assertEqual(main(["-", "--summary", "--require"]), 1)
            self.assertNotIn("cdf", json.loads(stream.getvalue()))
