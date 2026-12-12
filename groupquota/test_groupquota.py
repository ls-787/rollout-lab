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


class RollingForecast(unittest.TestCase):
    def test_no_future_leak_and_cutoff(self):
        from groupquota import backtest

        settings = dict(window=4, batch=3, target=1, rounds=3, confidence=0.75)
        a = backtest([3] * 4 + [0] * 4, **settings)
        b = backtest([3] * 4 + [3] * 4, **settings)
        self.assertEqual(a["windows"], 2)
        self.assertEqual(a["forecasts"][0]["origin"], 4)
        self.assertEqual(a["forecasts"][0]["budget"], b["forecasts"][0]["budget"])
        self.assertFalse(a["forecasts"][0]["hit"])
        self.assertTrue(b["forecasts"][0]["hit"])

    def test_unsupported_forecasts(self):
        from groupquota import backtest

        r = backtest([0] * 6, batch=2, window=3, target=3, rounds=2)
        self.assertEqual(r["without_budget"], 2)
        self.assertIsNone(r["coverage"])
        self.assertEqual(r["at_cap_hits"], 0)

    def test_invalid_window_tail(self):
        from groupquota import backtest

        for values, window in [([1] * 4, 3), ([1] * 8, False), ([0] * 7 + [10], 2)]:
            with self.assertRaises(ValueError):
                backtest(values, window=window, batch=3, rounds=2, target=1)

    def test_independent_budget_check(self):
        from groupquota import backtest

        rng = random.Random(1009)
        trace = [rng.randint(0, 3) for _ in range(80)]
        r = backtest(trace, batch=3, window=18, target=7, rounds=8, confidence=0.95)
        hits = eligible = 0
        for i in range(18, 73):
            first = forecast(trace[i - 18 : i], batch=3, target=7, rounds=8)[
                "all_models_round"
            ]
            if first is not None:
                eligible += 1
                hits += sum(trace[i : i + first]) >= 7
        self.assertEqual(r["issued"], eligible)
        self.assertEqual(r["hits"], hits)

    def test_cli(self):
        data = dict(history=[[[0, 1]]] * 6, target=1, rounds=2, confidence=0.7)
        with (
            patch("sys.stdin", io.StringIO(json.dumps(data))),
            redirect_stdout(io.StringIO()) as out,
        ):
            self.assertEqual(main(["-", "--backtest", "3", "--summary"]), 0)
        r = json.loads(out.getvalue())
        self.assertNotIn("forecasts", r)
        self.assertEqual(r["coverage"], 1.0)
