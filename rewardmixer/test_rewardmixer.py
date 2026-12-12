import io
import json
import random
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from rewardmixer import analyze, main, windows


def data(*pairs):
    rows = [
        dict(group="p", id=str(i), scores=dict(x=a, y=b)) for i, (a, b) in enumerate(pairs)
    ]
    return dict(weights={"x": 1, "y": 1}, vary="x", range=[-2, 4], atol=0, rows=rows)


def first(raw):
    return analyze(raw)["groups"][0]["sum_then_normalize"]


class Mixer(unittest.TestCase):
    def test_interval(self):
        m = first(data((1, 0), (0, 2)))
        self.assertEqual(m["rows"][0]["winning_range"], [2, 4])
        self.assertEqual(m["rows"][1]["winning_range"], [-2, 2])
        self.assertEqual(m["winners"], ["1"])

    def test_single_point_tie(self):
        self.assertEqual(
            windows({"a": (0, 1), "b": (1, 0), "c": (-1, 2)}, 0, 2)["a"], [1, 1]
        )

    def test_tolerance(self):
        self.assertEqual(windows({"a": (1, 0), "b": (0, 1)}, 0, 2, 0.5)["b"], [0, 1.5])

    def test_parallel(self):
        w = windows({"a": (0, 2), "b": (0, 2), "loser": (0, 1)}, -4, 5)
        self.assertIsNone(w["loser"])
        self.assertEqual(w["b"], w["a"])

    def test_missing(self):
        m = first(data((None, None), (0, 0), (1, None)))["rows"]
        self.assertIsNone(m[0]["winning_range"])
        self.assertEqual(m[0]["advantage"], 0)
        self.assertLess(m[1]["advantage"], 0)

    def test_no_winner(self):
        m = first(data((None, None)))
        self.assertEqual(m["winners"], [])

    def test_single_scored(self):
        s = analyze(data((1, None), (None, None)))["summary"]
        self.assertEqual((s["singleton_groups"], s["unscorable"]), (1, 1))

    def test_flat_dimension(self):
        out = analyze(data((1, None), (1, 5), (0, 5)))
        self.assertEqual(out["summary"]["winner_set_changes"], 1)
        self.assertEqual(out["groups"][0]["normalize_then_sum"]["winners"], ["0", "1"])

    def test_contributions(self):
        cfg = data((2, 3), (1, 1), (None, 3))
        cfg["weights"]["y"] = -1
        for mode in ("sum_then_normalize", "normalize_then_sum"):
            for r in analyze(cfg)["groups"][0][mode]["rows"]:
                self.assertAlmostEqual(r["score"], sum(r["contributions"].values()))

    def test_global_scaling(self):
        cfg = data((2, 2), (1, 1))
        cfg["rows"].append(dict(group="z", id="0", scores={"x": 1, "y": 3}))
        group = analyze(cfg)["groups"][0]
        self.assertGreater(
            group["normalize_then_sum"]["rows"][0]["advantage"],
            group["sum_then_normalize"]["rows"][0]["advantage"],
        )

    def test_bad_fields(self):
        for patch_ in (
            {"vary": "z"},
            {"range": [2, 4]},
            {"atol": -1},
            {"weights": {"x": True}},
            {"rows": []},
            {"range": [2]},
            {"weights": {"x": float("nan")}},
        ):
            with self.assertRaises(ValueError):
                analyze({**data((0, 0)), **patch_})

    def test_bad_score(self):
        cfg = data((1, 2))
        for bad in ({"x": 2}, {"x": 1, "y": True}, {"x": float("inf"), "y": 0}):
            cfg["rows"][0]["scores"] = bad
            with self.assertRaises(ValueError):
                analyze(cfg)

    def test_duplicate(self):
        cfg = data((1, 2))
        cfg["rows"] *= 2
        with self.assertRaises(ValueError):
            analyze(cfg)

    def test_random_against_grid(self):
        rng = random.Random(711)
        for _ in range(100):
            lines = {str(i): (rng.randint(-8, 8), rng.randint(-4, 4)) for i in range(7)}
            w = windows(lines, -3, 4)
            for step in range(-48, 65):
                z = step / 16
                scores = {k: m * z + b for k, (m, b) in lines.items()}
                expected = {k for k, v in scores.items() if v == max(scores.values())}
                self.assertEqual(
                    {k for k, v in w.items() if v and v[0] <= z <= v[1]}, expected
                )

    def test_cli(self):
        with (
            patch("sys.stdin", io.StringIO(json.dumps(data((1, 1), (None, None))))),
            redirect_stdout(io.StringIO()) as s,
        ):
            self.assertEqual(main(["-", "--check", "--summary"]), 1)
            self.assertEqual(json.loads(s.getvalue())["unscorable"], 1)


class ChangeTypes(unittest.TestCase):
    def test_tie_and_switch_are_disjoint(self):
        tie = analyze(data((None, 4), (1, 4), (1, 3)))
        self.assertEqual(tie["summary"]["tie_changes"], 1)
        self.assertEqual(tie["summary"]["unique_switches"], 0)
        self.assertEqual(tie["groups"][0]["change_type"], "tie_change")
        switch = analyze(data((0, 5), (1, 2), (0, 2)) | {"weights": {"x": 2, "y": 1}})
        self.assertEqual(switch["summary"]["unique_switches"], 1)
        self.assertEqual(switch["summary"]["tie_changes"], 0)
        self.assertEqual(switch["groups"][0]["change_type"], "unique_switch")
        same = analyze(data((0, 0), (0, 0)))
        self.assertEqual(same["groups"][0]["change_type"], "unchanged")
