import io
import json
import math
import random
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from ratioglass import main, sweep


def trace(*ratios):
    return [
        dict(id=str(i), old=[-4.0], sampling=[-4 - math.log(r)])
        for i, r in enumerate(ratios)
    ]


class Ratios(unittest.TestCase):
    def test_unweighted(self):
        rep = sweep(trace(1, 1), [1, 2], min_ess=1)
        self.assertEqual(rep["raw"]["ess"], 2)
        self.assertEqual(rep["selected_cap"], 2)

    def test_kish(self):
        s = sweep(trace(1, 2, 3), [8])["raw"]
        self.assertAlmostEqual(s["ess"], 36 / 14)
        self.assertAlmostEqual(s["largest_share"], 0.5)
        self.assertEqual(s["largest_unit"]["id"], "2")

    def test_mask_support(self):
        s = sweep(trace(1, 3, 9), [1, 4], mode="token_mask", min_support=0.8)
        self.assertIsNone(s["selected_cap"])
        self.assertAlmostEqual(s["candidates"][0]["total_variation"], 12 / 13)

    def test_boundaries(self):
        rows = [dict(id="a", old=[0, -math.log(2)], sampling=[-math.log(2), 0])]
        c = sweep(rows, [2], mode="token_mask", floor=0.5)["candidates"][0]
        self.assertEqual(c["support"], 2)
        self.assertEqual(c["affected_tokens"], 0)

    def test_all_removed(self):
        c = sweep(trace(3), [2], mode="sequence_mask", min_support=0, min_ess=0)[
            "candidates"
        ][0]
        self.assertFalse(c["eligible"])
        self.assertIsNone(c["total_variation"])
        self.assertIsNone(c["largest_share"])
        self.assertEqual(c["ess"], 0)

    def test_floor(self):
        low = sweep(trace(0.1, 1), [1], floor=1)["candidates"][0]
        self.assertEqual(low["below"], 1)
        self.assertEqual(low["ess"], 2)

    def test_sequence_product(self):
        rows = [dict(id="x", old=[-1, -1], sampling=[-2, -2])]
        seq = sweep(rows, [3], mode="sequence_mask")
        self.assertAlmostEqual(seq["raw"]["log_total_weight"], 2)
        self.assertEqual(seq["candidates"][0]["affected_tokens"], 2)
        self.assertEqual(
            sweep(rows, [3], mode="token_mask")["candidates"][0]["affected_tokens"], 0
        )

    def test_skipped_rows(self):
        rows = trace(1, 1)
        rows[0].update(mask=[0], old=[None])
        self.assertEqual(sweep(rows, [1])["counts"]["empty_sequences"], 1)

    def test_missing(self):
        rows = trace(1)
        rows[0].update(sampling=[None])
        with self.assertRaises(ValueError):
            sweep(rows, [1])
        self.assertEqual(
            sweep(rows, [1], missing="unit")["counts"]["unit_imputed_tokens"], 1
        )

    def test_extreme(self):
        rep = sweep(
            [
                dict(id="huge", old=[-1] * 2000, sampling=[-10] * 2000),
                dict(id="tiny", old=[-10], sampling=[-1]),
            ],
            [1, 50],
        )
        self.assertEqual(rep["raw"]["log_total_weight"], 18000)
        self.assertEqual(rep["raw"]["ess"], 1)
        json.dumps(rep, allow_nan=False)

    def test_extreme_low(self):
        rep = sweep([dict(id="tiny", old=[-10000], sampling=[-1])], [1])
        self.assertEqual(rep["candidates"][0]["support"], 1)
        self.assertEqual(rep["raw"]["log_total_weight"], -9999)

    def test_bad_input(self):
        for change in (
            {"old": [1]},
            {"mask": [True]},
            {"mask": [0]},
            {"sampling": []},
            {"sampling": [math.nan]},
            {"id": ""},
            {"unknown": 4},
        ):
            with self.assertRaises(ValueError):
                sweep([{**trace(1)[0], **change}], [1])
        with self.assertRaises(ValueError):
            sweep(trace(1) + trace(1), [1])

    def test_bad_controls(self):
        for caps in ([], [0], [float("inf")], [True]):
            with self.assertRaises(ValueError):
                sweep(trace(1), caps)
        for kw in (
            dict(min_support=2),
            dict(min_ess=-1),
            dict(floor=1.01),
            dict(mode="sequence"),
        ):
            with self.assertRaises(ValueError):
                sweep(trace(1), [1], **kw)

    def test_dedup_sort(self):
        self.assertEqual(
            [r["cap"] for r in sweep(trace(2), [3, 1, 3])["candidates"]], [1, 3]
        )

    def test_random_oracle(self):
        rng = random.Random(2)
        for _ in range(80):
            values = [rng.uniform(0.03, 12) for _ in range(30)]
            for mode in ("token_mask", "sequence_truncate"):
                out = sweep(trace(*values), [2, 5], floor=0.5, mode=mode)
                for row in out["candidates"]:
                    cap = row["cap"]
                    kept = [
                        min(cap, max(0.5, v))
                        if mode.endswith("truncate")
                        else (v if 0.5 <= v <= cap else 0)
                        for v in values
                    ]
                    ess = sum(kept) ** 2 / sum(w * w for w in kept) if sum(kept) else 0
                    self.assertAlmostEqual(row["ess"], ess)
                    self.assertEqual(row["support"], sum(v > 0 for v in kept))

    def test_cli_gate(self):
        with (
            patch("sys.stdin", io.StringIO(json.dumps(trace(5)[0]))),
            redirect_stdout(io.StringIO()) as stream,
        ):
            self.assertEqual(
                main(["-", "--mode", "token_mask", "--caps", "2", "--require"]), 1
            )
        self.assertIsNone(json.loads(stream.getvalue())["selected_cap"])
