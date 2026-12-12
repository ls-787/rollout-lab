import io
import json
import random
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from grposcope import audit, main, read


def group(*values):
    return [
        dict(group="g", id=str(i), reward=v, tokens=i + 2) for i, v in enumerate(values)
    ]


class Signal(unittest.TestCase):
    def test_none(self):
        res = audit(group(1, 0, 0, 0), size=4, scale="none")
        self.assertEqual(
            [r["advantage"] for r in res["groups"][0]["rows"]], [0.75, -0.25, -0.25, -0.25]
        )

    def test_sample_sd(self):
        res = audit(group(-1, 0, 1), size=3)
        self.assertAlmostEqual(res["groups"][0]["rows"][0]["advantage"], -1 / 1.0001)
        self.assertEqual(res["summary"]["active_tokens"], 6)

    def test_plausible_but_wrong_log(self):
        rows = group(1, 0)
        rows[1].update(logged=-0.5)
        self.assertEqual(audit(rows, size=2)["summary"]["mismatches"], 1)
        self.assertEqual(audit(rows, size=2, scale="none")["summary"]["mismatches"], 0)

    def test_only_unscored(self):
        s = audit(group(None, None), size=2)
        self.assertEqual(s["summary"]["statuses"]["unscorable"], 1)
        self.assertIsNone(s["groups"][0]["baseline"])

    def test_unscored_not_zero(self):
        s = audit(group(None, 1), size=2)["summary"]
        self.assertEqual(s["statuses"]["singleton"], 1)
        self.assertEqual(s["unscorable_tokens"], 2)
        self.assertEqual(s["active_tokens"], 0)

    def test_flat(self):
        self.assertEqual(audit(group(-2, -2), size=2)["summary"]["statuses"]["flat"], 1)

    def test_threshold(self):
        self.assertEqual(
            audit(group(1, 1 + 1e-10), size=2, scale="none")["summary"]["statuses"][
                "below_threshold"
            ],
            1,
        )

    def test_both_exclusions(self):
        rows = group(1, 0)
        rows[0].update(mask=[1, 0], truncated=True)
        rows[1].update(kept=2)
        s = audit(rows, size=2, denominator=4)["summary"]
        self.assertEqual(
            (s["mask_excluded"], s["truncation_excluded"], s["denominator_difference"]),
            (2, 1, 2),
        )
        self.assertEqual(s["statuses"]["one_sided"], 1)
        self.assertEqual(s["lost_after_recentering"], 2)
        self.assertEqual(
            audit(rows, size=2, drop_truncated=False)["summary"]["active_tokens"], 3
        )

    def test_fully_filtered(self):
        rows = group(0, 1)
        for r in rows:
            r.update(kept=0)
        s = audit(rows, size=2)["summary"]
        self.assertIsNone(s["active_fraction"])
        self.assertEqual(s["statuses"]["fully_filtered"], 1)

    def test_flip(self):
        rows = group(0, 3, 10)
        rows[2].update(kept=0)
        s = audit(rows, size=3)["summary"]
        self.assertEqual(s["sign_flip_tokens"], 3)

    def test_new_signal(self):
        rows = group(-1, 0, 1)
        rows[0].update(kept=0)
        self.assertEqual(audit(rows, size=3)["summary"]["gained_after_recentering"], 3)

    def test_batch_scale(self):
        rows = group(0, 1) + [{**r, "group": "b"} for r in group(1, 2)]
        a = audit(rows, size=2, scale="batch")["groups"][0]["rows"][0]["advantage"]
        self.assertAlmostEqual(a, -0.5 / ((2 / 3) ** 0.5 + 1e-4))

    def test_duplicate(self):
        rows = group(0, 1)
        with self.assertRaises(ValueError):
            audit(rows + rows, size=4)

    def test_bad_sizes(self):
        for rows in ([], group(0), group(0, 1, 2)):
            with self.assertRaises(ValueError):
                audit(rows, size=2)

    def test_bad_fields(self):
        for extra in (
            {"tokens": True},
            {"mask": [0, 2]},
            {"mask": [1]},
            {"mask": [1, 0], "kept": 1},
            {"kept": 3},
            {"logged": float("nan")},
            {"reward": False},
            {"extra": 2},
            {"truncated": 1},
        ):
            rows = group(1, 0)
            rows[0].update(extra)
            with self.assertRaises(ValueError):
                audit(rows, size=2)

    def test_invalid_json(self):
        with self.assertRaisesRegex(ValueError, "line 2"):
            list(read(["", "bad"]))

    def test_batch_conservation(self):
        rng = random.Random(319)
        for _ in range(150):
            rows = group(*(rng.choice([None, 0, 1, 2]) for _ in range(8)))
            for r in rows:
                r.update(
                    kept=rng.randrange(r["tokens"] + 1), truncated=rng.choice([False, True])
                )
            rep = audit(rows, size=8)
            s = rep["summary"]
            self.assertEqual(
                s["raw_tokens"],
                s["mask_excluded"] + s["truncation_excluded"] + s["retained_tokens"],
            )
            self.assertEqual(
                s["active_tokens"]
                + s["gained_after_recentering"]
                - s["lost_after_recentering"],
                s["recentered_active_tokens"],
            )
            self.assertAlmostEqual(
                sum(r["advantage"] for r in rep["groups"][0]["rows"]), 0, places=9
            )
            self.assertAlmostEqual(
                sum(r["recentered"] or 0 for r in rep["groups"][0]["rows"]), 0, places=9
            )

    def test_cli_check(self):
        for vals, expected in [((1, 1), 1), ((1, 0), 0)]:
            stream = io.StringIO("\n".join(map(json.dumps, group(*vals))))
            with redirect_stdout(io.StringIO()) as out, patch("sys.stdin", stream):
                self.assertEqual(
                    main(["-", "--size", "2", "--check", "--summary"]), expected
                )
                self.assertEqual(json.loads(out.getvalue())["rows"], 2)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            main(["-", "--size", "x"])
        self.assertEqual(ctx.exception.code, 2)


class EpsilonRegression(unittest.TestCase):
    def test_verl_scale_offset(self):
        rows = group(0, 0.00001)
        r = audit(rows, size=2, epsilon=1e-6)
        self.assertAlmostEqual(
            r["groups"][0]["rows"][1]["advantage"], 0.000005 / (2**0.5 * 0.000005 + 1e-6)
        )
        for x in (0, -1, True, float("inf")):
            with self.assertRaises(ValueError):
                audit(rows, size=2, epsilon=x)
