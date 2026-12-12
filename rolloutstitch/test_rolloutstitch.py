import io
import json
import random
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rolloutstitch import digest, join, main, manifest, receipt


class Join(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads(Path("example.json").read_text())
        self.tasks = [t for rank in manifest(self.spec) for t in rank]
        self.rs = [
            receipt(t["ticket"], self.spec["rows"][t["index"]]["payload"], dict(reward=i))
            for i, t in enumerate(self.tasks)
        ]

    def test_padding_optional(self):
        rep = join(self.spec, self.rs[:4])
        self.assertEqual(rep["rank_masks"], [[1, 1, 1], [1, 0, 0]])
        self.assertEqual(rep["summary"]["padding_warnings"], 0)

    def test_pad_divergence(self):
        rep = join(self.spec, self.rs)
        self.assertEqual(rep["summary"]["padding_warnings"], 2)
        self.assertFalse(rep["blocked"])

    def test_payload_collision(self):
        a, b = self.tasks[:2]
        self.assertEqual(a["fingerprint"], b["fingerprint"])
        self.assertNotEqual(a["ticket"], b["ticket"])

    def test_source_order(self):
        rng = random.Random(107)
        for _ in range(60):
            rng.shuffle(self.rs)
            rr = join(self.spec, self.rs)
            self.assertEqual([v["scores"]["reward"] for v in rr["rows"]], list(range(4)))

    def test_payload_substitution(self):
        self.rs[2]["observed"] = self.rs[1]["observed"]
        rep = join(self.spec, self.rs)
        self.assertEqual(rep["blocked"]["again"][0]["reason"], "payload_mismatch")
        self.assertEqual(rep["rank_masks"], [[1, 1, 0], [0, 0, 0]])

    def test_missing_primary(self):
        rep = join(self.spec, self.rs[1:])
        self.assertEqual(rep["blocked"]["first"][0]["reason"], "missing")
        self.assertEqual(rep["summary"]["accepted"], 2)

    def test_prior_run(self):
        self.spec["run"] = "different"
        with self.assertRaises(ValueError):
            join(self.spec, self.rs)

    def test_same_retry(self):
        self.assertEqual(join(self.spec, self.rs * 2)["summary"]["retries"], 6)

    def test_conflict(self):
        for rs in (
            self.rs + [{**self.rs[0], "scores": {"reward": 1}}],
            [{**self.rs[0], "scores": {"reward": 1}}] + self.rs,
        ):
            s = join(self.spec, rs)
            self.assertEqual(s["summary"]["accepted"], 2)
            self.assertIn("first", s["blocked"])

    def test_null_score_is_recorded(self):
        self.rs[0]["scores"]["reward"] = None
        self.assertIsNone(join(self.spec, self.rs)["rows"][0]["scores"]["reward"])

    def test_metric_drift(self):
        for invalid in ({"reward": False}, {"reward": float("inf")}, {"other": 1}, {}):
            self.rs[0]["scores"] = invalid
            self.assertEqual(
                join(self.spec, self.rs)["blocked"]["first"][0]["reason"], "bad_scores"
            )

    def test_schema_bound(self):
        self.spec["metrics"].append("length")
        with self.assertRaises(ValueError):
            join(self.spec, self.rs)

    def test_assignments(self):
        for bad in (
            [[0, 1, 2]],
            [[0, 1, 2, 3, True]],
            [[0, 1, 2, 3, 0]],
            [[0, 1, 2, 3, {"pad": 4}]],
        ):
            with self.assertRaises(ValueError):
                manifest({**self.spec, "shards": bad})

    def test_group_slots(self):
        self.spec["rows"][1]["slot"] = 0
        with self.assertRaises(ValueError):
            manifest(self.spec)

    def test_bad_size(self):
        with self.assertRaises(ValueError):
            manifest({**self.spec, "size": 3})

    def test_json_canonical(self):
        self.assertEqual(digest({"x": 1, "y": 2}), digest({"y": 2, "x": 1}))
        with self.assertRaises(ValueError):
            digest([float("nan")])

    def test_plan_has_no_payload(self):
        self.assertNotIn("payload", self.tasks[0])

    def test_cli_missing(self):
        with patch("sys.stdin", io.StringIO("")), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["join", "example.json", "-"]), 1)
            self.assertFalse(json.loads(out.getvalue())["rows"])
