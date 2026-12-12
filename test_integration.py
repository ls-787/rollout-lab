"""Exercise real trainer output fixtures without requiring the training packages in CI."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from integration import read, diagnose, locate, Trace, TRL, Missing
from trl_export import groups

ROOT = Path(__file__).resolve().parent


class Captures(unittest.TestCase):
    def setUp(self):
        self.rows = read(ROOT / "example-trl.jsonl")
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", ROOT / "integration.py", *args],
            cwd=self.folder,
            capture_output=True,
            text=True,
        )

    def test_real_trl_fixture(self):
        out = diagnose(self.rows)
        self.assertEqual(
            out["observed"],
            dict(
                groups=2,
                answers=6,
                truncated=1,
                raw_tokens=17,
                kept_tokens=11,
                active_tokens=9,
                one_sided=1,
                fully_masked=0,
                zero=0,
            ),
        )
        self.assertEqual(out["replay"]["disagreements"], 0)
        self.assertEqual(out["counterfactual"]["recentered_active_tokens"], 5)
        self.assertEqual(out["groups"][0]["answers"][2]["kept"], 0)

    def test_verl_with_masked_answer(self):
        rows = read(ROOT / "example-verl.jsonl")
        result = diagnose(rows)
        self.assertEqual(result["observed"]["active_tokens"], 5)
        self.assertEqual(result["replay"]["compared"], 3)
        self.assertEqual(result["replay"]["disagreements"], 0)
        self.assertEqual(result["counterfactual"]["recentered_active_tokens"], 3)
        rows[2]["logged"] = 0
        with self.assertRaises(ValueError):
            diagnose(rows)

    def test_labels_not_positions(self):
        self.assertEqual(
            diagnose(self.rows[::2] + self.rows[1::2])["observed"],
            diagnose(self.rows)["observed"],
        )
        for bad in (self.rows[:-1], self.rows + [self.rows[0]], self.rows[:1]):
            with self.assertRaises(ValueError):
                diagnose(bad)

    def test_no_assumption_when_mask_missing(self):
        del self.rows[0]["mask"]
        with self.assertRaises(Missing) as caught:
            diagnose(self.rows)
        self.assertEqual(caught.exception.fields, ["mask"])

    def test_observed_stays_distinct_from_reconstructed(self):
        self.rows[0]["logged"] = 0
        report = diagnose(self.rows)
        self.assertEqual(report["replay"]["disagreements"], 1)
        self.assertEqual(report["observed"]["active_tokens"], 7)
        self.assertEqual(report["counterfactual"]["recentered_active_tokens"], 5)

    def test_truncation_does_not_override_recorded_mask(self):
        self.rows[2]["mask"] = [1] * 4
        report = diagnose(self.rows)
        self.assertEqual(report["observed"]["active_tokens"], 13)
        self.assertEqual(report["observed"]["one_sided"], 0)

    def test_cli_group_and_answer_filter_after_replay(self):
        f = ROOT / "example-trl.jsonl"
        r = self.cli(f, "--json", "--id", self.rows[2]["id"], "--check")
        self.assertEqual(r.returncode, 1)
        output = json.loads(r.stdout)
        self.assertEqual(output["observed"]["groups"], 2)
        self.assertEqual(len(output["groups"]), 1)
        self.assertEqual(len(output["groups"][0]["answers"]), 3)
        self.assertEqual(self.cli(f, "--group", self.rows[0]["group"]).returncode, 0)
        self.assertEqual(self.cli(f, "--group", "unknown").returncode, 2)
        self.assertEqual(
            self.cli(
                f, "--group", self.rows[-1]["group"], "--id", self.rows[0]["id"]
            ).returncode,
            2,
        )

    def test_aggregate_only_reports_required_keys(self):
        path = self.folder / "aggregate"
        path.write_text('{"reward/mean":0.5,"private":"unshared"}')
        r = self.cli(path)
        self.assertEqual(r.returncode, 2)
        self.assertIn("mask", json.loads(r.stderr)["missing"])
        self.assertNotIn("unshared", r.stderr)

    def test_duplicate_key(self):
        path = self.folder / "duplicate"
        path.write_text('{"mask":[0],"mask":[1]}')
        self.assertEqual(self.cli(path).returncode, 2)
        self.assertIn("duplicate", self.cli(path).stderr)

    def test_malformed_rows_and_mixed_batches(self):
        for changes in [
            dict(mask=[0]),
            dict(mask=[1, 2]),
            dict(size=True),
            dict(batch="b000002"),
            dict(scale="batch"),
            dict(id="raw secret"),
            dict(source="trainer"),
            dict(tokens=3),
            dict(reward=float("inf")),
            dict(unknown=1),
        ]:
            with self.subTest(case=changes), self.assertRaises(ValueError):
                diagnose([dict(self.rows[0], **changes), *self.rows[1:]])

    def test_trl_shape_is_cross_checked(self):
        x = dict(prompt="duplicate", group_id="left")
        y = dict(prompt="duplicate", group_id="right")
        self.assertEqual(groups([x, x, x, y, y, y], 3)[4], ("right", "slot-1"))
        for bad in (
            [x, x, x, x],
            [x, y, x, y],
            [x, x, y],
            [x, dict(x, prompt="other")],
            [x, dict(prompt="duplicate")],
        ):
            with self.assertRaises(ValueError):
                groups(bad, 2)

    def test_per_capture_identifiers_and_private_recovery(self):
        trace = Trace(self.folder / "run")
        with self.assertRaises(FileExistsError):
            Trace(self.folder / "run")
        records = [
            dict(
                r,
                group="private-value",
                id=f"customer-{i}",
                completion="do not include",
                token_ids=[43210],
            )
            for i, r in enumerate(self.rows[:3])
        ]
        a, b = [trace.emit(TRL, 3, "none", records, step=8) for _ in range(2)]
        private = read(a.parent / "private" / a.name)
        rows = read(a)
        for text in (
            "private-value",
            "customer",
            "do not include",
            "43210,",
            "token_ids",
        ):
            self.assertNotIn(text, a.read_text())
        self.assertNotEqual(rows[0]["group"], read(b)[0]["group"])
        self.assertEqual(
            locate(rows, private, rows[1]["id"])["original_id"], "customer-1"
        )
        result = self.cli(
            a,
            "--id",
            rows[1]["id"],
            "--lookup",
            a.parent / "private" / a.name,
            "--json",
        )
        self.assertEqual(json.loads(result.stdout)["private_lookup"]["row"], 1)
        with self.assertRaises(ValueError):
            locate(read(b), private, rows[0]["id"])
        self.assertNotIn("customer", self.cli(a).stdout)


class DocumentedCommands(unittest.TestCase):
    def run_tool(self, tool, args, code):
        script = ROOT / tool / (tool + ".py")
        files = [str(script.parent / p) if p.startswith("example") else p for p in args]
        with tempfile.TemporaryDirectory() as d:
            result = subprocess.run(
                [sys.executable, "-B", script, *files],
                cwd=d,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, code, result.stderr)
            return json.loads(result.stdout)

    def test_late_sender_blocks_only_its_group(self):
        report = self.run_tool(
            "rolloutstitch", ["join", "example.json", "example-late.jsonl"], 1
        )
        self.assertEqual(report["rank_masks"], [[1, 1, 0], [0, 0, 0]])
        self.assertEqual(report["blocked"]["again"][0]["reason"], "conflicting_retry")
        self.assertEqual(report["summary"]["retries"], 1)

    def test_answer_removal(self):
        for name, code in [("format", 1), ("suffix", 0)]:
            report = self.run_tool(
                "rewardprobe",
                ["check", "example-format.json", "example-" + name + ".jsonl"],
                code,
            )
            self.assertEqual(report["violations"], code)

    def test_exported_headlines(self):
        text = (ROOT / "INTEGRATION.md").read_text(encoding="utf-8")
        actual = subprocess.check_output(
            [sys.executable, "-B", ROOT / "integration.py", ROOT / "example-trl.jsonl"],
            text=True,
        )
        self.assertIn("\n".join(actual.splitlines()[:3]), text)
        for doc in ("README.md", "README.zh-CN.md", "INTEGRATION.md"):
            self.assertIn("r583a9e50c929c262", (ROOT / doc).read_text(encoding="utf-8"))
        self.assertIn("r583a9e50c929c262", actual)
        self.assertIn("gbe30f23d6b34c5ba", actual)


if __name__ == "__main__":
    unittest.main()
