import io
import json
import random
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from endtrace import Policy, audit, main


def request(ids, **row):
    return dict(pad=0, reference=dict(eos=[0, 2]), rows=[dict(id="x", ids=ids, **row)])


class Boundaries(unittest.TestCase):
    def test_actual_stop(self):
        rep = audit(request([1, 0, 0, 0], length=2))
        self.assertEqual(rep["rows"][0]["reference"]["train_ranges"], [[0, 2]])

    def test_padding_only(self):
        self.assertEqual(audit(request([1, 0, 0, 0], length=1))["summary"]["open"], 1)

    def test_ambiguous(self):
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            audit(request([1, 0]))

    def test_corrupt_padding(self):
        with self.assertRaises(ValueError):
            audit(request([1, 0, 2], length=1))

    def test_tool_reset(self):
        p = Policy(dict(stops={"done": [1, 3]}, eos=2))
        r = p.replay([1, 2, 3], [1, 0, 1])
        self.assertEqual(r["reason"], "open")
        self.assertEqual(r["train_ranges"], [[0, 1], [2, 3]])

    def test_first_not_longest_future(self):
        p = Policy(dict(stops={"x": [1, 3, 4], "y": [3]}))
        r = p.replay([1, 3, 4], [1] * 3)
        self.assertEqual(r["stop_labels"], ["y"])
        self.assertEqual(r["trailing_model_tokens"], 1)

    def test_failure_link(self):
        r = Policy(dict(stops={"x": [1, 1, 2]})).replay([1, 1, 1, 2], [1] * 4)
        self.assertEqual(r["stop_start"], 1)

    def test_tie_longest_first(self):
        p = Policy(dict(eos=2, stops={"x": [7, 2], "b": [7, 2]}, include_stop=False))
        r = p.replay([9, 7, 2], [1] * 3)
        self.assertEqual(r["stop_labels"], ["b", "x", "eos/2"])
        self.assertEqual(r["train_ranges"], [[0, 1]])

    def test_eos_at_limit(self):
        r = Policy(dict(limit=2, eos=2)).replay([7, 2], [1, 1])
        self.assertTrue(r["limit_reached"])
        self.assertEqual(r["reason"], "stop")

    def test_limit_authored(self):
        p = Policy(dict(limit=2, eos=2, drop_incomplete=True))
        r = p.replay([7, 2, 9, 4], [1, 0, 1, 1])
        self.assertEqual((r["reason"], r["end"], r["train_tokens"]), ("length", 3, 0))

    def test_empty(self):
        r = audit(request([]))["rows"][0]["reference"]
        self.assertEqual((r["end"], r["train_tokens"]), (0, 0))

    def test_reported(self):
        self.assertEqual(
            audit(request([1, 3], reported="stop"))["summary"]["reported_mismatches"], 1
        )

    def test_compare(self):
        req = request([1, 2, 3])
        req["candidate"] = dict(eos=4)
        s = audit(req)["summary"]
        self.assertEqual((s["gained"], s["lost"], s["trailing_model_tokens"]), (1, 0, 1))

    def test_invalid_policies(self):
        for bad in (
            {},
            {"eos": True},
            {"stops": {"x": []}},
            {"stops": {"eos/2": [2]}},
            {"eos": [-1]},
            {"limit": 0},
            {"limit": 1, "include_stop": "yes"},
        ):
            with self.assertRaises(ValueError):
                Policy(bad)

    def test_invalid_rows(self):
        for req in (
            request([1], length=2),
            request([1], model=[True]),
            request([1], model=[]),
            request([1], reported="bad"),
            request([None]),
        ):
            with self.assertRaises(ValueError):
                audit(req)
        req = request([2])
        req["rows"] *= 2
        with self.assertRaises(ValueError):
            audit(req)

    def test_random_suffix_oracle(self):
        rng = random.Random(11)
        for _ in range(400):
            patterns = {
                str(i): [rng.randrange(5) for _ in range(rng.randint(1, 6))]
                for i in range(12)
            }
            ids = [rng.randrange(5) for _ in range(25)]
            mask = [rng.randrange(2) for _ in ids]
            r = Policy(dict(stops=patterns)).replay(ids, mask)
            for end in range(1, len(ids) + 1):
                hits = [
                    (-len(seq), k)
                    for k, seq in patterns.items()
                    if end >= len(seq)
                    and ids[end - len(seq) : end] == seq
                    and all(mask[end - len(seq) : end])
                ]
                if hits:
                    self.assertEqual(
                        (r["end"], r["stop_labels"]), (end, [k for _, k in sorted(hits)])
                    )
                    break
            else:
                self.assertEqual(r["reason"], "open")

    def test_check(self):
        with (
            patch("sys.stdin", io.StringIO(json.dumps(request([1, 2, 3])))),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["-", "--check"]), 1)
