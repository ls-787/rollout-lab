import io
import json
import random
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from policyclock import compare, main, replay


def item(name, sent, ready):
    return dict(id=name, sent=sent, ready=ready, tokens=ready - sent + 1)


def run(*rows, **kw):
    return replay(rows, batch=1, train_ticks=2, **kw)


class Replay(unittest.TestCase):
    def test_arrival_ties(self):
        rows = [item("z", 1, 2), item("a", 1, 2)]
        self.assertEqual(run(*rows)["batches"][0]["ids"], ["a"])

    def test_dispatch_at_commit(self):
        out = run(item("1", 0, 0), item("2", 2, 2), threshold=1)
        self.assertEqual(out["decisions"][1]["dispatch_step"], 1)
        self.assertEqual(out["summary"]["trained"], 2)

    def test_arrival_at_commit(self):
        out = run(item("1", 0, 0), item("2", 1, 2), threshold=1)
        self.assertEqual(out["decisions"][1]["ready_step"], 1)
        self.assertEqual(out["summary"]["dropped"], 1)

    def test_threshold_inclusive(self):
        rows = [item("a", 0, 0), item("b", 0, 1), item("c", 0, 2)]
        s = run(*rows, threshold=2)["summary"]
        self.assertEqual((s["trained"], s["dropped"], s["max_age"]), (2, 1, 1))

    def test_eviction_order_differs_from_ready(self):
        rows = [
            item("a", 0, 0),
            item("b", 1, 2),
            item("c", 3, 4),
            item("d", 0, 6),
            item("e", 6, 6),
        ]
        out = run(*rows, threshold=2)
        self.assertEqual(
            [r["id"] for r in out["decisions"] if r["status"] == "dropped"], ["d"]
        )

    def test_wait_only_inflight(self):
        rows = [item("a", 0, 0), item("b", 0, 1), item("c", 0, 8)]
        out = run(*rows, strategy="wait", threshold=2)
        self.assertEqual(out["batches"][1]["start"], 8)
        self.assertEqual(out["summary"]["wait_ticks"], 6)
        self.assertEqual(out["summary"]["max_age"], 2)

    def test_wait_not_idle(self):
        out = run(item("a", 0, 0), item("c", 0, 8), strategy="wait", threshold=2)
        self.assertEqual(out["summary"]["wait_ticks"], 0)

    def test_sync_changes_policy_age(self):
        rows = [item("a", 0, 0), item("b", 2, 2), item("c", 4, 4)]
        out = run(*rows, sync_every=3, threshold=1)
        self.assertEqual(out["summary"]["lag_sums"]["sync_lag"], 3)
        self.assertEqual(
            run(*rows, sync_every=3, threshold=1, clock="published")["summary"]["dropped"],
            2,
        )

    def test_tail(self):
        s = replay([item("a", 0, 3)], batch=2, train_ticks=5)["summary"]
        self.assertEqual(
            (s["tail"], s["steps"], s["tail_tokens"], s["p95_age"]), (1, 0, 4, None)
        )

    def test_no_tick_loop(self):
        out = run(item("a", 0, 10**14))
        self.assertEqual(out["summary"]["elapsed"], 10**14 + 2)

    def test_input_order_independent(self):
        rows = [item("a", 0, 2), item("b", 1, 1), item("c", 1, 2)]
        self.assertEqual(run(*rows), run(*reversed(rows)))

    def test_validity(self):
        for row in (item("a", 3, 2), item("a", -1, 2), item("a", True, 3), item("", 1, 1)):
            with self.assertRaises(ValueError):
                run(row)
        with self.assertRaises(ValueError):
            run(item("a", 0, 0), item("a", 0, 0))
        with self.assertRaises(ValueError):
            run()

    def test_invalid_settings(self):
        for params in (
            {"strategy": "wait", "threshold": 1},
            {"threshold": 0},
            {"strategy": "latest"},
            {"sync_every": False},
            {"clock": "gpu"},
        ):
            with self.assertRaises(ValueError):
                run(item("a", 1, 2), **params)

    def test_counterfactual(self):
        r = compare(
            dict(
                groups=[item("a", 0, 1), item("b", 0, 1)],
                batch=1,
                train_ticks=4,
                policies={"baseline": {"threshold": 1}, "other": {}},
            )
        )
        self.assertEqual(r["other"]["added"], ["b"])

    def test_conservation(self):
        rng = random.Random(33)
        for _ in range(100):
            rows = [item(str(i), rng.randrange(6), rng.randrange(6, 54)) for i in range(40)]
            out = replay(
                rows,
                batch=rng.randint(1, 8),
                train_ticks=4,
                strategy=rng.choice(["drop", "wait"]),
                threshold=3,
                sync_every=2,
            )
            s = out["summary"]
            self.assertEqual(s["trained"] + s["dropped"] + s["tail"], len(rows))
            self.assertEqual(
                s["trained_tokens"] + s["dropped_tokens"] + s["tail_tokens"],
                sum(r["tokens"] for r in rows),
            )
            self.assertLessEqual(s["busy_ticks"] + s["wait_ticks"], s["elapsed"])
            for d in out["decisions"]:
                self.assertEqual(
                    d["sync_lag"] + d["generation_lag"] + d["queue_lag"], d["age"]
                )

    def test_cli(self):
        req = dict(
            groups=[item("a", 0, 1), item("b", 0, 1)],
            batch=1,
            train_ticks=2,
            policies={"baseline": {}},
        )
        with (
            patch("sys.stdin", io.StringIO(json.dumps(req))),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["-", "--summary", "--max-age", "0"]), 1)


class Backpressure(unittest.TestCase):
    def test_gap_preserved(self):
        rows = [item("a", 0, 10), item("b", 1, 2), item("c", 2, 4)]
        r = run(*rows, capacity=1)
        self.assertEqual([x["start"] for x in r["batches"]], [10, 12, 14])
        self.assertEqual([x["dispatch_tick"] for x in r["decisions"]], [0, 10, 12])
        self.assertEqual(r["summary"]["producer_delay_ticks"], 19)

    def test_capacity_and_zero_duration(self):
        data = [item(str(i), 0, 0) for i in range(7)]
        r = replay(data, batch=2, train_ticks=3, capacity=2)
        self.assertEqual([b["start"] for b in r["batches"]], [0, 3, 6])
        self.assertEqual(r["summary"]["tail"], 1)
        self.assertEqual(r["summary"]["peak_outstanding"], 2)

    def test_invalid(self):
        for c in (0, -1, True, 1, 1.0):
            with self.assertRaises(ValueError):
                replay([item("x", 0, 3)], batch=2, train_ticks=1, capacity=c)

    def test_limit_does_not_bind(self):
        rng = random.Random(381)
        for threshold in (None, 2, 5):
            data = [item(str(i), i // 2, i // 2 + rng.randrange(8)) for i in range(90)]
            frozen = run(*data, threshold=threshold)
            self.assertEqual(frozen, run(*data, capacity=len(data), threshold=threshold))

    def test_recycling_on_drop(self):
        data = [
            item(f"id{i:03d}", i // 3, i // 3 + (12 if i % 5 == 2 else 2))
            for i in range(103)
        ]
        for strategy in ["drop", "wait"]:
            for cap in (3, 4, 9):
                r = replay(
                    data,
                    batch=3,
                    train_ticks=4,
                    capacity=cap,
                    strategy=strategy,
                    threshold=2,
                )
                self.assertEqual(len({x["id"] for x in r["decisions"]}), len(data))
                self.assertLessEqual(r["summary"]["peak_outstanding"], cap)
                self.assertLess(r["summary"]["tail"], 3)
                self.assertTrue(all(x["queue_ticks"] >= 0 for x in r["decisions"]))
