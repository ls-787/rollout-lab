import io
import json
import random
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from returnpath import main, replay


def ep(**change):
    return {
        **dict(id="a", end="terminal", rewards=[1, 2], values=[0, 0], mask=[1, 1]),
        **change,
    }


def run(e, clock="action", g=0.5, l=1):
    return replay({"episodes": [e], "gamma": g, "lambda": l, "clock": clock})["episodes"][0]


class GAE(unittest.TestCase):
    def test_mc(self):
        self.assertEqual(run(ep())["aligned_advantages"], [2, 2])

    def test_td(self):
        self.assertEqual(run(ep(values=[1, 4]), l=0)["aligned_advantages"], [2, -2])

    def test_terminal(self):
        with self.assertRaises(ValueError):
            run(ep(bootstrap=3))

    def test_truncation(self):
        r = run(ep(end="truncated", bootstrap=4))
        self.assertEqual(r["aligned_advantages"], [3, 4])
        self.assertEqual(r["actions"][0]["bootstrap_contribution"], 1)

    def test_required_boot(self):
        with self.assertRaises(ValueError):
            run(ep(end="truncated"))

    def test_terminal_after_observations(self):
        r = run(ep(rewards=[0, 0, 2], values=[0.5, None, 9], mask=[1, 0, 0]))
        self.assertEqual(r["aligned_advantages"], [1.5, None, None])
        self.assertEqual(r["actions"][0]["until"], 3)

    def test_position_duration(self):
        r = run(
            ep(rewards=[0, 0, 2, 4], values=[0, None, None, 0], mask=[1, 0, 0, 1]),
            "position",
        )
        self.assertEqual(r["aligned_advantages"], [1, None, None, 4])
        self.assertEqual(r["actions"][0]["alternate_advantage"], 4)

    def test_initial_observation(self):
        with self.assertRaises(ValueError):
            run(ep(mask=[0, 1]))
        self.assertEqual(
            run(ep(mask=[0, 1], rewards=[0, 2]))["aligned_advantages"], [None, 2]
        )

    def test_no_cross_episode(self):
        r = replay(
            {"episodes": [ep(), ep(id="b", rewards=[12, 60])], "gamma": 1, "lambda": 1}
        )
        self.assertEqual(r["episodes"][0]["aligned_advantages"], [3, 2])

    def test_no_actions(self):
        with self.assertRaises(ValueError):
            run(ep(mask=[0, 0]))

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            replay({"episodes": [ep(), ep()], "gamma": 0.8, "lambda": 1})

    def test_invalid(self):
        for kw in (
            dict(mask=[True, 0]),
            dict(mask=[1]),
            dict(values=[None, 0]),
            dict(values=[0, float("inf")]),
            dict(rewards=[0, False]),
            dict(end="missing"),
        ):
            with self.assertRaises(ValueError):
                run(ep(**kw))

    def test_controls(self):
        for kw in (dict(l=-1), dict(g=2), dict(l=float("nan")), dict(clock="wall")):
            with self.assertRaises(ValueError):
                run(ep(), **kw)

    def test_zero_gamma(self):
        r = run(ep(mask=[1, 0]), "position", g=0)
        self.assertEqual(r["actions"][0]["target"], 1)

    def test_one_gamma(self):
        r = run(ep(mask=[1, 0], end="truncated", bootstrap=8), "action", g=1)
        self.assertEqual(r["actions"][0]["target"], 11)
        self.assertEqual(r["actions"][0]["alternate_advantage"], 11)

    def test_random_decision_targets(self):
        rng = random.Random(57)
        for _ in range(100):
            n = rng.randint(1, 30)
            g = rng.random()
            rewards = [rng.gauss(0, 1) for _ in range(n)]
            row = ep(
                rewards=rewards,
                mask=[1] + [rng.randrange(2) for _ in range(n - 1)],
                values=[rng.random() for _ in range(n)],
                end="truncated",
                bootstrap=1.2,
            )
            result = run(row, "position", g=g, l=1)
            for r in result["actions"]:
                i = r["index"]
                expected = (
                    sum(g**j * x for j, x in enumerate(rewards[i:])) + g ** (n - i) * 1.2
                )
                self.assertAlmostEqual(expected, r["target"], places=11)

    def test_cli(self):
        with redirect_stdout(io.StringIO()) as s:
            self.assertEqual(main(["example.json", "--summary", "--fail-on-flip"]), 1)
            self.assertEqual(json.loads(s.getvalue())["clock_sign_flips"], 1)
        with (
            patch("sys.stdin", io.StringIO("{}")),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as e,
        ):
            main(["-"])
        self.assertEqual(e.exception.code, 2)
