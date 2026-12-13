import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from lab2.core import Problem, mutate, run
from lab2.generate_data import generate


ROOT = Path(__file__).resolve().parents[1]


class Lab2Tests(unittest.TestCase):
    def setUp(self):
        self.problem = Problem({
            "rooms": [{"name": "A", "capacity": 20}, {"name": "B", "capacity": 40}],
            "times": ["Пн 09:00", "Пн 10:40"],
            "classes": [
                {"name": "1", "slot": 0, "students": 15, "preferred_room": 0},
                {"name": "2", "slot": 0, "students": 35, "preferred_room": 1},
                {"name": "3", "slot": 1, "students": 10, "preferred_room": 1},
            ],
        })

    def test_cost_and_constraints(self):
        score, cost, cap, clash = self.problem.evaluate(np.array([[0, 1, 0], [1, 1, 0], [0, 0, 1]]), 10000)
        np.testing.assert_array_equal(cost, [35, 70, 50])
        np.testing.assert_array_equal(cap, [0, 0, 1])
        np.testing.assert_array_equal(clash, [0, 1, 1])
        np.testing.assert_array_equal(score, [35, 10070, 20050])
        with self.assertRaises(ValueError):
            self.problem.evaluate(np.array([[0, -1, 0]]), 10000)

    def test_repair_and_exact_solution(self):
        for x in ([0, 0, 1], [1, 1, 0], [0, 1, 1]):
            fixed = self.problem.repair(np.array(x))
            _, _, cap, clash = self.problem.evaluate(fixed[None, :], 10000)
            self.assertEqual(int(cap[0] + clash[0]), 0)
            np.testing.assert_array_equal(self.problem.repair(fixed), fixed)
        value, vector = self.problem.exact()
        self.assertEqual(value, 35)
        np.testing.assert_array_equal(vector, [0, 1, 0])
        impossible = json.loads(json.dumps(self.problem.data))
        impossible["classes"][0]["students"] = 35
        with self.assertRaises(ValueError):
            Problem(impossible)

    def test_data_and_repair_on_full_problem(self):
        data = json.loads((ROOT / "lab2/data.json").read_text())
        self.assertEqual(data, generate())
        p = Problem(data)
        self.assertEqual((p.n, p.m, len(p.pairs)), (30, 6, 60))
        rng = np.random.default_rng(42)
        for _ in range(50):
            x = p.repair(rng.integers(p.m, size=p.n))
            _, _, cap, clash = p.evaluate(x[None, :], 10000)
            self.assertEqual(int(cap[0] + clash[0]), 0)
            np.testing.assert_array_equal(p.repair(x), x)

    def test_mutation_preserves_encoding(self):
        rng = np.random.default_rng(4)
        p = Problem(generate())
        x = p.repair(rng.integers(p.m, size=p.n))
        for operator in ("reset", "swap"):
            y = mutate(x, p, operator, rng)
            self.assertTrue(np.all((0 <= y) & (y < p.m)))
            self.assertEqual(int(np.sum(x != y)), 1 if operator == "reset" else 2)
            if operator == "swap":
                changed = np.flatnonzero(x != y)
                self.assertEqual(p.slots[changed[0]], p.slots[changed[1]])

    def test_budget_and_replay(self):
        config = json.loads((ROOT / "lab2/config.json").read_text())
        config["budget"] = 137
        for handling, operator, random_search in [
            ("penalty", "reset", False), ("penalty", "swap", False),
            ("repair", "reset", False), ("repair", "swap", False), ("repair", "reset", True),
        ]:
            with patch.object(self.problem, "evaluate", wraps=self.problem.evaluate) as evaluate:
                a = run(self.problem, config, 3, handling, operator, random_search)
                actual = sum(len(call.args[0]) for call in evaluate.call_args_list)
            b = run(self.problem, config, 3, handling, operator, random_search)
            self.assertEqual(actual, 137)
            self.assertEqual(a["evaluations"], actual)
            self.assertEqual(a["vector"], b["vector"])
            self.assertEqual(a["history"], b["history"])
            self.assertTrue(np.all(np.diff([h[2] for h in a["history"]]) <= 0))
            if handling == "repair":
                self.assertEqual(a["capacity_errors"] + a["conflicts"], 0)
                self.assertTrue(all(h[3] == 1 for h in a["history"]))


if __name__ == "__main__":
    unittest.main()
