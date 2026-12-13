import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from lab3.core import Problem, crowding, exact_front, front_indices, igd, nsga_select, run, sort_fronts, validate
from lab3.generate_data import generate


ROOT = Path(__file__).resolve().parents[1]


class Lab3Tests(unittest.TestCase):
    def setUp(self):
        self.problem = Problem({
            "nodes": [{"name": str(i), "x": i, "y": 0} for i in range(3)],
            "edges": [[0, 1], [1, 2]],
            "candidates": [{"node": 0, "cost": 5}, {"node": 2, "cost": 7}],
        })

    def test_coverage_cost_and_single_failure(self):
        values = self.problem.evaluate(np.array([[0, 0], [1, 0], [0, 1], [1, 1]]))
        np.testing.assert_array_equal(values, [[3, 0, 3], [1, 5, 3], [1, 7, 3], [0, 12, 1]])
        with self.assertRaises(ValueError):
            self.problem.evaluate(np.array([[1, 2]]))

    def test_sorting_and_duplicates(self):
        values = np.array([[0, 2, 2], [2, 0, 2], [2, 2, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [1, 1, 1]])
        fronts = sort_fronts(values)
        self.assertEqual([set(f) for f in fronts], [{0, 1, 2, 3, 6}, {4}, {5}])
        self.assertEqual(len(front_indices(values)), 4)
        x, exact = exact_front(self.problem)
        self.assertEqual(set(map(tuple, exact)), {(3, 0, 3), (1, 5, 3), (0, 12, 1)})
        np.testing.assert_array_equal(self.problem.evaluate(x), exact)
        self.assertEqual(igd(exact, exact, self.problem.scale), 0.)
        self.assertGreater(igd(exact[:1], exact, self.problem.scale), 0.)

    def test_crowding_and_elitist_selection(self):
        values = np.array([[0, 3], [1, 2], [2, 1], [3, 0]])
        distance = crowding(values)
        self.assertTrue(np.all(np.isinf(distance[[0, 3]])))
        np.testing.assert_allclose(distance[1:3], [4 / 3, 4 / 3])
        np.testing.assert_array_equal(crowding(np.ones((4, 3))), np.zeros(4))
        values = np.vstack((values, [4, 4]))
        selected = nsga_select(values, 3)
        self.assertEqual(len(selected), 3)
        self.assertTrue({0, 3}.issubset(selected))
        self.assertNotIn(4, selected)

    def test_full_data_against_direct_failure_simulation(self):
        data = json.loads((ROOT / "lab3/data.json").read_text())
        self.assertEqual(data, generate())
        p = Problem(data)
        self.assertEqual((p.n, p.m), (24, 12))
        masks = np.random.default_rng(42).integers(2, size=(100, p.m))
        values = p.evaluate(masks)
        neighborhoods = []
        for c in data["candidates"]:
            node = c["node"]
            neighbors = {node}
            for a, b in data["edges"]:
                if a == node:
                    neighbors.add(b)
                if b == node:
                    neighbors.add(a)
            neighborhoods.append(neighbors)
        for mask, value in zip(masks, values):
            selected = np.flatnonzero(mask)
            covered = set().union(*(neighborhoods[i] for i in selected))
            worst = min((len(set().union(*(neighborhoods[i] for i in selected if i != failed))) for failed in selected), default=0)
            cost = sum(data["candidates"][i]["cost"] for i in selected)
            self.assertEqual(tuple(value), (p.n - len(covered), cost, p.n - worst))

    def test_budget_replay_and_config(self):
        config = json.loads((ROOT / "lab3/config.json").read_text())
        config["budget"] = 173
        _, reference = exact_front(self.problem)
        for method in ["nsga2", *config["weights"]]:
            with patch.object(self.problem, "evaluate", wraps=self.problem.evaluate) as evaluate:
                a = run(self.problem, config, 3, method, reference)
                count = sum(len(c.args[0]) for c in evaluate.call_args_list)
            b = run(self.problem, config, 3, method, reference)
            self.assertEqual(count, 173)
            self.assertEqual(a["evaluations"], count)
            self.assertEqual(a["history"], b["history"])
            np.testing.assert_array_equal(a["population"], b["population"])
            np.testing.assert_array_equal(a["values"], self.problem.evaluate(a["population"]))
        config["weights"]["weighted_cost"] = [1, 1, 1]
        with self.assertRaises(ValueError):
            validate(config)


if __name__ == "__main__":
    unittest.main()
