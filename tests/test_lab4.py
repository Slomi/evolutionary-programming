import itertools
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from lab4.core import Problem, run, variation
from lab4.generate_data import generate
from lab4.network import max_served, shortest_paths


ROOT = Path(__file__).resolve().parents[1]


class Lab4Tests(unittest.TestCase):
    def setUp(self):
        self.problem = Problem({
            "nodes": [{"name": str(i + 1), "x": i, "y": 0, "demand": d} for i, d in enumerate([2, 3, 2])],
            "edges": [[0, 1, 1], [1, 2, 1]],
            "candidates": [{"node": 0, "capacity": 3, "cost": 2}, {"node": 2, "capacity": 4, "cost": 3}],
            "facility_count": 2, "installation_budget": 5, "service_radius": 1,
            "failure_edges": [[0, 1]],
        })

    def test_shortest_paths_and_disconnection(self):
        edges = [[0, 1, 1], [1, 2, 2], [0, 2, 8], [2, 3, 1]]
        self.assertEqual(shortest_paths(4, edges)[0, 3], 4)
        self.assertEqual(shortest_paths(4, edges, [(1, 2)])[0, 3], 9)
        self.assertTrue(np.isinf(shortest_paths(4, edges, [(0, 2), (1, 2)])[0, 3]))

    def test_max_flow_against_all_cuts(self):
        self.assertEqual(max_served([1, 1], [1, 1], np.array([[1, 1], [1, 0]])), 2)
        rng = np.random.default_rng(42)
        for _ in range(25):
            capacities = rng.integers(0, 5, size=3)
            demand = rng.integers(0, 5, size=3)
            reach = rng.integers(2, size=(3, 3)).astype(bool)
            cuts = []
            for bits in itertools.product((0, 1), repeat=6):
                cut = sum(capacities[i] for i in range(3) if not bits[i])
                cut += sum(demand[j] for j in range(3) if bits[3 + j])
                cut += sum(demand[j] for i in range(3) for j in range(3) if bits[i] and not bits[3 + j] and reach[i, j])
                cuts.append(cut)
            flow, served = max_served(capacities, demand, reach, details=True)
            self.assertEqual(flow, min(cuts))
            self.assertEqual(flow, int(served.sum()))
            self.assertTrue(np.all((0 <= served) & (served <= demand)))

    def test_scenarios_and_objective(self):
        p = self.problem
        x = np.array([0, 1])
        _, flows = p.scenario_flows(x)
        self.assertEqual(flows, [7, 4, 3, 6])
        self.assertEqual(p.evaluate(x), dict(score=197, worst=3, nominal=7, cost=5))
        self.assertLessEqual(min(r["served"] for r in p.stress(x)), 3)
        with self.assertRaises(ValueError):
            p.evaluate(np.array([0, 0]))

    def test_data_budget_and_variation(self):
        data = json.loads((ROOT / "lab4/data.json").read_text())
        self.assertEqual(data, generate())
        p = Problem(data)
        self.assertEqual((p.n, p.m, p.k, p.scenario_count), (36, 20, 5, 8))
        config = json.loads((ROOT / "lab4/config.json").read_text())
        rng = np.random.default_rng(4)
        for _ in range(100):
            a = p.repair(rng.choice(p.m, p.k, replace=False))
            b = p.repair(rng.choice(p.m, p.k, replace=False))
            self.assertTrue(p.feasible(variation(a, b, p, config, rng)))
            np.testing.assert_array_equal(p.repair(a), a)
        data["installation_budget"] = 1
        with self.assertRaises(ValueError):
            Problem(data)

    def test_search_budget_replay_and_elitism(self):
        config = json.loads((ROOT / "lab4/config.json").read_text())
        config.update(population=10, budget=93, local_budget=7, log_interval=10)
        p = Problem(generate())
        for method in ("ga", "memetic"):
            with patch.object(p, "evaluate", wraps=p.evaluate) as evaluate, patch("lab4.core.max_served", wraps=max_served) as flow:
                a = run(p, config, 3, method)
                self.assertEqual(evaluate.call_count, 93)
                self.assertEqual(flow.call_count, 93 * p.scenario_count)
            b = run(p, config, 3, method)
            self.assertEqual(a["evaluations"], 93)
            self.assertEqual(a["history"], b["history"])
            self.assertEqual(a["vector"], b["vector"])
            self.assertEqual(a["score"], p.evaluate(np.array(a["vector"]))["score"])
            self.assertTrue(np.all(np.diff([h[1] for h in a["history"]]) <= 0))
            self.assertLessEqual(a["local_evaluations"], a["evaluations"])
            if method == "memetic":
                self.assertGreater(a["local_evaluations"], 0)
            self.assertEqual(a["history"][-1][0], 93)


if __name__ == "__main__":
    unittest.main()
