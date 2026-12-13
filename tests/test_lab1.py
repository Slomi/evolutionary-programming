import copy
import json
from pathlib import Path
import unittest

import numpy as np

from lab1.core import objective, offspring, optimum, reflect, run, validate, variant


class Lab1Tests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((Path(__file__).resolve().parents[1] / "lab1/config.json").read_text())
        self.config["budget"] = 317  # Проверяем неполное последнее поколение.

    def test_variant_and_minimum(self):
        self.assertEqual(variant(26, 507, 2026), 9)
        self.assertEqual(validate(self.config), 8)
        self.assertEqual(objective(np.zeros(8)), 1.)
        self.assertEqual(objective(np.ones(8)), 35.)
        x = optimum(8)
        self.assertLess(objective(x), 1e-27)
        x[-1] *= -1
        self.assertLess(objective(x), 1e-27)

    def test_reflection(self):
        np.testing.assert_allclose(reflect(np.array([-51., -11., -10., 0., 10., 11., 51.]), -10, 10), [-9, -9, -10, 0, 10, 9, 9])

    def test_budget_replay_and_elitism(self):
        for sigma in (None, .01, .05):
            a, b = run(self.config, 42, sigma), run(self.config, 42, sigma)
            self.assertEqual(a.evaluations, 317)
            self.assertEqual(a.history, b.history)
            np.testing.assert_array_equal(a.vector, b.vector)
            self.assertEqual(a.best, objective(a.vector))
            self.assertTrue(np.all(np.diff([h[2] for h in a.history]) <= 0))
            self.assertTrue(np.all(np.abs(a.vector) <= 10))
        self.assertEqual(run(self.config, 42, .01).history[0], run(self.config, 42).history[0])

    def test_variation_stays_finite_and_feasible(self):
        rng = np.random.default_rng(4)
        pop = rng.uniform(-10, 10, (100, 8))
        children = offspring(pop, objective(pop), 10000, self.config, 4., rng)
        self.assertTrue(np.all(np.isfinite(children)))
        self.assertTrue(np.all(np.abs(children) <= 10))

    def test_invalid_configuration(self):
        for key, value in [("population", 10), ("elite", 100), ("budget", 99), ("mutation_probability", 2), ("blx_alpha", -1), ("seeds", [0, 0])]:
            c = copy.deepcopy(self.config)
            c[key] = value
            with self.assertRaises(ValueError):
                validate(c)
        c = copy.deepcopy(self.config)
        c["student"]["number"] = 27
        with self.assertRaises(ValueError):
            validate(c)


if __name__ == "__main__":
    unittest.main()
