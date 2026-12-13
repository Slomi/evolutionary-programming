"""NSGA-II и генетический алгоритм со взвешенной суммой критериев."""

from time import perf_counter

import numpy as np


class Problem:
    def __init__(self, data):
        self.data = data
        self.n = len(data["nodes"])
        self.m = len(data["candidates"])
        self.costs = np.array([c["cost"] for c in data["candidates"]], dtype=int)
        if self.n == 0 or self.m == 0 or np.any(self.costs <= 0):
            raise ValueError("Нужны вершины, места установки и положительные стоимости")
        adjacent = np.eye(self.n, dtype=bool)
        for a, b in data["edges"]:
            if not (0 <= a < self.n and 0 <= b < self.n):
                raise ValueError("Некорректное ребро")
            adjacent[a, b] = adjacent[b, a] = True
        sites = [c["node"] for c in data["candidates"]]
        if len(set(sites)) != self.m or any(i < 0 or i >= self.n for i in sites):
            raise ValueError("Некорректные места установки")
        self.coverage = adjacent[sites].astype(int)
        self.scale = np.array([self.n, self.costs.sum(), self.n], dtype=float)

    def evaluate(self, population):
        x = np.asarray(population)
        if x.ndim != 2 or x.shape[1] != self.m or not np.all((x == 0) | (x == 1)):
            raise ValueError("Ожидается массив бинарных масок")
        x = x.astype(int)
        counts = x @ self.coverage
        covered = (counts > 0).sum(axis=1)
        exclusive = ((counts == 1).astype(int) @ self.coverage.T) * x
        robust = covered - exclusive.max(axis=1)
        return np.column_stack((self.n - covered, x @ self.costs, self.n - robust))


def dominance(values):
    return (np.all(values[:, None, :] <= values[None, :, :], axis=2)
            & np.any(values[:, None, :] < values[None, :, :], axis=2))


def sort_fronts(values):
    """Недоминируемая сортировка; все критерии минимизируются."""
    dom = dominance(np.asarray(values))
    remaining = dom.sum(axis=0)
    fronts = []
    current = np.flatnonzero(remaining == 0)
    while len(current):
        fronts.append(current)
        remaining[current] = -1
        remaining -= dom[current].sum(axis=0)
        current = np.flatnonzero(remaining == 0)
    return fronts


def crowding(values):
    n = len(values)
    distance = np.zeros(n)
    if n <= 2:
        distance[:] = np.inf
        return distance
    for j in range(values.shape[1]):
        order = np.argsort(values[:, j], kind="stable")
        span = float(values[order[-1], j] - values[order[0], j])
        if span == 0:
            continue
        distance[order[[0, -1]]] = np.inf
        distance[order[1:-1]] += (values[order[2:], j] - values[order[:-2], j]) / span
    return distance


def ranking(values):
    rank = np.empty(len(values), dtype=int)
    distance = np.zeros(len(values))
    for i, front in enumerate(sort_fronts(values)):
        rank[front] = i
        distance[front] = crowding(values[front])
    return rank, distance


def nsga_select(values, count):
    selected = []
    for front in sort_fronts(values):
        available = count - len(selected)
        if len(front) <= available:
            selected.extend(front)
        else:
            order = np.argsort(-crowding(values[front]), kind="stable")
            selected.extend(front[order[:available]])
            break
        if len(selected) == count:
            break
    return np.array(selected, dtype=int)


def front_indices(values):
    _, unique = np.unique(values, axis=0, return_index=True)
    v = values[unique]
    return unique[~dominance(v).any(axis=0)]


def exact_front(problem):
    if problem.m > 16:
        raise ValueError("Точный перебор ограничен 16 местами установки")
    codes = np.arange(2 ** problem.m, dtype=np.uint32)
    population = ((codes[:, None] >> np.arange(problem.m)) & 1).astype(int)
    values = problem.evaluate(population)
    idx = front_indices(values)
    return population[idx], values[idx]


def igd(front, reference, scale):
    delta = reference[:, None, :] / scale - front[None, :, :] / scale
    return float(np.sqrt((delta ** 2).sum(axis=2)).min(axis=1).mean())


def validate(config):
    for key in ("population", "budget", "tournament_size"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} должен быть положительным целым")
    if config["population"] < 2 or config["budget"] < config["population"]:
        raise ValueError("Некорректный размер популяции или бюджет")
    for key in ("crossover_probability", "mutation_probability"):
        if not 0 <= config[key] <= 1:
            raise ValueError(f"{key} должен быть от 0 до 1")
    for name, weights in config["weights"].items():
        w = np.asarray(weights)
        if name == "nsga2" or w.shape != (3,) or not np.all(np.isfinite(w)) or np.any(w < 0) or not np.isclose(w.sum(), 1):
            raise ValueError("Нужны три неотрицательных веса с суммой 1")
    seeds = config["seeds"]
    if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Нужны различные неотрицательные целые seed")


def run(problem, config, seed, method, reference):
    validate(config)
    if method != "nsga2" and method not in config["weights"]:
        raise ValueError("Неизвестный метод")
    start = perf_counter()
    rng = np.random.default_rng(seed)
    population = rng.integers(2, size=(config["population"], problem.m))
    values = problem.evaluate(population)
    evaluations = len(population)
    history = []
    generation = 0
    weights = None if method == "nsga2" else np.array(config["weights"][method])
    while True:
        front = front_indices(values)
        history.append((generation, evaluations, igd(values[front], reference, problem.scale), len(front)))
        if evaluations == config["budget"]:
            break
        count = min(config["population"], config["budget"] - evaluations)
        if method == "nsga2":
            rank, distance = ranking(values)
        else:
            scalar = (values / problem.scale) @ weights
        parents = []
        for _ in range(2 * count):
            candidates = rng.integers(len(population), size=config["tournament_size"])
            if method == "nsga2":
                winner = min(candidates, key=lambda i: (rank[i], -distance[i]))
            else:
                winner = candidates[np.argmin(scalar[candidates])]
            parents.append(int(winner))
        a, b = population[parents[:count]], population[parents[count:]]
        mask = (rng.random((count, 1)) < config["crossover_probability"]) & (rng.random(a.shape) < .5)
        children = np.where(mask, b, a)
        children ^= (rng.random(children.shape) < config["mutation_probability"]).astype(int)
        child_values = problem.evaluate(children)
        evaluations += count
        combined = np.concatenate((population, children))
        combined_values = np.concatenate((values, child_values))
        if method == "nsga2":
            keep = nsga_select(combined_values, config["population"])
        else:
            keep = np.argsort((combined_values / problem.scale) @ weights, kind="stable")[:config["population"]]
        population, values = combined[keep], combined_values[keep]
        generation += 1
    seconds = perf_counter() - start
    return dict(population=population[front], values=values[front], evaluations=evaluations,
                seconds=seconds, history=history)
