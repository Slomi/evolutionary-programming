"""Размещение пунктов обслуживания: ГА и ГА с локальным поиском."""

from time import perf_counter

import numpy as np

from .network import max_served, shortest_paths


class Problem:
    def __init__(self, data):
        self.data = data
        self.n, self.m = len(data["nodes"]), len(data["candidates"])
        self.k, self.budget = data["facility_count"], data["installation_budget"]
        self.radius = data["service_radius"]
        self.demand = np.array([n["demand"] for n in data["nodes"]], dtype=int)
        self.costs = np.array([c["cost"] for c in data["candidates"]], dtype=int)
        self.capacities = np.array([c["capacity"] for c in data["candidates"]], dtype=int)
        self.sites = np.array([c["node"] for c in data["candidates"]], dtype=int)
        if not 1 <= self.k <= self.m or self.n == 0 or np.any(self.demand < 0) or self.demand.sum() == 0:
            raise ValueError("Некорректное число пунктов или спрос")
        if np.any(self.costs <= 0) or np.any(self.capacities <= 0) or self.radius < 0:
            raise ValueError("Некорректная стоимость, ёмкость или радиус")
        if np.any(self.sites < 0) or np.any(self.sites >= self.n) or len(set(self.sites)) != self.m:
            raise ValueError("Некорректные места установки")
        if np.sort(self.costs)[:self.k].sum() > self.budget:
            raise ValueError("Бюджета недостаточно даже для самых дешёвых пунктов")
        edge_set = set()
        for a, b, weight in data["edges"]:
            if not (0 <= a < self.n and 0 <= b < self.n) or a == b or weight <= 0:
                raise ValueError("Некорректная дорога")
            edge_set.add(tuple(sorted((a, b))))
        self.failure_edges = [tuple(e) for e in data["failure_edges"]]
        if len(set(map(lambda e: tuple(sorted(e)), self.failure_edges))) != len(self.failure_edges):
            raise ValueError("Сценарии дорог повторяются")
        if any(tuple(sorted(e)) not in edge_set for e in self.failure_edges):
            raise ValueError("Отказ задан для отсутствующей дороги")
        self.reach = [shortest_paths(self.n, data["edges"])[self.sites] <= self.radius]
        self.reach.extend(shortest_paths(self.n, data["edges"], [e])[self.sites] <= self.radius for e in self.failure_edges)
        self.total_demand = int(self.demand.sum())
        self.scenario_count = 1 + self.k + len(self.failure_edges)

    def feasible(self, vector):
        x = np.asarray(vector)
        return (x.shape == (self.k,) and np.issubdtype(x.dtype, np.integer)
                and len(set(x)) == self.k and np.all((0 <= x) & (x < self.m))
                and self.costs[x].sum() <= self.budget)

    def repair(self, vector):
        x = np.sort(np.asarray(vector, dtype=int)).copy()
        if x.shape != (self.k,) or len(set(x)) != self.k or np.any(x < 0) or np.any(x >= self.m):
            raise ValueError("Нужен набор различных допустимых индексов")
        while self.costs[x].sum() > self.budget:
            outside = np.setdiff1d(np.arange(self.m), x)
            cheapest = outside[np.argmin(self.costs[outside])]
            expensive = int(np.argmax(self.costs[x]))
            x[expensive] = cheapest
            x.sort()
        return x

    def scenario_flows(self, vector):
        x = np.asarray(vector)
        capacity = self.capacities[x]
        flows = [max_served(capacity, self.demand, self.reach[0][x])]
        names = ["Без отказов"]
        for i, site in enumerate(x):
            c = capacity.copy()
            c[i] = 0
            flows.append(max_served(c, self.demand, self.reach[0][x]))
            names.append(f"Отказ пункта {self.data['nodes'][self.sites[site]]['name']}")
        for i, (a, b) in enumerate(self.failure_edges):
            flows.append(max_served(capacity, self.demand, self.reach[i + 1][x]))
            names.append(f"Отказ дороги {self.data['nodes'][a]['name']}–{self.data['nodes'][b]['name']}")
        return names, flows

    def evaluate(self, vector):
        if not self.feasible(vector):
            raise ValueError("Нарушено число пунктов, бюджет или кодирование")
        _, flows = self.scenario_flows(vector)
        worst, nominal = min(flows), flows[0]
        cost = int(self.costs[vector].sum())
        b = self.budget + 1
        score = (self.total_demand - worst) * (self.total_demand + 1) * b + (self.total_demand - nominal) * b + cost
        return dict(score=score, worst=worst, nominal=nominal, cost=cost)

    def stress(self, vector):
        x = np.asarray(vector)
        rows = []
        for j, (a, b) in enumerate(self.failure_edges):
            for i, site in enumerate(x):
                capacity = self.capacities[x].copy()
                capacity[i] = 0
                served = max_served(capacity, self.demand, self.reach[j + 1][x])
                rows.append(dict(scenario=f"Пункт {self.data['nodes'][self.sites[site]]['name']} + дорога {a + 1}–{b + 1}", served=served))
        if self.failure_edges:
            reach = shortest_paths(self.n, self.data["edges"], self.failure_edges)[self.sites] <= self.radius
            rows.append(dict(scenario="Отказ обеих дорог", served=max_served(self.capacities[x], self.demand, reach[x])))
        return rows


def variation(a, b, problem, config, rng):
    if rng.random() < config["crossover_probability"]:
        pool = np.union1d(a, b)
        x = rng.choice(pool, size=problem.k, replace=False)
    else:
        x = a.copy()
    if problem.k < problem.m and rng.random() < config["mutation_probability"]:
        outside = np.setdiff1d(np.arange(problem.m), x)
        x[int(rng.integers(problem.k))] = rng.choice(outside)
    return problem.repair(x)


def validate(config):
    for key in ("population", "budget", "elite", "tournament_size", "local_budget", "log_interval"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} должен быть положительным целым")
    if not 1 <= config["elite"] < config["population"] or config["budget"] < config["population"]:
        raise ValueError("Некорректная популяция, элитизм или бюджет")
    for key in ("crossover_probability", "mutation_probability"):
        if not 0 <= config[key] <= 1:
            raise ValueError(f"{key} должен быть от 0 до 1")
    seeds = config["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Нужны различные неотрицательные целые seed")


def run(problem, config, seed, method):
    validate(config)
    if method not in ("ga", "memetic"):
        raise ValueError("Неизвестный метод")
    start = perf_counter()
    rng = np.random.default_rng(seed)
    evaluations, local_evaluations, generations = 0, 0, 0
    best, best_vector = None, None
    history = []

    def evaluate(x):
        nonlocal evaluations, best, best_vector
        value = problem.evaluate(x)
        evaluations += 1
        if best is None or value["score"] < best["score"]:
            best, best_vector = value.copy(), x.copy()
        if evaluations == 1 or evaluations % config["log_interval"] == 0 or evaluations == config["budget"]:
            history.append((evaluations, best["score"], best["worst"], best["nominal"]))
        return value

    population = [problem.repair(rng.choice(problem.m, size=problem.k, replace=False)) for _ in range(config["population"])]
    values = [evaluate(x) for x in population]
    while evaluations < config["budget"]:
        count = min(config["population"] - config["elite"], config["budget"] - evaluations)
        children, child_values = [], []
        for _ in range(count):
            parents = []
            for _ in range(2):
                candidates = rng.integers(len(population), size=config["tournament_size"])
                parents.append(population[min(candidates, key=lambda i: values[i]["score"])])
            x = variation(*parents, problem, config, rng)
            children.append(x)
            child_values.append(evaluate(x))
        if method == "memetic" and evaluations < config["budget"]:
            i = min(range(count), key=lambda i: child_values[i]["score"])
            used = 0
            while used < config["local_budget"] and evaluations < config["budget"]:
                x = children[i]
                outside = np.setdiff1d(np.arange(problem.m), x)
                moves = [(a, b) for a in range(problem.k) for b in outside]
                improved = False
                for j in rng.permutation(len(moves)):
                    a, b = moves[j]
                    y = x.copy()
                    y[a] = b
                    y.sort()
                    if not problem.feasible(y):
                        continue
                    value = evaluate(y)
                    used += 1
                    local_evaluations += 1
                    if value["score"] < child_values[i]["score"]:
                        children[i], child_values[i] = y, value
                        improved = True
                    if improved or used == config["local_budget"] or evaluations == config["budget"]:
                        break
                if not improved:
                    break
        keep = sorted(range(len(population)), key=lambda i: values[i]["score"])[:len(population) - count]
        population = [population[i] for i in keep] + children
        values = [values[i] for i in keep] + child_values
        generations += 1
    return dict(**best, vector=best_vector.tolist(), evaluations=evaluations,
                flow_calls=evaluations * problem.scenario_count, local_evaluations=local_evaluations,
                generations=generations, seconds=perf_counter() - start, history=history)
