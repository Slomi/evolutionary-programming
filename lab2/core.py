"""Назначение аудиторий с помощью генетического алгоритма."""

from itertools import permutations
from time import perf_counter

import numpy as np


class Problem:
    def __init__(self, data, preference_cost=15):
        self.data = data
        self.capacity = np.array([r["capacity"] for r in data["rooms"]])
        self.size = np.array([c["students"] for c in data["classes"]])
        self.preferred = np.array([c["preferred_room"] for c in data["classes"]])
        self.slots = np.array([c["slot"] for c in data["classes"]])
        self.n, self.m = len(self.size), len(self.capacity)
        self.groups = [np.flatnonzero(self.slots == s) for s in range(len(data["times"]))]
        self.groups = [g for g in self.groups if len(g)]
        self.pairs = np.array([(int(i), int(j)) for g in self.groups for i in g for j in g if i < j], dtype=int).reshape(-1, 2)
        self.allowed = [np.flatnonzero(self.capacity >= size).tolist() for size in self.size]
        self.preference_cost = preference_cost
        self.costs = np.maximum(0, self.capacity[None, :] - self.size[:, None])
        self.costs = self.costs + preference_cost * (np.arange(self.m)[None, :] != self.preferred[:, None])
        if self.n == 0 or self.m == 0 or any(not a for a in self.allowed):
            raise ValueError("Не хватает аудиторий нужной вместимости")
        if np.any(self.slots < 0) or np.any(self.slots >= len(data["times"])):
            raise ValueError("Некорректный временной слот")
        if np.any(self.preferred < 0) or np.any(self.preferred >= self.m):
            raise ValueError("Некорректная предпочтительная аудитория")
        self.repair(np.zeros(self.n, dtype=int))

    def evaluate(self, population, penalty):
        x = np.asarray(population)
        if x.ndim != 2 or x.shape[1] != self.n or not np.issubdtype(x.dtype, np.integer):
            raise ValueError("Ожидается массив целочисленных назначений")
        if np.any(x < 0) or np.any(x >= self.m):
            raise ValueError("Номер аудитории вне диапазона")
        capacity_errors = (self.capacity[x] < self.size).sum(axis=1)
        conflicts = (x[:, self.pairs[:, 0]] == x[:, self.pairs[:, 1]]).sum(axis=1)
        violations = capacity_errors + conflicts
        cost = self.costs[np.arange(self.n), x].sum(axis=1)
        return cost + penalty * violations, cost, capacity_errors, conflicts

    def repair(self, vector):
        """Паросочетание в каждом слоте; сначала пробуем исходные назначения."""
        x = np.asarray(vector).copy()
        for group in self.groups:
            owner = {}

            def place(i, seen):
                options = self.allowed[i]
                proposed = int(vector[i])
                ordered = ([proposed] if proposed in options else []) + [r for r in options if r != proposed]
                for room in ordered:
                    if room in seen:
                        continue
                    seen.add(room)
                    if room not in owner or place(owner[room], seen):
                        owner[room] = i
                        return True
                return False

            for i in sorted(group, key=lambda i: len(self.allowed[i])):
                if not place(int(i), set()):
                    raise ValueError("В этом слоте допустимого назначения не существует")
            for room, i in owner.items():
                x[i] = room
        return x

    def exact(self):
        """Полный перебор назначений внутри каждого слота для небольшого примера."""
        vector = np.empty(self.n, dtype=int)
        total = 0
        for group in self.groups:
            best, assignment = float("inf"), None
            for rooms in permutations(range(self.m), len(group)):
                if np.any(self.capacity[list(rooms)] < self.size[group]):
                    continue
                cost = int(self.costs[group, rooms].sum())
                if cost < best:
                    best, assignment = cost, rooms
            if assignment is None:
                raise ValueError("Нет допустимого решения")
            vector[group] = assignment
            total += best
        return int(total), vector


def mutate(vector, problem, operator, rng):
    x = vector.copy()
    i = int(rng.integers(problem.n))
    if operator == "reset":
        x[i] = (x[i] + int(rng.integers(1, problem.m))) % problem.m
    elif operator == "swap":
        group = np.flatnonzero(problem.slots == problem.slots[i])
        other = group[group != i]
        if len(other):
            j = int(rng.choice(other))
            x[i], x[j] = x[j], x[i]
    else:
        raise ValueError("Неизвестный оператор мутации")
    return x


def validate(config):
    for key in ("population", "budget", "elite", "tournament_size", "penalty", "preference_cost"):
        if type(config[key]) is not int:
            raise ValueError(f"{key} должен быть целым")
    if config["population"] < 2 or config["budget"] < config["population"]:
        raise ValueError("Бюджет должен быть не меньше популяции")
    if not 1 <= config["elite"] < config["population"] or config["tournament_size"] < 1:
        raise ValueError("Некорректный элитизм или турнир")
    if config["penalty"] <= 0 or config["preference_cost"] < 0:
        raise ValueError("Некорректная стоимость или штраф")
    for key in ("crossover_probability", "mutation_probability"):
        if not 0 <= config[key] <= 1:
            raise ValueError(f"{key} должен быть от 0 до 1")
    seeds = config["seeds"]
    if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Нужны различные неотрицательные целые seed")


def run(problem, config, seed, handling="repair", operator="reset", random_search=False):
    validate(config)
    if handling not in ("repair", "penalty") or operator not in ("reset", "swap"):
        raise ValueError("Неизвестный метод")
    if config["penalty"] <= problem.n * (problem.capacity.max() + config["preference_cost"]):
        raise ValueError("Штраф должен превышать верхнюю границу допустимой стоимости")
    start = perf_counter()
    rng = np.random.default_rng(seed)
    population = rng.integers(problem.m, size=(config["population"], problem.n))
    if handling == "repair":
        population = np.array([problem.repair(x) for x in population])
    score, cost, cap, clash = problem.evaluate(population, config["penalty"])
    evaluations = len(population)
    idx = int(np.argmin(score))
    best_score, best_vector = int(score[idx]), population[idx].copy()
    best_cost, best_cap, best_clash = int(cost[idx]), int(cap[idx]), int(clash[idx])
    history = [(0, evaluations, best_score, float(np.mean(cap + clash == 0)))]
    generation = 0
    while evaluations < config["budget"]:
        count = min(config["population"] - config["elite"], config["budget"] - evaluations)
        if random_search:
            children = rng.integers(problem.m, size=(count, problem.n))
        else:
            candidates = rng.integers(len(population), size=(2 * count, config["tournament_size"]))
            winners = candidates[np.arange(2 * count), score[candidates].argmin(axis=1)]
            a, b = population[winners[:count]], population[winners[count:]]
            mask = (rng.random((count, 1)) < config["crossover_probability"]) & (rng.random(a.shape) < .5)
            children = np.where(mask, b, a)
            for i in range(count):
                if rng.random() < config["mutation_probability"]:
                    children[i] = mutate(children[i], problem, operator, rng)
        if handling == "repair":
            children = np.array([problem.repair(x) for x in children])
        new_score, new_cost, new_cap, new_clash = problem.evaluate(children, config["penalty"])
        evaluations += count
        idx = int(new_score.argmin())
        if new_score[idx] < best_score:
            best_score, best_vector = int(new_score[idx]), children[idx].copy()
            best_cost, best_cap, best_clash = int(new_cost[idx]), int(new_cap[idx]), int(new_clash[idx])
        keep = np.argsort(score, kind="stable")[:len(population) - count]
        population = np.concatenate((population[keep], children))
        score = np.concatenate((score[keep], new_score))
        cap = np.concatenate((cap[keep], new_cap))
        clash = np.concatenate((clash[keep], new_clash))
        generation += 1
        history.append((generation, evaluations, best_score, float(np.mean(cap + clash == 0))))
    return dict(vector=best_vector.tolist(), score=best_score, cost=best_cost,
                capacity_errors=best_cap, conflicts=best_clash, evaluations=evaluations,
                final_feasible_fraction=history[-1][3], seconds=perf_counter() - start, history=history)
