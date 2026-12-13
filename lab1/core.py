"""Генетический алгоритм для функции Диксона—Прайса."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np


def variant(number, group, year):
    if group not in (507, 517, 527) or not isinstance(number, int) or number < 1:
        raise ValueError("Нужны группа 507/517/527 и положительный целый номер")
    return 1 + ((17 * number + 7 * ((group - 507) // 10) + year % 100) % 20)


def objective(x):
    """Значение функции для одного вектора или массива векторов."""
    x = np.asarray(x, dtype=float)
    return (x[..., 0] - 1) ** 2 + np.sum(
        np.arange(2, x.shape[-1] + 1) * (2 * x[..., 1:] ** 2 - x[..., :-1]) ** 2,
        axis=-1,
    )


def optimum(d):
    """Положительный глобальный минимум."""
    return 2.0 ** (-1 + 2.0 ** (-np.arange(d, dtype=float)))


def reflect(x, lower, upper):
    """Возврат в область отражением от границ."""
    width = upper - lower
    return lower + width - np.abs((x - lower) % (2 * width) - width)


def select(population, fitness, count, tournament_size, rng):
    candidates = rng.integers(len(population), size=(count, tournament_size))
    winners = candidates[np.arange(count), np.argmin(fitness[candidates], axis=1)]
    return population[winners].copy()


def offspring(population, fitness, count, config, sigma_fraction, rng):
    a = select(population, fitness, count, config["tournament_size"], rng)
    b = select(population, fitness, count, config["tournament_size"], rng)
    distance = np.abs(a - b)
    low = np.minimum(a, b) - config["blx_alpha"] * distance
    high = np.maximum(a, b) + config["blx_alpha"] * distance
    children = np.where(
        rng.random((count, 1)) < config["crossover_probability"],
        rng.uniform(low, high), a,
    )
    mask = rng.random(children.shape) < config["mutation_probability"]
    sigma = sigma_fraction * (config["upper"] - config["lower"])
    children += mask * rng.normal(0, sigma, size=children.shape)
    return reflect(children, config["lower"], config["upper"])


def validate(config):
    s = config["student"]
    v = variant(s["number"], s["group"], s["year"])
    if v != 9:
        raise ValueError(f"Получился вариант {v}; реализован только вариант 9")
    for key in ("population", "budget", "elite", "tournament_size"):
        if type(config[key]) is not int:
            raise ValueError(f"{key} должен быть целым")
    if config["population"] < 30 or config["budget"] < config["population"]:
        raise ValueError("Популяция >= 30, бюджет >= размера популяции")
    if not 1 <= config["elite"] < config["population"] or config["tournament_size"] < 1:
        raise ValueError("Некорректный элитизм или размер турнира")
    if config["lower"] != -10 or config["upper"] != 10:
        raise ValueError("Для варианта 9 область задана как [-10, 10]")
    for key in ("mutation_probability", "crossover_probability"):
        if not np.isfinite(config[key]) or not 0 <= config[key] <= 1:
            raise ValueError(f"{key} должен быть в [0, 1]")
    if not np.isfinite(config["blx_alpha"]) or config["blx_alpha"] < 0:
        raise ValueError("blx_alpha должен быть неотрицательным")
    names = [c["name"] for c in config["configurations"]]
    if len(names) < 2 or len(set(names)) != len(names) or "random" in names:
        raise ValueError("Нужны минимум две конфигурации с уникальными именами")
    for c in config["configurations"]:
        if not np.isfinite(c["sigma_fraction"]) or c["sigma_fraction"] <= 0:
            raise ValueError("Масштаб мутации должен быть конечным и положительным")
    seeds = config["seeds"]
    if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Нужны различные неотрицательные целые seed")
    return 5 + v % 6


@dataclass
class Result:
    best: float
    vector: np.ndarray
    evaluations: int
    seconds: float
    # generation, evaluations, best so far
    history: list


def run(config, seed, sigma_fraction=None):
    """ГА или случайный поиск (sigma_fraction=None) с заданным бюджетом."""
    d = validate(config)
    if sigma_fraction is not None and (not np.isfinite(sigma_fraction) or sigma_fraction <= 0):
        raise ValueError("Масштаб мутации должен быть положительным")
    start = perf_counter()
    rng = np.random.default_rng(seed)
    population = rng.uniform(config["lower"], config["upper"], (config["population"], d))
    fitness = objective(population)
    evaluations = len(population)
    idx = np.argmin(fitness)
    best, vector = float(fitness[idx]), population[idx].copy()
    history = [(0, evaluations, best)]
    generation = 0
    while evaluations < config["budget"]:
        count = min(config["population"] - config["elite"], config["budget"] - evaluations)
        if sigma_fraction is None:
            children = rng.uniform(config["lower"], config["upper"], (count, d))
        else:
            children = offspring(population, fitness, count, config, sigma_fraction, rng)
        child_fitness = objective(children)
        evaluations += count
        idx = np.argmin(child_fitness)
        if child_fitness[idx] < best:
            best, vector = float(child_fitness[idx]), children[idx].copy()
        if sigma_fraction is not None:
            # Последнее поколение может содержать меньше потомков.
            keep = np.argsort(fitness, kind="stable")[:config["population"] - count]
            population = np.concatenate((population[keep], children))
            fitness = np.concatenate((fitness[keep], child_fitness))
        generation += 1
        history.append((generation, evaluations, best))
    return Result(best, vector, evaluations, perf_counter() - start, history)
