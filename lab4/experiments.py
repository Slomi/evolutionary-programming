import argparse
import csv
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .core import Problem, run, validate
from .network import max_served


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw_map(ax, problem, vector, scenario, title):
    data = problem.data
    x = np.asarray(vector)
    capacity = problem.capacities[x].copy()
    road, failed = 0, None
    if 1 <= scenario <= problem.k:
        failed = scenario - 1
        capacity[failed] = 0
    elif scenario > problem.k:
        road = scenario - problem.k
    total, served = max_served(capacity, problem.demand, problem.reach[road][x], details=True)
    xy = np.array([[n["x"], -n["y"]] for n in data["nodes"]])
    for a, b, weight in data["edges"]:
        blocked = road and set((a, b)) == set(problem.failure_edges[road - 1])
        ax.plot(xy[[a, b], 0], xy[[a, b], 1], color="#c43b32" if blocked else ".75",
                linestyle="--" if blocked else "-", linewidth=2 if blocked else .8, zorder=0)
    fraction = served / np.maximum(problem.demand, 1)
    ax.scatter(xy[:, 0], xy[:, 1], c=fraction, vmin=0, vmax=1, cmap="YlGnBu", s=330, edgecolors=".5", zorder=1)
    sites = problem.sites[x]
    ax.scatter(xy[sites, 0], xy[sites, 1], s=400, facecolors="none", edgecolors="#d34a2f", linewidths=2, zorder=2)
    if failed is not None:
        node = sites[failed]
        ax.scatter([xy[node, 0]], [xy[node, 1]], marker="x", color="black", s=450, linewidths=2, zorder=4)
    for i, (a, b) in enumerate(xy):
        ax.text(a, b, f"{data['nodes'][i]['name']}\n{served[i]}/{problem.demand[i]}", ha="center", va="center", fontsize=6,
                color="white" if fraction[i] > .7 else "black")
    ax.set(title=f"{title}\nОбслужено {total}/{problem.total_demand}", aspect="equal", xlim=(-.6, 5.6), ylim=(-5.6, .6))
    ax.axis("off")


def main():
    parser = argparse.ArgumentParser(description="Размещение инфраструктуры с анализом отказов")
    parser.add_argument("--config", type=Path, default=Path("lab4/config.json"))
    parser.add_argument("--data", type=Path, default=Path("lab4/data.json"))
    parser.add_argument("--output", type=Path, default=Path("lab4/results"))
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    data = json.loads(args.data.read_text(encoding="utf-8"))
    if args.seeds is not None:
        config["seeds"] = args.seeds
    validate(config)
    if config["representative_seed"] not in config["seeds"]:
        config["representative_seed"] = config["seeds"][0]
    problem = Problem(data)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "config.json", config)
    write_json(args.output / "data.json", data)
    write_json(args.output / "environment.json", dict(python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__))
    methods = ["ga", "memetic"]
    results, rows, histories, scenarios, summaries = {}, [], [], [], []
    for method in methods:
        results[method] = []
        for i, seed in enumerate(config["seeds"]):
            result = run(problem, config, seed, method)
            results[method].append(result)
            vector = np.array(result["vector"])
            names, flows = problem.scenario_flows(vector)
            stress = problem.stress(vector)
            row = dict(method=method, seed=seed, **{k: v for k, v in result.items() if k not in ("vector", "history")},
                       stress_worst=min((r["served"] for r in stress), default=result["worst"]),
                       analysis_flow_calls=len(flows) + len(stress),
                       nodes=",".join(data["nodes"][problem.sites[j]]["name"] for j in vector), vector=json.dumps(result["vector"]))
            rows.append(row)
            histories.extend(dict(method=method, seed=seed, evaluations=e, score=s, worst=w, nominal=n)
                             for e, s, w, n in result["history"])
            scenarios.extend(dict(method=method, seed=seed, kind="search", scenario=name, served=flow)
                             for name, flow in zip(names, flows))
            scenarios.extend(dict(method=method, seed=seed, kind="stress", **r) for r in stress)
            if (i + 1) % 5 == 0 or i + 1 == len(config["seeds"]):
                print(f"{method}: {i + 1}/{len(config['seeds'])} запусков", flush=True)
        group = [r for r in rows if r["method"] == method]
        values = np.array([r["worst"] for r in group])
        summaries.append(dict(method=method, runs=len(values), best=values.max(), mean=values.mean(), median=np.median(values),
                              std=values.std(ddof=1) if len(values) > 1 else 0., worst=values.min(),
                              mean_nominal=np.mean([r["nominal"] for r in group]), mean_cost=np.mean([r["cost"] for r in group]),
                              mean_score=np.mean([r["score"] for r in group]),
                              mean_stress=np.mean([r["stress_worst"] for r in group]),
                              mean_seconds=np.mean([r["seconds"] for r in group]),
                              mean_local_evaluations=np.mean([r["local_evaluations"] for r in group]),
                              evaluations=config["budget"], flow_calls=config["budget"] * problem.scenario_count))
    write_csv(args.output / "runs.csv", rows)
    write_csv(args.output / "history.csv", histories)
    write_csv(args.output / "scenarios.csv", scenarios)
    write_csv(args.output / "summary.csv", summaries)
    paired = []
    for seed in config["seeds"]:
        a = next(r for r in rows if r["method"] == "ga" and r["seed"] == seed)
        b = next(r for r in rows if r["method"] == "memetic" and r["seed"] == seed)
        paired.append(dict(seed=seed, ga_score=a["score"], memetic_score=b["score"],
                           memetic_gain_worst=b["worst"] - a["worst"],
                           outcome="win" if b["score"] < a["score"] else "tie" if b["score"] == a["score"] else "loss"))
    write_csv(args.output / "paired.csv", paired)
    fig, ax = plt.subplots(figsize=(9, 5))
    for method in methods:
        h = np.array([r["history"] for r in results[method]])
        y = 100 * h[:, :, 2] / problem.total_demand
        line, = ax.plot(h[0, :, 0], y.mean(axis=0), label=method)
        ax.fill_between(h[0, :, 0], y.min(axis=0), y.max(axis=0), alpha=.15, color=line.get_color())
    ax.set(xlabel="Полные оценки размещения (локальный поиск включён)", ylabel="Обслужено при худшем одиночном отказе, %",
           title=f"Среднее и диапазон по {len(config['seeds'])} запускам")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(args.output / "convergence.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot([[r["worst"] for r in rows if r["method"] == m] for m in methods])
    ax.set_xticks([1, 2], methods)
    ax.set(ylabel="Обслуженный спрос, худший одиночный отказ", title="Итоговые результаты")
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(args.output / "distribution.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(methods))
    for shift, key, label in [(-.25, "nominal", "Без отказов"), (0, "worst", "Худший одиночный отказ"), (.25, "stress_worst", "Стресс-проверка")]:
        values = [[r[key] for r in rows if r["method"] == m] for m in methods]
        mean = [np.mean(v) for v in values]
        ax.bar(x + shift, mean, width=.25, label=label)
    ax.set_xticks(x, methods)
    ax.set(ylabel="Обслуженный спрос, среднее", title=f"Нормальная работа и отказы; полный спрос {problem.total_demand}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output / "failures.png", dpi=150)
    plt.close(fig)
    index = config["seeds"].index(config["representative_seed"])
    fig, axes = plt.subplots(2, 2, figsize=(11, 12))
    representatives = []
    for row, method in enumerate(methods):
        r = results[method][index]
        names, flows = problem.scenario_flows(np.array(r["vector"]))
        worst = int(np.argmin(flows))
        draw_map(axes[row, 0], problem, r["vector"], 0, f"{method}, без отказов")
        draw_map(axes[row, 1], problem, r["vector"], worst, f"{method}, {names[worst]}")
        representatives.append(next(r for r in rows if r["method"] == method and r["seed"] == config["representative_seed"]))
    write_csv(args.output / "placements.csv", representatives)
    fig.suptitle(f"Seed={config['representative_seed']}. Кольцо — пункт; крест — отказ. Под номером: обслужено / спрос", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.output / "placements.png", dpi=150)
    plt.close(fig)
    lines = ["# Результаты экспериментов", "", f"На метод: {len(config['seeds'])} запусков, по {config['budget']} оценок; каждая оценка — {problem.scenario_count} расчётов потока.", "",
             f"Полный спрос: {problem.total_demand}. В таблице — обслуживание при худшем одиночном отказе; больше — лучше.", "",
             "| Метод | Лучшее | Среднее | Медиана | Ст. откл. | Худшее | Без отказов, среднее | Стресс, среднее | Время, с |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        lines.append(f"| {s['method']} | {s['best']} | {s['mean']:.3f} | {s['median']:.3f} | {s['std']:.3f} | {s['worst']} | {s['mean_nominal']:.3f} | {s['mean_stress']:.3f} | {s['mean_seconds']:.4f} |")
    counts = {o: sum(r["outcome"] == o for r in paired) for o in ("win", "tie", "loss")}
    lines += ["", f"Меметический ГА по полной целевой функции: побед {counts['win']}, ничьих {counts['tie']}, проигрышей {counts['loss']}.", "",
              "Стресс-проверка выполняется после поиска и не участвует в выборе решения. Стандартное отклонение выборочное.", "",
              "![Сходимость](convergence.png)", "", "![Распределение](distribution.png)", "", "![Отказы](failures.png)", "", "![Размещения](placements.png)", ""]
    (args.output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
