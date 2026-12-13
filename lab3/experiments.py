import argparse
import csv
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .core import Problem, exact_front, run, validate


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def solution(problem, mask, value):
    sites = [problem.data["nodes"][c["node"]]["name"] for bit, c in zip(mask, problem.data["candidates"]) if bit]
    return dict(covered=int(problem.n - value[0]), cost=int(value[1]), robust=int(problem.n - value[2]),
                sensors=int(np.sum(mask)), nodes=",".join(sites), vector=json.dumps(mask.tolist()))


def representatives(problem, population, values):
    cheap = min((i for i in range(len(values)) if problem.n - values[i, 0] >= .75 * problem.n),
                key=lambda i: values[i, 1])
    balanced = int(np.argmin(np.linalg.norm(values / problem.scale, axis=1)))
    reliable = min(range(len(values)), key=lambda i: (values[i, 2], values[i, 0], values[i, 1]))
    if len({cheap, balanced, reliable}) != 3:
        raise ValueError("Не получилось выбрать три разных характерных решения")
    return [dict(name=name, **solution(problem, population[i], values[i]))
            for name, i in [("Дешёвое", cheap), ("Сбалансированное", balanced), ("Надёжное", reliable)]]


def draw_graph(ax, problem, mask, title):
    data = problem.data
    xy = np.array([[n["x"], -n["y"]] for n in data["nodes"]])
    for a, b in data["edges"]:
        ax.plot(xy[[a, b], 0], xy[[a, b], 1], color=".75", linewidth=1, zorder=0)
    counts = np.asarray(mask) @ problem.coverage
    colors = np.where(counts == 0, "#eeeeee", np.where(counts == 1, "#a9cee8", "#90c69d"))
    ax.scatter(xy[:, 0], xy[:, 1], c=colors, s=320, edgecolors=".5", zorder=1)
    candidate_nodes = np.array([c["node"] for c in data["candidates"]])
    selected = candidate_nodes[np.asarray(mask, dtype=bool)]
    ax.scatter(xy[selected, 0], xy[selected, 1], s=370, facecolors="none", edgecolors="#cc4433", linewidths=2, zorder=2)
    for i, (x, y) in enumerate(xy):
        ax.text(x, y, data["nodes"][i]["name"], ha="center", va="center", fontsize=8)
    ax.set(title=title, aspect="equal", xlim=(-.5, 5.5), ylim=(-3.5, .5))
    ax.axis("off")


def main():
    parser = argparse.ArgumentParser(description="Размещение датчиков: NSGA-II и взвешенная сумма")
    parser.add_argument("--config", type=Path, default=Path("lab3/config.json"))
    parser.add_argument("--data", type=Path, default=Path("lab3/data.json"))
    parser.add_argument("--output", type=Path, default=Path("lab3/results"))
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
    reference_population, reference = exact_front(problem)
    reference_set = set(map(tuple, reference))
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "config.json", config)
    write_json(args.output / "data.json", data)
    write_json(args.output / "environment.json", dict(python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__))
    write_csv(args.output / "reference.csv", [solution(problem, x, f) for x, f in zip(reference_population, reference)])
    methods = ["nsga2", *config["weights"]]
    all_results, rows, histories, fronts, summaries = {}, [], [], [], []
    for method in methods:
        results = [run(problem, config, seed, method, reference) for seed in config["seeds"]]
        all_results[method] = results
        for seed, result in zip(config["seeds"], results):
            matches = len(set(map(tuple, result["values"])) & reference_set)
            rows.append(dict(method=method, seed=seed, igd=result["history"][-1][2], front_size=len(result["values"]),
                             exact_matches=matches, recall=matches / len(reference),
                             global_pareto_fraction=matches / len(result["values"]),
                             evaluations=result["evaluations"], seconds=result["seconds"]))
            histories.extend(dict(method=method, seed=seed, generation=g, evaluations=e, igd=v, front_size=n)
                             for g, e, v, n in result["history"])
            fronts.extend(dict(method=method, seed=seed, **solution(problem, x, f))
                          for x, f in zip(result["population"], result["values"]))
        group = [r for r in rows if r["method"] == method]
        values = np.array([r["igd"] for r in group])
        summaries.append(dict(method=method, runs=len(values), best=values.min(), mean=values.mean(), median=np.median(values),
                              std=values.std(ddof=1) if len(values) > 1 else 0., worst=values.max(),
                              mean_front_size=np.mean([r["front_size"] for r in group]),
                              mean_recall=np.mean([r["recall"] for r in group]),
                              mean_global_pareto_fraction=np.mean([r["global_pareto_fraction"] for r in group]),
                              mean_seconds=np.mean([r["seconds"] for r in group]), evaluations=config["budget"]))
        print(f"{method}: n={len(values)}, IGD={values.mean():.6g}, recall={summaries[-1]['mean_recall']:.1%}", flush=True)
    write_csv(args.output / "runs.csv", rows)
    write_csv(args.output / "fronts.csv", fronts)
    write_csv(args.output / "history.csv", histories)
    write_csv(args.output / "summary.csv", summaries)
    seed = config["representative_seed"]
    index = config["seeds"].index(seed)
    representative = all_results["nsga2"][index]
    chosen = representatives(problem, representative["population"], representative["values"])
    write_csv(args.output / "representatives.csv", [dict(method="nsga2", seed=seed, **r) for r in chosen])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (a, b, xlabel, ylabel) in zip(axes, [(1, 0, "Стоимость", "Покрыто вершин"),
                                               (1, 2, "Стоимость", "Покрыто после худшего отказа"),
                                               (0, 2, "Покрыто вершин", "Покрыто после худшего отказа")]):
        physical = reference.copy()
        physical[:, [0, 2]] = problem.n - physical[:, [0, 2]]
        ax.scatter(physical[:, a], physical[:, b], s=65, facecolors="none", edgecolors=".55", label="Точный фронт")
        for j, method in enumerate(methods):
            values = all_results[method][index]["values"].copy()
            values[:, [0, 2]] = problem.n - values[:, [0, 2]]
            ax.scatter(values[:, a], values[:, b], s=22 if method == "nsga2" else 65,
                       marker=["o", "X", "s", "^"][j], label=method)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Проекции фронтов, seed={seed}; без объединения разных запусков")
    fig.tight_layout()
    fig.savefig(args.output / "fronts.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    for method in methods:
        h = np.array([r["history"] for r in all_results[method]])
        y = h[:, :, 2]
        line, = ax.plot(h[0, :, 1], y.mean(axis=0), label=method)
        ax.fill_between(h[0, :, 1], y.min(axis=0), y.max(axis=0), color=line.get_color(), alpha=.12)
    ax.set(xlabel="Число оценок", ylabel="IGD (меньше — лучше)", title=f"Среднее и диапазон по {len(config['seeds'])} запускам")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(args.output / "convergence.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot([[r["igd"] for r in rows if r["method"] == method] for method in methods])
    ax.set_xticks(range(1, len(methods) + 1), methods, rotation=10)
    ax.set(ylabel="Итоговый IGD", title="Распределение качества найденных фронтов")
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(args.output / "distribution.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, r in zip(axes, chosen):
        draw_graph(ax, problem, json.loads(r["vector"]), f"{r['name']}\nпокрытие {r['covered']}/{problem.n}, цена {r['cost']}, отказ {r['robust']}/{problem.n}")
    fig.suptitle("Красное кольцо — датчик; синий — одно покрытие; зелёный — несколько; серый — нет покрытия", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.output / "placements.png", dpi=160)
    plt.close(fig)
    lines = ["# Результаты экспериментов", "", f"На метод: {len(config['seeds'])} запусков по {config['budget']} оценок. Точный фронт: {len(reference)} различных векторов критериев.", "",
             "IGD рассчитан по нормированным критериям. Меньше — лучше. Стандартное отклонение выборочное.", "",
             "| Метод | Лучший IGD | Средний | Медиана | Ст. откл. | Худший | Размер фронта, среднее | Доля точного фронта | Время, с |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        lines.append(f"| {s['method']} | {s['best']:.6f} | {s['mean']:.6f} | {s['median']:.6f} | {s['std']:.6f} | {s['worst']:.6f} | {s['mean_front_size']:.1f} | {s['mean_recall']:.1%} | {s['mean_seconds']:.4f} |")
    lines += ["", f"## Характерные решения NSGA-II, seed={seed}", "", "| Решение | Датчиков | Стоимость | Покрыто | Покрыто после отказа | Вершины установки |",
              "|---|---:|---:|---:|---:|---|"]
    for r in chosen:
        lines.append(f"| {r['name']} | {r['sensors']} | {r['cost']} | {r['covered']} | {r['robust']} | {r['nodes']} |")
    lines += ["", "![Проекции фронтов](fronts.png)", "", "![Сходимость](convergence.png)", "", "![Распределение IGD](distribution.png)", "", "![Размещения](placements.png)", ""]
    (args.output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
