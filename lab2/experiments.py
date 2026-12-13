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


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def examples(problem, optimum):
    other = problem.repair(np.random.default_rng(42).integers(problem.m, size=problem.n))
    wrong_capacity = None
    for group in problem.groups:
        for i in group:
            for j in group:
                x = optimum.copy()
                x[i], x[j] = x[j], x[i]
                _, _, cap, clash = problem.evaluate(x[None, :], 10000)
                if cap[0] and not clash[0]:
                    wrong_capacity = x
                    break
            if wrong_capacity is not None:
                break
        if wrong_capacity is not None:
            break
    if wrong_capacity is None:
        raise ValueError("Не найден пример нарушения вместимости")
    group = problem.groups[0]
    i, j = sorted(group[:2], key=lambda k: problem.size[k])
    conflict = optimum.copy()
    conflict[i] = optimum[j]
    result = []
    for name, vector in [("Допустимое 1", optimum), ("Допустимое 2", other),
                         ("Нарушение вместимости", wrong_capacity), ("Конфликт аудиторий", conflict)]:
        _, cost, cap, clash = problem.evaluate(vector[None, :], 10000)
        result.append(dict(name=name, vector=vector.tolist(), cost=int(cost[0]), capacity_errors=int(cap[0]), conflicts=int(clash[0])))
    return result


def main():
    parser = argparse.ArgumentParser(description="Эксперименты для лабораторной № 2")
    parser.add_argument("--config", type=Path, default=Path("lab2/config.json"))
    parser.add_argument("--data", type=Path, default=Path("lab2/data.json"))
    parser.add_argument("--output", type=Path, default=Path("lab2/results"))
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    data = json.loads(args.data.read_text(encoding="utf-8"))
    if args.seeds is not None:
        config["seeds"] = args.seeds
    validate(config)
    problem = Problem(data, config["preference_cost"])
    exact_cost, exact_vector = problem.exact()
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "config.json", config)
    write_json(args.output / "data.json", data)
    write_json(args.output / "environment.json", dict(python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__))
    write_json(args.output / "exact.json", dict(cost=exact_cost, vector=exact_vector.tolist()))
    write_json(args.output / "examples.json", examples(problem, exact_vector))
    methods = [(f"{h}_{m}", h, m, False) for h in ("penalty", "repair") for m in ("reset", "swap")]
    methods.append(("random_repair", "repair", "reset", True))
    rows, histories, summaries, all_results = [], [], [], {}
    for name, handling, operator, random_search in methods:
        results = [run(problem, config, seed, handling, operator, random_search) for seed in config["seeds"]]
        all_results[name] = results
        for seed, result in zip(config["seeds"], results):
            rows.append(dict(method=name, seed=seed, **{k: v for k, v in result.items() if k not in ("vector", "history")},
                             vector=json.dumps(result["vector"])))
            histories.extend(dict(method=name, seed=seed, generation=g, evaluations=e, score=s, feasible_fraction=f)
                             for g, e, s, f in result["history"])
        feasible = [r for r in results if r["capacity_errors"] + r["conflicts"] == 0]
        values = np.array([r["cost"] for r in feasible])
        summaries.append(dict(method=name, runs=len(results), feasible_runs=len(feasible),
                              success_rate=len(feasible) / len(results),
                              best=int(values.min()) if len(values) else "",
                              mean=float(values.mean()) if len(values) else "",
                              median=float(np.median(values)) if len(values) else "",
                              std=float(values.std(ddof=1)) if len(values) > 1 else (0 if len(values) else ""),
                              worst=int(values.max()) if len(values) else "",
                              optimum_hits=int(np.sum(values == exact_cost)),
                              mean_score=float(np.mean([r["score"] for r in results])),
                              mean_seconds=float(np.mean([r["seconds"] for r in results])),
                              final_feasible_fraction=float(np.mean([r["final_feasible_fraction"] for r in results])),
                              evaluations=config["budget"]))
        print(f"{name}: feasible={len(feasible)}/{len(results)}, mean={summaries[-1]['mean']}, optimum={exact_cost}", flush=True)
    write_csv(args.output / "runs.csv", rows)
    write_csv(args.output / "history.csv", histories)
    write_csv(args.output / "summary.csv", summaries)
    for column, filename, ylabel in [(2, "convergence.png", "Лучшее F = стоимость + штраф (лог. шкала)"),
                                     (3, "feasibility.png", "Доля допустимых особей в популяции")]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for name, _, _, _ in methods:
            h = np.array([r["history"] for r in all_results[name]])
            y = h[:, :, column]
            line, = ax.plot(h[0, :, 1], y.mean(axis=0), label=name)
            if column == 2:
                ax.fill_between(h[0, :, 1], y.min(axis=0), y.max(axis=0), alpha=.1, color=line.get_color())
        ax.set(xlabel="Число оценок функции", ylabel=ylabel)
        if column == 2:
            ax.set_yscale("log")
            ax.axhline(exact_cost, color="black", linestyle="--", label=f"Точный минимум: {exact_cost}")
        else:
            ax.set_ylim(-.03, 1.03)
        ax.set_title(f"Назначение аудиторий; среднее по {len(config['seeds'])} запускам")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.output / filename, dpi=150)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    distributions, labels = [], []
    for name, _, _, _ in methods:
        values = [r["cost"] for r in all_results[name] if not r["capacity_errors"] + r["conflicts"]]
        if values:
            distributions.append(values)
            labels.append(name)
    ax.boxplot(distributions)
    ax.set_xticks(range(1, len(labels) + 1), labels, rotation=10)
    ax.axhline(exact_cost, color="black", linestyle="--", label="Точный минимум")
    ax.set(ylabel="Стоимость допустимого решения", title="Итоговые результаты")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(args.output / "distribution.png", dpi=150)
    plt.close(fig)
    best = min((r for r in rows if not r["capacity_errors"] + r["conflicts"]), key=lambda r: r["cost"])
    vector = json.loads(best["vector"])
    schedule = [dict(lesson=c["name"], time=data["times"][c["slot"]], students=c["students"],
                     room=data["rooms"][vector[i]]["name"], capacity=int(problem.capacity[vector[i]]),
                     preferred_room=data["rooms"][c["preferred_room"]]["name"], cost=int(problem.costs[i, vector[i]]))
                for i, c in enumerate(data["classes"])]
    write_csv(args.output / "schedule.csv", schedule)
    cells = [["—"] * len(data["times"]) for _ in data["rooms"]]
    for i, c in enumerate(data["classes"]):
        cells[vector[i]][c["slot"]] = f"{c['name']}\n{c['students']} чел."
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axis("off")
    table = ax.table(cellText=cells, rowLabels=[f"Ауд. {r['name']}\n{r['capacity']} мест" for r in data["rooms"]],
                     colLabels=data["times"], cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 3.2)
    ax.set_title(f"Лучшее расписание: {best['method']}, seed={best['seed']}, стоимость={best['cost']}", pad=20)
    fig.tight_layout()
    fig.savefig(args.output / "schedule.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    lines = ["# Результаты экспериментов", "", f"На метод: {len(config['seeds'])} запусков, по {config['budget']} оценок. Точный минимум стоимости: {exact_cost}.", "",
             "Статистика стоимости рассчитана только по допустимым итоговым решениям; стандартное отклонение выборочное.", "",
             "| Метод | Допустимых запусков | Лучшее | Среднее | Медиана | Ст. откл. | Худшее | Найден оптимум | Время, с |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        nums = [f"{s[k]:.4f}" if s[k] != "" else "—" for k in ("best", "mean", "median", "std", "worst")]
        lines.append(f"| {s['method']} | {s['feasible_runs']}/{s['runs']} | " + " | ".join(nums) + f" | {s['optimum_hits']} | {s['mean_seconds']:.4f} |")
    lines += ["", f"Лучшее расписание: `{best['method']}`, seed={best['seed']}, стоимость={best['cost']}.", "", "![Сходимость](convergence.png)",
              "", "![Допустимость](feasibility.png)", "", "![Результаты](distribution.png)", "", "![Расписание](schedule.png)", ""]
    (args.output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
