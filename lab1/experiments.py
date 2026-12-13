"""Воспроизводимая серия запусков: python3 -m lab1.experiments."""

import argparse
import csv
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .core import optimum, run, validate


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("lab1/config.json"))
    parser.add_argument("--seeds", type=int, nargs="+", help="Переопределить список seed")
    parser.add_argument("--output", type=Path, default=Path("lab1/results"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.seeds is not None:
        config["seeds"] = args.seeds
    d = validate(config)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    environment = {"python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__, "platform": platform.platform()}
    (args.output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    methods = [(c["name"], c["sigma_fraction"]) for c in config["configurations"]] + [("random", None)]
    rows, histories, summaries, all_results = [], [], [], {}
    for name, sigma in methods:
        results = [run(config, seed, sigma) for seed in config["seeds"]]
        all_results[name] = results
        for seed, result in zip(config["seeds"], results):
            rows.append(dict(method=name, seed=seed, best=result.best, evaluations=result.evaluations, seconds=result.seconds,
                             **{f"x{i+1}": float(x) for i, x in enumerate(result.vector)}))
            histories.extend(dict(method=name, seed=seed, generation=g, evaluations=e, best=b) for g, e, b in result.history)
        values = np.array([r.best for r in results])
        summaries.append(dict(method=name, runs=len(values), best=values.min(), mean=values.mean(), median=np.median(values),
                              std=values.std(ddof=1) if len(values) > 1 else 0., worst=values.max(),
                              success_fraction=float(np.mean(values < 1e-3)), mean_seconds=np.mean([r.seconds for r in results]),
                              evaluations=config["budget"]))
        print(f"{name}: n={len(values)}, mean={values.mean():.6g}, min={values.min():.6g}, max={values.max():.6g}", flush=True)
    write_csv(args.output / "runs.csv", rows)
    write_csv(args.output / "history.csv", histories)
    write_csv(args.output / "summary.csv", summaries)
    for axis, filename, xlabel in [(0, "convergence.png", "Поколение (последнее может быть неполным)"), (1, "budget.png", "Число вычислений функции")]:
        fig, ax = plt.subplots(figsize=(9, 5.2))
        for name, _ in methods:
            results = all_results[name]
            x = np.array(results[0].history)[:, axis]
            y = np.array([[h[2] for h in r.history] for r in results])
            line, = ax.plot(x, y.mean(axis=0), label=name)
            ax.fill_between(x, y.min(axis=0), y.max(axis=0), color=line.get_color(), alpha=.18)
        ax.set(xlabel=xlabel, ylabel="Лучшее найденное f(x), логарифмическая шкала", yscale="log")
        ax.set_title(f"Диксон—Прайс, d={d}; среднее и диапазон min–max, n={len(config['seeds'])}")
        ax.legend()
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(args.output / filename, dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.boxplot([[r.best for r in all_results[name]] for name, _ in methods])
    ax.set_xticks(range(1, len(methods) + 1), [name for name, _ in methods])
    ax.set(yscale="log", ylabel="Итоговое f(x)", title="Распределение результатов независимых запусков")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(args.output / "distribution.png", dpi=160)
    plt.close(fig)
    lines = ["# Результаты экспериментов", "", f"На метод: {len(config['seeds'])} запусков; бюджет: {config['budget']} оценок на запуск.", "",
             "Стандартное отклонение выборочное (ddof=1); успех: f(x) < 0.001. При единственном запуске std условно 0, выводы об устойчивости не делаются.", "",
             "| Метод | Лучшее | Среднее | Медиана | Ст. откл. | Худшее | Доля успехов | Среднее время, с |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        lines.append(f"| {s['method']} | {s['best']:.6g} | {s['mean']:.6g} | {s['median']:.6g} | {s['std']:.6g} | {s['worst']:.6g} | {s['success_fraction']:.0%} | {s['mean_seconds']:.4f} |")
    lines += ["", "## Лучшие решения", "", f"Один теоретический минимум: `{optimum(d).tolist()}`, f(x*) = 0.", ""]
    for name, _ in methods:
        index = min(range(len(all_results[name])), key=lambda i: all_results[name][i].best)
        best = all_results[name][index]
        lines += [f"- {name}: seed={config['seeds'][index]}, f={best.best:.10g}; x=`{best.vector.tolist()}`."]
    lines += ["", "![Сходимость](convergence.png)", "", "![Равный бюджет](budget.png)", "", "![Распределение](distribution.png)", ""]
    (args.output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
