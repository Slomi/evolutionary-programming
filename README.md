# Лабораторные работы

**Эволюционное программирование и генетические алгоритмы**
Субботин, группа 507, номер в списке 26. Вариант 9.

## Лабораторная № 1

Минимизация функции Диксона—Прайса в восьмимерном пространстве.
Используются турнирный отбор, BLX-α-кроссовер, гауссовская мутация и элитизм.

### Запуск

Требуется Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m lab1.experiments
```

Выполняются по 20 запусков двух конфигураций ГА и случайного поиска.
Параметры находятся в `lab1/config.json`. Результаты и графики сохраняются
в `lab1/results/`. Повторный запуск перезаписывает эти файлы.

Запуск с конкретным seed:

```bash
python3 -m lab1.experiments --seeds 42 --output /tmp/lab1-test
```

Проверки:

```bash
python3 -m unittest discover -s tests -v
```

### Файлы

- [Отчёт](lab1/REPORT.md)
- [Результаты экспериментов](lab1/results/RESULTS.md)
- [Параметры](lab1/config.json)
- `lab1/core.py` — целевая функция и алгоритмы;
- `lab1/experiments.py` — проведение экспериментов и построение графиков;
- `lab1/results/runs.csv` — результаты запусков, seed и лучшие векторы;
- `lab1/results/history.csv` — сходимость по поколениям;
- `lab1/results/summary.csv` — сводная статистика.

## Лабораторная № 2

Назначение аудиторий занятиям с конфликтами по времени и вместимости.
30 занятий, 6 аудиторий; сравнение штрафов, ремонта и двух операторов мутации.

```bash
python3 -m lab2.experiments
```

По 20 запусков пяти методов, результаты сохраняются в `lab2/results/`.

- [Инструкция](lab2/README.md)
- [Отчёт](lab2/REPORT.md)
- [Результаты экспериментов](lab2/results/RESULTS.md)
- [Лучшее расписание](lab2/results/schedule.csv)

## Лабораторная № 3

Размещение датчиков на графе. Три критерия: покрытие, стоимость
и устойчивость к отказу одного датчика. Сравнение NSGA-II и взвешенной суммы.

```bash
python3 -m lab3.experiments
```

По 20 запусков четырёх методов, результаты сохраняются в `lab3/results/`.

- [Инструкция](lab3/README.md)
- [Отчёт](lab3/REPORT.md)
- [Результаты экспериментов](lab3/results/RESULTS.md)
- [Характерные решения](lab3/results/representatives.csv)

[Задание](https://docs.google.com/document/d/1yAlTbZGFGEu4ww2wHcwsvXlZOYQTkUbYLDp3l8Rfnko/mobilebasic)
