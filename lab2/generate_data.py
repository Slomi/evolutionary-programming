import json
from pathlib import Path

import numpy as np


def generate(seed=2026):
    rng = np.random.default_rng(seed)
    capacities = [24, 32, 40, 52, 64, 80]
    rooms = [{"name": str(201 + i), "capacity": c} for i, c in enumerate(capacities)]
    times = ["Пн 09:00", "Пн 10:40", "Вт 09:00", "Вт 10:40", "Ср 09:00", "Ср 10:40"]
    classes = []
    for slot in range(len(times)):
        assigned = rng.choice(len(rooms), size=5, replace=False)
        for room in assigned:
            classes.append({
                "name": f"Занятие {len(classes) + 1:02d}",
                "slot": slot,
                "students": int(rng.integers(max(15, capacities[room] - 18), capacities[room] + 1)),
                "preferred_room": int(rng.integers(len(rooms))),
            })
    return {"seed": seed, "rooms": rooms, "times": times, "classes": classes}


if __name__ == "__main__":
    path = Path(__file__).with_name("data.json")
    path.write_text(json.dumps(generate(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)
