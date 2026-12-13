import json
from pathlib import Path

import numpy as np


def generate(seed=2026):
    rng = np.random.default_rng(seed)
    width = 6
    nodes = [{"name": str(i + 1), "x": i % width, "y": i // width,
              "demand": int(rng.integers(2, 8))} for i in range(width * width)]
    edges = []
    for y in range(width):
        for x in range(width):
            i = y * width + x
            if x + 1 < width and (x != 2 or y in (1, 4)):
                edges.append([i, i + 1, int(rng.integers(1, 4))])
            if y + 1 < width:
                edges.append([i, i + width, int(rng.integers(1, 4))])
    sites = sorted(rng.choice(len(nodes), size=20, replace=False).tolist())
    candidates = [{"node": i, "capacity": int(rng.integers(28, 47)),
                   "cost": int(rng.integers(12, 29))} for i in sites]
    return dict(seed=seed, nodes=nodes, edges=edges, candidates=candidates,
                facility_count=5, installation_budget=100, service_radius=5,
                failure_edges=[[8, 9], [26, 27]])


if __name__ == "__main__":
    path = Path(__file__).with_name("data.json")
    path.write_text(json.dumps(generate(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)
