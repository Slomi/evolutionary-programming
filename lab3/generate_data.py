import json
from pathlib import Path

import numpy as np


def generate(seed=2026):
    rng = np.random.default_rng(seed)
    width, height = 6, 4
    nodes = [{"name": str(i + 1), "x": i % width, "y": i // width} for i in range(width * height)]
    edges = []
    for y in range(height):
        for x in range(width):
            i = y * width + x
            if x + 1 < width:
                edges.append([i, i + 1])
            if y + 1 < height:
                edges.append([i, i + width])
            if x + 1 < width and y + 1 < height and rng.random() < .35:
                edges.append([i, i + width + 1] if rng.random() < .5 else [i + 1, i + width])
    candidates = [{"node": i, "cost": int(rng.integers(8, 26))}
                  for i, n in enumerate(nodes) if (n["x"] + n["y"]) % 2 == 0]
    return dict(seed=seed, nodes=nodes, edges=edges, candidates=candidates)


if __name__ == "__main__":
    path = Path(__file__).with_name("data.json")
    path.write_text(json.dumps(generate(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)
