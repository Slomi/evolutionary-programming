"""Кратчайшие пути и максимальный поток."""

from collections import deque

import numpy as np


def shortest_paths(n, edges, blocked=()):
    blocked = {tuple(sorted(e)) for e in blocked}
    distance = np.full((n, n), np.inf)
    np.fill_diagonal(distance, 0)
    for a, b, weight in edges:
        if tuple(sorted((a, b))) not in blocked:
            distance[a, b] = distance[b, a] = min(distance[a, b], weight)
    for k in range(n):
        distance = np.minimum(distance, distance[:, k, None] + distance[None, k, :])
    return distance


def max_served(capacities, demand, reachable, details=False):
    """Максимальный поток: источник → пункты → спрос → сток."""
    k, n = len(capacities), len(demand)
    source, sink = 0, k + n + 1
    graph = [[] for _ in range(sink + 1)]

    def add(a, b, capacity):
        forward = [b, int(capacity), len(graph[b])]
        backward = [a, 0, len(graph[a])]
        graph[a].append(forward)
        graph[b].append(backward)
        return forward

    for i, capacity in enumerate(capacities):
        add(source, 1 + i, capacity)
        if capacity:
            for j in np.flatnonzero(reachable[i]):
                add(1 + i, 1 + k + int(j), demand[j])
    outlets = [add(1 + k + j, sink, d) for j, d in enumerate(demand)]
    total_demand = int(np.sum(demand))
    total = 0
    while True:
        level = [-1] * len(graph)
        level[source] = 0
        queue = deque([source])
        while queue:
            a = queue.popleft()
            for b, capacity, _ in graph[a]:
                if capacity > 0 and level[b] < 0:
                    level[b] = level[a] + 1
                    queue.append(b)
        if level[sink] < 0:
            break
        pointer = [0] * len(graph)

        def send(a, limit):
            if a == sink:
                return limit
            while pointer[a] < len(graph[a]):
                edge = graph[a][pointer[a]]
                b, capacity, reverse = edge
                if capacity > 0 and level[b] == level[a] + 1:
                    flow = send(b, min(limit, capacity))
                    if flow:
                        edge[1] -= flow
                        graph[b][reverse][1] += flow
                        return flow
                pointer[a] += 1
            return 0

        while True:
            flow = send(source, total_demand)
            if not flow:
                break
            total += flow
    if details:
        return total, np.array([int(d) - edge[1] for d, edge in zip(demand, outlets)])
    return total
