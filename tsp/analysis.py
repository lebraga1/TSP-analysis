
"""Features geométricas e topológicas para análise de sensibilidade."""
import math

from .algorithms import _convex_hull, _networkx_mst


def instance_features(points, dist):
    """Calcula características geométricas e topológicas da instância."""
    n = len(points)

    if n == 0:
        return {
            "n": 0,
            "bounding_box_width": 0,
            "bounding_box_height": 0,
            "aspect_ratio": None,
            "convex_hull_count": 0,
            "convex_hull_ratio": 0,
            "spatial_grid_entropy_bits": 0,
            "normalized_entropy": 0,
            "occupied_cells": 0,
            "mst_cost": 0,
            "mst_max_degree": 0,
            "mst_mean_edge": 0,
            "mst_edge_cv": 0,
            "nearest_neighbor_mean": 0,
            "nearest_neighbor_cv": 0,
        }

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    width = max_x - min_x
    height = max_y - min_y

    small, large = sorted((width, height))

    aspect = large / small if small > 0 else None

    hull_count = len(_convex_hull(points))

    # Distância de cada ponto até seu vizinho mais próximo.
    nearest = []

    for i in range(n):
        values = [
            dist[i][j]
            for j in range(n)
            if j != i
        ]

        nearest.append(min(values) if values else 0)

    mean_nn = sum(nearest) / n
    variance_nn = sum(
        (value - mean_nn) ** 2
        for value in nearest
    ) / n

    cv_nn = (
        math.sqrt(variance_nn) / mean_nn
        if mean_nn else 0
    )

    # Características da árvore geradora mínima.
    edges, mst_cost = _networkx_mst(range(n), dist)

    degrees = [0] * n
    mst_lengths = []

    for u, v, weight in edges:
        degrees[u] += 1
        degrees[v] += 1
        mst_lengths.append(weight)

    mean_mst = (
        sum(mst_lengths) / len(mst_lengths)
        if mst_lengths else 0
    )

    variance_mst = (
        sum((value - mean_mst) ** 2 for value in mst_lengths)
        / len(mst_lengths)
        if mst_lengths else 0
    )

    cv_mst = (
        math.sqrt(variance_mst) / mean_mst
        if mean_mst else 0
    )

    # Entropia em uma grade regular 4x4.
    bins = [0] * 16

    for x, y in points:
        bx = (
            min(3, int(4 * (x - min_x) / width))
            if width else 0
        )

        by = (
            min(3, int(4 * (y - min_y) / height))
            if height else 0
        )

        bins[by * 4 + bx] += 1

    entropy = 0.0

    for count in bins:
        if count:
            probability = count / n
            entropy -= probability * math.log(probability, 2)

    return {
        "n": n,
        "bounding_box_width": width,
        "bounding_box_height": height,
        "aspect_ratio": aspect,
        "convex_hull_count": hull_count,
        "convex_hull_ratio": hull_count / n,
        "spatial_grid_entropy_bits": entropy,
        "normalized_entropy": entropy / 4,
        "occupied_cells": sum(
            1 for count in bins if count > 0
        ),
        "mst_cost": mst_cost,
        "mst_max_degree": max(degrees, default=0),
        "mst_mean_edge": mean_mst,
        "mst_edge_cv": cv_mst,
        "nearest_neighbor_mean": mean_nn,
        "nearest_neighbor_cv": cv_nn,
    }

