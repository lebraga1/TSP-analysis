
"""Algoritmos de resolução para o Problema do Caixeiro Viajante."""
from __future__ import annotations

import math
import time
import tracemalloc

import networkx as nx


def _profile_call(fn):
    """Executa uma função e mede tempo e pico de memória Python.

    Se o tracemalloc já estiver ativo, não reinicia nem reseta o pico
    global. Isso evita que uma medição interna apague o pico da execução
    externa, como acontece no profiling do Branch-and-Bound.
    """
    tracing_before = tracemalloc.is_tracing()

    if not tracing_before:
        tracemalloc.start()
        tracemalloc.reset_peak()

    t0 = time.perf_counter()

    try:
        result = fn()
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        return result, elapsed, peak

    finally:
        if not tracing_before:
            tracemalloc.stop()


def tour_cost(tour, dist):
    """Calcula o custo de uma rota, incluindo a volta ao início."""
    if not tour:
        return math.inf

    return sum(
        dist[tour[i]][tour[(i + 1) % len(tour)]]
        for i in range(len(tour))
    )


def validate_tour(tour, n):
    """Verifica se a rota é uma permutação dos vértices 0..n-1."""
    if len(tour) != n or set(tour) != set(range(n)):
        raise ValueError(
            "A rota deve ser uma permutação dos vértices 0..n-1."
        )


def trivial_tour(n):
    """Retorna uma rota na ordem original dos vértices."""
    return list(range(n))


def nearest_neighbor(dist, start=0):
    """Heurística do vizinho mais próximo."""
    n = len(dist)

    if n == 0:
        return []

    if not 0 <= start < n:
        raise ValueError("Vértice inicial inválido.")

    unvisited = set(range(n))
    unvisited.remove(start)
    route = [start]

    while unvisited:
        current = route[-1]

        nxt = min(
            unvisited,
            key=lambda v: (dist[current][v], v),
        )

        route.append(nxt)
        unvisited.remove(nxt)

    return route


def _convex_hull(points):
    """Monotonic chain; retorna os índices dos pontos do fecho convexo."""
    ordered = sorted(
        range(len(points)),
        key=lambda i: (points[i][0], points[i][1], i),
    )

    if len(ordered) <= 1:
        return ordered

    def cross(o, a, b):
        return (
            (points[a][0] - points[o][0])
            * (points[b][1] - points[o][1])
            -
            (points[a][1] - points[o][1])
            * (points[b][0] - points[o][0])
        )

    lower = []

    for p in ordered:
        while (
            len(lower) >= 2
            and cross(lower[-2], lower[-1], p) <= 0
        ):
            lower.pop()

        lower.append(p)

    upper = []

    for p in reversed(ordered):
        while (
            len(upper) >= 2
            and cross(upper[-2], upper[-1], p) <= 0
        ):
            upper.pop()

        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    return hull if hull else ordered


def convex_hull_insertion(points, dist):
    """Começa pelo fecho convexo e insere o ponto com menor aumento."""
    n = len(points)

    if n <= 2:
        return list(range(n))

    route = _convex_hull(points)
    remaining = set(range(n)) - set(route)

    while remaining:
        best = None

        for v in remaining:
            for i in range(len(route)):
                a = route[i]
                b = route[(i + 1) % len(route)]

                delta = (
                    dist[a][v]
                    + dist[v][b]
                    - dist[a][b]
                )

                candidate = (delta, v, i)

                if best is None or candidate < best:
                    best = candidate

        _, v, i = best
        route.insert(i + 1, v)
        remaining.remove(v)

    return route


def _build_graph(vertices, dist):
    """Constrói um grafo completo com os vértices informados."""
    graph = nx.Graph()
    vertices = list(vertices)

    graph.add_nodes_from(vertices)

    for i, u in enumerate(vertices):
        for v in vertices[i + 1:]:
            graph.add_edge(u, v, weight=dist[u][v])

    return graph


def _networkx_mst(vertices, dist, stats=None):
    """Calcula a árvore geradora mínima usando Kruskal do NetworkX."""
    vertices = list(vertices)

    if len(vertices) <= 1:
        return [], 0

    graph, build_time, build_memory = _profile_call(
        lambda: _build_graph(vertices, dist)
    )

    tree, mst_time, mst_memory = _profile_call(
        lambda: nx.minimum_spanning_tree(
            graph,
            weight="weight",
            algorithm="kruskal",
        )
    )

    edges = [
        (u, v, data["weight"])
        for u, v, data in tree.edges(data=True)
    ]

    total = sum(weight for _, _, weight in edges)

    if stats is not None:
        stats["mst_graph_build_time"] = (
            stats.get("mst_graph_build_time", 0) + build_time
        )
        stats["mst_algorithm_time"] = (
            stats.get("mst_algorithm_time", 0) + mst_time
        )

        stats["mst_graph_build_peak_memory_bytes"] = max(
            stats.get("mst_graph_build_peak_memory_bytes", 0),
            build_memory,
        )
        stats["mst_algorithm_peak_memory_bytes"] = max(
            stats.get("mst_algorithm_peak_memory_bytes", 0),
            mst_memory,
        )

        stats["mst_calls"] = stats.get("mst_calls", 0) + 1

    return edges, total


def twice_around_tree(dist, start=0, stats=None):
    """Heurística Twice-around-the-tree usando a MST do NetworkX."""
    n = len(dist)

    if n <= 1:
        return list(range(n))

    if not 0 <= start < n:
        raise ValueError("Vértice inicial inválido.")

    mst_stats = {}

    edges, mst_cost = _networkx_mst(
        range(n),
        dist,
        stats=mst_stats,
    )

    adj = [[] for _ in range(n)]

    for u, v, _ in edges:
        adj[u].append(v)
        adj[v].append(u)

    def traversal():
        route = []
        seen = set()

        def dfs(u):
            seen.add(u)
            route.append(u)

            for v in sorted(adj[u]):
                if v not in seen:
                    dfs(v)

        dfs(start)
        return route

    route, traversal_time, traversal_memory = _profile_call(traversal)

    if stats is not None:
        stats.update(mst_stats)
        stats.update({
            "mst_cost": mst_cost,
            "traversal_time": traversal_time,
            "traversal_peak_memory_bytes": traversal_memory,
        })

    return route


def christofides(dist, start=0, stats=None):
    """Algoritmo de Christofides com operações de grafo do NetworkX."""
    n = len(dist)

    if n <= 2:
        return list(range(n))

    if not 0 <= start < n:
        raise ValueError("Vértice inicial inválido.")

    local_stats = {}

    # 1. Árvore geradora mínima.
    mst_edges, mst_cost = _networkx_mst(
        range(n),
        dist,
        stats=local_stats,
    )

    # 2. Identificação dos vértices de grau ímpar e construção do grafo.
    def build_odd_graph():
        graph = nx.Graph()
        graph.add_nodes_from(range(n))
        graph.add_weighted_edges_from(mst_edges)

        odd = [
            v for v in graph.nodes
            if graph.degree(v) % 2 == 1
        ]

        matching_graph = nx.Graph()
        matching_graph.add_nodes_from(odd)

        for i, u in enumerate(odd):
            for v in odd[i + 1:]:
                matching_graph.add_edge(
                    u,
                    v,
                    weight=dist[u][v],
                )

        return odd, matching_graph

    (odd, matching_graph), graph_time, graph_memory = (
        _profile_call(build_odd_graph)
    )

    # 3. Emparelhamento perfeito de peso mínimo.
    matching, matching_time, matching_memory = _profile_call(
        lambda: nx.min_weight_matching(
            matching_graph,
            weight="weight",
        )
    )

    # 4. Construção do multigrafo euleriano.
    def build_multigraph():
        graph = nx.MultiGraph()
        graph.add_nodes_from(range(n))

        for u, v, weight in mst_edges:
            graph.add_edge(u, v, weight=weight)

        for u, v in matching:
            graph.add_edge(u, v, weight=dist[u][v])

        return graph

    multigraph, multigraph_time, multigraph_memory = (
        _profile_call(build_multigraph)
    )

    # 5. Circuito euleriano.
    circuit, euler_time, euler_memory = _profile_call(
        lambda: list(
            nx.eulerian_circuit(
                multigraph,
                source=start,
            )
        )
    )

    # 6. Atalho: remove vértices repetidos.
    def shortcut():
        walk = [start]
        walk.extend(v for _, v in circuit)

        route = []
        seen = set()

        for v in walk:
            if v not in seen:
                route.append(v)
                seen.add(v)

        return route

    route, shortcut_time, shortcut_memory = _profile_call(shortcut)

    if stats is not None:
        stats.update(local_stats)

        stats.update({
            "mst_cost": mst_cost,
            "odd_vertices": len(odd),
            "odd_graph_build_time": graph_time,
            "odd_graph_build_peak_memory_bytes": graph_memory,
            "matching_time": matching_time,
            "matching_peak_memory_bytes": matching_memory,
            "matching_vertices": len(odd),
            "matching_edges": len(matching),
            "multigraph_build_time": multigraph_time,
            "multigraph_build_peak_memory_bytes": multigraph_memory,
            "euler_time": euler_time,
            "euler_peak_memory_bytes": euler_memory,
            "shortcut_time": shortcut_time,
            "shortcut_peak_memory_bytes": shortcut_memory,
        })

    return route


def branch_and_bound(
    dist,
    initial_tour=None,
    time_limit=1800,
    check_interval=1024,
):
    """
    B&B com busca em profundidade e limite inferior baseado em MST.

    Limite inferior:
        MST(unvisited)
        + min(current, unvisited)
        + min(start, unvisited)

    O limite de tempo é verificado antes e depois do cálculo do limite
    inferior. Uma chamada ao NetworkX não pode ser interrompida no meio;
    portanto, uma execução pode ultrapassar o limite pelo tempo de uma
    única operação de MST.
    """
    n = len(dist)

    if time_limit is not None and time_limit < 0:
        raise ValueError("time_limit deve ser maior ou igual a zero.")

    if check_interval < 1:
        raise ValueError("check_interval deve ser pelo menos 1.")

    if n == 0:
        return {
            "route": [],
            "cost": 0,
            "status": "optimal",
            "elapsed": 0.0,
            "expanded": 0,
            "pruned": 0,
            "bound_pruned": 0,
            "candidate_pruned": 0,
            "leaves": 0,
            "max_depth": 0,
            "bound_calls": 0,
            "bound_time": 0.0,
            "mst_time": 0.0,
            "mst_calls": 0,
            "initial_cost": 0,
            "timeout_overshoot_seconds": 0.0,
        }

    if initial_tour is None:
        initial_tour = trivial_tour(n)

    initial_tour = list(initial_tour)
    validate_tour(initial_tour, n)

    best_route = initial_tour[:]
    best_cost = tour_cost(best_route, dist)
    initial_cost = best_cost

    start_time = time.perf_counter()
    deadline = (
        start_time + time_limit
        if time_limit is not None
        else math.inf
    )

    expanded = 0
    pruned = 0
    bound_pruned = 0
    candidate_pruned = 0
    leaves = 0
    max_depth = 0

    bound_calls = 0
    mst_calls = 0

    bound_time = 0.0
    mst_time = 0.0
    mst_graph_build_time = 0.0
    mst_algorithm_time = 0.0

    mst_graph_build_peak_memory_bytes = 0
    mst_algorithm_peak_memory_bytes = 0

    max_bound_time = 0.0
    timed_out = False

    path = [0]
    visited = {0}

    def time_expired():
        return time.perf_counter() >= deadline

    def lower_bound(current):
        nonlocal bound_calls, bound_time, max_bound_time
        nonlocal mst_calls, mst_time
        nonlocal mst_graph_build_time, mst_algorithm_time
        nonlocal mst_graph_build_peak_memory_bytes
        nonlocal mst_algorithm_peak_memory_bytes

        t0 = time.perf_counter()
        bound_calls += 1

        try:
            remaining = [
                v for v in range(n)
                if v not in visited
            ]

            if not remaining:
                return dist[current][0]

            mst_stats = {}

            _, mst_cost = _networkx_mst(
                remaining,
                dist,
                stats=mst_stats,
            )

            build_time = mst_stats.get("mst_graph_build_time", 0)
            algorithm_time = mst_stats.get("mst_algorithm_time", 0)

            mst_graph_build_time += build_time
            mst_algorithm_time += algorithm_time
            mst_time += build_time + algorithm_time

            mst_calls += mst_stats.get("mst_calls", 0)

            mst_graph_build_peak_memory_bytes = max(
                mst_graph_build_peak_memory_bytes,
                mst_stats.get(
                    "mst_graph_build_peak_memory_bytes",
                    0,
                ),
            )

            mst_algorithm_peak_memory_bytes = max(
                mst_algorithm_peak_memory_bytes,
                mst_stats.get(
                    "mst_algorithm_peak_memory_bytes",
                    0,
                ),
            )

            connect_current = min(
                dist[current][v]
                for v in remaining
            )

            connect_start = min(
                dist[0][v]
                for v in remaining
            )

            return (
                mst_cost
                + connect_current
                + connect_start
            )

        finally:
            elapsed = time.perf_counter() - t0
            bound_time += elapsed
            max_bound_time = max(max_bound_time, elapsed)

    def dfs(current, cost):
        nonlocal best_cost, best_route
        nonlocal expanded, pruned
        nonlocal bound_pruned, candidate_pruned
        nonlocal leaves, max_depth, timed_out

        if timed_out:
            return

        expanded += 1
        max_depth = max(max_depth, len(path))

        # A verificação periódica reduz o custo de consultar o relógio
        # em cada nó. Também verificamos antes/depois de cada limite.
        if (
            expanded == 1
            or expanded % check_interval == 0
        ):
            if time_expired():
                timed_out = True
                return

        if len(path) == n:
            leaves += 1
            total = cost + dist[current][0]

            if total < best_cost:
                best_cost = total
                best_route = path[:]

            return

        if time_expired():
            timed_out = True
            return

        lb = lower_bound(current)

        # O cálculo da MST pode consumir tempo. Não continue a busca
        # nem aplique a poda se o limite já tiver sido ultrapassado.
        if time_expired():
            timed_out = True
            return

        if cost + lb >= best_cost:
            pruned += 1
            bound_pruned += 1
            return

        candidates = sorted(
            (v for v in range(n) if v not in visited),
            key=lambda v: (dist[current][v], v),
        )

        for v in candidates:
            if timed_out:
                break

            if time_expired():
                timed_out = True
                break

            new_cost = cost + dist[current][v]

            if new_cost >= best_cost:
                pruned += 1
                candidate_pruned += 1
                continue

            visited.add(v)
            path.append(v)

            dfs(v, new_cost)

            path.pop()
            visited.remove(v)

    if n > 1:
        dfs(0, 0)

    elapsed = time.perf_counter() - start_time

    overshoot = (
        max(0.0, elapsed - time_limit)
        if timed_out and time_limit is not None
        else 0.0
    )

    return {
        "route": best_route,
        "cost": int(best_cost),
        "status": "timeout" if timed_out else "optimal",
        "elapsed": elapsed,
        "expanded": expanded,
        "pruned": pruned,
        "bound_pruned": bound_pruned,
        "candidate_pruned": candidate_pruned,
        "leaves": leaves,
        "max_depth": max_depth,
        "bound_calls": bound_calls,
        "bound_time": bound_time,
        "max_bound_time": max_bound_time,
        "mst_time": mst_time,
        "mst_calls": mst_calls,
        "initial_cost": int(initial_cost),
        "mst_graph_build_time": mst_graph_build_time,
        "mst_algorithm_time": mst_algorithm_time,
        "mst_graph_build_peak_memory_bytes": (
            mst_graph_build_peak_memory_bytes
        ),
        "mst_algorithm_peak_memory_bytes": (
            mst_algorithm_peak_memory_bytes
        ),
        "timeout_overshoot_seconds": overshoot,
    }

