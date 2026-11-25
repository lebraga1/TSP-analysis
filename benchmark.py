
#!/usr/bin/env python3
"""Executa benchmarks dos algoritmos TSP e grava os resultados em JSON."""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
import tracemalloc

from datetime import datetime, timezone
from pathlib import Path

from tsp.algorithms import (
    branch_and_bound,
    christofides,
    convex_hull_insertion,
    nearest_neighbor,
    tour_cost,
    trivial_tour,
    twice_around_tree,
)
from tsp.analysis import instance_features
from tsp.tsplib import (
    DEFAULT_INSTANCES,
    instance_distance_matrix,
    load_instance,
)

KNOWN_OPTIMA = {
    "eil51": 426,
    "berlin52": 7542,
    "st70": 675,
}


def measured_call(fn, measure_memory=True):
    """Executa uma função medindo tempo e pico de memória Python."""
    tracing_before = tracemalloc.is_tracing()

    if measure_memory and not tracing_before:
        tracemalloc.start()
        tracemalloc.reset_peak()

    t0 = time.perf_counter()

    try:
        result = fn()
        elapsed = time.perf_counter() - t0

        peak = None

        if measure_memory:
            _, peak = tracemalloc.get_traced_memory()

        return result, elapsed, peak

    finally:
        if measure_memory and not tracing_before:
            tracemalloc.stop()


def summarize_runs(runs):
    """Calcula estatísticas dos campos numéricos das execuções."""
    summary = {}
    numeric_fields = set()

    for run in runs:
        for key, value in run.items():
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ):
                numeric_fields.add(key)

    for key in numeric_fields:
        values = [
            run[key]
            for run in runs
            if isinstance(run.get(key), (int, float))
            and not isinstance(run.get(key), bool)
            and math.isfinite(run[key])
        ]

        if values:
            summary[key] = {
                "mean": statistics.mean(values),
                "median": statistics.median(values),
                "std": (
                    statistics.stdev(values)
                    if len(values) > 1 else 0
                ),
                "min": min(values),
                "max": max(values),
            }

    return summary


def run_initializer(name, dist, points, measure_memory):
    """Executa uma heurística e retorna a rota e suas métricas."""
    n = len(dist)
    stats = {}

    internal_profiling = name in {
        "twice_around_tree",
        "christofides",
    }

    def execute():
        if name == "trivial":
            return trivial_tour(n)

        if name == "nearest_neighbor":
            return nearest_neighbor(dist)

        if name == "convex_hull_insertion":
            return convex_hull_insertion(points, dist)

        if name == "twice_around_tree":
            return twice_around_tree(dist, stats=stats)

        if name == "christofides":
            return christofides(dist, stats=stats)

        raise ValueError(f"Heurística desconhecida: {name}")

    try:
        route, elapsed, peak = measured_call(
            execute,
            measure_memory and not internal_profiling,
        )

        return {
            "route": route,
            "cost": tour_cost(route, dist),
            "elapsed": elapsed,
            "peak_memory_bytes": peak,
            "subroutines": stats,
            "status": "ok",
        }

    except Exception as exc:
        return {
            "route": None,
            "cost": None,
            "elapsed": None,
            "peak_memory_bytes": None,
            "subroutines": stats,
            "status": "error",
            "error": repr(exc),
        }


def run_one(
    instance,
    time_limit,
    measure_memory,
    repetitions=5,
    bnb_repetitions=3,
):
    """Executa todas as estratégias para uma instância."""
    dist = instance_distance_matrix(instance)
    n = instance["dimension"]
    points = instance.get("points")

    # Features geométricas só fazem sentido quando existem coordenadas
    # cartesianas compatíveis com o algoritmo de fecho convexo.
    features = (
        instance_features(points, dist)
        if points is not None
        else None
    )

    specs = [
        "trivial",
        "nearest_neighbor",
        "twice_around_tree",
        "christofides",
    ]

    if points is not None:
        specs.append("convex_hull_insertion")

    initializers = {}

    for name in specs:
        runs = []

        for repetition in range(repetitions):
            print(
                f"  {name}: repetição {repetition + 1}/{repetitions}",
                flush=True,
            )

            run = run_initializer(
                name,
                dist,
                points,
                measure_memory,
            )

            run["repetition"] = repetition + 1
            runs.append(run)

        successful = [
            run for run in runs
            if run["status"] == "ok"
        ]

        initializers[name] = {
            "runs": runs,
            "summary": summarize_runs(successful),
            "status": "ok" if successful else "error",
        }

    # Branch-and-Bound: cada heurística fornece uma solução inicial.
    bb = {}

    for name, initializer in initializers.items():
        successful = [
            run for run in initializer["runs"]
            if run["status"] == "ok"
        ]

        if not successful:
            bb[name] = {
                "status": "not_run",
                "reason": "initializer_failed",
            }
            continue

        runs = []

        for repetition in range(bnb_repetitions):
            init = successful[repetition % len(successful)]

            print(
                f"  B&B ({name}): "
                f"repetição {repetition + 1}/{bnb_repetitions}",
                flush=True,
            )

            try:
                result, outer_elapsed, peak = measured_call(
                    lambda route=init["route"]: branch_and_bound(
                        dist,
                        initial_tour=route,
                        time_limit=time_limit,
                    ),
                    measure_memory,
                )

                runs.append({
                    **result,
                    "repetition": repetition + 1,
                    "benchmark_elapsed": outer_elapsed,
                    "peak_memory_bytes": peak,
                    "warm_start_elapsed": init["elapsed"],
                    "warm_start_cost": init["cost"],
                    "total_pipeline_elapsed": (
                        init["elapsed"] + outer_elapsed
                    ),
                })

            except Exception as exc:
                runs.append({
                    "repetition": repetition + 1,
                    "status": "error",
                    "error": repr(exc),
                })

        successful_bb = [
            run for run in runs
            if run["status"] in ("optimal", "timeout")
        ]

        bb[name] = {
            "runs": runs,
            "summary": summarize_runs(successful_bb),
            "status": "ok" if successful_bb else "error",
        }

    # Referência para calcular os gaps.
    optimal_costs = [
        run["cost"]
        for strategy in bb.values()
        for run in strategy.get("runs", [])
        if run.get("status") == "optimal"
        and run.get("cost") is not None
    ]

    known_optimum = KNOWN_OPTIMA.get(instance["name"].lower())

    best_reference = (
        known_optimum
        if known_optimum is not None
        else min(optimal_costs) if optimal_costs else None
    )

    # Gaps individuais do B&B.
    for strategy in bb.values():
        for run in strategy.get("runs", []):
            cost = run.get("cost")

            run["gap_vs_best_known_percent"] = (
                100 * (cost - best_reference) / best_reference
                if cost is not None and best_reference is not None
                and best_reference > 0
                else None
            )

    # Gaps das heurísticas.
    for strategy in initializers.values():
        for run in strategy["runs"]:
            cost = run.get("cost")

            run["gap_vs_best_known_percent"] = (
                100 * (cost - best_reference) / best_reference
                if cost is not None and best_reference is not None
                and best_reference > 0
                else None
            )

    return {
        "name": instance["name"],
        "dimension": n,
        "type": instance["type"],
        "edge_weight_type": instance["edge_weight_type"],
        "edge_weight_format": instance["edge_weight_format"],
        "symmetric": instance["symmetric"],
        "metric": instance["metric"],
        "node_ids": instance["node_ids"],
        "features": features,
        "initializers": initializers,
        "branch_and_bound": bb,
        "known_optimum_tsplib": known_optimum,
        "best_exact_cost_observed": (
            min(optimal_costs) if optimal_costs else None
        ),
        "reference_cost_for_gap": best_reference,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark de algoritmos para o TSP."
    )

    parser.add_argument(
        "--instances",
        nargs="+",
        default=DEFAULT_INSTANCES,
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=1800,
        help="Limite de tempo por execução B&B, em segundos.",
    )
    parser.add_argument("--data-dir", default="instances")
    parser.add_argument(
        "--output",
        default="results/benchmark.json",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="Desativa o profiling de memória com tracemalloc.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=5,
        help="Repetições de cada heurística.",
    )
    parser.add_argument(
        "--bnb-repetitions",
        type=int,
        default=3,
        help="Repetições de cada estratégia B&B.",
    )

    args = parser.parse_args()

    if args.time_limit < 0:
        parser.error("--time-limit deve ser maior ou igual a zero.")

    if args.repetitions < 1 or args.bnb_repetitions < 1:
        parser.error("O número de repetições deve ser pelo menos 1.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    document = {
        "metadata": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": sys.version,
            "platform": platform.platform(),
            "time_limit_seconds_per_bnb_run": args.time_limit,
            "memory_profiling": not args.no_memory,
            "instances_requested": args.instances,
            "repetitions": args.repetitions,
            "bnb_repetitions": args.bnb_repetitions,
            "distance_source": (
                "Matriz produzida pelo parser TSPLIB; "
                "pesos conforme EDGE_WEIGHT_TYPE da instância."
            ),
            "notes": [
                "Tempos e memórias são registrados por repetição.",
                "tracemalloc mede alocações Python rastreadas, não RSS.",
                "Uma execução B&B com status timeout não prova otimalidade.",
                "O tempo do B&B pode ultrapassar o limite durante uma "
                "operação de MST que não pode ser interrompida.",
                "Features geométricas são omitidas quando não há "
                "coordenadas cartesianas compatíveis.",
            ],
        },
        "instances": [],
    }

    for name in args.instances:
        print(f"[{name}] carregando...", flush=True)

        try:
            instance, load_elapsed, load_peak = measured_call(
                lambda: load_instance(name, args.data_dir),
                not args.no_memory,
            )

            print(
                f"[{name}] N={instance['dimension']} "
                f"carregada em {load_elapsed:.4f}s. Executando...",
                flush=True,
            )

            result = run_one(
                instance,
                args.time_limit,
                not args.no_memory,
                repetitions=args.repetitions,
                bnb_repetitions=args.bnb_repetitions,
            )

            result["loading"] = {
                "elapsed": load_elapsed,
                "peak_memory_bytes": load_peak,
            }

            document["instances"].append(result)

            output.write_text(
                json.dumps(
                    document,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )

            print(f"[{name}] concluída.", flush=True)

        except Exception as exc:
            document["instances"].append({
                "name": name,
                "status": "error",
                "error": repr(exc),
            })

            output.write_text(
                json.dumps(
                    document,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )

            print(
                f"[{name}] ERRO: {exc}",
                file=sys.stderr,
                flush=True,
            )

    print(f"Resultados gravados em: {output}")


if __name__ == "__main__":
    main()

