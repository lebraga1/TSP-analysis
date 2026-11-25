
"""Leitura e conversão de instâncias da TSPLIB para matrizes de distâncias."""
from __future__ import annotations

import gzip
import math
import urllib.error
import urllib.request

from pathlib import Path

import tsplib95


# Instâncias oficiais da TSPLIB com dimensões entre 10 e 75 vértices.
DEFAULT_INSTANCES = [
    "burma14",
    "ulysses16",
    "gr17",
    "gr21",
    "ulysses22",
    "gr24",
    "fri26",
    "bayg29",
    "bays29",
    "dantzig42",
    "swiss42",
    "att48",
    "gr48",
    "hk48",
    "brazil58",
    "st70",
]

TSPLIB_URL = (
    "https://comopt.ifi.uni-heidelberg.de/"
    "software/TSPLIB95/tsp/"
)


def _download_instance(name, directory):
    """Baixa uma instância da TSPLIB para o diretório local."""
    directory.mkdir(parents=True, exist_ok=True)

    urls = [
        (f"{name}.tsp.gz", True),
        (f"{name}.tsp", False),
    ]

    for filename, compressed in urls:
        url = TSPLIB_URL + filename
        destination = directory / filename

        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "Python TSPLIB parser"},
            )

            with urllib.request.urlopen(request, timeout=30) as response:
                content = response.read()

            destination.write_bytes(content)

            if compressed:
                text = gzip.decompress(content).decode("utf-8")
                return tsplib95.parse(text)

            return tsplib95.load(str(destination))

        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            OSError,
            UnicodeDecodeError,
            ValueError,
        ):
            if destination.exists():
                destination.unlink()

    raise FileNotFoundError(
        f"Não foi possível baixar a instância '{name}' da TSPLIB."
    )


def _load_problem(source):
    """Lê um arquivo TSPLIB normal ou compactado."""
    source = Path(source)

    if source.suffix == ".gz":
        with gzip.open(source, "rt", encoding="utf-8") as file:
            return tsplib95.parse(file.read())

    return tsplib95.load(str(source))


def _is_symmetric(matrix):
    """Verifica se a matriz representa um TSP simétrico."""
    n = len(matrix)

    for i in range(n):
        for j in range(i + 1, n):
            if matrix[i][j] != matrix[j][i]:
                return False

    return True


def _is_metric(matrix):
    """Verifica se a matriz satisfaz a desigualdade triangular."""
    n = len(matrix)

    for i in range(n):
        for j in range(n):
            for k in range(n):
                if matrix[i][j] > matrix[i][k] + matrix[k][j]:
                    return False

    return True


def _build_distance_matrix(problem):
    """Converte os pesos da TSPLIB para índices de 0 até n-1."""
    nodes = sorted(problem.get_nodes())

    matrix = [
        [
            int(problem.get_weight(u, v))
            for v in nodes
        ]
        for u in nodes
    ]

    return nodes, matrix


def load_instance(name, directory="instances"):
    """
    Carrega uma instância da TSPLIB e retorna seus dados normalizados.

    Se o arquivo não estiver no diretório, tenta baixá-lo da biblioteca.

    A matriz de distâncias sempre utiliza índices de 0 até n-1,
    independentemente da identificação original dos vértices.
    """
    directory = Path(directory)
    name = str(name).strip()

    if not name:
        raise ValueError("O nome da instância não pode ser vazio.")

    source = Path(name)

    # Permite carregar diretamente um arquivo informado pelo usuário.
    if source.is_file():
        problem = _load_problem(source)
        instance_name = source.name

        if instance_name.endswith(".gz"):
            instance_name = instance_name[:-3]

        if instance_name.endswith(".tsp"):
            instance_name = instance_name[:-4]

    else:
        instance_name = name.lower()

        candidates = [
            directory / f"{instance_name}.tsp",
            directory / f"{instance_name}.tsp.gz",
        ]

        problem = None

        for candidate in candidates:
            if candidate.exists():
                problem = _load_problem(candidate)
                break

        if problem is None:
            problem = _download_instance(instance_name, directory)

    problem_type = str(problem.type).upper()
    edge_weight_type = str(problem.edge_weight_type).upper()

    if problem_type != "TSP":
        raise ValueError(
            f"{instance_name}: tipo '{problem_type}' não é suportado. "
            "Este projeto trabalha com TSP."
        )

    nodes, matrix = _build_distance_matrix(problem)
    n = len(nodes)

    if n != problem.dimension:
        raise ValueError(
            f"{instance_name}: dimensão declarada diferente "
            "da quantidade de vértices."
        )

    if not 10 <= n <= 75:
        raise ValueError(
            f"{instance_name}: dimensão {n} fora do intervalo "
            "esperado de 10 a 75 vértices."
        )

    if not _is_symmetric(matrix):
        raise ValueError(
            f"{instance_name}: a matriz de distâncias não é simétrica."
        )

    if any(matrix[i][i] != 0 for i in range(n)):
        raise ValueError(
            f"{instance_name}: a diagonal da matriz deve ser zero."
        )

    if any(
        matrix[i][j] < 0
        for i in range(n)
        for j in range(n)
    ):
        raise ValueError(
            f"{instance_name}: foram encontrados pesos negativos."
        )

    # Coordenadas originais, quando o arquivo as possui.
    raw_coords = getattr(problem, "node_coords", None)
    coordinates = None

    if raw_coords:
        coordinates = [
            tuple(raw_coords[node])
            for node in nodes
        ]

    # O fecho convexo trabalha no plano cartesiano.
    # GEO utiliza coordenadas geográficas e EXPLICIT pode não possuir
    # coordenadas; por isso, esses tipos não são usados nessa heurística.
    planar_points = None

    if (
        coordinates is not None
        and edge_weight_type in {"EUC_2D", "ATT"}
    ):
        planar_points = [
            (float(point[0]), float(point[1]))
            for point in coordinates
        ]

    return {
        "name": instance_name,
        "dimension": n,
        "type": problem_type,
        "edge_weight_type": edge_weight_type,
        "edge_weight_format": getattr(
            problem, "edge_weight_format", None
        ),
        "node_ids": nodes,
        "coordinates": coordinates,
        "points": planar_points,
        "distance_matrix": matrix,
        "symmetric": True,
        "metric": _is_metric(matrix),
    }


def instance_distance_matrix(instance):
    """Retorna a matriz de distâncias de uma instância carregada."""
    return instance["distance_matrix"]


def euclidean_matrix(points):
    """Cria uma matriz EUC_2D seguindo o arredondamento da TSPLIB."""
    n = len(points)
    matrix = [[0] * n for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            dx = points[i][0] - points[j][0]
            dy = points[i][1] - points[j][1]

            distance = int(math.sqrt(dx * dx + dy * dy) + 0.5)

            matrix[i][j] = distance
            matrix[j][i] = distance

    return matrix


def load_instances(names=DEFAULT_INSTANCES, directory="instances"):
    """Carrega uma coleção de instâncias da TSPLIB."""
    return [
        load_instance(name, directory)
        for name in names
    ]
