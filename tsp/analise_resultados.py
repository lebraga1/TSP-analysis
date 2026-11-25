import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from tsp.algorithms import _networkx_mst  # noqa: E402
from tsp.tsplib import load_instance  # noqa: E402

df = pd.read_csv(
    RAIZ / "results" / "resultados.csv",
    encoding="utf-8-sig",
)


colunas = [
    "instancia",
    "n",
    "tipo",
    "tempo_medio_s",
    "warm_start",
    "tempo_bruto_s",
    "sub_matching_time",
    "memoria_pico_media_bytes",
    "sub_odd_vertices",
    "sub_memoria_pico_max_bytes",
    "bnb_expanded",
    "bnb_provou_otimo",
    "algoritmo",
]


def ajustar(x, y, modelo="potencia"):
    """Ajusta y = a * x^b (potencia) ou y = a * b^x (exponencial).

    Retorna a, b, R² e o número de pontos usados.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    validos = (x > 0) & (y > 0)
    x, y = x[validos], y[validos]

    lx = np.log(x) if modelo == "potencia" else x
    ly = np.log(y)

    inclinacao, intercepto = np.polyfit(lx, ly, 1)

    previsto = intercepto + inclinacao * lx
    r2 = 1 - np.sum((ly - previsto) ** 2) / np.sum((ly - ly.mean()) ** 2)

    a = np.exp(intercepto)
    b = inclinacao if modelo == "potencia" else np.exp(inclinacao)
    return a, b, r2, len(x)


pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

df_regressao: pd.DataFrame = df[colunas].copy()
df_regressao = df_regressao.sort_values(by=["tipo", "algoritmo", "n"])

# Centraliza a memória para apenas uma coluna
df_regressao["memoria_bytes"] = df_regressao["memoria_pico_media_bytes"].fillna(
    df_regressao["sub_memoria_pico_max_bytes"]
)

heuristicas = df_regressao.loc[
    (df_regressao["tipo"] == "heuristica") & (df_regressao["algoritmo"] != "trivial")
]

# A: tempo das heurísticas em função de n
df_tempo = heuristicas.loc[
    :, ["instancia", "algoritmo", "n", "tempo_medio_s"]
].sort_values(by=["algoritmo", "n"])

# B: emparelhamento do Christofides em função dos vértices ímpares (k)
df_matching = df_regressao.loc[
    df_regressao["algoritmo"] == "christofides",
    ["instancia", "n", "sub_odd_vertices", "sub_matching_time"],
].sort_values(by=["sub_odd_vertices", "n"])

# C: memória de pico das heurísticas em função de n
df_memoria = heuristicas.loc[
    :, ["instancia", "algoritmo", "n", "memoria_bytes"]
].sort_values(by=["algoritmo", "n"])

# D: Branch-and-Bound (todas as linhas; bnb_provou_otimo indica as que terminaram)
df_bnb = df_regressao.loc[
    df_regressao["tipo"] == "bnb",
    [
        "instancia",
        "n",
        "warm_start",
        "bnb_expanded",
        "bnb_provou_otimo",
        "tempo_bruto_s",
    ],
].sort_values(by=["n", "instancia", "warm_start"])

for titulo, tabela in [
    ("A) Tempo das heurísticas x n", df_tempo),
    ("B) Emparelhamento (Christofides) x vértices ímpares", df_matching),
    ("C) Memória de pico das heurísticas x n", df_memoria),
    ("D) Branch-and-Bound: nós expandidos x n", df_bnb),
]:
    print(f"\n=== {titulo} ({len(tabela)} linhas) ===")
    print(tabela.to_string(index=False))


resultados = []

# A e C: tempo e memória por heurística
for nome, tabela, coluna_y in [
    ("tempo", df_tempo, "tempo_medio_s"),
    ("memoria", df_memoria, "memoria_bytes"),
]:
    for alg, grupo in tabela.groupby("algoritmo"):
        if alg == "convex_hull_insertion":  # só 2 pontos
            continue
        a, b, r2, pts = ajustar(grupo["n"], grupo[coluna_y])
        resultados.append([nome, alg, "-", "n", "potencia", a, b, r2, pts])

# B: emparelhamento x vértices ímpares
a, b, r2, pts = ajustar(
    df_matching["sub_odd_vertices"], df_matching["sub_matching_time"]
)
resultados.append(["matching", "christofides", "-", "k", "potencia", a, b, r2, pts])

# D: B&B, só as execuções que provaram o ótimo, modelo exponencial
provados = df_bnb.loc[df_bnb["bnb_provou_otimo"] == 1]

tabela_bnb = provados.pivot_table(
    index=["instancia", "n"], columns="warm_start", values="bnb_expanded"
)
print("\n=== B&B: nós expandidos por warm start ===")
print(tabela_bnb.to_string())

for ws, grupo in provados.groupby("warm_start"):
    a, b, r2, pts = ajustar(grupo["n"], grupo["bnb_expanded"], "exponencial")
    resultados.append(
        ["nos_expandidos", "branch_and_bound", ws, "n", "exponencial", a, b, r2, pts]
    )

df_ajustes = pd.DataFrame(
    resultados,
    columns=[
        "medida",
        "algoritmo",
        "warm_start",
        "x",
        "modelo",
        "a",
        "b",
        "R2",
        "pontos",
    ],
)
print("\n=== Ajustes ===")
print(df_ajustes.to_string(index=False))
df_ajustes.to_csv(RAIZ / "results" / "ajustes.csv", index=False)


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # só salva arquivos, não abre janela
import matplotlib.pyplot as plt

PASTA_FIGURAS = Path(__file__).resolve().parents[1] / "results" / "figuras"
PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)


def plotar_ajuste(ax, x, y, rotulo, cor, nome_x):
    """Plota os pontos medidos e a curva y = a * x^b ajustada."""
    a, b, r2, _ = ajustar(x, y)
    xs = np.linspace(min(x), max(x), 100)

    ax.scatter(x, y, color=cor, alpha=0.7)
    ax.plot(
        xs,
        a * xs**b,
        color=cor,
        # tracejado para não sumir quando coincide com outra curva
        linestyle="--" if rotulo == "christofides" else "-",
        label=f"{rotulo}: y = {a:.2e}·{nome_x}^{b:.2f} (R² = {r2:.2f})",
    )


def salvar(fig, nome):
    caminho = PASTA_FIGURAS / nome
    fig.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figura salva: {caminho}")


cores = {
    "christofides": "tab:blue",
    "nearest_neighbor": "tab:orange",
    "twice_around_tree": "tab:green",
    "convex_hull_insertion": "tab:red",
    "trivial": "tab:gray",
}

# A e C: tempo e memória das heurísticas x n (log-log)
for tabela, coluna_y, rotulo_y, titulo, arquivo in [
    (
        df_tempo,
        "tempo_medio_s",
        "Tempo médio (s)",
        "Tempo das heurísticas x n",
        "a_tempo_heuristicas.png",
    ),
    (
        df_memoria,
        "memoria_bytes",
        "Memória de pico (bytes)",
        "Memória de pico das heurísticas x n",
        "c_memoria_heuristicas.png",
    ),
]:
    fig, ax = plt.subplots(figsize=(8, 5))

    for alg, grupo in tabela.groupby("algoritmo"):
        if alg == "convex_hull_insertion":  # só 2 pontos: sem ajuste
            ax.scatter(
                grupo["n"],
                grupo[coluna_y],
                color=cores[alg],
                marker="x",
                label=f"{alg} (sem ajuste, 2 pontos)",
            )
            continue
        plotar_ajuste(ax, grupo["n"], grupo[coluna_y], alg, cores[alg], "n")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("n (número de cidades)")
    ax.set_ylabel(rotulo_y)
    ax.set_title(titulo)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    salvar(fig, arquivo)

# B: emparelhamento x vértices ímpares (log-log)
fig, ax = plt.subplots(figsize=(8, 5))
plotar_ajuste(
    ax,
    df_matching["sub_odd_vertices"],
    df_matching["sub_matching_time"],
    "matching",
    "tab:blue",
    "k",
)
for _, linha in df_matching.iterrows():
    ax.annotate(
        linha["instancia"],
        (linha["sub_odd_vertices"], linha["sub_matching_time"]),
        fontsize=7,
        xytext=(3, 3),
        textcoords="offset points",
    )
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("k (vértices de grau ímpar na MST)")
ax.set_ylabel("Tempo do emparelhamento (s)")
ax.set_title("Christofides: emparelhamento perfeito x k")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
salvar(fig, "b_matching_christofides.png")

# D: B&B, nós expandidos x n (y em log, só pontos, sem curva)
fig, ax = plt.subplots(figsize=(8, 5))
marcadores = {1: ("o", "provou o ótimo"), 0: ("x", "timeout (1800 s)")}

for ws, grupo in df_bnb.groupby("warm_start"):
    for provou, (marcador, legenda) in marcadores.items():
        pts = grupo.loc[grupo["bnb_provou_otimo"] == provou]
        if pts.empty:
            continue
        ax.scatter(
            pts["n"],
            pts["bnb_expanded"],
            color=cores.get(ws, "black"),
            marker=marcador,
            alpha=0.7,
            label=f"{ws} – {legenda}",
        )

for (inst, n), grupo in df_bnb.groupby(["instancia", "n"]):
    ax.annotate(
        inst,
        (n, grupo["bnb_expanded"].max()),
        fontsize=7,
        xytext=(3, 3),
        textcoords="offset points",
    )

ax.set_yscale("log")
ax.set_xlabel("n (número de cidades)")
ax.set_ylabel("Nós expandidos")
ax.set_title("Branch-and-Bound: nós expandidos x n, por warm start")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=7, ncol=2)
salvar(fig, "d_bnb_nos_expandidos.png")


# ---------------------------------------------------------------------------
# Poda x warm-start
# ---------------------------------------------------------------------------
df_poda = df.loc[
    df["tipo"] == "bnb",
    [
        "instancia",
        "n",
        "warm_start",
        "bnb_initial_cost",
        "bnb_expanded",
        "bnb_pruned",
        "custo_melhor",
        "status",
    ],
].copy()

df_poda["fracao_podada"] = df_poda["bnb_pruned"] / df_poda["bnb_expanded"]

df_poda = df_poda.rename(
    columns={
        "bnb_initial_cost": "custo_inicial",
        "bnb_expanded": "nos_expandidos",
        "custo_melhor": "custo_final",
    }
)[
    [
        "instancia",
        "n",
        "warm_start",
        "custo_inicial",
        "nos_expandidos",
        "fracao_podada",
        "custo_final",
        "status",
    ]
].sort_values(by=["n", "instancia", "custo_inicial"])

print("\n=== Poda x warm-start (por instância) ===")
for (inst, n), grupo in df_poda.groupby(["instancia", "n"], sort=False):
    print(f"\n--- {inst} (n = {n}) ---")
    print(
        grupo.drop(columns=["instancia", "n"]).to_string(
            index=False,
            formatters={
                "custo_inicial": "{:.0f}".format,
                "nos_expandidos": "{:,.0f}".format,
                "fracao_podada": "{:.2%}".format,
            },
        )
    )

df_poda.to_csv(
    Path(__file__).resolve().parents[1] / "results" / "poda_warm_start.csv",
    index=False,
)


def features_da_matriz(dist):
    n = len(dist)

    # distância de cada vértice até o vizinho mais próximo
    vizinho = np.array([min(dist[i][j] for j in range(n) if j != i) for i in range(n)])

    arestas, custo_mst = _networkx_mst(range(n), dist)
    pesos = np.array([w for _, _, w in arestas], dtype=float)
    graus = np.zeros(n, dtype=int)
    for u, v, _ in arestas:
        graus[u] += 1
        graus[v] += 1

    return {
        "mst_cost": custo_mst,
        "mst_max_degree": int(graus.max()),
        "mst_edge_cv": pesos.std() / pesos.mean(),
        "nearest_neighbor_cv": vizinho.std() / vizinho.mean(),
    }


linhas = []
for _, inst in (
    df[["instancia", "otimo_tsplib"]].drop_duplicates("instancia").iterrows()
):
    instancia = load_instance(inst["instancia"], RAIZ / "instances")
    f = features_da_matriz(instancia["distance_matrix"])
    f["instancia"] = inst["instancia"]
    # quão perto a MST (limite inferior do B&B) fica do ótimo
    f["razao_mst_otimo"] = f["mst_cost"] / inst["otimo_tsplib"]
    linhas.append(f)

df_features = pd.DataFrame(linhas)

# junta com o gap de cada heurística
df_sensibilidade = df.loc[
    df["tipo"] == "heuristica", ["instancia", "n", "algoritmo", "gap_melhor_pct"]
].merge(df_features, on="instancia")

print("\n=== Features da matriz de distâncias (todas as instâncias) ===")
print(df_features.to_string(index=False))

df_sensibilidade.to_csv(RAIZ / "results" / "sensibilidade.csv", index=False)

FEATURES = [
    "n",
    "mst_max_degree",
    "mst_edge_cv",
    "nearest_neighbor_cv",
    "razao_mst_otimo",
]
HEURISTICAS_GAP = ["nearest_neighbor", "twice_around_tree", "christofides"]


def spearman(x, y, permutacoes=10_000, semente=0):
    """Spearman = Pearson sobre os postos (empates recebem posto médio).

    O p-valor (bicaudal) vem de um teste de permutação, para não depender
    do scipy: embaralha y e conta quantas vezes |rho| fica >= ao observado.
    """
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    rho = np.corrcoef(rx, ry)[0, 1]

    rng = np.random.default_rng(semente)
    extremos = sum(
        abs(np.corrcoef(rx, rng.permutation(ry))[0, 1]) >= abs(rho)
        for _ in range(permutacoes)
    )
    return rho, (extremos + 1) / (permutacoes + 1)


linhas_spearman = []
for alg in HEURISTICAS_GAP:
    grupo = df_sensibilidade.loc[df_sensibilidade["algoritmo"] == alg]
    for feature in FEATURES:
        rho, p = spearman(grupo[feature], grupo["gap_melhor_pct"])
        linhas_spearman.append([alg, feature, rho, p, len(grupo)])

df_spearman = pd.DataFrame(
    linhas_spearman, columns=["algoritmo", "feature", "rho", "p_valor", "instancias"]
)

print("\n=== Gap (%) de cada heurística por instância ===")
print(
    df_sensibilidade.loc[df_sensibilidade["algoritmo"].isin(HEURISTICAS_GAP)]
    .pivot_table(index=["instancia", "n"], columns="algoritmo", values="gap_melhor_pct")
    .sort_index(level="n")
    .round(2)
    .to_string()
)

print("\n=== Spearman: rho (feature x gap_melhor_pct) ===")
print(
    df_spearman.pivot(index="feature", columns="algoritmo", values="rho")
    .loc[FEATURES, HEURISTICAS_GAP]
    .round(2)
    .to_string()
)
print("\n=== Spearman: p-valor (teste de permutação) ===")
print(
    df_spearman.pivot(index="feature", columns="algoritmo", values="p_valor")
    .loc[FEATURES, HEURISTICAS_GAP]
    .round(3)
    .to_string()
)

df_spearman.to_csv(RAIZ / "results" / "spearman.csv", index=False)

features = [
    "mst_max_degree",
    "mst_edge_cv",
    "nearest_neighbor_cv",
    "razao_mst_otimo",
    "n",
]

for alg in ["nearest_neighbor", "twice_around_tree", "christofides"]:
    g = df_sensibilidade[df_sensibilidade["algoritmo"] == alg].dropna(
        subset=["gap_melhor_pct"]
    )
    X, y = g[features], g["gap_melhor_pct"]

    # min_samples_leaf=3: com 13 instâncias, evita folhas com 1 instância só
    arvore = DecisionTreeRegressor(max_depth=2, min_samples_leaf=3, random_state=0)
    arvore.fit(X, y)

    print(
        f"\n=== Árvore de decisão: {alg} (R² no treino = {arvore.score(X, y):.2f}) ==="
    )
    print(export_text(arvore, feature_names=features))
    print(
        pd.Series(arvore.feature_importances_, index=features)
        .sort_values(ascending=False)
        .round(2)
        .to_string()
    )

features_reg = ["razao_mst_otimo", "mst_edge_cv"]

for alg in ["nearest_neighbor", "twice_around_tree", "christofides"]:
    g = df_sensibilidade[df_sensibilidade["algoritmo"] == alg].dropna(
        subset=["gap_melhor_pct"]
    )
    X = StandardScaler().fit_transform(g[features_reg])
    y = g["gap_melhor_pct"]

    reg = LinearRegression().fit(X, y)
    print(f"\n=== Regressão múltipla: {alg} (R² = {reg.score(X, y):.2f}) ===")
    for f, c in zip(features_reg, reg.coef_):
        print(f"  {f:22s} {c:+.2f} p.p. de gap por desvio padrão")

print("\n=== Correlação de Spearman entre as features ===")
print(
    df_sensibilidade.drop_duplicates("instancia")[features]
    .corr(method="spearman")
    .round(2)
    .to_string()
)

# ---------------------------------------------------------------------------
# Números citados no texto que não aparecem nas tabelas acima
# ---------------------------------------------------------------------------
print("\n=== Configuração: plataforma e repetições por instância ===")
print(
    df.groupby(["n", "instancia", "tipo"])[["plataforma", "repeticoes"]]
    .first()
    .unstack("tipo")
    .to_string()
)

print("\n=== Desvio padrão médio do tempo das heurísticas (ms) ===")
print((heuristicas.merge(df[["instancia", "algoritmo", "tempo_std_s"]],
                         on=["instancia", "algoritmo"])
       .groupby("algoritmo")["tempo_std_s"].mean() * 1000).round(3).to_string())

bnb = df.loc[df["tipo"] == "bnb"].copy()
bnb["pct_mst"] = 100 * bnb["bnb_mst_time"] / bnb["tempo_bruto_s"]
bnb["pct_construcao_grafo"] = 100 * bnb["bnb_mst_graph_build_time"] / bnb["bnb_mst_time"]

print("\n=== B&B: fração do tempo na MST do limite inferior ===")
print(bnb.groupby(["n", "instancia"]).agg(
    pct_mst_min=("pct_mst", "min"),
    pct_mst_max=("pct_mst", "max"),
    pct_construcao_grafo=("pct_construcao_grafo", "mean"),
    chamadas_mst=("bnb_mst_calls", "mean"),
).round(1).to_string())
print(f"Todas as execuções: média {bnb['pct_mst'].mean():.1f}%, "
      f"mín {bnb['pct_mst'].min():.1f}%, máx {bnb['pct_mst'].max():.1f}%; "
      f"construção do grafo = {bnb['pct_construcao_grafo'].mean():.1f}% do tempo da MST")

print("\n=== Warm-start: tempo da heurística inicial x tempo do B&B ===")
print(f"Heurística inicial: máx {1000 * bnb['bnb_warm_start_elapsed'].max():.1f} ms | "
      f"B&B: de {bnb['tempo_bruto_s'].min():.0f} a {bnb['tempo_bruto_s'].max():.0f} s")

print("\n=== Ótimo da TSPLIB por instância ===")
print(df.drop_duplicates("instancia")[["instancia", "n", "otimo_tsplib"]].to_string(index=False))

print("\n=== Gap (%) resumido por heurística ===")
print(
    df_sensibilidade.loc[df_sensibilidade["algoritmo"].isin(HEURISTICAS_GAP)]
    .groupby("algoritmo")["gap_melhor_pct"]
    .agg(["mean", "min", "max"])
    .round(1)
    .to_string()
)
