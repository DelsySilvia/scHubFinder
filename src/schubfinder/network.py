"""Protein–protein interaction (PPI) network, centralities and the consensus hub score.

Genes from disease-associated co-expression modules and the top biomarkers of a cell type
are sent to the STRING database (https://string-db.org), which returns known and
predicted interactions with a combined confidence score (default >= 0.7, "high
confidence"). Responses are cached on disk, and a user-supplied edge list can replace
STRING when working offline.

Centralities on the resulting network:

* Degree        C_D(v) = number of partners of v
* Betweenness   C_B(v) = sum_{s != v != t} sigma_st(v) / sigma_st
* Closeness     C_C(v) = (n - 1) / sum_u d(v, u)   (within v's connected component)
* MCC           MCC(v) = sum_{C in S(v)} (|C| - 1)!,  S(v) = maximal cliques containing v

Consensus hub rank  H_g = (1/L) sum_l rank_l(g)  over L criteria
{kME, degree, betweenness, closeness, MCC, |log2FC|}; Robust Rank Aggregation
(Kolde et al., 2012) gives a p-value for each gene as an alternative.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

STRING_URL = "https://string-db.org/api/json/network"
SPECIES_TAXON = {"human": 9606, "mouse": 10090}
CALLER = "scHubFinder"
_last_call = [0.0]


def default_cache_dir() -> Path:
    return Path.home() / ".cache" / "schubfinder" / "string"


def fetch_string_network(
    genes,
    species: int | str = 9606,
    required_score: int = 700,
    network_type: str = "functional",
    cache_dir: str | Path | None = None,
    timeout: int = 60,
) -> pd.DataFrame:
    """Interactions among ``genes`` from the STRING API.

    Returns a table with columns ``gene_a``, ``gene_b`` and ``score`` (0–1). Results are
    cached by query, so repeated runs need no network. STRING asks callers to wait one
    second between requests, which is respected.
    """
    import requests

    taxon = SPECIES_TAXON.get(species, species) if isinstance(species, str) else species
    genes = sorted({str(g) for g in genes})
    if len(genes) < 2:
        return pd.DataFrame(columns=["gene_a", "gene_b", "score"])
    key = hashlib.sha1(json.dumps([genes, taxon, required_score, network_type]).encode()).hexdigest()[:16]
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    cache_file = cache / f"network_{key}.json"
    if cache_file.exists():
        records = json.loads(cache_file.read_text())
    else:
        wait = 1.0 - (time.monotonic() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        response = requests.post(
            STRING_URL,
            data={
                "identifiers": "\r".join(genes),
                "species": taxon,
                "required_score": required_score,
                "network_type": network_type,
                "caller_identity": CALLER,
            },
            timeout=timeout,
        )
        _last_call[0] = time.monotonic()
        response.raise_for_status()
        records = response.json()
        cache.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(records))
    if not records:
        return pd.DataFrame(columns=["gene_a", "gene_b", "score"])
    df = pd.DataFrame(records)
    edges = df[["preferredName_A", "preferredName_B", "score"]].rename(
        columns={"preferredName_A": "gene_a", "preferredName_B": "gene_b"})
    # STRING may return its preferred symbol for an alias; map back where the case matches.
    lookup = {g.upper(): g for g in genes}
    for col in ("gene_a", "gene_b"):
        edges[col] = edges[col].map(lambda s: lookup.get(str(s).upper(), s))
    edges = edges[edges["gene_a"] != edges["gene_b"]]
    pair = edges[["gene_a", "gene_b"]].apply(lambda r: tuple(sorted(r)), axis=1)
    edges = edges.assign(_pair=pair).sort_values("score", ascending=False).drop_duplicates("_pair")
    return edges.drop(columns="_pair").reset_index(drop=True)


def load_edge_list(path: str | Path, min_score: float = 0.0) -> pd.DataFrame:
    """Read an offline interaction list (CSV/TSV: gene_a, gene_b[, score])."""
    path = Path(path)
    sep = "," if path.suffix.lower() == ".csv" else "\t"
    df = pd.read_csv(path, sep=sep)
    cols = list(df.columns)
    out = pd.DataFrame({"gene_a": df[cols[0]].astype(str), "gene_b": df[cols[1]].astype(str)})
    out["score"] = df[cols[2]].astype(float) if len(cols) > 2 else 1.0
    if out["score"].max() > 1:
        out["score"] = out["score"] / 1000.0  # STRING files use 0-1000
    return out[out["score"] >= min_score].reset_index(drop=True)


def centralities(edges: pd.DataFrame, genes=None) -> pd.DataFrame:
    """Degree, betweenness, closeness and MCC for every gene (isolated genes get 0)."""
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(genes or [])
    graph.add_edges_from(zip(edges["gene_a"], edges["gene_b"]))
    nodes = list(graph.nodes)
    degree = dict(graph.degree())
    between = nx.betweenness_centrality(graph, normalized=True)
    close = {}
    for comp in nx.connected_components(graph):
        sub = graph.subgraph(comp)
        n = len(comp)
        for v in comp:
            dist = nx.single_source_shortest_path_length(sub, v)
            total = sum(dist.values())
            close[v] = (n - 1) / total if total > 0 else 0.0
    mcc = dict.fromkeys(nodes, 0.0)
    for clique in nx.find_cliques(graph):
        if len(clique) < 2:
            continue
        value = math.factorial(len(clique) - 1)
        for v in clique:
            mcc[v] += value
    return pd.DataFrame({
        "gene": nodes,
        "degree": [degree[v] for v in nodes],
        "betweenness": [between[v] for v in nodes],
        "closeness": [close[v] for v in nodes],
        "mcc": [mcc[v] for v in nodes],
    })


def robust_rank_aggregation(rank_matrix: np.ndarray) -> np.ndarray:
    """RRA p-values (Kolde et al., 2012) for rows of a genes x criteria matrix of ranks.

    Ranks are normalised to (0, 1]; for each gene, rho = min_k P(Beta(k, L-k+1) <= r_(k))
    over its sorted normalised ranks, Bonferroni-corrected for the L order statistics.
    """
    ranks = np.asarray(rank_matrix, dtype=float)
    n, n_crit = ranks.shape
    norm = np.sort(ranks / n, axis=1)
    k = np.arange(1, n_crit + 1)
    p = stats.beta.cdf(norm, k, n_crit - k + 1)
    return np.minimum(p.min(axis=1) * n_crit, 1.0)


HUB_CRITERIA = ("kME", "degree", "betweenness", "closeness", "mcc", "abs_log2fc")


def consensus_hubs(features: pd.DataFrame, criteria=HUB_CRITERIA) -> pd.DataFrame:
    """Rank genes on each criterion (larger = more central) and average the ranks.

    ``features`` needs a ``gene`` column and any of ``criteria`` as columns. Missing
    values rank last. Returns per-criterion ranks, ``mean_rank``, ``rra_p`` and
    ``hub_rank`` (1 = strongest hub), sorted by hub rank.
    """
    df = features.copy()
    used = [c for c in criteria if c in df.columns and df[c].notna().any()]
    if not used:
        raise ValueError("No hub criteria available.")
    rank_cols = []
    for c in used:
        col = f"rank_{c}"
        df[col] = df[c].fillna(-np.inf).rank(ascending=False, method="average")
        rank_cols.append(col)
    df["mean_rank"] = df[rank_cols].mean(axis=1)
    df["rra_p"] = robust_rank_aggregation(df[rank_cols].to_numpy())
    df["n_criteria"] = len(used)
    df["hub_rank"] = df["mean_rank"].rank(method="first").astype(int)
    return df.sort_values("hub_rank").reset_index(drop=True)


def hub_genes_for_cell_type(
    cell_type: str,
    biomarkers: pd.DataFrame,
    de: pd.DataFrame,
    module_genes: pd.DataFrame | None,
    modules: pd.DataFrame | None,
    species: str = "human",
    required_score: int = 700,
    n_module_genes: int = 30,
    edges: pd.DataFrame | None = None,
    cache_dir: str | Path | None = None,
    exclude_technical: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the candidate gene set for a cell type, fetch its PPI network and rank hubs.

    Candidates: the cell type's top biomarkers plus the ``n_module_genes`` highest-kME
    genes of each disease-associated module. With ``exclude_technical`` (default),
    mitochondrial, ribosomal protein and haemoglobin genes are left out
    (:func:`schubfinder.qc.technical_genes`), because their dense protein complexes make
    them the most central genes in almost any network. Returns (hub table, edges among
    candidates).
    """
    bio = biomarkers[biomarkers["cell_type"] == cell_type]
    genes = list(dict.fromkeys(bio["gene"]))
    kme = pd.Series(dtype=float)
    if module_genes is not None and modules is not None and len(modules) and "disease_module" in modules:
        dis = modules[(modules["cell_type"] == cell_type) & modules["disease_module"]]["module"]
        mg = module_genes[(module_genes["cell_type"] == cell_type) & module_genes["module"].isin(dis)]
        mg = mg.sort_values("kME", ascending=False).groupby("module").head(n_module_genes)
        genes += [g for g in mg["gene"] if g not in genes]
        kme = mg.set_index("gene")["kME"]
    if exclude_technical and genes:
        from .qc import technical_genes

        tech = technical_genes(genes)
        genes = [g for g in genes if not tech[g]]
    if len(genes) < 3:
        raise ValueError("fewer than 3 candidate genes")

    if edges is None:
        net = fetch_string_network(genes, species=species, required_score=required_score, cache_dir=cache_dir)
    else:
        keep = set(genes)
        net = edges[edges["gene_a"].isin(keep) & edges["gene_b"].isin(keep)
                    & (edges["score"] >= required_score / 1000)].reset_index(drop=True)
    cent = centralities(net, genes)
    lfc = de[de["cell_type"] == cell_type].drop_duplicates("gene").set_index("gene")["log2_fold_change"]
    cent["kME"] = cent["gene"].map(kme)
    cent["abs_log2fc"] = cent["gene"].map(lfc.abs())
    cent["log2_fold_change"] = cent["gene"].map(lfc)
    cent["is_top_biomarker"] = cent["gene"].isin(set(bio["gene"]))
    cent["in_disease_module"] = cent["gene"].isin(set(kme.index))
    hubs = consensus_hubs(cent)
    hubs.insert(0, "cell_type", cell_type)
    net = net.copy()
    net.insert(0, "cell_type", cell_type)
    return hubs, net
