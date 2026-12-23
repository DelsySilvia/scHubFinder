"""Co-expression network modules and hub genes (WGCNA / hdWGCNA approach), per cell type.

1. **Metacells.** Single cells are sparse, so cells of the same cell type and sample are
   grouped (k-means on the batch-corrected embedding, about ``k`` cells each) and their
   counts summed, then log-normalized; the remaining effect of metacell depth is
   regressed out of every gene.
2. **Soft threshold.** Signed adjacency a_ij = ((1 + cor_ij) / 2)^beta, with beta the
   smallest power whose network is approximately scale-free (fit R^2 >= 0.8).
3. **Topological overlap.** TOM_ij = (sum_u a_iu a_uj + a_ij) / (min(k_i, k_j) + 1 - a_ij),
   k_i = sum_u a_iu. Genes are close if they correlate *and* share partners.
4. **Modules.** Average-linkage clustering on 1 - TOM, dynamic tree cut, then modules
   whose eigengenes correlate above ``merge_cor`` are merged and genes with kME below
   ``min_kme`` are removed from their module. Unassigned genes: "grey".
5. **Eigengenes and hubs.** Module eigengene ME = first principal component of the module;
   module membership kME_i = cor(y_i, ME). Hub genes are the genes with the highest kME.
6. **Disease modules.** Each module's eigengene is averaged per sample and compared between
   conditions (Welch t-test across samples, Benjamini–Hochberg across modules).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, stats

from .de import bh_adjust, guess_reference

logger = logging.getLogger(__name__)


@dataclass
class ModuleResult:
    cell_type: str
    genes: pd.DataFrame
    """gene, module, kME, hub rank within module."""
    modules: pd.DataFrame
    """Per module: size, eigengene difference between conditions, p, q, disease flag, top hubs."""
    soft_power: int
    scale_free_r2: float
    n_metacells: int
    eigengenes: pd.DataFrame = field(repr=False, default=None)


def make_metacells(
    adata: ad.AnnData,
    mask: np.ndarray,
    sample_key: str,
    k: int = 25,
    use_rep: str | None = None,
    random_state: int = 0,
    extra_cols: list[str] | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Pool cells into metacells within each sample. Returns (summed counts, metacell obs)."""
    from sklearn.cluster import KMeans

    use_rep = use_rep or adata.uns.get("schubfinder", {}).get("embedding", "X_pca")
    counts = adata.layers["counts"] if "counts" in adata.layers else adata.X
    emb = adata.obsm[use_rep] if use_rep in adata.obsm else None
    samples = adata.obs[sample_key].astype(str).to_numpy()
    blocks, rows = [], []
    for s in np.unique(samples[mask]):
        idx = np.flatnonzero(mask & (samples == s))
        n_meta = idx.size // k
        if n_meta < 1:
            continue
        if n_meta == 1 or emb is None:
            labels = np.zeros(idx.size, dtype=int) if n_meta == 1 else np.arange(idx.size) % n_meta
        else:
            labels = KMeans(n_clusters=n_meta, n_init=3, random_state=random_state).fit_predict(emb[idx])
        for m in range(n_meta):
            cells = idx[labels == m]
            if cells.size < max(2, k // 2):  # too few cells for a stable average
                continue
            blocks.append(np.asarray(counts[cells].sum(0)).ravel())
            row = {"sample": s, "n_cells": int(cells.size)}
            for col in extra_cols or []:
                row[col] = adata.obs[col].iloc[cells].astype(str).mode().iat[0]
            rows.append(row)
    if not blocks:
        return np.zeros((0, adata.n_vars)), pd.DataFrame()
    return np.vstack(blocks), pd.DataFrame(rows)


def _log_normalize(counts: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    lib = counts.sum(1, keepdims=True)
    lib[lib == 0] = 1
    return np.log1p(counts / lib * target_sum)


def pick_soft_power(expr: np.ndarray, powers=range(1, 21), r2_cut: float = 0.8) -> tuple[int, pd.DataFrame]:
    """Smallest power with signed scale-free fit R^2 >= ``r2_cut`` (else the best one)."""
    cor = np.corrcoef(expr, rowvar=False)
    np.fill_diagonal(cor, 1.0)
    base = (1 + cor) / 2
    rows = []
    for p in powers:
        adj = base**p
        np.fill_diagonal(adj, 0)
        k = adj.sum(0)
        hist, edges = np.histogram(k, bins=10)
        mids = (edges[:-1] + edges[1:]) / 2
        ok = (hist > 0) & (mids > 0)
        if ok.sum() < 3:
            rows.append((p, np.nan, np.nan, float(np.mean(k))))
            continue
        x, y = np.log10(mids[ok]), np.log10(hist[ok] / hist.sum())
        slope, _, r, _, _ = stats.linregress(x, y)
        rows.append((p, float(-np.sign(slope) * r**2), float(slope), float(np.mean(k))))
    table = pd.DataFrame(rows, columns=["power", "signed_r2", "slope", "mean_connectivity"])
    good = table[table["signed_r2"] >= r2_cut]
    if len(good):
        return int(good["power"].iloc[0]), table
    best = table.loc[table["signed_r2"].idxmax()] if table["signed_r2"].notna().any() else table.iloc[5]
    logger.warning("No power reached scale-free R^2 >= %.2f (best %.2f at %d); using it anyway.",
                   r2_cut, best["signed_r2"], int(best["power"]))
    return int(best["power"]), table


def tom_similarity(adj: np.ndarray) -> np.ndarray:
    """Topological overlap matrix from an adjacency matrix (diagonal ignored, set to 1)."""
    a = adj.copy()
    np.fill_diagonal(a, 0)
    k = a.sum(1)
    shared = a @ a
    denom = np.minimum.outer(k, k) + 1 - a
    tom = (shared + a) / denom
    np.fill_diagonal(tom, 1)
    return tom


def eigengene(expr: np.ndarray) -> np.ndarray:
    """First principal component of standardised expression, signed to follow mean expression."""
    z = (expr - expr.mean(0)) / np.where(expr.std(0) > 0, expr.std(0), 1)
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    me = u[:, 0] * s[0]
    if np.corrcoef(me, z.mean(1))[0, 1] < 0:
        me = -me
    return me


def find_modules(
    adata: ad.AnnData,
    cell_type: str,
    condition_key: str,
    sample_key: str,
    groupby: str = "cell_type",
    reference: str | None = None,
    k: int = 25,
    n_genes: int = 2000,
    min_pct: float = 0.05,
    min_module_size: int = 20,
    deep_split: int = 2,
    merge_cor: float = 0.75,
    min_kme: float = 0.3,
    n_hubs: int = 10,
    alpha: float = 0.05,
    random_state: int = 0,
) -> ModuleResult:
    """Co-expression modules, hub genes and disease association for one cell type."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    mask = adata.obs[groupby].astype(str).to_numpy() == cell_type
    counts, meta = make_metacells(adata, mask, sample_key, k=k, random_state=random_state, extra_cols=[condition_key])
    if len(meta) < 10:
        raise ValueError(f"only {len(meta)} metacells (need >= 10); lower k or add cells")
    expr = _log_normalize(counts)
    # Metacells differ in total counts; remove that from every gene so that correlations
    # reflect biology rather than sequencing depth.
    depth = np.log(counts.sum(1))
    design = np.column_stack([np.ones_like(depth), depth])
    beta, *_ = np.linalg.lstsq(design, expr, rcond=None)
    expr = expr - design[:, 1:] @ beta[1:]

    # Genes detected in enough cells of this type, then the most variable across metacells.
    x = adata.layers["counts"] if "counts" in adata.layers else adata.X
    pct = np.asarray((x[mask] > 0).mean(0)).ravel()
    var = expr.var(0)
    candidates = np.flatnonzero((pct >= min_pct) & (var > 0))
    chosen = candidates[np.argsort(-var[candidates])[:n_genes]]
    genes = adata.var_names[chosen]
    e = expr[:, chosen]
    if len(genes) < 2 * min_module_size:
        raise ValueError(f"only {len(genes)} genes pass filters")

    power, fit = pick_soft_power(e)
    cor = np.corrcoef(e, rowvar=False)
    adj = ((1 + cor) / 2) ** power
    dissim = 1 - tom_similarity(adj)
    dissim = (dissim + dissim.T) / 2
    np.fill_diagonal(dissim, 0)
    link = linkage(squareform(np.clip(dissim, 0, None), checks=False), method="average")
    labels = dynamic_tree_cut(link, min_module_size, deep_split)

    labels = _merge_modules(e, labels, merge_cor)
    # As in WGCNA (minKMEtoStay): genes that barely follow their module go to grey, and
    # modules left with fewer than min_module_size genes are dissolved.
    for m in [m for m in np.unique(labels) if m > 0]:
        sel = labels == m
        r = _cor_with(e[:, sel], eigengene(e[:, sel]))
        idx = np.flatnonzero(sel)
        labels[idx[r < min_kme]] = 0
        if (labels == m).sum() < min_module_size:
            labels[labels == m] = 0
    names = _module_names(labels)
    module_of = np.array([names.get(lb, "grey") for lb in labels])

    eig = {}
    for name in sorted(set(module_of) - {"grey"}):
        eig[name] = eigengene(e[:, module_of == name])
    eig_df = pd.DataFrame(eig)
    eig_df.index = [f"metacell_{i}" for i in range(len(meta))]
    kme = np.full(len(genes), np.nan)
    kme_all = {}
    for name, me in eig.items():
        r = _cor_with(e, me)
        kme_all[name] = r
        sel = module_of == name
        kme[sel] = r[sel]
    gene_table = pd.DataFrame({"gene": genes, "module": module_of, "kME": kme})
    for name, r in kme_all.items():
        gene_table[f"kME_{name}"] = r
    gene_table["hub_rank"] = gene_table.groupby("module")["kME"].rank(ascending=False, method="first")
    gene_table.loc[gene_table["module"] == "grey", "hub_rank"] = np.nan

    # Disease association at the sample level.
    levels = sorted(meta[condition_key].unique())
    ref = reference or guess_reference(levels)
    rows = []
    for name, me in eig.items():
        per_sample = pd.DataFrame({"me": me, "sample": meta["sample"], "cond": meta[condition_key]})
        per_sample = per_sample.groupby("sample").agg(me=("me", "mean"), cond=("cond", "first"))
        a = per_sample.loc[per_sample["cond"] != ref, "me"]
        b = per_sample.loc[per_sample["cond"] == ref, "me"]
        if len(a) >= 2 and len(b) >= 2:
            t, p = stats.ttest_ind(a, b, equal_var=False)
        else:
            t, p = np.nan, np.nan
        hubs = gene_table[gene_table["module"] == name].nsmallest(n_hubs, "hub_rank")["gene"].tolist()
        rows.append({"module": name, "n_genes": int((module_of == name).sum()), "eigengene_diff": float(a.mean() - b.mean()),
                     "t": float(t), "p_value": float(p), "n_samples_test": len(a), "n_samples_reference": len(b),
                     "top_hubs": ", ".join(hubs)})
    mod = pd.DataFrame(rows, columns=["module", "n_genes", "eigengene_diff", "t", "p_value",
                                      "n_samples_test", "n_samples_reference", "top_hubs"])
    if len(mod):
        mod["p_adj"] = bh_adjust(mod["p_value"])
        mod["disease_module"] = mod["p_adj"] < alpha
        mod["direction"] = np.where(mod["eigengene_diff"] >= 0, "up", "down")
        mod.insert(0, "cell_type", cell_type)
    gene_table.insert(0, "cell_type", cell_type)
    r2 = float(fit.loc[fit["power"] == power, "signed_r2"].iat[0])
    return ModuleResult(cell_type, gene_table, mod, power, r2, len(meta), eig_df)


_DEEP_SPLIT_GAP = {0: 0.25, 1: 0.2, 2: 0.15, 3: 0.1, 4: 0.05}


def dynamic_tree_cut(link: np.ndarray, min_size: int = 20, deep_split: int = 2, max_height_frac: float = 0.99) -> np.ndarray:
    """Cut a dendrogram into modules by branch shape rather than at one fixed height.

    Simplified version of the "tree" method of dynamic tree cut (Langfelder et al., 2008):
    starting from branches below ``max_height_frac`` of the height range, a branch is split
    into its two children when both have at least ``min_size`` leaves and the gap between the
    branch's merge height and its children's heights is at least a fraction of the height
    range (larger ``deep_split`` = smaller gap = more, smaller modules). A branch that is not
    split becomes a module if it has at least ``min_size`` leaves. Returns labels per leaf,
    0 for unassigned.
    """
    from scipy.cluster.hierarchy import to_tree

    root = to_tree(link)
    heights = link[:, 2]
    h_min, h_max = float(heights.min()), float(heights.max())
    span = max(h_max - h_min, 1e-12)
    cut = h_min + max_height_frac * span
    gap = _DEEP_SPLIT_GAP.get(int(deep_split), 0.15) * span
    labels = np.zeros(root.count, dtype=int)
    modules: list = []

    def visit(node):
        if node.is_leaf():
            return
        if node.dist > cut:
            visit(node.left)
            visit(node.right)
            return
        left, right = node.left, node.right
        child_h = max(left.dist if not left.is_leaf() else h_min, right.dist if not right.is_leaf() else h_min)
        if left.count >= min_size and right.count >= min_size and node.dist - child_h >= gap:
            visit(left)
            visit(right)
        elif node.count >= min_size:
            modules.append(node)

    stack = [root]
    visit(stack.pop())
    for i, node in enumerate(modules, start=1):
        labels[node.pre_order()] = i
    return labels


def _cor_with(e: np.ndarray, v: np.ndarray) -> np.ndarray:
    ez = (e - e.mean(0)) / np.where(e.std(0) > 0, e.std(0), 1)
    vz = (v - v.mean()) / (v.std() or 1)
    return (ez * vz[:, None]).mean(0)


def _merge_modules(e: np.ndarray, labels: np.ndarray, merge_cor: float) -> np.ndarray:
    """Merge modules whose eigengenes correlate above ``merge_cor`` (label 0 = unassigned)."""
    labels = labels.copy()
    while True:
        ids = [m for m in np.unique(labels) if m > 0]
        if len(ids) < 2:
            return labels
        mes = np.column_stack([eigengene(e[:, labels == m]) for m in ids])
        c = np.corrcoef(mes, rowvar=False)
        np.fill_diagonal(c, -1)
        i, j = np.unravel_index(np.argmax(c), c.shape)
        if c[i, j] < merge_cor:
            return labels
        labels[labels == ids[j]] = ids[i]


_COLOURS = ["turquoise", "blue", "brown", "yellow", "green", "red", "black", "pink", "magenta", "purple",
            "greenyellow", "tan", "salmon", "cyan", "midnightblue", "lightcyan", "grey60", "lightgreen",
            "lightyellow", "royalblue"]


def _module_names(labels: np.ndarray) -> dict[int, str]:
    """WGCNA-style colour names, largest module first."""
    sizes = pd.Series(labels[labels > 0]).value_counts()
    return {lb: (_COLOURS[i] if i < len(_COLOURS) else f"module{i + 1}") for i, lb in enumerate(sizes.index)}


def find_all_modules(
    adata: ad.AnnData,
    condition_key: str,
    sample_key: str,
    groupby: str = "cell_type",
    cell_types: list[str] | None = None,
    **kwargs,
) -> list[ModuleResult]:
    """Run :func:`find_modules` for each cell type (those with too few metacells are skipped)."""
    results = []
    for cell_type in cell_types or sorted(adata.obs[groupby].astype(str).unique()):
        try:
            results.append(find_modules(adata, cell_type, condition_key, sample_key, groupby=groupby, **kwargs))
        except ValueError as err:
            logger.warning("No co-expression modules for %s: %s", cell_type, err)
    return results
