"""Neighbour graph, Leiden clustering, UMAP and cluster marker genes.

Leiden maximises modularity  Q = 1/(2m) * sum_ij [A_ij - gamma * k_i k_j / (2m)] * delta(c_i, c_j)
on the k-nearest-neighbour graph of the (batch-corrected) embedding. Higher resolution
(gamma) gives more, smaller clusters. UMAP is for display only.
"""

from __future__ import annotations

import logging

import anndata as ad
import pandas as pd
import scanpy as sc

logger = logging.getLogger(__name__)


def cluster(
    adata: ad.AnnData,
    resolution: float = 1.0,
    n_neighbors: int = 15,
    use_rep: str | None = None,
    key_added: str = "leiden",
    random_state: int = 0,
    umap: bool = True,
) -> ad.AnnData:
    """Build the neighbour graph, find Leiden clusters (``obs[key_added]``) and a UMAP."""
    use_rep = use_rep or adata.uns.get("schubfinder", {}).get("embedding", "X_pca")
    if use_rep not in adata.obsm:
        raise KeyError(f"Embedding {use_rep!r} not found; run schubfinder.integrate first.")
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep=use_rep, random_state=random_state)
    sc.tl.leiden(
        adata,
        resolution=resolution,
        key_added=key_added,
        random_state=random_state,
        flavor="igraph",
        n_iterations=2,
        directed=False,
    )
    if umap:
        sc.tl.umap(adata, random_state=random_state)
    adata.uns.setdefault("schubfinder", {})["clustering"] = {
        "method": "leiden",
        "resolution": resolution,
        "n_neighbors": n_neighbors,
        "embedding": use_rep,
        "n_clusters": int(adata.obs[key_added].nunique()),
    }
    logger.info("Found %d Leiden clusters at resolution %s.", adata.obs[key_added].nunique(), resolution)
    return adata


def cluster_markers(adata: ad.AnnData, groupby: str = "leiden", n_genes: int = 25) -> pd.DataFrame:
    """Top marker genes of each group versus all other cells (Wilcoxon rank-sum, log values).

    Returns a long table: group, rank, gene, log2 fold change, adjusted p-value,
    % of cells expressing the gene inside and outside the group.
    """
    sc.tl.rank_genes_groups(adata, groupby=groupby, method="wilcoxon", pts=True, key_added="rank_genes_" + groupby)
    df = sc.get.rank_genes_groups_df(adata, group=None, key="rank_genes_" + groupby)
    # The full result (every gene for every group) is kept as a table, not inside the AnnData:
    # with many clusters it is too large for the .h5ad file format.
    adata.uns.pop("rank_genes_" + groupby, None)
    if "group" not in df:
        df.insert(0, "group", adata.obs[groupby].cat.categories[0])
    df["rank"] = df.groupby("group", observed=True).cumcount() + 1
    df = df[df["rank"] <= n_genes]
    cols = {"names": "gene", "logfoldchanges": "log2_fold_change", "pvals_adj": "p_adj",
            "pct_nz_group": "pct_in_group", "pct_nz_reference": "pct_in_rest", "scores": "score"}
    df = df.rename(columns=cols)
    keep = ["group", "rank", "gene", "score", "log2_fold_change", "p_adj", "pct_in_group", "pct_in_rest"]
    return df[[c for c in keep if c in df.columns]].reset_index(drop=True)
