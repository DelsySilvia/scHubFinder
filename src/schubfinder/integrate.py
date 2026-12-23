"""Dimensionality reduction (PCA) and batch correction (Harmony).

* PCA:  Y = U S V^T, keep the first k components (default 50): P = U_k S_k
* Harmony iteratively moves each cell's PCA coordinates so that clusters mix across
  batches (samples, donors, labs or chemistries) while cell types stay apart.

The corrected embedding is stored in ``adata.obsm['X_pca_harmony']`` and its name in
``adata.uns['schubfinder']['embedding']`` so later steps know which one to use.
"""

from __future__ import annotations

import logging

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

logger = logging.getLogger(__name__)

INTEGRATION_METHODS = ("harmony", "none")


def run_pca(adata: ad.AnnData, n_comps: int = 50, random_state: int = 0) -> ad.AnnData:
    """PCA on highly variable genes, from Pearson residuals if present, else log values.

    Log values are scaled to unit variance (clipped at 10) first, as is standard.
    Result in ``obsm['X_pca']``.
    """
    if "highly_variable" in adata.var:
        hvg = adata.var["highly_variable"].to_numpy(dtype=bool)
    else:
        hvg = np.ones(adata.n_vars, dtype=bool)
    n_comps = int(min(n_comps, hvg.sum() - 1, adata.n_obs - 1))

    if "pearson_residuals" in adata.layers:
        data = np.asarray(adata.layers["pearson_residuals"][:, hvg], dtype=np.float32)
        source = "pearson_residuals"
    else:
        x = adata.X[:, hvg]
        sub = ad.AnnData(X=x.toarray() if hasattr(x, "toarray") else np.array(x))
        sc.pp.scale(sub, max_value=10)
        data = np.asarray(sub.X, dtype=np.float32)
        source = "log1p (scaled)"
    from sklearn.decomposition import PCA

    pca = PCA(n_components=n_comps, svd_solver="arpack" if n_comps < min(data.shape) - 1 else "full",
              random_state=random_state)
    adata.obsm["X_pca"] = pca.fit_transform(data - data.mean(0)).astype(np.float32)
    adata.uns["pca"] = {"variance_ratio": pca.explained_variance_ratio_, "variance": pca.explained_variance_}
    adata.uns.setdefault("schubfinder", {})["pca"] = {"n_comps": n_comps, "source": source}
    return adata


def run_harmony(
    adata: ad.AnnData,
    batch_key: str,
    basis: str = "X_pca",
    max_iter: int = 20,
    random_state: int = 0,
) -> ad.AnnData:
    """Batch-correct ``obsm[basis]`` with Harmony; result in ``obsm['X_pca_harmony']``."""
    try:
        import harmonypy
    except ImportError as err:  # pragma: no cover - harmonypy is a dependency
        raise ImportError("Harmony needs the 'harmonypy' package: pip install harmonypy") from err
    meta = pd.DataFrame({batch_key: adata.obs[batch_key].astype(str).to_numpy()})
    ho = harmonypy.run_harmony(
        np.asarray(adata.obsm[basis], dtype=np.float64),
        meta,
        batch_key,
        max_iter_harmony=max_iter,
        random_state=random_state,
        verbose=False,
    )
    corrected = np.asarray(ho.Z_corr)
    if corrected.shape[0] != adata.n_obs:  # harmonypy < 2 returns components x cells
        corrected = corrected.T
    adata.obsm["X_pca_harmony"] = corrected.astype(np.float32)
    return adata


def integrate(
    adata: ad.AnnData,
    batch_key: str | None = None,
    method: str = "harmony",
    n_comps: int = 50,
    random_state: int = 0,
) -> ad.AnnData:
    """Run PCA, then batch correction when there is more than one batch.

    Sets ``adata.uns['schubfinder']['embedding']`` to the embedding to use next.
    """
    if method not in INTEGRATION_METHODS:
        raise ValueError(f"method must be one of {INTEGRATION_METHODS}, not {method!r}")
    run_pca(adata, n_comps=n_comps, random_state=random_state)
    embedding = "X_pca"
    info = adata.uns.setdefault("schubfinder", {})
    if method != "none" and batch_key is not None:
        if batch_key not in adata.obs:
            raise KeyError(f"Batch column {batch_key!r} not found. Available: {list(adata.obs.columns)}")
        n_batches = adata.obs[batch_key].nunique()
        if n_batches < 2:
            logger.info("Only one batch in %r; skipping batch correction.", batch_key)
        else:
            logger.info("Correcting %d batches in %r with %s.", n_batches, batch_key, method)
            run_harmony(adata, batch_key, random_state=random_state)
            embedding = "X_pca_harmony"
    info["integration"] = {"method": method if embedding != "X_pca" else "none", "batch_key": batch_key}
    info["embedding"] = embedding
    return adata


def batch_mixing(adata: ad.AnnData, batch_key: str, basis: str, n_neighbors: int = 30) -> float:
    """Mean share of each cell's nearest neighbours that come from *other* batches,
    divided by the share expected if batches were perfectly mixed (1 = perfect, 0 = none)."""
    from sklearn.neighbors import NearestNeighbors

    x = np.asarray(adata.obsm[basis])
    batches = adata.obs[batch_key].astype(str).to_numpy()
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(x)
    idx = nn.kneighbors(x, return_distance=False)[:, 1:]
    other = (batches[idx] != batches[:, None]).mean()
    freq = pd.Series(batches).value_counts(normalize=True)
    expected = float(1 - (freq**2).sum())
    return float(other / expected)
