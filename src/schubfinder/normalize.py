"""Normalization and highly variable gene (HVG) selection.

* Shifted log (default):  y_gc = ln(1 + 10^4 * x_gc / n_c)
* Analytic Pearson residuals (optional):
  z_gc = (x_gc - mu_gc) / sqrt(mu_gc + mu_gc^2 / theta),  mu_gc = n_c * sum_c x_gc / sum_gc x_gc
* HVGs: Seurat v3 variance-stabilising method on raw counts (per batch if a batch column is given).

Raw counts always stay in ``adata.layers["counts"]`` for later count-based steps.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import asdict, dataclass

import anndata as ad
import numpy as np
import scanpy as sc

logger = logging.getLogger(__name__)

NORMALIZATION_METHODS = ("log1p", "pearson")


@dataclass
class NormalizeParams:
    """Settings for :func:`run_normalization`."""

    method: str = "log1p"
    """``"log1p"`` (shifted log) or ``"pearson"`` (analytic Pearson residuals)."""
    target_sum: float = 1e4
    """Counts per cell after scaling, before the log (log1p only)."""
    theta: float = 100.0
    """Overdispersion for Pearson residuals."""
    n_top_genes: int = 2000
    """Number of highly variable genes to mark."""
    batch_key: str | None = None
    """obs column with sample/batch; HVGs are chosen across batches."""


def normalize_log1p(adata: ad.AnnData, target_sum: float = 1e4) -> ad.AnnData:
    """Shifted-log normalize from raw counts into ``X`` and ``layers['log1p']``."""
    adata.X = adata.layers["counts"].copy()
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    adata.layers["log1p"] = adata.X.copy()
    return adata


def select_hvgs(adata: ad.AnnData, n_top_genes: int = 2000, batch_key: str | None = None) -> ad.AnnData:
    """Mark highly variable genes in ``var['highly_variable']`` (Seurat v3 on raw counts)."""
    n_top = min(n_top_genes, adata.n_vars)
    if batch_key is not None and batch_key not in adata.obs:
        raise KeyError(f"Batch column {batch_key!r} not found. Available: {list(adata.obs.columns)}")
    if batch_key is not None and adata.obs[batch_key].nunique() < 2:
        batch_key = None
    try:
        with warnings.catch_warnings():
            # scanpy >= 1.12 renames layer/batch_key; the old names still work everywhere.
            warnings.simplefilter("ignore", FutureWarning)
            sc.pp.highly_variable_genes(
                adata, n_top_genes=n_top, flavor="seurat_v3", layer="counts", batch_key=batch_key, span=0.3
            )
    except ImportError:
        logger.warning("scikit-misc not installed; falling back to the 'seurat' HVG method on log data.")
        sc.pp.highly_variable_genes(adata, n_top_genes=n_top, flavor="seurat", batch_key=batch_key)
    except ValueError as err:
        # LOESS can fail on tiny or very sparse batches; retry without batches.
        if batch_key is None:
            raise
        logger.warning("Per-batch HVG selection failed (%s); retrying across all cells.", err)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            sc.pp.highly_variable_genes(adata, n_top_genes=n_top, flavor="seurat_v3", layer="counts", span=0.3)
    return adata


def pearson_residuals(adata: ad.AnnData, theta: float = 100.0) -> ad.AnnData:
    """Store analytic Pearson residuals in ``layers['pearson_residuals']`` (dense)."""
    n_values = adata.n_obs * adata.n_vars
    if n_values > 5e8:
        logger.warning(
            "Pearson residuals for %d cells x %d genes need about %.1f GB of memory.",
            adata.n_obs,
            adata.n_vars,
            n_values * 4 / 1e9,
        )
    result = sc.experimental.pp.normalize_pearson_residuals(
        adata, theta=theta, layer="counts", inplace=False
    )
    adata.layers["pearson_residuals"] = np.asarray(result["X"], dtype=np.float32)
    return adata


def run_normalization(adata: ad.AnnData, params: NormalizeParams | None = None) -> ad.AnnData:
    """Normalize counts and select HVGs.

    ``X`` always ends up holding shifted-log values (needed for plots and marker tests).
    With ``method="pearson"`` the residuals are also stored in ``layers['pearson_residuals']``
    for use in dimensionality reduction.
    """
    params = params or NormalizeParams()
    if params.method not in NORMALIZATION_METHODS:
        raise ValueError(f"method must be one of {NORMALIZATION_METHODS}, not {params.method!r}")
    if "counts" not in adata.layers:
        raise KeyError("Raw counts are missing from layers['counts']; load data with schubfinder.load_data.")

    normalize_log1p(adata, params.target_sum)
    select_hvgs(adata, params.n_top_genes, params.batch_key)
    if params.method == "pearson":
        pearson_residuals(adata, params.theta)

    adata.uns.setdefault("schubfinder", {})["normalization"] = {
        **{k: v for k, v in asdict(params).items() if v is not None},
        "n_hvg": int(adata.var["highly_variable"].sum()),
    }
    logger.info("Normalized with %s; %d highly variable genes.", params.method, adata.var["highly_variable"].sum())
    return adata
