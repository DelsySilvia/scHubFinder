"""Quality control: find and remove low-quality cells, doublets and rarely seen genes.

Cut-offs are *data-driven* (median absolute deviation, MAD) instead of fixed numbers, so
the same defaults work for any tissue, disease, chemistry or sequencing depth. When a
sample/donor column is given, cut-offs are computed separately inside each sample.

Formulas (x = raw count of gene g in cell c):

* library size     n_c = sum_g x_gc
* genes detected   d_c = #{g : x_gc > 0}
* mitochondrial %  m_c = 100 * sum_{g in MT} x_gc / n_c
* outlier          |q_c - median(q)| > k * MAD(q),  MAD(q) = median(|q_c - median(q)|)
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

logger = logging.getLogger(__name__)

# Upper-cased prefixes work for human (MT-, RPL) and mouse (mt-, Rpl) gene symbols alike.
_MT_PREFIX = "MT-"
_RIBO_PREFIXES = ("RPS", "RPL")
_HB_PATTERN = r"^HB(?!P|E|S)[A-Z0-9]*$"  # haemoglobin genes, not HBP1 / HBEGF / HBS1L
# Ribosomal protein genes, cytoplasmic and mitochondrial (RPL13A, RPLP0, RPSA, MRPL12), but not
# kinases such as RPS6KA1.
_RIBO_PROTEIN_PATTERN = r"^(M?RP[LS]\d+[A-Z]?\d*|RPLP\d|RPSA|RPL\d+L|RPS4Y\d)$"


def technical_genes(genes) -> pd.Series:
    """True for mitochondrially encoded, ribosomal protein and haemoglobin genes.

    These genes are often the strongest hubs in protein networks and the strongest pathway
    hits (translation, respiration) for technical reasons, such as cell stress or ambient
    RNA, so the hub-gene and pathway steps leave them out by default. Works for human and
    mouse symbols.
    """
    names = pd.Index(genes).astype(str).str.upper()
    mask = (names.str.startswith(_MT_PREFIX) | names.str.match(_RIBO_PROTEIN_PATTERN)
            | names.str.match(_HB_PATTERN))
    return pd.Series(mask, index=pd.Index(genes))


@dataclass
class QCParams:
    """Settings for :func:`run_qc`. Defaults follow scverse best practice."""

    sample_key: str | None = None
    """obs column with the sample/donor ID; MAD cut-offs are computed per sample."""
    nmads: float = 5.0
    """k for log library size, log genes detected and % counts in top 20 genes."""
    nmads_mt: float = 3.0
    """k for mitochondrial % (upper side only)."""
    max_pct_mt: float | None = None
    """Optional hard ceiling on mitochondrial %, applied in addition to the MAD rule."""
    min_genes: int = 0
    """Optional hard floor on genes detected per cell."""
    min_cells: int = 3
    """Remove genes detected in fewer than this many cells."""
    remove_doublets: bool = True
    """Score doublets with Scrublet and remove predicted doublets."""
    random_state: int = 0


def annotate_gene_groups(adata: ad.AnnData) -> ad.AnnData:
    """Mark mitochondrial (``mt``), ribosomal (``ribo``) and haemoglobin (``hb``) genes in ``var``."""
    names = pd.Index(adata.var_names).astype(str).str.upper()
    adata.var["mt"] = names.str.startswith(_MT_PREFIX)
    adata.var["ribo"] = names.str.startswith(_RIBO_PREFIXES)
    adata.var["hb"] = names.str.match(_HB_PATTERN)
    if not adata.var["mt"].any():
        logger.warning(
            "No mitochondrial genes (names starting with 'MT-'/'mt-') found; the mitochondrial "
            "filter will have no effect. This is expected for single-nucleus data or gene IDs."
        )
    return adata


def calculate_qc_metrics(adata: ad.AnnData) -> ad.AnnData:
    """Add per-cell QC metrics to ``obs`` (counts, genes, % mitochondrial/ribosomal/haemoglobin)."""
    annotate_gene_groups(adata)
    percent_top = [20] if adata.n_vars > 20 else None
    original_x = adata.X
    if "counts" in adata.layers:
        adata.X = adata.layers["counts"]  # metrics are always computed on raw counts
    try:
        with warnings.catch_warnings():
            # scanpy >= 1.12 deprecates `inplace` but still needs it to write into obs/var.
            warnings.simplefilter("ignore", FutureWarning)
            sc.pp.calculate_qc_metrics(
                adata, qc_vars=["mt", "ribo", "hb"], percent_top=percent_top, log1p=True, inplace=True
            )
    finally:
        adata.X = original_x
    return adata


def mad_outlier(
    values,
    nmads: float,
    side: str = "both",
    groups=None,
) -> np.ndarray:
    """Flag values more than ``nmads`` median absolute deviations from the median.

    Parameters
    ----------
    values
        1-D array of a QC metric.
    nmads
        Number of MADs (k).
    side
        ``"both"``, ``"upper"`` (flag only high values) or ``"lower"``.
    groups
        Optional labels; the median and MAD are computed inside each group.
    """
    if side not in ("both", "upper", "lower"):
        raise ValueError("side must be 'both', 'upper' or 'lower'")
    values = np.asarray(values, dtype=np.float64)
    groups = np.zeros(values.shape[0], dtype=int) if groups is None else np.asarray(groups)
    flags = np.zeros(values.shape[0], dtype=bool)
    for group in pd.unique(groups):
        idx = groups == group
        v = values[idx]
        med = np.median(v)
        mad = np.median(np.abs(v - med))
        dev = v - med
        if side == "both":
            out = np.abs(dev) > nmads * mad
        elif side == "upper":
            out = dev > nmads * mad
        else:
            out = -dev > nmads * mad
        if mad == 0:  # all (or most) values identical: nothing is an outlier
            out = np.zeros_like(out)
        flags[idx] = out
    return flags


def flag_low_quality(adata: ad.AnnData, params: QCParams | None = None) -> ad.AnnData:
    """Add boolean ``obs`` columns marking low-quality cells and the reason.

    Adds ``qc_outlier_counts``, ``qc_outlier_genes``, ``qc_outlier_top20``, ``qc_outlier_mt``
    and ``qc_low_quality`` (any of them).
    """
    params = params or QCParams()
    if "total_counts" not in adata.obs:
        calculate_qc_metrics(adata)
    groups = _groups(adata, params.sample_key)
    obs = adata.obs

    obs["qc_outlier_counts"] = mad_outlier(obs["log1p_total_counts"], params.nmads, "both", groups)
    genes_out = mad_outlier(obs["log1p_n_genes_by_counts"], params.nmads, "both", groups)
    if params.min_genes:
        genes_out = genes_out | (np.asarray(obs["n_genes_by_counts"]) < params.min_genes)
    obs["qc_outlier_genes"] = genes_out
    if "pct_counts_in_top_20_genes" in obs:
        obs["qc_outlier_top20"] = mad_outlier(obs["pct_counts_in_top_20_genes"], params.nmads, "both", groups)
    else:
        obs["qc_outlier_top20"] = False
    mt_out = mad_outlier(obs["pct_counts_mt"], params.nmads_mt, "upper", groups)
    if params.max_pct_mt is not None:
        mt_out = mt_out | (np.asarray(obs["pct_counts_mt"]) > params.max_pct_mt)
    obs["qc_outlier_mt"] = mt_out

    obs["qc_low_quality"] = (
        obs["qc_outlier_counts"] | obs["qc_outlier_genes"] | obs["qc_outlier_top20"] | obs["qc_outlier_mt"]
    )
    return adata


def detect_doublets(adata: ad.AnnData, sample_key: str | None = None, random_state: int = 0) -> ad.AnnData:
    """Score doublets with Scrublet (run per sample if ``sample_key`` is given).

    Adds ``doublet_score`` and ``predicted_doublet`` to ``obs``. If Scrublet cannot run
    (for example a sample with very few cells), every cell is kept and a warning is logged.
    """
    adata.obs["doublet_score"] = np.nan
    adata.obs["predicted_doublet"] = False
    groups = _groups(adata, sample_key)
    for group in pd.unique(groups):
        idx = np.flatnonzero(groups == group)
        if idx.size < 100:
            logger.warning("Sample %s has only %d cells; skipping doublet detection for it.", group, idx.size)
            continue
        sub = ad.AnnData(X=adata.layers["counts"][idx].copy() if "counts" in adata.layers else adata.X[idx].copy())
        try:
            sc.pp.scrublet(sub, random_state=random_state, verbose=False)
        except Exception as err:  # noqa: BLE001 - Scrublet can fail on unusual data
            logger.warning("Doublet detection failed for sample %s (%s); keeping all its cells.", group, err)
            continue
        adata.obs.iloc[idx, adata.obs.columns.get_loc("doublet_score")] = sub.obs["doublet_score"].to_numpy()
        adata.obs.iloc[idx, adata.obs.columns.get_loc("predicted_doublet")] = (
            sub.obs["predicted_doublet"].fillna(False).to_numpy(dtype=bool)
        )
    return adata


def qc_summary(adata: ad.AnnData, sample_key: str | None = None) -> pd.DataFrame:
    """Count cells flagged for each reason, per sample (plus a total row)."""
    cols = ["qc_outlier_counts", "qc_outlier_genes", "qc_outlier_top20", "qc_outlier_mt"]
    obs = adata.obs.copy()
    if "predicted_doublet" in obs:
        cols.append("predicted_doublet")
    obs["removed"] = obs["qc_low_quality"] | obs.get("predicted_doublet", False)
    key = sample_key if sample_key else "_all"
    if not sample_key:
        obs[key] = "all"
    grouped = obs.groupby(key, observed=True)
    summary = pd.DataFrame({"cells_before": grouped.size()})
    for col in cols:
        summary[col.replace("qc_outlier_", "low_").replace("predicted_", "")] = grouped[col].sum().astype(int)
    summary["cells_removed"] = grouped["removed"].sum().astype(int)
    summary["cells_kept"] = summary["cells_before"] - summary["cells_removed"]
    summary["percent_kept"] = (100 * summary["cells_kept"] / summary["cells_before"]).round(1)
    if sample_key:
        total = summary.drop(columns="percent_kept").sum().to_frame("total").T
        total["percent_kept"] = round(100 * total["cells_kept"].iloc[0] / total["cells_before"].iloc[0], 1)
        summary = pd.concat([summary, total])
    summary.index.name = sample_key or "dataset"
    return summary


def run_qc(adata: ad.AnnData, params: QCParams | None = None) -> tuple[ad.AnnData, pd.DataFrame]:
    """Full quality control: metrics, outlier flags, doublets, then filtering.

    Returns the filtered AnnData (a new object) and a per-sample summary table.
    The unfiltered QC metrics stay available in the returned summary.
    """
    params = params or QCParams()
    if params.sample_key and params.sample_key not in adata.obs:
        raise KeyError(f"Sample column {params.sample_key!r} not found. Available: {list(adata.obs.columns)}")

    calculate_qc_metrics(adata)
    flag_low_quality(adata, params)
    if params.remove_doublets:
        detect_doublets(adata, params.sample_key, params.random_state)

    summary = qc_summary(adata, params.sample_key)
    keep = ~np.array(adata.obs["qc_low_quality"], dtype=bool)
    if params.remove_doublets:
        keep = keep & ~np.array(adata.obs["predicted_doublet"], dtype=bool)
    filtered = adata[keep].copy()
    if filtered.n_obs == 0:
        raise ValueError("Quality control removed every cell. Check the data or relax the QC settings.")

    n_genes_before = filtered.n_vars
    sc.pp.filter_genes(filtered, min_cells=params.min_cells)
    logger.info(
        "QC kept %d of %d cells and %d of %d genes.",
        filtered.n_obs,
        adata.n_obs,
        filtered.n_vars,
        n_genes_before,
    )
    filtered.uns.setdefault("schubfinder", {})["qc"] = {
        **{k: v for k, v in asdict(params).items() if v is not None},
        "cells_before": int(adata.n_obs),
        "cells_after": int(filtered.n_obs),
        "genes_before": int(n_genes_before),
        "genes_after": int(filtered.n_vars),
    }
    return filtered, summary


def plot_qc(adata: ad.AnnData, path: str | Path) -> Path:
    """Save histograms of the main QC metrics, coloured by kept vs removed cells.

    Call on the *unfiltered* object after :func:`run_qc` (which leaves the flags in ``obs``).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obs = adata.obs
    removed = np.array(obs["qc_low_quality"], dtype=bool)
    if "predicted_doublet" in obs:
        removed = removed | np.array(obs["predicted_doublet"], dtype=bool)
    panels = [
        ("log1p_total_counts", "Counts per cell (log)"),
        ("log1p_n_genes_by_counts", "Genes per cell (log)"),
        ("pct_counts_mt", "Mitochondrial reads (%)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for ax, (col, title) in zip(axes, panels):
        values = obs[col].to_numpy(dtype=float)
        bins = np.histogram_bin_edges(values[np.isfinite(values)], bins=60)
        ax.hist(values[~removed], bins=bins, color="#3b6ea8", label=f"kept ({(~removed).sum():,})")
        ax.hist(values[removed], bins=bins, color="#d1495b", alpha=0.8, label=f"removed ({removed.sum():,})")
        ax.set_title(title)
        ax.set_ylabel("Cells")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _groups(adata: ad.AnnData, sample_key: str | None) -> np.ndarray:
    if not sample_key:
        return np.zeros(adata.n_obs, dtype=int)
    if sample_key not in adata.obs:
        raise KeyError(f"Sample column {sample_key!r} not found. Available: {list(adata.obs.columns)}")
    return adata.obs[sample_key].astype(str).to_numpy()
