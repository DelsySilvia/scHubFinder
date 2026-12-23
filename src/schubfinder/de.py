"""Disease-versus-control differential expression within each cell type.

Main method: **pseudobulk DESeq2**. Counts are summed per sample within each cell type,

    K_gs = sum_{c in sample s, cell type t} x_gc

and tested with a negative-binomial model (PyDESeq2):

    K_gs ~ NB(mu_gs, alpha_g),  mu_gs = s_s * q_gs,  log2 q_gs = sum_r X_sr beta_gr

with median-of-ratios size factors and a Wald test on the condition coefficient. Samples
(donors), not cells, are the replicates, which avoids the inflated false-positive rate of
cell-level tests.

Fallback, when a cell type has fewer than ``min_samples`` samples in either group:
**Wilcoxon rank-sum** at the cell level, flagged ``method = "wilcoxon (exploratory)"``.

For every tested gene the table also reports the share of cells expressing it in each
group and the cell-level AUC = U / (n1 * n0), the probability that a random disease cell
expresses the gene more than a random control cell.
"""

from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, stats

logger = logging.getLogger(__name__)

_CONTROL_PATTERN = re.compile(r"^(control|ctrl|healthy|normal|hc|wt|wild[ _-]?type|ref|reference|baseline|non[ _-]?disease)", re.I)


@dataclass
class DEParams:
    """Settings for :func:`differential_expression`."""

    condition_key: str
    """obs column with the condition (e.g. disease vs control)."""
    sample_key: str | None = None
    """obs column with the sample/donor ID. Needed for pseudobulk."""
    groupby: str = "cell_type"
    """obs column with cell types; each is tested separately."""
    reference: str | None = None
    """Control level. Guessed from names such as 'control', 'healthy', 'normal' if not given."""
    test_levels: list[str] | None = None
    """Levels compared against the reference (default: every other level)."""
    covariates: list[str] | None = None
    """Extra sample-level obs columns for the design (e.g. sex, batch)."""
    min_cells: int = 10
    """Minimum cells of a cell type in a sample for that sample to count as a replicate."""
    min_samples: int = 2
    """Minimum replicates per group for pseudobulk; fewer means Wilcoxon fallback."""
    min_counts: int = 10
    """Pseudobulk genes with fewer total counts are not tested."""
    n_cpus: int = 1


def guess_reference(levels) -> str:
    """Pick the control level from its name, else the first level alphabetically."""
    levels = sorted(map(str, levels))
    for level in levels:
        if _CONTROL_PATTERN.match(level.strip()):
            return level
    logger.warning("Could not tell which condition is the control; using %r. Set reference= to change.", levels[0])
    return levels[0]


def pseudobulk(
    adata: ad.AnnData,
    sample_key: str,
    cell_mask: np.ndarray | None = None,
    min_cells: int = 10,
    sample_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sum raw counts per sample.

    Returns (counts: samples x genes, metadata: samples x ``sample_cols`` plus ``n_cells``).
    Samples with fewer than ``min_cells`` cells are dropped.
    """
    counts = adata.layers["counts"] if "counts" in adata.layers else adata.X
    obs = adata.obs
    if cell_mask is not None:
        counts = counts[cell_mask]
        obs = obs[cell_mask]
    samples = obs[sample_key].astype(str).to_numpy()
    uniq, inverse = np.unique(samples, return_inverse=True)
    indicator = sparse.csr_matrix((np.ones(len(samples)), (inverse, np.arange(len(samples)))), shape=(len(uniq), len(samples)))
    summed = indicator @ counts
    summed = summed.toarray() if sparse.issparse(summed) else np.asarray(summed)
    df = pd.DataFrame(np.rint(summed).astype(np.int64), index=uniq, columns=adata.var_names.astype(str))

    meta = pd.DataFrame(index=uniq)
    meta["n_cells"] = np.bincount(inverse, minlength=len(uniq))
    for col in sample_cols or []:
        per_sample = obs.groupby(obs[sample_key].astype(str), observed=True)[col].agg(lambda s: s.astype(str).mode().iat[0])
        n_values = obs.groupby(obs[sample_key].astype(str), observed=True)[col].nunique()
        if (n_values > 1).any():
            logger.warning("Column %r varies within a sample; using each sample's most common value.", col)
        meta[col] = per_sample.reindex(uniq).to_numpy()
    keep = meta["n_cells"].to_numpy() >= min_cells
    return df[keep], meta[keep]


def run_deseq2(
    counts: pd.DataFrame,
    metadata: pd.DataFrame,
    condition_key: str,
    reference: str,
    test_level: str,
    covariates: list[str] | None = None,
    min_counts: int = 10,
    n_cpus: int = 1,
) -> pd.DataFrame:
    """PyDESeq2 Wald test of ``test_level`` vs ``reference`` on a pseudobulk matrix."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.default_inference import DefaultInference
    from pydeseq2.ds import DeseqStats

    keep_genes = counts.sum(axis=0) >= min_counts
    counts = counts.loc[:, keep_genes]
    meta = metadata.copy()
    factors = [condition_key] + [c for c in (covariates or []) if c != condition_key]
    for col in factors:
        meta[col] = meta[col].astype(str).str.replace(r"[^0-9A-Za-z.]", "-", regex=True)
    ref, test = (re.sub(r"[^0-9A-Za-z.]", "-", str(v)) for v in (reference, test_level))
    # Covariates that are constant or identical to the condition would make the design singular.
    usable = [condition_key]
    for col in factors[1:]:
        if meta[col].nunique() > 1 and not (pd.crosstab(meta[col], meta[condition_key]) > 0).sum(1).eq(1).all():
            usable.append(col)
        else:
            logger.warning("Dropping covariate %r: it is constant or confounded with the condition.", col)
    design = "~" + " + ".join(_q(c) for c in reversed(usable))

    inference = DefaultInference(n_cpus=n_cpus)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dds = DeseqDataSet(counts=counts, metadata=meta[usable], design=design, refit_cooks=True,
                           inference=inference, quiet=True)
        dds.deseq2()
        res = DeseqStats(dds, contrast=[condition_key, test, ref], inference=inference, quiet=True)
        res.summary()
    out = res.results_df.rename(columns={"log2FoldChange": "log2_fold_change", "pvalue": "p_value",
                                         "padj": "p_adj", "baseMean": "base_mean", "lfcSE": "lfc_se"})
    out.index.name = "gene"
    return out[["base_mean", "log2_fold_change", "lfc_se", "stat", "p_value", "p_adj"]]


def _q(col: str) -> str:
    return col if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", col) else f"Q('{col}')"


def cell_level_stats(x, is_test: np.ndarray) -> pd.DataFrame:
    """Per gene: % expressing in test/reference cells, mean log difference, AUC, Wilcoxon p."""
    x = x.tocsc() if sparse.issparse(x) else np.asarray(x)
    n1, n0 = int(is_test.sum()), int((~is_test).sum())
    xt, xr = x[is_test], x[~is_test]
    nz = lambda m: np.asarray((m > 0).sum(0)).ravel()  # noqa: E731
    mean = lambda m: np.asarray(m.mean(0)).ravel()  # noqa: E731
    pct_test, pct_ref = nz(xt) / max(n1, 1), nz(xr) / max(n0, 1)
    auc = np.full(x.shape[1], 0.5)
    pvals = np.ones(x.shape[1])
    if n1 and n0:
        for start in range(0, x.shape[1], 500):
            block = x[:, start:start + 500]
            block = block.toarray() if sparse.issparse(block) else block
            ranks = stats.rankdata(block, axis=0)
            r1 = ranks[is_test].sum(0)
            u = r1 - n1 * (n1 + 1) / 2
            auc[start:start + 500] = u / (n1 * n0)
            with np.errstate(invalid="ignore", divide="ignore"):
                res = stats.mannwhitneyu(block[is_test], block[~is_test], axis=0, method="asymptotic")
            pvals[start:start + 500] = np.nan_to_num(res.pvalue, nan=1.0)
    diff = mean(xt) - mean(xr)
    return pd.DataFrame({"pct_test": pct_test, "pct_reference": pct_ref, "auc": auc,
                         "mean_log_diff": diff, "wilcoxon_p": pvals})


def bh_adjust(p) -> np.ndarray:
    """Benjamini–Hochberg q-values: q_(i) = min_{j>=i} M * p_(j) / j."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = pv.size
    if m == 0:
        return out
    order = np.argsort(pv)
    scaled = pv[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(scaled[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.minimum(q, 1)
    out[ok] = res
    return out


def differential_expression(adata: ad.AnnData, params: DEParams) -> pd.DataFrame:
    """Test every cell type for differences between each test condition and the reference.

    Returns a long table with one row per (cell type, comparison, gene).
    """
    obs = adata.obs
    for key in (params.condition_key, params.groupby):
        if key not in obs:
            raise KeyError(f"Column {key!r} not found. Available: {list(obs.columns)}")
    if params.sample_key and params.sample_key not in obs:
        raise KeyError(f"Sample column {params.sample_key!r} not found. Available: {list(obs.columns)}")
    conditions = obs[params.condition_key].dropna().astype(str)
    levels = sorted(conditions.unique())
    if len(levels) < 2:
        raise ValueError(f"Column {params.condition_key!r} has only one condition ({levels}); nothing to compare.")
    reference = params.reference or guess_reference(levels)
    if reference not in levels:
        raise ValueError(f"Reference {reference!r} is not a level of {params.condition_key!r}: {levels}")
    tests = params.test_levels or [lv for lv in levels if lv != reference]

    log_x = adata.layers["log1p"] if "log1p" in adata.layers else adata.X
    cond = obs[params.condition_key].astype(str).to_numpy()
    groups = obs[params.groupby].astype(str).to_numpy()
    tables = []
    for test in tests:
        for cell_type in sorted(pd.unique(groups)):
            in_type = groups == cell_type
            mask = in_type & np.isin(cond, [test, reference])
            is_test_all = cond[mask] == test
            if is_test_all.sum() < 3 or (~is_test_all).sum() < 3:
                logger.info("Skipping %s (%s vs %s): fewer than 3 cells in a group.", cell_type, test, reference)
                continue
            cell = cell_level_stats(log_x[mask], is_test_all)
            cell.index = adata.var_names

            method, table, n_test, n_ref = None, None, 0, 0
            if params.sample_key:
                counts, meta = pseudobulk(adata, params.sample_key, mask, params.min_cells,
                                          [params.condition_key] + list(params.covariates or []))
                n_test = int((meta[params.condition_key] == test).sum())
                n_ref = int((meta[params.condition_key] == reference).sum())
                if min(n_test, n_ref) >= params.min_samples:
                    try:
                        table = run_deseq2(counts, meta, params.condition_key, reference, test,
                                           params.covariates, params.min_counts, params.n_cpus)
                        method = "pseudobulk DESeq2"
                    except Exception as err:  # noqa: BLE001 - fall back rather than stop the run
                        logger.warning("DESeq2 failed for %s (%s); using Wilcoxon instead.", cell_type, err)
            if table is None:
                logger.warning(
                    "%s (%s vs %s): only %d vs %d samples with >= %d cells; using cell-level Wilcoxon. "
                    "Treat these results as exploratory.", cell_type, test, reference, n_test, n_ref, params.min_cells,
                )
                expressed = (cell["pct_test"] > 0.01) | (cell["pct_reference"] > 0.01)
                table = pd.DataFrame(index=adata.var_names[expressed.to_numpy()])
                table.index.name = "gene"
                sub = cell.loc[table.index]
                table["base_mean"] = np.nan
                table["log2_fold_change"] = sub["mean_log_diff"].to_numpy() / np.log(2)
                table["lfc_se"] = np.nan
                table["stat"] = np.nan
                table["p_value"] = sub["wilcoxon_p"].to_numpy()
                table["p_adj"] = bh_adjust(table["p_value"])
                method = "wilcoxon (exploratory)"

            table = table.join(cell[["pct_test", "pct_reference", "auc"]], how="left")
            table.insert(0, "cell_type", cell_type)
            table.insert(1, "comparison", f"{test} vs {reference}")
            table["method"] = method
            table["n_samples_test"] = n_test
            table["n_samples_reference"] = n_ref
            table["n_cells_test"] = int(is_test_all.sum())
            table["n_cells_reference"] = int((~is_test_all).sum())
            tables.append(table.reset_index())
    if not tables:
        raise ValueError("No cell type had enough cells in both conditions to test.")
    result = pd.concat(tables, ignore_index=True)
    adata.uns.setdefault("schubfinder", {})["de"] = {
        "condition_key": params.condition_key, "reference": reference, "test_levels": list(tests),
        "sample_key": params.sample_key, "groupby": params.groupby, "covariates": list(params.covariates or []),
        "methods": sorted(result["method"].unique().tolist()),
    }
    return result
