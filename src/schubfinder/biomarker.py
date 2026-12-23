"""Biomarker ranking, marker-panel selection and robustness.

Composite biomarker score for each significant gene (q < ``alpha``):

    B_g = |log2FC_g| * sqrt(-log10 q_g) * |2 * AUC_g - 1| * (|pct_test - pct_reference| + 1) / 2

It rewards effect size, statistical strength, how well the gene separates single cells
(AUC) and how much the share of expressing cells differs. The detection term uses the
absolute difference so genes lost in disease rank like genes gained. Ranks by each
criterion are also reported separately.

Marker panel: L1-penalised (LASSO) logistic regression on cells of one cell type, with
cross-validation **grouped by sample**: models are always scored on donors they never saw.

    min_beta  -sum_i [y_i log s(x_i'b) + (1 - y_i) log(1 - s(x_i'b))] + lambda * ||b||_1

Robustness: the panel is refit on bootstrap resamples of donors and the share of resamples
that select each gene is reported.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def biomarker_scores(de: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Add the composite ``biomarker_score`` and per-criterion ranks to a DE table.

    Ranks are computed within each (cell type, comparison). Genes with q >= alpha get a
    score of 0. The table is returned sorted by cell type, comparison and score.
    """
    df = de.copy()
    q = df["p_adj"].fillna(1.0).clip(lower=1e-300)
    strength = np.sqrt(-np.log10(q))
    lfc = df["log2_fold_change"].abs().fillna(0)
    discrim = (2 * df["auc"].fillna(0.5) - 1).abs()
    detect = ((df["pct_test"] - df["pct_reference"]).abs().fillna(0) + 1) / 2
    score = lfc * strength * discrim * detect
    df["biomarker_score"] = np.where(q < alpha, score, 0.0)
    df["direction"] = np.where(df["log2_fold_change"] >= 0, "up", "down")
    keys = ["cell_type", "comparison"]
    grouped = df.groupby(keys, observed=True)
    df["rank_score"] = grouped["biomarker_score"].rank(ascending=False, method="min")
    df["rank_lfc"] = lfc.groupby([df[k] for k in keys], observed=True).rank(ascending=False, method="min")
    df["rank_q"] = q.groupby([df[k] for k in keys], observed=True).rank(ascending=True, method="min")
    df["rank_auc"] = discrim.groupby([df[k] for k in keys], observed=True).rank(ascending=False, method="min")
    return df.sort_values(keys + ["biomarker_score"], ascending=[True, True, False]).reset_index(drop=True)


def top_biomarkers(scored: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """The ``n`` best-scoring significant genes per cell type and comparison."""
    sig = scored[scored["biomarker_score"] > 0]
    return sig.groupby(["cell_type", "comparison"], observed=True, group_keys=False).head(n).reset_index(drop=True)


def l1_logistic(c: float, random_state: int = 0):
    """L1-penalised logistic regression with inverse penalty strength ``c`` (= 1 / lambda).

    Works with scikit-learn before and after 1.8, which replaced ``penalty``/``C`` with
    ``l1_ratio``/``alpha``.
    """
    import inspect

    from sklearn.linear_model import LogisticRegression

    params = inspect.signature(LogisticRegression).parameters
    common = dict(max_iter=5000, random_state=random_state, class_weight="balanced")
    if "penalty" in params:
        return LogisticRegression(penalty="l1", C=c, solver="liblinear", **common)
    return LogisticRegression(alpha=1.0 / c, l1_ratio=1.0, solver="saga", **common)


@dataclass
class PanelResult:
    cell_type: str
    comparison: str
    genes: pd.DataFrame
    """Panel genes with coefficient, direction and bootstrap selection frequency."""
    metrics: dict
    """Held-out-donor ROC-AUC, sensitivity, specificity, per-sample accuracy, settings."""


def select_panel(
    adata: ad.AnnData,
    candidates: list[str],
    condition_key: str,
    sample_key: str,
    reference: str,
    test_level: str,
    cell_mask: np.ndarray | None = None,
    max_genes: int = 10,
    n_bootstrap: int = 50,
    random_state: int = 0,
    max_cells_per_sample: int = 300,
) -> tuple[pd.DataFrame, dict]:
    """LASSO logistic panel with donor-grouped nested cross-validation and bootstrap.

    Returns (genes table, metrics dict). ``candidates`` are usually the top biomarkers.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(random_state)
    obs = adata.obs
    mask = np.ones(adata.n_obs, dtype=bool) if cell_mask is None else np.array(cell_mask, dtype=bool)
    cond = obs[condition_key].astype(str).to_numpy()
    mask &= np.isin(cond, [reference, test_level])
    # Cap cells per sample so large donors do not dominate the fit.
    idx = []
    samples_all = obs[sample_key].astype(str).to_numpy()
    for s in np.unique(samples_all[mask]):
        cells = np.flatnonzero(mask & (samples_all == s))
        if cells.size > max_cells_per_sample:
            cells = rng.choice(cells, max_cells_per_sample, replace=False)
        idx.append(cells)
    idx = np.sort(np.concatenate(idx))
    genes = [g for g in dict.fromkeys(candidates) if g in adata.var_names]
    if len(genes) < 2:
        raise ValueError("Need at least 2 candidate genes for a panel.")
    log_x = adata.layers["log1p"] if "log1p" in adata.layers else adata.X
    x = log_x[idx][:, adata.var_names.get_indexer(genes)]
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    y = (cond[idx] == test_level).astype(int)
    groups = samples_all[idx]

    sample_label = pd.Series(y, index=groups).groupby(level=0).first()
    n_pos, n_neg = int(sample_label.sum()), int((1 - sample_label).sum())
    if min(n_pos, n_neg) < 2:
        raise ValueError(f"Need at least 2 samples per condition for a panel (have {n_pos} vs {n_neg}).")
    n_outer = min(5, n_pos, n_neg)
    c_grid = np.logspace(-3, 3, 13)

    def fit_best_c(x_tr, y_tr, g_tr):
        """Inner CV over donors: pick the strongest penalty within 1 SE of the best AUC."""
        lab = pd.Series(y_tr, index=g_tr).groupby(level=0).first()
        k = min(3, int(lab.sum()), int((1 - lab).sum()))
        if k < 2:
            return 0.1
        inner = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=random_state)
        scores = np.zeros((k, len(c_grid)))
        for f, (tr, te) in enumerate(inner.split(x_tr, y_tr, g_tr)):
            for j, c in enumerate(c_grid):
                model = _lasso(c, random_state).fit(x_tr[tr], y_tr[tr])
                p = model.predict_proba(x_tr[te])[:, 1]
                scores[f, j] = roc_auc_score(y_tr[te], p) if len(np.unique(y_tr[te])) == 2 else 0.5
        mean, se = scores.mean(0), scores.std(0) / np.sqrt(k)
        best = mean.argmax()
        ok = np.flatnonzero(mean >= mean[best] - se[best])
        return float(c_grid[ok.min()])

    def _lasso(c, seed):
        return make_pipeline(StandardScaler(), l1_logistic(c, seed))

    outer = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=random_state)
    prob = np.full(len(y), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, te in outer.split(x, y, groups):
            c = fit_best_c(x[tr], y[tr], groups[tr])
            model = _lasso(c, random_state).fit(x[tr], y[tr])
            prob[te] = model.predict_proba(x[te])[:, 1]

        final_c = fit_best_c(x, y, groups)
        final = _lasso(final_c, random_state).fit(x, y)
        coef = final[-1].coef_.ravel()

        # Bootstrap over donors (within each condition) at the chosen penalty.
        uniq = sample_label.index.to_numpy()
        pos, neg = uniq[sample_label.to_numpy() == 1], uniq[sample_label.to_numpy() == 0]
        freq = np.zeros(len(genes))
        for _ in range(n_bootstrap):
            chosen = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
            rows = np.concatenate([np.flatnonzero(groups == s) for s in chosen])
            boot = _lasso(final_c, random_state).fit(x[rows], y[rows])
            freq += boot[-1].coef_.ravel() != 0
        freq /= max(n_bootstrap, 1)

    pred = prob >= 0.5
    per_sample = pd.DataFrame({"sample": groups, "y": y, "p": prob}).groupby("sample").agg(y=("y", "first"), p=("p", "mean"))
    table = pd.DataFrame({"gene": genes, "coefficient": coef, "selection_frequency": freq})
    table["direction"] = np.where(table["coefficient"] >= 0, "up", "down")
    table = table[table["coefficient"] != 0].copy()
    table = table.reindex(table["coefficient"].abs().sort_values(ascending=False).index).head(max_genes)
    metrics = {
        "roc_auc_heldout_donors": float(roc_auc_score(y, prob)),
        "sensitivity": float(pred[y == 1].mean()),
        "specificity": float((~pred[y == 0]).mean()),
        "sample_accuracy": float(((per_sample["p"] >= 0.5).astype(int) == per_sample["y"]).mean()),
        "n_samples_test": n_pos,
        "n_samples_reference": n_neg,
        "n_cells": int(len(y)),
        "outer_folds": int(n_outer),
        "C": final_c,
        "n_candidates": len(genes),
        "n_bootstrap": int(n_bootstrap),
    }
    if min(n_pos, n_neg) < 3:
        metrics["warning"] = "Fewer than 3 donors per group: panel performance is exploratory."
    return table.reset_index(drop=True), metrics


def select_panels(
    adata: ad.AnnData,
    scored: pd.DataFrame,
    condition_key: str,
    sample_key: str,
    groupby: str = "cell_type",
    n_candidates: int = 30,
    **kwargs,
) -> list[PanelResult]:
    """Run :func:`select_panel` for every cell type/comparison with significant genes."""
    results = []
    top = top_biomarkers(scored, n_candidates)
    for (cell_type, comparison), sub in top.groupby(["cell_type", "comparison"], observed=True):
        test, reference = comparison.split(" vs ", 1)
        mask = adata.obs[groupby].astype(str).to_numpy() == cell_type
        try:
            genes, metrics = select_panel(adata, sub["gene"].tolist(), condition_key, sample_key,
                                          reference, test, cell_mask=mask, **kwargs)
        except ValueError as err:
            logger.warning("No panel for %s (%s): %s", cell_type, comparison, err)
            continue
        results.append(PanelResult(cell_type, comparison, genes, metrics))
    return results
