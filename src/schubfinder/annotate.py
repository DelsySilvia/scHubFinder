"""Cell-type annotation, with no tissue hard-coded.

Three routes, used in this order of preference:

1. **Existing labels**: if the dataset already has a cell-type column, it is used as is.
2. **CellTypist**: pre-trained logistic-regression models for many human and mouse
   tissues (https://www.celltypist.org/models). The user picks the model that fits the
   tissue, e.g. ``Immune_All_Low.pkl`` for blood or ``Adult_Human_Skin.pkl`` for skin. A
   model file trained on any reference can also be given.
3. **Marker-gene scores**: the user supplies marker lists per cell type; each cell's
   score for a set S is mean expression of S minus that of matched random control genes,
   and each cluster gets the cell type with the highest average score.

The final label is written to ``obs['cell_type']``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

logger = logging.getLogger(__name__)


def annotate_celltypist(
    adata: ad.AnnData,
    model,
    over_clustering: str | None = "leiden",
    majority_voting: bool = True,
) -> ad.AnnData:
    """Predict cell types with CellTypist.

    ``model`` is a built-in model name (downloaded on first use), a path to a ``.pkl``
    model file or a :class:`celltypist.models.Model`. Adds ``celltypist_label``,
    ``celltypist_conf`` and, with majority voting, ``celltypist_majority`` to ``obs``.
    """
    try:
        import celltypist
        from celltypist import models
    except ImportError as err:  # pragma: no cover
        raise ImportError("Cell-type prediction needs the 'celltypist' package: pip install celltypist") from err

    if isinstance(model, (str, Path)):
        path = Path(model)
        if path.exists():
            model = models.Model.load(str(path))
        else:
            name = path.name if path.suffix == ".pkl" else f"{path.name}.pkl"
            models.download_models(model=name)
            model = models.Model.load(name)

    # CellTypist expects log1p(CPM 10^4) values for all genes in X.
    query = ad.AnnData(X=adata.layers["log1p"] if "log1p" in adata.layers else adata.X,
                       obs=pd.DataFrame(index=adata.obs_names), var=pd.DataFrame(index=adata.var_names))
    overlap = query.var_names.isin(model.features).sum()
    if overlap < 0.3 * len(model.features):
        logger.warning(
            "Only %d of the model's %d genes are in the data; check the species and the model choice.",
            overlap, len(model.features),
        )
    over = None
    if majority_voting and over_clustering and over_clustering in adata.obs:
        over = adata.obs[over_clustering].astype(str).to_numpy()
    result = celltypist.annotate(query, model=model, majority_voting=majority_voting and over is not None,
                                 over_clustering=over)
    labels = result.predicted_labels
    adata.obs["celltypist_label"] = pd.Categorical(labels["predicted_labels"].to_numpy())
    adata.obs["celltypist_conf"] = result.probability_matrix.max(axis=1).to_numpy()
    if "majority_voting" in labels:
        adata.obs["celltypist_majority"] = pd.Categorical(labels["majority_voting"].to_numpy())
    return adata


def load_marker_sets(source) -> dict[str, list[str]]:
    """Read marker gene sets from a dict, a JSON file ({"T cell": ["CD3E", ...]}) or a
    two-column CSV/TSV table (cell_type, gene)."""
    if isinstance(source, dict):
        return {str(k): list(v) for k, v in source.items()}
    path = Path(source)
    if path.suffix.lower() == ".json":
        return {str(k): list(v) for k, v in json.loads(path.read_text()).items()}
    sep = "," if path.suffix.lower() == ".csv" else "\t"
    df = pd.read_csv(path, sep=sep)
    if df.shape[1] < 2:
        raise ValueError("Marker table needs two columns: cell type and gene.")
    ct, gene = df.columns[:2]
    return {str(k): v[gene].astype(str).tolist() for k, v in df.groupby(ct)}


def score_marker_sets(
    adata: ad.AnnData,
    markers,
    groupby: str = "leiden",
    min_genes: int = 2,
    random_state: int = 0,
) -> ad.AnnData:
    """Score each cell for each marker set and label each cluster by its best set.

    Adds ``score_<cell type>`` columns and ``marker_label`` to ``obs``. Sets with fewer
    than ``min_genes`` genes present in the data are skipped with a warning.
    Matching of gene names ignores case, so human and mouse symbols both work.
    """
    markers = load_marker_sets(markers)
    upper = {g.upper(): g for g in adata.var_names}
    scored = []
    for cell_type, genes in markers.items():
        present = sorted({upper[g.upper()] for g in genes if g.upper() in upper})
        if len(present) < min_genes:
            logger.warning("Skipping %r: only %d of its marker genes are in the data.", cell_type, len(present))
            continue
        col = f"score_{cell_type}"
        sc.tl.score_genes(adata, present, score_name=col, random_state=random_state, use_raw=False)
        scored.append((cell_type, col))
    if not scored:
        raise ValueError("None of the marker sets has enough genes in the data.")
    cols = [c for _, c in scored]
    names = np.array([t for t, _ in scored])
    if groupby in adata.obs:
        mean = adata.obs.groupby(groupby, observed=True)[cols].mean()
        best = pd.Series(names[mean.to_numpy().argmax(1)], index=mean.index)
        adata.obs["marker_label"] = pd.Categorical(adata.obs[groupby].map(best).astype(str))
    else:
        adata.obs["marker_label"] = pd.Categorical(names[adata.obs[cols].to_numpy().argmax(1)])
    return adata


def annotate(
    adata: ad.AnnData,
    cell_type_key: str | None = None,
    celltypist_model=None,
    markers=None,
    groupby: str = "leiden",
) -> ad.AnnData:
    """Set ``obs['cell_type']`` from existing labels, CellTypist, marker scores or clusters.

    If none of the three sources is given, clusters are used as provisional cell types
    (``cluster_<n>``) and a warning suggests how to label them.
    """
    info = adata.uns.setdefault("schubfinder", {})
    if cell_type_key:
        if cell_type_key not in adata.obs:
            raise KeyError(f"Cell-type column {cell_type_key!r} not found. Available: {list(adata.obs.columns)}")
        labels, source = adata.obs[cell_type_key].astype(str), f"existing column {cell_type_key!r}"
        if celltypist_model is not None or markers is not None:
            logger.info("Using existing labels; CellTypist/marker results are added alongside.")
    if celltypist_model is not None:
        annotate_celltypist(adata, celltypist_model, over_clustering=groupby)
    if markers is not None:
        score_marker_sets(adata, markers, groupby=groupby)

    if not cell_type_key:
        if celltypist_model is not None:
            col = "celltypist_majority" if "celltypist_majority" in adata.obs else "celltypist_label"
            labels, source = adata.obs[col].astype(str), f"CellTypist ({_model_name(celltypist_model)})"
        elif markers is not None:
            labels, source = adata.obs["marker_label"].astype(str), "marker-gene scores"
        else:
            labels, source = "cluster_" + adata.obs[groupby].astype(str), "Leiden clusters (no labels)"
            logger.warning(
                "No cell-type labels given: clusters are used as cell types. Provide a CellTypist "
                "model for your tissue, a marker gene list or an existing label column."
            )
    adata.obs["cell_type"] = pd.Categorical(labels.to_numpy())
    info["annotation"] = {"source": source, "n_cell_types": int(adata.obs["cell_type"].nunique())}
    return adata


def _model_name(model) -> str:
    if isinstance(model, (str, Path)):
        return Path(model).name
    return getattr(model, "description", {}).get("details", "") or "custom model"
