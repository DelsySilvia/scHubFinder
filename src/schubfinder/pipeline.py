"""Run the preprocessing steps (load, QC, normalize) in one call and save the results."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import anndata as ad
import pandas as pd

from .io import guess_species, load_data
from .normalize import NormalizeParams, run_normalization
from .qc import QCParams, plot_qc, run_qc

logger = logging.getLogger(__name__)


@dataclass
class PreprocessResult:
    adata: ad.AnnData
    qc_summary: pd.DataFrame
    files: dict[str, Path] = field(default_factory=dict)


def preprocess(
    data: str | Path | ad.AnnData,
    *,
    out_dir: str | Path | None = None,
    sample_key: str | None = None,
    condition_key: str | None = None,
    metadata: str | Path | pd.DataFrame | None = None,
    qc: QCParams | None = None,
    normalization: NormalizeParams | None = None,
) -> PreprocessResult:
    """Load a dataset, run quality control and normalization, and optionally save outputs.

    Parameters
    ----------
    data
        Path to the data (any supported format) or an AnnData with raw counts.
    out_dir
        If given, writes ``preprocessed.h5ad``, ``qc_summary.csv``, ``qc_metrics.png``
        and ``run_parameters.json`` there.
    sample_key
        obs column with the sample/donor ID (used for per-sample QC and HVG selection).
    condition_key
        obs column with the condition (e.g. disease vs control); checked and reported now,
        used by the differential expression steps later.
    metadata
        Optional per-cell metadata table to join by cell barcode.
    """
    if isinstance(data, ad.AnnData):
        from .io import add_metadata, prepare_counts

        adata = data.copy()
        if metadata is not None:
            adata = add_metadata(adata, metadata)
        adata = prepare_counts(adata)
    else:
        adata = load_data(data, metadata=metadata)

    for key, label in ((sample_key, "sample"), (condition_key, "condition")):
        if key is not None and key not in adata.obs:
            raise KeyError(f"The {label} column {key!r} is not in the cell metadata. Available: {list(adata.obs.columns)}")

    species = guess_species(adata.var_names)
    adata.uns.setdefault("schubfinder", {})["species"] = species
    logger.info("Loaded %d cells x %d genes (species guess: %s).", adata.n_obs, adata.n_vars, species)

    qc = qc or QCParams()
    if sample_key and qc.sample_key is None:
        qc.sample_key = sample_key
    normalization = normalization or NormalizeParams()
    if sample_key and normalization.batch_key is None:
        normalization.batch_key = sample_key

    filtered, summary = run_qc(adata, qc)
    run_normalization(filtered, normalization)

    if condition_key:
        filtered.uns["schubfinder"]["condition_key"] = condition_key
        counts = filtered.obs[condition_key].value_counts(dropna=False)
        logger.info("Cells per condition after QC: %s", counts.to_dict())
    if sample_key:
        filtered.uns["schubfinder"]["sample_key"] = sample_key

    result = PreprocessResult(adata=filtered, qc_summary=summary)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        result.files["h5ad"] = out / "preprocessed.h5ad"
        filtered.write_h5ad(result.files["h5ad"], compression="gzip")
        result.files["qc_summary"] = out / "qc_summary.csv"
        summary.to_csv(result.files["qc_summary"])
        result.files["qc_plot"] = plot_qc(adata, out / "qc_metrics.png")
        result.files["parameters"] = out / "run_parameters.json"
        result.files["parameters"].write_text(json.dumps(_jsonable(filtered.uns["schubfinder"]), indent=2))
    return result


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj
