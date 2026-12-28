"""Run the preprocessing steps (load, QC, normalize) in one call and save the results."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import anndata as ad
import pandas as pd

from .annotate import annotate
from .biomarker import biomarker_scores, select_panels, top_biomarkers
from .coexpression import find_all_modules
from .de import DEParams, differential_expression
from .enrichment import DEFAULT_LIBRARIES, enrich_cell_types, load_gene_sets
from .network import hub_genes_for_cell_type, load_edge_list
from .report import build_report
from .cluster import cluster, cluster_markers
from .integrate import integrate
from .io import check_single_cell, guess_species, load_data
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
    check_single_cell(adata)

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


def cluster_and_annotate(
    adata: ad.AnnData | str | Path,
    *,
    out_dir: str | Path | None = None,
    batch_key: str | None = None,
    integration: str = "harmony",
    n_comps: int = 50,
    resolution: float = 1.0,
    n_neighbors: int = 15,
    cell_type_key: str | None = None,
    celltypist_model=None,
    markers=None,
    random_state: int = 0,
) -> PreprocessResult:
    """Batch correction, clustering, UMAP and cell-type annotation on preprocessed data.

    ``batch_key`` defaults to the sample column given to :func:`preprocess`. If
    ``out_dir`` is given, writes ``clustered.h5ad``, ``umap.png``, ``cluster_markers.csv``
    and ``cell_type_composition.csv`` (cells per sample and cell type).
    """
    if not isinstance(adata, ad.AnnData):
        adata = ad.read_h5ad(adata)
    info = adata.uns.setdefault("schubfinder", {})
    if "normalization" not in info:
        raise ValueError("Run schubfinder.preprocess first (the data are not normalized yet).")
    batch_key = batch_key or info.get("sample_key")

    integrate(adata, batch_key=batch_key, method=integration, n_comps=n_comps, random_state=random_state)
    cluster(adata, resolution=resolution, n_neighbors=n_neighbors, random_state=random_state)
    annotate(adata, cell_type_key=cell_type_key, celltypist_model=celltypist_model, markers=markers)
    markers_df = cluster_markers(adata, groupby="leiden")
    sample_key = info.get("sample_key")
    composition = pd.crosstab(adata.obs["cell_type"], adata.obs[sample_key] if sample_key else "all cells")

    result = PreprocessResult(adata=adata, qc_summary=composition)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        result.files["h5ad"] = out / "clustered.h5ad"
        adata.write_h5ad(result.files["h5ad"], compression="gzip")
        result.files["cluster_markers"] = out / "cluster_markers.csv"
        markers_df.to_csv(result.files["cluster_markers"], index=False)
        result.files["composition"] = out / "cell_type_composition.csv"
        composition.to_csv(result.files["composition"])
        color = ["leiden", "cell_type"] + [k for k in (batch_key, info.get("condition_key")) if k]
        result.files["umap"] = plot_umap(adata, list(dict.fromkeys(color)), out / "umap.png")
        result.files["parameters"] = out / "run_parameters.json"
        result.files["parameters"].write_text(json.dumps(_jsonable(info), indent=2))
    return result


@dataclass
class BiomarkerResult:
    de: pd.DataFrame
    biomarkers: pd.DataFrame
    panels: pd.DataFrame
    panel_metrics: pd.DataFrame
    module_genes: pd.DataFrame
    modules: pd.DataFrame
    files: dict[str, Path] = field(default_factory=dict)


def find_biomarkers(
    adata: ad.AnnData | str | Path,
    *,
    out_dir: str | Path | None = None,
    condition_key: str | None = None,
    sample_key: str | None = None,
    groupby: str = "cell_type",
    reference: str | None = None,
    covariates: list[str] | None = None,
    alpha: float = 0.05,
    n_top: int = 20,
    panel: bool = True,
    n_bootstrap: int = 50,
    modules: bool = True,
    metacell_size: int = 25,
    n_module_genes: int = 2000,
    random_state: int = 0,
) -> BiomarkerResult:
    """Disease-vs-control biomarkers and co-expression hub genes for every cell type.

    ``condition_key`` and ``sample_key`` default to the columns given to :func:`preprocess`.
    If ``out_dir`` is given, writes ``de_results.csv`` (all tested genes),
    ``biomarkers.csv`` (top ``n_top`` per cell type), ``marker_panels.csv``,
    ``panel_performance.csv``, ``module_genes.csv`` and ``modules.csv``.
    """
    if not isinstance(adata, ad.AnnData):
        adata = ad.read_h5ad(adata)
    info = adata.uns.setdefault("schubfinder", {})
    condition_key = condition_key or info.get("condition_key")
    sample_key = sample_key or info.get("sample_key")
    if condition_key is None:
        raise ValueError("A condition column (e.g. disease vs control) is needed to find biomarkers.")
    if groupby not in adata.obs:
        raise KeyError(f"Cell-type column {groupby!r} not found; run cluster_and_annotate first.")

    de = differential_expression(adata, DEParams(condition_key=condition_key, sample_key=sample_key,
                                                 groupby=groupby, reference=reference, covariates=covariates))
    scored = biomarker_scores(de, alpha=alpha)
    top = top_biomarkers(scored, n_top)

    panel_genes, panel_metrics = [], []
    if panel and sample_key:
        for res in select_panels(adata, scored, condition_key, sample_key, groupby=groupby,
                                 n_bootstrap=n_bootstrap, random_state=random_state):
            g = res.genes.copy()
            g.insert(0, "cell_type", res.cell_type)
            g.insert(1, "comparison", res.comparison)
            panel_genes.append(g)
            panel_metrics.append({"cell_type": res.cell_type, "comparison": res.comparison,
                                  "panel_genes": ", ".join(res.genes["gene"]), **res.metrics})
    panels = pd.concat(panel_genes, ignore_index=True) if panel_genes else pd.DataFrame()
    metrics = pd.DataFrame(panel_metrics)

    module_genes, module_table = pd.DataFrame(), pd.DataFrame()
    if modules and sample_key:
        results = find_all_modules(adata, condition_key, sample_key, groupby=groupby,
                                   reference=info.get("de", {}).get("reference"), k=metacell_size,
                                   n_genes=n_module_genes, alpha=alpha, random_state=random_state)
        if results:
            module_genes = pd.concat([r.genes for r in results], ignore_index=True)
            module_table = pd.concat([r.modules.assign(soft_power=r.soft_power, scale_free_r2=r.scale_free_r2,
                                                       n_metacells=r.n_metacells) for r in results],
                                     ignore_index=True)
            info["modules"] = {r.cell_type: {"soft_power": r.soft_power, "n_metacells": r.n_metacells}
                               for r in results}
    # Flag genes that are both top biomarkers and hubs (top 10 kME) of a disease module.
    if len(module_table) and "disease_module" in module_table:
        disease = module_table[module_table["disease_module"]][["cell_type", "module"]]
        hubs = module_genes.merge(disease, on=["cell_type", "module"])
        hubs = hubs[hubs["hub_rank"] <= 10][["cell_type", "gene", "module"]]
        top = top.merge(hubs.rename(columns={"module": "disease_module_hub"}), on=["cell_type", "gene"], how="left")
    info["biomarkers"] = {"alpha": alpha, "n_top": n_top, "n_bootstrap": n_bootstrap, "metacell_size": metacell_size}

    result = BiomarkerResult(de=scored, biomarkers=top, panels=panels, panel_metrics=metrics,
                             module_genes=module_genes, modules=module_table)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, df in (("de_results", scored), ("biomarkers", top), ("marker_panels", panels),
                         ("panel_performance", metrics), ("module_genes", module_genes), ("modules", module_table)):
            if len(df):
                result.files[name] = out / f"{name}.csv"
                df.to_csv(result.files[name], index=False)
        result.files["parameters"] = out / "run_parameters.json"
        result.files["parameters"].write_text(json.dumps(_jsonable(info), indent=2))
    return result


def interpret(
    out_dir: str | Path,
    *,
    species: str | None = None,
    required_score: int = 700,
    edge_list: str | Path | None = None,
    network: bool = True,
    gene_sets=DEFAULT_LIBRARIES,
    enrichment: bool = True,
    gsea: bool = True,
    gsea_permutations: int = 1000,
    alpha: float = 0.05,
    exclude_technical: bool = True,
    report: bool = True,
    random_state: int = 0,
) -> dict[str, Path]:
    """Consensus hub genes (protein network) and pathway enrichment from saved biomarker results.

    Reads ``de_results.csv``, ``biomarkers.csv``, ``modules.csv`` and ``module_genes.csv`` in
    ``out_dir`` (written by :func:`find_biomarkers`) and writes ``hub_genes.csv``,
    ``ppi_edges.csv``, ``enrichment_ora.csv``, ``enrichment_gsea.csv`` and ``report.html``.

    Interactions come from the STRING API (cached) unless ``edge_list`` gives a local file.
    Gene sets are Enrichr library names/prefixes, GMT files or a dict.
    ``exclude_technical`` leaves mitochondrial, ribosomal protein and haemoglobin genes out
    of both steps (see :func:`schubfinder.qc.technical_genes`).
    """
    out = Path(out_dir)
    params_file = out / "run_parameters.json"
    params = json.loads(params_file.read_text()) if params_file.exists() else {}
    species = species or params.get("species") or "human"
    if species not in ("human", "mouse"):
        logger.warning("Species %r is not supported by STRING/Enrichr defaults; assuming human.", species)
        species = "human"
    read = lambda name: pd.read_csv(out / f"{name}.csv") if (out / f"{name}.csv").exists() else pd.DataFrame()  # noqa: E731
    de, top, modules, module_genes = read("de_results"), read("biomarkers"), read("modules"), read("module_genes")
    if not len(de):
        raise FileNotFoundError(f"No de_results.csv in {out}; run the biomarker step first.")
    files: dict[str, Path] = {}

    if network and len(top):
        edges_all = load_edge_list(edge_list) if edge_list else None
        hub_tables, edge_tables = [], []
        for cell_type in sorted(top["cell_type"].unique()):
            try:
                hubs, edges = hub_genes_for_cell_type(cell_type, top, de, module_genes, modules, species=species,
                                                      required_score=required_score, edges=edges_all,
                                                      exclude_technical=exclude_technical)
            except ValueError as err:
                logger.warning("No hub genes for %s: %s", cell_type, err)
                continue
            except Exception as err:  # noqa: BLE001 - network problems should not stop the run
                logger.warning("Could not reach STRING for %s (%s). Use edge_list= to work offline.", cell_type, err)
                continue
            hub_tables.append(hubs)
            edge_tables.append(edges)
        if hub_tables:
            files["hub_genes"] = out / "hub_genes.csv"
            pd.concat(hub_tables, ignore_index=True).to_csv(files["hub_genes"], index=False)
            files["ppi_edges"] = out / "ppi_edges.csv"
            pd.concat(edge_tables, ignore_index=True).to_csv(files["ppi_edges"], index=False)
            params["network"] = {"source": f"local file {Path(edge_list).name}" if edge_list else "STRING",
                                 "required_score": required_score, "species": species,
                                 "exclude_technical_genes": exclude_technical}

    if enrichment:
        try:
            libraries = load_gene_sets(gene_sets, organism=species)
        except Exception as err:  # noqa: BLE001
            logger.warning("Could not load gene sets (%s); skipping enrichment.", err)
            libraries = {}
        if libraries:
            ora, gsea_table = enrich_cell_types(de, top, libraries, alpha=alpha, run_gsea=gsea,
                                                permutations=gsea_permutations, seed=random_state,
                                                exclude_technical=exclude_technical)
            if len(ora):
                files["enrichment_ora"] = out / "enrichment_ora.csv"
                ora.to_csv(files["enrichment_ora"], index=False)
            if len(gsea_table):
                files["enrichment_gsea"] = out / "enrichment_gsea.csv"
                gsea_table.to_csv(files["enrichment_gsea"], index=False)
            params["enrichment"] = {"libraries": list(libraries), "alpha": alpha,
                                    "gsea_permutations": gsea_permutations if gsea else 0,
                                    "exclude_technical_genes": exclude_technical}

    params_file.write_text(json.dumps(_jsonable(params), indent=2))
    files["parameters"] = params_file
    if report:
        files["report"] = build_report(out)
    return files


def plot_umap(adata: ad.AnnData, color: list[str], path: str | Path) -> Path:
    """Save UMAP panels coloured by each obs column in ``color``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scanpy as sc

    fig = sc.pl.umap(adata, color=color, ncols=2, wspace=0.6, show=False, return_fig=True, frameon=False)
    path = Path(path)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj
