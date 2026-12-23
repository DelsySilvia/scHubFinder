"""Self-contained HTML report: figures, ranked tables and an auto-written methods paragraph.

The report reads the files that the pipeline writes to its output folder, so it can be
rebuilt at any time with ``schubfinder report results/``. Images are embedded, so the
single ``report.html`` file can be emailed or archived as supplementary material.
"""

from __future__ import annotations

import base64
import html
import io
import json
import logging
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_SOFTWARE = ("schubfinder", "scanpy", "anndata", "harmonypy", "leidenalg", "celltypist", "pydeseq2",
             "scikit-learn", "networkx", "gseapy", "numpy", "pandas", "scipy")


def software_versions() -> dict[str, str]:
    out = {}
    for pkg in _SOFTWARE:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            continue
    return out


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _fig_to_uri(fig) -> str:
    plt = _mpl()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _file_to_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def volcano_figure(de: pd.DataFrame, alpha: float = 0.05, n_label: int = 8):
    """One volcano panel per cell type (first comparison), top genes labelled."""
    plt = _mpl()
    groups = list(de.groupby(["cell_type", "comparison"], observed=True))
    n = len(groups)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.6 * rows), squeeze=False)
    for ax, ((cell_type, comparison), sub) in zip(axes.ravel(), groups):
        q = sub["p_adj"].fillna(1).clip(lower=1e-300)
        y = -np.log10(q)
        x = sub["log2_fold_change"].fillna(0)
        sig = q < alpha
        ax.scatter(x[~sig], y[~sig], s=4, c="#b8b8b8", linewidths=0, rasterized=True)
        ax.scatter(x[sig & (x > 0)], y[sig & (x > 0)], s=6, c="#c0392b", linewidths=0, label="up")
        ax.scatter(x[sig & (x < 0)], y[sig & (x < 0)], s=6, c="#2e6da4", linewidths=0, label="down")
        top = sub.assign(_y=y).sort_values("biomarker_score", ascending=False).head(n_label) \
            if "biomarker_score" in sub else sub.assign(_y=y).nlargest(n_label, "_y")
        for _, r in top.iterrows():
            ax.annotate(r["gene"], (r["log2_fold_change"], r["_y"]), fontsize=7, xytext=(2, 2),
                        textcoords="offset points")
        ax.axhline(-np.log10(alpha), color="#888", lw=0.6, ls="--")
        ax.set_title(f"{cell_type}\n{comparison}", fontsize=9)
        ax.set_xlabel("log2 fold change")
        ax.set_ylabel("-log10 adjusted p")
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def network_figure(edges: pd.DataFrame, hubs: pd.DataFrame, n_hubs: int = 10):
    """PPI network of one cell type; node size = degree, top hubs in red and labelled."""
    import networkx as nx

    plt = _mpl()
    graph = nx.Graph()
    graph.add_edges_from(zip(edges["gene_a"], edges["gene_b"]))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    if graph.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "No interactions at this confidence", ha="center", va="center")
        ax.axis("off")
        return fig
    top = set(hubs.nsmallest(n_hubs, "hub_rank")["gene"])
    pos = nx.spring_layout(graph, seed=0, k=1 / np.sqrt(max(graph.number_of_nodes(), 1)) * 2)
    deg = dict(graph.degree())
    nx.draw_networkx_edges(graph, pos, ax=ax, alpha=0.25, width=0.6)
    nodes = list(graph.nodes)
    nx.draw_networkx_nodes(graph, pos, nodelist=nodes, ax=ax, node_size=[20 + 15 * deg[v] for v in nodes],
                           node_color=["#c0392b" if v in top else "#9db7d5" for v in nodes], linewidths=0)
    nx.draw_networkx_labels(graph, pos, labels={v: v for v in nodes if v in top}, font_size=7, ax=ax)
    ax.axis("off")
    return fig


def enrichment_figure(ora: pd.DataFrame, n_terms: int = 12):
    """Bar chart of the most significant over-represented terms (up and down)."""
    plt = _mpl()
    top = ora.nsmallest(n_terms, "p_adj").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(top) + 1))
    colours = np.where(top["direction"] == "up", "#c0392b", "#2e6da4")
    ax.barh(range(len(top)), -np.log10(top["p_adj"].clip(lower=1e-300)), color=colours)
    labels = [f"{t[:60]} ({c})" for t, c in zip(top["term"], top["cell_type"])]
    ax.set_yticks(range(len(top)), labels, fontsize=7)
    ax.set_xlabel("-log10 adjusted p")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def methods_text(params: dict, versions: dict[str, str]) -> str:
    """Plain-language methods paragraph built from the parameters actually used."""
    v = lambda p: versions.get(p, "?")  # noqa: E731
    qc = params.get("qc", {})
    norm = params.get("normalization", {})
    clu = params.get("clustering", {})
    ann = params.get("annotation", {})
    de = params.get("de", {})
    bio = params.get("biomarkers", {})
    net = params.get("network", {})
    enr = params.get("enrichment", {})
    parts = [
        f"Single-cell data were analysed with scHubFinder {v('schubfinder')} built on scanpy {v('scanpy')} "
        f"and anndata {v('anndata')}.",
    ]
    if qc:
        parts.append(
            f"Cells were removed as outliers when log library size, log genes detected or the share of counts in "
            f"the top 20 genes deviated by more than {qc.get('nmads', 5)} median absolute deviations (MADs) from the "
            f"median, or when the mitochondrial share exceeded the median by more than {qc.get('nmads_mt', 3)} MADs"
            + (f" (computed within each sample, column '{qc['sample_key']}')" if qc.get("sample_key") else "")
            + ("; doublets were removed with Scrublet" if qc.get("remove_doublets") else "")
            + f". Genes detected in fewer than {qc.get('min_cells', 3)} cells were discarded "
            f"({qc.get('cells_after', '?')} of {qc.get('cells_before', '?')} cells kept).")
    if norm:
        parts.append(
            f"Counts were normalized to {int(norm.get('target_sum', 1e4)):,} per cell and log-transformed"
            + (" (analytic Pearson residuals were also computed)" if norm.get("method") == "pearson" else "")
            + f", and {norm.get('n_hvg', norm.get('n_top_genes'))} highly variable genes were selected with the "
            f"Seurat v3 method.")
    if clu:
        integ = params.get("integration", {})
        parts.append(
            f"Principal components ({params.get('pca', {}).get('n_comps', '?')}) were computed"
            + (f" and corrected for '{integ.get('batch_key')}' with Harmony (harmonypy {v('harmonypy')})"
               if integ.get("method") == "harmony" else "")
            + f"; cells were clustered with the Leiden algorithm (resolution {clu.get('resolution')}, "
            f"{clu.get('n_neighbors')} neighbours; {clu.get('n_clusters')} clusters) and visualised with UMAP.")
    if ann:
        parts.append(f"Cell types were assigned from {ann.get('source')}"
                     + (f" (CellTypist {v('celltypist')})" if "CellTypist" in str(ann.get("source")) else "") + ".")
    if de:
        cov = de.get("covariates") or []
        parts.append(
            f"Within each cell type, '{', '.join(de.get('test_levels', []))}' was compared with "
            f"'{de.get('reference')}' (column '{de.get('condition_key')}') by summing counts per sample "
            f"('{de.get('sample_key')}') and testing with PyDESeq2 {v('pydeseq2')} (Wald test"
            + (f", adjusting for {', '.join(cov)}" if cov else "")
            + "); cell types with fewer than two samples per group were tested at the cell level with a Wilcoxon "
            "rank-sum test and reported as exploratory. P-values were adjusted with the Benjamini–Hochberg method.")
    if bio:
        parts.append(
            f"Genes with adjusted p < {bio.get('alpha', 0.05)} were ranked by a composite score "
            "|log2FC| × √(−log10 q) × |2·AUC − 1| × (|Δ detection| + 1)/2. A marker panel was selected with "
            f"L1-penalised logistic regression (scikit-learn {v('scikit-learn')}), with the penalty chosen by "
            "cross-validation grouped by sample and performance measured on held-out samples; gene selection "
            f"frequency was estimated over {bio.get('n_bootstrap')} bootstrap resamples of samples. Co-expression "
            f"modules were built per cell type on metacells of ~{bio.get('metacell_size')} cells with a signed "
            "topological-overlap network (WGCNA approach), and module eigengenes were compared between conditions "
            "at the sample level.")
    if net:
        parts.append(
            f"Protein–protein interactions among top biomarkers and disease-module genes were retrieved from "
            f"{net.get('source', 'STRING')} (combined score ≥ {net.get('required_score', 700) / 1000:.2f}); degree, "
            f"betweenness, closeness and maximal clique centrality were computed with networkx {v('networkx')} and "
            "combined with module membership (kME) and |log2FC| into a consensus hub rank (mean rank; Robust Rank "
            "Aggregation p-values are also reported).")
    if enr:
        parts.append(
            f"Pathway enrichment used the hypergeometric test for significant up- and down-regulated genes and "
            f"pre-ranked GSEA (GSEApy {v('gseapy')}) on the DESeq2 Wald statistic, with gene sets from "
            f"{', '.join(enr.get('libraries', []))}.")
    return " ".join(parts)


_CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1100px;margin:2em auto;color:#222;
line-height:1.45;padding:0 1em}h1{font-size:1.7em}h2{border-bottom:1px solid #ddd;padding-bottom:.2em;margin-top:2em}
table{border-collapse:collapse;font-size:.82em;margin:.5em 0 1.5em}th,td{border:1px solid #ddd;padding:3px 7px;
text-align:left}th{background:#f4f4f4}img{max-width:100%}.note{background:#fff8e1;border-left:4px solid #f0b400;
padding:.6em 1em;font-size:.92em}.small{color:#666;font-size:.85em}
"""


def _table(df: pd.DataFrame, cols, n: int = 20, digits: int = 3) -> str:
    cols = [c for c in cols if c in df.columns]
    if not len(df) or not cols:
        return "<p class='small'>No results.</p>"
    out = df[cols].head(n).copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda x: "" if pd.isna(x) else (f"{x:.2e}" if 0 < abs(x) < 10 ** -digits else
                                                                   f"{x:.{digits}g}"))
    return out.to_html(index=False, escape=True, border=0)


def build_report(out_dir: str | Path, title: str = "scHubFinder results") -> Path:
    """Write ``report.html`` from the CSV and PNG files in ``out_dir``."""
    out = Path(out_dir)
    read = lambda name: pd.read_csv(out / f"{name}.csv") if (out / f"{name}.csv").exists() else pd.DataFrame()  # noqa: E731
    params = json.loads((out / "run_parameters.json").read_text()) if (out / "run_parameters.json").exists() else {}
    versions = software_versions()
    de, top, perf = read("de_results"), read("biomarkers"), read("panel_performance")
    modules, hubs, edges = read("modules"), read("hub_genes"), read("ppi_edges")
    ora, gsea, qc, comp = read("enrichment_ora"), read("enrichment_gsea"), read("qc_summary"), read("cell_type_composition")

    h = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
         f"<style>{_CSS}</style></head><body>",
         f"<h1>{html.escape(title)}</h1>",
         f"<p class='small'>Generated {date.today().isoformat()} with scHubFinder {versions.get('schubfinder', '')}. "
         f"Species: {html.escape(str(params.get('species', 'unknown')))}.</p>",
         "<div class='note'>Biomarkers and hub genes are computational candidates. They need confirmation in an "
         "independent cohort and in the laboratory before any clinical use. With fewer than three samples per "
         "group, results are exploratory.</div>"]

    h.append("<h2>1. Quality control</h2>")
    if (out / "qc_metrics.png").exists():
        h.append(f"<img src='{_file_to_uri(out / 'qc_metrics.png')}' alt='QC metrics'>")
    h.append(_table(qc, list(qc.columns), n=100))

    h.append("<h2>2. Cell types</h2>")
    if (out / "umap.png").exists():
        h.append(f"<img src='{_file_to_uri(out / 'umap.png')}' alt='UMAP'>")
    if len(comp):
        h.append("<p>Cells per cell type and sample:</p>" + _table(comp, list(comp.columns), n=100))

    h.append("<h2>3. Biomarkers (disease vs control within each cell type)</h2>")
    if len(de):
        h.append(f"<img src='{_fig_to_uri(volcano_figure(de))}' alt='Volcano plots'>")
        methods = sorted(de["method"].dropna().unique())
        if any("exploratory" in m for m in methods):
            h.append("<div class='note'>Some cell types had too few samples for pseudobulk testing and were "
                     "tested at the cell level; treat those results as exploratory.</div>")
    h.append(_table(top, ["cell_type", "comparison", "gene", "direction", "log2_fold_change", "p_adj", "auc",
                          "pct_test", "pct_reference", "biomarker_score", "disease_module_hub"], n=60))
    if len(perf):
        h.append("<h3>Marker panels (performance on held-out samples)</h3>")
        h.append(_table(perf, ["cell_type", "comparison", "panel_genes", "roc_auc_heldout_donors", "sensitivity",
                               "specificity", "sample_accuracy", "n_samples_test", "n_samples_reference",
                               "warning"], n=50))

    h.append("<h2>4. Hub genes</h2>")
    if len(modules):
        h.append("<h3>Co-expression modules</h3>")
        h.append(_table(modules.sort_values("p_value"), ["cell_type", "module", "n_genes", "direction",
                                                         "eigengene_diff", "p_adj", "disease_module", "top_hubs"],
                        n=40))
    if len(hubs):
        h.append("<h3>Consensus hub genes (co-expression + protein network + fold change)</h3>")
        top_hubs = hubs.sort_values(["cell_type", "hub_rank"]).groupby("cell_type").head(10)
        h.append(_table(top_hubs, ["cell_type", "hub_rank", "gene", "log2_fold_change", "kME", "degree",
                                   "betweenness", "closeness", "mcc", "rra_p", "is_top_biomarker"], n=100))
        for cell_type, sub in hubs.groupby("cell_type"):
            e = edges[edges["cell_type"] == cell_type] if len(edges) else edges
            if len(e):
                h.append(f"<p><b>{html.escape(str(cell_type))}</b>: interaction network (red = top hubs)</p>")
                h.append(f"<img src='{_fig_to_uri(network_figure(e, sub))}' alt='Network {html.escape(str(cell_type))}'>")

    h.append("<h2>5. Pathways</h2>")
    if len(ora):
        h.append(f"<img src='{_fig_to_uri(enrichment_figure(ora))}' alt='Enriched pathways'>")
        h.append(_table(ora.sort_values("p_adj"), ["cell_type", "direction", "library", "term", "overlap",
                                                   "set_size", "fold_enrichment", "p_adj", "genes"], n=40))
    if len(gsea):
        h.append("<h3>GSEA</h3>")
        h.append(_table(gsea.sort_values("fdr"), ["cell_type", "library", "term", "nes", "p_value", "fdr",
                                                  "leading_edge"], n=40))
    if not len(ora) and not len(gsea):
        h.append("<p class='small'>Pathway analysis was not run.</p>")

    h.append("<h2>6. Methods</h2>")
    h.append(f"<p>{html.escape(methods_text(params, versions))}</p>")
    h.append("<h3>Software versions</h3>")
    h.append(_table(pd.DataFrame({"package": list(versions), "version": list(versions.values())}),
                    ["package", "version"], n=50))
    h.append("<h3>Files</h3><ul>" + "".join(f"<li>{html.escape(p.name)}</li>" for p in sorted(out.glob("*.csv")))
             + "</ul>")
    h.append("</body></html>")
    path = out / "report.html"
    path.write_text("\n".join(h), encoding="utf-8")
    return path
