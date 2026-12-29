"""Interactive charts for the web app (Altair / Vega-Lite).

Each function takes the result tables the pipeline writes and returns an Altair chart, so
the charts can be tested without a browser and saved as PNG, SVG, PDF or HTML with
:func:`chart_bytes`. Charts follow the app's light or dark theme on screen; saved files
use a white background so they print and paste into papers cleanly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PALETTES = {
    "Colour-blind safe": "tableau10",
    "Bright": "category10",
    "Soft": "set2",
    "Dark": "dark2",
    "Many groups (20 colours)": "category20",
}
"""Colour schemes for groups (cell types, samples, conditions)."""

GRADIENTS = {
    "Viridis": "viridis",
    "Magma": "magma",
    "Blues": "blues",
    "Reds": "reds",
    "Purple-green": "purplegreen",
}
"""Colour scales for numbers (gene expression)."""

UP, DOWN, NS = "#c0392b", "#2e6da4", "#9a9a9a"


def _alt():
    import altair as alt

    alt.data_transformers.disable_max_rows()
    return alt


def _scheme(palette: str) -> str:
    return PALETTES.get(palette, palette)


# ------------------------------------------------------------------ cells

def umap_chart(cells: pd.DataFrame, color: str, *, point_size: int = 12, palette: str = "Colour-blind safe",
               gradient: str = "Viridis", height: int = 520, title: str | None = None):
    """UMAP scatter. ``cells`` has columns UMAP1, UMAP2 and ``color`` (text = groups,
    numbers = gene expression or a QC value)."""
    alt = _alt()
    numeric = pd.api.types.is_numeric_dtype(cells[color]) and cells[color].nunique() > 12
    df = cells.copy()
    if numeric:
        df = df.sort_values(color)  # draw the highest values on top
        enc = alt.Color(f"{color}:Q", scale=alt.Scale(scheme=GRADIENTS.get(gradient, gradient)), title=color)
    else:
        df[color] = df[color].astype(str)
        enc = alt.Color(f"{color}:N", scale=alt.Scale(scheme=_scheme(palette)), title=color)
    tooltip = [c for c in df.columns if c not in ("UMAP1", "UMAP2")][:6]
    return (alt.Chart(df, title=title or f"UMAP coloured by {color}")
            .mark_circle(size=point_size, opacity=0.8)
            .encode(x=alt.X("UMAP1:Q", axis=alt.Axis(labels=False, ticks=False, grid=False)),
                    y=alt.Y("UMAP2:Q", axis=alt.Axis(labels=False, ticks=False, grid=False)),
                    color=enc, tooltip=tooltip)
            .properties(height=height).interactive())


def composition_chart(composition: pd.DataFrame, *, as_percent: bool = True, palette: str = "Colour-blind safe",
                      height: int = 420):
    """Stacked bars: cells of each type in every sample. ``composition`` is
    ``cell_type_composition.csv`` (first column cell type, one column per sample)."""
    alt = _alt()
    comp = composition.rename(columns={composition.columns[0]: "cell_type"})
    long = comp.melt(id_vars="cell_type", var_name="sample", value_name="cells")
    long["percent"] = 100 * long["cells"] / long.groupby("sample")["cells"].transform("sum").replace(0, np.nan)
    y = "percent" if as_percent else "cells"
    return (alt.Chart(long, title="Cell types in each sample")
            .mark_bar()
            .encode(x=alt.X("sample:N", title="Sample"),
                    y=alt.Y(f"{y}:Q", title="% of cells" if as_percent else "Number of cells",
                            stack="zero"),
                    color=alt.Color("cell_type:N", scale=alt.Scale(scheme=_scheme(palette)), title="Cell type"),
                    tooltip=["sample", "cell_type", "cells", alt.Tooltip("percent:Q", format=".1f")])
            .properties(height=height))


def qc_chart(cells: pd.DataFrame, metric: str, by: str, *, palette: str = "Colour-blind safe", height: int = 380):
    """Box plot of a per-cell quality value (genes, counts, mitochondrial %) by sample or group."""
    alt = _alt()
    df = cells[[metric, by]].copy()
    df[by] = df[by].astype(str)
    return (alt.Chart(df, title=f"{metric} by {by} (cells kept after quality control)")
            .mark_boxplot(extent="min-max", size=18)
            .encode(x=alt.X(f"{by}:N", title=by), y=alt.Y(f"{metric}:Q", title=metric),
                    color=alt.Color(f"{by}:N", scale=alt.Scale(scheme=_scheme(palette)), legend=None))
            .properties(height=height))


# ------------------------------------------------------------------ biomarkers

def volcano_chart(de: pd.DataFrame, cell_type: str, *, alpha: float = 0.05, min_lfc: float = 0.0,
                  n_label: int = 10, point_size: int = 18, height: int = 480):
    """Volcano plot for one cell type: fold change against significance, top genes labelled."""
    alt = _alt()
    sub = de[de["cell_type"].astype(str) == str(cell_type)].copy()
    sub["p_adj"] = sub["p_adj"].fillna(1).clip(lower=1e-300)
    sub["log2_fold_change"] = sub["log2_fold_change"].fillna(0)
    sub["neglog10_padj"] = -np.log10(sub["p_adj"])
    sig = (sub["p_adj"] < alpha) & (sub["log2_fold_change"].abs() >= min_lfc)
    sub["change"] = np.where(~sig, "not significant", np.where(sub["log2_fold_change"] > 0, "up", "down"))
    rank = "biomarker_score" if "biomarker_score" in sub else "neglog10_padj"
    labels = sub[sig].nlargest(n_label, rank) if n_label else sub.iloc[:0]
    tooltip = ["gene", alt.Tooltip("log2_fold_change:Q", format=".2f"), alt.Tooltip("p_adj:Q", format=".2e")]
    if "biomarker_score" in sub:
        tooltip.append(alt.Tooltip("biomarker_score:Q", format=".3f"))
    keep = ["gene", "log2_fold_change", "p_adj", "neglog10_padj", "change"] + (
        ["biomarker_score"] if "biomarker_score" in sub else [])
    base = alt.Chart(sub[keep])
    points = base.mark_circle(size=point_size, opacity=0.75).encode(
        x=alt.X("log2_fold_change:Q", title="log2 fold change (disease vs control)"),
        y=alt.Y("neglog10_padj:Q", title="-log10 adjusted p"),
        color=alt.Color("change:N", scale=alt.Scale(domain=["up", "down", "not significant"],
                                                   range=[UP, DOWN, NS]), title=None),
        tooltip=tooltip)
    text = alt.Chart(labels[keep]).mark_text(align="left", dx=5, dy=-4, fontSize=11).encode(
        x="log2_fold_change:Q", y="neglog10_padj:Q", text="gene:N")
    rule = alt.Chart(pd.DataFrame({"y": [-np.log10(alpha)]})).mark_rule(strokeDash=[4, 4], color=NS).encode(y="y:Q")
    layers = [points, rule, text]
    if min_lfc > 0:
        layers.append(alt.Chart(pd.DataFrame({"x": [-min_lfc, min_lfc]}))
                      .mark_rule(strokeDash=[4, 4], color=NS).encode(x="x:Q"))
    return alt.layer(*layers).properties(title=f"Volcano plot: {cell_type}", height=height).interactive()


def top_genes_chart(biomarkers: pd.DataFrame, cell_type: str, *, n: int = 20, value: str = "biomarker_score",
                    height: int | None = None):
    """Horizontal bars of the top biomarkers of one cell type, coloured up/down."""
    alt = _alt()
    sub = biomarkers[biomarkers["cell_type"].astype(str) == str(cell_type)]
    sub = sub.nlargest(n, value) if value != "log2_fold_change" else sub.reindex(
        sub["log2_fold_change"].abs().sort_values(ascending=False).index).head(n)
    sub = sub.assign(direction=np.where(sub["log2_fold_change"] > 0, "up", "down"))
    return (alt.Chart(sub[["gene", value, "direction", "log2_fold_change", "p_adj"]],
                      title=f"Top {len(sub)} biomarkers: {cell_type}")
            .mark_bar()
            .encode(y=alt.Y("gene:N", sort="-x" if value != "log2_fold_change" else None, title=None),
                    x=alt.X(f"{value}:Q", title=value.replace("_", " ")),
                    color=alt.Color("direction:N", scale=alt.Scale(domain=["up", "down"], range=[UP, DOWN]),
                                    title=None),
                    tooltip=["gene", alt.Tooltip("log2_fold_change:Q", format=".2f"),
                             alt.Tooltip("p_adj:Q", format=".2e")])
            .properties(height=height or max(220, 18 * len(sub))))


def fold_change_heatmap(de: pd.DataFrame, genes: list[str], *, cell_types: list[str] | None = None,
                        alpha: float = 0.05, height: int | None = None):
    """Heatmap of log2 fold change for chosen genes across cell types; significant cells dotted."""
    alt = _alt()
    sub = de[de["gene"].isin(genes)].copy()
    if cell_types:
        sub = sub[sub["cell_type"].astype(str).isin([str(c) for c in cell_types])]
    sub["cell_type"] = sub["cell_type"].astype(str)
    sub["significant"] = sub["p_adj"].fillna(1) < alpha
    lim = float(np.nanmax(np.abs(sub["log2_fold_change"]))) if len(sub) else 1.0
    sub = sub[["gene", "cell_type", "log2_fold_change", "p_adj", "significant"]]
    base = alt.Chart(sub).encode(x=alt.X("cell_type:N", title="Cell type"),
                                 y=alt.Y("gene:N", sort=genes, title=None))
    heat = base.mark_rect().encode(
        color=alt.Color("log2_fold_change:Q", title="log2 FC",
                        scale=alt.Scale(scheme="redblue", reverse=True, domain=[-lim, lim])),
        tooltip=["gene", "cell_type", alt.Tooltip("log2_fold_change:Q", format=".2f"),
                 alt.Tooltip("p_adj:Q", format=".2e")])
    dots = base.transform_filter("datum.significant").mark_circle(size=14, color="black")
    return alt.layer(heat, dots).properties(
        title="Fold change across cell types (dot = significant)", height=height or max(200, 18 * len(genes)))


def expression_dotplot(summary: pd.DataFrame, *, gradient: str = "Viridis", height=None):
    """Dot plot from :func:`expression_summary`: dot size = % of cells expressing, colour = mean."""
    alt = _alt()
    genes = list(dict.fromkeys(summary["gene"]))
    return (alt.Chart(summary, title="Gene expression by cell type and condition")
            .mark_circle()
            .encode(x=alt.X("gene:N", sort=genes, title=None),
                    y=alt.Y("group:N", title=None),
                    size=alt.Size("pct_expressing:Q", title="% cells expressing", scale=alt.Scale(range=[5, 300])),
                    color=alt.Color("mean_expression:Q", title="Mean expression",
                                    scale=alt.Scale(scheme=GRADIENTS.get(gradient, gradient))),
                    tooltip=["gene", "group", alt.Tooltip("pct_expressing:Q", format=".1f"),
                             alt.Tooltip("mean_expression:Q", format=".2f")])
            .properties(height=height or alt.Step(34), width=alt.Step(56)))


def expression_summary(cells: pd.DataFrame, expr: dict[str, np.ndarray], groupby: list[str]) -> pd.DataFrame:
    """Mean expression and % of cells expressing each gene in every group of ``groupby`` columns."""
    keys = cells[groupby].astype(str).agg(" | ".join, axis=1)
    rows = []
    for gene, values in expr.items():
        s = pd.DataFrame({"group": keys.to_numpy(), "v": values})
        g = s.groupby("group")["v"]
        rows.append(pd.DataFrame({"gene": gene, "group": g.mean().index,
                                  "mean_expression": g.mean().to_numpy(),
                                  "pct_expressing": 100 * g.apply(lambda x: (x > 0).mean()).to_numpy()}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["gene", "group", "mean_expression", "pct_expressing"])


def expression_violin(cells: pd.DataFrame, values: np.ndarray, gene: str, by: str, *, split: str | None = None,
                      palette: str = "Colour-blind safe", height: int = 360):
    """Box plot of one gene's expression in each group (``by``), optionally split by condition."""
    alt = _alt()
    df = pd.DataFrame({by: cells[by].astype(str).to_numpy(), "expression": values})
    if split and split != by:
        df[split] = cells[split].astype(str).to_numpy()
    color_col = split if split and split != by else by
    chart = (alt.Chart(df, title=f"{gene} expression by {by}")
             .mark_boxplot(extent="min-max", size=14)
             .encode(x=alt.X(f"{by}:N", title=by), y=alt.Y("expression:Q", title=f"{gene} (log expression)"),
                     color=alt.Color(f"{color_col}:N", scale=alt.Scale(scheme=_scheme(palette)), title=color_col)))
    if color_col != by:
        chart = chart.encode(xOffset=f"{color_col}:N")
    return chart.properties(height=height)


# ------------------------------------------------------------------ hubs and pathways

def network_chart(edges: pd.DataFrame, hubs: pd.DataFrame, *, n_hubs: int = 10, max_nodes: int = 150,
                  height: int = 560, seed: int = 0):
    """Protein interaction network of one cell type. Node size = connections, red = top hubs."""
    import networkx as nx

    alt = _alt()
    graph = nx.Graph()
    graph.add_edges_from(zip(edges["gene_a"], edges["gene_b"]))
    if graph.number_of_nodes() > max_nodes:  # keep the best-connected genes so the plot stays readable
        keep = [g for g, _ in sorted(graph.degree, key=lambda x: -x[1])[:max_nodes]]
        graph = graph.subgraph(keep).copy()
    if graph.number_of_nodes() == 0:
        return alt.Chart(pd.DataFrame({"t": ["No interactions at this confidence"]})).mark_text(size=14).encode(
            text="t:N").properties(height=120)
    pos = nx.spring_layout(graph, seed=seed, k=2 / np.sqrt(graph.number_of_nodes()))
    top = set(hubs.nsmallest(n_hubs, "hub_rank")["gene"]) if "hub_rank" in hubs else set()
    rank = hubs.set_index("gene")["hub_rank"].to_dict() if "hub_rank" in hubs else {}
    nodes = pd.DataFrame([{"gene": g, "x": p[0], "y": p[1], "connections": graph.degree[g],
                           "hub": "top hub" if g in top else "other", "hub_rank": rank.get(g)}
                          for g, p in pos.items()])
    lines = pd.DataFrame([{"id": i, "x": pos[a][0], "y": pos[a][1]} for i, (a, b) in enumerate(graph.edges)] +
                         [{"id": i, "x": pos[b][0], "y": pos[b][1]} for i, (a, b) in enumerate(graph.edges)])
    axis = dict(axis=None)
    edge_layer = alt.Chart(lines).mark_line(opacity=0.25, strokeWidth=0.8, color=NS).encode(
        x=alt.X("x:Q", **axis), y=alt.Y("y:Q", **axis), detail="id:N")
    node_layer = alt.Chart(nodes).mark_circle(opacity=0.9).encode(
        x=alt.X("x:Q", **axis), y=alt.Y("y:Q", **axis),
        size=alt.Size("connections:Q", scale=alt.Scale(range=[30, 500]), title="Connections"),
        color=alt.Color("hub:N", scale=alt.Scale(domain=["top hub", "other"], range=[UP, "#7fa7d1"]), title=None),
        tooltip=["gene", "connections", "hub_rank"])
    label_layer = alt.Chart(nodes[nodes["hub"] == "top hub"]).mark_text(dy=-11, fontSize=11, fontWeight="bold").encode(
        x=alt.X("x:Q", **axis), y=alt.Y("y:Q", **axis), text="gene:N")
    return alt.layer(edge_layer, node_layer, label_layer).properties(height=height).interactive()


def hub_score_chart(hubs: pd.DataFrame, cell_type: str, *, n: int = 15, height: int | None = None):
    """Bars of the top consensus hub genes of one cell type (longer bar = stronger hub)."""
    alt = _alt()
    sub = hubs[hubs["cell_type"].astype(str) == str(cell_type)].nsmallest(n, "hub_rank").copy()
    p = sub["rra_p"] if "rra_p" in sub else pd.Series(1.0, index=sub.index)
    sub["hub_strength"] = -np.log10(p.clip(lower=1e-300))
    cols = ["gene", "hub_rank", "hub_strength"] + [c for c in ("degree", "kME") if c in sub]
    return (alt.Chart(sub[cols], title=f"Top hub genes: {cell_type}")
            .mark_bar(color=UP)
            .encode(y=alt.Y("gene:N", sort=alt.EncodingSortField("hub_rank"), title=None),
                    x=alt.X("hub_strength:Q", title="Hub strength (-log10 p)"), tooltip=cols)
            .properties(height=height or max(200, 20 * len(sub))))


def pathway_chart(ora: pd.DataFrame, *, n: int = 15, cell_type: str | None = None, style: str = "Bars",
                  height: int | None = None):
    """Top enriched pathways as bars or dots (dot size = genes in the overlap)."""
    alt = _alt()
    sub = ora if cell_type in (None, "All cell types") else ora[ora["cell_type"].astype(str) == str(cell_type)]
    sub = sub.nsmallest(n, "p_adj").copy()
    sub["neglog10_padj"] = -np.log10(sub["p_adj"].clip(lower=1e-300))
    sub["pathway"] = sub["term"].str.slice(0, 70) + " (" + sub["cell_type"].astype(str) + ")"
    sub["n_genes"] = sub["overlap"] if "overlap" in sub else 1
    cols = ["pathway", "neglog10_padj", "direction", "n_genes", "p_adj"] + (
        ["fold_enrichment"] if "fold_enrichment" in sub else [])
    base = alt.Chart(sub[cols], title="Enriched pathways")
    y = alt.Y("pathway:N", sort="-x", title=None)
    color = alt.Color("direction:N", scale=alt.Scale(domain=["up", "down"], range=[UP, DOWN]), title="Genes")
    tooltip = ["pathway", "n_genes", alt.Tooltip("p_adj:Q", format=".2e")]
    x = alt.X("neglog10_padj:Q", title="-log10 adjusted p")
    if style == "Dots":
        chart = base.mark_circle().encode(y=y, x=x, color=color, tooltip=tooltip,
                                          size=alt.Size("n_genes:Q", title="Genes in overlap"))
    else:
        chart = base.mark_bar().encode(y=y, x=x, color=color, tooltip=tooltip)
    return chart.properties(height=height or max(220, 22 * len(sub)))


def gsea_chart(gsea: pd.DataFrame, *, n: int = 15, cell_type: str | None = None, height: int | None = None):
    """Normalised enrichment score of the top GSEA pathways (right = up in disease)."""
    alt = _alt()
    sub = gsea if cell_type in (None, "All cell types") else gsea[gsea["cell_type"].astype(str) == str(cell_type)]
    sub = sub.nsmallest(n, "fdr").copy()
    sub["pathway"] = sub["term"].str.slice(0, 70) + " (" + sub["cell_type"].astype(str) + ")"
    sub["direction"] = np.where(sub["nes"] > 0, "up", "down")
    return (alt.Chart(sub[["pathway", "nes", "fdr", "direction"]], title="GSEA: normalised enrichment score")
            .mark_bar()
            .encode(y=alt.Y("pathway:N", sort="-x", title=None), x=alt.X("nes:Q", title="NES"),
                    color=alt.Color("direction:N", scale=alt.Scale(domain=["up", "down"], range=[UP, DOWN]),
                                    title=None),
                    tooltip=["pathway", alt.Tooltip("nes:Q", format=".2f"), alt.Tooltip("fdr:Q", format=".2e")])
            .properties(height=height or max(220, 22 * len(sub))))


def panel_chart(performance: pd.DataFrame):
    """Held-out accuracy (ROC AUC) of the marker panel of each cell type."""
    alt = _alt()
    col = "roc_auc_heldout_donors"
    sub = performance.dropna(subset=[col]) if col in performance else performance.iloc[:0]
    sub = sub.assign(cell_type=sub["cell_type"].astype(str)) if len(sub) else pd.DataFrame(
        {"cell_type": [], col: [], "panel_genes": []})
    bars = alt.Chart(sub[["cell_type", col, "panel_genes"]], title="Marker panel accuracy on held-out samples").mark_bar(
        color="#3b82f6").encode(y=alt.Y("cell_type:N", sort="-x", title=None),
                                x=alt.X(f"{col}:Q", title="ROC AUC (0.5 = chance, 1 = perfect)",
                                        scale=alt.Scale(domain=[0, 1])),
                                tooltip=["cell_type", alt.Tooltip(f"{col}:Q", format=".2f"), "panel_genes"])
    rule = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(strokeDash=[4, 4], color=NS).encode(x="x:Q")
    return alt.layer(bars, rule).properties(height=max(160, 26 * len(sub)))


# ------------------------------------------------------------------ saving

CHART_FORMATS = {"PNG image": ("png", "image/png"), "SVG (editable vector)": ("svg", "image/svg+xml"),
                 "PDF": ("pdf", "application/pdf"), "Interactive HTML": ("html", "text/html")}


def chart_bytes(chart, fmt: str, scale: float = 2.0) -> bytes:
    """The chart as a file: ``png``, ``svg``, ``pdf`` or ``html``, on a white background."""
    import altair as alt

    if not isinstance(chart, (alt.HConcatChart, alt.VConcatChart, alt.ConcatChart)) and \
            chart.to_dict().get("width") is None:
        chart = chart.properties(width=700)  # on screen the chart fills the page; a file needs a size
    chart = chart.configure(background="white")
    if fmt == "html":
        return chart.to_html().encode()
    import vl_convert as vlc

    spec = chart.to_json()
    if fmt == "png":
        return vlc.vegalite_to_png(spec, scale=scale)
    if fmt == "svg":
        return vlc.vegalite_to_svg(spec).encode()
    if fmt == "pdf":
        return vlc.vegalite_to_pdf(spec)
    raise ValueError(f"Unknown chart format {fmt!r}")
