"""Download formats for the web app: single tables, an Excel workbook, a PDF report and
zip files of chosen results."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pandas as pd

FILE_DESCRIPTIONS = {
    "report.html": "Full report (opens in any web browser)",
    "biomarkers.csv": "Top biomarkers of every cell type",
    "de_results.csv": "Every gene tested, disease vs control, in every cell type",
    "marker_panels.csv": "Genes chosen for the small marker panel of each cell type",
    "panel_performance.csv": "How well each marker panel separates held-out samples",
    "hub_genes.csv": "Consensus hub genes (co-expression + protein network)",
    "ppi_edges.csv": "Protein-protein interactions used for the hub genes",
    "modules.csv": "Co-expression modules and whether they change with disease",
    "module_genes.csv": "Genes in each co-expression module",
    "enrichment_ora.csv": "Pathways over-represented among the biomarkers",
    "enrichment_gsea.csv": "Pathways from gene set enrichment analysis (GSEA)",
    "qc_summary.csv": "Cells kept and removed by quality control, per sample",
    "cell_type_composition.csv": "Number of cells of each type in each sample",
    "cluster_markers.csv": "Marker genes of each cluster",
    "run_parameters.json": "Every setting used (for the methods section)",
    "qc_metrics.png": "Quality-control figure",
    "umap.png": "UMAP figure",
    "clustered.h5ad": "Processed data with clusters and cell types (opens in scanpy, CELLxGENE)",
    "preprocessed.h5ad": "Data after quality control and normalisation",
}

TABLE_FORMATS = {"CSV": ("csv", "text/csv"), "Excel (.xlsx)": ("xlsx",
                 "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
                 "Tab-separated (.tsv)": ("tsv", "text/tab-separated-values")}

_ORDER = list(FILE_DESCRIPTIONS)


def result_files(out: Path) -> list[Path]:
    """Result files in ``out``, the most useful first."""
    files = [p for p in Path(out).glob("*") if p.is_file()]
    return sorted(files, key=lambda p: (_ORDER.index(p.name) if p.name in _ORDER else len(_ORDER), p.name))


def describe(path: Path) -> str:
    return FILE_DESCRIPTIONS.get(Path(path).name, "")


def human_size(n: int) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def table_bytes(df: pd.DataFrame, fmt: str, sheet: str = "results") -> bytes:
    """One table as ``csv``, ``tsv`` or ``xlsx``."""
    if fmt == "csv":
        return df.to_csv(index=False).encode()
    if fmt == "tsv":
        return df.to_csv(index=False, sep="\t").encode()
    if fmt == "xlsx":
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xl:
            df.to_excel(xl, sheet_name=sheet[:31], index=False)
        return buf.getvalue()
    raise ValueError(f"Unknown table format {fmt!r}")


EXCEL_ROW_LIMIT = 1_048_575


def excel_workbook(out: Path) -> bytes:
    """Every result table in one Excel file, one sheet per table, with a contents sheet."""
    tables = [p for p in result_files(out) if p.suffix == ".csv"]
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        contents = pd.DataFrame({"sheet": [p.stem[:31] for p in tables],
                                 "what it holds": [describe(p) for p in tables]})
        contents.to_excel(xl, sheet_name="contents", index=False)
        for p in tables:
            df = pd.read_csv(p)
            note = ""
            if len(df) > EXCEL_ROW_LIMIT:
                note = f" (first {EXCEL_ROW_LIMIT:,} rows of {len(df):,}; the CSV file has all)"
                df = df.head(EXCEL_ROW_LIMIT)
            df.to_excel(xl, sheet_name=p.stem[:31], index=False)
            if note:
                contents.loc[contents["sheet"] == p.stem[:31], "what it holds"] += note
        contents.to_excel(xl, sheet_name="contents", index=False)
    return buf.getvalue()


def zip_files(paths: list[Path], extra: dict[str, bytes] | None = None) -> bytes:
    """A zip holding ``paths`` (by file name) and any ``extra`` {name: bytes}."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in paths:
            zf.write(p, Path(p).name)
        for name, data in (extra or {}).items():
            zf.writestr(name, data)
    return buf.getvalue()


def pdf_report(out: Path, title: str = "scHubFinder results") -> bytes:
    """A printable PDF: summary, methods, every figure and the top rows of the main tables."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from .report import enrichment_figure, methods_text, network_figure, software_versions, volcano_figure

    out = Path(out)
    read = lambda name: pd.read_csv(out / f"{name}.csv") if (out / f"{name}.csv").exists() else pd.DataFrame()  # noqa: E731
    params = json.loads((out / "run_parameters.json").read_text()) if (out / "run_parameters.json").exists() else {}
    versions = software_versions()
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        def text_page(heading: str, body: str):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.07, 0.95, heading, fontsize=16, weight="bold", va="top")
            import textwrap

            wrapped = "\n".join(textwrap.fill(par, 95) for par in body.split("\n"))
            fig.text(0.07, 0.91, wrapped, fontsize=9, va="top", family="DejaVu Sans")
            pdf.savefig(fig)
            plt.close(fig)

        def image_page(heading: str, path: Path):
            img = plt.imread(path)
            h, w = img.shape[:2]
            fig = plt.figure(figsize=(8.27, min(11.69, 8.27 * h / w + 0.8)))
            fig.suptitle(heading, fontsize=13, weight="bold")
            ax = fig.add_axes((0.03, 0.03, 0.94, 0.88))
            ax.imshow(img)
            ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)

        def figure_page(heading: str, fig):
            fig.suptitle(heading, fontsize=13, weight="bold")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        def table_page(heading: str, df: pd.DataFrame, cols: list[str], n: int = 40):
            cols = [c for c in cols if c in df.columns]
            if not len(df) or not cols:
                return
            show = df[cols].head(n).copy()
            for c in show.columns:
                if pd.api.types.is_float_dtype(show[c]):
                    show[c] = show[c].map(lambda v: "" if pd.isna(v) else (f"{v:.2e}" if abs(v) < 1e-3 and v != 0
                                                                             else f"{v:.3g}"))
                else:
                    show[c] = show[c].astype(str).str.slice(0, 40)
            fig = plt.figure(figsize=(11.69, 8.27))
            fig.text(0.04, 0.96, heading, fontsize=14, weight="bold", va="top")
            ax = fig.add_axes((0.02, 0.02, 0.96, 0.88))
            ax.axis("off")
            tab = ax.table(cellText=show.to_numpy(), colLabels=[c.replace("_", " ") for c in show.columns],
                           loc="upper center", cellLoc="left")
            tab.auto_set_font_size(False)
            tab.set_fontsize(7)
            tab.scale(1, 1.15)
            pdf.savefig(fig)
            plt.close(fig)

        de, top, hubs, edges, ora = read("de_results"), read("biomarkers"), read("hub_genes"), read("ppi_edges"), \
            read("enrichment_ora")
        summary = [f"Made with scHubFinder {versions.get('schubfinder', '')}.",
                   "Biomarkers and hub genes are computational candidates. They need confirmation in an "
                   "independent cohort and in the laboratory before any clinical use.", ""]
        if len(top):
            summary.append(f"Cell types tested: {top['cell_type'].nunique()}. Biomarkers listed: {len(top)}.")
        if len(hubs):
            summary.append(f"Hub genes ranked: {len(hubs)}.")
        if len(ora):
            summary.append(f"Enriched pathways: {len(ora)}.")
        summary += ["", "Methods", methods_text(params, versions)]
        text_page(title, "\n".join(summary))
        if (out / "qc_metrics.png").exists():
            image_page("Quality control", out / "qc_metrics.png")
        table_page("Quality control summary", read("qc_summary"), list(read("qc_summary").columns), 40)
        if (out / "umap.png").exists():
            image_page("Cell types (UMAP)", out / "umap.png")
        if len(de):
            figure_page("Biomarkers: volcano plots", volcano_figure(de))
        table_page("Top biomarkers", top, ["cell_type", "gene", "direction", "log2_fold_change", "p_adj", "auc",
                                           "biomarker_score"], 45)
        table_page("Marker panels", read("panel_performance"), ["cell_type", "panel_genes",
                                                                "roc_auc_heldout_donors", "sensitivity",
                                                                "specificity"], 30)
        if len(hubs):
            table_page("Top hub genes", hubs.sort_values(["cell_type", "hub_rank"]).groupby("cell_type").head(10),
                       ["cell_type", "hub_rank", "gene", "log2_fold_change", "kME", "degree", "rra_p"], 45)
            for cell_type, sub in hubs.groupby("cell_type"):
                e = edges[edges["cell_type"] == cell_type] if len(edges) else edges
                if len(e):
                    figure_page(f"Protein network: {cell_type} (red = top hubs)", network_figure(e, sub))
        if len(ora):
            figure_page("Enriched pathways", enrichment_figure(ora))
            table_page("Enriched pathways", ora.sort_values("p_adj"),
                       ["cell_type", "direction", "term", "overlap", "p_adj"], 40)
        gsea = read("enrichment_gsea")
        table_page("GSEA", gsea.sort_values("fdr") if len(gsea) else gsea,
                   ["cell_type", "term", "nes", "fdr"], 40)
    return buf.getvalue()
