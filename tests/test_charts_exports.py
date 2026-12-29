"""Charts and download formats of the web app, on a small saved results folder."""

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("altair")


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(60)]
    de = pd.DataFrame({"cell_type": np.repeat(["T", "B"], 60), "comparison": "disease_vs_control",
                       "gene": genes * 2, "log2_fold_change": rng.normal(0, 1.5, 120),
                       "p_adj": rng.uniform(1e-8, 1, 120)})
    de["biomarker_score"] = -np.log10(de["p_adj"]) * de["log2_fold_change"].abs()
    de["direction"] = np.where(de["log2_fold_change"] > 0, "up", "down")
    de.to_csv(out / "de_results.csv", index=False)
    top = de.sort_values("biomarker_score", ascending=False).groupby("cell_type").head(10).assign(auc=0.8)
    top.to_csv(out / "biomarkers.csv", index=False)
    pd.DataFrame({"cell_type": ["T", "B"], "s1": [10, 5], "s2": [3, 8]}).to_csv(
        out / "cell_type_composition.csv", index=False)
    pd.DataFrame({"cell_type": "T", "gene": genes[:8], "hub_rank": range(1, 9), "rra_p": 0.01, "degree": 3}).to_csv(
        out / "hub_genes.csv", index=False)
    pd.DataFrame({"cell_type": "T", "gene_a": genes[:7], "gene_b": genes[1:8], "score": 0.9}).to_csv(
        out / "ppi_edges.csv", index=False)
    pd.DataFrame({"cell_type": ["T", "B"], "direction": ["up", "down"], "library": "H", "term": ["P1", "P2"],
                  "overlap": [5, 3], "set_size": [50, 40], "fold_enrichment": [3.0, 2.0],
                  "p_adj": [1e-4, 0.01], "genes": ["G1;G2", "G3"]}).to_csv(out / "enrichment_ora.csv", index=False)
    pd.DataFrame({"cell_type": "T", "library": "H", "term": ["P1", "P3"], "nes": [2.1, -1.8],
                  "p_value": [1e-3, 1e-2], "fdr": [0.01, 0.05], "leading_edge": "G1"}).to_csv(
        out / "enrichment_gsea.csv", index=False)
    pd.DataFrame({"cell_type": ["T"], "panel_genes": ["G1, G2"], "roc_auc_heldout_donors": [0.9]}).to_csv(
        out / "panel_performance.csv", index=False)
    (out / "run_parameters.json").write_text(json.dumps({"species": "human", "biomarkers": {"alpha": 0.05}}))
    return out


def test_every_chart_builds_and_saves(results):
    from schubfinder import charts

    read = lambda n: pd.read_csv(results / f"{n}.csv")  # noqa: E731
    de, top, hubs = read("de_results"), read("biomarkers"), read("hub_genes")
    rng = np.random.default_rng(1)
    cells = pd.DataFrame({"UMAP1": rng.normal(size=200), "UMAP2": rng.normal(size=200),
                          "cell_type": rng.choice(["T", "B"], 200), "condition": rng.choice(["ctrl", "dis"], 200),
                          "total_counts": rng.uniform(500, 5000, 200)})
    expr = {"G1": rng.poisson(1, 200).astype(float), "G2": rng.poisson(2, 200).astype(float)}
    built = [
        charts.umap_chart(cells, "cell_type"), charts.umap_chart(cells, "total_counts"),
        charts.composition_chart(read("cell_type_composition")),
        charts.composition_chart(read("cell_type_composition"), as_percent=False),
        charts.qc_chart(cells, "total_counts", "condition"),
        charts.volcano_chart(de, "T", min_lfc=1.0), charts.top_genes_chart(top, "T"),
        charts.fold_change_heatmap(de, ["G1", "G2", "G3"]),
        charts.expression_dotplot(charts.expression_summary(cells, expr, ["cell_type", "condition"])),
        charts.expression_violin(cells, expr["G1"], "G1", "cell_type", split="condition"),
        charts.network_chart(read("ppi_edges"), hubs), charts.hub_score_chart(hubs, "T"),
        charts.pathway_chart(read("enrichment_ora")), charts.pathway_chart(read("enrichment_ora"), style="Dots"),
        charts.gsea_chart(read("enrichment_gsea")), charts.panel_chart(read("panel_performance")),
    ]
    for chart in built:
        chart.to_dict()  # valid Vega-Lite
    summ = charts.expression_summary(cells, expr, ["cell_type"])
    assert set(summ["group"]) == {"T", "B"} and summ["pct_expressing"].between(0, 100).all()
    vol = charts.volcano_chart(de, "T")
    assert charts.chart_bytes(vol, "png").startswith(b"\x89PNG")
    assert b"<svg" in charts.chart_bytes(vol, "svg")
    assert charts.chart_bytes(vol, "pdf").startswith(b"%PDF")
    assert b"vega" in charts.chart_bytes(vol, "html")


def test_downloads(results):
    from schubfinder import exports

    files = exports.result_files(results)
    assert files[0].name == "biomarkers.csv"  # most useful first
    df = pd.read_csv(results / "biomarkers.csv")
    assert exports.table_bytes(df, "csv").startswith(b"cell_type")
    assert b"\t" in exports.table_bytes(df, "tsv")
    book = pd.read_excel(io.BytesIO(exports.excel_workbook(results)), sheet_name=None)
    assert {"contents", "biomarkers", "de_results", "hub_genes"} <= set(book)
    assert len(book["de_results"]) == 120
    pdf = exports.pdf_report(results)
    assert pdf.startswith(b"%PDF") and len(pdf) > 10_000
    z = zipfile.ZipFile(io.BytesIO(exports.zip_files(files[:2], {"note.txt": b"x"})))
    assert z.namelist() == [files[0].name, files[1].name, "note.txt"]
    assert exports.human_size(2_500_000) == "2.4 MB"
