import json
import math

import numpy as np
import pandas as pd
import pytest

from schubfinder import find_biomarkers, interpret
from schubfinder.cli import main
from schubfinder.enrichment import gsea_prerank, over_representation, read_gmt
from schubfinder.network import centralities, consensus_hubs, load_edge_list, robust_rank_aggregation
from schubfinder.report import methods_text, software_versions

from _sim import DISEASE_GENES, PROGRAM_GENES
from test_biomarkers import _prep


# ---------- network formulas ----------

def test_centralities_small_graph():
    # Triangles A-B-C and A-C-D share edge A-C; D-E hangs off; F is isolated.
    e = pd.DataFrame({"gene_a": ["A", "A", "A", "B", "C", "D"], "gene_b": ["B", "C", "D", "C", "D", "E"]})
    c = centralities(e, list("ABCDEF")).set_index("gene")
    assert c.loc["A", "degree"] == 3 and c.loc["F", "degree"] == 0
    # MCC = sum over maximal cliques of (|C|-1)!: A in {A,B,C},{A,C,D} -> 2!+2! = 4; D also in {D,E} -> 2+1 = 3
    assert c.loc["A", "mcc"] == 4 and c.loc["D", "mcc"] == 3 and c.loc["E", "mcc"] == math.factorial(1)
    # D is the only bridge to E, so it has the highest betweenness
    assert c["betweenness"].idxmax() == "D"
    # closeness of A within its component of 5 nodes: distances 1,1,1,2 -> 4/5
    assert c.loc["A", "closeness"] == pytest.approx(0.8)
    assert c.loc["F", "closeness"] == 0


def test_consensus_and_rra():
    f = pd.DataFrame({"gene": list("abcd"), "degree": [4, 3, 2, 1], "kME": [0.9, 0.8, 0.1, np.nan]})
    h = consensus_hubs(f, criteria=("degree", "kME"))
    assert h["gene"].tolist() == ["a", "b", "c", "d"]
    assert h.loc[h["gene"] == "a", "mean_rank"].iat[0] == 1
    assert h["rra_p"].iat[0] < h["rra_p"].iat[-1]
    # 100 genes ranked by 3 criteria: gene 0 is first everywhere, the rest are shuffled.
    rng = np.random.default_rng(0)
    ranks = np.column_stack([np.concatenate([[1], rng.permutation(np.arange(2, 101))]) for _ in range(3)])
    p = robust_rank_aggregation(ranks)
    assert p[0] < 1e-4  # 3 * (1/100)^3
    assert np.median(p[1:]) > 0.3


def test_edge_list_reader(tmp_path):
    pd.DataFrame({"protein1": ["A", "B"], "protein2": ["B", "C"], "combined_score": [900, 300]}).to_csv(
        tmp_path / "e.tsv", sep="\t", index=False)
    e = load_edge_list(tmp_path / "e.tsv", min_score=0.4)
    assert e.to_dict("records") == [{"gene_a": "A", "gene_b": "B", "score": 0.9}]


# ---------- enrichment ----------

def test_hypergeometric_by_hand():
    from scipy.special import comb

    bg = [f"g{i}" for i in range(20)]
    sets = {"S": bg[:8]}
    res = over_representation(bg[:4] + bg[10:12], sets, bg, min_size=1)
    # N=20, K=8, n=6, k=4
    expected = sum(comb(8, i) * comb(12, 6 - i) for i in range(4, 7)) / comb(20, 6)
    assert res.loc[0, "p_value"] == pytest.approx(expected)
    assert res.loc[0, "overlap"] == 4


def test_gsea_finds_planted_set():
    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(1500)]
    r = pd.Series(rng.normal(size=1500), index=genes)
    r.iloc[:25] += 4
    res = gsea_prerank(r, {"planted": genes[:25], "random": list(rng.choice(genes, 30, replace=False))},
                       permutations=200).set_index("term")
    assert res.loc["planted", "nes"] > 2 and res.loc["planted", "fdr"] < 0.05
    assert res.loc["random", "fdr"] > 0.05


def test_read_gmt(tmp_path):
    (tmp_path / "s.gmt").write_text("SET_A\tdesc\tA\tB\nSET_B\thttp://x\tC\n")
    assert read_gmt(tmp_path / "s.gmt") == {"SET_A": ["A", "B"], "SET_B": ["C"]}


# ---------- full interpret step on simulated data (offline) ----------

@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    a = _prep()
    find_biomarkers(a, out_dir=out, n_bootstrap=5, metacell_size=10, n_module_genes=600)
    rng = np.random.default_rng(1)
    # A dense interaction cluster among the planted disease genes, plus random noise edges.
    pairs = [(a1, b1) for i, a1 in enumerate(DISEASE_GENES[:12]) for b1 in DISEASE_GENES[i + 1:12]]
    others = list(a.var_names[300:500])
    pairs += [tuple(rng.choice(others, 2, replace=False)) for _ in range(60)]
    pairs += [(DISEASE_GENES[0], g) for g in DISEASE_GENES[12:]]
    pd.DataFrame(pairs, columns=["gene_a", "gene_b"]).assign(score=0.9).to_csv(out / "edges.csv", index=False)
    gmt = out / "sets.gmt"
    rnd = list(rng.choice(others, 40, replace=False))
    gmt.write_text("\n".join([
        "DISEASE_PATHWAY\tplanted\t" + "\t".join(DISEASE_GENES),
        "PROGRAM\tplanted\t" + "\t".join(PROGRAM_GENES),
        "RANDOM\tnoise\t" + "\t".join(rnd),
    ]) + "\n")
    return out


def test_interpret_offline(results):
    files = interpret(results, edge_list=results / "edges.csv", gene_sets=[str(results / "sets.gmt")],
                      gsea_permutations=200)
    hubs = pd.read_csv(files["hub_genes"])
    for ct, sub in hubs.groupby("cell_type"):
        top = sub.nsmallest(5, "hub_rank")["gene"]
        assert top.isin(DISEASE_GENES).all(), (ct, top.tolist())
    assert {"degree", "betweenness", "closeness", "mcc", "kME", "rra_p"} <= set(hubs.columns)
    ora = pd.read_csv(files["enrichment_ora"])
    up = ora[(ora["direction"] == "up")].set_index(["cell_type", "term"])["p_adj"]
    for ct in hubs["cell_type"].unique():
        assert up.loc[(ct, "DISEASE_PATHWAY")] < 1e-6
    gsea = pd.read_csv(files["enrichment_gsea"])
    best = gsea.sort_values("p_value").groupby("cell_type").head(1)
    assert (best["term"] == "DISEASE_PATHWAY").all() and (best["nes"] > 0).all()
    params = json.loads(files["parameters"].read_text())
    assert params["network"]["source"].startswith("local file")
    html = files["report"].read_text()
    for section in ("Quality control", "Biomarkers", "Hub genes", "Pathways", "Methods", "PyDESeq2"):
        assert section in html
    assert "data:image/png;base64" in html


def test_cli_interpret_and_report(results, capsys):
    code = main(["interpret", str(results), "--edge-list", str(results / "edges.csv"),
                 "--gene-sets", str(results / "sets.gmt"), "--no-gsea", "-q"])
    assert code == 0
    assert main(["report", str(results)]) == 0
    assert "report.html" in capsys.readouterr().out


def test_interpret_needs_biomarkers(tmp_path):
    with pytest.raises(FileNotFoundError):
        interpret(tmp_path)


def test_methods_text_mentions_choices():
    text = methods_text({"qc": {"nmads": 5, "nmads_mt": 3, "sample_key": "donor", "remove_doublets": True,
                                "min_cells": 3, "cells_before": 100, "cells_after": 90},
                         "de": {"test_levels": ["disease"], "reference": "control", "condition_key": "status",
                                "sample_key": "donor", "covariates": ["sex"]}}, software_versions())
    assert "Scrublet" in text and "adjusting for sex" in text and "'control'" in text


# ---------- online services (GitHub Actions only) ----------

@pytest.mark.network
def test_string_and_enrichr_online(tmp_path):
    from schubfinder import fetch_string_network, load_gene_sets

    try:
        edges = fetch_string_network(["ISG15", "IFI6", "MX1", "IFIT1", "IFIT3", "OAS1", "ACTB"], species="human",
                                     required_score=700, cache_dir=tmp_path)
    except Exception as err:  # noqa: BLE001
        pytest.skip(f"STRING unavailable: {err!r}")
    genes = set(edges["gene_a"]) | set(edges["gene_b"])
    assert {"ISG15", "MX1", "IFIT1"} <= genes
    try:
        libs = load_gene_sets(["MSigDB_Hallmark"], organism="human", cache_dir=tmp_path)
    except Exception as err:  # noqa: BLE001
        pytest.skip(f"Enrichr unavailable: {err!r}")
    sets = next(iter(libs.values()))
    ifn = [k for k in sets if "Interferon Alpha" in k]
    assert ifn and "ISG15" in sets[ifn[0]]


def test_ribosomal_clique_left_out_of_hubs_and_pathways():
    from schubfinder.enrichment import enrich_cell_types
    from schubfinder.network import hub_genes_for_cell_type

    ribo = ["RPL3", "RPL4", "RPS3", "RPS6", "RPLP0", "MT-CO1"]
    real = ["STAT1", "ISG15", "IRF7", "MX1", "OAS1"]
    genes = ribo + real
    bio = pd.DataFrame({"cell_type": "T", "gene": genes})
    de = pd.DataFrame({"cell_type": "T", "comparison": "d vs c", "gene": genes + [f"G{i}" for i in range(60)],
                       "log2_fold_change": [2.0] * len(genes) + [0.1] * 60,
                       "p_adj": [1e-5] * len(genes) + [0.9] * 60})
    pairs = [(a, b) for i, a in enumerate(ribo) for b in ribo[i + 1:]]
    pairs += [("STAT1", g) for g in real[1:]] + [("RPL3", "STAT1")]
    edges = pd.DataFrame(pairs, columns=["gene_a", "gene_b"]).assign(score=0.9)
    hubs, _ = hub_genes_for_cell_type("T", bio, de, None, None, edges=edges)
    assert not hubs["gene"].isin(ribo).any()
    assert hubs.iloc[0]["gene"] == "STAT1"
    kept, _ = hub_genes_for_cell_type("T", bio, de, None, None, edges=edges, exclude_technical=False)
    assert kept["gene"].isin(ribo).any()

    sets = {"TRANSLATION": ribo[:5], "INTERFERON": real}
    ora, _ = enrich_cell_types(de, bio, {"lib": sets}, run_gsea=False)
    assert "TRANSLATION" not in set(ora["term"])
    ora_all, _ = enrich_cell_types(de, bio, {"lib": sets}, run_gsea=False, exclude_technical=False)
    assert "TRANSLATION" in set(ora_all["term"])
