import json

import numpy as np
import pandas as pd
import pytest

from schubfinder import NormalizeParams, QCParams, find_biomarkers, preprocess
from schubfinder.biomarker import biomarker_scores, l1_logistic, select_panel, top_biomarkers
from schubfinder.cli import main
from schubfinder.coexpression import dynamic_tree_cut, find_modules, pick_soft_power, tom_similarity
from schubfinder.de import DEParams, bh_adjust, cell_level_stats, differential_expression, guess_reference, pseudobulk
from schubfinder.integrate import integrate

from _sim import DISEASE_GENES, PROGRAM_GENES, simulate


def _prep(seed=3, **kw):
    a = simulate(seed=seed, **kw)
    a = preprocess(a, sample_key="sample", condition_key="condition", qc=QCParams(remove_doublets=False),
                   normalization=NormalizeParams(n_top_genes=500)).adata
    a.obs["cell_type"] = a.obs["true_cell_type"].astype(str)
    integrate(a, "sample", n_comps=20)
    return a


@pytest.fixture(scope="module")
def prepped():
    return _prep()


@pytest.fixture(scope="module")
def de_table(prepped):
    return differential_expression(prepped, DEParams(condition_key="condition", sample_key="sample"))


# ---------- helpers and formulas ----------

def test_guess_reference():
    assert guess_reference(["disease", "control"]) == "control"
    assert guess_reference(["COVID", "Healthy"]) == "Healthy"
    assert guess_reference(["tumor", "normal"]) == "normal"
    assert guess_reference(["KO", "WT"]) == "WT"
    assert guess_reference(["b", "a"]) == "a"  # falls back to alphabetical


def test_bh_matches_statsmodels_formula():
    p = np.array([0.01, 0.04, 0.03, 0.2, np.nan])
    q = bh_adjust(p)
    # sorted: 0.01, 0.03, 0.04, 0.2 -> 0.04, 0.0533, 0.0533, 0.2
    np.testing.assert_allclose(q[:4], [0.04, 0.05333333, 0.05333333, 0.2], rtol=1e-6)
    assert np.isnan(q[4])


def test_pseudobulk_sums_counts(prepped):
    mask = (prepped.obs["cell_type"] == "type_0").to_numpy()
    counts, meta = pseudobulk(prepped, "sample", mask, min_cells=1, sample_cols=["condition"])
    s = "ctrl_1"
    cells = mask & (prepped.obs["sample"] == s).to_numpy()
    expected = np.asarray(prepped.layers["counts"][cells].sum(0)).ravel()
    np.testing.assert_array_equal(counts.loc[s].to_numpy(), expected.astype(int))
    assert meta.loc[s, "condition"] == "control"
    assert meta.loc[s, "n_cells"] == cells.sum()


def test_auc_definition():
    x = np.array([[1.0], [2.0], [3.0], [4.0]])
    stats = cell_level_stats(x, np.array([False, False, True, True]))
    assert stats["auc"].iloc[0] == pytest.approx(1.0)
    stats = cell_level_stats(x, np.array([False, True, True, False]))
    assert stats["auc"].iloc[0] == pytest.approx(0.5)


# ---------- differential expression ----------

def test_pseudobulk_deseq2_finds_planted_genes(de_table):
    assert set(de_table["method"]) == {"pseudobulk DESeq2"}
    assert set(de_table["comparison"]) == {"disease vs control"}
    sig = de_table[de_table["p_adj"] < 0.05]
    for ct, sub in sig.groupby("cell_type"):
        found = set(sub["gene"]) & set(DISEASE_GENES)
        assert len(found) >= 15, (ct, len(found))
        false_pos = (~sub["gene"].isin(DISEASE_GENES)).sum()
        assert false_pos <= 2, (ct, false_pos)
    up = de_table[de_table["gene"].isin(DISEASE_GENES) & (de_table["p_adj"] < 0.05)]
    # planted 3-fold increase -> log2FC about 1.58
    assert up["log2_fold_change"].median() == pytest.approx(np.log2(3), abs=0.3)
    assert up["auc"].median() > 0.7


def test_no_effect_gives_few_false_positives():
    a = _prep(seed=5, disease_effect=1.0)
    de = differential_expression(a, DEParams(condition_key="condition", sample_key="sample"))
    assert (de["p_adj"] < 0.05).sum() <= 3


def test_wilcoxon_fallback_with_one_sample_per_group(prepped):
    a = prepped[prepped.obs["sample"].isin(["ctrl_1", "dis_1"])].copy()
    de = differential_expression(a, DEParams(condition_key="condition", sample_key="sample"))
    assert set(de["method"]) == {"wilcoxon (exploratory)"}
    top = de[de["cell_type"] == "type_0"].nsmallest(20, "p_value")
    assert len(set(top["gene"]) & set(DISEASE_GENES)) >= 15


def test_de_input_checks(prepped):
    with pytest.raises(KeyError):
        differential_expression(prepped, DEParams(condition_key="status"))
    a = prepped.copy()
    a.obs["one"] = "x"
    with pytest.raises(ValueError, match="only one condition"):
        differential_expression(a, DEParams(condition_key="one"))


# ---------- biomarker score and panel ----------

def test_biomarker_score(de_table):
    scored = biomarker_scores(de_table)
    row = scored.iloc[0]
    q = max(row["p_adj"], 1e-300)
    expected = (abs(row["log2_fold_change"]) * np.sqrt(-np.log10(q)) * abs(2 * row["auc"] - 1)
                * (abs(row["pct_test"] - row["pct_reference"]) + 1) / 2)
    assert row["biomarker_score"] == pytest.approx(expected)
    assert (scored.loc[scored["p_adj"] >= 0.05, "biomarker_score"] == 0).all()
    top = top_biomarkers(scored, 10)
    assert top.groupby("cell_type").size().max() == 10
    assert top["gene"].isin(DISEASE_GENES).mean() > 0.95


def test_l1_logistic_is_sparse():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 20))
    y = (x[:, 0] - x[:, 1] > 0).astype(int)
    model = l1_logistic(0.05).fit(x, y)
    nz = np.flatnonzero(model.coef_.ravel())
    assert set(nz) <= {0, 1, 2, 3} and {0, 1} <= set(nz)


def test_panel_held_out_donors(prepped, de_table):
    scored = biomarker_scores(de_table)
    noise = [g for g in prepped.var_names[300:320]]
    candidates = top_biomarkers(scored[scored["cell_type"] == "type_0"], 10)["gene"].tolist() + noise
    mask = (prepped.obs["cell_type"] == "type_0").to_numpy()
    genes, metrics = select_panel(prepped, candidates, "condition", "sample", "control", "disease",
                                  cell_mask=mask, n_bootstrap=10)
    assert metrics["roc_auc_heldout_donors"] > 0.9
    assert metrics["outer_folds"] == 3
    assert genes["gene"].isin(DISEASE_GENES).mean() >= 0.8
    assert genes["selection_frequency"].between(0, 1).all()


# ---------- co-expression ----------

def test_tom_formula():
    a = np.array([[1, 0.5, 0.2], [0.5, 1, 0.4], [0.2, 0.4, 1]])
    tom = tom_similarity(a)
    off = a - np.eye(3)
    k = off.sum(1)
    expected01 = (off[0] @ off[:, 1] + off[0, 1]) / (min(k[0], k[1]) + 1 - off[0, 1])
    assert tom[0, 1] == pytest.approx(expected01)
    assert np.allclose(tom, tom.T) and np.allclose(np.diag(tom), 1)


def test_dynamic_tree_cut_finds_blocks():
    from scipy.cluster.hierarchy import linkage

    rng = np.random.default_rng(0)
    pts = np.vstack([rng.normal(c, 0.1, size=(30, 2)) for c in ((0, 0), (5, 5), (0, 5))])
    labels = dynamic_tree_cut(linkage(pts, "average"), min_size=10)
    assert len(set(labels) - {0}) == 3
    for b in range(3):
        assert len(set(labels[b * 30:(b + 1) * 30])) == 1


def test_soft_power_reaches_scale_free():

    rng = np.random.default_rng(0)
    expr = rng.normal(size=(60, 200))
    power, table = pick_soft_power(expr)
    assert 1 <= power <= 20 and {"power", "signed_r2"} <= set(table.columns)


def test_modules_recover_planted_programs(prepped):
    res = find_modules(prepped, "type_0", "condition", "sample", k=10, n_genes=800, random_state=0)
    g = res.genes.set_index("gene")
    dis = g["module"].reindex(DISEASE_GENES).dropna()
    prog = g["module"].reindex(PROGRAM_GENES).dropna()
    assert len(dis) >= 15 and len(prog) >= 15  # most planted genes are among the variable genes
    disease_mod, program_mod = dis.mode().iat[0], prog.mode().iat[0]
    assert disease_mod != "grey" and program_mod != "grey" and disease_mod != program_mod
    assert (dis == disease_mod).mean() >= 0.9
    assert (prog == program_mod).mean() >= 0.7
    mods = res.modules.set_index("module")
    # Only the disease module is linked to disease, and it goes up
    assert mods.loc[disease_mod, "disease_module"] and mods.loc[disease_mod, "direction"] == "up"
    assert mods["disease_module"].sum() == 1
    hubs = mods.loc[disease_mod, "top_hubs"].split(", ")
    assert set(hubs) <= set(DISEASE_GENES)


# ---------- pipeline and CLI ----------

def test_find_biomarkers_outputs(prepped, tmp_path):
    res = find_biomarkers(prepped.copy(), out_dir=tmp_path, n_bootstrap=5, metacell_size=10, n_module_genes=600)
    for name in ("de_results", "biomarkers", "marker_panels", "panel_performance", "module_genes", "modules"):
        assert res.files[name].exists(), name
    top = pd.read_csv(res.files["biomarkers"])
    assert top["gene"].isin(DISEASE_GENES).mean() > 0.95
    assert top["disease_module_hub"].notna().any()  # biomarkers that are also hubs are flagged
    perf = pd.read_csv(res.files["panel_performance"])
    assert (perf["roc_auc_heldout_donors"] > 0.9).all()
    params = json.loads(res.files["parameters"].read_text())
    assert params["de"]["reference"] == "control"


def test_cli_biomarkers(prepped, tmp_path, capsys):
    a = prepped.copy()
    a.write_h5ad(tmp_path / "clustered.h5ad")
    code = main(["biomarkers", str(tmp_path / "clustered.h5ad"), "--out", str(tmp_path / "out"),
                 "--n-bootstrap", "5", "--metacell-size", "10", "-q"])
    assert code == 0
    out = capsys.readouterr().out
    assert "Top biomarkers" in out and "Disease-associated co-expression modules" in out


def test_covariates_in_design(prepped, caplog):
    a = prepped.copy()
    # A sample-level covariate shared across conditions (like donor in a paired design)
    pair = {"ctrl_1": "p1", "dis_1": "p1", "ctrl_2": "p2", "dis_2": "p2", "ctrl_3": "p3", "dis_3": "p3"}
    a.obs["pair"] = a.obs["sample"].astype(str).map(pair)
    # And one confounded with the condition, which must be dropped with a warning
    a.obs["site"] = a.obs["condition"].astype(str) + "_site"
    de = differential_expression(a, DEParams(condition_key="condition", sample_key="sample",
                                             covariates=["pair", "site"]))
    sig = de[(de["p_adj"] < 0.05) & (de["cell_type"] == "type_0")]
    assert len(set(sig["gene"]) & set(DISEASE_GENES)) >= 15
    assert "confounded" in caplog.text
