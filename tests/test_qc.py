import numpy as np
import pytest

from schubfinder import QCParams, plot_qc, run_qc
from schubfinder.io import prepare_counts
from schubfinder.qc import annotate_gene_groups, calculate_qc_metrics, flag_low_quality, mad_outlier

from _sim import simulate


def test_mad_outlier_sides():
    v = np.array([10, 11, 9, 10, 10, 11, 9, 50, -30], dtype=float)
    assert mad_outlier(v, 3, "both").tolist() == [False] * 7 + [True, True]
    assert mad_outlier(v, 3, "upper").tolist() == [False] * 7 + [True, False]
    assert mad_outlier(v, 3, "lower").tolist() == [False] * 8 + [True]


def test_mad_outlier_per_group():
    # Value 20 is normal in group b but an outlier in group a.
    v = np.array([1, 1.1, 0.9, 1, 20, 20, 21, 19, 20, 20.5])
    g = np.array(["a"] * 4 + ["a"] + ["b"] * 5)
    flags = mad_outlier(v, 3, "both", g)
    assert flags[4] and not flags[5:].any()


def test_mad_zero_flags_nothing():
    assert not mad_outlier(np.ones(10), 3).any()


def test_gene_groups(sim):
    annotate_gene_groups(sim)
    assert sim.var["mt"].sum() == 13
    assert sim.var["ribo"].sum() == 40
    assert set(sim.var_names[sim.var["hb"]]) == {"HBA1", "HBA2", "HBB"}


def test_gene_groups_mouse():
    m = simulate(species="mouse")
    annotate_gene_groups(m)
    assert m.var["mt"].sum() == 13 and m.var["ribo"].sum() == 40


def test_qc_metrics(sim):
    prepare_counts(sim)
    calculate_qc_metrics(sim)
    x = sim.layers["counts"]
    np.testing.assert_allclose(sim.obs["total_counts"], np.asarray(x.sum(1)).ravel(), rtol=1e-5)
    np.testing.assert_array_equal(sim.obs["n_genes_by_counts"], np.asarray((x > 0).sum(1)).ravel())
    mt = np.asarray(x[:, sim.var["mt"].to_numpy()].sum(1)).ravel()
    np.testing.assert_allclose(sim.obs["pct_counts_mt"], 100 * mt / sim.obs["total_counts"], rtol=1e-4)


def test_planted_bad_cells_are_caught(sim):
    prepare_counts(sim)
    flag_low_quality(sim, QCParams(sample_key="sample"))
    flagged = sim.obs["qc_low_quality"].to_numpy()
    planted = sim.obs["planted_bad"].to_numpy()
    recall = (flagged & planted).sum() / planted.sum()
    false_pos = (flagged & ~planted).sum() / (~planted).sum()
    assert recall > 0.95
    # Counts/genes rules (5 MADs) almost never hit good cells; the stricter
    # mitochondrial rule (3 MADs, upper side) is allowed a few percent.
    non_mt = sim.obs[["qc_outlier_counts", "qc_outlier_genes", "qc_outlier_top20"]].any(axis=1).to_numpy()
    assert (non_mt & ~planted).sum() / (~planted).sum() < 0.01
    assert false_pos < 0.08


def test_run_qc_filters_and_summarises(sim):
    prepare_counts(sim)
    n_before = sim.n_obs
    filtered, summary = run_qc(sim, QCParams(sample_key="sample"))
    assert filtered.n_obs < n_before
    assert not filtered.obs["planted_bad"].any() or filtered.obs["planted_bad"].mean() < 0.01
    # Scrublet really ran (scores present), not silently skipped
    assert filtered.obs["doublet_score"].notna().all()
    assert summary.loc["total", "cells_before"] == n_before
    assert summary.loc["total", "cells_kept"] == filtered.n_obs
    assert set(summary.index) == {*sim.obs["sample"].unique(), "total"}
    assert filtered.uns["schubfinder"]["qc"]["cells_after"] == filtered.n_obs
    # Genes seen in fewer than 3 cells were dropped
    assert (np.asarray((filtered.layers["counts"] > 0).sum(0)).ravel() >= 3).all()


def test_hard_mt_ceiling(sim):
    prepare_counts(sim)
    params = QCParams(max_pct_mt=12.0, remove_doublets=False)
    filtered, _ = run_qc(sim, params)
    assert (filtered.obs["pct_counts_mt"] <= 12.0).all()


def test_missing_sample_column(sim):
    prepare_counts(sim)
    with pytest.raises(KeyError, match="donor"):
        run_qc(sim, QCParams(sample_key="donor"))


def test_plot_qc(tmp_path, sim):
    prepare_counts(sim)
    run_qc(sim, QCParams(remove_doublets=False))
    path = plot_qc(sim, tmp_path / "qc.png")
    assert path.exists() and path.stat().st_size > 1000


def test_technical_genes_marks_mito_ribo_hb_but_not_kinases():
    from schubfinder.qc import technical_genes

    genes = ["MT-CO1", "RPL13A", "RPS27A", "RPLP0", "RPSA", "MRPL12", "HBB", "mt-Nd1", "Rpl7",
             "RPS6KA1", "RPS6KB1", "HBEGF", "GAPDH", "ISG15", "RPL22L1"]
    mask = technical_genes(genes)
    assert mask[["MT-CO1", "RPL13A", "RPS27A", "RPLP0", "RPSA", "MRPL12", "HBB", "mt-Nd1", "Rpl7",
                 "RPL22L1"]].all()
    assert not mask[["RPS6KA1", "RPS6KB1", "HBEGF", "GAPDH", "ISG15"]].any()
