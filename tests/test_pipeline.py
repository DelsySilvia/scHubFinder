import json

import anndata as ad
import pytest

from schubfinder import preprocess
from schubfinder.cli import main


def test_preprocess_end_to_end(tmp_path, sim):
    sim.write_h5ad(tmp_path / "data.h5ad")
    res = preprocess(tmp_path / "data.h5ad", out_dir=tmp_path / "out", sample_key="sample", condition_key="condition")
    for key in ("h5ad", "qc_summary", "qc_plot", "parameters"):
        assert res.files[key].exists()
    saved = ad.read_h5ad(res.files["h5ad"])
    assert {"counts", "log1p"} <= set(saved.layers)
    assert "highly_variable" in saved.var
    params = json.loads(res.files["parameters"].read_text())
    assert params["species"] == "human"
    assert params["qc"]["sample_key"] == "sample"
    assert params["condition_key"] == "condition"


def test_preprocess_accepts_anndata_and_checks_columns(sim):
    with pytest.raises(KeyError, match="disease_status"):
        preprocess(sim, condition_key="disease_status")


def test_cli(tmp_path, sim, capsys):
    sim.obs[["sample", "condition"]].to_csv(tmp_path / "meta.csv")
    bare = sim.copy()
    bare.obs = bare.obs[[]]
    bare.write_h5ad(tmp_path / "data.h5ad")
    code = main([
        "preprocess", str(tmp_path / "data.h5ad"), "--out", str(tmp_path / "out"),
        "--metadata", str(tmp_path / "meta.csv"), "--sample-key", "sample",
        "--condition-key", "condition", "--n-hvg", "500", "-q",
    ])
    assert code == 0
    assert (tmp_path / "out" / "preprocessed.h5ad").exists()
    assert "cells_kept" in capsys.readouterr().out


def test_cli_reports_errors(tmp_path, capsys):
    assert main(["preprocess", str(tmp_path / "missing.h5ad"), "--out", str(tmp_path / "o")]) == 1
    assert "Error" in capsys.readouterr().err
