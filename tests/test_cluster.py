import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from schubfinder import NormalizeParams, QCParams, annotate, cluster_and_annotate, preprocess, score_marker_sets
from schubfinder.cli import main
from schubfinder.integrate import batch_mixing, integrate

from _sim import simulate


@pytest.fixture(scope="module")
def prepped():
    """Simulated data with a strong per-sample batch effect, preprocessed."""
    adata = simulate(seed=1, batch_effect=0.5)
    res = preprocess(adata, sample_key="sample", condition_key="condition",
                     qc=QCParams(remove_doublets=False), normalization=NormalizeParams(n_top_genes=500))
    return res.adata


def test_harmony_mixes_batches(prepped):
    a = prepped.copy()
    integrate(a, batch_key="sample", n_comps=20)
    before = batch_mixing(a, "sample", "X_pca")
    after = batch_mixing(a, "sample", "X_pca_harmony")
    assert a.uns["schubfinder"]["embedding"] == "X_pca_harmony"
    assert after > before + 0.2
    assert after > 0.6


def test_no_integration_with_one_batch(prepped):
    a = prepped.copy()
    a.obs["one"] = "x"
    integrate(a, batch_key="one", n_comps=20)
    assert a.uns["schubfinder"]["embedding"] == "X_pca"


def test_clusters_recover_cell_types(prepped, tmp_path):
    res = cluster_and_annotate(prepped.copy(), out_dir=tmp_path, n_comps=20, resolution=0.3)
    a = res.adata
    ari = adjusted_rand_score(a.obs["true_cell_type"], a.obs["leiden"])
    assert ari > 0.9, ari
    assert "X_umap" in a.obsm
    # no labels given -> clusters become provisional cell types
    assert a.obs["cell_type"].str.startswith("cluster_").all()
    for key in ("h5ad", "umap", "cluster_markers", "composition", "parameters"):
        assert res.files[key].exists()
    markers = pd.read_csv(res.files["cluster_markers"])
    assert {"group", "gene", "log2_fold_change", "p_adj"} <= set(markers.columns)
    params = json.loads(res.files["parameters"].read_text())
    assert params["integration"]["method"] == "harmony"
    assert params["clustering"]["n_clusters"] == a.obs["leiden"].nunique()
    # composition table: cell types x samples, all cells counted
    comp = pd.read_csv(res.files["composition"], index_col=0)
    assert comp.to_numpy().sum() == a.n_obs


def _true_markers(adata, n=8):
    """Top genes of each simulated cell type, found from the true labels."""
    x = adata.layers["log1p"]
    x = x.toarray() if hasattr(x, "toarray") else x
    out = {}
    for t in sorted(adata.obs["true_cell_type"].unique()):
        m = adata.obs["true_cell_type"].to_numpy() == t
        diff = x[m].mean(0) - x[~m].mean(0)
        out[t] = list(adata.var_names[np.argsort(-diff)[:n]])
    return out


def test_marker_scores_label_clusters(prepped):
    res = cluster_and_annotate(prepped.copy(), n_comps=20, resolution=0.3,
                               markers=_true_markers(prepped))
    a = res.adata
    assert (a.obs["cell_type"] == a.obs["true_cell_type"]).mean() > 0.95
    assert a.uns["schubfinder"]["annotation"]["source"] == "marker-gene scores"


def test_marker_file_formats(prepped, tmp_path):
    m = _true_markers(prepped)
    (tmp_path / "m.json").write_text(json.dumps(m))
    rows = [(t, g) for t, gs in m.items() for g in gs]
    pd.DataFrame(rows, columns=["cell_type", "gene"]).to_csv(tmp_path / "m.csv", index=False)
    a = prepped.copy()
    a.obs["leiden"] = a.obs["true_cell_type"].astype(str).astype("category")
    for f in ("m.json", "m.csv"):
        score_marker_sets(a, tmp_path / f)
        assert (a.obs["marker_label"] == a.obs["true_cell_type"]).all()
    # lower-case (mouse-style) marker names still match
    score_marker_sets(a, {k: [g.lower() for g in v] for k, v in m.items()})
    assert (a.obs["marker_label"] == a.obs["true_cell_type"]).all()


def test_existing_labels(prepped):
    a = prepped.copy()
    a.obs["leiden"] = "0"
    annotate(a, cell_type_key="true_cell_type")
    assert (a.obs["cell_type"] == a.obs["true_cell_type"]).all()
    with pytest.raises(KeyError):
        annotate(a, cell_type_key="nope")


def _train_celltypist_model(ref):
    """Small CellTypist model trained on simulated reference cells.

    Built directly with scikit-learn because celltypist.train() does not yet support
    scikit-learn >= 1.8; the model object is the same kind CellTypist ships.
    """
    from celltypist.models import Model
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    x = ref.layers["log1p"]
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(max_iter=500).fit(np.clip(scaler.transform(x), -10, 10), ref.obs["true_cell_type"].astype(str))
    clf.features = np.asarray(ref.var_names)
    return Model(clf, scaler, {"details": "simulated reference"})


def test_celltypist_custom_model(prepped, tmp_path):
    pytest.importorskip("celltypist")
    ref = prepped[prepped.obs["sample"].isin(["ctrl_1", "dis_1"])]
    model = _train_celltypist_model(ref)
    path = tmp_path / "sim_model.pkl"
    model.write(str(path))
    res = cluster_and_annotate(prepped.copy(), n_comps=20, resolution=0.3, celltypist_model=str(path))
    a = res.adata
    assert (a.obs["cell_type"] == a.obs["true_cell_type"]).mean() > 0.95
    assert {"celltypist_label", "celltypist_conf", "celltypist_majority"} <= set(a.obs.columns)


def test_cli_run(tmp_path, capsys):
    adata = simulate(seed=2, batch_effect=0.3)
    adata.write_h5ad(tmp_path / "data.h5ad")
    code = main(["run", str(tmp_path / "data.h5ad"), "--out", str(tmp_path / "out"), "--sample-key", "sample",
                 "--condition-key", "condition", "--no-doublets", "--n-hvg", "500", "--n-pcs", "20",
                 "--resolution", "0.3", "-q"])
    assert code == 0
    for f in ("preprocessed.h5ad", "clustered.h5ad", "umap.png", "cluster_markers.csv"):
        assert (tmp_path / "out" / f).exists()
    assert "Cells per cell type" in capsys.readouterr().out


def test_cluster_requires_preprocessing(tmp_path):
    with pytest.raises(ValueError, match="preprocess"):
        cluster_and_annotate(simulate())


def test_many_clusters_can_be_saved(prepped, tmp_path):
    """With many clusters the full marker result is too large for .h5ad; it must not be kept."""
    from schubfinder.cluster import cluster_markers

    a = prepped.copy()
    a.obs["many"] = pd.Categorical([f"c{i % 120}" for i in range(a.n_obs)])
    table = cluster_markers(a, groupby="many", n_genes=5)
    assert table["group"].nunique() == 120
    a.write_h5ad(tmp_path / "x.h5ad")
