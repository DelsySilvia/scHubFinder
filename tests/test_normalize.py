import numpy as np
import pytest

from schubfinder import NormalizeParams, run_normalization
from schubfinder.io import prepare_counts


def test_log1p_formula(sim):
    prepare_counts(sim)
    run_normalization(sim, NormalizeParams(n_top_genes=200))
    x = sim.layers["counts"].toarray()
    expected = np.log1p(1e4 * x / x.sum(1, keepdims=True))
    np.testing.assert_allclose(sim.X.toarray(), expected, rtol=1e-4, atol=1e-5)
    # raw counts untouched
    assert np.allclose(sim.layers["counts"].data, np.round(sim.layers["counts"].data))


def test_hvgs(sim):
    prepare_counts(sim)
    run_normalization(sim, NormalizeParams(n_top_genes=300, batch_key="sample"))
    assert sim.var["highly_variable"].sum() == 300
    # Chosen genes are more over-dispersed (variance / mean of raw counts) than the rest
    x = sim.layers["counts"].toarray()
    ratio = x.var(0) / np.maximum(x.mean(0), 1e-9)
    hvg = sim.var["highly_variable"].to_numpy()
    assert np.median(ratio[hvg]) > np.median(ratio[~hvg])
    assert sim.uns["schubfinder"]["normalization"]["n_hvg"] == 300


def test_pearson_residuals(sim):
    sim = sim[:300].copy()
    prepare_counts(sim)
    run_normalization(sim, NormalizeParams(method="pearson", n_top_genes=200, theta=100))
    z = sim.layers["pearson_residuals"]
    x = sim.layers["counts"].toarray().astype(np.float64)
    mu = x.sum(1, keepdims=True) * x.sum(0, keepdims=True) / x.sum()
    with np.errstate(invalid="ignore"):
        expected = (x - mu) / np.sqrt(mu + mu**2 / 100)
    clip = np.sqrt(x.shape[0])
    seen = x.sum(0) > 0  # genes never detected give 0/0
    np.testing.assert_allclose(z[:, seen], np.clip(expected, -clip, clip)[:, seen], rtol=1e-3, atol=1e-3)


def test_bad_method(sim):
    prepare_counts(sim)
    with pytest.raises(ValueError):
        run_normalization(sim, NormalizeParams(method="tpm"))
