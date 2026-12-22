"""Checks on real public data (10x Genomics peripheral blood cells).

* PBMC 68k subset bundled with scanpy (700 cells x 765 genes): its main matrix is scaled.
  Newer scanpy releases (>= 1.13) also ship raw counts in ``layers['counts']``; then the
  pipeline must find them and run offline on real data. Without that layer it must be refused.
* PBMC 3k (2,700 cells, all genes, raw counts) is downloaded by scanpy; that test is
  skipped when there is no internet access.
"""

import pytest
import scanpy as sc

from schubfinder import DataFormatError, NormalizeParams, guess_species, preprocess
from schubfinder.io import prepare_counts


def test_bundled_pbmc68k_subset(tmp_path):
    adata = sc.datasets.pbmc68k_reduced()
    assert guess_species(adata.var_names) == "human"
    if "counts" not in adata.layers:
        pytest.skip("This scanpy version bundles PBMC 68k without raw counts")
    res = preprocess(adata, out_dir=tmp_path, normalization=NormalizeParams(n_top_genes=300))
    out = res.adata
    assert out.uns["schubfinder"]["counts_source"] == "layers['counts']"
    assert 600 < out.n_obs <= 700
    assert out.var["highly_variable"].sum() == 300
    assert (tmp_path / "preprocessed.h5ad").exists()


def test_normalized_only_real_data_is_refused():
    adata = sc.datasets.pbmc68k_reduced()
    adata.layers.pop("counts", None)
    adata.raw = None
    with pytest.raises(DataFormatError, match="raw counts"):
        prepare_counts(adata)


@pytest.mark.network
def test_pbmc3k(tmp_path):
    try:
        adata = sc.datasets.pbmc3k()
    except Exception as err:  # noqa: BLE001 - any download failure means offline
        pytest.skip(f"PBMC 3k download unavailable: {err.__class__.__name__}")
    res = preprocess(adata, out_dir=tmp_path)
    out = res.adata
    qc = out.uns["schubfinder"]["qc"]
    assert out.uns["schubfinder"]["species"] == "human"
    # Typical QC keeps most of the 2,700 cells and drops genes seen in < 3 cells
    assert 2000 < qc["cells_after"] < 2700
    assert qc["genes_after"] < 32738
    assert out.var["highly_variable"].sum() == 2000
    # Well-known blood-cell markers survive filtering
    for gene in ("CD3E", "MS4A1", "LYZ", "NKG7"):
        assert gene in out.var_names
    print(res.qc_summary.to_string())
