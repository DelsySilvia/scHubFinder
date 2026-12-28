import gzip

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from scipy import io as spio
from scipy import sparse

from schubfinder import DataFormatError, detect_format, guess_species, load_data
from schubfinder.io import prepare_counts

from _sim import simulate


def _small(sim, n=200):
    return sim[:n].copy()


def test_detect_format(tmp_path):
    cases = {
        "a.h5ad": "h5ad", "a.h5": "10x_h5", "a.loom": "loom", "a.csv": "csv", "a.csv.gz": "csv",
        "a.tsv.gz": "tsv", "a.txt": "tsv", "obj.rds": "rds", "matrix.mtx.gz": "10x_mtx",
    }
    for name, fmt in cases.items():
        assert detect_format(tmp_path / name) == fmt
    with pytest.raises(DataFormatError):
        detect_format(tmp_path / "a.xyz")


def test_h5ad_roundtrip(tmp_path, sim):
    small = _small(sim)
    small.write_h5ad(tmp_path / "x.h5ad")
    out = load_data(tmp_path / "x.h5ad")
    assert out.shape == small.shape
    assert "counts" in out.layers
    np.testing.assert_array_equal(out.layers["counts"].toarray(), small.X.toarray())


def _write_10x_mtx(folder, adata, v3=True):
    folder.mkdir()
    suffix = ".gz" if v3 else ""
    opener = gzip.open if v3 else open
    with opener(folder / f"matrix.mtx{suffix}", "wb") as fh:
        spio.mmwrite(fh, sparse.csr_matrix(adata.X).T.tocoo())
    genes = pd.DataFrame({"id": [f"ENSG{i:011d}" for i in range(adata.n_vars)], "symbol": adata.var_names})
    if v3:
        genes["type"] = "Gene Expression"
    gene_file = "features.tsv" if v3 else "genes.tsv"
    with opener(folder / f"{gene_file}{suffix}", "wt") as fh:
        genes.to_csv(fh, sep="\t", header=False, index=False)
    with opener(folder / f"barcodes.tsv{suffix}", "wt") as fh:
        fh.write("\n".join(adata.obs_names) + "\n")


@pytest.mark.parametrize("v3", [True, False])
def test_10x_mtx_folder(tmp_path, sim, v3):
    small = _small(sim)
    _write_10x_mtx(tmp_path / "filtered", small, v3=v3)
    out = load_data(tmp_path / "filtered")
    assert out.shape == small.shape
    assert list(out.var_names[:3]) == list(small.var_names[:3])
    np.testing.assert_allclose(out.X.toarray(), small.X.toarray())


@pytest.mark.parametrize("genes_as_rows", [True, False])
def test_count_table(tmp_path, sim, genes_as_rows):
    small = _small(sim, 50)[:, :300]
    df = pd.DataFrame(small.X.toarray(), index=small.obs_names, columns=small.var_names)
    if genes_as_rows:
        df = df.T
    path = tmp_path / "counts.csv.gz"
    df.to_csv(path)
    out = load_data(path)  # orientation guessed: 300 genes > 50 cells
    assert out.shape == (50, 300)
    assert out.obs_names[0] == small.obs_names[0]
    out2 = load_data(path, genes_as_rows=genes_as_rows)
    np.testing.assert_allclose(out2.X.toarray(), small.X.toarray())


def test_metadata_join(tmp_path, sim):
    small = _small(sim)
    small.obs = pd.DataFrame(index=small.obs_names)
    small.write_h5ad(tmp_path / "x.h5ad")
    meta = sim.obs.loc[small.obs_names[:150], ["sample", "condition"]]
    meta.to_csv(tmp_path / "meta.csv")
    out = load_data(tmp_path / "x.h5ad", metadata=tmp_path / "meta.csv")
    assert out.obs["condition"].notna().sum() == 150
    bad = meta.copy()
    bad.index = "x" + bad.index
    with pytest.raises(DataFormatError, match="match"):
        load_data(tmp_path / "x.h5ad", metadata=bad)


def test_counts_found_in_layer_or_raw(sim):
    small = _small(sim)
    counts = small.X.copy()
    # Normalized X, counts in a layer
    a = small.copy()
    sc.pp.normalize_total(a)
    sc.pp.log1p(a)
    a.layers["counts"] = counts.copy()
    out = prepare_counts(a)
    assert out.uns["schubfinder"]["counts_source"] == "layers['counts']"
    np.testing.assert_allclose(out.X.toarray(), counts.toarray())
    # Normalized X, counts in .raw
    b = small.copy()
    b.raw = b.copy()
    sc.pp.normalize_total(b)
    sc.pp.log1p(b)
    out = prepare_counts(b)
    assert out.uns["schubfinder"]["counts_source"] == ".raw"


def test_normalized_only_data_is_rejected(sim):
    a = _small(sim)
    sc.pp.normalize_total(a)
    sc.pp.log1p(a)
    with pytest.raises(DataFormatError, match="raw counts"):
        prepare_counts(a)


def test_rds_gives_conversion_help(tmp_path):
    p = tmp_path / "obj.rds"
    p.write_bytes(b"\x00")
    with pytest.raises(DataFormatError, match="h5ad"):
        load_data(p)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        load_data("does/not/exist.h5ad")


def test_duplicate_gene_names_made_unique(sim):
    a = _small(sim)
    names = list(a.var_names)
    names[60] = names[61]
    a.var_names = names
    out = prepare_counts(a)
    assert out.var_names.is_unique


def test_guess_species():
    assert guess_species(simulate(species="human").var_names) == "human"
    assert guess_species(simulate(species="mouse").var_names) == "mouse"
    assert guess_species([f"ENSG{i:011d}" for i in range(100)]) == "unknown"


def test_ensembl_ids_become_gene_names():
    from schubfinder.io import use_gene_symbols

    a = ad.AnnData(sparse.csr_matrix(np.ones((3, 4), dtype=np.float32)))
    a.var_names = ["ENSG00000163220", "ENSG00000143546.4", "ENSG99999999999", "ENSG00000124102"]
    out = use_gene_symbols(a.copy())
    assert list(out.var_names) == ["S100A9", "S100A8", "ENSG99999999999", "PI3"]
    assert out.var["gene_ids"].iloc[1] == "ENSG00000143546"
    # a name column in the file (as in CELLxGENE) wins
    b = a.copy()
    b.var["feature_name"] = ["A", "B", "C", "D"]
    assert list(use_gene_symbols(b).var_names) == ["A", "B", "C", "D"]
    # gene names are left alone
    c = ad.AnnData(np.ones((2, 2), dtype=np.float32))
    c.var_names = ["CD3E", "MS4A1"]
    assert list(use_gene_symbols(c).var_names) == ["CD3E", "MS4A1"]


def test_unfiltered_matrix_loses_empty_droplets():
    from schubfinder.io import drop_empty_droplets

    rng = np.random.default_rng(0)
    cells = sparse.random(300, 1000, density=0.4, format="csr", random_state=0, dtype=np.float32)
    empty = sparse.random(30_000, 1000, density=0.001, format="csr", random_state=1, dtype=np.float32)
    a = ad.AnnData(sparse.vstack([cells, empty]).tocsr())
    out = drop_empty_droplets(a)
    assert out.n_obs == 300
    # a normal, filtered matrix is left alone
    assert drop_empty_droplets(a[:5000].copy()).n_obs == 5000


def test_bulk_rnaseq_is_refused_with_clear_message():
    import anndata as ad
    import numpy as np
    import pytest

    from schubfinder.io import DataFormatError, check_single_cell

    rng = np.random.default_rng(0)
    bulk = ad.AnnData(rng.poisson(100, (12, 20000)).astype(np.float32))  # 12 samples, ~2M reads each
    with pytest.raises(DataFormatError, match="bulk RNA-seq"):
        check_single_cell(bulk)
    flipped = ad.AnnData(rng.poisson(100, (20000, 12)).astype(np.float32))  # genes read as cells
    with pytest.raises(DataFormatError, match="wrong way"):
        check_single_cell(flipped)
    cells = ad.AnnData(rng.poisson(0.5, (300, 2000)).astype(np.float32))
    check_single_cell(cells)
