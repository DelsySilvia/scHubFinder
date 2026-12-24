import gzip
import shutil

import pandas as pd
import pytest
from scipy import io as spio
from scipy import sparse

from schubfinder import geo

from _sim import simulate

SOFT_SERIES = """^SERIES = GSE999999
!Series_title = A made-up study
!Series_summary = Blood cells from patients and healthy people.
"""


def _soft_samples(titles, characteristics, files):
    out = []
    for i, (title, chars, fl) in enumerate(zip(titles, characteristics, files)):
        out.append(f"^SAMPLE = GSM{900 + i}")
        out.append(f"!Sample_title = {title}")
        out.append("!Sample_source_name_ch1 = PBMC")
        out.append("!Sample_organism_ch1 = Homo sapiens")
        out.append("!Sample_library_strategy = RNA-Seq")
        for c in chars:
            out.append(f"!Sample_characteristics_ch1 = {c}")
        for j, f in enumerate(fl, 1):
            out.append(f"!Sample_supplementary_file_{j} = {f}")
    return "\n".join(out) + "\n"


def test_parse_soft_and_table():
    text = _soft_samples(["healthy1", "patient1"], [["tissue: blood", "disease state: control"],
                                                     ["tissue: blood", "disease state: lupus"]],
                         [["ftp://ftp.ncbi.nlm.nih.gov/x/GSM900_matrix.mtx.gz"], []])
    _, samples = geo.parse_soft(text)
    table = geo._sample_table(samples)
    assert list(table.index) == ["GSM900", "GSM901"]
    assert table.loc["GSM901", "ch:disease state"] == "lupus"
    assert table.loc["GSM900", "files"] == ["https://ftp.ncbi.nlm.nih.gov/x/GSM900_matrix.mtx.gz"]


def test_bad_accession():
    with pytest.raises(geo.GEOError):
        geo.fetch_series("PRJNA12")


def test_title_group():
    assert geo.title_group("healthy2") == "healthy"
    assert geo.title_group("Preeclampsia 1") == "preeclampsia"
    assert geo.title_group("WT_rep3") == "wt"
    assert geo.title_group("Control, donor 4") == "control"


def _table(titles, chars):
    _, s = geo.parse_soft(_soft_samples(titles, chars, [[]] * len(titles)))
    return geo._sample_table(s)


def test_suggest_groups_from_characteristic():
    t = _table([f"S{i}" for i in range(6)],
               [["tissue: blood", f"disease state: {d}", f"sex: {s}"]
                for d, s in zip(["T1D", "control", "T1D", "control", "T1D", "control"], "MFMFFM")])
    g = geo.suggest_groups(t)
    assert g.source == 'characteristic "disease state"'
    assert g.reference == "control"
    assert g.confidence == "high"
    assert g.groups.tolist() == ["T1D", "control"] * 3


def test_suggest_groups_from_titles():
    t = _table(["healthy1", "patient1", "healthy2", "patient2"], [["tissue: monocytes"]] * 4)
    g = geo.suggest_groups(t)
    assert g.source == "sample titles"
    assert g.reference == "healthy"
    assert g.confidence in ("medium", "high")
    assert set(g.groups) == {"healthy", "patient"}


def test_suggest_groups_nothing_and_pools():
    t = _table(["Pool A", "Pool B"], [["tissue: blood"]] * 2)
    g = geo.suggest_groups(t)
    assert g.confidence == "low"
    assert "pool" in g.reason.lower()


def test_classify_files():
    links = ["https://x/GSM1_barcodes.tsv.gz", "https://x/GSM1_genes.tsv.gz", "https://x/GSM1_matrix.mtx.gz"]
    assert geo.describe_sample_files(links) == "10x matrix folder"
    assert geo.describe_sample_files(["https://x/GSM1_filtered.h5"]) == "10x .h5 file"
    assert geo.describe_sample_files(["https://x/GSM1_counts.csv.gz"]) == "count table"
    assert geo.describe_sample_files(["https://x/GSM1_RAW.tar"]) == "no readable count file"


def _write_10x(adata, folder, prefix):
    folder.mkdir(parents=True, exist_ok=True)
    spio.mmwrite(folder / f"{prefix}_matrix.mtx", sparse.csr_matrix(adata.X).T.tocoo())
    with open(folder / f"{prefix}_matrix.mtx", "rb") as fin, gzip.open(folder / f"{prefix}_matrix.mtx.gz", "wb") as fo:
        shutil.copyfileobj(fin, fo)
    (folder / f"{prefix}_matrix.mtx").unlink()
    with gzip.open(folder / f"{prefix}_barcodes.tsv.gz", "wt") as fh:
        fh.write("\n".join(adata.obs_names) + "\n")
    with gzip.open(folder / f"{prefix}_features.tsv.gz", "wt") as fh:
        fh.write("".join(f"ENSG{i:05d}\t{g}\tGene Expression\n" for i, g in enumerate(adata.var_names)))


def test_load_samples_offline(tmp_path, monkeypatch):
    sim = simulate()
    remote = tmp_path / "remote"
    samples = list(sim.obs["sample"].cat.categories)
    titles, chars, files = [], [], []
    for i, s in enumerate(samples):
        gsm = f"GSM{900 + i}"
        part = sim[sim.obs["sample"] == s].copy()
        part.obs_names = [n.split("_")[-1] for n in part.obs_names]  # e.g. "cell12", like a real barcode
        _write_10x(part, remote, gsm)
        titles.append(s)
        chars.append([f"disease: {part.obs['condition'].iloc[0]}", "lung section/portion: lower lobe"])
        files.append([f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm}_{k}"
                      for k in ("barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz")])

    sample_text = _soft_samples(titles, chars, files)
    calls = []

    class FakeResponse:
        def __init__(self, text=None, path=None):
            self.text, self.path = text, path

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            with open(self.path, "rb") as fh:
                while chunk := fh.read(size):
                    yield chunk

    def fake_get(url, params=None, stream=False, timeout=0):
        calls.append(url)
        if params:
            return FakeResponse(text=SOFT_SERIES if params["targ"] == "self" else sample_text)
        return FakeResponse(path=remote / url.rsplit("/", 1)[-1])

    monkeypatch.setattr(geo, "_get", fake_get)
    series = geo.fetch_series("gse999999")
    assert series.accession == "GSE999999" and series.title == "A made-up study"
    assert len(series.samples) == 6

    suggestion = geo.suggest_groups(series.samples)
    assert suggestion.reference == "control" and suggestion.confidence == "high"

    chosen = ["GSM900", "GSM901", "GSM903", "GSM904"]
    adata = geo.load_samples(series, chosen, suggestion.groups, cache_dir=tmp_path / "cache")
    assert adata.n_obs == 4 * 250 and adata.n_vars == sim.n_vars
    assert set(adata.obs["geo_sample"]) == set(chosen)
    assert adata.obs.groupby("geo_sample", observed=True)["condition"].first().to_dict() == {
        "GSM900": "control", "GSM901": "control", "GSM903": "disease", "GSM904": "disease"}
    assert "counts" in adata.layers
    assert adata.obs_names[0].startswith("GSM900_")
    assert "lung section_portion" in adata.obs  # "/" can't be stored in .h5ad files
    adata.write_h5ad(tmp_path / "combined.h5ad")

    # A second load uses the cache: no new downloads.
    n = len(calls)
    geo.load_samples(series, chosen[:1], cache_dir=tmp_path / "cache")
    assert len(calls) == n


@pytest.mark.network
@pytest.mark.parametrize("acc,source,reference", [
    ("GSE239501", 'characteristic "disease state"', "control"),
    ("GSE266383", "sample titles", "control"),
    ("GSE256291", "sample titles", "healthy"),
])
def test_real_geo_grouping(acc, source, reference):
    try:
        series = geo.fetch_series(acc)
    except geo.GEOError as err:
        pytest.skip(f"GEO not reachable: {err}")
    g = geo.suggest_groups(series.samples)
    assert g.source == source
    assert str(g.reference).lower() == reference
    assert all(geo.describe_sample_files(f) == "10x matrix folder" for f in series.samples["files"])


@pytest.mark.network
def test_real_geo_download_one_sample(tmp_path):
    try:
        series = geo.fetch_series("GSE266383")
    except geo.GEOError as err:
        pytest.skip(f"GEO not reachable: {err}")
    gsm = series.samples.index[0]
    adata = geo.load_samples(series, [gsm], cache_dir=tmp_path)
    assert adata.n_obs > 100 and adata.n_vars > 10000
    assert "counts" in adata.layers


def test_geo_editor_table():
    from schubfinder.app import geo_editor_table

    t = _table(["healthy1", "patient1", "pool"], [["disease: control"], ["disease: SLE"], ["disease: SLE"]])
    t["files"] = [["https://x/a_barcodes.tsv.gz", "https://x/a_features.tsv.gz", "https://x/a_matrix.mtx.gz"],
                  ["https://x/b.h5"], []]
    g = geo.suggest_groups(t)
    table = geo_editor_table(t, g.groups)
    assert table["include"].tolist() == [True, True, False]
    assert table["group"].tolist() == ["control", "SLE", "SLE"]
    assert table.loc["GSM901", "description"] == "disease: SLE"
    assert table["counts file"].tolist() == ["10x matrix folder", "10x .h5 file", "no readable count file"]


def test_shared_gene_file_and_control_names():
    files = pd.Series({"GSM1": ["https://x/samples/GSM1_barcodes.tsv.gz", "https://x/samples/GSM1_matrix.mtx.gz"],
                       "GSM2": ["https://x/samples/GSM2.h5"]})
    out = geo.add_shared_gene_file(files, ["https://x/geo/series/GSE1_RAW.tar", "https://x/geo/series/GSE1_genes.tsv.gz"])
    assert out["GSM1"][-1].endswith("GSE1_genes.tsv.gz") and geo.describe_sample_files(out["GSM1"]) == "10x matrix folder"
    assert out["GSM2"] == ["https://x/samples/GSM2.h5"]
    # "HD" (healthy donor) is read as a control; an experiment ID is not taken for the condition
    t = _table([f"s{i}" for i in range(6)],
               [[f"groups: {g}", f"exp id: {e}"] for g, e in zip(["SLE", "HD"] * 3, "aabbcc")])
    g = geo.suggest_groups(t)
    assert g.source == 'characteristic "groups"' and g.reference == "HD"


def test_read_old_style_10x_gene_list(tmp_path, monkeypatch):
    """Older studies post a 2-column genes.tsv (id, name); it must still be read."""
    sim = simulate()[:100].copy()
    sim.obs_names = [f"cell{i}" for i in range(sim.n_obs)]
    remote = tmp_path / "remote"
    _write_10x(sim, remote, "GSM1")
    with gzip.open(remote / "GSM1_genes.tsv.gz", "wt") as fh:
        fh.write("".join(f"ENSG{i:05d}\t{g}\n" for i, g in enumerate(sim.var_names)))
    (remote / "GSM1_features.tsv.gz").unlink()

    def fake_download(link, folder, max_bytes=0):
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / link.rsplit("/", 1)[-1]
        shutil.copyfile(remote / dest.name, dest)
        return dest

    monkeypatch.setattr(geo, "download", fake_download)
    links = [f"https://x/samples/GSM1_{k}" for k in ("barcodes.tsv.gz", "genes.tsv.gz", "matrix.mtx.gz")]
    a = geo.read_sample("GSM1", links, tmp_path / "cache")
    assert a.shape == sim.shape and list(a.var_names) == list(sim.var_names)
