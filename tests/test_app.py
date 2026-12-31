import io
import zipfile

import pandas as pd
import pytest

from schubfinder.app import candidate_columns, guess_column, run_pipeline, save_upload, zip_folder
from schubfinder.datasets import DISEASE_GENES, simulate_case_control


def test_save_upload_plain_and_zip(tmp_path):
    p = save_upload("counts.csv", b"a,b\n1,2\n", tmp_path)
    assert p.read_text().startswith("a,b")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name in ("matrix.mtx.gz", "barcodes.tsv.gz", "features.tsv.gz"):
            zf.writestr(f"filtered_feature_bc_matrix/{name}", b"x")
    folder = save_upload("tenx.zip", buf.getvalue(), tmp_path)
    assert folder.name == "filtered_feature_bc_matrix" and (folder / "matrix.mtx.gz").exists()


def test_save_upload_rejects_unsafe_zip(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../evil.txt", b"x")
    with pytest.raises(ValueError, match="Unsafe"):
        save_upload("bad.zip", buf.getvalue(), tmp_path / "in")


def test_column_helpers():
    obs = pd.DataFrame({"donor_id": ["a", "b"] * 5, "Disease_status": ["x"] * 5 + ["y"] * 5,
                        "n_counts": [1.5] * 10, "constant": ["k"] * 10})
    cols = candidate_columns(obs)
    assert cols == ["donor_id", "Disease_status"]
    assert guess_column(cols, ("condition", "disease")) == "Disease_status"
    assert guess_column(cols, ("sample", "donor")) == "donor_id"
    assert guess_column(cols, ("celltype",)) is None


def test_run_pipeline_example(tmp_path):
    adata = simulate_case_control(seed=4)
    steps = []
    run_pipeline(adata, tmp_path, dict(condition_key="condition", sample_key="sample", cell_type_key="true_cell_type",
                                       doublets=False, n_hvg=500, n_bootstrap=5, metacell_size=10,
                                       network=False, enrichment=False), lambda s, t: steps.append(s))
    assert steps == [1, 2, 3, 4]
    top = pd.read_csv(tmp_path / "biomarkers.csv")
    assert top["gene"].isin(DISEASE_GENES).mean() > 0.9
    assert (tmp_path / "report.html").exists()
    names = zipfile.ZipFile(io.BytesIO(zip_folder(tmp_path))).namelist()
    assert "report.html" in names and "biomarkers.csv" in names


def test_app_page_with_example_data(tmp_path, monkeypatch):
    """Drive the real page: load the example data, run, and see the results tabs."""
    pytest.importorskip("streamlit")
    monkeypatch.chdir(tmp_path)  # results go next to where the app was started
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    import schubfinder.app as app_module

    at = AppTest.from_file(str(Path(app_module.__file__)), default_timeout=600)
    at.run()
    assert not at.exception
    at.radio[0].set_value("Try example data").run()
    at.radio(key="example_kind").set_value("Simulated quick test").run()
    next(b for b in at.button if b.label == "Load example data").click().run()
    assert any("Loaded" in s.value for s in at.success)
    # Condition, sample and cell-type columns are guessed from their names
    assert at.selectbox[0].value == "condition" and at.selectbox[1].value == "sample"
    next(b for b in at.button if b.label == "Run analysis").click().run()
    assert not at.exception, at.exception
    labels = [t.label for t in at.tabs]
    for tab in ("Downloads", "Quality control", "Cell types", "Biomarkers", "Gene explorer", "Hub genes", "Pathways"):
        assert tab in labels
    assert (tmp_path / "results" / "report.html").exists()
    assert any(m.label == "Cells analysed" for m in at.metric)
    assert any("made-up names" in i.value for i in at.info)
    # Every chart type can be chosen without an error
    for kind in ("Top genes", "Fold-change heatmap", "Volcano plot"):
        next(c for c in at.button_group if (c.key or "").startswith("bk")).set_value(kind).run()
        assert not at.exception, (kind, at.exception)
    for kind in ("Box plot", "On the UMAP", "Dot plot"):
        next(c for c in at.button_group if (c.key or "").startswith("gk")).set_value(kind).run()
        assert not at.exception, (kind, at.exception)
    next(s for s in at.selectbox if (s.key or "").startswith("ums")).set_value("condition").run()
    assert not at.exception, at.exception
    # Appearance and chart style controls are in the sidebar
    assert [r.options for r in at.sidebar.radio][0] == ["Follow my device", "Light", "Dark"]
    at.sidebar.selectbox(key="palette").set_value("Soft").run()
    assert not at.exception


def test_app_cell_types_only(tmp_path, monkeypatch):
    """'Cell types only' stops after clustering: no biomarker files are written."""
    pytest.importorskip("streamlit")
    monkeypatch.chdir(tmp_path)
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    import schubfinder.app as app_module

    at = AppTest.from_file(str(Path(app_module.__file__)), default_timeout=600)
    at.run()
    at.radio[0].set_value("Try example data").run()
    at.radio(key="example_kind").set_value("Simulated quick test").run()
    next(b for b in at.button if b.label == "Load example data").click().run()
    at.radio(key="mode").set_value("Cell types only (quality control, clusters and cell types)").run()
    next(b for b in at.button if b.label == "Run analysis").click().run()
    assert not at.exception, at.exception
    assert (tmp_path / "results" / "clustered.h5ad").exists()
    assert not (tmp_path / "results" / "biomarkers.csv").exists()


def test_hosting_settings_and_model_names():
    from schubfinder.app import hosting_settings, valid_model_name

    assert hosting_settings({}) == {"hosted": False, "max_cells": 0}
    assert hosting_settings({"SCHUBFINDER_HOSTED": "1"}) == {"hosted": True, "max_cells": 40000}
    assert hosting_settings({"SCHUBFINDER_HOSTED": "true", "SCHUBFINDER_MAX_CELLS": "1000"})["max_cells"] == 1000
    assert valid_model_name("Immune_All_Low.pkl")
    assert not valid_model_name("/tmp/x/model.pkl")
    assert not valid_model_name("../model.pkl")


def test_app_hosted_mode(monkeypatch):
    """On a public server, visitors cannot read the server's files or pick where results go,
    and data sets over the cell limit are refused."""
    pytest.importorskip("streamlit")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    import schubfinder.app as app_module

    monkeypatch.setenv("SCHUBFINDER_HOSTED", "1")
    monkeypatch.setenv("SCHUBFINDER_MAX_CELLS", "1000")
    at = AppTest.from_file(str(Path(app_module.__file__)), default_timeout=120)
    at.run()
    assert not at.exception
    assert "A file or folder on this computer" not in at.radio[0].options
    assert any("shared public server" in i.value for i in at.info)
    at.radio[0].set_value("Try example data").run()
    at.radio(key="example_kind").set_value("Simulated quick test").run()
    next(b for b in at.button if b.label == "Load example data").click().run()
    assert any("more than the 1,000" in e.value for e in at.error)
    assert not any(b.label == "Run analysis" for b in at.button)
    next(b for b in at.button if b.label == "Analyse a random subset of 1,000 cells").click().run()
    assert any("Loaded 1,000 cells" in s.value for s in at.success)
    assert any(b.label == "Run analysis" for b in at.button)

    monkeypatch.setenv("SCHUBFINDER_MAX_CELLS", "100000")
    at = AppTest.from_file(str(Path(app_module.__file__)), default_timeout=120)
    at.run()
    at.radio[0].set_value("Try example data").run()
    at.radio(key="example_kind").set_value("Simulated quick test").run()
    next(b for b in at.button if b.label == "Load example data").click().run()
    assert not any(t.label == "Save results in this folder" for t in at.text_input)
    assert any(b.label == "Run analysis" for b in at.button)


def test_downsample_keeps_every_sample(sim):
    from schubfinder.app import downsample

    small = downsample(sim, 300)
    assert small.n_obs <= 300 and small.n_obs >= 290
    counts = small.obs["sample"].value_counts()
    assert len(counts) == sim.obs["sample"].nunique() and counts.min() >= 45
    assert downsample(sim, 10_000) is sim


def test_requirements_match_pyproject():
    """requirements.txt (used by Streamlit Community Cloud) lists the same packages as pyproject.toml."""
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    expected = set(project["dependencies"]) | set(project["optional-dependencies"]["app"])
    listed = {line.strip() for line in (root / "requirements.txt").read_text().splitlines()
              if line.strip() and not line.startswith("#")}
    assert listed == expected


def test_working_folders(tmp_path):
    from schubfinder.app import working_folders

    work, results = working_folders(False, tmp_path)
    assert work == tmp_path / "schubfinder_work" and results == tmp_path / "results"
    work, results = working_folders(True, tmp_path)
    assert tmp_path not in work.parents and results == work / "results"


def test_theme_settings_match_config():
    """The colours ``schubfinder app`` passes to Streamlit are the ones in .streamlit/config.toml
    (read by Streamlit Community Cloud)."""
    tomllib = pytest.importorskip("tomllib")
    from pathlib import Path

    from schubfinder.app import APPEARANCES, THEME_OPTIONS, theme_script

    config = tomllib.loads((Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml").read_text())

    def flat(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from flat(v, f"{prefix}{k}.")
            else:
                yield f"{prefix}{k}", str(v).lower() if isinstance(v, bool) else str(v)

    assert {k: v for k, v in flat(config) if k.startswith("theme.")} == THEME_OPTIONS
    for choice in APPEARANCES:
        assert APPEARANCES[choice] in theme_script(choice) and "localStorage" in theme_script(choice)


def test_run_pipeline_options(tmp_path):
    """Advanced options: chosen cell types only, steps switched off, a seed."""
    adata = simulate_case_control(seed=5)
    run_pipeline(adata, tmp_path, dict(condition_key="condition", sample_key="sample", cell_type_key="true_cell_type",
                                       doublets=False, n_hvg=500, panel=False, modules=False, network=False,
                                       enrichment=False, cell_types=["type_1"], seed=3, n_pcs=20, n_neighbors=10,
                                       max_pct_mt=50.0, normalization="log1p"))
    top = pd.read_csv(tmp_path / "biomarkers.csv")
    assert set(top["cell_type"].astype(str)) == {"type_1"}
    assert not (tmp_path / "panel_performance.csv").exists() and not (tmp_path / "modules.csv").exists()


def test_made_up_genes(tmp_path):
    from schubfinder.app import made_up_genes

    assert not made_up_genes(tmp_path)
    pd.DataFrame({"gene": ["GENE1", "MT-GENE2", "GENE40"]}).to_csv(tmp_path / "de_results.csv", index=False)
    assert made_up_genes(tmp_path)
    pd.DataFrame({"gene": ["S100A9", "CD3E", "GENE40"]}).to_csv(tmp_path / "de_results.csv", index=False)
    assert not made_up_genes(tmp_path)


def test_real_example_data():
    """The shipped GEO example (GSE96583): 8 patients, each with a control and an
    interferon-beta sample, and real gene symbols."""
    from schubfinder.datasets import load_example

    adata = load_example()
    assert adata.n_obs == 3600 and adata.n_vars > 5000
    assert adata.obs.groupby("condition", observed=True)["patient"].nunique().to_dict() == {
        "control": 8, "interferon_beta": 8}
    assert adata.obs["sample"].nunique() == 16
    assert {"ISG15", "IFIT3", "CD14", "MS4A1"} <= set(adata.var_names)
    assert float(adata.X[:100].sum()) == int(adata.X[:100].sum())  # raw counts


def test_real_example_finds_interferon_genes(tmp_path):
    """Monocytes of the GEO example: the top biomarkers are interferon-stimulated genes."""
    from schubfinder.datasets import load_example
    from schubfinder.io import prepare_counts

    run_pipeline(prepare_counts(load_example()), tmp_path,
                 dict(condition_key="condition", sample_key="sample", cell_type_key="cell_type",
                      covariates=["patient"], cell_types=["CD14+ Monocytes"], panel=False, modules=False,
                      network=False, enrichment=False))
    top = pd.read_csv(tmp_path / "biomarkers.csv")
    interferon = {"ISG15", "IFIT1", "IFIT2", "IFIT3", "IFI6", "MX1", "RSAD2", "CXCL10", "CXCL11", "ISG20",
                  "TNFSF10", "CCL8", "LY6E", "IFITM3", "OAS1", "IFI44L"}
    assert top["gene"].head(10).isin(interferon).sum() >= 6


def test_app_real_example_settings(tmp_path, monkeypatch):
    """Loading the GEO example fills in the design: condition, sample, the authors' cell
    types, the patient as covariate (paired design) and three cell types for a quick run."""
    pytest.importorskip("streamlit")
    monkeypatch.chdir(tmp_path)
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    import schubfinder.app as app_module

    at = AppTest.from_file(str(Path(app_module.__file__)), default_timeout=120)
    at.run()
    at.radio[0].set_value("Try example data").run()
    assert at.radio(key="example_kind").value.startswith("Real study from GEO")
    next(b for b in at.button if b.label == "Load example data").click().run()
    assert not at.exception, at.exception
    assert any("Loaded 3,600 cells" in s.value for s in at.success)
    assert at.selectbox[0].value == "condition" and at.selectbox[1].value == "sample"
    assert at.selectbox[2].value == "Use column: cell_type"
    multis = {m.label: m.value for m in at.multiselect}
    assert multis["Adjust for these sample-level columns"] == ["patient"]
    assert set(multis["Only test these cell types (leave empty for all)"]) == {"B cells", "CD14+ Monocytes", "CD4 T cells"}
