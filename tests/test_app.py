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


def test_app_page_with_example_data():
    """Drive the real page: load the example data, run, and see the results tabs."""
    pytest.importorskip("streamlit")
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    import schubfinder.app as app_module

    at = AppTest.from_file(str(Path(app_module.__file__)), default_timeout=600)
    at.run()
    assert not at.exception
    at.radio[0].set_value("Try example data").run()
    next(b for b in at.button if b.label == "Load example data").click().run()
    assert any("Loaded" in s.value for s in at.success)
    # Condition, sample and cell-type columns are guessed from their names
    assert at.selectbox[0].value == "condition" and at.selectbox[1].value == "sample"
    next(b for b in at.button if b.label == "Run analysis").click().run()
    assert not at.exception, at.exception
    assert [t.label for t in at.tabs] == ["Quality control", "Cell types", "Biomarkers", "Hub genes", "Pathways"]
