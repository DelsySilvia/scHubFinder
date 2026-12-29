"""scHubFinder point-and-click web app (Streamlit).

Start it with ``schubfinder app`` (or ``streamlit run`` on this file). Run locally, data stay
on the user's own computer, except the gene lists sent to STRING and Enrichr when those
steps are switched on, and GEO downloads when a GEO accession is used.
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

APP_TITLE = "scHubFinder"
_UPLOAD_SUFFIXES = ["h5ad", "h5", "loom", "csv", "tsv", "txt", "gz", "zip"]


# ---------------------------------------------------------------- pure helpers (tested)

def save_upload(name: str, data: bytes, folder: Path) -> Path:
    """Write an uploaded file to ``folder``. A .zip (e.g. a 10x folder) is extracted and the
    folder holding ``matrix.mtx`` (or the single data file inside) is returned."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / Path(name).name
    path.write_bytes(data)
    if path.suffix.lower() != ".zip":
        return path
    target = folder / path.stem
    with zipfile.ZipFile(path) as zf:
        for member in zf.namelist():
            dest = (target / member).resolve()
            if not str(dest).startswith(str(target.resolve())):
                raise ValueError("Unsafe path in zip file.")
        zf.extractall(target)
    mtx = sorted(target.rglob("matrix.mtx*"))
    if mtx:
        return mtx[0].parent
    files = [p for p in target.rglob("*") if p.is_file()]
    if len(files) == 1:
        return files[0]
    raise ValueError("The zip file should contain a 10x folder (matrix.mtx, barcodes, features) or one data file.")


def candidate_columns(obs: pd.DataFrame, max_levels: int = 200) -> list[str]:
    """Columns that could be a condition, sample or cell-type label (few distinct text values)."""
    out = []
    for col in obs.columns:
        n = obs[col].nunique(dropna=True)
        if 1 < n <= max_levels and not pd.api.types.is_float_dtype(obs[col]):
            out.append(col)
    return out


def guess_column(columns: list[str], keywords: tuple[str, ...]) -> str | None:
    for kw in keywords:
        for col in columns:
            if kw in col.lower():
                return col
    return None


def working_folders(hosted: bool, start: Path | None = None) -> tuple[Path, Path]:
    """Where the app keeps its working files and, by default, the results.

    On someone's own computer both go next to where the app was started (the folder the
    Command Prompt or terminal was in): ``schubfinder_work`` for uploaded copies and GEO
    downloads (reused next time), and ``results``. This keeps large files off the system
    drive's temporary folder and easy to find. On a public server each visitor gets a
    private temporary folder instead.
    """
    if hosted:
        work = Path(tempfile.mkdtemp(prefix="schubfinder_"))
        return work, work / "results"
    start = Path.cwd() if start is None else Path(start)
    return start / "schubfinder_work", start / "results"


def hosting_settings(env: dict | None = None) -> dict:
    """Settings for running the app as a public web server.

    Set ``SCHUBFINDER_HOSTED=1`` on a server that strangers use: the option to read files
    from the server's own disk and the choice of output folder are then hidden, and data
    sets larger than ``SCHUBFINDER_MAX_CELLS`` cells (default 40,000 when hosted) are refused
    so one visitor cannot exhaust the server's memory.
    """
    env = os.environ if env is None else env
    hosted = env.get("SCHUBFINDER_HOSTED", "").strip().lower() in ("1", "true", "yes")
    default_max = "40000" if hosted else "0"
    try:
        max_cells = int(env.get("SCHUBFINDER_MAX_CELLS", default_max))
    except ValueError:
        max_cells = int(default_max)
    return {"hosted": hosted, "max_cells": max_cells}


def downsample(adata, n_cells: int, sample_key: str | None = None, seed: int = 0):
    """Keep ``n_cells`` cells at random, the same share from every sample (``sample_key``,
    or ``geo_sample``/``sample`` when present), so each sample stays in the analysis."""
    import numpy as np

    if adata.n_obs <= n_cells:
        return adata
    rng = np.random.default_rng(seed)
    key = sample_key or next((k for k in ("geo_sample", "sample") if k in adata.obs), None)
    frac = n_cells / adata.n_obs
    if key is None:
        keep = rng.choice(adata.n_obs, n_cells, replace=False)
    else:
        keep = []
        for _, idx in adata.obs.groupby(key, observed=True).indices.items():
            keep.extend(rng.choice(idx, max(1, int(round(len(idx) * frac))), replace=False))
        keep = np.array(keep)
        if len(keep) > n_cells:
            keep = rng.choice(keep, n_cells, replace=False)
    return adata[np.sort(keep)].copy()


def valid_model_name(name: str) -> bool:
    """A CellTypist model is chosen by its published name only, never by a path: a model file
    is a Python pickle, which can run code, so the app must not load one from anywhere else."""
    import re

    return bool(re.fullmatch(r"[A-Za-z0-9_]+\.pkl", name.strip()))


def geo_editor_table(samples: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """The table shown for a GEO series: one row per sample, a tick box to include it, its
    suggested group (editable), title, characteristics and how its counts would be read."""
    from schubfinder.geo import describe_sample_files

    chars = [c for c in samples.columns if c.startswith("ch:")]
    table = pd.DataFrame(index=samples.index)
    readable = samples["files"].map(describe_sample_files)
    table["include"] = ~readable.isin(["no readable count file", "several tables (unclear)"])
    table["group"] = groups.reindex(samples.index).astype("string").fillna("")
    table["title"] = samples["title"]
    table["description"] = samples[chars].apply(
        lambda r: "; ".join(f"{c[3:]}: {v}" for c, v in r.items() if pd.notna(v)), axis=1) if chars else ""
    table["counts file"] = readable
    table.index.name = "sample"
    return table


def zip_folder(folder: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(folder.glob("*")):
            if p.is_file():
                zf.write(p, p.name)
    return buf.getvalue()


def run_pipeline(adata, out_dir: Path, settings: dict, progress=None):
    """Run every step with the app's settings. ``progress(step, text)`` reports progress."""
    from schubfinder.normalize import NormalizeParams
    from schubfinder.pipeline import cluster_and_annotate, find_biomarkers, interpret, preprocess
    from schubfinder.qc import QCParams

    say = progress or (lambda step, text: None)
    s = settings
    say(1, "Quality control and normalization")
    pre = preprocess(
        adata, out_dir=out_dir, sample_key=s.get("sample_key"), condition_key=s.get("condition_key"),
        qc=QCParams(sample_key=s.get("sample_key"), nmads=s.get("nmads", 5.0), nmads_mt=s.get("nmads_mt", 3.0),
                    max_pct_mt=s.get("max_pct_mt"), remove_doublets=s.get("doublets", True)),
        normalization=NormalizeParams(n_top_genes=s.get("n_hvg", 2000), batch_key=s.get("sample_key")),
    )
    say(2, "Batch correction, clustering and cell types")
    clu = cluster_and_annotate(
        pre.adata, out_dir=out_dir, integration="harmony" if s.get("harmony", True) else "none",
        resolution=s.get("resolution", 1.0), cell_type_key=s.get("cell_type_key"),
        celltypist_model=s.get("celltypist_model") or None, markers=s.get("markers"),
    )
    if not s.get("condition_key"):
        from schubfinder.report import build_report

        build_report(out_dir)
        return clu.adata
    say(3, "Biomarkers, marker panels and co-expression modules")
    find_biomarkers(clu.adata, out_dir=out_dir, reference=s.get("reference"), alpha=s.get("alpha", 0.05),
                    n_top=s.get("n_top", 20), n_bootstrap=s.get("n_bootstrap", 50),
                    metacell_size=s.get("metacell_size", 25), covariates=s.get("covariates") or None)
    say(4, "Protein network hub genes, pathways and report")
    kwargs = dict(network=s.get("network", True), enrichment=s.get("enrichment", True),
                  required_score=s.get("string_score", 700), edge_list=s.get("edge_list"),
                  exclude_technical=s.get("exclude_technical", True))
    if s.get("gene_sets"):
        kwargs["gene_sets"] = s["gene_sets"]
    interpret(out_dir, **kwargs)
    return clu.adata


# ---------------------------------------------------------------- the page

def main() -> None:  # pragma: no cover - exercised through streamlit's AppTest
    import streamlit as st

    from schubfinder import __version__
    from schubfinder.io import DataFormatError, load_data, prepare_counts

    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title("scHubFinder")
    st.caption(f"Biomarkers and hub genes from single-cell RNA-seq, for any disease and tissue · v{__version__}")
    st.caption("Questions or problems: delsysilvia97@gmail.com or pragatheeskumar.m29@gmail.com · "
               "[source code and how to cite](https://github.com/DelsySilvia/scHubFinder)")
    logging.basicConfig(level=logging.INFO)

    hosting = hosting_settings()
    if hosting["hosted"]:
        st.info("This is a shared public server. Data you upload are kept only for your session, on this "
                "server, and deleted when it restarts. Studies up to "
                f"{hosting['max_cells']:,} cells can be analysed here; for larger ones, install scHubFinder "
                "on your own computer. One analysis runs at a time, so you may have to wait.")

    state = st.session_state
    if "workdir" not in state:
        state.workdir, state.default_results = working_folders(hosting["hosted"])

    # Step 1: data
    st.header("1. Your data")
    sources = ["Upload a file", "GEO accession", "A file or folder on this computer", "Try example data"]
    if hosting["hosted"]:
        sources.remove("A file or folder on this computer")
    source = st.radio("Where is the data?", sources, horizontal=True)
    if source == "Upload a file":
        up = st.file_uploader("Counts file (.h5ad, 10x .h5, .loom, .csv/.tsv, or a .zip of a 10x folder)",
                              type=_UPLOAD_SUFFIXES)
        meta_up = st.file_uploader("Optional: cell information table (CSV/TSV, first column = cell barcode)",
                                   type=["csv", "tsv", "txt"])
        if up is not None and st.button("Load data"):
            try:
                path = save_upload(up.name, up.getvalue(), state.workdir / "input")
                meta = None
                if meta_up is not None:
                    meta = save_upload(meta_up.name, meta_up.getvalue(), state.workdir / "input")
                state.adata = load_data(path, metadata=meta)
            except (DataFormatError, ValueError, FileNotFoundError) as err:
                st.error(str(err))
    elif source == "GEO accession":
        _geo_section(st, state)
    elif source == "A file or folder on this computer":
        path = st.text_input("Full path to the file or 10x folder")
        meta = st.text_input("Optional: full path to a cell information table")
        if path and st.button("Load data"):
            try:
                state.adata = load_data(path, metadata=meta or None)
            except (DataFormatError, ValueError, FileNotFoundError) as err:
                st.error(str(err))
    else:
        st.info("A small simulated study: 6 donors (3 control, 3 disease), 3 cell types and 20 planted disease "
                "genes. The protein network and pathway steps are switched off for it because its gene names "
                "are made up.")
        if st.button("Load example data"):
            from schubfinder.datasets import simulate_case_control

            state.adata = prepare_counts(simulate_case_control())
            state.example = True

    adata = state.get("adata")
    if adata is None:
        st.stop()
    st.success(f"Loaded {adata.n_obs:,} cells × {adata.n_vars:,} genes.")
    if hosting["max_cells"] and adata.n_obs > hosting["max_cells"]:
        st.error(f"This data set has {adata.n_obs:,} cells, more than the {hosting['max_cells']:,} this server "
                 "can analyse. Choose fewer samples, run scHubFinder on your own computer, or analyse a random "
                 "subset: the same share of cells is kept from every sample, so sample-level comparisons "
                 "still work, but rare cell types may be missed.")
        if st.button(f"Analyse a random subset of {hosting['max_cells']:,} cells"):
            state.adata = downsample(adata, hosting["max_cells"])
            st.rerun()
        st.stop()

    # Step 2: design
    st.header("2. Study design")
    cols = candidate_columns(adata.obs)
    if not cols:
        st.warning("The data have no cell information columns. Upload a cell information table with at "
                   "least a condition column (e.g. disease/control) and a sample (donor) column.")
    none = "(none)"
    c1, c2, c3 = st.columns(3)
    cond_default = guess_column(cols, ("condition", "disease", "status", "group", "diagnosis", "label"))
    samp_default = guess_column(cols, ("sample", "donor", "patient", "subject", "individual", "replicate"))
    ct_default = guess_column(cols, ("cell_type", "celltype", "cell type", "annotation"))
    condition_key = c1.selectbox("Condition column (disease vs control)", [none] + cols,
                                 index=([none] + cols).index(cond_default) if cond_default else 0)
    sample_key = c2.selectbox("Sample / donor column", [none] + cols,
                              index=([none] + cols).index(samp_default) if samp_default else 0)
    cell_type_choice = c3.selectbox("Cell types", ["Predict them"] + [f"Use column: {c}" for c in cols],
                                    index=(1 + cols.index(ct_default)) if ct_default and not state.get("example") else 0)
    reference = None
    if condition_key != none:
        levels = sorted(adata.obs[condition_key].dropna().astype(str).unique())
        from schubfinder.de import guess_reference

        reference = st.selectbox("Which condition is the control?", levels, index=levels.index(guess_reference(levels)))
        counts = adata.obs.groupby(condition_key, observed=True)[sample_key].nunique() if sample_key != none else None
        if counts is not None:
            st.caption("Samples per condition: " + ", ".join(f"{k}: {v}" for k, v in counts.items()))
            if counts.min() < 3:
                st.warning("Fewer than 3 samples in a group: biomarker results will be exploratory.")
    celltypist_model, markers = None, None
    if cell_type_choice == "Predict them":
        how = st.radio("How should cell types be predicted?",
                       ["Keep clusters (no names)", "CellTypist model for my tissue", "My marker gene list"],
                       horizontal=True)
        if how.startswith("CellTypist"):
            celltypist_model = st.text_input("Model name (see celltypist.org/models)", "Immune_All_Low.pkl")
            if not valid_model_name(celltypist_model):
                st.error("Type a model name from the CellTypist list, such as Immune_All_Low.pkl "
                         "(letters, numbers and underscores, ending in .pkl).")
                st.stop()
        elif how.startswith("My marker"):
            mk = st.file_uploader("Marker genes: JSON {cell type: [genes]} or CSV with columns cell_type, gene",
                                  type=["json", "csv", "tsv"])
            if mk is not None:
                markers = str(save_upload(mk.name, mk.getvalue(), state.workdir / "input"))

    # Step 3: settings
    with st.expander("3. Settings (the defaults suit most studies)"):
        a, b, c = st.columns(3)
        nmads = a.number_input("QC strictness: MADs for counts/genes", 2.0, 10.0, 5.0, 0.5)
        nmads_mt = a.number_input("QC strictness: MADs for mitochondrial %", 1.0, 10.0, 3.0, 0.5)
        doublets = a.checkbox("Remove doublets (Scrublet)", True)
        n_hvg = b.number_input("Highly variable genes", 500, 10000, 2000, 500)
        resolution = b.number_input("Clustering resolution (higher = more clusters)", 0.1, 5.0, 1.0, 0.1)
        harmony = b.checkbox("Correct batch effects between samples (Harmony)", True)
        alpha = c.number_input("False discovery rate", 0.001, 0.25, 0.05, 0.01)
        n_top = c.number_input("Biomarkers to report per cell type", 5, 200, 20, 5)
        n_bootstrap = c.number_input("Bootstrap rounds for the marker panel", 0, 500, 50, 10)
        network = c.checkbox("Protein network hubs (sends gene names to STRING)", not state.get("example"))
        enrichment = c.checkbox("Pathway analysis (downloads gene sets from Enrichr)", not state.get("example"))
        exclude_technical = c.checkbox(
            "Leave out mitochondrial, ribosomal and haemoglobin genes from hubs and pathways", True,
            help="These genes form dense protein complexes, so they top almost every network and "
                 "pathway list for technical reasons (cell stress, ambient RNA).")

    out_dir = state.default_results
    if not hosting["hosted"]:
        out_dir = Path(st.text_input("Save results in this folder", str(out_dir)))

    if st.button("Run analysis", type="primary"):
        settings = dict(
            condition_key=None if condition_key == none else condition_key,
            sample_key=None if sample_key == none else sample_key,
            cell_type_key=cell_type_choice.removeprefix("Use column: ") if cell_type_choice != "Predict them" else None,
            reference=reference, celltypist_model=celltypist_model, markers=markers,
            nmads=nmads, nmads_mt=nmads_mt, doublets=doublets, n_hvg=int(n_hvg), resolution=resolution,
            harmony=harmony, alpha=alpha, n_top=int(n_top), n_bootstrap=int(n_bootstrap),
            network=network, enrichment=enrichment, exclude_technical=exclude_technical,
            metacell_size=10 if state.get("example") else 25,
        )
        lock = _run_lock()
        with st.status("Running…", expanded=True) as status:
            def progress(step, text):
                status.write(f"Step {step} of 4: {text}")
            if not lock.acquire(blocking=False):
                status.write("Another analysis is running on this server; yours will start when it ends.")
                lock.acquire()
            try:
                run_pipeline(adata.copy(), out_dir, settings, progress)
            except Exception as err:  # noqa: BLE001 - show any failure in the page
                status.update(label="Stopped with an error", state="error")
                st.exception(err)
                st.stop()
            finally:
                lock.release()
            status.update(label="Done", state="complete")
        state.results = out_dir

    results = state.get("results")
    if results is None:
        st.stop()
    show_results(Path(results))


_P_COLUMNS = ("p_value", "p_adj", "rra_p", "fdr", "wilcoxon_p")


def _run_lock():  # pragma: no cover - UI only
    """One lock shared by every visitor, so analyses run one after another."""
    import threading

    import streamlit as st

    @st.cache_resource
    def _lock():
        return threading.Lock()

    return _lock()


def _geo_section(st, state) -> None:  # pragma: no cover - UI only
    from schubfinder import geo

    acc = st.text_input("GEO series accession", placeholder="GSE123456",
                        help="The GSE number from the paper or from https://www.ncbi.nlm.nih.gov/geo/")
    if acc and st.button("Look up samples"):
        try:
            with st.spinner("Reading the study from GEO..."):
                state.geo_series = geo.fetch_series(acc)
            state.geo_suggestion = geo.suggest_groups(state.geo_series.samples)
        except geo.GEOError as err:
            st.error(str(err))
            state.pop("geo_series", None)
    series = state.get("geo_series")
    if series is None:
        return
    st.subheader(f"{series.accession}: {series.title}")
    with st.expander("Study summary"):
        st.write(series.summary)
    sug = state.geo_suggestion
    note = {"high": st.success, "medium": st.warning, "low": st.error}[sug.confidence]
    note(f"Automatic grouping, confidence {sug.confidence}. {sug.reason}")
    st.caption("Tick the samples to analyse and check or type each one's group (for example 'control' and "
               "'disease'). Samples with the same group name are compared together.")
    table = geo_editor_table(series.samples, sug.groups)
    edited = st.data_editor(
        table, key=f"geo_editor_{series.accession}",
        disabled=["title", "description", "counts file"],
        column_config={"include": st.column_config.CheckboxColumn("include"),
                       "group": st.column_config.TextColumn("group")},
    )
    chosen = edited[edited["include"]]
    sizes = chosen["group"].replace("", "(no group)").value_counts()
    st.caption(f"{len(chosen)} samples chosen: " + ", ".join(f"{k}: {v}" for k, v in sizes.items()))
    unreadable = chosen[chosen["counts file"] == "no readable count file"]
    if not unreadable.empty:
        st.warning("These samples have no count file this tool can read on GEO (often the counts are in one "
                   "combined file for the whole study): " + ", ".join(unreadable.index))
    if len(chosen) and st.button("Download and load"):
        bar = st.progress(0.0, text="Starting download...")

        def progress(i, n, gsm):
            bar.progress((i - 1) / n, text=f"Downloading and reading {gsm} ({i} of {n})...")

        try:
            groups = chosen["group"].replace("", pd.NA)
            state.adata = geo.load_samples(series, list(chosen.index), groups, group_key="condition",
                                           cache_dir=state.workdir / "geo" / series.accession, progress=progress)
            bar.progress(1.0, text="Done.")
        except Exception as err:  # noqa: BLE001 - shown to the user
            st.error(f"Could not load the samples: {err}")


def _table(df: pd.DataFrame, cols: list[str] | None = None) -> None:  # pragma: no cover - UI only
    """Show a table with readable number formats (scientific notation for p-values)."""
    import streamlit as st

    if cols:
        df = df[[c for c in cols if c in df.columns]]
    config = {}
    for c in df.columns:
        if c in _P_COLUMNS:
            config[c] = st.column_config.NumberColumn(c, format="%.2e")
        elif pd.api.types.is_float_dtype(df[c]):
            config[c] = st.column_config.NumberColumn(c, format="%.3f")
    st.dataframe(df, hide_index=True, column_config=config)


def show_results(out: Path) -> None:  # pragma: no cover - UI only
    import streamlit as st

    st.header("4. Results")
    read = lambda name: pd.read_csv(out / f"{name}.csv") if (out / f"{name}.csv").exists() else None  # noqa: E731
    d1, d2 = st.columns(2)
    if (out / "report.html").exists():
        d1.download_button("Download the report (HTML)", (out / "report.html").read_bytes(), "report.html",
                           mime="text/html")
    d2.download_button("Download all result files (zip)", zip_folder(out), "schubfinder_results.zip",
                       mime="application/zip")
    tabs = st.tabs(["Quality control", "Cell types", "Biomarkers", "Hub genes", "Pathways"])
    with tabs[0]:
        if (out / "qc_metrics.png").exists():
            st.image(str(out / "qc_metrics.png"))
        if (qc := read("qc_summary")) is not None:
            _table(qc)
    with tabs[1]:
        if (out / "umap.png").exists():
            st.image(str(out / "umap.png"))
        if (comp := read("cell_type_composition")) is not None:
            _table(comp)
        if (mk := read("cluster_markers")) is not None:
            st.caption("Top marker genes of each cluster")
            _table(mk)
    with tabs[2]:
        top = read("biomarkers")
        if top is None:
            st.info("Choose a condition column to find biomarkers.")
        else:
            _table(top, ["cell_type", "comparison", "gene", "direction", "log2_fold_change", "p_adj", "auc",
                         "pct_test", "pct_reference", "biomarker_score", "method", "disease_module_hub"])
            if (perf := read("panel_performance")) is not None:
                st.subheader("Marker panels (tested on held-out samples)")
                _table(perf)
    with tabs[3]:
        if (hubs := read("hub_genes")) is not None:
            _table(hubs.sort_values(["cell_type", "hub_rank"]),
                   ["cell_type", "hub_rank", "gene", "log2_fold_change", "kME", "degree", "betweenness",
                    "closeness", "mcc", "rra_p", "is_top_biomarker", "in_disease_module"])
        if (mods := read("modules")) is not None:
            st.subheader("Co-expression modules")
            _table(mods)
    with tabs[4]:
        if (ora := read("enrichment_ora")) is not None:
            _table(ora.sort_values("p_adj"))
        if (gsea := read("enrichment_gsea")) is not None:
            st.subheader("GSEA")
            _table(gsea.sort_values("fdr"))
        if ora is None and gsea is None:
            st.info("Pathway analysis was not run.")


if __name__ == "__main__":  # pragma: no cover
    main()
