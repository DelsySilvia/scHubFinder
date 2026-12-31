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
CONTACT_EMAILS = ("delsysilvia97@gmail.com", "pragatheeskumar.m29@gmail.com")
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


def made_up_genes(out: Path) -> bool:
    """True when the results come from the simulated example (genes named GENE1, MT-GENE2, …)."""
    path = Path(out) / "de_results.csv"
    if not path.exists():
        path = Path(out) / "cluster_markers.csv"
    if not path.exists():
        return False
    genes = pd.read_csv(path, usecols=lambda c: c in ("gene", "names"), nrows=500).iloc[:, 0].astype(str)
    return len(genes) > 0 and genes.str.fullmatch(r"([A-Z]+-)?GENE\d+").mean() > 0.9


def zip_folder(folder: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(folder.glob("*")):
            if p.is_file():
                zf.write(p, p.name)
    return buf.getvalue()


REAL_EXAMPLE = "Real study from GEO: GSE96583"
EXAMPLES = {
    REAL_EXAMPLE: "Blood cells (PBMCs) of 8 lupus patients, each cultured with and without interferon-beta "
                  "(Kang et al. 2018, Nature Biotechnology). 3,600 cells, 8 cell types labelled by the authors. "
                  "The known answer is the interferon response (ISG15, IFIT3, MX1 and similar genes).",
    "Simulated quick test": "6 made-up donors, 3 cell types and 20 planted disease genes with made-up names "
                            "(GENE1, GENE2, …). Fastest; for checking that the app works.",
}
"""The two example data sets offered under 'Try example data'."""

EXAMPLE_CELL_TYPES = ("CD14+ Monocytes", "CD4 T cells", "B cells")
"""Cell types tested by default with the GEO example, so a first run takes a few minutes
(the others can be added under Advanced options)."""

ANALYSIS_MODES = {
    "Full analysis (recommended)": dict(panel=True, modules=True, network=True, enrichment=True, gsea=True),
    "Cell types only (quality control, clusters and cell types)": dict(cell_types_only=True),
    "Biomarkers only (skip hub genes and pathways)": dict(panel=True, modules=True, network=False,
                                                          enrichment=False, gsea=False),
    "Choose the steps myself": {},
}
"""What the 'What to run' choice switches on. Settings not named keep their own value."""

GENE_SET_LIBRARIES = {
    "MSigDB_Hallmark": "MSigDB Hallmark (50 well-defined processes)",
    "Reactome": "Reactome pathways",
    "GO_Biological_Process": "GO biological process",
    "GO_Molecular_Function": "GO molecular function",
    "GO_Cellular_Component": "GO cellular component",
    "KEGG": "KEGG pathways",
    "WikiPathways": "WikiPathways",
}
"""Enrichr libraries offered in the app (the newest version of each is used)."""


def run_pipeline(adata, out_dir: Path, settings: dict, progress=None):
    """Run every step with the app's settings. ``progress(step, text)`` reports progress.

    Besides the main settings, ``settings`` may switch single steps off (``panel``,
    ``modules``, ``network``, ``enrichment``, ``gsea``), stop after the cell types
    (``cell_types_only``), keep only some cell types for the biomarker steps
    (``cell_types``) and fix the random ``seed``.
    """
    from schubfinder.normalize import NormalizeParams
    from schubfinder.pipeline import cluster_and_annotate, find_biomarkers, interpret, preprocess
    from schubfinder.qc import QCParams

    say = progress or (lambda step, text: None)
    s = settings
    seed = int(s.get("seed", 0))
    say(1, "Quality control and normalization")
    pre = preprocess(
        adata, out_dir=out_dir, sample_key=s.get("sample_key"), condition_key=s.get("condition_key"),
        qc=QCParams(sample_key=s.get("sample_key"), nmads=s.get("nmads", 5.0), nmads_mt=s.get("nmads_mt", 3.0),
                    max_pct_mt=s.get("max_pct_mt"), min_genes=int(s.get("min_genes", 0)),
                    remove_doublets=s.get("doublets", True), random_state=seed),
        normalization=NormalizeParams(method=s.get("normalization", "log1p"), n_top_genes=s.get("n_hvg", 2000),
                                      batch_key=s.get("sample_key")),
    )
    say(2, "Batch correction, clustering and cell types")
    clu = cluster_and_annotate(
        pre.adata, out_dir=out_dir, integration="harmony" if s.get("harmony", True) else "none",
        resolution=s.get("resolution", 1.0), n_neighbors=int(s.get("n_neighbors", 15)),
        n_comps=int(s.get("n_pcs", 50)), cell_type_key=s.get("cell_type_key"),
        celltypist_model=s.get("celltypist_model") or None, markers=s.get("markers"), random_state=seed,
    )
    if not s.get("condition_key") or s.get("cell_types_only"):
        from schubfinder.report import build_report

        build_report(out_dir)
        return clu.adata
    say(3, "Biomarkers, marker panels and co-expression modules")
    data = clu.adata
    if s.get("cell_types"):
        keep = data.obs["cell_type"].astype(str).isin([str(c) for c in s["cell_types"]])
        if not keep.any():
            raise ValueError("None of the chosen cell types is in the data.")
        data = data[keep.to_numpy()].copy()
    find_biomarkers(data, out_dir=out_dir, reference=s.get("reference"), alpha=s.get("alpha", 0.05),
                    n_top=s.get("n_top", 20), panel=s.get("panel", True), n_bootstrap=s.get("n_bootstrap", 50),
                    modules=s.get("modules", True), metacell_size=s.get("metacell_size", 25),
                    n_module_genes=int(s.get("n_module_genes", 2000)), covariates=s.get("covariates") or None,
                    random_state=seed)
    say(4, "Protein network hub genes, pathways and report")
    kwargs = dict(network=s.get("network", True), enrichment=s.get("enrichment", True), gsea=s.get("gsea", True),
                  gsea_permutations=int(s.get("gsea_permutations", 1000)), alpha=s.get("alpha", 0.05),
                  required_score=s.get("string_score", 700), edge_list=s.get("edge_list"),
                  exclude_technical=s.get("exclude_technical", True), random_state=seed)
    if s.get("gene_sets"):
        kwargs["gene_sets"] = s["gene_sets"]
    interpret(out_dir, **kwargs)
    return clu.adata


THEME_OPTIONS = {
    "theme.baseRadius": "0.6rem",
    "theme.showWidgetBorder": "true",
    "theme.light.primaryColor": "#0f766e",
    "theme.light.backgroundColor": "#ffffff",
    "theme.light.secondaryBackgroundColor": "#f1f5f4",
    "theme.light.textColor": "#1f2933",
    "theme.light.linkColor": "#0f766e",
    "theme.light.sidebar.backgroundColor": "#eaf3f1",
    "theme.dark.primaryColor": "#2dd4bf",
    "theme.dark.backgroundColor": "#0f1419",
    "theme.dark.secondaryBackgroundColor": "#1b242c",
    "theme.dark.textColor": "#e6edf3",
    "theme.dark.linkColor": "#5eead4",
    "theme.dark.sidebar.backgroundColor": "#141c23",
}
"""The app's light and dark colours. ``schubfinder app`` passes them to Streamlit; on
Streamlit Community Cloud the same values are read from .streamlit/config.toml
(tests/test_app.py checks that the two agree)."""

APPEARANCES = {"Follow my device": "System", "Light": "Light", "Dark": "Dark"}


def theme_script(choice: str) -> str:
    """JavaScript that saves the visitor's Light/Dark/System choice where Streamlit's own
    settings menu keeps it (the browser's local storage) and reloads the page to apply it."""
    import json

    value = json.dumps(json.dumps(APPEARANCES[choice]))
    return ("<script>(function(){var w=window.parent;"
            "var key='stActiveTheme-'+w.location.pathname+'-v2';"
            f"if(w.localStorage.getItem(key)!=={value}){{w.localStorage.setItem(key,{value});"
            "w.location.reload();}})();</script>")


# ---------------------------------------------------------------- the page

def main() -> None:  # pragma: no cover - exercised through streamlit's AppTest
    import streamlit as st

    from schubfinder import __version__
    from schubfinder.io import DataFormatError, load_data, prepare_counts

    st.set_page_config(page_title=APP_TITLE, page_icon=":material/hub:", layout="wide",
                       initial_sidebar_state="expanded")
    logging.basicConfig(level=logging.INFO)
    state = st.session_state
    _sidebar(st, state, __version__)
    st.title("scHubFinder")
    st.caption(f"Biomarkers and hub genes from single-cell RNA-seq, for any disease and tissue · v{__version__}")
    if "adata" not in state and "results" not in state:
        with st.container(border=True):
            st.markdown("**How it works:** 1. load your data, 2. tell the app which column holds the condition "
                        "and which holds the sample, 3. choose what to run, 4. explore the charts and download "
                        "the results. New here? Pick **Try example data** below to analyse a real published "
                        "study in a few minutes.")

    hosting = hosting_settings()
    if hosting["hosted"]:
        st.info("This is a shared public server. Data you upload are kept only for your session, on this "
                "server, and deleted when it restarts. Studies up to "
                f"{hosting['max_cells']:,} cells can be analysed here; for larger ones, install scHubFinder "
                "on your own computer. One analysis runs at a time, so you may have to wait.")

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
                state.pop("example", None)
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
                state.pop("example", None)
                state.adata = load_data(path, metadata=meta or None)
            except (DataFormatError, ValueError, FileNotFoundError) as err:
                st.error(str(err))
    else:
        kind = st.radio("Example", list(EXAMPLES), key="example_kind", captions=list(EXAMPLES.values()))
        if st.button("Load example data"):
            if kind == REAL_EXAMPLE:
                from schubfinder.datasets import load_example

                state.adata = prepare_counts(load_example())
                state.example = "geo"
            else:
                from schubfinder.datasets import simulate_case_control

                state.adata = prepare_counts(simulate_case_control())
                state.example = "simulated"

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
                                    index=(1 + cols.index(ct_default)) if ct_default and state.get("example") != "simulated" else 0)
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

    # Step 3: what to run, and settings
    st.header("3. What to run")
    has_condition = condition_key != none
    modes = list(ANALYSIS_MODES)
    mode = st.radio(
        "Analysis", modes if has_condition else modes[1:2], key="mode",
        captions=(["Quality control, cell types, biomarkers, marker panels, hub genes and pathways",
                   "Fastest: stops after finding the cell types",
                   "Disease vs control genes, marker panels and co-expression modules",
                   "Switch single steps on or off"] if has_condition else
                  ["Choose a condition column in step 2 to find biomarkers"]))
    steps = dict(ANALYSIS_MODES[mode])
    is_example = state.get("example") == "simulated"  # made-up gene names: no STRING or Enrichr
    is_geo_example = state.get("example") == "geo"
    if mode == "Choose the steps myself":
        a, b = st.columns(2)
        steps["panel"] = a.checkbox("Marker panel (a small gene set that tells disease from control)", True)
        steps["modules"] = a.checkbox("Co-expression modules (genes that rise and fall together)", True)
        steps["network"] = b.checkbox("Protein network hub genes (sends gene names to STRING)", not is_example)
        steps["enrichment"] = b.checkbox("Pathway analysis (downloads gene sets from Enrichr)", not is_example)
        steps["gsea"] = b.checkbox("Also run GSEA (slower; finds pathways shifted by many small changes)", True,
                                   disabled=not steps["enrichment"])
    elif is_example:
        steps.update(network=False, enrichment=False)
    if is_geo_example and cell_type_choice != "Predict them":
        st.caption("For a quick first run the example tests three cell types (CD14+ monocytes, CD4 T cells and "
                   "B cells). Add the others under Advanced options → Biomarkers.")

    with st.expander("Main settings (the defaults suit most studies)"):
        a, b, c = st.columns(3)
        a.markdown("**Quality control**")
        nmads = a.number_input("Strictness for counts and genes (MADs)", 2.0, 10.0, 5.0, 0.5,
                               help="Cells this many median absolute deviations from their sample's typical "
                                    "value are removed. Lower = stricter.")
        nmads_mt = a.number_input("Strictness for mitochondrial % (MADs)", 1.0, 10.0, 3.0, 0.5)
        doublets = a.checkbox("Remove doublets (Scrublet)", True,
                              help="Doublets are two cells captured together; they look like odd mixed cells.")
        b.markdown("**Clustering**")
        n_hvg = b.number_input("Highly variable genes", 500, 10000, 2000, 500)
        resolution = b.number_input("Clustering resolution (higher = more clusters)", 0.1, 5.0, 1.0, 0.1)
        harmony = b.checkbox("Correct batch effects between samples (Harmony)", True)
        c.markdown("**Biomarkers**")
        alpha = c.number_input("False discovery rate", 0.001, 0.25, 0.05, 0.01,
                               help="Genes with an adjusted p-value below this are called significant.")
        n_top = c.number_input("Biomarkers to report per cell type", 5, 200, 20, 5)
        exclude_technical = c.checkbox(
            "Leave out mitochondrial, ribosomal and haemoglobin genes from hubs and pathways", True,
            help="These genes form dense protein complexes, so they top almost every network and "
                 "pathway list for technical reasons (cell stress, ambient RNA).")

    adv = {}
    with st.expander("Advanced options"):
        t_qc, t_clu, t_bio, t_net, t_path, t_rep = st.tabs(
            ["Quality control", "Clustering", "Biomarkers", "Hub genes", "Pathways", "Reproducibility"])
        with t_qc:
            a, b = st.columns(2)
            use_mt_cap = a.checkbox("Also remove cells above a fixed mitochondrial %", False)
            mt_cap = a.number_input("Mitochondrial % ceiling", 1.0, 100.0, 20.0, 1.0, disabled=not use_mt_cap)
            adv["max_pct_mt"] = mt_cap if use_mt_cap else None
            adv["min_genes"] = a.number_input("Minimum genes detected per cell", 0, 5000, 0, 50,
                                              help="0 = rely on the automatic (MAD) rule only.")
            adv["normalization"] = b.radio(
                "Normalisation", ["log1p", "pearson"], horizontal=True,
                format_func={"log1p": "Shifted log (standard)", "pearson": "Pearson residuals"}.get,
                help="Shifted log suits most studies. Pearson residuals can separate rare cell types better.")
        with t_clu:
            a, b = st.columns(2)
            adv["n_pcs"] = a.number_input("Principal components", 10, 100, 50, 5)
            adv["n_neighbors"] = b.number_input("Neighbours per cell", 5, 100, 15, 5,
                                                help="More neighbours give broader, smoother clusters.")
        with t_bio:
            others = [c for c in cols if c not in (condition_key, sample_key)]
            adv["covariates"] = st.multiselect(
                "Adjust for these sample-level columns", others,
                default=["patient"] if is_geo_example and "patient" in others else None,
                help="For example sex, batch or age group. Choose the patient column for a paired design "
                     "(the same patient before and after). Each must have one value per sample.")
            if cell_type_choice != "Predict them":
                ct_col = cell_type_choice.removeprefix("Use column: ")
                all_types = sorted(adata.obs[ct_col].dropna().astype(str).unique())
                adv["cell_types"] = st.multiselect(
                    "Only test these cell types (leave empty for all)", all_types,
                    default=[t for t in EXAMPLE_CELL_TYPES if t in all_types] if is_geo_example else None,
                    help="Speeds up the run and focuses the report on the cells you care about.")
            else:
                st.caption("To test only some cell types, choose an existing cell-type column in step 2.")
            a, b = st.columns(2)
            adv["n_bootstrap"] = a.number_input("Bootstrap rounds for the marker panel", 0, 500, 50, 10,
                                                disabled=not steps.get("panel", True))
            adv["metacell_size"] = b.number_input("Cells per metacell (co-expression)", 5, 100,
                                                  10 if is_example else 25, 5,
                                                  disabled=not steps.get("modules", True))
            adv["n_module_genes"] = b.number_input("Genes used for co-expression modules", 500, 10000, 2000, 500,
                                                   disabled=not steps.get("modules", True))
        with t_net:
            adv["string_score"] = st.slider(
                "STRING confidence (0-1000)", 150, 900, 700, 50,
                help="400 = medium, 700 = high, 900 = highest confidence. Higher keeps fewer, surer links.")
            edge_up = st.file_uploader("Or use my own interaction list instead of STRING (CSV/TSV with gene_a, "
                                       "gene_b and optional score); works offline", type=["csv", "tsv", "txt"])
            adv["edge_list"] = str(save_upload(edge_up.name, edge_up.getvalue(), state.workdir / "input")) \
                if edge_up is not None else None
        with t_path:
            libs = st.multiselect("Gene set libraries", list(GENE_SET_LIBRARIES),
                                  default=["MSigDB_Hallmark", "Reactome", "GO_Biological_Process"],
                                  format_func=GENE_SET_LIBRARIES.get)
            gmt = st.file_uploader("Add my own gene sets (.gmt file)", type=["gmt"])
            if gmt is not None:
                libs = libs + [str(save_upload(gmt.name, gmt.getvalue(), state.workdir / "input"))]
            adv["gene_sets"] = libs
            adv["gsea_permutations"] = st.number_input("GSEA permutations", 100, 10000, 1000, 100,
                                                       help="More permutations give finer p-values but take longer.")
        with t_rep:
            adv["seed"] = st.number_input("Random seed", 0, 1_000_000, 0, 1,
                                          help="The same data, settings and seed give the same results.")

    out_dir = state.default_results
    if not hosting["hosted"]:
        out_dir = Path(st.text_input("Save results in this folder", str(out_dir)))

    if st.button("Run analysis", type="primary", icon=":material/play_arrow:"):
        if steps.get("enrichment", True) and not adv.get("gene_sets"):
            st.error("Choose at least one gene set library under Advanced options → Pathways, or switch "
                     "pathway analysis off.")
            st.stop()
        settings = dict(
            condition_key=None if condition_key == none else condition_key,
            sample_key=None if sample_key == none else sample_key,
            cell_type_key=cell_type_choice.removeprefix("Use column: ") if cell_type_choice != "Predict them" else None,
            reference=reference, celltypist_model=celltypist_model, markers=markers,
            nmads=nmads, nmads_mt=nmads_mt, doublets=doublets, n_hvg=int(n_hvg), resolution=resolution,
            harmony=harmony, alpha=alpha, n_top=int(n_top), exclude_technical=exclude_technical,
            **adv, **steps,
        )
        lock = _run_lock()
        with st.status("Running…", expanded=True) as status:
            def progress(step, text):
                status.write(f"Step {step} of {2 if settings.get('cell_types_only') else 4}: {text}")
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
        state.results_version = state.get("results_version", 0) + 1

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
            state.pop("example", None)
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


def _sidebar(st, state, version: str) -> None:  # pragma: no cover - UI only
    """Appearance (light, dark or the device's setting), chart style and help links."""
    import streamlit.components.v1 as components

    side = st.sidebar
    side.markdown("### Appearance")
    names = list(APPEARANCES)
    saved = st.query_params.get("theme", "Follow my device")
    saved = saved if saved in names else "Follow my device"
    choice = side.radio("Colour mode", names, index=names.index(saved), horizontal=True,
                        label_visibility="collapsed", key="appearance")
    if choice != saved:
        busy = "adata" in state or "results" in state
        if busy and not state.get("confirm_theme") == choice:
            side.warning("Switching reloads the page, which clears the loaded data and results. To switch "
                         "without losing anything, use the ⋮ menu at the top right → Settings → theme.")
            if side.button("Switch anyway", key="switch_theme"):
                state.confirm_theme = choice
                st.rerun()
        else:
            st.query_params["theme"] = choice
            components.html(theme_script(choice), height=0)

    side.markdown("### Chart style")
    from schubfinder.charts import GRADIENTS, PALETTES

    side.selectbox("Colours for groups", list(PALETTES), key="palette")
    side.selectbox("Colours for expression", list(GRADIENTS), key="gradient")
    side.slider("Point size", 2, 60, 12, key="point_size")
    side.slider("Chart height", 300, 900, 480, 20, key="chart_height")
    side.divider()
    side.markdown(f"scHubFinder v{version}  \n"
                  "[User guide and source code](https://github.com/DelsySilvia/scHubFinder)  \n"
                  "[Report a problem](https://github.com/DelsySilvia/scHubFinder/issues)  \n"
                  "Contact: " + ", ".join(f"[{m}](mailto:{m})" for m in CONTACT_EMAILS))


def _style(st) -> dict:  # pragma: no cover - UI only
    s = st.session_state
    return dict(palette=s.get("palette", "Colour-blind safe"), gradient=s.get("gradient", "Viridis"),
                point_size=s.get("point_size", 12), height=s.get("chart_height", 480))


def _slug(text: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").lower() or "chart"


def _show_chart(st, chart, name: str, key: str) -> None:  # pragma: no cover - UI only
    """Draw a chart with a download control underneath (PNG, SVG, PDF or interactive HTML)."""
    from schubfinder.charts import CHART_FORMATS, chart_bytes

    shown = chart
    try:  # gene labels must stay readable on the dark background
        if st.context.theme.type == "dark":
            shown = chart.configure_text(color="#e6edf3")
    except Exception:  # noqa: BLE001 - older Streamlit, or a chart that cannot take it
        pass
    st.altair_chart(shown, width="stretch")
    a, b, _ = st.columns([2, 2, 5])
    label = a.selectbox("Chart format", list(CHART_FORMATS), key=f"fmt_{key}", label_visibility="collapsed")
    ext, mime = CHART_FORMATS[label]
    b.download_button("Download chart", lambda: chart_bytes(chart, ext), f"{_slug(name)}.{ext}", mime=mime,
                      key=f"dl_{key}", icon=":material/download:", on_click="ignore")


def _download_table(st, df: pd.DataFrame, name: str, key: str) -> None:  # pragma: no cover - UI only
    from schubfinder.exports import TABLE_FORMATS, table_bytes

    a, b, _ = st.columns([2, 2, 5])
    label = a.selectbox("Table format", list(TABLE_FORMATS), key=f"tfmt_{key}", label_visibility="collapsed")
    ext, mime = TABLE_FORMATS[label]
    b.download_button("Download table", lambda: table_bytes(df, ext, name), f"{_slug(name)}.{ext}", mime=mime,
                      key=f"tdl_{key}", icon=":material/table_view:", on_click="ignore")


def _cell_data(path: Path, mtime: float):  # pragma: no cover - UI only
    """Cell information, UMAP positions and log expression from ``clustered.h5ad``, kept in
    memory for the session so gene look-ups are quick."""
    import anndata as ad
    import streamlit as st

    key = (str(path), mtime)
    cached = st.session_state.get("_cells")
    if cached and cached[0] == key:
        return cached[1]
    a = ad.read_h5ad(path)
    cells = a.obs.copy()
    if "X_umap" in a.obsm:
        cells["UMAP1"], cells["UMAP2"] = a.obsm["X_umap"][:, 0], a.obsm["X_umap"][:, 1]
    layer = a.layers["log1p"] if "log1p" in a.layers else a.X
    import scipy.sparse as sp

    expr = sp.csc_matrix(layer) if sp.issparse(layer) else sp.csc_matrix(layer)
    data = {"cells": cells, "expr": expr, "genes": pd.Index(a.var_names.astype(str))}
    del a
    st.session_state["_cells"] = (key, data)
    return data


def _gene_values(data: dict, gene: str):
    import numpy as np

    i = data["genes"].get_loc(gene)
    return np.asarray(data["expr"][:, i].toarray()).ravel()


def show_results(out: Path) -> None:  # pragma: no cover - UI only
    import streamlit as st

    from schubfinder import charts

    st.header("4. Results")
    if made_up_genes(out):
        st.info("These results come from the simulated example data, whose genes have made-up names "
                "(GENE1, GENE2, …). With real data you will see real gene names such as S100A9; Ensembl IDs "
                "(ENSG…) are turned into gene names automatically.")
    read = lambda name: pd.read_csv(out / f"{name}.csv") if (out / f"{name}.csv").exists() else None  # noqa: E731
    style = _style(st)
    de, top, hubs, ora, gsea = (read("de_results"), read("biomarkers"), read("hub_genes"),
                                read("enrichment_ora"), read("enrichment_gsea"))
    h5 = out / "clustered.h5ad"
    data = _cell_data(h5, h5.stat().st_mtime) if h5.exists() else None
    params = {}
    if (out / "run_parameters.json").exists():
        import json

        params = json.loads((out / "run_parameters.json").read_text())
    alpha = float(params.get("biomarkers", {}).get("alpha", 0.05))

    # Summary numbers
    m = st.columns(5)
    if data is not None:
        m[0].metric("Cells analysed", f"{len(data['cells']):,}")
        m[1].metric("Cell types", data["cells"]["cell_type"].nunique() if "cell_type" in data["cells"] else "–")
    if de is not None:
        m[2].metric("Significant genes", f"{int((de['p_adj'] < alpha).sum()):,}",
                    help=f"Gene-cell type pairs with adjusted p below {alpha}")
    m[3].metric("Hub genes", f"{len(hubs):,}" if hubs is not None else "–")
    m[4].metric("Enriched pathways", f"{len(ora):,}" if ora is not None else "–")

    names = ["Downloads", "Quality control", "Cell types", "Biomarkers", "Gene explorer", "Hub genes", "Pathways"]
    tabs = dict(zip(names, st.tabs(names)))
    v = st.session_state.get("results_version", 0)

    with tabs["Downloads"]:
        _downloads(st, out)

    with tabs["Quality control"]:
        if data is not None:
            cells = data["cells"]
            metrics = [c for c in ("n_genes_by_counts", "total_counts", "pct_counts_mt", "pct_counts_ribo",
                                   "doublet_score") if c in cells]
            groups = [c for c in cells.columns if c in candidate_columns(cells) and c not in ("leiden",)]
            if metrics and groups:
                a, b = st.columns(2)
                metric = a.selectbox("Quality value", metrics, key=f"qcm{v}",
                                     format_func=lambda c: {"n_genes_by_counts": "Genes per cell",
                                                            "total_counts": "Counts (UMIs) per cell",
                                                            "pct_counts_mt": "Mitochondrial %",
                                                            "pct_counts_ribo": "Ribosomal %",
                                                            "doublet_score": "Doublet score"}.get(c, c))
                by = b.selectbox("Group by", groups, key=f"qcb{v}")
                _show_chart(st, charts.qc_chart(cells, metric, by, palette=style["palette"],
                                                height=style["height"]), f"qc_{metric}_by_{by}", f"qc{v}")
        if (out / "qc_metrics.png").exists():
            with st.expander("All cells before filtering (static figure)"):
                st.image(str(out / "qc_metrics.png"))
        if (qc := read("qc_summary")) is not None:
            st.caption("Cells kept and removed in each sample")
            _table(qc)
            _download_table(st, qc, "qc_summary", f"qcs{v}")

    with tabs["Cell types"]:
        if data is not None and "UMAP1" in data["cells"]:
            cells = data["cells"]
            choices = [c for c in ["cell_type", "leiden"] + candidate_columns(cells) if c in cells]
            choices = list(dict.fromkeys(choices)) + [c for c in ("n_genes_by_counts", "total_counts",
                                                                   "pct_counts_mt") if c in cells]
            a, b = st.columns(2)
            color = a.selectbox("Colour cells by", choices, key=f"umc{v}")
            split = b.selectbox("Show side by side for each", ["(no split)"] + [
                c for c in candidate_columns(cells) if cells[c].nunique() <= 6], key=f"ums{v}")
            plot = cells[["UMAP1", "UMAP2"] + list(dict.fromkeys([color] + (
                [split] if split != "(no split)" else []) + [c for c in ("cell_type",) if c in cells]))]
            if split == "(no split)":
                chart = charts.umap_chart(plot, color, point_size=style["point_size"], palette=style["palette"],
                                          gradient=style["gradient"], height=style["height"])
            else:
                import altair as alt

                parts = [charts.umap_chart(sub, color, point_size=style["point_size"], palette=style["palette"],
                                           gradient=style["gradient"], height=style["height"],
                                           title=f"{split}: {lvl}").properties(width=380)
                         for lvl, sub in plot.groupby(split, observed=True)]
                chart = alt.hconcat(*parts).resolve_scale(color="shared")
            _show_chart(st, chart, f"umap_{color}", f"umap{v}")
        if (comp := read("cell_type_composition")) is not None:
            st.subheader("Cell types in each sample")
            pct = st.toggle("Show as percentages", True, key=f"cpct{v}")
            _show_chart(st, charts.composition_chart(comp, as_percent=pct, palette=style["palette"],
                                                     height=style["height"]), "cell_type_composition", f"comp{v}")
            _download_table(st, comp, "cell_type_composition", f"compt{v}")
        if (mk := read("cluster_markers")) is not None:
            with st.expander("Top marker genes of each cluster"):
                _table(mk)
                _download_table(st, mk, "cluster_markers", f"mk{v}")

    with tabs["Biomarkers"]:
        if top is None or de is None:
            st.info("Biomarkers were not computed. Choose a condition column and a biomarker analysis to find them.")
        else:
            types = sorted(top["cell_type"].astype(str).unique())
            kind = st.segmented_control("Chart", ["Volcano plot", "Top genes", "Fold-change heatmap"],
                                        default="Volcano plot", key=f"bk{v}")
            ct = st.selectbox("Cell type", types, key=f"bct{v}") if kind != "Fold-change heatmap" else None
            if kind == "Volcano plot":
                a, b, c = st.columns(3)
                fdr = a.number_input("Significance (adjusted p below)", 0.0001, 0.5, alpha, 0.01, format="%.4f",
                                     key=f"vf{v}")
                lfc = b.number_input("Minimum |log2 fold change|", 0.0, 10.0, 0.0, 0.25, key=f"vl{v}")
                nl = c.slider("Genes to label", 0, 40, 10, key=f"vn{v}")
                _show_chart(st, charts.volcano_chart(de, ct, alpha=fdr, min_lfc=lfc, n_label=nl,
                                                     point_size=3 * style["point_size"],
                                                     height=style["height"]), f"volcano_{ct}", f"vol{v}")
            elif kind == "Top genes":
                a, b = st.columns(2)
                n = a.slider("Number of genes", 5, 50, 20, key=f"tn{v}")
                val = b.selectbox("Rank by", ["biomarker_score", "auc", "log2_fold_change"], key=f"tv{v}",
                                  format_func=lambda c: c.replace("_", " "))
                if val not in top:
                    val = "biomarker_score"
                _show_chart(st, charts.top_genes_chart(top, ct, n=n, value=val), f"top_biomarkers_{ct}", f"tg{v}")
            else:
                a, b = st.columns(2)
                per = a.slider("Top genes per cell type", 1, 20, 5, key=f"hn{v}")
                sel_types = b.multiselect("Cell types", types, default=types, key=f"ht{v}")
                genes = list(dict.fromkeys(top[top["cell_type"].astype(str).isin(sel_types)]
                                           .sort_values("biomarker_score", ascending=False)
                                           .groupby("cell_type").head(per)["gene"]))
                extra = b.multiselect("Add genes", sorted(de["gene"].unique()), key=f"hg{v}")
                genes = list(dict.fromkeys(genes + extra))
                if genes and sel_types:
                    _show_chart(st, charts.fold_change_heatmap(de, genes, cell_types=sel_types, alpha=alpha),
                                "fold_change_heatmap", f"heat{v}")
            st.subheader("Biomarker table")
            show = top
            f1, f2 = st.columns(2)
            only_ct = f1.multiselect("Filter by cell type", types, key=f"bf{v}")
            direction = f2.radio("Direction", ["both", "up", "down"], horizontal=True, key=f"bd{v}")
            if only_ct:
                show = show[show["cell_type"].astype(str).isin(only_ct)]
            if direction != "both" and "direction" in show:
                show = show[show["direction"] == direction]
            _table(show, ["cell_type", "comparison", "gene", "direction", "log2_fold_change", "p_adj", "auc",
                          "pct_test", "pct_reference", "biomarker_score", "method", "disease_module_hub"])
            _download_table(st, show, "biomarkers", f"bt{v}")
            if (perf := read("panel_performance")) is not None:
                st.subheader("Marker panels (tested on held-out samples)")
                if "roc_auc_heldout_donors" in perf:
                    _show_chart(st, charts.panel_chart(perf), "marker_panel_accuracy", f"pan{v}")
                _table(perf)
                _download_table(st, perf, "panel_performance", f"pt{v}")

    with tabs["Gene explorer"]:
        if data is None:
            st.info("The processed data file (clustered.h5ad) is not in the results folder.")
        else:
            cells, genes = data["cells"], data["genes"]
            suggested = list(top.sort_values("biomarker_score", ascending=False)["gene"].drop_duplicates().head(6)) \
                if top is not None else list(genes[:3])
            picked = st.multiselect("Genes (type to search)", list(genes), default=[g for g in suggested if g in genes],
                                    key=f"ge{v}", max_selections=30)
            groups = [c for c in ["cell_type"] + candidate_columns(cells) if c in cells and c != "leiden"]
            groups = list(dict.fromkeys(groups))
            kind = st.segmented_control("Chart", ["Dot plot", "Box plot", "On the UMAP"], default="Dot plot",
                                        key=f"gk{v}")
            if not picked:
                st.info("Pick one or more genes.")
            elif kind == "Dot plot":
                a, b = st.columns(2)
                by = a.selectbox("Rows", groups, key=f"gb{v}")
                cond = params.get("condition_key")
                split = b.selectbox("Split rows by", ["(no split)"] + [c for c in groups if c != by],
                                    index=(1 + [c for c in groups if c != by].index(cond))
                                    if cond in groups and cond != by else 0, key=f"gs{v}")
                summ = charts.expression_summary(cells, {g: _gene_values(data, g) for g in picked},
                                                 [by] + ([split] if split != "(no split)" else []))
                _show_chart(st, charts.expression_dotplot(summ, gradient=style["gradient"]), "dot_plot", f"dot{v}")
                _download_table(st, summ, "expression_summary", f"dott{v}")
            elif kind == "Box plot":
                a, b, c = st.columns(3)
                gene = a.selectbox("Gene", picked, key=f"bg{v}")
                by = b.selectbox("Group by", groups, key=f"bb{v}")
                cond = params.get("condition_key")
                split = c.selectbox("Colour by", ["(none)"] + [x for x in groups if x != by],
                                    index=(1 + [x for x in groups if x != by].index(cond))
                                    if cond in groups and cond != by else 0, key=f"bs{v}")
                _show_chart(st, charts.expression_violin(cells, _gene_values(data, gene), gene, by,
                                                         split=None if split == "(none)" else split,
                                                         palette=style["palette"], height=style["height"]),
                            f"{gene}_by_{by}", f"box{v}")
            elif "UMAP1" in cells:
                gene = st.selectbox("Gene", picked, key=f"ug{v}")
                plot = cells[["UMAP1", "UMAP2"] + [c for c in ("cell_type",) if c in cells]].copy()
                plot[gene] = _gene_values(data, gene)
                _show_chart(st, charts.umap_chart(plot, gene, point_size=style["point_size"],
                                                  gradient=style["gradient"], height=style["height"],
                                                  title=f"{gene} expression"), f"umap_{gene}", f"ugc{v}")

    with tabs["Hub genes"]:
        edges = read("ppi_edges")
        if hubs is None:
            st.info("Hub genes were not computed (the protein network step was off or STRING could not be reached).")
        else:
            types = sorted(hubs["cell_type"].astype(str).unique())
            a, b = st.columns(2)
            ct = a.selectbox("Cell type", types, key=f"hct{v}")
            nh = b.slider("Top hubs to highlight", 3, 30, 10, key=f"hnh{v}")
            sub = hubs[hubs["cell_type"].astype(str) == ct]
            if edges is not None:
                e = edges[edges["cell_type"].astype(str) == ct]
                st.caption("Protein interaction network. Bigger circle = more connections, red = top hub. "
                           "Drag to move, scroll to zoom.")
                _show_chart(st, charts.network_chart(e, sub, n_hubs=nh, height=style["height"] + 80),
                            f"network_{ct}", f"net{v}")
            _show_chart(st, charts.hub_score_chart(hubs, ct, n=nh), f"hub_genes_{ct}", f"hs{v}")
            show = hubs.sort_values(["cell_type", "hub_rank"])
            _table(show, ["cell_type", "hub_rank", "gene", "log2_fold_change", "kME", "degree", "betweenness",
                          "closeness", "mcc", "rra_p", "is_top_biomarker", "in_disease_module"])
            _download_table(st, show, "hub_genes", f"ht{v}")
        if (mods := read("modules")) is not None:
            st.subheader("Co-expression modules")
            _table(mods)
            _download_table(st, mods, "modules", f"mods{v}")

    with tabs["Pathways"]:
        if ora is None and gsea is None:
            st.info("Pathway analysis was not run.")
        if ora is not None:
            st.subheader("Over-represented pathways")
            a, b, c = st.columns(3)
            ct = a.selectbox("Cell type", ["All cell types"] + sorted(ora["cell_type"].astype(str).unique()),
                             key=f"oct{v}")
            n = b.slider("Pathways to show", 5, 40, 15, key=f"on{v}")
            look = c.radio("Style", ["Bars", "Dots"], horizontal=True, key=f"os{v}")
            _show_chart(st, charts.pathway_chart(ora, n=n, cell_type=ct, style=look), "enriched_pathways", f"ora{v}")
            _table(ora.sort_values("p_adj"))
            _download_table(st, ora, "enrichment_ora", f"orat{v}")
        if gsea is not None:
            st.subheader("GSEA")
            a, b = st.columns(2)
            ct = a.selectbox("Cell type", ["All cell types"] + sorted(gsea["cell_type"].astype(str).unique()),
                             key=f"gct{v}")
            n = b.slider("Pathways to show", 5, 40, 15, key=f"gn{v}")
            _show_chart(st, charts.gsea_chart(gsea, n=n, cell_type=ct), "gsea", f"gsea{v}")
            _table(gsea.sort_values("fdr"))
            _download_table(st, gsea, "enrichment_gsea", f"gseat{v}")


def _downloads(st, out: Path) -> None:  # pragma: no cover - UI only
    from schubfinder.exports import describe, excel_workbook, human_size, pdf_report, result_files, zip_files

    st.subheader("The whole analysis")
    a, b, c, d = st.columns(4)
    if (out / "report.html").exists():
        a.download_button("Report (HTML)", (out / "report.html").read_bytes(), "schubfinder_report.html",
                          mime="text/html", icon=":material/description:", on_click="ignore",
                          help="Figures, tables and a methods paragraph in one file that opens in any browser.")
    b.download_button("Report (PDF)", lambda: pdf_report(out), "schubfinder_report.pdf", mime="application/pdf",
                      icon=":material/picture_as_pdf:", on_click="ignore",
                      help="A printable version of the report. Takes a few seconds to prepare.")
    c.download_button("All tables (Excel)", lambda: excel_workbook(out), "schubfinder_results.xlsx",
                      mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                      icon=":material/table_view:", on_click="ignore",
                      help="Every result table in one workbook, one sheet each.")
    d.download_button("Everything (zip)", lambda: zip_folder(out), "schubfinder_results.zip",
                      mime="application/zip", icon=":material/folder_zip:", on_click="ignore",
                      help="Every file of the analysis, including the processed data.")

    files = result_files(out)
    st.subheader("Single files")
    st.caption("Tick the files you want and download them together, or download one at a time below.")
    table = pd.DataFrame({"include": [p.suffix != ".h5ad" for p in files], "file": [p.name for p in files],
                          "what it holds": [describe(p) for p in files],
                          "size": [human_size(p.stat().st_size) for p in files]})
    edited = st.data_editor(table, hide_index=True, disabled=["file", "what it holds", "size"],
                            key=f"dl_pick_{st.session_state.get('results_version', 0)}",
                            column_config={"include": st.column_config.CheckboxColumn("include", width="small")})
    chosen = [out / f for f in edited.loc[edited["include"], "file"]]
    st.download_button(f"Download the {len(chosen)} ticked files (zip)", lambda: zip_files(chosen),
                       "schubfinder_selected.zip", mime="application/zip", disabled=not chosen,
                       icon=":material/download:", on_click="ignore", type="primary")
    with st.expander("Download one file at a time"):
        for i, p in enumerate(files):
            a, b = st.columns([5, 2])
            a.markdown(f"**{p.name}** · {human_size(p.stat().st_size)}  \n{describe(p)}")
            b.download_button("Download", p.read_bytes if p.stat().st_size < 50e6 else (lambda p=p: p.read_bytes()),
                              p.name, key=f"one_{i}_{p.name}", on_click="ignore", icon=":material/download:")


if __name__ == "__main__":  # pragma: no cover
    main()
