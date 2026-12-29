"""scHubFinder: find disease biomarkers and hub genes in single-cell RNA-seq data.

General by design: no tissue, disease, marker list or species is hard-coded. The user
supplies the data, the column holding the condition (e.g. disease vs control) and the
column holding the sample/donor ID.
"""

from importlib.metadata import PackageNotFoundError, version

from .annotate import annotate, load_marker_sets, score_marker_sets
from .cluster import cluster, cluster_markers
from .integrate import integrate
from .io import DataFormatError, add_metadata, detect_format, guess_species, load_data
from .normalize import NormalizeParams, run_normalization
from .biomarker import biomarker_scores, select_panel, top_biomarkers
from .coexpression import find_modules
from .de import DEParams, differential_expression
from .enrichment import gsea_prerank, load_gene_sets, over_representation
from .network import centralities, consensus_hubs, fetch_string_network
from .pipeline import cluster_and_annotate, find_biomarkers, interpret, preprocess
from .report import build_report
from .qc import QCParams, plot_qc, run_qc

try:
    __version__ = version("schubfinder")
except PackageNotFoundError:  # running from a source checkout (e.g. Streamlit Community Cloud)
    import re as _re
    from pathlib import Path as _Path

    _pyproject = _Path(__file__).resolve().parents[2] / "pyproject.toml"
    _match = _re.search(r'^version = "([^"]+)"', _pyproject.read_text(), _re.M) if _pyproject.exists() else None
    __version__ = _match.group(1) if _match else "0.0.0"

__all__ = [
    "build_report",
    "centralities",
    "consensus_hubs",
    "fetch_string_network",
    "gsea_prerank",
    "interpret",
    "load_gene_sets",
    "over_representation",
    "DEParams",
    "biomarker_scores",
    "differential_expression",
    "find_biomarkers",
    "find_modules",
    "select_panel",
    "top_biomarkers",
    "annotate",
    "cluster",
    "cluster_and_annotate",
    "cluster_markers",
    "integrate",
    "load_marker_sets",
    "score_marker_sets",
    "DataFormatError",
    "NormalizeParams",
    "QCParams",
    "add_metadata",
    "detect_format",
    "guess_species",
    "load_data",
    "plot_qc",
    "preprocess",
    "run_normalization",
    "run_qc",
]
