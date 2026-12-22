"""scHubFinder: find disease biomarkers and hub genes in single-cell RNA-seq data.

General by design: no tissue, disease, marker list or species is hard-coded. The user
supplies the data, the column holding the condition (e.g. disease vs control) and the
column holding the sample/donor ID.
"""

from importlib.metadata import PackageNotFoundError, version

from .io import DataFormatError, add_metadata, detect_format, guess_species, load_data
from .normalize import NormalizeParams, run_normalization
from .pipeline import preprocess
from .qc import QCParams, plot_qc, run_qc

try:
    __version__ = version("schubfinder")
except PackageNotFoundError:  # pragma: no cover - running from a source checkout
    __version__ = "0.0.0"

__all__ = [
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
