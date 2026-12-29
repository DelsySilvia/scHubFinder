"""Load single-cell RNA-seq data from any common file format into AnnData.

Every loader returns an :class:`anndata.AnnData` object with

* cells as rows (``obs``) and genes as columns (``var``),
* unique gene names in ``var_names`` and unique cell barcodes in ``obs_names``,
* raw (integer) counts in ``adata.X`` **and** a copy in ``adata.layers["counts"]``.

Nothing here is specific to a tissue, disease or species.
"""

from __future__ import annotations

import gzip
import logging
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = ("h5ad", "10x_h5", "10x_mtx", "loom", "csv", "tsv", "rds")

_TABLE_SUFFIXES = {".csv": "csv", ".tsv": "tsv", ".txt": "tsv"}


class DataFormatError(ValueError):
    """Raised when a file cannot be read or does not contain usable counts."""


def detect_format(path: str | Path) -> str:
    """Guess the file format from a path.

    Returns one of :data:`SUPPORTED_FORMATS`.
    """
    path = Path(path)
    if path.is_dir():
        names = {p.name for p in path.iterdir()}
        if any(n.startswith("matrix.mtx") for n in names):
            return "10x_mtx"
        raise DataFormatError(
            f"Folder {path} does not look like a 10x Genomics output folder "
            "(expected matrix.mtx(.gz), barcodes.tsv(.gz) and features.tsv(.gz) or genes.tsv)."
        )

    suffixes = [s.lower() for s in path.suffixes]
    if suffixes and suffixes[-1] == ".gz":
        suffixes = suffixes[:-1]
    last = suffixes[-1] if suffixes else ""

    if last == ".h5ad":
        return "h5ad"
    if last == ".h5":
        return "10x_h5"
    if last == ".loom":
        return "loom"
    if last == ".rds":
        return "rds"
    if last == ".mtx":
        return "10x_mtx"
    if last in _TABLE_SUFFIXES:
        return _TABLE_SUFFIXES[last]
    raise DataFormatError(
        f"Cannot tell the format of {path.name}. Supported: {', '.join(SUPPORTED_FORMATS)}."
    )


def load_data(
    path: str | Path,
    file_format: str = "auto",
    *,
    genes_as_rows: bool | None = None,
    metadata: str | Path | pd.DataFrame | None = None,
    metadata_index_col: str | int | None = 0,
) -> ad.AnnData:
    """Load a single-cell dataset from disk.

    Parameters
    ----------
    path
        File or folder with the data.
    file_format
        ``"auto"`` (default) to guess from the path, or one of :data:`SUPPORTED_FORMATS`.
    genes_as_rows
        Only for CSV/TSV count tables. ``True`` if rows are genes and columns are cells
        (the usual layout of GEO supplementary tables), ``False`` for the opposite, and
        ``None`` to guess (the longer dimension is assumed to be genes).
    metadata
        Optional per-cell table (CSV/TSV path or DataFrame) whose index matches cell
        barcodes, e.g. with columns for condition, sample/donor and cell type.
    metadata_index_col
        Column of the metadata file that holds the cell barcodes.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No such file or folder: {path}")

    fmt = detect_format(path) if file_format == "auto" else file_format
    if fmt not in SUPPORTED_FORMATS:
        raise DataFormatError(f"Unknown format {fmt!r}. Supported: {', '.join(SUPPORTED_FORMATS)}.")
    logger.info("Reading %s as %s", path, fmt)

    if fmt == "h5ad":
        adata = ad.read_h5ad(path)
    elif fmt == "10x_h5":
        adata = sc.read_10x_h5(path)
    elif fmt == "10x_mtx":
        adata = _read_10x_mtx(path)
    elif fmt == "loom":
        adata = _read_loom(path)
    elif fmt in ("csv", "tsv"):
        adata = _read_table(path, sep="," if fmt == "csv" else "\t", genes_as_rows=genes_as_rows)
    else:  # rds
        raise DataFormatError(
            "Seurat .rds files must first be converted to .h5ad. In R, run:\n"
            "  library(Seurat); library(SeuratDisk)\n"
            "  obj <- readRDS('your_file.rds')\n"
            "  SaveH5Seurat(obj, 'your_file.h5Seurat'); Convert('your_file.h5Seurat', dest = 'h5ad')\n"
            "or use zellkonverter::writeH5AD(as.SingleCellExperiment(obj), 'your_file.h5ad'). "
            "Then load the .h5ad file."
        )

    if metadata is not None:
        adata = add_metadata(adata, metadata, index_col=metadata_index_col)

    return prepare_counts(drop_empty_droplets(adata))


def _read_10x_mtx(path: Path) -> ad.AnnData:
    folder = path if path.is_dir() else path.parent
    # Cell Ranger v3+ writes features.tsv (may include antibody/CRISPR features);
    # v2 writes genes.tsv. Keep only gene expression features when the type is known.
    has_features = any(p.name.startswith("features.tsv") for p in folder.iterdir())
    return sc.read_10x_mtx(folder, var_names="gene_symbols", make_unique=True, gex_only=has_features)


def _read_loom(path: Path) -> ad.AnnData:
    reader = getattr(getattr(ad, "io", None), "read_loom", None) or ad.read_loom
    try:
        return reader(path)
    except ImportError as err:  # pragma: no cover - depends on optional package
        raise DataFormatError(
            "Reading .loom files needs the optional 'loompy' package: pip install 'schubfinder[loom]'"
        ) from err


def _open_text(path: Path):
    return gzip.open(path, "rt") if path.suffix.lower() == ".gz" else open(path)


def _read_table(path: Path, sep: str, genes_as_rows: bool | None) -> ad.AnnData:
    with _open_text(path) as handle:
        df = pd.read_csv(handle, sep=sep, index_col=0)
    if df.empty:
        raise DataFormatError(f"{path.name} contains no data.")
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise DataFormatError(
            f"{path.name} has non-numeric columns ({', '.join(map(str, non_numeric[:5]))}). "
            "A count table must have gene/cell names in the first column and numbers elsewhere."
        )
    if genes_as_rows is None:
        genes_as_rows = df.shape[0] >= df.shape[1]
        logger.info(
            "Guessed that %s are genes (%d x %d table); pass genes_as_rows to override.",
            "rows" if genes_as_rows else "columns",
            *df.shape,
        )
    if genes_as_rows:
        df = df.T
    matrix = sparse.csr_matrix(df.to_numpy(dtype=np.float32))
    adata = ad.AnnData(
        X=matrix,
        obs=pd.DataFrame(index=df.index.astype(str)),
        var=pd.DataFrame(index=df.columns.astype(str)),
    )
    return adata


def add_metadata(
    adata: ad.AnnData,
    metadata: str | Path | pd.DataFrame,
    index_col: str | int | None = 0,
) -> ad.AnnData:
    """Attach a per-cell metadata table to ``adata.obs`` by matching cell barcodes.

    Cells with no metadata row get missing values; a warning reports how many matched.
    """
    if not isinstance(metadata, pd.DataFrame):
        mpath = Path(metadata)
        sep = "," if mpath.name.lower().rstrip(".gz").endswith(".csv") else "\t"
        with _open_text(mpath) as handle:
            metadata = pd.read_csv(handle, sep=sep, index_col=index_col)
    metadata = metadata.copy()
    metadata.index = metadata.index.astype(str)
    matched = adata.obs_names.isin(metadata.index)
    n_matched = int(matched.sum())
    if n_matched == 0:
        raise DataFormatError(
            "None of the cell barcodes in the metadata match the data. "
            f"Example data barcode: {adata.obs_names[0]!r}; example metadata row: {metadata.index[0]!r}."
        )
    if n_matched < adata.n_obs:
        logger.warning("Metadata found for %d of %d cells.", n_matched, adata.n_obs)
    overlap = [c for c in metadata.columns if c in adata.obs.columns]
    if overlap:
        logger.info("Metadata columns %s replace existing columns.", overlap)
    obs = adata.obs.drop(columns=overlap)
    adata.obs = obs.join(metadata.reindex(adata.obs_names))
    return adata


def _looks_like_counts(matrix, n_check: int = 10_000) -> bool:
    """True if the (sampled) non-zero values are non-negative whole numbers."""
    data = matrix.data if sparse.issparse(matrix) else np.asarray(matrix).ravel()
    if data.size == 0:
        return True
    sample = data[:n_check] if data.size > n_check else data
    sample = np.asarray(sample, dtype=np.float64)
    return bool(np.all(sample >= 0) and np.allclose(sample, np.round(sample)))


def drop_empty_droplets(adata: ad.AnnData, min_genes: int = 200, max_barcodes: int = 20_000) -> ad.AnnData:
    """Remove empty droplets from an unfiltered 10x matrix.

    Some studies post Cell Ranger's *raw* matrix: hundreds of thousands of barcodes, most of
    them droplets without a cell. Quality control cannot handle that (the "typical" barcode
    is empty), so when a matrix has more than ``max_barcodes`` barcodes and most of them hold
    fewer than 10 genes, only barcodes with at least ``min_genes`` genes are kept, the usual
    floor for a real cell.
    """
    if adata.n_obs <= max_barcodes:
        return adata
    genes = np.asarray((adata.X > 0).sum(axis=1)).ravel()
    if np.median(genes) >= 10:
        return adata
    keep = genes >= min_genes
    logger.warning("This matrix looks unfiltered (%d barcodes, most of them empty droplets): keeping the "
                   "%d barcodes with at least %d genes.", adata.n_obs, int(keep.sum()), min_genes)
    return adata[keep].copy()


_ENSEMBL = re.compile(r"^ENS[A-Z]*G\d{6,}(\.\d+)?$")
_SYMBOL_COLUMNS = ("gene_symbols", "feature_name", "gene_name", "gene_names", "symbol", "gene_symbol", "name")


def use_gene_symbols(adata: ad.AnnData) -> ad.AnnData:
    """Replace Ensembl gene IDs (ENSG00000163220) with gene names (S100A9).

    Gene names are needed to read results and for the protein network and pathway steps.
    Uses a name column of ``var`` when there is one (as in CELLxGENE files), otherwise, for
    human genes, a table bundled with the tool (GRCh38 and GRCh37 10x Genomics gene lists).
    The IDs are kept in ``var['gene_ids']``; genes without a name keep their ID.
    """
    names = pd.Index(adata.var_names.astype(str))
    if names.str.match(_ENSEMBL).mean() < 0.5:
        return adata
    ids = names.str.replace(r"\.\d+$", "", regex=True)
    symbols = None
    for col in _SYMBOL_COLUMNS:
        if col in adata.var and not pd.Index(adata.var[col].astype(str)).str.match(_ENSEMBL).all():
            symbols = adata.var[col].astype(str).to_numpy()
            source = f"var['{col}']"
            break
    if symbols is None:
        if not ids.str.startswith("ENSG").any():
            logger.warning("Gene IDs are not human Ensembl IDs; keeping them as they are.")
            return adata
        from importlib.resources import files

        table = pd.read_csv(files("schubfinder").joinpath("resources/ensembl_to_symbol_human.tsv.gz"),
                            sep="\t", compression="gzip").set_index("ensembl_id")["symbol"]
        symbols = ids.map(table).to_numpy()
        source = "the bundled human gene table"
    symbols = pd.Series(symbols, index=range(len(ids)))
    missing = symbols.isna() | symbols.isin(["", "nan", "None"])
    symbols[missing] = np.asarray(ids)[missing.to_numpy()]
    adata.var["gene_ids"] = np.asarray(ids)
    adata.var_names = symbols.astype(str).to_numpy()
    adata.var_names_make_unique()
    logger.info("Replaced Ensembl IDs with gene names from %s (%d of %d genes named).",
                source, int((~missing).sum()), len(ids))
    return adata


def prepare_counts(adata: ad.AnnData) -> ad.AnnData:
    """Make names unique and make sure raw counts are in ``X`` and ``layers['counts']``.

    Looks for counts in ``layers['counts']``, ``layers['raw_counts']``, ``.raw`` and ``X``
    (in that order). Raises :class:`DataFormatError` if none look like raw counts, because
    quality control, pseudobulk testing and count-based models need raw counts.
    """
    adata.var_names_make_unique()
    adata.obs_names_make_unique()

    candidates: list[tuple[str, object]] = []
    for key in ("counts", "raw_counts"):
        if key in adata.layers:
            candidates.append((f"layers['{key}']", adata.layers[key]))
    if adata.raw is not None and adata.raw.shape[1] == adata.n_vars and list(adata.raw.var_names) == list(
        adata.var_names
    ):
        candidates.append((".raw", adata.raw.X))
    candidates.append(("X", adata.X))

    for where, matrix in candidates:
        if _looks_like_counts(matrix):
            counts = sparse.csr_matrix(matrix, dtype=np.float32)
            adata.X = counts
            adata.layers["counts"] = counts.copy()
            adata.uns.setdefault("schubfinder", {})["counts_source"] = where
            logger.info("Using raw counts from %s", where)
            return use_gene_symbols(adata)

    raise DataFormatError(
        "This dataset does not contain raw counts (whole numbers) in X, layers['counts'] or .raw. "
        "It looks already normalized. Please provide the raw count matrix, for example the "
        "10x 'filtered_feature_bc_matrix' output or the counts deposited on GEO."
    )


def guess_species(var_names) -> str:
    """Guess ``"human"`` or ``"mouse"`` from gene symbol capitalisation.

    Human symbols are upper case (``ACTB``, ``MT-CO1``); mouse symbols are title case
    (``Actb``, ``mt-Co1``). Returns ``"unknown"`` when gene IDs rather than symbols are used.
    """
    names = pd.Index(var_names).astype(str)
    letters = names[names.str.contains(r"[A-Za-z]", regex=True)]
    letters = letters[~letters.str.upper().str.startswith(("ENS", "LOC"))]
    if len(letters) < 10:
        return "unknown"
    upper = (letters == letters.str.upper()).mean()
    title = (letters.str[0].str.isupper() & (letters.str[1:] == letters.str[1:].str.lower())).mean()
    if upper > 0.6:
        return "human"
    if title > 0.6:
        return "mouse"
    return "unknown"


def check_single_cell(adata: ad.AnnData, max_median_counts: float = 500_000, min_cells: int = 50,
                      min_genes: int = 200) -> None:
    """Stop early, with a clear message, when the data look like bulk RNA-seq.

    Bulk RNA-seq has one column of counts per sample (millions of reads each) instead of many
    cells (usually under 100,000 counts each), so the single-cell steps (cell QC, clustering,
    pseudobulk over cells) cannot work on it.
    """
    import numpy as np

    totals = np.asarray(adata.X.sum(axis=1)).ravel()
    median = float(np.median(totals)) if len(totals) else 0.0
    hint = ("This tool needs single-cell RNA-seq (many cells per sample). For bulk RNA-seq "
            "(one count column per sample) use a bulk method such as DESeq2 directly.")
    if adata.n_obs < min_cells or median > max_median_counts:
        raise DataFormatError(
            f"This looks like bulk RNA-seq, not single-cell: {adata.n_obs} columns of data with a "
            f"median of {median:,.0f} counts each (single cells usually have under 100,000). {hint}")
    if adata.n_vars < min_genes:
        raise DataFormatError(
            f"Only {adata.n_vars} genes were found for {adata.n_obs} cells. If this is a bulk "
            f"table (genes in rows, samples in columns), it may have been read the wrong way "
            f"round. {hint}")
