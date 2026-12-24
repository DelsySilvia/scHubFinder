"""Load a single-cell study straight from NCBI GEO by its series accession (GSE...).

1. :func:`fetch_series` reads the series' description from GEO: every sample (GSM) with its
   title, source, characteristics and supplementary files.
2. :func:`suggest_groups` proposes which samples are cases and which are controls, from the
   characteristics or, failing that, from the sample titles, with a confidence level and a
   plain-language reason. The user can accept or change the proposal.
3. :func:`load_samples` downloads the chosen samples' count files (10x matrix folders, 10x
   ``.h5``, ``.h5ad`` or count tables), reads each one and combines them into one AnnData
   with the sample's GEO accession, title, characteristics and group in ``obs``.

GEO is asked politely: requests are spaced (NCBI asks for at most 3 per second) and every
file is cached on disk, so a second run downloads nothing.
"""

from __future__ import annotations

import gzip
import logging
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

GEO_TEXT_URL = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
USER_AGENT = "scHubFinder (https://github.com/delsysilvia/schubfinder)"
_MIN_INTERVAL = 0.4  # seconds between requests to NCBI
_last_request = [0.0]

_GSE = re.compile(r"^GSE\d+$")
_CONTROL = re.compile(
    r"^(healthy|control|ctrl|normal|hc|hd|hv|nc|wt|wild[ _-]?type|unaffected|uninfected|untreated|mock|vehicle|"
    r"baseline|non[ _-]?(disease|diseased|infected|tumou?r)|sham|naive|placebo|dmso|pbs)(\b|_|\d|$)",
    re.I,
)
_CONDITION_TAGS = ("disease", "status", "condition", "diagnosis", "group", "treatment", "state", "phenotype",
                   "infection", "stimulation", "case", "cohort", "agent", "genotype", "patient type")
_NON_CONDITION_TAGS = ("tissue", "cell type", "celltype", "organism", "sex", "gender", "age", "batch", "library",
                       "platform", "strain", "cell line", "chemistry", "instrument", "lane", "time", "weeks",
                       " id", "experiment", "run", "date")
_POOLED = re.compile(r"pool|cellplex|hashtag|multiplex|hto|cmo", re.I)


class GEOError(RuntimeError):
    """Raised when a GEO series cannot be read or its samples cannot be loaded."""


@dataclass
class GEOSeries:
    accession: str
    title: str
    summary: str
    samples: pd.DataFrame
    """One row per GSM: title, source_name, organism, characteristics (one column each,
    prefixed ``ch:``), library_strategy and supplementary files (list)."""
    series_files: list[str] = field(default_factory=list)


# ----------------------------------------------------------------- talking to GEO

def _get(url: str, params: dict | None = None, stream: bool = False, timeout: int = 120):
    import requests

    wait = _MIN_INTERVAL - (time.monotonic() - _last_request[0])
    if wait > 0:
        time.sleep(wait)
    try:
        response = requests.get(url, params=params, timeout=timeout, stream=stream,
                                headers={"User-Agent": USER_AGENT})
    finally:
        _last_request[0] = time.monotonic()
    response.raise_for_status()
    return response


def _https(link: str) -> str:
    return re.sub(r"^ftp://", "https://", link.strip())


def parse_soft(text: str) -> tuple[dict, list[dict]]:
    """Parse GEO SOFT text into (series fields, list of sample dicts)."""
    series: dict = {}
    samples: list[dict] = []
    current = None
    for line in text.splitlines():
        if line.startswith("^SERIES"):
            current = series
        elif line.startswith("^SAMPLE"):
            current = {"accession": line.split("=", 1)[1].strip()}
            samples.append(current)
        elif line.startswith("^"):
            current = None
        elif line.startswith("!") and current is not None and " = " in line:
            key, value = line[1:].split(" = ", 1)
            current.setdefault(key, []).append(value.strip())
    return series, samples


def _sample_table(samples: list[dict]) -> pd.DataFrame:
    rows = []
    for s in samples:
        row = {
            "accession": s["accession"],
            "title": (s.get("Sample_title") or [""])[0],
            "source_name": (s.get("Sample_source_name_ch1") or [""])[0],
            "organism": (s.get("Sample_organism_ch1") or [""])[0],
            "library_strategy": (s.get("Sample_library_strategy") or [""])[0],
        }
        for ch in s.get("Sample_characteristics_ch1", []):
            tag, _, value = ch.partition(": ")
            if not value:
                tag, value = "characteristic", tag
            row[f"ch:{tag.strip().lower()}"] = value.strip()
        files = [_https(v) for k, vals in s.items() if k.startswith("Sample_supplementary_file") for v in vals]
        row["files"] = [f for f in files if f and f.upper() != "NONE"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("accession") if rows else pd.DataFrame()


def fetch_series(accession: str) -> GEOSeries:
    """Read a GEO series' description and its samples (one request for the series, one for
    its samples)."""
    acc = accession.strip().upper()
    if not _GSE.match(acc):
        raise GEOError(f"{accession!r} is not a GEO series accession (it should look like GSE123456).")
    try:
        series_text = _get(GEO_TEXT_URL, {"acc": acc, "targ": "self", "form": "text", "view": "brief"}).text
        sample_text = _get(GEO_TEXT_URL, {"acc": acc, "targ": "gsm", "form": "text", "view": "brief"}).text
    except Exception as err:  # noqa: BLE001
        raise GEOError(f"Could not reach GEO for {acc}: {err}") from err
    series, _ = parse_soft(series_text)
    _, samples = parse_soft(sample_text)
    if not series and not samples:
        raise GEOError(f"GEO has no public series {acc}.")
    table = _sample_table(samples)
    if table.empty:
        raise GEOError(f"{acc} lists no samples.")
    series_files = [_https(v) for k, vals in series.items() if k.startswith("Series_supplementary_file")
                    for v in vals]
    table["files"] = add_shared_gene_file(table["files"], series_files)
    return GEOSeries(
        accession=acc,
        title=(series.get("Series_title") or [""])[0],
        summary=(series.get("Series_summary") or [""])[0],
        samples=table,
        series_files=series_files,
    )


def add_shared_gene_file(files: pd.Series, series_files: list[str]) -> pd.Series:
    """Some studies post each sample's barcodes and matrix but one gene list for the whole
    study (for example GSE135779_genes.tsv.gz). Give that list to every such sample."""
    shared = classify_files(series_files).get("features", [])
    if len(shared) != 1:
        return files

    def complete(links):
        kinds = classify_files(links)
        if {"barcodes", "matrix"} <= set(kinds) and "features" not in kinds:
            return list(links) + shared
        return links

    return files.map(complete)


# ----------------------------------------------------------------- automatic grouping

@dataclass
class GroupSuggestion:
    groups: pd.Series
    """GSM -> group label (NaN for samples left out)."""
    source: str
    """Where the groups came from, e.g. 'characteristic "disease state"' or 'sample titles'."""
    reference: str | None
    """The group that looks like the control, if any."""
    confidence: str
    """'high', 'medium' or 'low'."""
    reason: str
    """Plain-language explanation, including any caution."""
    alternatives: list[str] = field(default_factory=list)


def title_group(title: str) -> str:
    """A sample title with replicate numbers and words removed: 'healthy2' -> 'healthy',
    'Preeclampsia 1' -> 'preeclampsia', 'WT_rep3' -> 'wt'."""
    t = re.sub(r"[_\-#.,;:()]+", " ", title.lower())
    t = re.sub(r"\b(rep|replicate|sample|donor|subject|run|batch|lane|s)\s*[-_#]?\s*\d+\b", " ", t)
    t = re.sub(r"\d+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _score(tag: str, values: pd.Series) -> tuple[float, str | None]:
    levels = values.dropna().unique()
    n = values.notna().sum()
    if len(levels) < 2 or len(levels) >= n:
        return -np.inf, None
    tag_l = tag.lower()
    score = 0.0
    if any(k in tag_l for k in _CONDITION_TAGS):
        score += 3
    if any(k in tag_l for k in _NON_CONDITION_TAGS):
        score -= 2
    controls = [lv for lv in levels if _CONTROL.match(str(lv).strip())]
    if controls:
        score += 3
    if len(levels) == 2:
        score += 1
    if values.value_counts().min() >= 2:
        score += 1
    return score, (controls[0] if len(controls) == 1 else None)


def suggest_groups(samples: pd.DataFrame) -> GroupSuggestion:
    """Propose case/control groups for GEO samples.

    Looks at every characteristic and at the sample titles (with replicate numbers removed)
    and picks the field that looks most like a condition: its name mentions disease,
    status, condition, group or treatment; one of its values reads like a control
    (healthy, control, normal, WT, mock, ...); it splits the samples into a few groups of
    two or more. The result always needs a human look; ``confidence`` and ``reason`` say how
    sure the guess is.
    """
    candidates: dict[str, pd.Series] = {}
    for col in samples.columns:
        if col.startswith("ch:"):
            candidates[f'characteristic "{col[3:]}"'] = samples[col].astype("string").str.strip()
    candidates["sample titles"] = samples["title"].map(title_group).replace("", pd.NA)
    if "source_name" in samples:
        candidates['source name'] = samples["source_name"].astype("string").str.strip()

    scored = []
    for name, values in candidates.items():
        tag = name.split('"')[1] if '"' in name else name
        if name == "sample titles":
            tag = "group"  # titles are a common place for the condition when nothing else is filled in
        s, ref = _score(tag, values)
        if np.isfinite(s):
            scored.append((s, name, values, ref))
    pooled = samples["title"].astype(str).str.contains(_POOLED).any()
    pool_note = (" Some samples look like pools of several people (multiplexed libraries); the tool cannot "
                 "split a pool into its donors, so those samples cannot be compared person by person.") if pooled else ""
    if not scored:
        return GroupSuggestion(pd.Series(pd.NA, index=samples.index, dtype="string"), "nothing", None, "low",
                               "No characteristic or title splits the samples into groups. Please enter the "
                               "group of each sample yourself." + pool_note)

    scored.sort(key=lambda t: t[0], reverse=True)
    best_score, name, values, ref = scored[0]
    counts = values.value_counts()
    small = counts[counts < 2]
    if best_score >= 6 and small.empty and not pooled:
        confidence = "high"
    elif best_score >= 3:
        confidence = "medium"
    else:
        confidence = "low"
    reason = f"Groups taken from the {name}: " + ", ".join(f"{k} ({v} samples)" for k, v in counts.items()) + "."
    if ref:
        reason += f" '{ref}' looks like the control group."
    else:
        reason += " No group name reads clearly as a control, so please choose it."
    if not small.empty:
        reason += (" " + ", ".join(map(str, small.index)) + " has only one sample: tests between groups need at least "
                   "2, better 3, samples per group.")
    if confidence != "high":
        reason += " Please check the groups before running."
    reason += pool_note
    alternatives = [n for _, n, _, _ in scored[1:4]]
    return GroupSuggestion(values, name, ref, confidence, reason, alternatives)


# ----------------------------------------------------------------- downloading and reading

_KINDS = (
    ("barcodes", re.compile(r"barcodes\.tsv(\.gz)?$", re.I)),
    ("features", re.compile(r"(features|genes)\.tsv(\.gz)?$", re.I)),
    ("matrix", re.compile(r"matrix\.mtx(\.gz)?$", re.I)),
    ("h5", re.compile(r"\.h5$", re.I)),
    ("h5ad", re.compile(r"\.h5ad(\.gz)?$", re.I)),
    ("table", re.compile(r"\.(csv|tsv|txt)(\.gz)?$", re.I)),
)


def classify_files(links: list[str]) -> dict[str, list[str]]:
    """Sort a sample's supplementary files by kind (barcodes, features, matrix, h5, h5ad, table)."""
    kinds: dict[str, list[str]] = {}
    for link in links:
        name = link.rsplit("/", 1)[-1]
        for kind, pattern in _KINDS:
            if pattern.search(name):
                kinds.setdefault(kind, []).append(link)
                break
    return kinds


def describe_sample_files(links: list[str]) -> str:
    """How the sample's counts would be read, in a few words (or why they cannot be)."""
    k = classify_files(links)
    if {"barcodes", "features", "matrix"} <= set(k):
        return "10x matrix folder"
    if "h5" in k:
        return "10x .h5 file"
    if "h5ad" in k:
        return ".h5ad file"
    if "table" in k:
        return "count table" if len(k["table"]) == 1 else "several tables (unclear)"
    return "no readable count file"


def default_cache_dir() -> Path:
    return Path.home() / ".cache" / "schubfinder" / "geo"


def download(link: str, folder: Path, max_bytes: int = 10 * 1024**3) -> Path:
    """Download one GEO file into ``folder`` (kept if already there)."""
    folder.mkdir(parents=True, exist_ok=True)
    name = link.rsplit("/", 1)[-1]
    if not re.fullmatch(r"[A-Za-z0-9._+-]+", name):
        raise GEOError(f"Unexpected file name from GEO: {name!r}")
    path = folder / name
    if path.exists() and path.stat().st_size > 0:
        return path
    tmp = path.with_suffix(path.suffix + ".part")
    response = _get(link, stream=True, timeout=600)
    size = 0
    with open(tmp, "wb") as fh:
        for chunk in response.iter_content(1 << 20):
            size += len(chunk)
            if size > max_bytes:
                fh.close()
                tmp.unlink(missing_ok=True)
                raise GEOError(f"{name} is larger than {max_bytes / 1e9:.0f} GB.")
            fh.write(chunk)
    tmp.rename(path)
    return path


def _check_sparse(adata: ad.AnnData) -> None:
    """Refuse a matrix whose stored positions do not fit its shape (a damaged or hostile file)."""
    from scipy import sparse

    x = adata.X
    if sparse.issparse(x):
        ptr, idx = x.indptr, x.indices
        limit = x.shape[1] if sparse.isspmatrix_csr(x) else x.shape[0]
        if not ((ptr[1:] >= ptr[:-1]).all() and (len(idx) == 0 or (idx.min() >= 0 and idx.max() < limit))):
            raise GEOError("A downloaded matrix is damaged (its positions do not fit its size).")


def _write_features(src: Path, dest: Path) -> None:
    """Write a 10x gene list in the current 3-column layout (id, name, type). Older studies
    post a 2-column ``genes.tsv`` (id, name), which is given the type 'Gene Expression'."""
    opener = gzip.open if src.suffix == ".gz" else open
    with opener(src, "rt") as fin, gzip.open(dest, "wt") as fout:
        for line in fin:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 1:
                parts = [parts[0], parts[0]]
            if len(parts) == 2:
                parts.append("Gene Expression")
            fout.write("\t".join(parts) + "\n")


def read_sample(gsm: str, links: list[str], cache_dir: Path) -> ad.AnnData:
    """Download and read one sample's count files."""
    from .io import load_data

    kinds = classify_files(links)
    folder = cache_dir / gsm
    if {"barcodes", "features", "matrix"} <= set(kinds):
        tenx = folder / "10x"
        tenx.mkdir(parents=True, exist_ok=True)
        for kind, std in (("barcodes", "barcodes.tsv"), ("features", "features.tsv"), ("matrix", "matrix.mtx")):
            link = kinds[kind][0]
            # a study-wide file is downloaded once and shared by all samples
            src = download(link, cache_dir / "series" if "/geo/series/" in link else folder)
            dest = tenx / (std + ".gz")
            if not dest.exists():
                if kind == "features":
                    _write_features(src, dest)
                elif src.suffix == ".gz":
                    shutil.copyfile(src, dest)
                else:
                    with open(src, "rb") as fin, gzip.open(dest, "wb") as fout:
                        shutil.copyfileobj(fin, fout)
        adata = load_data(tenx)
    elif "h5" in kinds:
        h5 = sorted(kinds["h5"], key=lambda u: ("filtered" not in u.lower(), u))[0]
        adata = load_data(download(h5, folder))
    elif "h5ad" in kinds:
        path = download(kinds["h5ad"][0], folder)
        if path.suffix == ".gz":
            out = path.with_suffix("")
            if not out.exists():
                with gzip.open(path, "rb") as fin, open(out, "wb") as fout:
                    shutil.copyfileobj(fin, fout)
            path = out
        adata = load_data(path)
    elif "table" in kinds and len(kinds["table"]) == 1:
        adata = load_data(download(kinds["table"][0], folder))
    else:
        raise GEOError(f"{gsm}: no count file this tool can read ({describe_sample_files(links)}).")
    _check_sparse(adata)
    from .io import drop_empty_droplets

    return drop_empty_droplets(adata)


def load_samples(
    series: GEOSeries,
    samples: list[str] | None = None,
    groups: pd.Series | dict | None = None,
    group_key: str = "condition",
    cache_dir: str | Path | None = None,
    progress=None,
) -> ad.AnnData:
    """Download, read and combine the chosen samples into one AnnData.

    ``obs`` gets ``geo_sample`` (the GSM, used as the sample/donor column), ``geo_title``,
    every characteristic (``ch:`` columns, prefix removed) and, if ``groups`` is given,
    ``group_key`` with each sample's group. Cell names become ``GSM..._barcode``. Only
    genes present in every sample are kept.
    """
    cache = Path(cache_dir) if cache_dir else default_cache_dir() / series.accession
    table = series.samples
    chosen = list(samples) if samples is not None else list(table.index)
    missing = [s for s in chosen if s not in table.index]
    if missing:
        raise GEOError(f"Not in {series.accession}: {', '.join(missing)}")
    groups = pd.Series(groups) if groups is not None else None
    parts = []
    for i, gsm in enumerate(chosen, 1):
        if progress:
            progress(i, len(chosen), gsm)
        row = table.loc[gsm]
        a = read_sample(gsm, list(row["files"]), cache)
        a.obs_names = [f"{gsm}_{b}" for b in a.obs_names]
        a.obs["geo_sample"] = gsm
        a.obs["geo_title"] = row["title"]
        for col in table.columns:
            if col.startswith("ch:") and pd.notna(row[col]):
                a.obs[re.sub(r"[/\\]", "_", col[3:])] = str(row[col])  # "/" is not allowed in .h5ad keys
        if groups is not None:
            a.obs[group_key] = str(groups.get(gsm)) if pd.notna(groups.get(gsm)) else pd.NA
        parts.append(a)
        logger.info("%s: %d cells x %d genes", gsm, a.n_obs, a.n_vars)
    if not parts:
        raise GEOError("No samples chosen.")
    combined = ad.concat(parts, join="inner", merge="same", index_unique=None)
    for col in combined.obs.columns:
        if combined.obs[col].dtype == object:
            combined.obs[col] = combined.obs[col].astype("category")
    combined.uns["schubfinder"] = {"geo": {"accession": series.accession, "samples": chosen,
                                           "title": series.title}}
    if combined.n_vars < 0.5 * min(p.n_vars for p in parts):
        logger.warning("Only %d genes are shared by all samples; check that they use the same gene names.",
                       combined.n_vars)
    from .io import prepare_counts

    return prepare_counts(combined)
