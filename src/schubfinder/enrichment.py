"""Pathway and gene-set enrichment.

* Over-representation (hypergeometric):
  p = sum_{i >= k} C(K, i) C(N - K, n - i) / C(N, n)
  with N background genes (all genes tested), K in the pathway, n in our list, k overlap.
* Gene set enrichment analysis (GSEA, pre-ranked, via GSEApy) on the full ranked list of
  the differential expression step, which also detects pathways shifted by many small
  changes.

Gene sets come from a local GMT file, a Python dict, or Enrichr libraries (for example
MSigDB Hallmark, Reactome, GO Biological Process), which GSEApy downloads and which are
cached on disk.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .de import bh_adjust

logger = logging.getLogger(__name__)

DEFAULT_LIBRARIES = ("MSigDB_Hallmark", "Reactome", "GO_Biological_Process")


def read_gmt(path: str | Path) -> dict[str, list[str]]:
    """Read a GMT file (name, description, genes... per line)."""
    sets = {}
    for line in Path(path).read_text().splitlines():
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 3:
            sets[parts[0]] = [g for g in parts[2:] if g]
    return sets


def _latest_library(prefix: str, organism: str) -> str | None:
    """Newest Enrichr library whose name starts with ``prefix`` (e.g. Reactome -> Reactome_2022)."""
    import gseapy

    names = gseapy.get_library_name(organism=organism)
    matches = sorted(n for n in names if n.lower().startswith(prefix.lower()))
    if not matches:
        return None
    exact = [n for n in matches if n.lower() == prefix.lower()]
    return exact[0] if exact else matches[-1]


def load_gene_sets(
    sources=DEFAULT_LIBRARIES,
    organism: str = "human",
    cache_dir: str | Path | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Load gene-set libraries: GMT paths, dicts or Enrichr library names (or prefixes).

    Returns {library name: {set name: genes}}. Enrichr downloads are cached as JSON.
    """
    import gseapy

    cache = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "schubfinder" / "genesets"
    libraries = {}
    for src in sources:
        if isinstance(src, dict):
            libraries["custom"] = {k: list(v) for k, v in src.items()}
            continue
        path = Path(str(src))
        if path.suffix.lower() == ".gmt" and path.exists():
            libraries[path.stem] = read_gmt(path)
            continue
        org = "Mouse" if organism == "mouse" else "Human"
        cached = sorted(cache.glob(f"{org}_{src}*.json"))
        if cached:
            libraries[cached[-1].stem.split("_", 1)[1]] = json.loads(cached[-1].read_text())
            continue
        name = _latest_library(str(src), org)
        if name is None:
            logger.warning("No Enrichr library matches %r; skipping it.", src)
            continue
        sets = gseapy.get_library(name=name, organism=org)
        cache.mkdir(parents=True, exist_ok=True)
        (cache / f"{org}_{name}.json").write_text(json.dumps(sets))
        libraries[name] = sets
    return libraries


def over_representation(
    genes,
    gene_sets: dict[str, list[str]],
    background,
    min_size: int = 5,
    max_size: int = 500,
) -> pd.DataFrame:
    """Hypergeometric over-representation test of ``genes`` against ``gene_sets``.

    Gene-name matching ignores case. Sets are restricted to the background first and kept
    only if their size is within [min_size, max_size].
    """
    bg = {str(g).upper() for g in background}
    query = {str(g).upper() for g in genes} & bg
    n_bg, n_query = len(bg), len(query)
    rows = []
    for name, members in gene_sets.items():
        s = {str(g).upper() for g in members} & bg
        if not (min_size <= len(s) <= max_size):
            continue
        overlap = query & s
        k = len(overlap)
        if k == 0:
            continue
        p = stats.hypergeom.sf(k - 1, n_bg, len(s), n_query)
        expected = n_query * len(s) / n_bg
        rows.append({"term": name, "overlap": k, "set_size": len(s), "query_size": n_query,
                     "fold_enrichment": k / expected if expected else np.nan, "p_value": p,
                     "genes": ", ".join(sorted(overlap))})
    df = pd.DataFrame(rows, columns=["term", "overlap", "set_size", "query_size", "fold_enrichment", "p_value", "genes"])
    df["p_adj"] = bh_adjust(df["p_value"]) if len(df) else []
    return df.sort_values("p_value").reset_index(drop=True)


def gsea_prerank(
    ranking: pd.Series,
    gene_sets: dict[str, list[str]],
    min_size: int = 10,
    max_size: int = 500,
    permutations: int = 1000,
    seed: int = 0,
    threads: int = 1,
) -> pd.DataFrame:
    """Pre-ranked GSEA (GSEApy) on a gene -> score series (higher = more up in disease)."""
    import gseapy

    rnk = ranking.dropna()
    rnk = rnk[~rnk.index.duplicated()].sort_values(ascending=False)
    # Upper-case both sides so human and mouse symbols match the gene sets.
    rnk.index = rnk.index.astype(str).str.upper()
    rnk = rnk[~rnk.index.duplicated()]
    sets = {k: [str(g).upper() for g in v] for k, v in gene_sets.items()}
    res = gseapy.prerank(rnk=rnk, gene_sets=sets, min_size=min_size, max_size=max_size,
                         permutation_num=permutations, seed=seed, threads=threads, outdir=None,
                         verbose=False, no_plot=True)
    df = res.res2d.rename(columns={"Term": "term", "ES": "es", "NES": "nes", "NOM p-val": "p_value",
                                   "FDR q-val": "fdr", "Lead_genes": "leading_edge"})
    keep = [c for c in ("term", "es", "nes", "p_value", "fdr", "leading_edge") if c in df.columns]
    df = df[keep].copy()
    for c in ("es", "nes", "p_value", "fdr"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["leading_edge"] = df["leading_edge"].astype(str).str.replace(";", ", ")
    return df.sort_values("p_value").reset_index(drop=True)


def ranking_metric(de_cell: pd.DataFrame) -> pd.Series:
    """Signed ranking for GSEA: the Wald statistic if present, else sign(log2FC) * -log10(p)."""
    df = de_cell.drop_duplicates("gene").set_index("gene")
    if "stat" in df and df["stat"].notna().any():
        return df["stat"].astype(float)
    p = df["p_value"].clip(lower=1e-300).astype(float)
    return np.sign(df["log2_fold_change"].astype(float)) * -np.log10(p)


def enrich_cell_types(
    de: pd.DataFrame,
    biomarkers: pd.DataFrame,
    libraries: dict[str, dict[str, list[str]]],
    alpha: float = 0.05,
    run_gsea: bool = True,
    permutations: int = 1000,
    seed: int = 0,
    exclude_technical: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ORA of significant up- and down-regulated genes and GSEA of the full ranking, for
    every cell type and comparison. Returns (ORA table, GSEA table).

    With ``exclude_technical`` (default), mitochondrial, ribosomal protein and haemoglobin
    genes are removed from the gene lists, the background and the ranking first
    (:func:`schubfinder.qc.technical_genes`); otherwise translation and respiration terms
    driven by those genes tend to top every list.
    """
    if exclude_technical and len(de):
        from .qc import technical_genes

        de = de[~technical_genes(de["gene"]).to_numpy()]
    ora_rows, gsea_rows = [], []
    for (cell_type, comparison), sub in de.groupby(["cell_type", "comparison"], observed=True):
        background = sub["gene"].unique()
        sig = sub[sub["p_adj"] < alpha]
        for lib_name, sets in libraries.items():
            for direction, genes in (("up", sig[sig["log2_fold_change"] > 0]["gene"]),
                                     ("down", sig[sig["log2_fold_change"] < 0]["gene"])):
                if len(genes) < 3:
                    continue
                res = over_representation(genes, sets, background)
                if len(res):
                    res.insert(0, "direction", direction)
                    res.insert(0, "library", lib_name)
                    res.insert(0, "comparison", comparison)
                    res.insert(0, "cell_type", cell_type)
                    ora_rows.append(res)
            if run_gsea and len(sub) >= 50:
                try:
                    res = gsea_prerank(ranking_metric(sub), sets, permutations=permutations, seed=seed)
                except Exception as err:  # noqa: BLE001 - GSEA can fail when no set passes size filters
                    logger.warning("GSEA failed for %s / %s: %s", cell_type, lib_name, err)
                    continue
                res.insert(0, "library", lib_name)
                res.insert(0, "comparison", comparison)
                res.insert(0, "cell_type", cell_type)
                gsea_rows.append(res)
    ora = pd.concat(ora_rows, ignore_index=True) if ora_rows else pd.DataFrame()
    gsea = pd.concat(gsea_rows, ignore_index=True) if gsea_rows else pd.DataFrame()
    return ora, gsea
