"""Benchmark part 2: hub genes (STRING protein network) and pathways (Enrichr gene sets).

These steps need string-db.org and maayanlab.cloud, which the machine that ran part 1
(run_benchmark.py) cannot reach, so they run in GitHub Actions
(.github/workflows/benchmark-interpret.yml) on the saved biomarker results.

Design fixed before the run (24 Dec 2026):
* Inputs: each study's biomarker results from part 1, slimmed to the columns the
  interpret step reads (``pack``), in benchmarks/interpret_inputs/STUDY/.
* scHubFinder defaults (STRING combined score >= 700, MSigDB Hallmark, Reactome and GO
  Biological Process), except 100 GSEA permutations instead of 1000 to bound run time.
* Hub genes: each gene's best hub rank over cell types, as a share of the genes in that
  cell type's network (0 = most central). Scored against the same Open Targets lists as
  part 1: known genes among the top 50 hub genes, the fold over the share of known genes
  among all genes that entered a network (what random picking from those genes gives),
  and the AUROC over those genes. For comparison, the same genes ranked by their best
  biomarker score alone, so the table shows what the network ranking adds.
* Pathways: no reference list exists, so they are reported, not scored: the most
  significant terms over all cell types.

Run 1 (24 Dec 2026, the design above) kept every gene. Its hub lists were led by ribosomal,
mitochondrial and other housekeeping genes and its top pathways were translation terms, so
the tool now leaves mitochondrial, ribosomal protein and haemoglobin genes out of both
steps by default (schubfinder.qc.technical_genes). Run 2 repeats the same design with that
default. This change was made after seeing run 1, so both runs are reported
(results/STUDY/interpret_run1_with_technical_genes.json and the annotations of run 2).

Usage:
  python interpret_benchmark.py pack PART1_OUT_DIR STUDY DEST_DIR
  python interpret_benchmark.py run STUDY INPUT_DIR WORK_DIR TRUTH_FILE   (TRUTH_FILE may be "none")
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

DE_COLS = ["gene", "cell_type", "comparison", "log2_fold_change", "stat", "p_value", "p_adj",
           "biomarker_score", "direction"]
MODULE_GENE_COLS = ["cell_type", "gene", "module", "kME", "hub_rank"]


def pack(part1_dir: str, study: str, dest: str) -> None:
    src, out = Path(part1_dir) / study, Path(dest) / study
    out.mkdir(parents=True, exist_ok=True)
    de = pd.read_csv(src / "de_results.csv", usecols=DE_COLS)
    de.to_csv(out / "de_results.csv.gz", index=False, float_format="%.5g")
    pd.read_csv(src / "biomarkers.csv").to_csv(out / "biomarkers.csv.gz", index=False, float_format="%.5g")
    pd.read_csv(src / "modules.csv").to_csv(out / "modules.csv.gz", index=False, float_format="%.5g")
    mg = pd.read_csv(src / "module_genes.csv", usecols=MODULE_GENE_COLS)
    mg.to_csv(out / "module_genes.csv.gz", index=False, float_format="%.5g")
    shutil.copy(src / "run_parameters.json", out / "run_parameters.json")


def _auroc(scores: pd.Series, positives: set[str]) -> float:
    from sklearn.metrics import roc_auc_score

    y = scores.index.isin(list(positives))
    return float(roc_auc_score(y, scores.values)) if 0 < y.sum() < len(y) else float("nan")


def _score(ranking: pd.Series, known: set[str]) -> dict:
    """ranking: larger = better, over the genes that entered a network."""
    ranking = ranking.sort_values(ascending=False)
    k = known & set(ranking.index)
    base = len(k) / len(ranking)
    top = sorted(set(ranking.index[:50]) & k)
    return {"known_genes_in_networks": len(k), "random_share": base, "top50_hits": len(top),
            "top50_fold": (len(top) / 50) / base if base else float("nan"),
            "auroc": _auroc(ranking, k), "top50_hit_genes": ", ".join(top)}


def run(study: str, input_dir: str, work_dir: str, truth_file: str) -> None:
    from schubfinder.pipeline import interpret

    work = Path(work_dir) / study
    work.mkdir(parents=True, exist_ok=True)
    for f in (Path(input_dir) / study).iterdir():
        target = work / f.name.removesuffix(".gz")
        if f.suffix == ".gz":
            pd.read_csv(f).to_csv(target, index=False)
        else:
            shutil.copy(f, target)
    t0 = time.time()
    files = interpret(work, gsea_permutations=100, report=False)
    minutes = round((time.time() - t0) / 60, 1)

    result: dict = {"study": study, "minutes_interpret": minutes, "outputs": sorted(files)}
    truth = {}
    if truth_file != "none":  # studies without a reference list are reported, not scored
        ot = pd.read_csv(truth_file)
        truth = {"expression_top100": set(ot.sort_values("rna_expression", ascending=False)["gene"].head(100)),
                 "overall_top100": set(ot.sort_values("overall", ascending=False)["gene"].head(100))}
    if "hub_genes" in files:
        hubs = pd.read_csv(files["hub_genes"])
        size = hubs.groupby("cell_type")["gene"].transform("size")
        hubs["hub_share"] = (hubs["hub_rank"] - 1) / size
        best_hub = 1 - hubs.groupby("gene")["hub_share"].min()
        de = pd.read_csv(work / "de_results.csv")
        bio = de.groupby("gene")["biomarker_score"].max().reindex(best_hub.index)
        result["cell_types_with_network"] = int(hubs["cell_type"].nunique())
        result["genes_in_networks"] = int(len(best_hub))
        result["hub_ranking"] = {n: _score(best_hub, k) for n, k in truth.items()}
        result["biomarker_score_same_genes"] = {n: _score(bio.dropna(), k) for n, k in truth.items()}
        result["top20_hub_genes"] = list(best_hub.sort_values(ascending=False).index[:20])
    if "enrichment_ora" in files:
        ora = pd.read_csv(files["enrichment_ora"])
        q = next(c for c in ("Adjusted P-value", "p_adj", "fdr") if c in ora)
        term = next(c for c in ("Term", "term") if c in ora)
        sig = ora[ora[q] < 0.05]
        result["ora_significant_terms"] = int(len(sig))
        result["ora_cell_types_with_terms"] = int(sig["cell_type"].nunique())
        best = sig.sort_values(q).drop_duplicates([term, "direction"])
        result["ora_top_terms"] = [
            {"library": r["library"], "term": r[term], "direction": r["direction"],
             "cell_type": r["cell_type"], "p_adj": float(r[q])}
            for _, r in best.head(15).iterrows()]
    if "enrichment_gsea" in files:
        result["gsea_rows"] = int(len(pd.read_csv(files["enrichment_gsea"])))
    (work / "interpret_benchmark.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    {"pack": pack, "run": run}[sys.argv[1]](*sys.argv[2:])
