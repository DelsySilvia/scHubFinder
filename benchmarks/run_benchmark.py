"""Benchmark: does scHubFinder recover known disease genes in real public studies?

Design fixed before any run (23 Dec 2026):
* Studies and samples (selection rules, no other filtering):
  - SLE, blood (GSE135779): the 11 healthy children (cHD) and the first 11 children with SLE
    (cSLE) in GEO accession order.
  - Psoriasis, skin (GSE173706): the 8 healthy-donor normal skins and the first 8 psoriatic
    (lesional) skins in accession order; peripheral normal skin of patients is not used.
  - IPF, lung (GSE128033): lung tissue of healthy donors and IPF patients; lavage (BAL)
    samples and the repeat sample SC31DNOR are not used.
  - Lung adenocarcinoma (GSE131907, added 24 Dec 2026, rules fixed before the run): the 11
    primary tumour samples (LUNG_T*) and the 11 normal lung samples (LUNG_N*); lymph node,
    brain, effusion and bronchoscopy samples are not used. The series has one count table
    for all samples (the authors' cells after their QC), read from
    GSE131907_Lung_Cancer_raw_UMI_matrix.txt.gz with the sample of each cell from
    GSE131907_Lung_Cancer_cell_annotation.txt.gz. Samples are analysed unpaired, as in
    the other studies.
* At most 3,000 cells per sample, drawn at random (seed 0), to bound memory.
* scHubFinder defaults; cell types are clusters (no names), because the cell-type model
  host is not reachable from the benchmark machine; protein-network and pathway steps run
  separately where STRING and Enrichr can be reached.
* Known genes: Open Targets Platform association lists (fetched 23 Dec 2026, saved in
  truth/): the top 100 by the "rna_expression" evidence score (changed expression in the
  disease) and the top 100 by overall association score.
* Gene ranking: each gene's best biomarker score over cell types (scHubFinder) versus each
  gene's best Wilcoxon z score over clusters, disease vs control cells (standard
  cell-level marker finding, scanpy rank_genes_groups), on the same cells and clusters.
* Metrics: share of known genes among the top 50 and top 100 genes, the fold enrichment over
  the share among all tested genes (what random picking gives), and the area under the
  ROC curve over all tested genes.

* Adult AML, relapse vs diagnosis (GSE296649, added 28 Dec 2026, rules fixed before the
  run): all 10 NPM1-mutated patients, bone marrow at diagnosis (control) and relapse
  (disease); one sample = one patient at one time point (20 samples). The only count data
  deposited is the authors' Seurat object (cells already split by patient and time point);
  it was converted to a count matrix plus cell table with R (`export_seurat.R`) and is read
  from CACHE_DIR/GSE296649/. Patient is a covariate, so each patient is compared with
  themself. No independent list of relapse genes exists, so this study is reported, not
  scored; the standard method is run for comparison.

Usage: python run_benchmark.py {sle,psoriasis,ipf,luad,aml} OUT_DIR TRUTH_DIR CACHE_DIR
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

STUDIES = {
    "sle": dict(accession="GSE135779", disease="SLE", group_field="ch:groups"),
    "psoriasis": dict(accession="GSE173706", disease="psoriasis", group_field="ch:tissue type"),
    "ipf": dict(accession="GSE128033", disease="IPF", group_field="ch:subject status"),
    "luad": dict(accession="GSE131907", disease="LUAD", group_field="ch:tissue origin abbrevation"),
    "aml": dict(accession="GSE296649", disease=None, group_field=None, covariates=["patient"]),
}
MAX_CELLS_PER_SAMPLE = 3000
SEED = 0


def choose_samples(key: str, samples: pd.DataFrame) -> pd.Series:
    """Return GSM -> 'control' / 'disease' following the fixed rules above."""
    if key == "sle":
        kids = samples[samples["ch:age group"] == "Children"]
        hd = kids.index[kids["ch:groups"] == "HD"]
        sle = kids.index[kids["ch:groups"] == "SLE"][:11]
        return pd.Series({**{g: "control" for g in hd}, **{g: "disease" for g in sle}})
    if key == "psoriasis":
        normal = samples.index[samples["ch:tissue type"] == "Normal skin"]
        lesion = samples.index[samples["ch:tissue type"] == "Psoriatic skin"][:8]
        return pd.Series({**{g: "control" for g in normal}, **{g: "disease" for g in lesion}})
    if key == "ipf":
        keep = samples[~samples["ch:lung section/portion"].str.contains("BAL|lavage", case=False)
                       & (samples["title"] != "SC31DNOR")]
        status = keep["ch:subject status"]
        return pd.Series({g: "disease" if "IPF" in s else "control" for g, s in status.items()})
    if key == "luad":
        origin = samples["ch:tissue origin abbrevation"]
        return pd.Series({g: "control" if o == "nLung" else "disease"
                          for g, o in origin.items() if o in ("nLung", "tLung")})
    raise KeyError(key)


def load_seurat_export(cache: Path, n: int, seed: int = SEED):
    """Read GSE296649 as exported from the authors' Seurat object (counts.mtx, genes.txt, cells.csv)."""
    import anndata as ad
    import scipy.io

    from schubfinder.io import prepare_counts

    cells = pd.read_csv(cache / "cells.csv").set_index("cell")
    cells["geo_sample"] = cells["patient"] + "_" + cells["stage"]
    cells["condition"] = cells["stage"].map({"DX": "control", "RE": "disease"})
    x = scipy.io.mmread(cache / "counts.mtx").T.tocsr()
    genes = (cache / "genes.txt").read_text().split("\n")[: x.shape[1]]
    adata = ad.AnnData(X=x.astype("float32"), obs=cells[["patient", "stage", "geo_sample", "condition"]],
                       var=pd.DataFrame(index=pd.Index(genes)))
    n_loaded = adata.n_obs
    adata = cap_cells(adata, n, "geo_sample", seed)
    return prepare_counts(adata), n_loaded


def load_single_table(series, groups: pd.Series, cache: Path, n: int, seed: int = SEED):
    """Read the chosen samples' cells from GSE131907's one count table (genes x cells, text).

    Cells are capped per sample (same rule as cap_cells) before reading, so only the kept
    columns are parsed.
    """
    import gzip
    import urllib.request

    import anndata as ad
    import scipy.sparse as sp

    base = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE131nnn/GSE131907/suppl/GSE131907_Lung_Cancer_"
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name in ("cell_annotation.txt.gz", "raw_UMI_matrix.txt.gz"):
        paths[name] = cache / name
        if not paths[name].exists():
            urllib.request.urlretrieve(base + name, paths[name])
    title_to_gsm = {t: g for g, t in series.samples["title"].items() if g in groups.index}
    ann = pd.read_csv(paths["cell_annotation.txt.gz"], sep="\t", index_col=0)
    ann = ann[ann["Sample"].isin(title_to_gsm)]
    rng = np.random.default_rng(seed)
    keep = []
    for _, cells in ann.groupby("Sample").groups.items():
        cells = np.array(cells)
        keep.extend(cells if len(cells) <= n else rng.choice(cells, n, replace=False))
    keep = set(keep)
    with gzip.open(paths["raw_UMI_matrix.txt.gz"], "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")[1:]
        cols = np.array([i for i, c in enumerate(header) if c in keep])
        barcodes = [header[i] for i in cols]
        genes, rows = [], []
        for line in fh:
            gene, rest = line.rstrip("\n").split("\t", 1)
            vals = np.array(rest.split("\t"))[cols].astype(np.float32)
            genes.append(gene)
            rows.append(sp.csr_matrix(vals))
    x = sp.vstack(rows).T.tocsr()
    obs = ann.loc[barcodes, ["Sample", "Cell_type"]].rename(columns={"Cell_type": "author_cell_type"})
    obs["geo_sample"] = obs["Sample"].map(title_to_gsm)
    obs["condition"] = obs["geo_sample"].map(groups)
    adata = ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=pd.Index(genes).astype(str)))
    from schubfinder.io import prepare_counts

    return prepare_counts(adata), len(ann)


def cap_cells(adata, n: int, key: str, seed: int = SEED):
    rng = np.random.default_rng(seed)
    keep = []
    for _, idx in adata.obs.groupby(key, observed=True).indices.items():
        keep.extend(idx if len(idx) <= n else rng.choice(idx, n, replace=False))
    return adata[np.sort(np.array(keep))].copy()


def auroc(scores: pd.Series, positives: set[str]) -> float:
    from sklearn.metrics import roc_auc_score

    y = scores.index.isin(list(positives))
    return float(roc_auc_score(y, scores.values)) if 0 < y.sum() < len(y) else float("nan")


def evaluate(ranking: pd.Series, truth: dict[str, set[str]], tested: set[str]) -> dict:
    ranking = ranking[ranking.index.isin(list(tested))].sort_values(ascending=False)
    out = {}
    for name, known in truth.items():
        known_tested = known & tested
        base = len(known_tested) / len(tested)
        row = {"known_genes_tested": len(known_tested), "random_share": base,
               "auroc": auroc(ranking, known_tested)}
        for k in (50, 100):
            top = set(ranking.index[:k])
            hits = sorted(top & known_tested)
            row[f"top{k}_hits"] = len(hits)
            row[f"top{k}_share"] = len(hits) / k
            row[f"top{k}_fold"] = (len(hits) / k) / base if base else float("nan")
            if k == 50:
                row["top50_hit_genes"] = ", ".join(hits)
        out[name] = row
    return out


def main(key: str, out_dir: str, truth_dir: str, cache_dir: str) -> None:
    import scanpy as sc

    from schubfinder import geo
    from schubfinder.pipeline import cluster_and_annotate, find_biomarkers, preprocess
    from schubfinder.qc import QCParams
    from schubfinder.normalize import NormalizeParams

    cfg = STUDIES[key]
    out = Path(out_dir) / key
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if key == "aml":
        adata, n_loaded = load_seurat_export(Path(cache_dir) / cfg["accession"], MAX_CELLS_PER_SAMPLE)
        groups = adata.obs.drop_duplicates("geo_sample").set_index("geo_sample")["condition"]
        adata.obs.drop_duplicates("geo_sample")[["geo_sample", "patient", "stage", "condition"]].to_csv(
            out / "samples_used.csv", index=False)
    else:
        series = geo.fetch_series(cfg["accession"])
        groups = choose_samples(key, series.samples)
        groups.rename("condition").to_frame().join(series.samples[["title"]]).to_csv(out / "samples_used.csv")
    if key == "aml":
        pass  # loaded above
    elif key == "luad":
        adata, n_loaded = load_single_table(series, groups, Path(cache_dir) / cfg["accession"],
                                            MAX_CELLS_PER_SAMPLE)
    else:
        adata = geo.load_samples(series, list(groups.index), groups, group_key="condition",
                                 cache_dir=Path(cache_dir) / cfg["accession"])
        n_loaded = adata.n_obs
        adata = cap_cells(adata, MAX_CELLS_PER_SAMPLE, "geo_sample")
    t_load = time.time() - t0

    t1 = time.time()
    pre = preprocess(adata, out_dir=out, sample_key="geo_sample", condition_key="condition",
                     qc=QCParams(sample_key="geo_sample"), normalization=NormalizeParams(batch_key="geo_sample"))
    clu = cluster_and_annotate(pre.adata, out_dir=out)
    find_biomarkers(clu.adata, out_dir=out, condition_key="condition", sample_key="geo_sample",
                    reference="control", covariates=cfg.get("covariates"))
    t_tool = time.time() - t1

    # Standard cell-level marker finding on the same cells and clusters.
    t2 = time.time()
    a = clu.adata
    z = []
    for ct in a.obs["cell_type"].cat.categories:
        sub = a[a.obs["cell_type"] == ct]
        n = sub.obs["condition"].value_counts()
        if n.get("disease", 0) < 10 or n.get("control", 0) < 10:
            continue
        sc.tl.rank_genes_groups(sub, "condition", groups=["disease"], reference="control", method="wilcoxon")
        r = sc.get.rank_genes_groups_df(sub, group="disease")
        z.append(r.set_index("names")["scores"].abs().rename(ct))
    standard = pd.concat(z, axis=1).max(axis=1)
    t_std = time.time() - t2

    de = pd.read_csv(out / "de_results.csv")
    tool = de.groupby("gene")["biomarker_score"].max()
    tested = set(tool.index) & set(standard.index)

    truth = {}
    if cfg["disease"]:
        ot = pd.read_csv(Path(truth_dir) / f"opentargets_{cfg['disease']}.csv.gz")
        truth = {
            "expression_top100": set(ot.sort_values("rna_expression", ascending=False)["gene"].head(100)),
            "overall_top100": set(ot.sort_values("overall", ascending=False)["gene"].head(100)),
        }
    results = {
        "study": cfg["accession"], "disease": cfg["disease"],
        "samples": groups.value_counts().to_dict(), "cells_loaded": int(n_loaded),
        "cells_after_cap": int(adata.n_obs), "cells_after_qc": int(clu.adata.n_obs),
        "clusters": int(clu.adata.obs["cell_type"].nunique()), "genes_tested": len(tested),
        "minutes_download_and_read": round(t_load / 60, 1), "minutes_schubfinder": round(t_tool / 60, 1),
        "minutes_standard": round(t_std / 60, 1),
        "peak_memory_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
        "schubfinder": evaluate(tool, truth, tested),
        "standard_wilcoxon": evaluate(standard, truth, tested),
        "schubfinder_top20": list(tool[tool.index.isin(list(tested))].sort_values(ascending=False).index[:20]),
        "standard_top20": list(standard[standard.index.isin(list(tested))].sort_values(ascending=False).index[:20]),
    }
    (out / "benchmark.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:5])
