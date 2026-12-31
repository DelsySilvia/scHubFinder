"""Build the app's real example data set from GEO series GSE96583 (Kang et al. 2018,
Nat Biotechnol 36:89-94): blood cells (PBMCs) of 8 lupus patients, each sample split and
cultured with or without interferon-beta for 6 hours (batch 2: GSM2560248 control,
GSM2560249 stimulated).

Keeps singlets with an author cell-type label, the same number of cells from each of the
16 samples (patient x condition), and genes seen in at least 5 of the kept cells, so the
file stays small enough to ship with the package.

    python benchmarks/make_example_data.py FOLDER_WITH_GEO_FILES

The folder needs GSM2560248_2.1.mtx.gz, GSM2560248_barcodes.tsv.gz, GSM2560249_2.2.mtx.gz,
GSM2560249_barcodes.tsv.gz, GSE96583_batch2.genes.tsv.gz and
GSE96583_batch2.total.tsne.df.tsv.gz from https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583
"""

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

CELLS_PER_SAMPLE = 225  # 16 samples -> 3,600 cells
OUT = Path(__file__).resolve().parents[1] / "src" / "schubfinder" / "resources" / "example_kang2018.h5ad"


def main(folder: Path) -> None:
    genes = pd.read_csv(folder / "GSE96583_batch2.genes.tsv.gz", sep="\t", header=None, names=["gene_ids", "symbol"])
    meta = pd.read_csv(folder / "GSE96583_batch2.total.tsne.df.tsv.gz", sep="\t")
    meta = meta.rename_axis("barcode").reset_index()
    parts = []
    for gsm, stim in (("GSM2560248_2.1", "ctrl"), ("GSM2560249_2.2", "stim")):
        x = sp.csr_matrix(scipy.io.mmread(folder / f"{gsm}.mtx.gz").T, dtype=np.float32)
        bc = pd.read_csv(folder / f"{gsm.split('_')[0]}_barcodes.tsv.gz", header=None)[0]
        a = ad.AnnData(x, obs=pd.DataFrame(index=bc.to_numpy()), var=pd.DataFrame(index=genes["gene_ids"].to_numpy()))
        m = meta[meta["stim"] == stim].set_index("barcode")
        a = a[a.obs_names.isin(m.index)].copy()
        a.obs = m.loc[a.obs_names, ["ind", "stim", "cell", "multiplets"]]
        a.obs_names = [f"{n}_{stim}" for n in a.obs_names]
        parts.append(a)
    adata = ad.concat(parts)
    adata.var["gene_ids"] = adata.var_names
    adata.var_names = genes["symbol"].to_numpy()
    adata.var_names_make_unique()
    adata = adata[(adata.obs["multiplets"] == "singlet") & adata.obs["cell"].notna()].copy()
    obs = pd.DataFrame(index=adata.obs_names)
    obs["patient"] = "patient_" + adata.obs["ind"].astype(str)
    obs["condition"] = np.where(adata.obs["stim"] == "stim", "interferon_beta", "control")
    obs["sample"] = obs["patient"] + "_" + obs["condition"]
    obs["cell_type"] = adata.obs["cell"].astype(str)
    adata.obs = obs
    rng = np.random.default_rng(0)
    keep = []
    for _, idx in adata.obs.groupby("sample").indices.items():
        keep.extend(rng.choice(idx, min(CELLS_PER_SAMPLE, len(idx)), replace=False))
    adata = adata[np.sort(keep)].copy()
    adata = adata[:, np.asarray((adata.X > 0).sum(0)).ravel() >= 5].copy()
    for c in obs.columns:
        adata.obs[c] = adata.obs[c].astype("category")
    # Plain (object) strings, so files read with older pandas/anndata can be written again
    # (pandas 3 strings are saved as "nullable strings", which anndata < 0.11 cannot write back).
    adata.obs.index = pd.Index(adata.obs_names.to_numpy(dtype=object), dtype=object)
    adata.var.index = pd.Index(adata.var_names.to_numpy(dtype=object), dtype=object)
    adata.var["gene_ids"] = pd.Series(adata.var["gene_ids"].to_numpy(dtype=object), index=adata.var.index, dtype=object)
    adata.uns["source"] = ("GEO GSE96583 (Kang et al. 2018, Nat Biotechnol 36:89-94), batch 2; "
                           f"{CELLS_PER_SAMPLE} random singlets per patient and condition, seed 0")
    adata.write_h5ad(OUT, compression="gzip")
    print(adata, f"\n{OUT} {OUT.stat().st_size / 1e6:.1f} MB")
    print(adata.obs.groupby(["condition"], observed=True)["patient"].nunique())
    print(adata.obs["cell_type"].value_counts())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
