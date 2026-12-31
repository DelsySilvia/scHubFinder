"""A small simulated case-control dataset for trying the tool and for tests.

It mimics a study with 2 conditions x 3 donors and three cell types, with known answers
planted in it:

* low-quality cells (few counts, high mitochondrial share), marked in ``obs['planted_bad']``;
* 20 disease genes (:data:`DISEASE_GENES`) raised in every cell type of disease donors;
* a co-expression program of 30 genes (:data:`PROGRAM_GENES`) unrelated to disease.

The cell types are in ``obs['true_cell_type']``. Gene names are made up, so the protein
network and pathway steps need a local interaction file and gene sets with this data.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

N_GENES = 1200
CELLS_PER_SAMPLE = 250
SAMPLES = {"ctrl_1": "control", "ctrl_2": "control", "ctrl_3": "control",
           "dis_1": "disease", "dis_2": "disease", "dis_3": "disease"}
FRACTION_BAD = 0.04


def _gene_names(species: str = "human") -> list[str]:
    mt = [f"MT-GENE{i}" for i in range(13)]
    ribo = [f"RPL{i}" for i in range(1, 21)] + [f"RPS{i}" for i in range(1, 21)]
    hb = ["HBA1", "HBA2", "HBB", "HBP1", "HBEGF"]
    other = [f"GENE{i}" for i in range(N_GENES - len(mt) - len(ribo) - len(hb))]
    names = mt + ribo + hb + other
    if species == "mouse":
        names = [n[0] + n[1:].lower() if not n.startswith("MT-") else "mt-" + n[3:].capitalize() for n in names]
    return names


def simulate_case_control(seed: int = 0, species: str = "human", batch_effect: float = 0.0,
             disease_effect: float = 3.0) -> ad.AnnData:
    """batch_effect > 0 multiplies each sample's gene means by its own random log-normal factors."""
    rng = np.random.default_rng(seed)
    names = _gene_names(species)
    n_mt = 13
    base = rng.gamma(0.6, 1.0, size=N_GENES)
    base[:n_mt] *= 8  # mitochondrial genes are highly expressed
    programs = [base * rng.lognormal(0, 0.8, size=N_GENES) for _ in range(3)]

    blocks, obs = [], []
    for sample, condition in SAMPLES.items():
        depth = rng.lognormal(np.log(2500), 0.35, size=CELLS_PER_SAMPLE)
        cell_type = rng.integers(0, 3, size=CELLS_PER_SAMPLE)
        mu = np.stack([programs[t] for t in cell_type])
        if batch_effect:
            mu = mu * rng.lognormal(0, batch_effect, size=N_GENES)
        # A co-expression program unrelated to disease: genes 200-229 rise and fall together.
        program = rng.lognormal(0, 0.6, size=CELLS_PER_SAMPLE)
        mu[:, 200:230] *= program[:, None]
        if condition == "disease":
            mu[:, 100:120] *= disease_effect  # disease-responsive genes
        mu = mu / mu.sum(1, keepdims=True) * depth[:, None]
        bad = rng.random(CELLS_PER_SAMPLE) < FRACTION_BAD
        # Broken cells: lose most cytoplasmic RNA, keep mitochondrial RNA.
        mu[bad, n_mt:] *= 0.05
        mu[bad, :n_mt] *= 1.5
        r = 5.0
        counts = rng.negative_binomial(r, r / (r + mu))
        blocks.append(sparse.csr_matrix(counts.astype(np.float32)))
        obs.append(pd.DataFrame({
            "sample": sample,
            "condition": condition,
            "true_cell_type": pd.Categorical([f"type_{t}" for t in cell_type]),
            "planted_bad": bad,
        }, index=[f"{sample}_cell{i}" for i in range(CELLS_PER_SAMPLE)]))

    adata = ad.AnnData(X=sparse.vstack(blocks).tocsr(), obs=pd.concat(obs), var=pd.DataFrame(index=names))
    adata.obs["sample"] = adata.obs["sample"].astype("category")
    adata.obs["condition"] = adata.obs["condition"].astype("category")
    return adata


# Simulated gene names of the planted gene groups (gene index + 58 non-"GENE" names before them).
DISEASE_GENES = [f"GENE{i}" for i in range(42, 62)]
PROGRAM_GENES = [f"GENE{i}" for i in range(142, 172)]


simulate = simulate_case_control  # short alias used by the tests


def load_example() -> ad.AnnData:
    """A real case-control study shipped with the package: 3,600 blood cells (PBMCs) from
    GEO series GSE96583 (Kang et al. 2018, Nat Biotechnol 36:89-94). Each of 8 lupus
    patients gave one sample cultured without (``control``) and one with interferon-beta
    (``interferon_beta``) for 6 hours; 225 cells per sample, raw counts.

    ``obs`` holds ``patient``, ``condition``, ``sample`` (patient + condition) and the
    authors' ``cell_type`` labels. Built by ``benchmarks/make_example_data.py``.
    """
    from importlib.resources import as_file, files

    with as_file(files("schubfinder").joinpath("resources/example_kang2018.h5ad")) as path:
        adata = ad.read_h5ad(path)
    # Plain strings for names, whatever pandas version reads the file, so the data can be
    # saved again by any anndata version.
    adata.obs_names = pd.Index(adata.obs_names.to_numpy(dtype=object), dtype=object)
    adata.var_names = pd.Index(adata.var_names.to_numpy(dtype=object), dtype=object)
    for col in adata.var.columns:
        if pd.api.types.is_string_dtype(adata.var[col]) and not isinstance(adata.var[col].dtype, pd.CategoricalDtype):
            adata.var[col] = pd.Series(adata.var[col].to_numpy(dtype=object), index=adata.var.index, dtype=object)
    return adata
