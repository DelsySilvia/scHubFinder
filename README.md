# scHubFinder

A tool to find **disease biomarkers** and **hub genes** in single-cell RNA-seq data, for
**any disease, any tissue and any dataset** (human or mouse).

> Status: early development (week 1 of 4). Loading, quality control and normalization work
> today. Batch correction, clustering, cell-type annotation, biomarker ranking, hub genes,
> enrichment and the point-and-click web app follow in the next steps.

## What it does so far

1. **Loads your data** from the usual formats:
   * `.h5ad` (AnnData / scanpy / CELLxGENE)
   * 10x Genomics output: the `filtered_feature_bc_matrix` folder or the `.h5` file
   * `.loom`
   * plain count tables (`.csv`, `.tsv`, also `.gz`), genes as rows or as columns
   * Seurat `.rds`: the tool explains how to convert it to `.h5ad` first

   You can add a separate table of cell information (for example which sample and which
   condition each cell comes from). The tool checks that the file holds **raw counts**,
   because later statistics need them, and says clearly if it does not.
2. **Quality control.** Removes broken or empty cells, cells with too many mitochondrial
   reads, and doublets (two cells captured together, found with Scrublet). Cut-offs are
   learned from each dataset (5 median absolute deviations, 3 for mitochondrial reads),
   separately for each sample, instead of fixed numbers. That is what lets the same
   defaults work for blood, brain, tumour or any other tissue.
3. **Normalization.** Shifted-log normalization (`ln(1 + 10,000 × count / cell total)`),
   optional Pearson residuals, and selection of the 2,000 most variable genes.

Every run saves the cleaned data, a per-sample QC table, a QC figure and a record of all
settings used (handy for the methods section of a paper).

## Install

Needs Python 3.10 or newer.

```bash
pip install git+https://github.com/delsysilvia/schubfinder.git
```

## Use it

From the command line:

```bash
schubfinder preprocess my_data.h5ad --out results/ \
    --metadata cell_info.csv --sample-key donor --condition-key disease
```

This writes to `results/`:

| File | What it is |
| --- | --- |
| `preprocessed.h5ad` | Cleaned, normalized data, ready for the next steps |
| `qc_summary.csv` | Cells removed per sample, and why |
| `qc_metrics.png` | Histograms of counts, genes and mitochondrial % (kept vs removed) |
| `run_parameters.json` | Every setting used, for reproducibility |

Run `schubfinder preprocess --help` to see all options.

From Python:

```python
import schubfinder as shf

result = shf.preprocess("my_data.h5ad", out_dir="results", sample_key="donor", condition_key="disease")
result.adata          # cleaned AnnData
result.qc_summary     # QC table
```

## Tests

```bash
pip install -e ".[test]"
pytest
```

Tests use a simulated case-control dataset with planted bad cells (to check that QC finds
them), a real public 10x blood-cell dataset bundled with scanpy, and the public PBMC 3k
dataset when internet is available. They run automatically on GitHub for every change.

## License

MIT
