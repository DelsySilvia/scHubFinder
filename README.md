# scHubFinder

A tool to find **disease biomarkers** and **hub genes** in single-cell RNA-seq data, for
**any disease, any tissue and any dataset** (human or mouse).

> Status: early development (week 3 of 4). The full pipeline, the HTML report and the
> point-and-click web app work today. Benchmarking, Docker and the archived release follow.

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

4. **Batch correction.** Harmony removes differences between samples, donors or labs so
   that cells group by biology, not by where they were processed.
5. **Clustering and a 2-D map.** Leiden groups similar cells; UMAP draws the map. Marker
   genes of each cluster are listed.
6. **Cell-type labels**, from whichever source fits your data:
   * labels already in your data (`--cell-type-key`),
   * a CellTypist model for your tissue (`--celltypist-model`, see
     [the model list](https://www.celltypist.org/models)), or
   * your own marker gene list (`--markers`, a JSON or two-column CSV of cell type and gene).

   With none of these, clusters are kept as provisional cell types.

7. **Biomarkers (disease vs control, per cell type).** Counts are summed per donor within
   each cell type and tested with DESeq2 ("pseudobulk"), so donors, not cells, are the
   replicates. Covariates such as sex, age or donor (for paired designs) can be added. With
   fewer than 2 donors per group the tool falls back to a cell-level Wilcoxon test and marks
   the results as exploratory. Genes are ranked by a biomarker score that combines fold
   change, significance, how well the gene separates single cells (AUC) and the change in
   the share of expressing cells.
8. **Marker panel.** LASSO logistic regression picks a short list of genes that together
   predict disease. Performance (ROC-AUC, sensitivity, specificity) is always measured on
   donors the model never saw, and a donor bootstrap reports how often each gene is chosen.
9. **Co-expression modules and hub genes** (WGCNA approach). Cells are pooled into
   metacells, genes are grouped into modules by topological overlap, each module's activity
   is compared between conditions, and the genes most central to each module are its hubs.
   Genes that are both top biomarkers and hubs of a disease module are flagged.

10. **Protein network and consensus hub genes.** Top biomarkers and disease-module genes are
    looked up in the STRING interaction database (or a local interaction file, for offline
    use). Each gene is ranked by six criteria: module membership, number of partners,
    betweenness, closeness, maximal clique centrality and fold change. The average rank
    gives the consensus hub rank.
11. **Pathways.** Over-representation tests for up- and down-regulated genes, and GSEA on the
    full ranked list, using MSigDB Hallmark, Reactome and GO by default (or your own GMT file).
12. **Report.** One `report.html` file with all figures, the ranked tables, the marker
    panel performance and a methods paragraph written from the settings actually used.

Every run saves the cleaned data, a per-sample QC table, a QC figure and a record of all
settings used (handy for the methods section of a paper).

## Install

Needs Python 3.10 or newer.

```bash
pip install git+https://github.com/delsysilvia/schubfinder.git
```

## Use it without code: the web app

```bash
pip install "schubfinder[app] @ git+https://github.com/delsysilvia/schubfinder.git"
schubfinder app
```

Your browser opens the app. Upload your data (or point to a file on your computer, or try
the built-in example), choose which column holds the condition and which holds the sample,
and press **Run analysis**. Results appear in tabs, and the report and all tables can be
downloaded. Everything runs on your own computer; only gene names are sent to STRING and
Enrichr when the network and pathway steps are switched on.

## Use it from the command line

From the command line:

```bash
schubfinder preprocess my_data.h5ad --out results/ \
    --metadata cell_info.csv --sample-key donor --condition-key disease
```

Or run everything, from raw data to labelled cell types, in one go:

```bash
schubfinder run my_data.h5ad --out results/ --metadata cell_info.csv \
    --sample-key donor --condition-key disease --celltypist-model Immune_All_Low.pkl
```

When `--condition-key` is given, `run` also finds biomarkers and hub genes. On an existing
`clustered.h5ad` you can run that step alone with `schubfinder biomarkers clustered.h5ad --out results/`.

`preprocess` writes to `results/`:

| File | What it is |
| --- | --- |
| `preprocessed.h5ad` | Cleaned, normalized data, ready for the next steps |
| `qc_summary.csv` | Cells removed per sample, and why |
| `qc_metrics.png` | Histograms of counts, genes and mitochondrial % (kept vs removed) |
| `run_parameters.json` | Every setting used, for reproducibility |

`run` (or `schubfinder cluster preprocessed.h5ad --out results/`) adds:

| File | What it is |
| --- | --- |
| `clustered.h5ad` | Data with clusters, UMAP and cell-type labels |
| `umap.png` | 2-D maps coloured by cluster, cell type, sample and condition |
| `cluster_markers.csv` | Top marker genes of each cluster |
| `cell_type_composition.csv` | Number of cells of each type in each sample |

The biomarker step adds:

| File | What it is |
| --- | --- |
| `de_results.csv` | Every tested gene in every cell type: fold change, p-values, AUC, biomarker score and ranks |
| `biomarkers.csv` | Top biomarkers per cell type (and whether each is also a disease-module hub) |
| `marker_panels.csv` | LASSO panel genes, weights and bootstrap selection frequency |
| `panel_performance.csv` | Panel ROC-AUC, sensitivity and specificity on held-out donors |
| `modules.csv` | Co-expression modules per cell type, their link to disease and their top hub genes |
| `module_genes.csv` | Each gene's module and module membership (kME) |

The interpretation step (`schubfinder interpret results/`, also part of `run`) adds:

| File | What it is |
| --- | --- |
| `hub_genes.csv` | Consensus hub rank per cell type, with each criterion and a Robust Rank Aggregation p-value |
| `ppi_edges.csv` | Protein interactions used (from STRING or your file) |
| `enrichment_ora.csv` | Pathways over-represented among up- and down-regulated genes |
| `enrichment_gsea.csv` | GSEA results on the full ranked gene list |
| `report.html` | The complete report, ready to share |

Run `schubfinder <command> --help` to see all options.

From Python:

```python
import schubfinder as shf

result = shf.preprocess("my_data.h5ad", out_dir="results", sample_key="donor", condition_key="disease")
result.adata          # cleaned AnnData
result.qc_summary     # QC table

labelled = shf.cluster_and_annotate(result.adata, out_dir="results", celltypist_model="Immune_All_Low.pkl")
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
