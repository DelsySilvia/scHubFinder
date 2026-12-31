# scHubFinder

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25759345.svg)](https://doi.org/10.5281/zenodo.25759345)

**Try it online:** https://scappfinder-3ocuuqvlq2yqpwhdaajpz8.streamlit.app/ (studies up to
5,000 cells; install it on your own computer for larger ones).

A tool to find **disease biomarkers** and **hub genes** in single-cell RNA-seq data, for
**any disease, any tissue and any dataset** (human or mouse).

> Status: version 1.0.0, released 29 December 2026 and archived on Zenodo. Tested on five
> public studies (see [benchmarks/README.md](benchmarks/README.md)).

## What it does so far

1. **Loads your data** from the usual formats:
   * `.h5ad` (AnnData / scanpy / CELLxGENE)
   * 10x Genomics output: the `filtered_feature_bc_matrix` folder or the `.h5` file
   * `.loom`
   * plain count tables (`.csv`, `.tsv`, also `.gz`), genes as rows or as columns
   * Seurat `.rds`: the tool explains how to convert it to `.h5ad` first

   Or type a **GEO accession** (for example `GSE266383`): the tool reads the study's samples
   from NCBI GEO, suggests which are cases and which are controls, lets you tick the
   samples and correct the groups, then downloads and combines their count files (10x
   matrix folders, 10x `.h5`, `.h5ad` or count tables, one set per sample).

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

Your browser opens the app. Upload your data (or type a GEO accession, point to a file on
your computer, or try the built-in example), choose which column holds the condition and which holds the sample,
and press **Run analysis**. Results appear in tabs, and the report and all tables can be
downloaded. Everything runs on your own computer; only gene names are sent to STRING and
Enrichr when the network and pathway steps are switched on.

What the app offers:

- **A real example study**: *Try example data* loads 3,600 blood cells from GEO series
  [GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583) (Kang et al.
  2018, *Nat Biotechnol* 36:89-94): 8 lupus patients, each sampled with and without
  interferon-beta, with the authors' cell types. The app fills in the design (patients paired)
  and finds the known interferon response (ISG15, IFIT3, MX1 and others). A simulated data
  set with made-up gene names is kept as a quick test. `benchmarks/make_example_data.py`
  rebuilds the example from GEO.
- **Light, dark or your device's setting**, chosen in the sidebar.
- **What to run**: the full analysis, cell types only, biomarkers only, or single steps
  switched on and off. *Advanced options* hold the finer settings: a fixed mitochondrial
  cut-off, normalisation method, principal components and neighbours, sample-level
  covariates (for example sex, batch or patient for paired designs), testing only chosen
  cell types, STRING confidence or your own interaction list, gene set libraries or your own
  `.gmt` file, GSEA permutations and the random seed.
- **Interactive charts**: UMAP coloured by any column or gene (also side by side per
  condition), cell-type composition, quality-control box plots, volcano plots with your own
  cut-offs, top-gene bars, a fold-change heatmap across cell types, dot and box plots of any
  genes, the protein network with its hub genes, and pathway bar or dot charts. Colours,
  point size and chart height are set in the sidebar. Each chart downloads as PNG, SVG,
  PDF or interactive HTML.
- **Downloads**: the full report as HTML or PDF, every table in one Excel workbook,
  everything as a zip, any set of ticked files as a zip, or single files and tables (CSV,
  Excel or TSV).

### How well does automatic grouping of GEO samples work?

GEO has no fixed rule for how depositors describe their samples, so the grouping is a
suggestion that you check in the table before downloading. The tool looks at every sample
description field and at the sample titles, and picks the one that looks most like a
condition: a field named like *disease*, *status*, *condition*, *group* or *treatment*,
with a value that reads like a control (*healthy*, *control*, *normal*, *WT*, *mock*...),
splitting the samples into a few groups. It says how sure it is:

* **high**: a clear field such as `disease state: T1D / control`, or titles such as
  `Control 1 / Preeclampsia 1`, with at least two samples per group;
* **medium**: groups were found but no control could be recognised, or a group has one sample;
* **low**: nothing splits the samples (you type the groups), or the samples are pooled
  libraries (CellPlex, hashtags) that hold several people each and cannot be split here.

Samples whose counts are only in one combined file for the whole study, or only as raw
reads, are marked "no readable count file"; download that file yourself and upload it.

### On a Windows laptop, step by step

1. Install Python 3.12 or 3.13 from python.org (Windows installer, 64-bit). On the first screen,
   tick **"Add python.exe to PATH"**, then click *Install Now*.
2. Open *Command Prompt* (Windows key, type `cmd`, Enter).
3. Install scHubFinder (5-10 minutes, only once; add `--upgrade` after `install` to update):
   ```
   py -m pip install "schubfinder[app] @ https://github.com/DelsySilvia/scHubFinder/archive/refs/heads/main.zip"
   ```
4. Start the app: `py -m schubfinder.cli app`. It opens in your browser at
   http://localhost:8501; keep the Command Prompt window open while you use it.
   Results are saved in a `results` folder, and downloads in `schubfinder_work`, inside the
   folder the Command Prompt is in when you start the app. To keep them on another drive,
   first go there, for example `mkdir E:\scHubFinder` then `cd /d E:\scHubFinder`.

How much memory an analysis needs (measured on a public 4-sample blood study, all steps
except the online network and pathway look-ups): about 1.9 GB and 3 minutes for 5,000
cells, 2.8 GB and 6 minutes for 10,000 cells, 3.3 GB and about 12 minutes for 20,500 cells.
A laptop with 8 GB of memory is enough for most studies.

### Put it online (a public web server)

**Streamlit Community Cloud (free).** Sign in at https://share.streamlit.io with your
GitHub account, choose *Create app* → *Deploy a public app from GitHub*, pick this
repository, branch `main` and main file `streamlit_app.py`, open *Advanced settings* and
choose Python 3.12, then *Deploy*. It installs `requirements.txt` and starts the app in
public-server mode. Community Cloud gives an app at most 2.7 GB of memory, so the limit
there is 5,000 cells; larger studies can be analysed as a random subset of 5,000 cells
(the same share from every sample). An app with no visitors for 12 hours goes to sleep and
wakes when someone opens it.

**Any server that runs containers.**

The repository includes a `Dockerfile`, so the app can also run on any server that runs
containers, for example a [Hugging Face Space](https://huggingface.co/docs/hub/spaces-sdks-docker):
create a Space with the **Docker** SDK, copy this repository's files into it together
with `deploy/huggingface/README.md` (the Space's settings card) as its `README.md`, and
the Space builds and starts the app.

On a public server the app runs in *public-server mode* (`SCHUBFINDER_HOSTED=1`, set in
the Dockerfile): visitors cannot read the server's own files or choose where results are
written, data sets above `SCHUBFINDER_MAX_CELLS` cells (40,000 by default in the container)
can only be analysed as a random subset of that size,
CellTypist models can only be chosen by their published name, and analyses run one at a
time. Uploaded data stay on the server only until it restarts.

```bash
docker build -t schubfinder .
docker run -p 7860:7860 schubfinder        # open http://localhost:7860
```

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

## How to cite

Please cite the archived release on Zenodo and give the version you used:

> David, D. G. S. (2026). scHubFinder: disease biomarkers and hub genes from single-cell
> RNA-seq data (version 1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25759345
 GitHub's "Cite this repository" button, which
reads `CITATION.cff`, gives the same details.

## Contact

Questions, problems or ideas: Delsy Gnana Silvia David (delsysilvia97@gmail.com) or
Pragatheeskumar M (pragatheeskumar.m29@gmail.com), or open an issue on GitHub.

## License

MIT
