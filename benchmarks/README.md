# Benchmark: does scHubFinder find known disease genes?

The design was fixed before any run (see the top of `run_benchmark.py`): three public
studies from unrelated diseases, tissues and labs; fixed rules for which samples are used;
at most 3,000 cells per sample; scHubFinder defaults with clusters as cell types; and
"known genes" taken from an independent source, the [Open Targets Platform](https://platform.opentargets.org)
(association lists fetched 23 Dec 2026, saved in `truth/`, CC0):

* **expression**: the 100 genes with the strongest evidence of changed expression in the
  disease (Open Targets' `rna_expression` score; SLE MONDO_0007915, psoriasis
  MONDO_0005083, IPF EFO_0000768);
* **overall**: the 100 genes with the highest overall association score (mostly genetics
  and drug targets).

Each gene is ranked by its best biomarker score over cell types (scHubFinder: pseudobulk
DESeq2 across donors, AUC and detection) or by its best Wilcoxon score over clusters
comparing disease and control cells (standard cell-level marker finding), on the same cells.

## Results (23 Dec 2026)

| Study | Donors (control vs disease) | Cells after QC | Known genes in top 50, scHubFinder | Known genes in top 50, standard | AUROC scHubFinder / standard | "Overall" genes in top 50 (scHubFinder / standard) | Run time, peak memory |
|---|---|---|---|---|---|---|---|
| Lupus (SLE), blood, GSE135779 | 11 vs 11 | 59,075 | 19/50 (95x random) | 4/50 (20x) | 0.82 / 0.79 | 1 / 0 | 18 min, 7.6 GB |
| Psoriasis, skin, GSE173706 | 8 vs 8 | 27,091 | 25/50 (116x) | 6/50 (28x) | 0.80 / 0.70 | 0 / 0 | 47 min, 7.9 GB |
| Lung fibrosis (IPF), lung, GSE128033 | 7 vs 8 | 34,641 | 2/50 (13x) | 0/50 (0x) | 0.70 / 0.59 | 0 / 0 | 31 min, 5.6 GB |
| Lung adenocarcinoma (cancer), lung, GSE131907 (added 24 Dec) | 11 normal vs 11 tumour | 55,835 | 9/50 (38x) | 7/50 (30x) | 0.78 / 0.82 | 1 / 0 | 46 min, 8.7 GB |

"x random" is the share of known genes in the top 50 divided by their share among all
tested genes. Times are on 4 CPU cores; the standard method alone takes under a minute.

**What it shows.** In lupus and psoriasis scHubFinder's top 50 holds 4-5 times as many
known disease-expression genes as standard marker finding (interferon genes in lupus:
IFI27, IFI44L, ISG15, RSAD2...; skin-inflammation genes in psoriasis: S100A7/8/9, KRT16,
DEFB4A, SERPINB4, PI3...). The standard ranking is crowded by ribosomal and mitochondrial
genes, which often reflect differences between individual samples rather than the disease;
comparing donors rather than single cells (pseudobulk) keeps them out of the top. In lung fibrosis both methods find few of the listed genes: the
Open Targets expression list for IPF is led by antibody genes (IGHG1, IGKC...) from bulk lung
studies, while scHubFinder's top genes there are MMP7, POSTN, TIMP1, FN1 and IGFBP2. That
these are known IPF genes is our reading, not part of the pre-set score. Neither method finds
genes of the "overall" lists, which are mostly genetic risk genes and drug targets whose
expression need not change.

**Cancer (lung adenocarcinoma).** Tumour against normal lung from the same patients (10 of the
11 in each group are pairs; analysed unpaired like the other studies; known genes:
Open Targets MONDO_0005061). scHubFinder's top 50 holds slightly more known genes than the
standard method (9 vs 7: AGER, CAV1, SPP1, CYP4B1, RTKN2, SCGB1A1...), but over all genes the
standard ranking scores a little better (AUROC 0.82 vs 0.78). So in this cancer study the
two are about level; the clear gains seen in lupus and psoriasis did not repeat. The
Open Targets list here comes mostly from bulk tumour-versus-normal studies, which mix
changes in cell make-up with changes inside cells; that likely favours cell-level ranking.

## Hub genes and pathways (24 Dec 2026)

Run in GitHub Actions (`interpret_benchmark.py`, workflow `benchmark-interpret`) on the
biomarker results above, because STRING and Enrichr are reachable there. Hub genes are
scored with the same known-gene lists, among the genes that entered a protein network,
against the same genes ranked by biomarker score alone.

**Run 1 (pre-set design, all genes kept)** showed a flaw: the most central genes were
ribosomal, mitochondrial and housekeeping genes (RPS27A, RPL genes, MT-ND2, GAPDH), and
the top pathways in every study were translation terms ("Peptide Chain Elongation"). These
genes form dense protein complexes, so they sit at the centre of almost any network.
**The tool now leaves mitochondrial, ribosomal protein and haemoglobin genes out of both
steps by default** (option `--keep-technical-genes` / app checkbox to keep them). Run 2
repeats the design with that default. Because this change was made after seeing run 1,
both are kept (`results/*/interpret_run1_with_technical_genes.json`, `interpret_run2.json`).

| Study | Known genes in top 50 hubs, run 1 → run 2 | Same genes ranked by biomarker score (run 2) | AUROC hubs / biomarker score (run 2) | Top pathways (run 2) |
|---|---|---|---|---|
| Lupus | 10 → 19 | 20 | 0.91 / 0.94 | Interferon alpha and gamma response, defence against virus |
| Psoriasis | 7 → 7 | 25 | 0.71 / 0.97 | Interferon response, keratinization, cornified envelope |
| Lung fibrosis | 2 → 2 | 2 | 0.56 / 0.76 | Epithelial-mesenchymal transition, extracellular matrix, TNF-alpha/NF-kB, cholesterol synthesis |
| Lung adenocarcinoma | n/a → 4 | 10 | 0.57 / 0.87 | Epithelial-mesenchymal transition, collagen and extracellular matrix, KRAS signalling up |

**What it shows.** After the fix, the pathways match the known biology of each disease
(interferon in lupus, keratinization in psoriasis, matrix and fibrosis programs in IPF,
matrix remodelling and KRAS signalling in lung cancer); this matching is our reading, as
no reference pathway list was scored. The hub ranking finds known genes well above random
(2.4-4.4x), and in lupus almost as well as the biomarker score. But it never beats ranking
the same genes by biomarker score, and in psoriasis and lung cancer it does clearly worse:
network centrality still favours widely connected genes (GAPDH, FOS, PKM, B2M). So hub genes
are best read as **the connected core of the disease signal**, alongside the biomarker list,
not as a better list of disease genes. Top hubs in run 2: lupus STAT1, ISG15, IFI27, OAS1,
MX1, IRF7; IPF POSTN, CXCL10, FN1, MMP7, COL1A1; lung cancer TIMP1, C1QA/B, SPP1, AGER, CXCL13.

## Adult AML: relapse vs diagnosis (28 Dec 2026)

GEO GSE296649: bone marrow from 10 adults with NPM1-mutated AML, each sampled at diagnosis
and at relapse (138,364 cells; 49,415 after the 3,000-per-sample cap and QC; 17 clusters;
14 min, 5.8 GB peak memory). Patient was a covariate, so each relapse sample was compared with
the same patient's diagnosis sample. The only deposited count data is the authors' Seurat
object, converted with `export_seurat.R`. No independent list of relapse genes exists, so
this study is described, not scored.

* **Few genes change inside a cell group.** 9 of 17 clusters have significant genes
  (false discovery rate 5%), from 1 to 30 each, and most go down at relapse.
* **Monocyte-like and antigen-presenting genes fall in leukaemic cells at relapse**: CSTA,
  MS4A7, CD36, LGALS1, S100A10 and the HLA class II genes HLA-DRB5, HLA-DQA1, HLA-DMB and
  HLA-DPA1, strongest in a dividing cluster (HMGB2, PTTG1). Pathways: the top terms are all MHC
  class II antigen presentation, down at relapse. The GEO summary of this study describes
  relapsed FLT3-ITD+ blasts shifting from a granulocyte-monocyte progenitor-like to a more
  immature progenitor-like state, which fits fewer monocyte-like genes. Lower MHC class II at
  relapse was also reported in AML relapsing after stem-cell transplant (Christopher et al.,
  N Engl J Med 2018, [doi:10.1056/NEJMoa1808777](https://doi.org/10.1056/NEJMoa1808777));
  whether these patients had a transplant is not stated in the GEO record. Both links are our
  reading, not a score.
* **Standard cell-level ranking** is led by mitochondrial, stress (FOS, JUN, HSPA1A/B),
  ribosomal and sex-chromosome genes (RPS4Y1), which reflect differences between samples.
* **Hub genes** (8 clusters, 56 genes in networks) centre on the same genes: CCL5, histone
  genes, F13A1, RAB27A, HLA class II, LGALS1, S100A10.

**Not yet covered:** comparison with hdWGCNA alone, and named cell types (CellTypist
models were not reachable from the benchmark machine).

Run one study (downloads from GEO on first use; `luad` reads one 400 MB table; `aml` needs
the authors' Seurat file exported with `Rscript benchmarks/export_seurat.R FILE.rds CACHE_DIR/GSE296649`):

```bash
python benchmarks/run_benchmark.py sle OUT_DIR benchmarks/truth CACHE_DIR
```
