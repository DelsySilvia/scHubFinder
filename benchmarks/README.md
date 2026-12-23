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

**Not yet covered:** the protein-network hub genes and pathway steps (STRING and Enrichr
were not reachable from the benchmark machine), comparison with hdWGCNA alone, and
named cell types (CellTypist models were not reachable either).

Run one study (downloads from GEO on first use):

```bash
python benchmarks/run_benchmark.py sle OUT_DIR benchmarks/truth CACHE_DIR
```
