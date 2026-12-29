# Export GSE296649's Seurat object (the authors' only deposited count data) for run_benchmark.py aml.
# Usage: Rscript export_seurat.R GSE296649_scRNA_without_batch_correction_seurat_object.rds OUT_DIR
# Needs the SeuratObject, Matrix and data.table packages.
suppressPackageStartupMessages({library(SeuratObject); library(Matrix)})
args <- commandArgs(trailingOnly = TRUE)
obj <- readRDS(args[1])
out <- args[2]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
m <- LayerData(obj, assay = "RNA", layer = "counts")
writeMM(m, file.path(out, "counts.mtx"))
writeLines(rownames(m), file.path(out, "genes.txt"))
md <- obj[[]]
md$cell <- rownames(md)
data.table::fwrite(md, file.path(out, "cells.csv"))
