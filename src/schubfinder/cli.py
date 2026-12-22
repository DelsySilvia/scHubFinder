"""Command-line interface: ``schubfinder preprocess DATA --out results/``."""

from __future__ import annotations

import argparse
import logging
import sys

from . import __version__
from .normalize import NormalizeParams
from .pipeline import preprocess
from .qc import QCParams


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="schubfinder",
        description="Find disease biomarkers and hub genes in single-cell RNA-seq data.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    pre = sub.add_parser("preprocess", help="Load data, run quality control and normalization.")
    pre.add_argument("data", help="Data file or 10x folder (.h5ad, .h5, matrix.mtx folder, .loom, .csv, .tsv)")
    pre.add_argument("--out", required=True, help="Output folder")
    pre.add_argument("--metadata", help="Per-cell metadata table (CSV/TSV, first column = cell barcode)")
    pre.add_argument("--sample-key", help="Metadata column with the sample/donor ID")
    pre.add_argument("--condition-key", help="Metadata column with the condition (e.g. disease/control)")
    pre.add_argument("--nmads", type=float, default=5.0, help="MADs for counts/genes outliers (default 5)")
    pre.add_argument("--nmads-mt", type=float, default=3.0, help="MADs for mitochondrial %% outliers (default 3)")
    pre.add_argument("--max-pct-mt", type=float, default=None, help="Optional hard mitochondrial %% ceiling")
    pre.add_argument("--min-cells", type=int, default=3, help="Keep genes seen in at least this many cells")
    pre.add_argument("--no-doublets", action="store_true", help="Skip doublet detection")
    pre.add_argument("--normalization", choices=["log1p", "pearson"], default="log1p")
    pre.add_argument("--n-hvg", type=int, default=2000, help="Number of highly variable genes (default 2000)")
    pre.add_argument("--seed", type=int, default=0, help="Random seed")
    pre.add_argument("-q", "--quiet", action="store_true", help="Only print warnings and errors")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO, format="%(levelname)s: %(message)s")

    if args.command == "preprocess":
        qc = QCParams(
            sample_key=args.sample_key,
            nmads=args.nmads,
            nmads_mt=args.nmads_mt,
            max_pct_mt=args.max_pct_mt,
            min_cells=args.min_cells,
            remove_doublets=not args.no_doublets,
            random_state=args.seed,
        )
        norm = NormalizeParams(method=args.normalization, n_top_genes=args.n_hvg, batch_key=args.sample_key)
        try:
            result = preprocess(
                args.data,
                out_dir=args.out,
                sample_key=args.sample_key,
                condition_key=args.condition_key,
                metadata=args.metadata,
                qc=qc,
                normalization=norm,
            )
        except (FileNotFoundError, KeyError, ValueError) as err:
            print(f"Error: {err}", file=sys.stderr)
            return 1
        print(result.qc_summary.to_string())
        for name, path in result.files.items():
            print(f"{name}: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
