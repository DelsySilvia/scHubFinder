"""Command-line interface: ``schubfinder preprocess DATA --out results/``."""

from __future__ import annotations

import argparse
import logging
import sys

from . import __version__
from .normalize import NormalizeParams
from .pipeline import cluster_and_annotate, find_biomarkers, interpret, preprocess
from .report import build_report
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

    clu = sub.add_parser("cluster", help="Batch correction, clustering and cell-type labels on preprocessed data.")
    clu.add_argument("data", help="preprocessed.h5ad from 'schubfinder preprocess'")
    clu.add_argument("--out", required=True, help="Output folder")
    _add_cluster_args(clu)

    run = sub.add_parser("run", help="preprocess + cluster in one go.")
    run.add_argument("data", help="Data file or 10x folder")
    run.add_argument("--out", required=True, help="Output folder")
    run.add_argument("--metadata", help="Per-cell metadata table (CSV/TSV, first column = cell barcode)")
    run.add_argument("--sample-key", help="Metadata column with the sample/donor ID")
    run.add_argument("--condition-key", help="Metadata column with the condition (e.g. disease/control)")
    run.add_argument("--no-doublets", action="store_true", help="Skip doublet detection")
    run.add_argument("--n-hvg", type=int, default=2000, help="Number of highly variable genes (default 2000)")
    _add_cluster_args(run)
    _add_biomarker_args(run, with_keys=False)
    _add_interpret_args(run)

    bio = sub.add_parser("biomarkers", help="Disease-vs-control biomarkers and co-expression hub genes per cell type.")
    bio.add_argument("data", help="clustered.h5ad from 'schubfinder cluster' or 'run'")
    bio.add_argument("--out", required=True, help="Output folder")
    _add_biomarker_args(bio, with_keys=True)
    bio.add_argument("--seed", type=int, default=0, help="Random seed")
    bio.add_argument("-q", "--quiet", action="store_true", help="Only print warnings and errors")

    itp = sub.add_parser("interpret", help="Hub genes (protein network) and pathways from a results folder.")
    itp.add_argument("out", help="Results folder written by 'biomarkers' or 'run'")
    _add_interpret_args(itp)
    itp.add_argument("--seed", type=int, default=0, help="Random seed")
    itp.add_argument("-q", "--quiet", action="store_true", help="Only print warnings and errors")

    app = sub.add_parser("app", help="Open the point-and-click web app in your browser.")
    app.add_argument("--port", type=int, default=8501, help="Port (default 8501)")
    app.add_argument("--max-upload-mb", type=int, default=4000, help="Largest file the app accepts (default 4000 MB)")

    rep = sub.add_parser("report", help="Rebuild report.html from a results folder.")
    rep.add_argument("out", help="Results folder")
    rep.add_argument("-q", "--quiet", action="store_true", help="Only print warnings and errors")
    return parser


def _add_interpret_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--species", choices=["human", "mouse"], help="Default: guessed from gene names")
    p.add_argument("--string-score", type=int, default=700, help="STRING minimum combined score 0-1000 (default 700)")
    p.add_argument("--edge-list", help="Offline interaction file (CSV/TSV: gene_a, gene_b, score) instead of STRING")
    p.add_argument("--gene-sets", nargs="*", default=None,
                   help="Enrichr library names/prefixes or .gmt files (default: MSigDB_Hallmark Reactome "
                        "GO_Biological_Process)")
    p.add_argument("--no-network", action="store_true", help="Skip protein network hub genes")
    p.add_argument("--no-enrichment", action="store_true", help="Skip pathway enrichment")
    p.add_argument("--no-gsea", action="store_true", help="Only over-representation, no GSEA")
    p.add_argument("--keep-technical-genes", action="store_true",
                   help="Keep mitochondrial, ribosomal protein and haemoglobin genes in the hub-gene and "
                        "pathway steps (left out by default)")


def _interpret_kwargs(args) -> dict:
    kw = dict(species=args.species, required_score=args.string_score, edge_list=args.edge_list,
              network=not args.no_network, enrichment=not args.no_enrichment, gsea=not args.no_gsea,
              exclude_technical=not args.keep_technical_genes, random_state=args.seed)
    if args.gene_sets:
        kw["gene_sets"] = args.gene_sets
    return kw


def _add_biomarker_args(p: argparse.ArgumentParser, with_keys: bool) -> None:
    if with_keys:
        p.add_argument("--condition-key", help="Condition column (default: the one given to preprocess)")
        p.add_argument("--sample-key", help="Sample/donor column (default: the one given to preprocess)")
    p.add_argument("--reference", help="Control level of the condition (guessed from names like 'control')")
    p.add_argument("--covariates", nargs="*", help="Sample-level columns to adjust for (e.g. sex age)")
    p.add_argument("--alpha", type=float, default=0.05, help="False discovery rate cut-off (default 0.05)")
    p.add_argument("--n-top", type=int, default=20, help="Biomarkers reported per cell type (default 20)")
    p.add_argument("--n-bootstrap", type=int, default=50, help="Donor bootstrap rounds for the panel (default 50)")
    p.add_argument("--no-panel", action="store_true", help="Skip LASSO marker panel")
    p.add_argument("--no-modules", action="store_true", help="Skip co-expression modules")
    p.add_argument("--metacell-size", type=int, default=25, help="Cells per metacell (default 25)")


def _biomarker_kwargs(args) -> dict:
    return dict(reference=args.reference, covariates=args.covariates, alpha=args.alpha, n_top=args.n_top,
                n_bootstrap=args.n_bootstrap, panel=not args.no_panel, modules=not args.no_modules,
                metacell_size=args.metacell_size, random_state=args.seed)


def _print_biomarkers(res) -> None:
    if len(res.biomarkers):
        print("Top biomarkers per cell type:")
        for (ct, comp), sub in res.biomarkers.groupby(["cell_type", "comparison"]):
            print(f"  {ct} ({comp}): {', '.join(sub['gene'].head(10))}")
    else:
        print("No significant biomarkers at this false discovery rate.")
    if len(res.modules) and res.modules["disease_module"].any():
        print("Disease-associated co-expression modules (top hub genes):")
        for _, row in res.modules[res.modules["disease_module"]].iterrows():
            print(f"  {row['cell_type']} {row['module']} ({row['direction']}): {row['top_hubs']}")
    for name, path in res.files.items():
        print(f"{name}: {path}")


def _add_cluster_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--batch-key", help="Column to batch-correct on (default: the sample column)")
    p.add_argument("--integration", choices=["harmony", "none"], default="harmony")
    p.add_argument("--n-pcs", type=int, default=50, help="Principal components (default 50)")
    p.add_argument("--resolution", type=float, default=1.0, help="Leiden resolution; higher = more clusters")
    p.add_argument("--n-neighbors", type=int, default=15, help="Neighbours per cell (default 15)")
    p.add_argument("--cell-type-key", help="Use this existing column as cell-type labels")
    p.add_argument("--celltypist-model", help="CellTypist model name (e.g. Immune_All_Low.pkl) or .pkl file")
    p.add_argument("--markers", help="Marker genes: JSON {type: [genes]} or CSV/TSV with columns cell_type, gene")
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument("-q", "--quiet", action="store_true", help="Only print warnings and errors")


def _cluster_kwargs(args) -> dict:
    return dict(
        batch_key=args.batch_key,
        integration=args.integration,
        n_comps=args.n_pcs,
        resolution=args.resolution,
        n_neighbors=args.n_neighbors,
        cell_type_key=args.cell_type_key,
        celltypist_model=args.celltypist_model,
        markers=args.markers,
        random_state=args.seed,
    )


def launch_app(port: int = 8501, max_upload_mb: int = 4000) -> int:
    """Start the Streamlit app (needs: pip install 'schubfinder[app]')."""
    import importlib.util
    import subprocess
    from pathlib import Path

    if importlib.util.find_spec("streamlit") is None:
        print("The web app needs Streamlit: pip install 'schubfinder[app]'", file=sys.stderr)
        return 1
    import time
    import urllib.request
    import webbrowser

    script = Path(__file__).with_name("app.py")
    # headless: Streamlit then skips its first-run "Email:" question in the terminal; we open
    # the browser ourselves once the app answers.
    cmd = [sys.executable, "-m", "streamlit", "run", str(script), "--server.port", str(port),
           "--server.maxUploadSize", str(max_upload_mb), "--browser.gatherUsageStats", "false",
           "--server.headless", "true", "--server.address", "localhost"]
    from schubfinder.app import THEME_OPTIONS

    for option, value in THEME_OPTIONS.items():  # the app's light and dark colours
        cmd += [f"--{option}", value]
    url = f"http://localhost:{port}"
    proc = subprocess.Popen(cmd)
    try:
        for _ in range(120):
            if proc.poll() is not None:
                return proc.returncode
            try:
                urllib.request.urlopen(f"{url}/_stcore/health", timeout=2)
                break
            except OSError:
                time.sleep(1)
        print(f"\nscHubFinder is running at {url} (opening it in your browser).\n"
              f"Results are saved in: {Path.cwd() / 'results'}\n"
              "Keep this window open while you use the app; close it or press Ctrl+C to stop.\n")
        webbrowser.open(url)
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "app":
        return launch_app(args.port, args.max_upload_mb)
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
    elif args.command in ("cluster", "run"):
        try:
            data = args.data
            if args.command == "run":
                pre = preprocess(
                    args.data,
                    out_dir=args.out,
                    sample_key=args.sample_key,
                    condition_key=args.condition_key,
                    metadata=args.metadata,
                    qc=QCParams(sample_key=args.sample_key, remove_doublets=not args.no_doublets,
                                random_state=args.seed),
                    normalization=NormalizeParams(n_top_genes=args.n_hvg, batch_key=args.sample_key),
                )
                print(pre.qc_summary.to_string())
                data = pre.adata
            result = cluster_and_annotate(data, out_dir=args.out, **_cluster_kwargs(args))
            print("Cells per cell type and sample:")
            print(result.qc_summary.to_string())
            for name, path in result.files.items():
                print(f"{name}: {path}")
            if args.command == "run" and args.condition_key:
                _print_biomarkers(find_biomarkers(result.adata, out_dir=args.out, **_biomarker_kwargs(args)))
                files = interpret(args.out, **_interpret_kwargs(args))
                print(f"report: {files['report']}")
        except (FileNotFoundError, KeyError, ValueError) as err:
            print(f"Error: {err}", file=sys.stderr)
            return 1
    elif args.command == "biomarkers":
        try:
            res = find_biomarkers(args.data, out_dir=args.out, condition_key=args.condition_key,
                                  sample_key=args.sample_key, **_biomarker_kwargs(args))
        except (FileNotFoundError, KeyError, ValueError) as err:
            print(f"Error: {err}", file=sys.stderr)
            return 1
        _print_biomarkers(res)
    elif args.command == "interpret":
        try:
            files = interpret(args.out, **_interpret_kwargs(args))
        except (FileNotFoundError, KeyError, ValueError) as err:
            print(f"Error: {err}", file=sys.stderr)
            return 1
        for name, path in files.items():
            print(f"{name}: {path}")
    elif args.command == "report":
        print(f"report: {build_report(args.out)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
