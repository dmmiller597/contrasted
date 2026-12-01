#!/usr/bin/env python3
"""CATH-only S20 output-dimension sweep for SI Figure S1.

Trains ``train/cath_s20_aa3di`` at dims 16-512 with the S20 split and
CATH-train 1-NN lookup. Default hardware is local Apple MPS; pass
``--device cuda`` on a CUDA box.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import tempfile
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EMB = PROJECT_ROOT / "data/embeddings/cath-s100-aa3di-concat-s20"
DEFAULT_OUT = PROJECT_ROOT / "outputs/output_dim_sweep_s20"
DEFAULT_DIMS = (16, 32, 64, 128, 256, 512)
RESULT_COLS = (
    "split",
    "output_dim",
    "seed",
    "status",
    "test_1nn",
    "val_knn",
    "run_dir",
    "error",
)


def _metrics_csv(run_dir: Path) -> Path | None:
    path = run_dir / "csv_logs/metrics.csv"
    return path if path.is_file() else None


def _last_float(rows: list[dict[str, str]], column: str) -> float | None:
    values: list[float] = []
    for row in rows:
        raw = (row.get(column) or "").strip()
        if raw:
            values.append(float(raw))
    return values[-1] if values else None


def _read_knn(run_dir: Path) -> tuple[float | None, float | None]:
    path = _metrics_csv(run_dir)
    if path is None:
        return None, None
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    test = _last_float(rows, "test/knn_accuracy")
    val = max(
        (float(row["val/knn_accuracy"]) for row in rows if row["val/knn_accuracy"]),
        default=None,
    )
    return test, val


def _load_done(results_path: Path) -> set[tuple[int, int]]:
    if not results_path.exists():
        return set()
    with results_path.open(newline="") as fh:
        return {
            (int(row["output_dim"]), int(row["seed"]))
            for row in csv.DictReader(fh, delimiter="\t")
            if row.get("status") == "ok"
        }


def _append(results_path: Path, row: dict[str, str]) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not results_path.exists() or results_path.stat().st_size == 0
    with results_path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_COLS, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in RESULT_COLS})


def _write_plot_tsv(results_path: Path, plot_tsv: Path) -> None:
    if not results_path.exists():
        return
    with results_path.open(newline="") as fh:
        rows = [
            r
            for r in csv.DictReader(fh, delimiter="\t")
            if r.get("status") == "ok"
        ]
    plot_tsv.parent.mkdir(parents=True, exist_ok=True)
    with plot_tsv.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["split", "output_dim", "seed", "accuracy"],
            delimiter="\t",
        )
        writer.writeheader()
        for row in sorted(
            rows, key=lambda r: (int(r["output_dim"]), int(r["seed"]))
        ):
            writer.writerow(
                {
                    "split": "S20",
                    "output_dim": row["output_dim"],
                    "seed": row["seed"],
                    "accuracy": row["test_1nn"],
                }
            )


def _train_one(args: argparse.Namespace, dim: int) -> Path:
    run_dir = Path(args.output_root) / f"dim{dim}_s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if _metrics_csv(run_dir) is not None:
        score, _ = _read_knn(run_dir)
        if (run_dir / "projection_head.pt").is_file() and score is not None:
            return run_dir
        run_dir = Path(tempfile.mkdtemp(prefix=f"{run_dir.name}_retry_", dir=run_dir.parent))
    executable = PROJECT_ROOT / ".venv/bin/contrasted"
    cmd = [
        str(executable) if executable.is_file() else shutil.which("contrasted") or "contrasted",
        "train", "--config", "configs/train/cath_s20_aa3di.yaml",
        "--seed", str(args.seed), "--output-dim", str(dim),
        "--embedding-dir", str(args.embedding_dir.resolve()), "--output-dir", str(run_dir.resolve()),
        "--num-workers", str(args.num_workers), "--device", args.device, "--precision", args.precision,
        "--max-epochs", str(args.max_epochs),
        "--deterministic" if args.deterministic else "--no-deterministic",
    ]
    log_path = run_dir / "train.log"
    print(f"[train] dim={dim} seed={args.seed} -> {run_dir}", flush=True)
    with log_path.open("w") as log_fh:
        subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            check=True,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-dir", type=Path, default=DEFAULT_EMB)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dims", type=int, nargs="+", default=list(DEFAULT_DIMS))
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="If set, run these seeds instead of --seed.",
    )
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()

    results_path = args.output_root / "results.tsv"
    plot_tsv = args.output_root / "accuracy_vs_output_dim.tsv"
    seeds = args.seeds if args.seeds is not None else [args.seed]
    done = _load_done(results_path)
    pending = [
        (dim, seed)
        for seed in seeds
        for dim in args.dims
        if (dim, seed) not in done
    ]
    print(
        f"S20 CATH-only dim sweep: {len(done)} done, {len(pending)} pending",
        flush=True,
    )
    for dim, seed in pending:
        args.seed = seed
        try:
            run_dir = _train_one(args, dim)
        except subprocess.CalledProcessError as exc:
            _append(
                results_path,
                {
                    "split": "S20",
                    "output_dim": str(dim),
                    "seed": str(seed),
                    "status": "error",
                    "test_1nn": "",
                    "val_knn": "",
                    "run_dir": str(args.output_root / f"dim{dim}_s{seed}"),
                    "error": f"train_exit_{exc.returncode}",
                },
            )
            raise SystemExit(
                f"train failed dim={dim} seed={seed}; see train.log"
            ) from exc
        test_knn, val_knn = _read_knn(run_dir)
        if test_knn is None:
            _append(
                results_path,
                {
                    "split": "S20",
                    "output_dim": str(dim),
                    "seed": str(seed),
                    "status": "error",
                    "test_1nn": "",
                    "val_knn": "" if val_knn is None else f"{val_knn:.6f}",
                    "run_dir": str(run_dir),
                    "error": "no_test_knn",
                },
            )
            raise SystemExit(f"no test/knn_accuracy in {run_dir}")
        _append(
            results_path,
            {
                "split": "S20",
                "output_dim": str(dim),
                "seed": str(seed),
                "status": "ok",
                "test_1nn": f"{test_knn:.6f}",
                "val_knn": "" if val_knn is None else f"{val_knn:.6f}",
                "run_dir": str(run_dir),
                "error": "",
            },
        )
        print(
            f"[done] dim={dim} seed={seed} test 1-NN {100 * test_knn:.1f}%",
            flush=True,
        )

    _write_plot_tsv(results_path, plot_tsv)
    print(f"plot TSV -> {plot_tsv}", flush=True)


if __name__ == "__main__":
    main()
