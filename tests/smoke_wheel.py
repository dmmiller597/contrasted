#!/usr/bin/env python3
"""Install the wheel with its dependencies in a new out-of-tree virtualenv."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def main(wheel: Path) -> None:
    wheel = wheel.resolve()
    with tempfile.TemporaryDirectory(prefix="contrasted-wheel-test-") as directory:
        work = Path(directory)
        if work.resolve().is_relative_to(ROOT):
            raise ValueError(
                "The wheel test needs a temporary directory outside the repo."
            )
        bin_dir = work / ("venv/Scripts" if os.name == "nt" else "venv/bin")
        python = bin_dir / ("python.exe" if os.name == "nt" else "python")
        cli = bin_dir / ("contrasted.exe" if os.name == "nt" else "contrasted")
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"PYTHONPATH", "VIRTUAL_ENV"}
        }
        subprocess.run(
            ["uv", "venv", "--python", sys.executable, str(work / "venv")],
            cwd=work,
            env=env,
            check=True,
        )
        subprocess.run(
            ["uv", "pip", "install", "--python", str(python), str(wheel)],
            cwd=work,
            env=env,
            check=True,
        )
        origin = subprocess.check_output(
            [str(python), "-c", "import contrasted; print(contrasted.__file__)"],
            cwd=work,
            env=env,
            text=True,
        )
        assert Path(origin.strip()).is_relative_to(work / "venv")
        for command in (
            "",
            "annotate",
            "embed",
            "concat",
            "make-db",
            "train",
            "download",
        ):
            args = [command] if command else []
            subprocess.run(
                [str(cli), *args, "--help"],
                cwd=work,
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
            )
        shutil.copytree(ROOT / "examples/demo", work / "demo")
        start = perf_counter()
        subprocess.run(
            [
                str(cli),
                "annotate",
                "--input",
                "demo/queries.fasta",
                "--embedding-dir",
                "demo/embeddings",
                "--head",
                "demo/demo_head.pt",
                "--index",
                "demo/demo_index.pt",
                "--output",
                "annotations.tsv",
                "--device",
                "cpu",
                "--num-threads",
                "1",
                "--no-distance",
                "--confidence",
            ],
            cwd=work,
            env=env,
            check=True,
            timeout=30,
        )
        elapsed = perf_counter() - start
        assert (work / "annotations.tsv").read_bytes() == (
            work / "demo/expected_annotations.tsv"
        ).read_bytes()
        print(f"Fresh wheel installation matched demo TSV in {elapsed:.2f} s.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
