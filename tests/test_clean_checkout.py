"""Import the public reproduction drivers from an isolated Git archive."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_clean_git_archive_imports(tmp_path):
    if not (ROOT / "reproduce").is_dir():
        pytest.skip("Source archive excludes the optional reproduction suite.")
    for module in ("matplotlib", "pandas", "polars"):
        pytest.importorskip(module)
    tracked = ("reproduce", "browser", "src")
    work = tmp_path / "source"
    work.mkdir()
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--", *tracked], cwd=ROOT
    )
    if changes:
        # Exercise local changes without touching the user's Git index.
        files = subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
                "--",
                *tracked,
            ],
            cwd=ROOT,
        )
        for name in set(os.fsdecode(files).split("\0")) - {""}:
            source = ROOT / name
            if source.is_file():
                target = work / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        subprocess.run(["git", "init", "-q", str(work)], check=True)
        subprocess.run(["git", "add", "."], cwd=work, check=True)
        ref = subprocess.check_output(
            ["git", "write-tree"], cwd=work, text=True
        ).strip()
        source_repo = work
    else:
        ref, source_repo = "HEAD", ROOT

    archive = tmp_path / "checkout.tar"
    subprocess.run(
        ["git", "archive", "--output", str(archive), ref, *tracked],
        cwd=source_repo,
        check=True,
    )
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    shutil.unpack_archive(archive, checkout)
    env = {
        **os.environ,
        "PYTHONPATH": str(checkout / "src"),
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(tmp_path / "matplotlib"),
        "OMP_NUM_THREADS": "1",
    }
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from pathlib import Path

from browser import serve
from contrasted import search
from reproduce.baselines.runtime import benchmark_release
from reproduce.figures import figure_1_overview
from reproduce.tables import table_1_classification
from reproduce.validation.conformal import calibrate_thresholds

assert Path(search.__file__).is_relative_to(Path.cwd())
assert figure_1_overview.STEM == "figure_1_overview_panels_cde"
assert callable(table_1_classification.main)
assert callable(benchmark_release.verify)
assert callable(calibrate_thresholds.main)
assert serve.NAMES.is_file()
assert (serve.STATIC / "index.html").is_file()
""",
        ],
        cwd=checkout,
        env=env,
        check=True,
        timeout=45,
    )
