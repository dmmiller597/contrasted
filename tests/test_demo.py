"""Run the packaged offline example through the public CLI."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

from contrasted.cli import main

DEMO = Path(__file__).resolve().parents[1] / "examples/demo"


def test_demo_matches_expected_annotations(tmp_path):
    output = tmp_path / "demo.tsv"
    main(
        [
            "annotate",
            "--input",
            str(DEMO / "queries.fasta"),
            "--embedding-dir",
            str(DEMO / "embeddings"),
            "--head",
            str(DEMO / "demo_head.pt"),
            "--index",
            str(DEMO / "demo_index.pt"),
            "--output",
            str(output),
            "--device",
            "cpu",
            "--num-threads",
            "1",
            "--no-distance",
            "--confidence",
        ]
    )
    assert output.read_bytes() == (DEMO / "expected_annotations.tsv").read_bytes()
    with output.open(newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    assert len(rows) == 20
    assert sum(row["predicted_annotation"] == "unknown" for row in rows) == 2


def test_rebuild_demo_from_manuscript_inputs(tmp_path):
    root = DEMO.parents[1]
    builder = root / "reproduce/release/build_offline_demo.py"
    inputs = [
        builder,
        root / "checkpoints/production/aa3di_s20_seed40_head.pt",
        root / "data/embeddings/cath-s100-aa3di-concat-s20/embeddings.npy",
        root / "data/cath_s20_split/test.fasta",
    ]
    if not all(path.is_file() for path in inputs):
        pytest.skip("Rebuilding the demo requires the S20 release inputs.")
    subprocess.run(
        [sys.executable, str(builder), "--output", str(tmp_path)], check=True
    )
    for name in ("queries.fasta", "expected_annotations.tsv"):
        assert (tmp_path / name).read_bytes() == (DEMO / name).read_bytes()
