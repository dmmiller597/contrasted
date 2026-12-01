"""Regression checks for the frozen S20 query predictions."""

import csv
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/s20"


def read_tsv(name):
    with (FIXTURES / f"{name}.tsv").open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def test_preserved_precision_difference():
    prod16, prod32 = map(read_tsv, ("production_fp16", "production_fp32"))
    assert len(prod16) == len(prod32) == 1028
    assert [list(row.values())[:3] for row in prod16] == [
        list(row.values())[:3] for row in prod32
    ]
    assert sum(row["predicted_annotation"] == "unknown" for row in prod32) == 2
    assert sum(row["query_id"] == row["top1_db_id"] for row in prod32) == 952
    cal16, cal32 = map(read_tsv, ("calibration_fp16", "calibration_fp32"))
    changed = []
    for old, new in zip(cal16, cal32, strict=True):
        assert old["query_id"] == new["query_id"]
        if old["top1_db_id"] != new["top1_db_id"]:
            changed.append(old["query_id"])
    summary = json.loads((FIXTURES / "summary.json").read_text())
    assert len(changed) == 7
    assert changed == summary["calibration_changed_ids"]


def test_locked_search_results():
    if not (ROOT / "reproduce").is_dir():
        pytest.skip("Source archive excludes reproduction benchmark.")
    if (
        not (ROOT / "checkpoints/cath_s95_index.pt").is_file()
        or not (
            ROOT / "data/embeddings/cath-s100-aa3di-concat-s20/embeddings.npy"
        ).is_file()
        or not all(
            (ROOT / f"checkpoints/production/aa3di_s20_seed{seed}_head.pt").is_file()
            for seed in (40, 41, 42)
        )
    ):
        pytest.skip("The locked scientific inputs are distributed separately.")
    from reproduce.baselines.runtime.benchmark_release import verify

    old_threads = torch.get_num_threads()
    try:
        results = verify(ROOT, threads=1)
    finally:
        torch.set_num_threads(old_threads)
    assert [results[f"table1_seed{seed}"]["correct"] for seed in (40, 41, 42)] == [
        949,
        960,
        955,
    ]
