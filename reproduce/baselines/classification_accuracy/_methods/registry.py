"""Method registry for sequence classification benchmarks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import polars as pl

from reproduce.baselines.classification_accuracy.shared import get_device, load_contrasted_model
from .embedding_knn import EmbeddingBenchmarkConfig, ProtTuckerModel, run_embedding_knn_benchmark
from .mmseqs2 import run_mmseqs2_benchmark


@dataclass
class MethodConfig:
    """Configuration for a benchmark method."""

    name: str
    output_file: str
    skip_flag: str
    runner: Callable | None = None
    embedding_key: str | None = None
    model_loader: Callable | None = None
    model_checkpoint_arg: str | None = None
    distance_cutoff_arg: str | None = None
    use_position_mapping: bool = False


def create_method_registry() -> dict[str, MethodConfig]:
    return {
        "prostt5": MethodConfig(
            name="ProstT5_Baseline",
            output_file="prostt5_baseline_results.tsv",
            skip_flag="skip_prostt5",
            embedding_key="prostt5",
            distance_cutoff_arg="prostt5_distance_cutoff",
        ),
        "prott5": MethodConfig(
            name="ProtT5_Baseline",
            output_file="prott5_baseline_results.tsv",
            skip_flag="skip_prott5_baseline",
            embedding_key="prott5",
            distance_cutoff_arg="prott5_distance_cutoff",
            use_position_mapping=True,
        ),
        "prottucker": MethodConfig(
            name="ProtTucker",
            output_file="prottucker_results.tsv",
            skip_flag="skip_prottucker",
            embedding_key="prott5",
            model_loader=ProtTuckerModel.from_checkpoint,
            model_checkpoint_arg="tucker_checkpoint",
            distance_cutoff_arg="prottucker_distance_cutoff",
            use_position_mapping=True,
        ),
        "contrasted": MethodConfig(
            name="Contrasted",
            output_file="contrasted_results.tsv",
            skip_flag="skip_contrasted",
            embedding_key="prostt5",
            model_loader=load_contrasted_model,
            model_checkpoint_arg="model_path",
            distance_cutoff_arg="contrasted_distance_cutoff",
        ),
        "center_contrastive": MethodConfig(
            name="CenterContrastive",
            output_file="center_contrastive_results.tsv",
            skip_flag="skip_center_contrastive",
            embedding_key="prostt5",
            model_loader=load_contrasted_model,
            model_checkpoint_arg="center_contrastive_model_path",
            distance_cutoff_arg="contrasted_distance_cutoff",
        ),
        "mmseqs2": MethodConfig(
            name="MMseqs2",
            output_file="mmseqs2_results.tsv",
            skip_flag="skip_mmseqs2",
            runner=run_mmseqs2_benchmark,
        ),
    }


def run_embedding_method(method_config: MethodConfig, args) -> tuple[pl.DataFrame | None, float, int]:
    if method_config.embedding_key == "prott5":
        embedding_dir = args.prott5_embedding_dir
        if not embedding_dir.exists():
            return None, 0.0, 0
    else:
        embedding_dir = args.embedding_dir

    device = get_device()
    model = None
    if method_config.model_loader is not None:
        checkpoint = getattr(args, method_config.model_checkpoint_arg)
        if checkpoint is None or not checkpoint.exists():
            return None, 0.0, 0
        model = method_config.model_loader(checkpoint, device)

    distance_cutoff = (
        getattr(args, method_config.distance_cutoff_arg, 2.0)
        if method_config.distance_cutoff_arg
        else 2.0
    )

    config = EmbeddingBenchmarkConfig(
        name=method_config.name,
        embedding_dir=embedding_dir,
        labels_file=args.labels_file,
        query_fasta=args.query_fasta,
        lookup_fasta=args.lookup_fasta,
        k=args.k,
        distance_cutoff=distance_cutoff,
        batch_size=args.batch_size,
        model=model,
        device=device,
        use_position_mapping=method_config.use_position_mapping,
    )

    return run_embedding_knn_benchmark(config)
