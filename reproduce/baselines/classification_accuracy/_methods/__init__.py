"""Method implementations for sequence classification benchmarks."""

from .embedding_knn import EmbeddingBenchmarkConfig, run_embedding_knn_benchmark
from .mmseqs2 import run_mmseqs2_benchmark
from .registry import MethodConfig, create_method_registry, run_embedding_method

__all__ = [
    "EmbeddingBenchmarkConfig",
    "MethodConfig",
    "create_method_registry",
    "run_embedding_knn_benchmark",
    "run_embedding_method",
    "run_mmseqs2_benchmark",
]
