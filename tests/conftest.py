"""Keep CPU numerical tests reproducible across platforms."""

import os

# Benchmark workers exercise multiple thread counts independently.
os.environ.setdefault("OMP_NUM_THREADS", "1")
