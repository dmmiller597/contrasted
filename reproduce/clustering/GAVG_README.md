# Exact Average-Linkage Clustering (`gavg`)

The putative novel-superfamily discovery workflow (`nsf_pipeline/s2_merge.py`) runs exact average-linkage clustering in ContrasTED embedding space (`d <= 0.35`, constrained by fold-matched unit pairs with `TM >= 0.5` over `>= 70%` of both domains).

## Retrieving `gavg.cpp` from SAN (Pre-Release Checklist)

Before tagging the public GitHub release (`v1.0.0`), copy `gavg.cpp` from the UCL SAN directory into this folder (`reproduce/clustering/gavg.cpp`):

```bash
scp cs:/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/pool_graph_2026-11-18/gavg.cpp \
    reproduce/clustering/gavg.cpp
```

## Build

```bash
g++ -O3 -std=c++17 -fopenmp reproduce/clustering/gavg.cpp -o reproduce/clustering/gavg
```

Then set `"gavg"` in `reproduce/clustering/nsf_pipeline/config.json` to the compiled binary path.
