# Exact Average-Linkage Clustering (`gavg`)

`gavg.cpp` implements exact average-linkage clustering in ContrasTED embedding space (`d <= 0.35`, constrained by fold-matched unit pairs with `TM >= 0.5` over `>= 70%` of both domains), invoked by `nsf_pipeline/s2_merge.py`.

## Build

```bash
g++ -O3 -std=c++17 -fopenmp reproduce/clustering/gavg.cpp -o reproduce/clustering/gavg
```

Then set `"gavg"` in `reproduce/clustering/nsf_pipeline/config.json` to the compiled binary path.
