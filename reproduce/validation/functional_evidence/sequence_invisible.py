"""E10b: S20 test accuracy for queries that sequence search and profile search cannot assign (post hoc, exploratory).

Replaces binning by pairwise identity, which conflicts with the S20 definition (no MMseqs2 hit at >= 20% identity and >= 80% coverage).
Tiers are nested and defined by the sequence methods' own failure, so no identity measure is needed:
  all                      1,028 test queries (Fig. 2a)
  sequence search fails    top MMseqs2 hit not in the true superfamily
  profile search also fails  and the HH-suite3 TEDLH search is also wrong or unavailable (69 queries have no profile)
MMseqs2 and HH-suite3 define the tiers, so they are not compared. Needs outputs/analysis/functional_evidence/sequence_detectability/e10_per_query.tsv (identity_benchmark.py).

    uv run --frozen --no-sync python reproduce/validation/functional_evidence/sequence_invisible.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/analysis/functional_evidence/sequence_detectability"
TIERS = (("all", "All queries"), ("seq_fails", "Sequence search fails"), ("seq_prof_fail", "Profile search also fails"))
MODELS = ("ContrasTED", "ContrasTED (CATH only)", "Foldseek (sensitive)", "TM-Vec (CATH)", "CATHe2", "ProstT5-AA‖3Di", "Foldclass", "Progres", "ProtTucker", "ProtT5")


def main() -> None:
    d = pd.read_csv(OUT / "e10_per_query.tsv", sep="\t")
    sets = {"all": d, "seq_fails": d[d["MMseqs2"] == 0], "seq_prof_fail": d[(d["MMseqs2"] == 0) & (d["HH-suite3"] == 0)]}
    rng = np.random.default_rng(20261113)
    rows = []
    for key, label in TIERS:
        g = sets[key]
        idx = rng.integers(0, len(g), (2000, len(g)))
        ref = g["ContrasTED"].to_numpy()
        for m in MODELS:
            x = g[m].to_numpy()
            boot, diff = x[idx].mean(1), (ref[idx] - x[idx]).mean(1)
            rows.append({"tier": key, "label": label, "n": len(g), "model": m, "acc": 100 * x.mean(), "lo": 100 * np.quantile(boot, 0.025), "hi": 100 * np.quantile(boot, 0.975),
                         "diff_vs_contrasted": 100 * (ref - x).mean(), "diff_lo": 100 * np.quantile(diff, 0.025), "diff_hi": 100 * np.quantile(diff, 0.975)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "e10_by_detectability.tsv", sep="\t", index=False)
    print(out.pivot(index="model", columns="tier", values="acc").reindex(columns=[t for t, _ in TIERS]).round(1).to_string())
    print(out.groupby("tier").n.first().to_dict())


if __name__ == "__main__":
    main()
