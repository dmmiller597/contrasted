"""Conformal threshold, POST HOC sensitivity (not in PRESPEC.md): absent-superfamily loss counting an assignment as an error only when ECOD does not place
the withheld query and its nearest reference in the same homologous group (H-group). Unmappable pairs count as errors (conservative).

Motivation (seen after the prespecified run): at d <= 0.25, 48 of 51 H50 false assignments were to CATH superfamilies in the same ECOD H-group (g2_ecod_adjudication).

    uv run --frozen --no-sync python analysis/natcomms_v6/conformal/c3_ecod_sensitivity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c2_conformal as C  # noqa: E402

MAP = C.ROOT / "outputs/natcomms_figures_2026-10-29/ws_g_fig3_calibration/g2_ecod_adjudication/g2_domain_map.tsv.gz"


def main() -> None:
    m = pd.read_csv(MAP, sep="\t")
    h = {r.domain: ".".join(str(r.f_id).split(".")[:2]) for r in m.itertuples() if r.status == "mapped"}
    W = pd.read_csv(C.D / "withheld_h50.tsv", sep="\t")
    W["same_h"] = [h.get(q) is not None and h.get(q) == h.get(t) for q, t in zip(W["query_id"], W["nn"])]
    W["ok"] = (W["ratio"] >= C.RATIO) & ~W["same_h"]  # only cross-homology assignments count as losses
    P, H = C.load_known("prod_s40"), C.load_known("h50")
    l2h = C.crc_absent(W["d"].to_numpy(), W["ok"].to_numpy(), W["true_sf"].to_numpy(), C.A2)
    l2p = C.map_by_acceptance(H, P, l2h) if l2h != float("inf") else float("inf")
    res = json.loads((C.D / "results.json").read_text())
    lam1 = res["lambda_1"]["test_only"] if res["lambda_1"]["deployed_from"] == "test_only" else res["lambda_1"]["pooled"]
    lam = min(lam1, l2p)
    out = {"posthoc": True, "nn_same_ecod_h_share": float(W["same_h"].mean()), "lambda_2_h50": l2h, "lambda_2_production": l2p, "lambda_1": lam1, "lambda": lam,
           "binding": "risk_1_known" if lam1 <= l2p else "risk_2_absent", "known_at_lambda": C.known_metrics(P, lam),
           "absent_cross_homology_at_h50_matched": {}}
    for tag, lp in (("lambda", lam), ("d025", 0.25), ("lambda_pooled_1", res["lambda_1"]["pooled"])):
        target = C.acceptance(P, lp)
        dd = sorted(H.loc[H["ok"], "d"])
        k = min(int(round(target * len(H))), len(dd))
        lh = dd[k - 1]
        a = (W["d"] <= lh) & (W["ratio"] >= C.RATIO)
        cross = a & ~W["same_h"]
        out["absent_cross_homology_at_h50_matched"][tag] = {"lambda_production": lp, "lambda_h50": lh, "assigned": int(a.sum()), "cross_homology": int(cross.sum()),
                                                           "rate_sf_weighted_cross": float(cross.groupby(W["true_sf"]).mean().mean()), "rate_sf_weighted_raw": float(a.groupby(W["true_sf"]).mean().mean())}
    (C.D / "results_ecod_posthoc.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
