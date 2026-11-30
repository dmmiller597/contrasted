"""Conformal threshold, final analysis (Amendment 2): one target, alpha = 2.5%, for both errors; absent risk weighted by domain.

Error 1 (known superfamily): wrong superfamily, 1,542 S20 validation + test queries, production seed 40.
Error 2 (absent superfamily): any superfamily, 1,401 H50-withheld domains (H50 model), mapped to the production model by matched known-query acceptance.
Writes outputs/natcomms_v6/conformal/final.json, final_curves.tsv, final_checks.tsv and the manuscript macros
_contrasted-manuscript/resources/generated/conformal_stats.tex.

    uv run --frozen --no-sync python analysis/natcomms_v6/conformal/c6_final.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c2_conformal as K  # noqa: E402

ALPHA, CUT = 0.025, 0.25
MACROS = K.ROOT / "_contrasted-manuscript/resources/generated/conformal_stats.tex"
ECOD = K.ROOT / "outputs/natcomms_figures_2026-10-29/ws_g_fig3_calibration/g2_ecod_adjudication/g2_domain_map.tsv.gz"
rng = np.random.default_rng(0)


def crc_domain(d, ok, alpha):
    n = len(d)
    k = int(np.floor(alpha * (n + 1) - 1))
    acc = np.sort(d[ok])
    return float(np.nextafter(acc[k], -1)) if k < len(acc) else float("inf")


def h50_lambda_at(P, H, lp):
    dd = np.sort(H.loc[H["ok"], "d"].to_numpy())
    k = min(int(round(K.acceptance(P, lp) * len(H))), len(dd))
    return float(dd[k - 1]) if k > 0 else 0.0


def absent_at(W, lh):
    a = ((W["d"] <= lh) & W["ok"]).to_numpy()
    return a


def main() -> None:
    P, H = K.load_known("prod_s40"), K.load_known("h50")
    W = pd.read_csv(K.D / "withheld_h50.tsv", sep="\t")
    W["ok"] = W["ratio"] >= K.RATIO
    nk, nw = len(P), len(W)

    l1 = K.crc_known(P["d"].to_numpy(), P["ok"].to_numpy(), P["right"].to_numpy(), ALPHA)
    l2h = crc_domain(W["d"].to_numpy(), W["ok"].to_numpy(), ALPHA)
    l2 = K.map_by_acceptance(H, P, l2h)
    lam = min(l1, l2)

    m = K.known_metrics(P, CUT)
    ci = K.boot_known(P, CUT)
    lh = h50_lambda_at(P, H, CUT)
    a = absent_at(W, lh)
    # domain-level bootstrap and superfamily-cluster bootstrap for the absent rate
    idx = rng.integers(0, nw, (2000, nw))
    dom_ci = np.quantile(a[idx].mean(1), [0.025, 0.975])
    per = pd.DataFrame({"sf": W["true_sf"], "a": a}).groupby("sf")["a"].agg(["sum", "size"]).to_numpy()
    j = rng.integers(0, len(per), (2000, len(per)))
    sf_ci = np.quantile(per[j, 0].sum(1) / per[j, 1].sum(1), [0.025, 0.975])
    emap = pd.read_csv(ECOD, sep="\t")
    h = {r.domain: ".".join(str(r.f_id).split(".")[:2]) for r in emap.itertuples() if r.status == "mapped"}
    same_h = np.array([h.get(q) is not None and h.get(q) == h.get(t) for q, t in zip(W["query_id"], W["nn"])])
    res = {
        "alpha": ALPHA, "cutoff": CUT, "known_n": nk, "absent_n": nw, "absent_superfamilies": int(W["true_sf"].nunique()),
        "lambda_known": l1, "lambda_absent_h50": l2h, "lambda_absent": l2, "lambda": lam, "binding": "absent" if l2 <= l1 else "known",
        "allowed_known": int(np.floor(ALPHA * (nk + 1) - 1)), "allowed_absent": int(np.floor(ALPHA * (nw + 1) - 1)),
        "at_cutoff": {
            "known": {**m, "assigned_share": m["assigned"] / nk, "unassigned_share": 1 - m["assigned"] / nk, **ci, "bound": (m["wrong"] + 1) / (nk + 1)},
            "absent": {"h50_lambda": lh, "assigned": int(a.sum()), "rate": float(a.mean()), "rate_ci_domain": dom_ci.tolist(), "rate_ci_superfamily": sf_ci.tolist(),
                       "bound": (a.sum() + 1) / (nw + 1), "superfamilies_affected": int(pd.Series(a).groupby(W["true_sf"]).sum().gt(0).sum()),
                       "same_ecod_h": int((a & same_h).sum())},
        },
    }

    # checks: 1,000 2:1 re-splits (known; absent by domain) and whole-superfamily 5-fold CV (200x); fixed-cutoff whole-superfamily folds
    chk = []
    for r in range(1000):
        q = rng.permutation(nk)
        c, e = P.iloc[q[: 2 * nk // 3]], P.iloc[q[2 * nk // 3 :]]
        lk = K.crc_known(c["d"].to_numpy(), c["ok"].to_numpy(), c["right"].to_numpy(), ALPHA)
        p = rng.permutation(nw)
        cw, ew = W.iloc[p[: 2 * nw // 3]], W.iloc[p[2 * nw // 3 :]]
        la = crc_domain(cw["d"].to_numpy(), cw["ok"].to_numpy(), ALPHA)
        chk.append({"kind": "resplit", "rep": r, "known_lambda": lk, "known_wrong": K.known_metrics(e, lk)["wrong_rate"], "absent_lambda_h50": la,
                    "absent_rate": float(((ew["d"] <= la) & ew["ok"]).mean())})
    sfs = np.array(sorted(W["true_sf"].unique()))
    for r in range(200):
        for k, fold in enumerate(np.array_split(rng.permutation(sfs), 5)):
            cal, ev = W[~W["true_sf"].isin(fold)], W[W["true_sf"].isin(fold)]
            la = crc_domain(cal["d"].to_numpy(), cal["ok"].to_numpy(), ALPHA)
            chk.append({"kind": "sf_cv", "rep": r, "fold": k, "absent_lambda_h50": la, "absent_rate": float(((ev["d"] <= la) & ev["ok"]).mean()),
                        "absent_rate_fixed_cutoff": float(((ev["d"] <= lh) & ev["ok"]).mean())})
    ch = pd.DataFrame(chk)
    ch.to_csv(K.D / "final_checks.tsv", sep="\t", index=False)
    rs, cv = ch[ch.kind == "resplit"], ch[ch.kind == "sf_cv"]
    res["checks"] = {"resplit_known_mean": float(rs.known_wrong.mean()), "resplit_absent_mean": float(rs.absent_rate.mean()),
                     "resplit_known_lambda_q": rs.known_lambda.quantile([0.05, 0.5, 0.95]).tolist(), "resplit_absent_lambda_h50_q": rs.absent_lambda_h50.quantile([0.05, 0.5, 0.95]).tolist(),
                     "sf_cv_absent_mean": float(cv.absent_rate.mean()), "sf_cv_fixed_cutoff_mean": float(cv.absent_rate_fixed_cutoff.mean()),
                     "sf_cv_fixed_cutoff_share_above": float((cv.absent_rate_fixed_cutoff > ALPHA).mean())}

    # seeds
    seeds = {}
    for s in ("prod_s40", "prod_s41", "prod_s42"):
        F = K.load_known(s)
        a1 = K.crc_known(F["d"].to_numpy(), F["ok"].to_numpy(), F["right"].to_numpy(), ALPHA)
        a2 = K.map_by_acceptance(H, F, l2h)
        lm = min(a1, a2)
        seeds[s] = {"lambda_known": a1, "lambda_absent": a2, "lambda": lm, **K.known_metrics(F, lm), "at_025": K.known_metrics(F, CUT)}
    res["seeds"] = seeds

    # curves (production scale)
    rows = []
    for g in np.round(np.arange(0.05, 0.45001, 0.0025), 4):
        mk = K.known_metrics(P, g)
        aa = absent_at(W, h50_lambda_at(P, H, g))
        rows.append({"d": g, "known_wrong": mk["wrong_rate"], "known_bound": (mk["wrong"] + 1) / (nk + 1), "recall": mk["coverage"], "precision": mk["precision"],
                     "assigned": mk["assigned"] / nk, "absent_rate": aa.mean(), "absent_bound": (aa.sum() + 1) / (nw + 1)})
    pd.DataFrame(rows).to_csv(K.D / "final_curves.tsv", sep="\t", index=False)
    (K.D / "final.json").write_text(json.dumps(res, indent=2) + "\n")

    kc, ac = res["at_cutoff"]["known"], res["at_cutoff"]["absent"]
    p1 = lambda x: f"{100 * x:.1f}"  # noqa: E731
    mac = {
        "CfAlpha": "2.5", "CfKnownN": f"{nk:,}".replace(",", "{,}"), "CfAbsentN": f"{nw:,}".replace(",", "{,}"), "CfAbsentSf": str(res["absent_superfamilies"]),
        "CfAllowedKnown": str(res["allowed_known"]), "CfAllowedAbsent": str(res["allowed_absent"]),
        "CfLamKnown": f"{l1:.3f}", "CfLamAbsent": f"{l2:.3f}", "CfLam": f"{lam:.3f}",
        "CfPrec": p1(kc["precision"]), "CfPrecLo": p1(kc["precision_ci"][0]), "CfPrecHi": p1(kc["precision_ci"][1]),
        "CfRecall": p1(kc["coverage"]), "CfRecallLo": p1(kc["coverage_ci"][0]), "CfRecallHi": p1(kc["coverage_ci"][1]),
        "CfAssigned": p1(kc["assigned_share"]), "CfUnassigned": p1(kc["unassigned_share"]),
        "CfWrong": p1(kc["wrong_rate"]), "CfWrongLo": p1(kc["wrong_rate_ci"][0]), "CfWrongHi": p1(kc["wrong_rate_ci"][1]), "CfWrongN": str(kc["wrong"]),
        "CfKnownBound": p1(kc["bound"]),
        "CfAbsentAssignedN": str(ac["assigned"]), "CfAbsentRate": p1(ac["rate"]), "CfAbsentRateLo": p1(ac["rate_ci_superfamily"][0]), "CfAbsentRateHi": p1(ac["rate_ci_superfamily"][1]),
        "CfAbsentBound": p1(ac["bound"]), "CfAbsentSfHit": str(ac["superfamilies_affected"]), "CfAbsentSameH": str(ac["same_ecod_h"]),
        "CfCheckKnown": f"{100 * res['checks']['resplit_known_mean']:.2f}", "CfCheckAbsent": f"{100 * res['checks']['resplit_absent_mean']:.2f}",
        "CfCvAbsent": p1(res["checks"]["sf_cv_absent_mean"]), "CfCvFixed": p1(res["checks"]["sf_cv_fixed_cutoff_mean"]),
    }
    MACROS.write_text("% Generated by analysis/natcomms_v6/conformal/c6_final.py; do not edit.\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print(json.dumps({k: res[k] for k in ("lambda_known", "lambda_absent_h50", "lambda_absent", "lambda", "binding", "allowed_known", "allowed_absent")}, indent=1))
    print(json.dumps(res["at_cutoff"], indent=1))
    print(json.dumps(res["checks"], indent=1))
    print({s: {k: round(v, 4) if isinstance(v, float) else v for k, v in x.items() if k != "at_025"} for s, x in seeds.items()})


if __name__ == "__main__":
    main()
