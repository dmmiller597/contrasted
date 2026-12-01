"""Conformal threshold, step 2: conformal risk control for the two risks, the mapping, and the prespecified evaluations (PRESPEC.md).

Reads outputs/analysis/model_evaluation/conformal/{known_*.tsv, withheld_h50.tsv}; writes results.json, curves.tsv, resplits.tsv, cv_h50.tsv.

    uv run --frozen --no-sync python reproduce/validation/conformal/calibrate_thresholds.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "outputs/analysis/model_evaluation/conformal"
A1, A2, RATIO, OLD = 0.02, 0.05, 0.60, 0.25
GRID = np.round(np.arange(0.0, 0.6001, 0.0025), 4)
RNG = np.random.default_rng(0)


def load_known(name: str) -> pd.DataFrame:
    f = pd.read_csv(D / f"known_{name}.tsv", sep="\t")
    f["ok"] = f["ratio"] >= RATIO
    f["right"] = f["nn_sf"] == f["true_sf"]
    return f


def crc_known(d, ok, right, alpha) -> float:
    """sup lambda with (#wrong assigned + 1)/(n+1) <= alpha; wrong losses step up at their distances."""
    n = len(d)
    k = int(np.floor(alpha * (n + 1) - 1))  # wrong assignments allowed
    err = np.sort(d[ok & ~right])
    if k < 0:
        return 0.0
    if k >= len(err):
        return float("inf")
    return float(np.nextafter(err[k], -1))  # just below the (k+1)-th error


def crc_absent(d, ok, sf, alpha) -> float:
    """Superfamily-weighted: per-SF loss = share of its domains assigned; sup lambda with (sum_s L_s + 1)/(S+1) <= alpha."""
    sfs, inv = np.unique(sf, return_inverse=True)
    S = len(sfs)
    size = np.bincount(inv)
    w = 1.0 / size[inv]  # each domain's contribution to sum_s L_s
    budget = alpha * (S + 1) - 1
    m = ok
    order = np.argsort(d[m])
    ds, cw = d[m][order], np.cumsum(w[m][order])
    if budget < 0:
        return 0.0
    j = np.searchsorted(cw, budget + 1e-12, side="right")  # first index where the cumulative loss exceeds the budget
    if j >= len(ds):
        return float("inf")
    return float(np.nextafter(ds[j], -1))


def known_metrics(f: pd.DataFrame, lam: float) -> dict:
    a = (f["d"] <= lam) & f["ok"]
    n = len(f)
    corr, wrong = int((a & f["right"]).sum()), int((a & ~f["right"]).sum())
    return {"n": n, "assigned": int(a.sum()), "correct": corr, "wrong": wrong, "coverage": corr / n, "precision": corr / max(a.sum(), 1), "wrong_rate": wrong / n}


def absent_metrics(w: pd.DataFrame, lam: float) -> dict:
    a = ((w["d"] <= lam) & (w["ratio"] >= RATIO)).astype(float)
    per_sf = a.groupby(w["true_sf"]).mean()
    return {"domains": len(w), "assigned": int(a.sum()), "rate_domain": float(a.mean()), "rate_sf_weighted": float(per_sf.mean()), "superfamilies_affected": int((per_sf > 0).sum())}


def acceptance(f: pd.DataFrame, lam: float) -> float:
    return float(((f["d"] <= lam) & f["ok"]).mean())


def map_by_acceptance(src: pd.DataFrame, dst: pd.DataFrame, lam_src: float) -> float:
    """Production distance accepting the same share of known queries as the source head at lam_src."""
    target = acceptance(src, lam_src)
    dd = np.sort(dst.loc[dst["ok"], "d"].to_numpy())
    k = int(round(target * len(dst)))  # number of accepted queries to match
    if k <= 0:
        return 0.0
    if k > len(dd):
        return float("inf")
    return float(dd[k - 1])


def boot_known(f, lam, n=2000):
    idx = RNG.integers(0, len(f), (n, len(f)))
    a = ((f["d"].to_numpy() <= lam) & f["ok"].to_numpy())
    r = f["right"].to_numpy()
    cov = (a & r)[idx].mean(1)
    wr = (a & ~r)[idx].mean(1)
    prec = (a & r)[idx].sum(1) / np.maximum(a[idx].sum(1), 1)
    q = lambda x: [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]  # noqa: E731
    return {"coverage_ci": q(cov), "wrong_rate_ci": q(wr), "precision_ci": q(prec)}


def boot_absent(w, lam, n=2000):
    a = ((w["d"] <= lam) & (w["ratio"] >= RATIO)).astype(float)
    per = a.groupby(w["true_sf"]).mean().to_numpy()
    dom = a.groupby(w["true_sf"]).agg(["sum", "size"]).to_numpy()
    idx = RNG.integers(0, len(per), (n, len(per)))
    sfw = per[idx].mean(1)
    domr = dom[idx, 0].sum(1) / dom[idx, 1].sum(1)
    q = lambda x: [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]  # noqa: E731
    return {"rate_sf_weighted_ci": q(sfw), "rate_domain_ci": q(domr)}


def main() -> None:
    K = {h: load_known(h) for h in ("prod_s40", "prod_s41", "prod_s42", "h50")}
    W = pd.read_csv(D / "withheld_h50.tsv", sep="\t")
    W["ok"] = W["ratio"] >= RATIO
    P, H = K["prod_s40"], K["h50"]
    res: dict = {"alpha_1": A1, "alpha_2": A2, "length_ratio": RATIO}

    # risk 1 (pooled; sensitivity test-only; validation-only for information)
    l1 = crc_known(P["d"].to_numpy(), P["ok"].to_numpy(), P["right"].to_numpy(), A1)
    t = P[P["split"] == "test"]
    v = P[P["split"] == "val"]
    l1_test = crc_known(t["d"].to_numpy(), t["ok"].to_numpy(), t["right"].to_numpy(), A1)
    l1_val = crc_known(v["d"].to_numpy(), v["ok"].to_numpy(), v["right"].to_numpy(), A1)
    res["lambda_1"] = {"pooled": l1, "test_only": l1_test, "val_only": l1_val, "allowed_wrong_pooled": int(np.floor(A1 * (len(P) + 1) - 1))}
    use_test = abs(l1 - l1_test) > 0.02
    lam1 = l1_test if use_test else l1
    res["lambda_1"]["deployed_from"] = "test_only" if use_test else "pooled"

    # risk 2 on the H50 head, then mapped
    l2h = crc_absent(W["d"].to_numpy(), W["ok"].to_numpy(), W["true_sf"].to_numpy(), A2)
    l2p = map_by_acceptance(H, P, l2h)
    res["lambda_2"] = {"h50_scale": l2h, "h50_known_acceptance": acceptance(H, l2h), "production_scale": l2p, "budget_sum_sf_losses": A2 * 51 - 1}
    lam = min(lam1, l2p)
    res["lambda"] = lam
    res["binding"] = "risk_1_known" if lam1 <= l2p else "risk_2_absent"

    # operating points: deployed lambda and 0.25 (H50 at the acceptance-matched point and at the same raw distance)
    def h50_at_prod(lp):
        target = acceptance(P, lp)
        dd = np.sort(H.loc[H["ok"], "d"].to_numpy())
        k = int(round(target * len(H)))
        if k > len(dd):
            return float(dd[-1])  # beyond the H50 head's attainable acceptance (length gate)
        return float(dd[k - 1]) if k > 0 else 0.0

    for tag, lp in (("deployed", lam), ("d025", OLD)):
        lh = h50_at_prod(lp)
        res[tag] = {"lambda_production": lp, "known_pooled": known_metrics(P, lp), "known_test": known_metrics(t, lp), "known_val": known_metrics(v, lp), **{"known_ci": boot_known(P, lp)},
                    "h50_matched_lambda": lh, "h50_absent": absent_metrics(W, lh), "h50_absent_ci": boot_absent(W, lh), "h50_absent_same_raw_d": absent_metrics(W, lp)}

    # evaluation 1: resplits of the known pool (2:1)
    rows = []
    n = len(P)
    for r in range(1000):
        perm = RNG.permutation(n)
        cal, ev = P.iloc[perm[: 2 * n // 3]], P.iloc[perm[2 * n // 3 :]]
        lr = crc_known(cal["d"].to_numpy(), cal["ok"].to_numpy(), cal["right"].to_numpy(), A1)
        m = known_metrics(ev, lr)
        rows.append({"resplit": r, "lambda_1": lr, **{k: m[k] for k in ("coverage", "precision", "wrong_rate")}})
    rs = pd.DataFrame(rows)
    rs.to_csv(D / "resplits.tsv", sep="\t", index=False)
    res["resplits"] = {"n": 1000, "lambda_1_median": float(rs.lambda_1.median()), "lambda_1_q05_q95": [float(rs.lambda_1.quantile(0.05)), float(rs.lambda_1.quantile(0.95))],
                       "mean_wrong_rate": float(rs.wrong_rate.mean()), "share_resplits_above_alpha": float((rs.wrong_rate > A1).mean()),
                       "mean_coverage": float(rs.coverage.mean()), "mean_precision": float(rs.precision.mean())}

    # evaluation 2: 5-fold CV over withheld superfamilies, 200 repeats
    sfs = np.array(sorted(W["true_sf"].unique()))
    cv = []
    for r in range(200):
        folds = np.array_split(RNG.permutation(sfs), 5)
        for k, fold in enumerate(folds):
            cal = W[~W["true_sf"].isin(fold)]
            ev = W[W["true_sf"].isin(fold)]
            lc = crc_absent(cal["d"].to_numpy(), cal["ok"].to_numpy(), cal["true_sf"].to_numpy(), A2)
            m = absent_metrics(ev, lc)
            cv.append({"repeat": r, "fold": k, "lambda_2": lc, "rate_sf_weighted": m["rate_sf_weighted"], "rate_domain": m["rate_domain"]})
    cvd = pd.DataFrame(cv)
    cvd.to_csv(D / "cv_h50.tsv", sep="\t", index=False)
    res["cv_h50"] = {"repeats": 200, "folds": 5, "mean_rate_sf_weighted": float(cvd.rate_sf_weighted.mean()), "mean_rate_domain": float(cvd.rate_domain.mean()),
                     "lambda_2_median": float(cvd.lambda_2.median()), "lambda_2_q05_q95": [float(cvd.lambda_2.quantile(0.05)), float(cvd.lambda_2.quantile(0.95))]}

    # exchangeability
    res["exchangeability"] = {
        "val_vs_test_distance_ks": dict(zip(("stat", "p"), map(float, ks_2samp(v["d"], t["d"])))),
        "val_vs_test_loss_at_lambda": {"val_wrong_rate": known_metrics(v, lam)["wrong_rate"], "test_wrong_rate": known_metrics(t, lam)["wrong_rate"]},
        "prod_vs_h50_known_distance_ks": dict(zip(("stat", "p"), map(float, ks_2samp(P["d"], H["d"])))),
        "median_known_d": {"prod_s40": float(P["d"].median()), "h50": float(H["d"].median())},
    }

    # seeds
    seeds = {}
    for s in ("prod_s40", "prod_s41", "prod_s42"):
        f = K[s]
        a = crc_known(f["d"].to_numpy(), f["ok"].to_numpy(), f["right"].to_numpy(), A1)
        b = map_by_acceptance(H, f, l2h)
        lm = min(a, b)
        seeds[s] = {"lambda_1": a, "lambda_2_mapped": b, "lambda": lm, **known_metrics(f, lm), "at_025": known_metrics(f, OLD)}
    res["seeds"] = seeds

    # case-collision sensitivity
    Pc = P[P["query_id"] != "3o58E00"]
    res["drop_case_collision_lambda_1"] = crc_known(Pc["d"].to_numpy(), Pc["ok"].to_numpy(), Pc["right"].to_numpy(), A1)

    # curves for plotting (production scale)
    cur = []
    for g in GRID:
        mk = known_metrics(P, g)
        mt, mv = known_metrics(t, g), known_metrics(v, g)
        cur.append({"lambda": g, "wrong_rate": mk["wrong_rate"], "wrong_rate_test": mt["wrong_rate"], "wrong_rate_val": mv["wrong_rate"], "coverage": mk["coverage"], "precision": mk["precision"],
                    "acceptance": acceptance(P, g), "h50_lambda_matched": h50_at_prod(g), "h50_rate_sf_weighted": absent_metrics(W, h50_at_prod(g))["rate_sf_weighted"],
                    "h50_acceptance_at_h50_lambda": acceptance(H, g), "h50_rate_sf_weighted_raw": absent_metrics(W, g)["rate_sf_weighted"],
                    "crc_known_bound": (mk["wrong"] + 1) / (len(P) + 1)})
    pd.DataFrame(cur).to_csv(D / "curves.tsv", sep="\t", index=False)
    (D / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: res[k] for k in ("lambda_1", "lambda_2", "lambda", "binding")}, indent=1))
    for tag in ("deployed", "d025"):
        r = res[tag]
        print(tag, {k: round(v, 4) if isinstance(v, float) else v for k, v in r["known_pooled"].items()}, "h50", {k: round(v, 4) if isinstance(v, float) else v for k, v in r["h50_absent"].items()}, "h50 lam", round(r["h50_matched_lambda"], 4))
    print("resplits", res["resplits"])
    print("cv_h50", res["cv_h50"])
    print("exch", res["exchangeability"])
    print("seeds", {s: {k: round(x, 4) if isinstance(x, float) else x for k, x in v.items() if k != "at_025"} for s, v in seeds.items()})
    print("drop collision", res["drop_case_collision_lambda_1"])


if __name__ == "__main__":
    main()
