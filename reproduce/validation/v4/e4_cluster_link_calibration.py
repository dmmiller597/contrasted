#!/usr/bin/env python3
"""E4: is there a cluster-level operating point for linking novel-fold units into candidate superfamilies?

Local, read-only on every input (nothing under outputs/natcomms_v2, outputs/natcomms_v3 or analysis/ is modified).

Question. tau = 0.25 was calibrated for domain-to-reference assignment. Between *clusters* only 0.27% (seen
superfamilies, production head) and 0.022% (withheld H50 head) of structurally divergent same-label pairs of
known clusters are linked at 0.25, although distance still separates same-label from different-label pairs
(AUC ~0.76 / ~0.81). Is there a looser cutoff and/or a nearest-neighbour (NN) or mutual-NN rule at which links
between clusters have an estimated precision >= 0.90-0.95 for superfamilies withheld from training?

Stages (run in order, each writes TSVs to OUT and later stages read them):
  0  reproduction check            -> reproduction_check.tsv, reproduction_avglink_curve.tsv
  1  pair-level curves             -> pair_curves.tsv, pair_thresholds.tsv, prevalence_required.tsv,
                                      pair_resolution_limit.tsv, pair_distance_quantiles.tsv
  2  nearest-neighbour rules       -> nn_precision_cumulative.tsv, nn_precision_bins.tsv,
                                      nn_thresholds.tsv, nn_components_purity.tsv
  2b label-agreement ceiling       -> nn_label_ceiling_d025.tsv
  3  application to the novel units-> novel_application_curve.tsv, novel_application_selected.tsv,
                                      novel_groups_selected.tsv.gz
  4  structural sanity (TM-align)  -> tm_cache.tsv, newly_linked_pairs.tsv, structural_sanity.tsv

  uv run --frozen --no-sync python analysis/natcomms_v4/e4_cluster_link_calibration.py [stage ...]

Definitions (taken from analysis/natcomms_v3/ws4_lib.py and analysis/natcomms_v2/a15_group.py):
  * Unit distance d(i, j) = 1 - <m_i, m_j>, m = member-weighted mean of the L2-normalised member embeddings
    (production head), NOT re-normalised, so d of unrelated units is ~0.95 and can exceed 1.
  * Pre-specified grouping = size-weighted average linkage (contrasted_merge.upgma_weighted) on the unnormalised
    means, cut at d <= tau.
  * Pair controls: 5,000 same-label and 5,000 different-label pairs (ws4: pairs_seen.tsv.gz matched set;
    pairs_h50.tsv.gz). Labels = best library hit (ECOD H-group / CATH SF).
  * Precision(tau) = pi*q_s*R / (pi*q_s*R + (1-pi)*q_d*F), R = recall on same-label pairs, F = false-link rate on
    different-label pairs, pi = same-label share among within-namespace pairs (ws4 convention), q_s/q_d =
    share of same/different pairs that are structurally divergent (TM_min < 0.5) when divergent-only.
  * Bootstrap: 2,000 resamples of LABELS (label clusters), default_rng(0), same-label and different-label pairs
    resampled jointly by the label of the first-listed cluster ("a"); pi fixed.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
WS4 = ROOT / "outputs/natcomms_v3/ws4"
NG = ROOT / "outputs/natcomms_v2/novel_groups"
OUT = ROOT / "outputs/natcomms_v4/e4_cluster_link_calibration"
sys.path.insert(0, str(ROOT / "analysis/novel_clusters"))
from contrasted_merge import labels_from_merges, upgma_weighted  # noqa: E402

SEED = 0
N_BOOT = 2000
DIV_TM = 0.5
EPS = 1e-9
PAIR_TAUS = np.round(np.arange(0.20, 0.9501, 0.01), 2)
NN_TAUS = np.round(np.arange(0.10, 0.9501, 0.01), 2)
APP_TAUS = np.round(np.arange(0.20, 0.8001, 0.01), 2)
FIXED_TAUS = (0.25, 0.30, 0.35, 0.40)
TARGETS = (0.95, 0.90)
SUMMARY: dict = {}


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def write(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / name, sep="\t", index=False, float_format="%.6g")
    log(f"wrote {name} ({len(df)} rows)")


# ----------------------------------------------------------------------------- inputs
def load_units() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(NG / "units.npz", allow_pickle=True)
    return z["units"].astype(str), z["sizes"].astype(np.int64), z["means"].astype(np.float64)


def label_pi(labels: np.ndarray) -> float:
    """pi = same-label pairs / all within-namespace pairs among labelled items (ws4_lib.same_label_fraction)."""
    labels = np.asarray(labels, dtype=object)
    lab = labels[labels != ""]
    c2 = lambda v: (v * (v - 1) // 2).sum()  # noqa: E731
    ns = np.array([x.split(":", 1)[0] for x in lab], dtype=object)
    same = c2(pd.Series(lab).value_counts().to_numpy().astype(np.int64))
    allp = c2(pd.Series(ns).value_counts().to_numpy().astype(np.int64))
    return float(same / allp)


def load_pair_sets() -> dict[str, dict]:
    """name -> dict(same, diff, dcol, pi, pi_note)."""
    seen = pd.read_csv(WS4 / "pairs_seen.tsv.gz", sep="\t")
    h50 = pd.read_csv(WS4 / "pairs_h50.tsv.gz", sep="\t")
    nn_c = pd.read_csv(WS4 / "nn_cohort.tsv.gz", sep="\t", keep_default_na=False)
    h50_coh = pd.read_csv(WS4 / "h50_cohort.tsv", sep="\t")
    pi_seen = label_pi(nn_c["label"].to_numpy(object))  # matched cohort, seed 0 (labelled members)
    pi_h50 = label_pi(h50_coh["label"].to_numpy(object))
    # the all-labelled pool is not stored locally; pi taken from isolation_summary.json
    iso = json.loads((WS4 / "isolation_summary.json").read_text())
    pi_all = iso["pi"]["all_labelled"]
    m = seen[seen["set"] == "matched"]
    a = seen[seen["set"] == "all_labelled"]
    sets = {
        "seen_matched": dict(same=m[m.kind == "same"], diff=m[m.kind == "diff"], dcol="d", pi=pi_seen),
        "seen_all_labelled": dict(same=a[a.kind == "same"], diff=a[a.kind == "diff"], dcol="d", pi=pi_all),
        "withheld_h50head": dict(same=h50[h50.kind == "same"], diff=h50[h50.kind == "diff"], dcol="d_h50", pi=pi_h50),
        "withheld_prodhead": dict(same=h50[h50.kind == "same"], diff=h50[h50.kind == "diff"], dcol="d_prod", pi=pi_h50),
    }
    SUMMARY["pi"] = {"seen_matched": pi_seen, "seen_all_labelled": pi_all, "withheld": pi_h50}
    return sets


# ----------------------------------------------------------------------------- stage 0
def stage0() -> None:
    units, sizes, means = load_units()
    n = len(units)
    rows = []

    # (i) average-linkage grouping
    t0 = time.time()
    merges = upgma_weighted(means, sizes.astype(float), stop_sim=1.0 - 0.40)
    log(f"UPGMA to tau 0.40: {len(merges)} merges in {time.time() - t0:.0f} s")
    lab = labels_from_merges(n, merges, min_sim=1.0 - 0.25 - 1e-9)
    per = np.bincount(lab)
    multi, in_multi = int((per >= 2).sum()), int(per[per >= 2].sum())
    rows += [
        dict(check="avglink tau=0.25: multi-unit groups", expected=80, observed=multi, passed=multi == 80),
        dict(check="avglink tau=0.25: units in multi-unit groups", expected=195, observed=in_multi, passed=in_multi == 195),
        dict(check="avglink tau=0.25: groups", expected=6408, observed=len(per), passed=len(per) == 6408),
    ]
    ref = pd.read_csv(NG / "groups_tau0.25.tsv", sep="\t")
    assert (ref["unit"].to_numpy() == units).all()
    # partition identity (same grouping up to relabelling)
    same_partition = bool(
        len(pd.crosstab(lab, ref["group"].to_numpy())) == len(np.unique(lab)) == len(np.unique(ref["group"]))
        and (pd.crosstab(lab, ref["group"].to_numpy()) > 0).sum().max() == 1
        and (pd.crosstab(lab, ref["group"].to_numpy()) > 0).sum(axis=1).max() == 1
    )
    rows.append(dict(check="avglink tau=0.25: partition identical to groups_tau0.25.tsv", expected=True,
                     observed=same_partition, passed=same_partition))
    # whole tau curve 0.10-0.40 vs tau_curve.tsv
    curve = pd.read_csv(NG / "tau_curve.tsv", sep="\t")
    got = []
    for tau in curve["tau"]:
        l = labels_from_merges(n, merges, min_sim=1.0 - tau - 1e-9)
        p = np.bincount(l)
        got.append((len(p), int((p >= 2).sum()), int(p[p >= 2].sum()), int(p.max())))
    got = pd.DataFrame(got, columns=["groups", "multi_unit_groups", "units_in_multi", "largest_units"])
    ok = bool((got.to_numpy() == curve[got.columns].to_numpy()).all())
    rows.append(dict(check="avglink tau curve 0.10-0.40 (31 cuts) identical to tau_curve.tsv", expected=True,
                     observed=ok, passed=ok))
    write(pd.concat([curve[["tau"]], got], axis=1), "reproduction_avglink_curve.tsv")

    # which distance? nn distances from the unnormalised means vs the ws4 NN table (computed on Robin)
    nn_ref = pd.read_csv(WS4 / "nn_novel.tsv.gz", sep="\t")
    assert (nn_ref["unit"].to_numpy() == units).all()
    d_un, j_un = nn_dist(means)
    unit_norm = means / np.linalg.norm(means, axis=1, keepdims=True)
    d_no, _ = nn_dist(unit_norm)
    err_un = float(np.abs(d_un - nn_ref["nn_d"].to_numpy()).max())
    err_no = float(np.abs(d_no - nn_ref["nn_d"].to_numpy()).max())
    nn_same = float((units[j_un] == nn_ref["nn_unit"].to_numpy()).mean())
    rows += [
        dict(check="distance = 1 - m_i.m_j with UNNORMALISED means: max |NN d - ws4 nn_novel.tsv.gz|",
             expected="<=1e-5", observed=err_un, passed=err_un <= 1e-5),
        dict(check="  same NN partner as ws4 nn_novel.tsv.gz (share of 6,523)", expected=1.0, observed=nn_same,
             passed=nn_same == 1.0),
        dict(check="alternative: re-normalised means: max |NN d - ws4 nn_novel.tsv.gz| (must NOT match)",
             expected=">1e-5", observed=err_no, passed=err_no > 1e-5),
    ]
    SUMMARY["mean_norm_range"] = [float(np.linalg.norm(means, axis=1).min()), float(np.linalg.norm(means, axis=1).max())]
    SUMMARY["novel_nn_median"] = float(np.median(d_un))

    # (ii) divergent-pair recall at 0.25 from the pair files
    sets = load_pair_sets()
    for name, exp_k, exp_n, exp_pct in (("seen_matched", 13, 4833, 0.27), ("withheld_h50head", 1, 4496, 0.022)):
        s = sets[name]["same"]
        div = s[s["tm"] < DIV_TM]
        k = int((div[sets[name]["dcol"]] <= 0.25 + EPS).sum())
        rows.append(dict(check=f"recall of divergent same-label pairs at 0.25, {name} ({sets[name]['dcol']}): linked/divergent",
                         expected=f"{exp_k}/{exp_n} = {exp_pct}%", observed=f"{k}/{len(div)} = {100 * k / len(div):.4g}%",
                         passed=(k == exp_k and len(div) == exp_n)))
    # cross-check against control_recall.tsv / h50_control.tsv
    cr = pd.read_csv(WS4 / "control_recall.tsv", sep="\t")
    r = cr[(cr["set"] == "matched") & (cr.namespace == "all") & (cr.tau == 0.25) & (cr.tm_max == 0.5)].iloc[0]
    hc = pd.read_csv(WS4 / "h50_control.tsv", sep="\t")
    h = hc[(hc["row"] == "control") & (hc["head"] == "h50") & (hc.tau == 0.25) & (hc.tm_max == 0.5)].iloc[0]
    rows += [
        dict(check="control_recall.tsv recall (seen, matched, 0.25, divergent)", expected=float(r.recall),
             observed=13 / 4833, passed=abs(float(r.recall) - 13 / 4833) < 1e-6),
        dict(check="h50_control.tsv recall (h50 head, 0.25, divergent)", expected=float(h.recall),
             observed=1 / 4496, passed=abs(float(h.recall) - 1 / 4496) < 1e-6),
        dict(check="pi (seen matched) recomputed from nn_cohort labels vs control_recall.tsv", expected=float(r.pi),
             observed=sets["seen_matched"]["pi"], passed=abs(float(r.pi) - sets["seen_matched"]["pi"]) < 1e-6),
        dict(check="pi (H50 cohort) recomputed from h50_cohort.tsv vs h50_control.tsv", expected=float(h.pi),
             observed=sets["withheld_h50head"]["pi"], passed=abs(float(h.pi) - sets["withheld_h50head"]["pi"]) < 1e-5),
    ]
    out = pd.DataFrame(rows)
    write(out, "reproduction_check.tsv")
    log("\n" + out.to_string())


def nn_dist(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = m @ m.T
    np.fill_diagonal(s, -np.inf)
    j = s.argmax(1)
    return 1.0 - s[np.arange(len(m)), j], j


# ----------------------------------------------------------------------------- stage 1
def cp_upper(k: int, n: int, alpha: float = 0.025) -> float:
    """Exact (Clopper-Pearson) upper bound, one-sided at alpha (= two-sided 95% for alpha 0.025)."""
    return 1.0 if k >= n else float(beta.ppf(1 - alpha, k + 1, n - k))


def precision_fn(pi, q_s, rec, q_d, flr):
    num = pi * q_s * rec
    den = num + (1 - pi) * q_d * flr
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def pair_curve(same: pd.DataFrame, diff: pd.DataFrame, dcol: str, pis: dict[str, float], mode: str,
               taus: np.ndarray = PAIR_TAUS) -> pd.DataFrame:
    """Recall / false-link rate / precision vs tau with a label bootstrap. mode 'all' or 'div' (TM_min < 0.5)."""
    labs = pd.Index(pd.unique(np.concatenate([same["label"].to_numpy(), diff["label"].to_numpy()])))
    L, T = len(labs), len(taus)
    ls, ld = labs.get_indexer(same["label"]), labs.get_indexer(diff["label"])
    ds, dd = same[dcol].to_numpy(), diff[dcol].to_numpy()
    div_s, div_d = same["tm"].to_numpy() < DIV_TM, diff["tm"].to_numpy() < DIV_TM
    keep_s = div_s if mode == "div" else np.ones(len(same), bool)
    keep_d = div_d if mode == "div" else np.ones(len(diff), bool)

    def per_label(idx, vals, n_labels):
        m = np.zeros((n_labels, vals.shape[1]))
        np.add.at(m, idx, vals)
        return m

    link_s = (ds[:, None] <= taus[None, :] + EPS) & keep_s[:, None]
    link_d = (dd[:, None] <= taus[None, :] + EPS) & keep_d[:, None]
    S, D = per_label(ls, link_s.astype(float), L), per_label(ld, link_d.astype(float), L)
    N = np.bincount(ls, weights=keep_s, minlength=L)  # same-label pairs in the evaluated set
    M = np.bincount(ld, weights=keep_d, minlength=L)
    Nall, Mall = np.bincount(ls, minlength=L).astype(float), np.bincount(ld, minlength=L).astype(float)

    def stats(w):
        """w: (B, L) label weights -> rec, flr, q_s, q_d with shapes (B, T), (B, T), (B, 1), (B, 1)."""
        nd, md = w @ N, w @ M
        with np.errstate(invalid="ignore", divide="ignore"):
            rec = (w @ S) / nd[:, None]
            flr = (w @ D) / md[:, None]
            q_s = (nd / (w @ Nall))[:, None] if mode == "div" else np.ones((len(w), 1))
            q_d = (md / (w @ Mall))[:, None] if mode == "div" else np.ones((len(w), 1))
        return rec, flr, q_s, q_d

    rng = np.random.default_rng(SEED)
    W = rng.multinomial(L, np.full(L, 1.0 / L), size=N_BOOT).astype(float)
    rec_b, flr_b, qs_b, qd_b = stats(W)
    rec0, flr0, qs0, qd0 = stats(np.ones((1, L)))
    n_s, n_d = int(keep_s.sum()), int(keep_d.sum())
    k_s, k_d = link_s.sum(0), link_d.sum(0)
    q_lo = lambda a, q: np.nanquantile(a, q, axis=0)  # noqa: E731
    rows = []
    for pname, pi in pis.items():
        prec0 = precision_fn(pi, qs0, rec0, qd0, flr0)[0]
        prec_b = precision_fn(pi, qs_b, rec_b, qd_b, flr_b)
        with np.errstate(all="ignore"):
            plo, phi = q_lo(prec_b, 0.025), q_lo(prec_b, 0.975)
        rlo, rhi = q_lo(rec_b, 0.025), q_lo(rec_b, 0.975)
        flo, fhi = q_lo(flr_b, 0.025), q_lo(flr_b, 0.975)
        f_cp = np.array([cp_upper(int(k), n_d) for k in k_d])
        f_hi = np.maximum(fhi, f_cp)
        prec_cons = precision_fn(pi, qs0[0, 0], rlo, qd0[0, 0], f_hi)
        # one-sided "rule of three" style bound is reported through f_cp (97.5%); prec at point recall too
        prec_res = precision_fn(pi, qs0[0, 0], rec0[0], qd0[0, 0], f_hi)
        df = pd.DataFrame(dict(
            tau=taus, mode=mode, pi_scenario=pname, pi=pi, n_same=n_s, n_same_linked=k_s,
            recall=rec0[0], recall_lo=rlo, recall_hi=rhi,
            n_diff=n_d, n_diff_linked=k_d, flr=flr0[0], flr_lo=flo, flr_hi=fhi, flr_cp_hi=f_cp,
            precision=prec0, precision_lo=plo, precision_hi=phi,
            precision_lo_resolution=prec_cons, precision_point_recall_flr_hi=prec_res,
        ))
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def first_fail_and_max(df: pd.DataFrame, col: str, thr: float) -> tuple[float, float, float]:
    """(largest tau with col >= thr anywhere, largest tau of the run that starts at the smallest tau, n tau ok)."""
    ok = (df[col] >= thr).to_numpy()
    taus = df["tau"].to_numpy()
    anywhere = float(taus[ok].max()) if ok.any() else np.nan
    # contiguous run from the smallest tau at which the criterion first holds
    if not ok.any():
        return anywhere, np.nan, 0
    start = int(np.argmax(ok))
    end = start
    while end + 1 < len(ok) and ok[end + 1]:
        end += 1
    return anywhere, float(taus[end]), int(ok.sum())


def stage1() -> None:
    sets = load_pair_sets()
    pi_seen = sets["seen_matched"]["pi"]
    curves, thr_rows = [], []
    for name, s in sets.items():
        pis = {"own": s["pi"]}
        if name.startswith("withheld"):
            pis["seen_cohort"] = pi_seen  # same recall/FLR transported to the seen cohort's prevalence
        for mode in ("div", "all"):
            c = pair_curve(s["same"], s["diff"], s["dcol"], pis, mode)
            c.insert(0, "curve", name)
            curves.append(c)
    curves = pd.concat(curves, ignore_index=True)
    write(curves, "pair_curves.tsv")

    # thresholds
    for (name, mode, pname), g in curves.groupby(["curve", "mode", "pi_scenario"], sort=False):
        g = g.sort_values("tau").reset_index(drop=True)
        for col, label in (("precision", "point"), ("precision_lo", "bootstrap_lower95"),
                           ("precision_lo_resolution", "resolution_aware_lower")):
            for thr in TARGETS:
                anywhere, contig, n_ok = first_fail_and_max(g, col, thr)
                row = dict(curve=name, mode=mode, pi_scenario=pname, pi=g["pi"].iloc[0], criterion=label,
                           threshold=thr, largest_tau_any=anywhere, largest_tau_contiguous=contig, n_tau_ok=n_ok)
                for key, t in (("any", anywhere), ("contig", contig)):
                    if np.isnan(t):
                        row.update({f"recall_{key}": np.nan, f"recall_lo_{key}": np.nan, f"recall_hi_{key}": np.nan,
                                    f"n_same_linked_{key}": np.nan, f"n_diff_linked_{key}": np.nan,
                                    f"precision_{key}": np.nan, f"flr_{key}": np.nan})
                    else:
                        r = g[np.isclose(g["tau"], t)].iloc[0]
                        row.update({f"recall_{key}": r.recall, f"recall_lo_{key}": r.recall_lo,
                                    f"recall_hi_{key}": r.recall_hi, f"n_same_linked_{key}": r.n_same_linked,
                                    f"n_diff_linked_{key}": r.n_diff_linked, f"precision_{key}": r.precision,
                                    f"flr_{key}": r.flr})
                thr_rows.append(row)
    thr = pd.DataFrame(thr_rows)
    write(thr, "pair_thresholds.tsv")

    # prevalence needed for a target precision: pi* = p F / (R (1-p) + p F)
    prows = []
    for name, mode in (("seen_matched", "div"), ("withheld_h50head", "div"), ("withheld_prodhead", "div"),
                       ("seen_matched", "all"), ("withheld_h50head", "all")):
        g = curves[(curves.curve == name) & (curves["mode"] == mode) & (curves.pi_scenario == "own")]
        for _, r in g.iterrows():
            if round(r.tau * 100) % 5:
                continue
            for p in TARGETS:
                with np.errstate(all="ignore"):
                    # point estimates, and the conservative pair (lower recall, upper false-link rate)
                    f_hi = max(r.flr_hi, r.flr_cp_hi)
                    pt = p * r.flr / (r.recall * (1 - p) + p * r.flr) if (r.recall > 0 or r.flr > 0) else np.nan
                    cons = p * f_hi / (r.recall_lo * (1 - p) + p * f_hi) if (r.recall_lo > 0 or f_hi > 0) else np.nan
                prows.append(dict(curve=name, mode=mode, tau=r.tau, target_precision=p, recall=r.recall,
                                  flr=r.flr, flr_upper_resolution=f_hi, recall_lo=r.recall_lo,
                                  min_prevalence_point=pt, min_prevalence_conservative=cons))
    write(pd.DataFrame(prows), "prevalence_required.tsv")

    # resolution limit of 5,000 different-label pairs (rule of three) as a function of prevalence and recall
    rl = []
    n_d = 5000
    f_rule3 = 3.0 / n_d
    f_cp0 = cp_upper(0, n_d)
    for pi in (0.001, 0.005, 0.0176, 0.05, 0.1036, 0.25):
        for rec in (0.01, 0.05, 0.10, 0.30, 0.50):
            for lab, f in (("rule_of_three_6.0e-4", f_rule3), ("clopper_pearson_7.4e-4", f_cp0)):
                rl.append(dict(pi=pi, recall=rec, flr_upper=f, flr_upper_rule=lab,
                               precision_lower_when_zero_false_links=float(precision_fn(pi, 1, rec, 1, f)),
                               min_recall_for_p90=float(0.9 * (1 - pi) * f / (pi * 0.1)),
                               min_recall_for_p95=float(0.95 * (1 - pi) * f / (pi * 0.05))))
    write(pd.DataFrame(rl), "pair_resolution_limit.tsv")

    # distance distributions behind the curves
    qrows = []
    for name, s in sets.items():
        for kind in ("same", "diff"):
            df = s[kind]
            for sub, msk in (("all", np.ones(len(df), bool)), ("divergent", (df["tm"] < DIV_TM).to_numpy())):
                v = df[s["dcol"]].to_numpy()[msk]
                qrows.append(dict(curve=name, kind=kind, subset=sub, n=len(v), min=v.min(),
                                  **{f"q{int(q * 100):02d}": np.quantile(v, q) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95)},
                                  max=v.max()))
    write(pd.DataFrame(qrows), "pair_distance_quantiles.tsv")

    # AUC check (rank-sum) against posthoc_auc.tsv
    from scipy.stats import rankdata

    def auc(s_vals, d_vals):  # P(d_same < d_diff)
        r = rankdata(np.concatenate([s_vals, d_vals]))
        n1, n2 = len(s_vals), len(d_vals)
        return 1.0 - (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2)

    arows = []
    for name, s in sets.items():
        sm, dm = s["same"], s["diff"]
        arows.append(dict(curve=name, auc_all=auc(sm[s["dcol"]].to_numpy(), dm[s["dcol"]].to_numpy()),
                          auc_divergent=auc(sm.loc[sm.tm < DIV_TM, s["dcol"]].to_numpy(),
                                            dm.loc[dm.tm < DIV_TM, s["dcol"]].to_numpy())))
    write(pd.DataFrame(arows), "pair_auc.tsv")


# ----------------------------------------------------------------------------- stage 2
def wilson(k: np.ndarray, n: np.ndarray, z: float = 1.959964):
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(all="ignore"):
        p = k / n
        den = 1 + z * z / n
        c = (p + z * z / (2 * n)) / den
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def label_boot_ratio(group: np.ndarray, num: np.ndarray, den: np.ndarray, seed: int = SEED):
    """Ratio sum(num)/sum(den) over items with a label-cluster bootstrap.

    group: (n,) integer label-cluster id per item; num, den: (n, K) per-item contributions.
    Returns point (K,), lo (K,), hi (K,)."""
    g_ids, g = np.unique(group, return_inverse=True)
    G = len(g_ids)
    Nm, Dm = np.zeros((G, num.shape[1])), np.zeros((G, num.shape[1]))
    np.add.at(Nm, g, num)
    np.add.at(Dm, g, den)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(G, np.full(G, 1.0 / G), size=N_BOOT).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        pt = Nm.sum(0) / Dm.sum(0)
        b = (W @ Nm) / (W @ Dm)
    with np.errstate(all="ignore"):
        return pt, np.nanquantile(b, 0.025, axis=0), np.nanquantile(b, 0.975, axis=0)


def nn_edges() -> pd.DataFrame:
    """One row per matched-cohort unit i: its nearest cohort neighbour j (ws4 nn_cohort.tsv.gz, seed-0 cohort)."""
    nn = pd.read_csv(WS4 / "nn_cohort.tsv.gz", sep="\t", keep_default_na=False)
    pos = pd.Series(np.arange(len(nn)), index=nn["pass2"])
    assert pos.index.is_unique and nn["nn_pass2"].isin(pos.index).all()
    i = np.arange(len(nn))
    j = pos[nn["nn_pass2"]].to_numpy()
    lab = nn["label"].to_numpy(object)
    out = pd.DataFrame(dict(i=i, j=j, d=nn["nn_d"].to_numpy(), lab_i=lab, lab_j=lab[j]))
    out["ns_i"] = out["lab_i"].str.split(":").str[0]
    out["ns_j"] = out["lab_j"].str.split(":").str[0]
    out["both"] = (out["lab_i"] != "") & (out["lab_j"] != "")
    out["same"] = out["both"] & (out["lab_i"] == out["lab_j"])
    out["mutual"] = out["j"].to_numpy()[out["j"].to_numpy()] == i
    return out


def nn_precision_table(e: pd.DataFrame, taus: np.ndarray, binned: bool, label: str) -> pd.DataFrame:
    """Precision of 'the neighbour carries the same label' among links whose both ends are labelled."""
    lo_edges = np.round(np.arange(0.10, 0.9501, 0.05), 2)
    rows = []
    d = e["d"].to_numpy()
    if binned:
        sel = [((d >= a - EPS) & (d < a + 0.05 - EPS), a, round(a + 0.05, 2)) for a in lo_edges]
    else:
        sel = [(d <= t + EPS, np.nan, t) for t in taus]
    both = e["both"].to_numpy()
    same = e["same"].to_numpy()
    same_ns = both & (e["ns_i"].to_numpy() == e["ns_j"].to_numpy())
    # bootstrap clusters = label of the first unit; unlabelled first units never contribute (both is False)
    grp = pd.factorize(e["lab_i"].where(e["lab_i"] != "", "unlabelled_" + e["i"].astype(str)))[0]
    masks = np.column_stack([m for m, _, _ in sel])  # (n, K)
    for variant, vmask in (("both_labelled", both), ("both_labelled_same_namespace", same_ns)):
        num = (masks & (vmask & same)[:, None]).astype(float)
        den = (masks & vmask[:, None]).astype(float)
        pt, lo, hi = label_boot_ratio(grp, num, den)
        wl, wh = wilson(num.sum(0), den.sum(0))
        for k, (m, a, b) in enumerate(sel):
            rows.append(dict(rule=label, variant=variant, bin_lo=a, tau=b, n_links=int(m.sum()),
                             n_both_labelled=int(den[:, k].sum()), n_same_label=int(num[:, k].sum()),
                             precision=pt[k], precision_lo=lo[k], precision_hi=hi[k],
                             precision_wilson_lo=wl[k], precision_wilson_hi=wh[k]))
    return pd.DataFrame(rows)


def stage2() -> None:
    e = nn_edges()
    n = len(e)
    SUMMARY["cohort_units"] = n
    SUMMARY["cohort_labelled_units"] = int((e["lab_i"] != "").sum())
    SUMMARY["cohort_nn_both_labelled"] = int(e["both"].sum())
    SUMMARY["cohort_mutual_edges"] = int(e["mutual"].sum())
    log(f"cohort units {n}; i labelled {SUMMARY['cohort_labelled_units']}; both labelled {SUMMARY['cohort_nn_both_labelled']}; "
        f"mutual directed edges {SUMMARY['cohort_mutual_edges']}")
    # mutual pairs counted once (lower index first)
    m = e[e["mutual"] & (e["i"] < e["j"])].reset_index(drop=True)
    tabs = [
        nn_precision_table(e, NN_TAUS, False, "nn_all_directed"),
        nn_precision_table(e, NN_TAUS, True, "nn_all_directed"),
        nn_precision_table(m, NN_TAUS, False, "nn_mutual_pairs"),
        nn_precision_table(m, NN_TAUS, True, "nn_mutual_pairs"),
    ]
    cum = pd.concat([tabs[0], tabs[2]], ignore_index=True)
    bins = pd.concat([tabs[1], tabs[3]], ignore_index=True).drop(columns=["tau"]).rename(columns={"bin_lo": "bin_lo"})
    bins.insert(2, "bin_hi", pd.concat([tabs[1], tabs[3]], ignore_index=True)["tau"].to_numpy())
    write(cum, "nn_precision_cumulative.tsv")
    write(bins, "nn_precision_bins.tsv")

    # thresholds (evaluable only where >= MIN_N both-labelled links)
    MIN_N = 30
    rows = []
    for (rule, variant), g in cum.groupby(["rule", "variant"], sort=False):
        g = g.sort_values("tau").reset_index(drop=True)
        ev = g["n_both_labelled"] >= MIN_N
        for col, crit in (("precision", "point"), ("precision_lo", "bootstrap_lower95")):
            for thr in TARGETS:
                ok = (g[col] >= thr) & ev
                tau_any = float(g.loc[ok, "tau"].max()) if ok.any() else np.nan
                r = g[np.isclose(g["tau"], tau_any)].iloc[0] if ok.any() else None
                rows.append(dict(rule=rule, variant=variant, criterion=crit, threshold=thr, min_links=MIN_N,
                                 largest_tau=tau_any,
                                 n_links=np.nan if r is None else r.n_links,
                                 n_both_labelled=np.nan if r is None else r.n_both_labelled,
                                 precision=np.nan if r is None else r.precision,
                                 precision_lo=np.nan if r is None else r.precision_lo))
        # best evaluable point precision
        if ev.any():
            gb = g[ev]
            r = gb.loc[gb["precision"].idxmax()]
            rows.append(dict(rule=rule, variant=variant, criterion="max_point_precision_over_tau", threshold=np.nan,
                             min_links=MIN_N, largest_tau=r.tau, n_links=r.n_links, n_both_labelled=r.n_both_labelled,
                             precision=r.precision, precision_lo=r.precision_lo))
    write(pd.DataFrame(rows), "nn_thresholds.tsv")

    # connected components of the NN-edge graph on the known cohort: pair purity among labelled members
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    lab = np.where(e["lab_i"].to_numpy(object) != "", e["lab_i"].to_numpy(object), None)
    comp_rows = []
    for rule in ("nn_edges", "mutual_nn_pairs"):
        for tau in NN_TAUS:
            sel = (e["d"].to_numpy() <= tau + EPS)
            if rule == "mutual_nn_pairs":
                sel &= e["mutual"].to_numpy()
            ii, jj = e["i"].to_numpy()[sel], e["j"].to_numpy()[sel]
            nc, cl = connected_components(coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(n, n)), directed=False)
            sizes = np.bincount(cl)
            multi = sizes[cl] >= 2
            # labelled-pair purity inside multi-unit components
            df = pd.DataFrame(dict(c=cl[multi], lab=lab[multi]))
            df = df[df["lab"].notna()]
            ns = df["lab"].str.split(":").str[0]
            tp = (df.groupby(["c", "lab"]).size().map(lambda v: v * (v - 1) // 2)).sum()
            allp = (df.groupby(["c", ns.rename("ns")]).size().map(lambda v: v * (v - 1) // 2)).sum()
            comp_rows.append(dict(rule=rule, tau=tau, units_in_multi=int(multi.sum()),
                                  multi_groups=int((sizes >= 2).sum()), largest_group=int(sizes.max()),
                                  labelled_pairs_within_namespace=int(allp), same_label_pairs=int(tp),
                                  pair_purity=float(tp / allp) if allp else np.nan))
    write(pd.DataFrame(comp_rows), "nn_components_purity.tsv")


# ----------------------------------------------------------------------------- stage 2b
def stage2b() -> None:
    """Why NN links disagree on label: label agreement of known-cohort NN links (d <= 0.25) by structural similarity.

    TM-align results for these 709 links exist only for d <= 0.25 (ws4 posthoc_nn_link_pairs.tsv.gz)."""
    p = pd.read_csv(WS4 / "posthoc_nn_link_pairs.tsv.gz", sep="\t", keep_default_na=False)
    k = p[p["set"] == "known_matched_seed0"].copy()
    k["both"] = (k["label_a"] != "") & (k["label_b"] != "")
    k["same"] = k["label_a"] == k["label_b"]
    k["max_tm"] = np.maximum(k["tm1"], k["tm2"])
    b = k[k["both"]].copy()
    edges = [0.0, 0.4, 0.5, 0.6, 0.7, 1.01]
    b["tm_bin"] = pd.cut(b["tm"], edges, right=False)
    rows = []
    for lab, g in list(b.groupby("tm_bin", observed=True)) + [("TM_min >= 0.6", b[b["tm"] >= 0.6]),
                                                              ("TM_min >= 0.5", b[b["tm"] >= 0.5]),
                                                              ("all both-labelled", b)]:
        lo, hi = wilson(g["same"].sum(), len(g))
        rows.append(dict(tm_min_bin=str(lab), n_links=len(g), n_same_label=int(g["same"].sum()),
                         label_agreement=float(g["same"].mean()), wilson_lo=float(lo), wilson_hi=float(hi),
                         median_nn_d=float(g["nn_d"].median())))
    rows.append(dict(tm_min_bin="all links d<=0.25 (incl. unlabelled)", n_links=len(k),
                     n_same_label=np.nan, label_agreement=np.nan, wilson_lo=np.nan, wilson_hi=np.nan,
                     median_nn_d=float(k["nn_d"].median())))
    out = pd.DataFrame(rows)
    write(out, "nn_label_ceiling_d025.tsv")
    log("\n" + out.to_string())


# ----------------------------------------------------------------------------- stage 3
def avg_linkage_groups(merges, n: int, tau: float) -> np.ndarray:
    return labels_from_merges(n, merges, min_sim=1.0 - tau - 1e-9)


def group_row(lab: np.ndarray, sizes: np.ndarray) -> dict:
    units_per = np.bincount(lab)
    dom_per = np.bincount(lab, weights=sizes)
    multi = units_per >= 2
    n, dom = len(lab), float(sizes.sum())
    return dict(
        groups_total=int(len(units_per)), multi_unit_groups=int(multi.sum()),
        units_in_groups=int(units_per[multi].sum()), share_units_in_groups=float(units_per[multi].sum() / n),
        domains_in_groups=int(dom_per[multi].sum()), share_domains_in_groups=float(dom_per[multi].sum() / dom),
        largest_group_units=int(units_per.max()), largest_group_domains=int(dom_per.max()),
        median_multi_group_units=float(np.median(units_per[multi])) if multi.any() else np.nan,
    )


def components(n: int, ii: np.ndarray, jj: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(ii) == 0:
        return np.arange(n)
    return connected_components(coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(n, n)), directed=False)[1]


def candidate_taus() -> dict[float, list[str]]:
    """Operating points from stages 1-2, keyed by tau (several reasons may share one tau)."""
    c: dict[float, list[str]] = {}

    def add(t, why):
        if t is not None and not np.isnan(t):
            c.setdefault(round(float(t), 2), []).append(why)

    for t in FIXED_TAUS:
        add(t, "fixed")
    pt = pd.read_csv(OUT / "pair_thresholds.tsv", sep="\t")
    sel = pt[(pt.curve.isin(["seen_matched", "withheld_h50head"])) & (pt.pi_scenario == "own")
             & (pt.criterion == "point")]
    for _, r in sel.iterrows():
        add(r.largest_tau_any, f"pair-level {r.curve} {r['mode']} point precision>={r.threshold:.2f} (largest tau)")
        if r.largest_tau_contiguous != r.largest_tau_any:
            add(r.largest_tau_contiguous, f"pair-level {r.curve} {r['mode']} point precision>={r.threshold:.2f} (contiguous)")
    nt = pd.read_csv(OUT / "nn_thresholds.tsv", sep="\t")
    for _, r in nt[(nt.criterion == "max_point_precision_over_tau") & (nt.variant == "both_labelled")].iterrows():
        add(r.largest_tau, f"known-cohort {r.rule}: tau of maximum label precision ({r.precision:.2f})")
    return dict(sorted(c.items()))


def stage3() -> None:
    units, sizes, means = load_units()
    n = len(units)
    sz = sizes.astype(float)
    t0 = time.time()
    merges = upgma_weighted(means, sz, stop_sim=1.0 - float(APP_TAUS.max()))
    log(f"UPGMA to tau {APP_TAUS.max()}: {len(merges)} merges in {time.time() - t0:.0f} s")
    d_nn, j_nn = nn_dist(means)
    mutual = j_nn[j_nn] == np.arange(n)
    ii_all = np.arange(n)

    e = nn_edges()
    nc = len(e)
    c_d, c_j = e["d"].to_numpy(), e["j"].to_numpy()
    c_mut = e["mutual"].to_numpy()
    gc = pd.read_csv(WS4 / "group_counts.tsv", sep="\t")

    rows = []
    for tau in APP_TAUS:
        within = d_nn <= tau + EPS
        # (a) pre-specified average linkage
        lab = avg_linkage_groups(merges, n, tau)
        rows.append(dict(set="novel", rule="a_avg_linkage", tau=tau, units_with_nn_within_tau=int(within.sum()),
                         **group_row(lab, sz)))
        # (b) mutual-NN pairs only
        m = within & mutual
        lab_b = components(n, ii_all[m], j_nn[m])
        rows.append(dict(set="novel", rule="b_mutual_nn_pairs", tau=tau, units_with_nn_within_tau=int(within.sum()),
                         **group_row(lab_b, sz)))
        # (c) all NN edges (connected components)
        lab_c = components(n, ii_all[within], j_nn[within])
        rows.append(dict(set="novel", rule="c_nn_edge_components", tau=tau, units_with_nn_within_tau=int(within.sum()),
                         **group_row(lab_c, sz)))
        # matched known cohort (domains are not available locally: known_units.tsv.gz stays on Robin)
        w = c_d <= tau + EPS
        for rule, msk in (("b_mutual_nn_pairs", w & c_mut), ("c_nn_edge_components", w)):
            lab_k = components(nc, np.arange(nc)[msk], c_j[msk])
            r = group_row(lab_k, np.ones(nc))
            for k in ("domains_in_groups", "share_domains_in_groups", "largest_group_domains"):
                r[k] = np.nan
            rows.append(dict(set="matched_known_cohort", rule=rule, tau=tau, units_with_nn_within_tau=int(w.sum()), **r))
        g = gc[(gc["set"] == "known_matched_seed0") & np.isclose(gc["tau"], tau)]
        if len(g):
            g = g.iloc[0]
            rows.append(dict(set="matched_known_cohort", rule="a_avg_linkage", tau=tau,
                             units_with_nn_within_tau=int(w.sum()), groups_total=int(g.groups),
                             multi_unit_groups=int(g.multi_unit_groups), units_in_groups=int(g.units_in_multi),
                             share_units_in_groups=float(g.units_in_multi / g.units),
                             largest_group_units=int(g.largest_units)))
    cur = pd.DataFrame(rows)
    cur["share_units_with_nn_within_tau"] = cur["units_with_nn_within_tau"] / np.where(cur["set"] == "novel", n, nc)
    write(cur, "novel_application_curve.tsv")

    cands = candidate_taus()
    sel_rows = []
    for tau, why in cands.items():
        part = cur[np.isclose(cur["tau"], tau)].copy()
        part.insert(0, "why_selected", "; ".join(why))
        sel_rows.append(part)
    sel = pd.concat(sel_rows, ignore_index=True)
    write(sel, "novel_application_selected.tsv")
    write(pd.DataFrame([dict(tau=t, reasons="; ".join(w)) for t, w in cands.items()]), "candidate_operating_points.tsv")

    # group memberships at the selected taus
    memb = pd.DataFrame(dict(unit=units, domains=sizes))
    for tau in cands:
        memb[f"avglink_{tau:.2f}"] = avg_linkage_groups(merges, n, tau)
    memb.to_csv(OUT / "novel_groups_selected.tsv.gz", sep="\t", index=False)
    SUMMARY["candidate_taus"] = {f"{t:.2f}": w for t, w in cands.items()}
    log("\n" + sel[sel["rule"].isin(["a_avg_linkage", "b_mutual_nn_pairs"]) & (sel["set"] == "novel")][
        ["tau", "rule", "units_with_nn_within_tau", "multi_unit_groups", "units_in_groups", "domains_in_groups",
         "largest_group_units", "groups_total"]].to_string())


# ----------------------------------------------------------------------------- stage 4
TM_RE = __import__("re").compile(r"TM-score=\s*([0-9.]+)\s*\(if normalized by length of (?:Chain|Structure)_([12])")


def _tmalign(job: tuple[str, str]) -> tuple[str, str, float, float]:
    a, b = job
    res = subprocess.run(["TMalign", str(NG / "reps/pdb" / f"{a}.pdb"), str(NG / "reps/pdb" / f"{b}.pdb")],
                         capture_output=True, text=True)
    got = {k: float(v) for v, k in TM_RE.findall(res.stdout)}
    return a, b, got.get("1", np.nan), got.get("2", np.nan)


def tm_pairs(pairs: pd.DataFrame, cache: Path = OUT / "tm_cache.tsv", threads: int = 12) -> pd.DataFrame:
    """Add tm1/tm2/max_tm/min_tm for (a, b) unit pairs, canonicalised so a < b; results cached to a TSV."""
    p = pairs.copy()
    swap = p["a"] > p["b"]
    p.loc[swap, ["a", "b"]] = p.loc[swap, ["b", "a"]].to_numpy()
    done = pd.read_csv(cache, sep="\t") if cache.exists() else pd.DataFrame(columns=["a", "b", "tm1", "tm2"])
    have = set(zip(done["a"], done["b"]))
    todo = sorted({(a, b) for a, b in zip(p["a"], p["b"]) if (a, b) not in have})
    if todo:
        log(f"TMalign on {len(todo)} new pairs ({len(have)} cached)")
        with ThreadPoolExecutor(threads) as ex:
            new = list(ex.map(_tmalign, todo, chunksize=4))
        done = pd.concat([done, pd.DataFrame(new, columns=["a", "b", "tm1", "tm2"])], ignore_index=True)
        assert not done[["tm1", "tm2"]].isna().any().any(), "TMalign failures"
        done.to_csv(cache, sep="\t", index=False, float_format="%.5f")
    p = p.merge(done, on=["a", "b"], how="left")
    p["max_tm"] = np.maximum(p["tm1"], p["tm2"])
    p["min_tm"] = np.minimum(p["tm1"], p["tm2"])
    return p


def median_ci(x: np.ndarray, seed: int = SEED) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    b = np.median(rng.choice(x, size=(N_BOOT, len(x))), axis=1)
    return float(np.median(x)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def summarise_tm(name: str, v: pd.DataFrame, extra: dict | None = None) -> dict:
    mx, mn = v["max_tm"].to_numpy(), v["min_tm"].to_numpy()
    a = median_ci(mx)
    b = median_ci(mn)
    r = dict(set=name, n_pairs=len(v), median_max_tm=a[0], median_max_tm_lo=a[1], median_max_tm_hi=a[2],
             median_min_tm=b[0], median_min_tm_lo=b[1], median_min_tm_hi=b[2],
             share_max_tm_ge_0_5=float((mx >= 0.5).mean()), share_min_tm_ge_0_5=float((mn >= 0.5).mean()))
    r.update(extra or {})
    return r


def stage4() -> None:
    units, sizes, means = load_units()
    n = len(units)
    sz = sizes.astype(float)
    cand = pd.read_csv(OUT / "pair_thresholds.tsv", sep="\t")
    r = cand[(cand.curve == "withheld_h50head") & (cand["mode"] == "div") & (cand.pi_scenario == "own")
             & (cand.criterion == "point") & (cand.threshold == 0.95)].iloc[0]
    tau_best = round(float(r.largest_tau_any), 2)
    tau_far = 0.57
    log(f"best candidate tau (H50 head, divergent, point precision >= 0.95): {tau_best}")
    SUMMARY["tau_best"] = tau_best

    merges = upgma_weighted(means, sz, stop_sim=1.0 - tau_far)
    d_nn, j_nn = nn_dist(means)
    mutual = j_nn[j_nn] == np.arange(n)
    rng = np.random.default_rng(SEED)

    def sample(df: pd.DataFrame, k: int = 600) -> pd.DataFrame:
        return df if len(df) <= k else df.iloc[np.sort(rng.choice(len(df), k, replace=False))].reset_index(drop=True)

    def band(d):
        edges = [0.25, 0.30, 0.35, tau_best, tau_far]
        names = ["(0.25,0.30]", "(0.30,0.35]", f"(0.35,{tau_best:.2f}]", f"({tau_best:.2f},{tau_far:.2f}]"]
        out = np.full(len(d), "", dtype=object)
        for lo, hi, nm in zip(edges[:-1], edges[1:], names):
            out[(d > lo + EPS) & (d <= hi + EPS)] = nm
        return out

    # (a) average linkage: one random cross pair per merge with height in (0.25, tau]; (b) mutual NN; (c) NN edges
    members = {i: [i] for i in range(n)}
    rows_a = []
    for i, j, s in merges:
        if s < 1.0 - 0.25 - 1e-9:
            a, b = int(rng.choice(members[i])), int(rng.choice(members[j]))
            rows_a.append((units[a], units[b], 1.0 - s, 1.0 - float(means[a] @ means[b]), len(members[i]), len(members[j])))
        members[i] = members[i] + members[j]
        del members[j]
    pa = pd.DataFrame(rows_a, columns=["a", "b", "merge_height_d", "pair_d", "size_a", "size_b"])
    pa["rule"] = "a_avg_linkage_merge_event"
    ib = np.arange(n)
    nb = (d_nn > 0.25 + EPS) & (d_nn <= tau_far + EPS)
    pb = pd.DataFrame(dict(a=units[ib[nb & mutual & (ib < j_nn)]], b=units[j_nn[nb & mutual & (ib < j_nn)]],
                           pair_d=d_nn[nb & mutual & (ib < j_nn)]))
    pb["rule"] = "b_mutual_nn_pair"
    keep = nb & ~(mutual & (ib > j_nn))  # an unordered mutual pair once
    pc = pd.DataFrame(dict(a=units[ib[keep]], b=units[j_nn[keep]], pair_d=d_nn[keep]))
    pc["rule"] = "c_nn_edge"
    pa["merge_height_d"] = pa["merge_height_d"].round(6)

    pools = {}
    for rule, df, dcol in (("a_avg_linkage_merge_event", pa, "merge_height_d"), ("b_mutual_nn_pair", pb, "pair_d"),
                           ("c_nn_edge", pc, "pair_d")):
        df = df.copy()
        df["d_for_band"] = df[dcol]
        pools[rule] = df
    SUMMARY["newly_linked_pool_sizes"] = {}
    sampled = []
    for rule, df in pools.items():
        within = df[df["d_for_band"] <= tau_best + EPS]
        beyond = df[(df["d_for_band"] > tau_best + EPS) & (df["d_for_band"] <= tau_far + EPS)]
        SUMMARY["newly_linked_pool_sizes"][rule] = dict(
            new_links_up_to_tau_best=len(within), new_links_tau_best_to_0_57=len(beyond))
        s1 = sample(within, 600).assign(part="main_0.25_to_tau_best")
        s2 = sample(beyond, 200).assign(part="beyond_tau_best_to_0.57")
        sampled += [s1, s2]
    pairs = pd.concat(sampled, ignore_index=True)
    pairs["band"] = band(pairs["d_for_band"].to_numpy())
    pairs = tm_pairs(pairs[["rule", "part", "band", "a", "b", "d_for_band", "pair_d"]])
    write(pairs, "newly_linked_pairs.tsv")

    rows = []
    for rule in pools:
        g = pairs[pairs["rule"] == rule]
        rows.append(summarise_tm(f"novel new links {rule}, 0.25 < d <= {tau_best:.2f}",
                                 g[g["part"] == "main_0.25_to_tau_best"], dict(group="novel_new_links", rule=rule)))
        for bnd, gb in g[g["part"] == "main_0.25_to_tau_best"].groupby("band"):
            rows.append(summarise_tm(f"novel new links {rule}, band {bnd}", gb, dict(group="novel_new_links_band", rule=rule)))
        gx = g[g["part"] == "beyond_tau_best_to_0.57"]
        rows.append(summarise_tm(f"novel new links {rule}, {tau_best:.2f} < d <= 0.57", gx,
                                 dict(group="novel_new_links_beyond", rule=rule)))
    # baselines
    gp = pd.read_csv(NG / "group_pairs.tsv", sep="\t")
    for kind, nm in (("within", "existing within-0.25-group pairs (a15)"),
                     ("control_near", "existing nearest cross-group controls (a15)"),
                     ("control_random", "existing random unit pairs (a15)")):
        rows.append(summarise_tm(nm, gp[gp["kind"] == kind], dict(group="baseline_novel", rule="")))
    ps = pd.read_csv(WS4 / "pairs_seen.tsv.gz", sep="\t")
    ps = ps[ps["set"] == "matched"]
    ps["max_tm"], ps["min_tm"] = np.maximum(ps["tm1"], ps["tm2"]), ps["tm"]
    for kind, nm in (("same", "known clusters, random same-label pairs (ws4 seen matched)"),
                     ("diff", "known clusters, random different-label pairs (ws4 seen matched)")):
        rows.append(summarise_tm(nm, ps[ps["kind"] == kind], dict(group="baseline_known", rule="")))
    out = pd.DataFrame(rows)
    write(out, "structural_sanity.tsv")
    log("\n" + out[["set", "n_pairs", "median_max_tm", "median_min_tm", "share_max_tm_ge_0_5"]].to_string())


def write_summary() -> None:
    p = OUT / "summary.json"
    cur = json.loads(p.read_text()) if p.exists() else {}
    cur.update(SUMMARY)
    p.write_text(json.dumps(cur, indent=1, default=float) + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    stages = sys.argv[1:] or ["0", "1", "2", "2b", "3", "4"]
    for st in stages:
        globals()[f"stage{st}"]()
    write_summary()
