"""E8: HomCheck evidence classes on the S20 known-superfamily benchmark queries.

Question: on benchmark queries with known superfamily, how do queries distribute over the HomCheck evidence
classes under the deployed rules, how precise is each class, and what does Foldseek return for the queries that
only ContrasTED assigns correctly? (POST HOC, exploratory; read-only on all inputs.)

Deployed rules (see outputs/analysis/reference_evidence/benchmark_controls/foldseek_deployed_gate/RESULTS.md section 1):
  ContrasTED H : production head nearest CATH reference, d <= 0.25 and length ratio >= 0.60.
  Foldseek  H  : deployed rank-one hit (h2_foldseek_deployed_rank1.tsv: Foldseek-alignment min-TM, alignment-span
                 min-coverage), E <= 0.01, min-TM >= 0.50, min-coverage >= 0.60.
  Foldseek  T  : the same TM and coverage gates with 0.01 < E <= 0.05 (a topology seed in TED; with ContrasTED H it
                 is the TED class `contrasted_h_foldseek_t`).

uv run --frozen --no-sync python reproduce/validation/assignment_quality/benchmark_evidence_classes.py
"""
from __future__ import annotations

import json
import os
import re
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT / "outputs/analysis/reference_evidence"
G1_DIR = FIG / "calibration/operating_curves"
H2_DIR = FIG / "benchmark_controls/foldseek_deployed_gate"
WSB = FIG / "ted_precision"
OUT = ROOT / "outputs/analysis/assignment_quality/benchmark_evidence"

D_MAX, LR_MIN = 0.25, 0.60
E_H, E_T = 0.01, 0.05
TM_MIN, COV_MIN = 0.50, 0.60
B, SEED = 2000, 0
Z = 1.959963984540054

CLASS_ORDER = ["agreed", "contrasted_only_all", "contrasted_only_strict", "contrasted_h_foldseek_t",
               "foldseek_only", "disagree", "no_call"]


# ---------------------------------------------------------------- helpers
def topo(sf: str) -> str:
    return ".".join(str(sf).split(".")[:3])


def wilson(k: float, n: float) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + Z**2 / n
    centre = (p + Z**2 / (2 * n)) / den
    half = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


class Boot:
    """Superfamily bootstrap. The benchmark has one query per superfamily (asserted), so resampling
    superfamilies is resampling rows."""

    def __init__(self, sf: pd.Series):
        assert sf.is_unique, "benchmark must have one query per superfamily"
        self.n = len(sf)
        self.idx = np.random.default_rng(SEED).integers(0, self.n, size=(B, self.n))

    def draws(self, num: np.ndarray, den: np.ndarray) -> np.ndarray:
        n_draw, d_draw = num.astype(float)[self.idx].sum(1), den.astype(float)[self.idx].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return n_draw / d_draw

    def diff(self, a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]):
        """Paired difference of two ratios over the same superfamily draws."""
        x = self.draws(*a) - self.draws(*b)
        ok = np.isfinite(x)
        lo, hi = np.percentile(x[ok], [2.5, 97.5])
        return float(lo), float(hi), int((~ok).sum())

    def ratio(self, num: np.ndarray, den: np.ndarray | None = None):
        num = num.astype(float)
        den = np.ones(self.n) if den is None else den.astype(float)
        n_draw, d_draw = num[self.idx].sum(1), den[self.idx].sum(1)
        ok = d_draw > 0
        stat = n_draw[ok] / d_draw[ok]
        if stat.size == 0:
            return np.nan, np.nan, B
        lo, hi = np.percentile(stat, [2.5, 97.5])
        return float(lo), float(hi), int((~ok).sum())


def stat_row(boot: Boot, subset: str, group: str, quantity: str, num: np.ndarray, den: np.ndarray | None) -> dict:
    k = int(num.sum())
    n = int(len(num) if den is None else den.sum())
    wl, wh = wilson(k, n)
    bl, bh, undefined = boot.ratio(num, den)
    return {"subset": subset, "group": group, "quantity": quantity, "k": k, "n": n,
            "value": k / n if n else np.nan, "boot_lo": bl, "boot_hi": bh,
            "wilson_lo": wl, "wilson_hi": wh, "boot_undefined_draws": undefined}


def share_row(subset, group, label, k, n):
    wl, wh = wilson(k, n)
    return {"subset": subset, "group": group, "category": label, "k": int(k), "n": int(n),
            "share": k / n if n else np.nan, "wilson_lo": wl, "wilson_hi": wh}


# ---------------------------------------------------------------- data
def load_frame() -> pd.DataFrame:
    g = pd.read_csv(G1_DIR / "g1_known_per_query.tsv", sep="\t")
    d = pd.read_csv(H2_DIR / "h2_foldseek_deployed_rank1.tsv", sep="\t")
    d = d[d["population"] == "known"].set_index("query_id")
    q = pd.DataFrame({
        "query_id": g["query_id"], "true_sf": g["true_sf"], "split": g["split"],
        "c_target": g["production_cnn_target"], "c_h": g["production_cnn_h"],
        "c_dist": g["production_cnn_distance"], "c_lr": g["production_length_ratio"],
        "g1_fs_h": g["fs_h"], "g1_fs_evalue": g["fs_evalue"],
        "g1_tm_min": g["fs_exact_tm_min"], "g1_cov_min": g["fs_exact_cov_min"],
    }).set_index("query_id")
    cols = d[["target", "target_sf", "evalue", "tm_min", "cov_min", "file_gate"]]
    cols.columns = ["fs_target", "fs_sf", "fs_e", "fs_tm", "fs_cov", "fs_file_gate"]
    q = q.join(cols, how="left")
    # review.md m9 (2026-11-16): 3o58E00 restored with a case-sensitive structure copy; was 1361 / 1491
    assert q["fs_target"].notna().sum() == 1363 and len(q) == 1492

    q["true_topo"] = q["true_sf"].map(topo)
    q["c_call"] = (q["c_dist"] <= D_MAX) & (q["c_lr"] >= LR_MIN)
    q["c_right"] = q["c_call"] & (q["c_h"] == q["true_sf"])
    q["fs_has"] = q["fs_target"].notna()
    q["fs_tm_ok"] = q["fs_has"] & (q["fs_tm"] >= TM_MIN)
    q["fs_cov_ok"] = q["fs_has"] & (q["fs_cov"] >= COV_MIN)
    struct = q["fs_tm_ok"] & q["fs_cov_ok"]
    q["fs_call"] = struct & (q["fs_e"] <= E_H)
    q["fs_tband"] = struct & (q["fs_e"] > E_H) & (q["fs_e"] <= E_T)
    assert ((struct & (q["fs_e"] <= E_T)) == (q["fs_file_gate"] == True)).all()  # noqa: E712
    q["fs_right"] = q["fs_call"] & (q["fs_sf"] == q["true_sf"])

    both = q["c_call"] & q["fs_call"]
    q["cls"] = np.select(
        [both & (q["c_h"] == q["fs_sf"]), both, q["c_call"] & q["fs_tband"], q["c_call"], q["fs_call"]],
        ["agreed", "disagree", "contrasted_h_foldseek_t", "contrasted_only_strict", "foldseek_only"],
        default="no_call")
    q.loc[q["cls"] == "contrasted_only_strict", "cls"] = "contrasted_only_strict"
    return q.reset_index()


def subsets(q: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"all": q, "test": q[q["split"] == "test"].reset_index(drop=True),
            "val": q[q["split"] == "val"].reset_index(drop=True)}


# ---------------------------------------------------------------- task 0
def reproduction(q: pd.DataFrame) -> pd.DataFrame:
    op = pd.read_csv(H2_DIR / "h2_operating_points.tsv", sep="\t")
    prod = op[(op["head"].str.startswith("production (with H50")) & (op["implementation"] == "deployed")
              & (op["s_ref"] == 0.50) & (op["setting"] != "production matched recall t")].set_index("arm")
    assert prod.index.is_unique
    fs_ref = op[(op["head"] == "H50") & (op["implementation"] == "deployed") & (op["s_ref"] == 0.50)
                & (op["arm"] == "foldseek")].iloc[0]
    ci = pd.read_csv(G1_DIR / "g1_check_i_reproduction.tsv", sep="\t").set_index(["head", "metric"])
    n = len(q)
    fs_acc, fs_cor = int(q["fs_call"].sum()), int(q["fs_right"].sum())
    c_acc, c_cor = int(q["c_call"].sum()), int(q["c_right"].sum())
    pred = np.where(q["fs_call"], q["fs_sf"], np.where(q["c_call"], q["c_h"], ""))
    conflict = q["c_call"] & q["fs_call"] & (q["c_h"] != q["fs_sf"])
    pred = np.where(conflict, "", pred)
    u_acc, u_cor = int((pred != "").sum()), int(((pred != "") & (pred == q["true_sf"])).sum())
    a = q["cls"] == "agreed"
    a_cor = int((a & q["c_right"]).sum())
    # G1-implementation cross-check (TMalign min-TM, aligned-length coverage, s = 0.58): 950/965 expected
    g1_call = (q["g1_fs_h"].notna() & (q["g1_fs_evalue"] <= E_H) & (q["g1_tm_min"] >= 0.58) & (q["g1_cov_min"] >= COV_MIN))
    g1_cor = int((g1_call & (q["g1_fs_h"] == q["true_sf"])).sum())
    rows = []

    def add(name, source, exp_k, exp_n, got_k, got_n):
        rows.append({"quantity": name, "source": source, "expected_k": exp_k, "expected_n": exp_n,
                     "expected_value": exp_k / exp_n, "reproduced_k": got_k, "reproduced_n": got_n,
                     "reproduced_value": got_k / got_n, "pass": bool(exp_k == got_k and exp_n == got_n)})

    add("Foldseek deployed gate: recall (correct / queries)", "h2_operating_points.tsv (H50 rows, s=0.50, deployed)",
        int(fs_ref["known_correct"]), int(fs_ref["known_n"]), fs_cor, n)
    add("Foldseek deployed gate: precision (correct / assigned)", "h2_operating_points.tsv",
        int(fs_ref["known_correct"]), int(fs_ref["known_accepted"]), fs_cor, fs_acc)
    r = prod.loc["contrasted"]
    add("ContrasTED d<=0.25 + length: recall (correct / queries)", "h2_operating_points.tsv (production, d<=0.25)",
        int(r["known_correct"]), int(r["known_n"]), c_cor, n)
    add("ContrasTED d<=0.25 + length: assigned share (the manuscript's 'assigned')",
        "g1_check_i_reproduction.tsv (production coverage 0.73458)", int(r["known_accepted"]), int(r["known_n"]), c_acc, n)
    add("ContrasTED d<=0.25 + length: precision (correct / assigned)", "h2_operating_points.tsv",
        int(r["known_correct"]), int(r["known_accepted"]), c_cor, c_acc)
    un = prod.loc["union"]
    add("Union rule (Foldseek label, else ContrasTED, conflicts abstain): recall", "h2_operating_points.tsv (union 0.50/0.25)",
        int(un["known_correct"]), int(un["known_n"]), u_cor, n)
    add("Union rule: precision", "h2_operating_points.tsv", int(un["known_correct"]), int(un["known_accepted"]), u_cor, u_acc)
    ag = prod.loc["agreement"]
    add("Agreement (both call, same label): assigned", "h2_operating_points.tsv (agreement 0.50/0.25)",
        int(ag["known_accepted"]), int(ag["known_n"]), int(a.sum()), n)
    add("Agreement: precision", "h2_operating_points.tsv", int(ag["known_correct"]), int(ag["known_accepted"]), a_cor, int(a.sum()))
    # G1 cross-check
    add("Cross-check, G1 implementation of Foldseek (TMalign TM, aligned coverage, s=0.58): correct / assigned",
        "g1_operating_points (m9 re-run: 951 of 1,492 correct; 951 of 966 assigned; was 950 of 965)", 951, 966, g1_cor, int(g1_call.sum()))
    # check_i value
    # g1_check_i_reproduction.tsv was computed on 1,492 queries (it still holds case-colliding 3o58E00): same count
    # of assigned queries, one more in the denominator
    assert round(ci.loc[("production", "coverage"), "reproduced"] * 1492) == c_acc
    assert abs(ci.loc[("production", "precision"), "reproduced"] - c_cor / c_acc) < 1e-12
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- task 1
def class_table(subset: str, q: pd.DataFrame) -> list[dict]:
    boot = Boot(q["true_sf"])
    cls = q["cls"].to_numpy()
    c_right, fs_right = q["c_right"].to_numpy(), q["fs_right"].to_numpy()
    c_call, fs_call = q["c_call"].to_numpy(), q["fs_call"].to_numpy()
    rows = []
    in_c_only_all = np.isin(cls, ["contrasted_only_strict", "contrasted_h_foldseek_t"])
    masks = {"agreed": cls == "agreed", "contrasted_only_all": in_c_only_all,
             "contrasted_only_strict": cls == "contrasted_only_strict",
             "contrasted_h_foldseek_t": cls == "contrasted_h_foldseek_t",
             "foldseek_only": cls == "foldseek_only", "disagree": cls == "disagree", "no_call": cls == "no_call"}
    for name in CLASS_ORDER:
        m = masks[name]
        rows.append(stat_row(boot, subset, name, "share_of_queries", m, None))
        if name in ("agreed", "contrasted_only_all", "contrasted_only_strict", "contrasted_h_foldseek_t"):
            rows.append(stat_row(boot, subset, name, "precision_contrasted_label", m & c_right, m))
        if name == "foldseek_only":
            rows.append(stat_row(boot, subset, name, "precision_foldseek_label", m & fs_right, m))
        if name == "disagree":
            rows.append(stat_row(boot, subset, name, "contrasted_right", m & c_right, m))
            rows.append(stat_row(boot, subset, name, "foldseek_right", m & fs_right, m))
            rows.append(stat_row(boot, subset, name, "neither_right", m & ~c_right & ~fs_right, m))
    # differences in precision between classes (TED-scale P2: ContrasTED only minus Foldseek only)
    pr = {"agreed": (masks["agreed"] & c_right, masks["agreed"]),
          "contrasted_only_strict": (masks["contrasted_only_strict"] & c_right, masks["contrasted_only_strict"]),
          "foldseek_only": (masks["foldseek_only"] & fs_right, masks["foldseek_only"])}
    for a, b in (("contrasted_only_strict", "foldseek_only"), ("agreed", "contrasted_only_strict"),
                 ("agreed", "foldseek_only")):
        lo, hi, undefined = boot.diff(pr[a], pr[b])
        pa, pb = pr[a][0].sum() / pr[a][1].sum(), pr[b][0].sum() / pr[b][1].sum()
        rows.append({"subset": subset, "group": "difference", "quantity": f"precision {a} minus {b}",
                     "k": np.nan, "n": np.nan, "value": pa - pb, "boot_lo": lo, "boot_hi": hi,
                     "wilson_lo": np.nan, "wilson_hi": np.nan, "boot_undefined_draws": undefined})
    # composition among ContrasTED calls (the TED 'gains' analogue) and among correct ContrasTED calls
    for name in ("agreed", "contrasted_only_strict", "contrasted_h_foldseek_t", "contrasted_only_all", "disagree"):
        rows.append(stat_row(boot, subset, name, "share_of_contrasted_calls", masks[name], c_call))
        rows.append(stat_row(boot, subset, name, "share_of_correct_contrasted_calls", masks[name] & c_right, c_right))
    # whole-method summaries
    rows.append(stat_row(boot, subset, "contrasted_all_calls", "share_of_queries", c_call, None))
    rows.append(stat_row(boot, subset, "contrasted_all_calls", "precision_contrasted_label", c_right, c_call))
    rows.append(stat_row(boot, subset, "foldseek_all_calls", "share_of_queries", fs_call, None))
    rows.append(stat_row(boot, subset, "foldseek_all_calls", "precision_foldseek_label", fs_right, fs_call))
    # H2 union rule: calls from the three non-conflicting classes
    single = np.isin(cls, ["agreed", "contrasted_only_strict", "contrasted_h_foldseek_t", "foldseek_only"])
    right = np.where(np.isin(cls, ["foldseek_only"]), fs_right, c_right) & single
    rows.append(stat_row(boot, subset, "union_rule_calls", "share_of_queries", single, None))
    rows.append(stat_row(boot, subset, "union_rule_calls", "precision", right, single))
    return rows


# ---------------------------------------------------------------- task 2
def hit_relation(q: pd.DataFrame) -> pd.Series:
    """Relation of Foldseek's deployed rank-one hit to the true superfamily."""
    rel = np.select(
        [~q["fs_has"], q["fs_sf"] == q["true_sf"], q["fs_sf"].fillna("").map(topo) == q["true_topo"]],
        ["no_rank1_hit", "same_sf", "different_sf_same_topology"], default="different_topology")
    return pd.Series(rel, index=q.index)


def _adder(rows, subset, n):
    def add(cat, mask, parent=""):
        r = share_row(subset, "level2" if parent else "level1", cat, int(mask.sum()), n)
        r["parent"] = parent
        rows.append(r)
    return add


def anatomy_contrasted_only(subset: str, q: pd.DataFrame) -> list[dict]:
    """Foldseek's deployed rank-one hit for every query that only ContrasTED assigns correctly
    (ContrasTED call correct, Foldseek call absent or wrong)."""
    s = q[q["c_right"] & ~q["fs_right"]].copy()
    n = len(s)
    rel = hit_relation(s)
    rows = [share_row(subset, "total", "queries only ContrasTED assigns correctly", n, n)]
    rows[0]["parent"] = ""
    add = _adder(rows, subset, n)
    same = rel == "same_sf"
    struct_ok = s["fs_tm_ok"] & s["fs_cov_ok"]
    e = s["fs_e"]
    add("1 no rank-one hit (deployed search: E <= 0.4766, length-ratio prefilter)", rel == "no_rank1_hit")
    c2 = "2 same-superfamily hit fails only E (TM and coverage pass)"
    add(c2, same & struct_ok & (e > E_H))
    add("2a 0.01 < E <= 0.05 (TED class contrasted_h_foldseek_t)", same & struct_ok & (e > E_H) & (e <= E_T), c2)
    add("2b 0.05 < E <= 0.5 (deployed search cannot report E > 0.4766)", same & struct_ok & (e > E_T) & (e <= 0.5), c2)
    add("2c E > 0.5 (not reported by the deployed search)", same & struct_ok & (e > 0.5), c2)
    c3 = "3 same-superfamily hit fails TM and/or coverage"
    add(c3, same & ~struct_ok)
    add("3a E <= 0.01; TM fails only", same & ~struct_ok & (e <= E_H) & ~s["fs_tm_ok"] & s["fs_cov_ok"], c3)
    add("3b E <= 0.01; coverage fails only", same & ~struct_ok & (e <= E_H) & s["fs_tm_ok"] & ~s["fs_cov_ok"], c3)
    add("3c E <= 0.01; TM and coverage fail", same & ~struct_ok & (e <= E_H) & ~s["fs_tm_ok"] & ~s["fs_cov_ok"], c3)
    add("3d E > 0.01 as well, and TM and/or coverage fail", same & ~struct_ok & (e > E_H), c3)
    for key, name in (("different_sf_same_topology", "4 hit to a different superfamily, same topology (analogue)"),
                      ("different_topology", "5 hit to a different topology")):
        m = rel == key
        add(name, m)
        add(name[0] + "a no call: passes TM and coverage, E > 0.01", m & struct_ok & ~s["fs_call"], name)
        add(name[0] + "b no call: fails TM and/or coverage", m & ~struct_ok, name)
        add(name[0] + "c Foldseek H call to the wrong superfamily (class disagree)", m & s["fs_call"], name)
    top = [r for r in rows if r["group"] == "level1"]
    assert sum(r["k"] for r in top) == n, (subset, sum(r["k"] for r in top), n)
    for parent in {r["parent"] for r in rows if r["parent"]}:
        kids = sum(r["k"] for r in rows if r["parent"] == parent)
        assert kids == next(r["k"] for r in rows if r["category"] == parent), parent
    return rows


def anatomy_foldseek_only(subset: str, q: pd.DataFrame) -> list[dict]:
    """ContrasTED's nearest neighbour for every query that only Foldseek assigns correctly
    (Foldseek call correct, ContrasTED call absent or wrong)."""
    s = q[q["fs_right"] & ~q["c_right"]].copy()
    n = len(s)
    rows = [share_row(subset, "total", "queries only Foldseek assigns correctly", n, n)]
    rows[0]["parent"] = ""
    add = _adder(rows, subset, n)
    same_sf = s["c_h"] == s["true_sf"]
    same_topo = (s["c_h"].map(topo) == s["true_topo"]) & ~same_sf
    other = ~same_sf & ~same_topo
    d, lr = s["c_dist"], s["c_lr"]
    d_fail, lr_fail = d > D_MAX, lr < LR_MIN
    assert not (same_sf & s["c_call"]).any()
    c1 = "1 nearest neighbour in the true superfamily, ContrasTED call fails its gate"
    add(c1, same_sf)
    add("1a 0.25 < d <= 0.30 (length ratio passes)", same_sf & d_fail & ~lr_fail & (d <= 0.30), c1)
    add("1b 0.30 < d <= 0.35 (length ratio passes)", same_sf & d_fail & ~lr_fail & (d > 0.30) & (d <= 0.35), c1)
    add("1c d > 0.35 (length ratio passes)", same_sf & d_fail & ~lr_fail & (d > 0.35), c1)
    add("1d d <= 0.25 but length ratio < 0.60", same_sf & ~d_fail & lr_fail, c1)
    add("1e d > 0.25 and length ratio < 0.60", same_sf & d_fail & lr_fail, c1)
    for key, m, name in (("2", same_topo, "2 nearest neighbour in a different superfamily, same topology (analogue)"),
                         ("3", other, "3 nearest neighbour in a different topology")):
        add(name, m)
        add(key + "a no call: d > 0.25", m & ~s["c_call"] & d_fail, name)
        add(key + "b no call: d <= 0.25 but length ratio < 0.60", m & ~s["c_call"] & ~d_fail, name)
        add(key + "c ContrasTED H call to the wrong superfamily (class disagree)", m & s["c_call"], name)
    top = [r for r in rows if r["group"] == "level1"]
    assert sum(r["k"] for r in top) == n, (subset, sum(r["k"] for r in top), n)
    for parent in {r["parent"] for r in rows if r["parent"]}:
        kids = sum(r["k"] for r in rows if r["parent"] == parent)
        assert kids == next(r["k"] for r in rows if r["category"] == parent), parent
    return rows


def gate_margins(subset: str, q: pd.DataFrame) -> list[dict]:
    """How far the failing metric sits from its gate, for same-superfamily hits of the ContrasTED-only queries."""
    s = q[q["c_right"] & ~q["fs_right"] & (q["fs_sf"] == q["true_sf"])]
    struct_ok = s["fs_tm_ok"] & s["fs_cov_ok"]
    groups = {
        "2 fails only E: E-value": (s["fs_e"][struct_ok & (s["fs_e"] > E_H)], None),
        "3 TM fails (any): min-TM": (s["fs_tm"][~s["fs_tm_ok"]], TM_MIN - 0.05),
        "3 coverage fails (any): min-coverage": (s["fs_cov"][~s["fs_cov_ok"]], COV_MIN - 0.05),
    }
    rows = []
    for name, (x, near) in groups.items():
        qs = x.quantile([0, 0.25, 0.5, 0.75, 1]).to_list() if len(x) else [np.nan] * 5
        rows.append({"subset": subset, "category": name, "n": len(x), "min": qs[0], "q25": qs[1], "median": qs[2],
                     "q75": qs[3], "max": qs[4],
                     "within_0.05_of_gate": int((x >= near).sum()) if near is not None else np.nan})
    return rows


def supplementary_g1_rank1(subset: str, q: pd.DataFrame) -> list[dict]:
    """For queries only ContrasTED assigns correctly and with no deployed rank-one hit: the rank-one hit of the G1
    search (-s 9.5, E <= 1e6, no length prefilter, ordered by bits)."""
    s = q[q["c_right"] & ~q["fs_right"] & ~q["fs_has"]]
    n = len(s)
    rows = [share_row(subset, "total", "only ContrasTED correct, no deployed rank-one hit", n, n)]
    rows[0]["parent"] = ""
    has = s["g1_fs_h"].notna()
    same = has & (s["g1_fs_h"] == s["true_sf"])
    sametopo = has & ~same & (s["g1_fs_h"].fillna("").map(topo) == s["true_topo"])
    e = s["g1_fs_evalue"]
    add = _adder(rows, subset, n)
    add("G1 rank-one: no hit even at E <= 1e6", ~has)
    add("G1 rank-one: same superfamily, E <= 0.01", same & (e <= E_H))
    add("G1 rank-one: same superfamily, 0.01 < E <= 0.05", same & (e > E_H) & (e <= E_T))
    add("G1 rank-one: same superfamily, 0.05 < E <= 0.5", same & (e > E_T) & (e <= 0.5))
    add("G1 rank-one: same superfamily, E > 0.5", same & (e > 0.5))
    add("G1 rank-one: different superfamily, same topology", sametopo)
    add("G1 rank-one: different topology", has & ~same & ~sametopo)
    assert sum(r["k"] for r in rows if r["group"] == "level1") == n
    return rows



def extras(subset: str, q: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """(a) precision of the ContrasTED label by distance band within agreed and ContrasTED-only calls;
    (b) topology of the wrong calls in each class (single-method labels; disagree reported for both)."""
    by_dist = []
    edges = [0, 0.10, 0.15, 0.20, 0.25]
    for name, members in (("agreed", ["agreed"]), ("contrasted_only_all", ["contrasted_only_strict", "contrasted_h_foldseek_t"])):
        for lo, hi in pairwise(edges):
            m = q["cls"].isin(members) & (q["c_dist"] > lo) & (q["c_dist"] <= hi)
            r = share_row(subset, name, f"{lo:.2f} < d <= {hi:.2f}", int((m & q["c_right"]).sum()), int(m.sum()))
            r["median_distance"] = float(q.loc[m, "c_dist"].median()) if m.any() else np.nan
            by_dist.append(r)
    wrong = []
    single = {"agreed": ("c_h", q["cls"] == "agreed"),
              "contrasted_only_all": ("c_h", q["cls"].isin(["contrasted_only_strict", "contrasted_h_foldseek_t"])),
              "foldseek_only": ("fs_sf", q["cls"] == "foldseek_only"),
              "disagree (ContrasTED label)": ("c_h", q["cls"] == "disagree"),
              "disagree (Foldseek label)": ("fs_sf", q["cls"] == "disagree")}
    for name, (col, m) in single.items():
        bad = q[m & (q[col] != q["true_sf"])]
        same_topo = int((bad[col].map(topo) == bad["true_topo"]).sum())
        r = share_row(subset, name, "wrong superfamily label with the correct topology", same_topo, len(bad))
        r["calls_in_class"] = int(m.sum())
        topo_ok = int((q.loc[m, col].map(topo) == q.loc[m, "true_topo"]).sum())
        r["calls_with_correct_topology"] = topo_ok
        r["topology_level_precision"] = topo_ok / int(m.sum()) if m.any() else np.nan
        wrong.append(r)
    return by_dist, wrong


# ---------------------------------------------------------------- task 3
def complementarity(subset: str, q: pd.DataFrame) -> list[dict]:
    boot = Boot(q["true_sf"])
    c, f = q["c_right"].to_numpy(), q["fs_right"].to_numpy()
    cls = q["cls"].to_numpy()
    rows = []

    def add(name, num, den=None):
        rows.append(stat_row(boot, subset, "complementarity", name, num, den))

    add("recall ContrasTED alone (correct call / queries)", c)
    add("recall Foldseek alone (correct call / queries)", f)
    add("union recall (at least one method makes a correct call)", c | f)
    add("intersection (both make a correct call)", c & f)
    add("only ContrasTED correct", c & ~f)
    add("only Foldseek correct", f & ~c)
    add("neither method makes a correct call", ~c & ~f)
    # superfamily-level counts
    by_sf = q.groupby("true_sf")[["c_right", "fs_right"]].any()
    assert len(by_sf) == len(q)
    rows.append({"subset": subset, "group": "complementarity", "quantity": "superfamilies recovered only by ContrasTED",
                 "k": int((by_sf["c_right"] & ~by_sf["fs_right"]).sum()), "n": len(by_sf),
                 "value": (by_sf["c_right"] & ~by_sf["fs_right"]).mean()})
    rows.append({"subset": subset, "group": "complementarity", "quantity": "superfamilies recovered only by Foldseek",
                 "k": int((~by_sf["c_right"] & by_sf["fs_right"]).sum()), "n": len(by_sf),
                 "value": (~by_sf["c_right"] & by_sf["fs_right"]).mean()})
    # queries no method assigns
    nc = cls == "no_call"
    add("no call by either method", nc)
    d, lr = q["c_dist"].to_numpy(), q["c_lr"].to_numpy()
    nn_ok = (q["c_h"] == q["true_sf"]).to_numpy()
    add("no call: ContrasTED nearest neighbour in the true superfamily, d > 0.25", nc & nn_ok & (d > D_MAX), nc)
    add("   of which 0.25 < d <= 0.30", nc & nn_ok & (d > D_MAX) & (d <= 0.30), nc)
    add("   of which 0.30 < d <= 0.35", nc & nn_ok & (d > 0.30) & (d <= 0.35), nc)
    add("   of which d > 0.35", nc & nn_ok & (d > 0.35), nc)
    add("no call: correct nearest neighbour, d <= 0.25 but length ratio < 0.60", nc & nn_ok & (d <= D_MAX) & (lr < LR_MIN), nc)
    add("no call: ContrasTED nearest neighbour correct at any distance (d > 0.25 or length gate)", nc & nn_ok, nc)
    same_fs = (q["fs_sf"] == q["true_sf"]).to_numpy()
    add("no call: Foldseek rank-one hit in the true superfamily but fails a gate", nc & same_fs, nc)
    add("no call: neither nearest neighbour nor rank-one hit in the true superfamily", nc & ~nn_ok & ~same_fs, nc)
    # broader: neither correct (includes wrong calls)
    nn = ~c & ~f
    add("neither correct: ContrasTED nearest neighbour correct but call fails the gate", nn & nn_ok & ~q["c_call"].to_numpy(), nn)
    add("neither correct: ContrasTED call wrong (assigned to another superfamily)", nn & q["c_call"].to_numpy() & ~nn_ok, nn)
    add("neither correct: Foldseek call wrong", nn & q["fs_call"].to_numpy() & ~same_fs, nn)
    # H2 union rule (conflicts abstain)
    pred = np.where(q["fs_call"], q["fs_sf"], np.where(q["c_call"], q["c_h"], ""))
    conflict = q["c_call"] & q["fs_call"] & (q["c_h"] != q["fs_sf"])
    pred = np.where(conflict, "", pred)
    add("H2 union rule recall (Foldseek label, else ContrasTED, conflicts abstain)", ((pred != "") & (pred == q["true_sf"])).to_numpy())
    return rows


# ---------------------------------------------------------------- task 4
def ted_reference() -> dict:
    ag = pd.read_csv(WSB / "tables/agreement.tsv", sep="\t")
    ag = ag[(ag["rule"] == "primary") & (ag["stratum"] == "all") & (ag["restriction"] == "representable")
            & (ag["unit"] == "protein") & (ag["level"] == "H")]
    gene3d = {(r["class"], r["method"]): (int(r["n_covered"]), int(r["n_agree"]), r["agreement"], r["lo"], r["hi"])
              for _, r in ag.iterrows()}
    inv = json.loads((WSB / "data/inventory.json").read_text())["classes"]
    tally = pd.read_csv(ROOT / "outputs/analysis/annotation_gains/globular_tally.tsv", sep="\t")
    gains = tally[tally["globular_like"]].groupby("hc_bucket")["domains"].sum().to_dict()
    stats_env = os.environ.get("CONTRASTED_STATS_TEX", "").strip()
    stats_path = Path(stats_env) if stats_env else ROOT / "outputs/tables/statistics/study_statistics.tex"
    macros: dict[str, str] = {}
    if stats_path.is_file():
        tex = stats_path.read_text()
        macros = {m: v for m, v in re.findall(r"\\newcommand\{\\(VtAln\w+)\}\{([^}]*)\}", tex)}
    return {"gene3d": gene3d, "inventory": {k: v["rows"] for k, v in inv.items()}, "gains": gains, "macros": macros}


def side_by_side(boot_rows: pd.DataFrame, ted: dict) -> pd.DataFrame:
    def get(subset, group, quantity):
        r = boot_rows[(boot_rows["subset"] == subset) & (boot_rows["group"] == group) & (boot_rows["quantity"] == quantity)]
        assert len(r) == 1, (subset, group, quantity)
        return r.iloc[0]

    gains, inv, g3 = ted["gains"], ted["inventory"], ted["gene3d"]
    total_gain = sum(gains.values())
    called = {k: inv[k] for k in ("agreed", "contrasted_only", "contrasted_h_foldseek_t", "disagree")}
    called_total = sum(called.values())
    fs_called = {k: inv[k] for k in ("agreed", "foldseek_only", "disagree", "contrasted_h_foldseek_t", "t_seed")}
    del fs_called
    # optional macro cross-check (rounded to 0.1) when manuscript stats TeX is available
    mac = ted["macros"]
    for key, name in (("VtAlnAgreedPct", "agreed"), ("VtAlnCoPct", "contrasted_only"),
                      ("VtAlnTopoPct", "contrasted_h_foldseek_t"), ("VtAlnDisagreePct", "disagree")):
        if key in mac:
            assert abs(float(mac[key]) - 100 * gains[name] / total_gain) < 0.05, (key, name)
    rows = []
    bench_class = {"agreed": "agreed", "contrasted_only": "contrasted_only_strict",
                   "contrasted_h_foldseek_t": "contrasted_h_foldseek_t", "disagree": "disagree",
                   "foldseek_only": "foldseek_only"}
    for ted_class, bclass in bench_class.items():
        row = {"class": ted_class}
        for subset in ("all", "test"):
            if ted_class != "foldseek_only":
                s = get(subset, bclass, "share_of_contrasted_calls")
                row[f"bench_{subset}_share_of_contrasted_calls"] = s["value"]
                row[f"bench_{subset}_share_k"], row[f"bench_{subset}_share_n"] = s["k"], s["n"]
            s = get(subset, bclass, "share_of_queries")
            row[f"bench_{subset}_share_of_queries"] = s["value"]
            row[f"bench_{subset}_share_of_queries_k"] = s["k"]
            if ted_class == "disagree":
                for who in ("contrasted_right", "foldseek_right"):
                    p = get(subset, bclass, who)
                    row[f"bench_{subset}_{who}"] = p["value"]
                    row[f"bench_{subset}_{who}_k"], row[f"bench_{subset}_{who}_n"] = p["k"], p["n"]
                    row[f"bench_{subset}_{who}_lo"], row[f"bench_{subset}_{who}_hi"] = p["boot_lo"], p["boot_hi"]
            else:
                qty = "precision_foldseek_label" if ted_class == "foldseek_only" else "precision_contrasted_label"
                p = get(subset, bclass, qty)
                row[f"bench_{subset}_precision"] = p["value"]
                row[f"bench_{subset}_precision_k"], row[f"bench_{subset}_precision_n"] = p["k"], p["n"]
                row[f"bench_{subset}_precision_lo"], row[f"bench_{subset}_precision_hi"] = p["boot_lo"], p["boot_hi"]
        if ted_class in gains:
            row["ted_gain_domains"] = gains[ted_class]
            row["ted_gain_share"] = gains[ted_class] / total_gain
        row["ted_domains_all"] = inv.get(ted_class)
        if ted_class in called:
            row["ted_share_of_contrasted_called"] = called[ted_class] / called_total
        if ted_class == "disagree":
            for method in ("contrasted", "foldseek"):
                n, k, v, lo, hi = g3[("disagree", method)]
                row[f"gene3d_{method}_n_covered"], row[f"gene3d_{method}_n_agree"] = n, k
                row[f"gene3d_{method}_agreement"] = v
                row[f"gene3d_{method}_lo"], row[f"gene3d_{method}_hi"] = lo, hi
        else:
            key = (ted_class, "both" if ted_class == "agreed" else "foldseek" if ted_class == "foldseek_only" else "contrasted")
            n, k, v, lo, hi = g3[key]
            row["gene3d_n_covered"], row["gene3d_n_agree"], row["gene3d_agreement"] = n, k, v
            row["gene3d_lo"], row["gene3d_hi"] = lo, hi
        rows.append(row)
    meta = pd.DataFrame(rows)
    meta.attrs["gains_total"] = total_gain
    meta.attrs["called_total"] = called_total
    return meta


# ---------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    q = load_frame()
    q.drop(columns=["fs_file_gate"]).to_csv(OUT / "e8_per_query_classes.tsv", sep="\t", index=False)
    rep = reproduction(q)
    rep.to_csv(OUT / "e8_reproduction_check.tsv", sep="\t", index=False)
    print(rep.to_string(index=False))

    subs = subsets(q)
    cls_rows, a1, a2, a3, a4, comp, ex1, ex2 = [], [], [], [], [], [], [], []
    for name, sub in subs.items():
        cls_rows += class_table(name, sub)
        a1 += anatomy_contrasted_only(name, sub)
        a2 += anatomy_foldseek_only(name, sub)
        a3 += supplementary_g1_rank1(name, sub)
        a4 += gate_margins(name, sub)
        e1, e2 = extras(name, sub)
        ex1 += e1
        ex2 += e2
        comp += complementarity(name, sub)
    ct = pd.DataFrame(cls_rows)
    ct.to_csv(OUT / "e8_evidence_classes.tsv", sep="\t", index=False)
    pd.DataFrame(a1).to_csv(OUT / "e8_anatomy_contrasted_only_correct.tsv", sep="\t", index=False)
    pd.DataFrame(a2).to_csv(OUT / "e8_anatomy_foldseek_only_correct.tsv", sep="\t", index=False)
    pd.DataFrame(a3).to_csv(OUT / "e8_anatomy_no_deployed_hit_g1_rank1.tsv", sep="\t", index=False)
    pd.DataFrame(a4).to_csv(OUT / "e8_anatomy_gate_margins.tsv", sep="\t", index=False)
    pd.DataFrame(ex1).to_csv(OUT / "e8_precision_by_distance_band.tsv", sep="\t", index=False)
    pd.DataFrame(ex2).to_csv(OUT / "e8_wrong_calls_topology.tsv", sep="\t", index=False)
    pd.DataFrame(comp).to_csv(OUT / "e8_complementarity.tsv", sep="\t", index=False)

    ted = ted_reference()
    sbs = side_by_side(ct, ted)
    sbs.to_csv(OUT / "e8_side_by_side_ted.tsv", sep="\t", index=False)

    summary = {
        "seed": SEED, "bootstrap_draws": B, "n_queries": len(q), "n_test": int((q["split"] == "test").sum()),
        "n_val": int((q["split"] == "val").sum()),
        "class_counts_all": q["cls"].value_counts().to_dict(),
        "class_counts_test": q[q["split"] == "test"]["cls"].value_counts().to_dict(),
        "ted_gains_total": int(sbs.attrs["gains_total"]), "ted_contrasted_called_total": int(sbs.attrs["called_total"]),
        "reproduction_all_pass": bool(rep["pass"].all()),
        "foldseek_deployed_rank1_with_hit": int(q["fs_has"].sum()),
        "foldseek_max_evalue_reported": float(q["fs_e"].max()),
    }
    (OUT / "e8_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
