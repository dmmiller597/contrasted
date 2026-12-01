#!/usr/bin/env python3
"""E3 error budget: expected precision per assignment tier from independent estimates (PRESPEC E3). Local script.

Per tier: (i) precision on the S20 benchmark for the matching evidence class; (ii) ECOD concordance corrected for the decoy rate, p = (conc - fc) / (1 - fc), protein-bootstrap CI.
Range = [min, max] of the two point estimates, binding source named. The 4.8% F50 false-assignment rate is reported as a separate column (risk for divergent superfamilies), not folded in.
"""
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[3] / "outputs/analysis/functional_evidence"
rng = np.random.default_rng(20261112)
rows = pd.read_csv(R / "e1a/ecod_rows.tsv", sep="\t", dtype={"acc": str})
cells = pd.read_csv(R / "frame_cells.tsv", sep="\t")
bench = pd.read_csv(Path(__file__).resolve().parents[3] / "outputs/analysis/reference_evidence/calibration/operating_curves/g1_known_per_query.tsv", sep="\t")
rule = (bench.production_cnn_distance <= 0.25) & (bench.production_length_ratio >= 0.6)
fs = (bench.fs_evalue <= 0.01) & (bench.fs_exact_tm_min >= 0.5) & (bench.fs_exact_cov_min >= 0.6)
bench["cls"] = np.where(rule & fs & (bench.production_cnn_h == bench.fs_h), "agreed", np.where(rule & ~fs, "contrasted_only", "other"))
bench["ok"] = rule & (bench.production_cnn_h == bench.true_sf)


def bench_prec(cls, lo_d=0.0, hi_d=0.25):
    b = bench[(bench.cls == cls) & (bench.production_cnn_distance >= lo_d) & (bench.production_cnn_distance < hi_d + 1e-9)]
    p = b.ok.mean(); bs = [b.ok.sample(len(b), replace=True, random_state=int(rng.integers(1 << 30))).mean() for _ in range(1000)]
    return p, np.quantile(bs, 0.025), np.quantile(bs, 0.975), len(b)


def corrected(df, th="10"):
    """Weighted ECOD concordance, decoy rate and corrected precision; protein bootstrap on per-protein sufficient statistics."""
    d = df[df["eval"] == 1].copy()
    if len(d) < 50 or int(d["dec_eval"].sum()) < 50:
        return (np.nan,) * 6 + (len(d),)
    d["wc"] = d["weight"] * d[f"comp{th}"]; d["we"] = d["weight"]
    d["wd"] = d["weight"] * d[f"dec{th}"] * d["dec_eval"]; d["wde"] = d["weight"] * d["dec_eval"]
    g = d.groupby("acc")[["wc", "we", "wd", "wde"]].sum()
    a = g.to_numpy()
    def est(v):
        conc, fc = v[0] / v[1], v[2] / v[3]
        return conc, fc, (conc - fc) / (1 - fc)
    c0, f0, p0 = est(a.sum(0))
    idx = rng.integers(0, len(a), size=(1000, len(a)))
    bs = np.array([est(a[i].sum(0))[2] for i in idx])
    return c0, f0, p0, np.quantile(bs, 0.025), np.quantile(bs, 0.975), int(d["dec_eval"].sum()), len(d)


tiers = []
def add(name, df, bench_cls, d_band=None):
    pop = df["weight"].sum()
    bp = bench_prec(bench_cls, *d_band) if d_band else bench_prec(bench_cls)
    c, fc, p, lo, hi, ndec, nev = corrected(df)
    pts = {"benchmark": bp[0], "ECOD-corrected": p}
    pts = {k: v for k, v in pts.items() if v == v}
    lo_src = min(pts, key=pts.get)
    tiers.append({"tier": name, "frame_domains_weighted": pop, "benchmark_precision": bp[0], "bench_lo": bp[1], "bench_hi": bp[2], "bench_n": bp[3],
                  "ecod_concordance": c, "ecod_decoy_rate": fc, "ecod_corrected": p, "ecod_lo": lo, "ecod_hi": hi, "ecod_evaluable": nev,
                  "range_min": min(pts.values()), "range_max": max(pts.values()), "binding_source": lo_src, "f50_false_rate": 0.048})


rows["bandname"] = rows["band"].map({0: "d<0.10", 1: "0.10-0.15", 2: "0.15-0.20", 3: "0.20-0.25"})
add("A: agreed with Foldseek (all)", rows[rows.cls.isin(["ctrl_agreed", "gain_ag"])], "agreed")
for b, (lo, hi) in enumerate([(0, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 0.25)]):
    add(f"B{b + 1}: ContrasTED-only globular-like, {['d<0.10', '0.10-0.15', '0.15-0.20', '0.20-0.25'][b]}", rows[(rows.cls == "gain_co") & (rows.kind == "globular") & (rows.band == b)], "contrasted_only", (lo, hi))
add("C: ContrasTED-only, not globular-like", rows[(rows.cls == "gain_co") & (rows.kind == "other")], "contrasted_only")
add("D: ContrasTED-only, single-helix (1.20.5.*)", rows[(rows.cls == "gain_co") & (rows.kind == "single_helix")], "contrasted_only")
add("E: ContrasTED + Foldseek topology", rows[rows.cls == "gain_ct"], "contrasted_only")
out = pd.DataFrame(tiers)
out.to_csv(R / "error_budget.tsv", sep="\t", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(out[["tier", "benchmark_precision", "bench_n", "ecod_concordance", "ecod_decoy_rate", "ecod_corrected", "ecod_lo", "ecod_hi", "ecod_evaluable", "range_min", "range_max", "binding_source"]].round(3).to_string(index=False))
