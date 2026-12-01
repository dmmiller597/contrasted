"""E3: are small unclassified TED domains fragments of larger Gene3D-annotated domains?

Question: for sampled TED domains with no CATH evidence (HomCheck classes `none`, `foldclass_t`),
does a Gene3D profile-HMM match on the same protein cover the TED domain and extend well beyond it
(`inside_longer`), more often than for confidently classified domains (`agreed`) of the same length?
The claim rests on the difference from the classified control, not on the raw rate.

Stages (run in order, each writes TSVs into OUT):
  domains : reproduction check (evaluable n, per-class Gene3D coverage), per-domain metrics
  tables  : rate tables by class x length bin with protein-bootstrap CIs, differences vs `agreed`,
            sensitivity grid, host superfamilies, length-standardised differences, population weighting
  api     : (task 4) TED API SSE counts for a seeded subsample, neighbour analysis; cached responses
  sse     : tables by SSE class (< 6 vs >= 6) and adjacent-domain analysis from the cached API responses

uv run --frozen --no-sync python reproduce/validation/assignment_quality/small_domain_fragments.py domains
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[3]
WSB = ROOT / "outputs/analysis/reference_evidence/ted_precision"
STATES = ROOT / "outputs/analysis/sequence_structure/ted_expansion/sample_states.tsv"
OUT = ROOT / "outputs/analysis/assignment_quality/e3_small_domain_fragments"

N_BOOT = 2000
SEED = 0
CLASSES = [
    "none",
    "foldclass_t",
    "agreed",
    "foldseek_only",
    "contrasted_only",
    "contrasted_h_foldseek_t",
    "disagree",
    "t_seed",
]
FOCUS = ["none", "foldclass_t"]
CONTROLS = ["agreed", "foldseek_only"]
BIN_EDGES = [50, 80, 120]
BIN_LABELS = ["<50", "50-79", "80-119", ">=120"]
COV_GRID = [0.5, 0.8, 0.9]
RATIO_GRID = [1.25, 1.5, 2.0]
PRIMARY = (0.8, 1.5)
FINE_EDGES = list(range(20, 201, 10))  # <20, 20-29, ..., 190-199, >=200


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


# ------------------------------------------------------------------ intervals


def parse_chopping(chop: str) -> list[tuple[int, int]]:
    out = []
    for part in chop.split("_"):
        a, b = part.split("-")
        a, b = int(a), int(b)
        if b < a or a < 1:
            raise ValueError(chop)
        out.append((a, b))
    return out


def merge(iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
    m: list[list[int]] = []
    for a, b in sorted(iv):
        if m and a <= m[-1][1] + 1:
            m[-1][1] = max(m[-1][1], b)
        else:
            m.append([a, b])
    return [(a, b) for a, b in m]


def nres_of(iv) -> int:
    return sum(b - a + 1 for a, b in merge(iv))


def overlap(left, right) -> int:
    """Residues shared by two sorted, merged interval lists."""
    i = j = tot = 0
    while i < len(left) and j < len(right):
        lo = max(left[i][0], right[j][0])
        hi = min(left[i][1], right[j][1])
        if hi >= lo:
            tot += hi - lo + 1
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return tot


# ------------------------------------------------------------------ stage 1


def load_g3d() -> dict[str, list[tuple[str, int, int]]]:
    """accession -> unique (superfamily, start, end) rows; only numeric G3DSA:x.x.x.x signatures."""
    g = pd.read_csv(WSB / "data/gene3d_rows.tsv", sep="\t", dtype=str)
    g = g[g["signature"].str.startswith("G3DSA:")].copy()
    g["sf"] = g["signature"].str[len("G3DSA:") :]
    ok = g["sf"].map(lambda s: len(s.split(".")) == 4 and all(p.isdigit() for p in s.split(".")))
    g = g[ok]
    g["start"] = g["start"].astype(int)
    g["end"] = g["end"].astype(int)
    n_all = len(g)
    g = g.drop_duplicates(["accession", "sf", "start", "end"])
    log(f"gene3d rows {n_all}, unique (acc,sf,start,end) {len(g)}")
    out: dict[str, list] = {}
    for acc, sf, a, b in zip(g["accession"], g["sf"], g["start"], g["end"], strict=True):
        out.setdefault(acc, []).append((sf, a, b))
    return out


def stage_domains() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    smp = pd.read_csv(WSB / "data/sample.tsv", sep="\t", usecols=["domain", "accession", "class"], dtype=str)
    info = pd.read_csv(WSB / "data/ted_info.tsv", sep="\t", dtype=str).set_index("domain")
    idmap = set(pd.read_csv(WSB / "data/idmap.tsv", sep="\t", dtype=str)["accession"])
    states = pd.read_csv(STATES, sep="\t", dtype=str).set_index("domain")["v11_state"]
    g3d = load_g3d()

    df = smp.copy()
    for c in ["chopping", "nres", "nseg", "plddt", "ted_v1_label"]:
        df[c] = df["domain"].map(info[c])
    df["v11_state"] = df["domain"].map(states)
    df["is_f1"] = df["domain"].str.contains("-F1-", regex=False)
    df["in_uniprot"] = df["accession"].isin(idmap)
    segs, ok = [], []
    for chop in df["chopping"].fillna(""):
        try:
            segs.append(merge(parse_chopping(chop)))
            ok.append(True)
        except ValueError:
            segs.append([])
            ok.append(False)
    df["parse_ok"] = ok
    df["nres"] = pd.to_numeric(df["nres"])
    df["nseg"] = pd.to_numeric(df["nseg"])
    df["evaluable"] = df["is_f1"] & df["parse_ok"] & df["in_uniprot"]
    df["nres_check"] = [nres_of(s) == n for s, n in zip(segs, df["nres"], strict=True)]
    df["span"] = [(s[-1][1] - s[0][0] + 1) if s else 0 for s in segs]

    grid = [(c, r) for c in COV_GRID for r in RATIO_GRID]
    rec: dict[str, list] = {k: [] for k in [
        "n_rows_protein", "n_rows_overlap", "union_cov", "sig_primary_pass", "best_cov", "best_len",
        "best_ratio", "best_sf", "best_start", "best_end", "host_sf", "host_start", "host_end",
        "host_len", "host_frac_occupied",
    ]}
    for c, r in grid:
        rec[f"il_c{int(c*100)}_r{r}"] = []
        rec[f"ils_c{int(c*100)}_r{r}"] = []  # span-based length ratio (match / TED span)
    n_multi_sig_overlap = 0
    for (dom, acc, ev, L, span), s in zip(
        df[["domain", "accession", "evaluable", "nres", "span"]].itertuples(index=False, name=None),
        segs,
        strict=True,
    ):
        rows = g3d.get(acc, []) if ev else []
        if not ev:
            for k in rec:
                rec[k].append(np.nan if not k.startswith(("il_", "ils_")) else 0)
            continue
        rec["n_rows_protein"].append(len(rows))
        per = []  # (inter, mlen, sf, a, b)
        for sf, a, b in rows:
            inter = overlap(s, [(a, b)])
            if inter > 0:
                per.append((inter, b - a + 1, sf, a, b))
        rec["n_rows_overlap"].append(len(per))
        # union of all Gene3D intervals (any signature) over the TED residues
        if per:
            u = merge([(a, b) for _, _, _, a, b in per])
            rec["union_cov"].append(overlap(s, u) / L)
        else:
            rec["union_cov"].append(0.0)
        # PRESPEC primary rule: per signature, union of its rows covers >= 50% of the TED residues
        by_sf: dict[str, list] = {}
        for sf, a, b in rows:
            by_sf.setdefault(sf, []).append((a, b))
        rec["sig_primary_pass"].append(
            any(overlap(s, merge(v)) >= 0.5 * L for v in by_sf.values()) if by_sf else False
        )
        if len({p[2] for p in per}) > 1:
            n_multi_sig_overlap += 1
        if per:
            # best-covering match: max shared residues, ties -> shortest match, then code
            best = sorted(per, key=lambda p: (-p[0], p[1], p[2], p[3]))[0]
            rec["best_cov"].append(best[0] / L)
            rec["best_len"].append(best[1])
            rec["best_ratio"].append(best[1] / L)
            rec["best_sf"].append(best[2])
            rec["best_start"].append(best[3])
            rec["best_end"].append(best[4])
        else:
            rec["best_cov"].append(0.0)
            for k in ["best_len", "best_ratio", "best_start", "best_end"]:
                rec[k].append(np.nan)
            rec["best_sf"].append("")
        # inside_longer flags and the host of the primary definition
        host = None
        for c, r in grid:
            q = [p for p in per if p[0] / L >= c and p[1] / L >= r]
            rec[f"il_c{int(c*100)}_r{r}"].append(int(bool(q)))
            qs = [p for p in per if p[0] / L >= c and p[1] / span >= r]
            rec[f"ils_c{int(c*100)}_r{r}"].append(int(bool(qs)))
            if (c, r) == PRIMARY and q:
                host = sorted(q, key=lambda p: (-p[0], p[1], p[2], p[3]))[0]
        if host:
            rec["host_sf"].append(host[2])
            rec["host_start"].append(host[3])
            rec["host_end"].append(host[4])
            rec["host_len"].append(host[1])
            rec["host_frac_occupied"].append(host[0] / host[1])
        else:
            rec["host_sf"].append("")
            for k in ["host_start", "host_end", "host_len", "host_frac_occupied"]:
                rec[k].append(np.nan)
    for k, v in rec.items():
        df[k] = v
    df["bin"] = pd.cut(df["nres"], [0, *BIN_EDGES, 10**9], right=False, labels=BIN_LABELS).astype(str)
    df["covered"] = df["union_cov"] >= 0.5
    df.loc[~df["evaluable"], "covered"] = False
    df["covered"] = df["covered"].astype(int)
    df["sig_primary_pass"] = df["sig_primary_pass"].fillna(False).astype(bool)
    cols = [c for c in df.columns if c not in ("is_f1",)]
    df[cols].to_csv(OUT / "domain_metrics.tsv.gz", sep="\t", index=False)
    log(f"wrote domain_metrics.tsv.gz ({len(df)} rows); multi-signature overlap domains {n_multi_sig_overlap}")

    # ---------------- reproduction check
    ev = df[df["evaluable"]]
    ref_cov = pd.read_csv(WSB / "tables/coverage.tsv", sep="\t")
    ref_cov = ref_cov[(ref_cov["rule"] == "primary") & (ref_cov["stratum"] == "all")].set_index("class")
    ref_dom = pd.read_csv(WSB / "tables/domains_annotated.tsv.gz", sep="\t", dtype=str).set_index("domain")
    rows = []
    for c in CLASSES:
        e = ev[ev["class"] == c]
        n_cov_sig = int(e["sig_primary_pass"].sum())
        n_cov_union = int(e["covered"].sum())
        rows.append(
            {
                "class": c,
                "n_sample": int((df["class"] == c).sum()),
                "n_evaluable": len(e),
                "ref_n_evaluable": int(ref_cov.loc[c, "n_evaluable"]),
                "n_covered_per_signature_rule": n_cov_sig,
                "ref_n_covered": int(ref_cov.loc[c, "n_covered"]),
                "coverage_per_signature_rule": n_cov_sig / len(e),
                "ref_coverage": float(ref_cov.loc[c, "coverage"]),
                "n_covered_union_rule": n_cov_union,
                "coverage_union_rule": n_cov_union / len(e),
            }
        )
    rep = pd.DataFrame(rows)
    # domain-level agreement with the archived per-domain call
    ref_call = ref_dom["g3d_primary"].fillna("") != ""
    mine = df.set_index("domain")["sig_primary_pass"]
    ref_ev = ref_dom["evaluable"] == "True"
    mism = int((mine[ref_ev.index[ref_ev]].values != ref_call[ref_ev.index[ref_ev]].values).sum())
    meta = {
        "n_evaluable_total": int(df["evaluable"].sum()),
        "ref_n_evaluable_total": 103060,
        "ref_evaluable_total_from_domains_annotated": int(ref_ev.sum()),
        "n_domains_with_mismatching_coverage_call_vs_archived": mism,
        "n_nres_mismatch_chopping": int((~df["nres_check"]).sum()),
        "n_not_f1": int((~df["is_f1"]).sum()),
        "n_parse_fail": int((~df["parse_ok"]).sum()),
        "n_in_uniprot": int(df["in_uniprot"].sum()),
        "n_evaluable_domains_whose_protein_has_overlapping_g3d_rows": int((ev["n_rows_overlap"] > 0).sum()),
        "n_evaluable_with_overlapping_rows_of_more_than_one_signature": n_multi_sig_overlap,
    }
    cov_ok = bool(
        (rep["n_evaluable"] == rep["ref_n_evaluable"]).all()
        and (rep["n_covered_per_signature_rule"] == rep["ref_n_covered"]).all()
    )
    meta["pass_evaluable_total"] = meta["n_evaluable_total"] == 103060
    meta["pass_per_class_evaluable_and_covered_counts"] = cov_ok
    rep.to_csv(OUT / "reproduction_coverage.tsv", sep="\t", index=False, float_format="%.6f")
    (OUT / "reproduction_check.json").write_text(json.dumps(meta, indent=2))
    log(json.dumps(meta, indent=2))
    print(rep.to_string())


# ------------------------------------------------------------------ bootstrap machinery


class Boot:
    """Protein (accession) bootstrap over a set of domains with additive per-domain metrics."""

    def __init__(self, d: pd.DataFrame, value_cols: list[str], cell_cols: list[tuple[str, str]]):
        """cell_cols: (class, bin) pairs (bin may be 'all'); cells = rows of the output."""
        self.d = d.reset_index(drop=True)
        self.value_cols = value_cols
        self.cells = cell_cols
        accs, self.acc_idx = np.unique(self.d["accession"].values, return_inverse=True)
        self.n_acc = len(accs)
        self.V = self.d[value_cols].to_numpy(dtype=float)
        rows, cols = [], []
        for ci, (cls, b) in enumerate(cell_cols):
            m = (self.d["class"].values == cls)
            if b == "<80":
                m &= np.isin(self.d["bin"].values, ["<50", "50-79"])
            elif b != "all":
                m &= self.d["bin"].values == b
            idx = np.flatnonzero(m)
            rows.append(np.full(len(idx), ci))
            cols.append(idx)
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        self.M = sparse.csr_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(len(cell_cols), len(self.d))
        )

    def sums(self, w_acc: np.ndarray | None = None) -> np.ndarray:
        if w_acc is None:
            return self.M @ self.V
        return self.M @ (self.V * w_acc[self.acc_idx][:, None])

    def draws(self, n_boot=N_BOOT, seed=SEED):
        rng = np.random.default_rng(seed)
        for _ in range(n_boot):
            idx = rng.integers(0, self.n_acc, self.n_acc)
            yield self.sums(np.bincount(idx, minlength=self.n_acc).astype(float))


def ci(x: np.ndarray) -> tuple[float, float]:
    x = x[~np.isnan(x)]
    if len(x) < 100:
        return (np.nan, np.nan)
    return tuple(np.quantile(x, [0.025, 0.975]))


def rate_tables(
    d: pd.DataFrame, tag: str, classes: list[str], metrics: list[tuple[str, str, str]],
    bins: list[str] | None = None, ref: str = "agreed",
):
    """metrics: (name, numerator column, denominator column) -> rates with CIs per cell.

    Also differences vs `agreed` in the same bin for each non-agreed class. Returns (rates, diffs).
    """
    bins = bins or (BIN_LABELS + ["<80", "all"])
    cells = [(c, b) for c in classes for b in bins]
    cols = sorted({x for _, n, dn in metrics for x in (n, dn)})
    bt = Boot(d, cols, cells)
    ci_idx = {c: i for i, c in enumerate(cols)}
    cell_idx = {c: i for i, c in enumerate(cells)}
    point = bt.sums()
    n_cells = len(cells)

    def rate(S, num, den):
        with np.errstate(divide="ignore", invalid="ignore"):
            return S[:, ci_idx[num]] / S[:, ci_idx[den]]

    draws = {m[0]: np.empty((N_BOOT, n_cells)) for m in metrics}
    for k, S in enumerate(bt.draws()):
        for name, num, den in metrics:
            draws[name][k] = rate(S, num, den)
    rows = []
    for ci_, cell in enumerate(cells):
        for name, num, den in metrics:
            p = rate(point, num, den)[ci_]
            lo, hi = ci(draws[name][:, ci_])
            rows.append(
                {
                    "set": tag, "class": cell[0], "bin": cell[1], "metric": name,
                    "numerator": point[ci_, ci_idx[num]], "denominator": point[ci_, ci_idx[den]],
                    "rate": p, "ci_lo": lo, "ci_hi": hi,
                }
            )
    rates = pd.DataFrame(rows)
    drows = []
    for c in classes:
        if c == ref:
            continue
        for b in bins:
            a, o = cell_idx[(c, b)], cell_idx[(ref, b)]
            for name, num, den in metrics:
                r = rate(point, num, den)
                dd = draws[name][:, a] - draws[name][:, o]
                lo, hi = ci(dd)
                drows.append(
                    {
                        "set": tag, "class": c, "bin": b, "metric": name,
                        "n_class": point[a, ci_idx[den]], "n_agreed": point[o, ci_idx[den]],
                        "rate_class": r[a], "rate_agreed": r[o], "diff": r[a] - r[o], "reference": ref,
                        "ci_lo": lo, "ci_hi": hi,
                    }
                )
    return rates, pd.DataFrame(drows)


# ------------------------------------------------------------------ stage 2


def flag_names(prefix="il"):
    return [(f"{prefix}_c{int(c*100)}_r{r}", c, r) for c in COV_GRID for r in RATIO_GRID]


def load_domains() -> pd.DataFrame:
    d = pd.read_csv(OUT / "domain_metrics.tsv.gz", sep="\t", low_memory=False)
    d["bin"] = d["bin"].astype(str)
    return d


def prep(d: pd.DataFrame) -> pd.DataFrame:
    e = d[d["evaluable"]].copy()
    e["n"] = 1
    e["il_primary"] = e["il_c80_r1.5"]
    e["ils_primary"] = e["ils_c80_r1.5"]
    e["covered_il"] = e["il_primary"] * e["covered"]  # il implies covered; kept for clarity
    e["small"] = e["bin"].isin(["<50", "50-79"]).astype(int)
    return e


PSEUDO = {
    # TED v1.1 label state of `none` domains (HomCheck `none` = no ContrasTED/Foldseek evidence at HomCheck gates)
    "none_v11_H": lambda x: (x["class"] == "none") & (x["v11_state"] == "H_fs"),
    "none_v11_T": lambda x: (x["class"] == "none") & (x["v11_state"] == "T_fs"),
    "none_v11_unlabelled": lambda x: (x["class"] == "none") & (x["v11_state"] == "none"),
    "none_not_v11_H": lambda x: (x["class"] == "none") & (x["v11_state"] != "H_fs"),
}


def add_pseudo(e: pd.DataFrame) -> pd.DataFrame:
    parts = [e]
    for name, f in PSEUDO.items():
        x = e[f(e)].copy()
        x["class"] = name
        parts.append(x)
    return pd.concat(parts, ignore_index=True)


def partition_counts(e: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in CLASSES + list(PSEUDO):
        for b in BIN_LABELS + ["<80", "all"]:
            s = e[e["class"] == c]
            if b == "<80":
                s = s[s["bin"].isin(["<50", "50-79"])]
            elif b != "all":
                s = s[s["bin"] == b]
            if len(s) == 0:
                continue
            n_il = int(s["il_primary"].sum())
            n_cov = int(s["covered"].sum())
            rows.append(
                {"class": c, "bin": b, "n_evaluable": len(s), "n_not_covered": len(s) - n_cov,
                 "n_covered_not_inside_longer": n_cov - n_il, "n_inside_longer": n_il,
                 "pct_not_covered": 100 * (len(s) - n_cov) / len(s),
                 "pct_covered_not_inside_longer": 100 * (n_cov - n_il) / len(s),
                 "pct_inside_longer": 100 * n_il / len(s), "median_nres": s["nres"].median()}
            )
    return pd.DataFrame(rows)


def stage_tables() -> None:
    d = load_domains()
    e = prep(d)
    # --- primary tables (all evaluable domains, continuous + discontinuous)
    metrics = [("covered", "covered", "n"), ("inside_longer", "il_primary", "n"), ("inside_longer_given_covered", "il_primary", "covered")]
    rates, diffs = rate_tables(e, "all", CLASSES, metrics)
    # --- sensitivity grid (all classes of interest, 'all' + bins)
    gm = [(f"il_c{int(c*100)}_r{r}", f"il_c{int(c*100)}_r{r}", "n") for c in COV_GRID for r in RATIO_GRID]
    srates, sdiffs = rate_tables(e, "grid", FOCUS + CONTROLS + ["contrasted_only"], gm)
    # --- continuous domains only
    ec = e[e["nseg"] == 1].copy()
    crates, cdiffs = rate_tables(ec, "continuous_only", FOCUS + CONTROLS + ["contrasted_only"], metrics)
    # --- discontinuous only: nres-based and span-based ratio
    ed = e[e["nseg"] > 1].copy()
    dm = metrics + [("inside_longer_span_based", "ils_primary", "n")]
    drates, ddiffs = rate_tables(ed, "discontinuous_only", FOCUS + CONTROLS + ["contrasted_only"], dm)
    # --- split of `none` by TED v1.1 label state (post hoc: HomCheck `none` is not the same as TED-unlabelled)
    ep = add_pseudo(e)
    vrates, vdiffs = rate_tables(
        ep, "v11_split", ["foldclass_t", "none", *PSEUDO, "agreed"], metrics
    )
    pd.concat([rates, srates, crates, drates, vrates]).to_csv(OUT / "rates_by_class_bin.tsv", sep="\t", index=False, float_format="%.6g")
    pd.concat([diffs, sdiffs, cdiffs, ddiffs, vdiffs]).to_csv(OUT / "differences_vs_agreed.tsv", sep="\t", index=False, float_format="%.6g")
    partition_counts(ep).to_csv(OUT / "partition_counts.tsv", sep="\t", index=False, float_format="%.4g")
    log("wrote rates and differences")

    # --- hosts (task 3)
    host_tables(e)
    # --- length-standardised differences
    standardised(e)
    # --- population weighting (task 5)
    population(d, e)
    # --- extra descriptive: length-ratio distribution of best-covering match
    ratio_dist(e)


def ratio_dist(e: pd.DataFrame) -> None:
    rows = []
    for c in FOCUS + CONTROLS + ["contrasted_only"]:
        for b in BIN_LABELS + ["all"]:
            s = e[(e["class"] == c) & ((e["bin"] == b) | (b == "all"))]
            s = s[s["best_cov"] >= 0.5]
            if len(s) == 0:
                continue
            q = s["best_ratio"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
            rows.append(
                {"class": c, "bin": b, "n_with_match_covering_ge50": len(s),
                 **{f"best_ratio_q{int(k*100)}": v for k, v in q.items()}}
            )
    pd.DataFrame(rows).to_csv(OUT / "best_match_length_ratio_quantiles.tsv", sep="\t", index=False, float_format="%.4g")


def host_tables(e: pd.DataFrame) -> None:
    small = e[e["bin"].isin(["<50", "50-79"])]
    il = e["il_primary"] == 1
    rows_top, rows_frac = [], []
    for scope_name, scope in [
        ("small<80_all", small),
        ("small<80_continuous", small[small["nseg"] == 1]),
        ("small<80_discontinuous", small[small["nseg"] > 1]),
        ("all_lengths_all", e),
    ]:
        for cls in FOCUS + ["focus_pooled", "agreed"]:
            s = scope[scope["class"].isin(FOCUS)] if cls == "focus_pooled" else scope[scope["class"] == cls]
            h = s[s["il_primary"] == 1]
            rows_frac.append(
                {
                    "scope": scope_name, "class": cls, "n_evaluable": len(s), "n_inside_longer": len(h),
                    "host_frac_occupied_median": h["host_frac_occupied"].median(),
                    "host_frac_occupied_q25": h["host_frac_occupied"].quantile(0.25),
                    "host_frac_occupied_q75": h["host_frac_occupied"].quantile(0.75),
                    "host_len_median": h["host_len"].median(),
                    "ted_nres_median": h["nres"].median(),
                }
            )
            if scope_name == "all_lengths_all" and cls != "agreed":
                pass
            vc = h["host_sf"].value_counts()
            for i, (sf, n) in enumerate(vc.head(15).items(), 1):
                rows_top.append({"scope": scope_name, "class": cls, "rank": i, "host_superfamily": sf,
                                 "n": int(n), "share_of_inside_longer": n / len(h),
                                 "median_frac_occupied": h.loc[h["host_sf"] == sf, "host_frac_occupied"].median()})
    pd.DataFrame(rows_top).to_csv(OUT / "host_superfamilies_top15.tsv", sep="\t", index=False, float_format="%.4g")
    pd.DataFrame(rows_frac).to_csv(OUT / "host_fraction_occupied.tsv", sep="\t", index=False, float_format="%.4g")
    log("wrote host tables")


def standardised(e: pd.DataFrame) -> None:
    """Direct standardisation to each target class's own length distribution in 10-residue strata."""
    e = e.copy()
    e["fine"] = pd.cut(e["nres"], [0, *FINE_EDGES, 10**9], right=False, labels=False).astype(int)
    nf = len(FINE_EDGES) + 1
    results = []
    for target in FOCUS + ["foldseek_only", "contrasted_only"]:
        for maxlen, tag in [(10**9, "all_lengths"), (80, "nres<80")]:
            for metric in ["covered", "il_primary"]:
                sub = e[e["class"].isin([target, "agreed"]) & (e["nres"] < maxlen)]
                accs, ai = np.unique(sub["accession"].values, return_inverse=True)
                cls = (sub["class"].values == target).astype(int)  # 1 = target, 0 = agreed
                key = sub["fine"].values * 2 + cls
                y = sub[metric].values.astype(float)
                nacc = len(accs)

                def stat(w):
                    ww = w[ai]
                    n = np.bincount(key, weights=ww, minlength=nf * 2).reshape(nf, 2)
                    s = np.bincount(key, weights=ww * y, minlength=nf * 2).reshape(nf, 2)
                    p_t = n[:, 1] / n[:, 1].sum()
                    ok = (n[:, 0] > 0) & (n[:, 1] > 0)
                    wsum = p_t[ok].sum()
                    r_t = s[ok, 1] / n[ok, 1]
                    r_a = s[ok, 0] / n[ok, 0]
                    return (
                        (p_t[ok] * r_t).sum() / wsum,
                        (p_t[ok] * r_a).sum() / wsum,
                        wsum,
                    )

                pt, pa, wsum = stat(np.ones(nacc))
                rng = np.random.default_rng(SEED)
                dd = np.empty(N_BOOT)
                dt = np.empty(N_BOOT)
                da = np.empty(N_BOOT)
                for k in range(N_BOOT):
                    idx = rng.integers(0, nacc, nacc)
                    a, b_, _ = stat(np.bincount(idx, minlength=nacc).astype(float))
                    dt[k], da[k], dd[k] = a, b_, a - b_
                results.append(
                    {
                        "target_class": target, "length_scope": tag, "metric": metric,
                        "n_target": int((cls == 1).sum()), "n_agreed": int((cls == 0).sum()),
                        "target_weight_with_agreed_support": wsum,
                        "rate_target": pt, "rate_agreed_reweighted": pa, "diff": pt - pa,
                        "diff_ci_lo": np.quantile(dd, 0.025), "diff_ci_hi": np.quantile(dd, 0.975),
                    }
                )
    pd.DataFrame(results).to_csv(OUT / "length_standardised_differences.tsv", sep="\t", index=False, float_format="%.6g")
    log("wrote length-standardised differences")


def population(d: pd.DataFrame, e: pd.DataFrame) -> None:
    """Population-weighted estimates for the unclassified classes (task 5).

    Definition A (as specified): HomCheck classes none + foldclass_t (116,894,232 domains).
    Definition B (post hoc): additionally drop `none` domains that TED v1.1 labelled at H (Foldseek),
    i.e. domains with no CATH superfamily in TED itself; the `none` population is scaled by the
    sampled share (sample of 30,000, all sampled domains, evaluable or not).
    """
    inv = json.loads((WSB / "data/inventory.json").read_text())
    n_none, n_fc = inv["neither"]["none_rows"], inv["neither"]["foldclass_t_rows"]
    sam = d[["class", "v11_state", "bin", "evaluable"]]
    share_notH = float(((sam["class"] == "none") & (sam["v11_state"] != "H_fs")).sum() / (sam["class"] == "none").sum())
    defs = {
        "A_none+foldclass_t": ({"none": n_none, "foldclass_t": n_fc}, {"none": "none", "foldclass_t": "foldclass_t"}),
        "B_ted_unlabelled_at_H": (
            {"none_not_v11_H": n_none * share_notH, "foldclass_t": n_fc},
            {"none_not_v11_H": "none_not_v11_H", "foldclass_t": "foldclass_t"},
        ),
    }
    ep = add_pseudo(e)
    # sample masks over all sampled domains (evaluable or not), to get length-bin shares per class
    def sample_mask(cls):
        if cls in PSEUDO:
            return PSEUDO[cls](d)
        return d["class"] == cls

    bins = BIN_LABELS + ["<80", "all"]
    out_rows, meta = [], {}
    for dname, (popn, _) in defs.items():
        classes = list(popn) + ["agreed"]
        tot = sum(popn.values())
        w = {c: popn[c] / tot for c in popn}
        cells = [(c, b) for c in classes for b in bins]
        bt = Boot(ep, ["n", "covered", "il_primary"], cells)
        cell_idx = {c: i for i, c in enumerate(cells)}
        share, evfrac = {}, {}
        for c in popn:
            m = sample_mask(c)
            sub = d[m]
            share[c] = {b: float((sub["bin"] == b).mean()) for b in BIN_LABELS}
            share[c]["<80"] = share[c]["<50"] + share[c]["50-79"]
            evfrac[c] = float(sub["evaluable"].mean())
        meta[dname] = {"population": popn, "total": tot, "weights": w, "length_bin_shares_all_sampled_domains": share,
                       "evaluable_fraction": evfrac, "n_sampled": {c: int(sample_mask(c).sum()) for c in popn}}

        def est(S):
            rate = {"covered": S[:, 1] / S[:, 0], "inside_longer": S[:, 2] / S[:, 0]}
            o = {}
            for name, rr in rate.items():
                for b in bins:
                    if b == "all":
                        num = sum(w[c] * rr[cell_idx[(c, "all")]] for c in popn)
                        ctrl_b = None
                    else:
                        shb = sum(w[c] * share[c][b] for c in popn)
                        num = sum(w[c] * share[c][b] * rr[cell_idx[(c, b)]] for c in popn) / shb
                    o[f"{name}|{b}|pop_rate"] = num
                    if b != "all":
                        o[f"{name}|{b}|agreed_rate"] = rr[cell_idx[("agreed", b)]]
                        o[f"{name}|{b}|excess_over_agreed"] = num - rr[cell_idx[("agreed", b)]]
                    else:
                        # excess over agreed, standardised to the unclassified length-bin mix (4 bins)
                        ex = sum(
                            w[c] * share[c][bb] * (rr[cell_idx[(c, bb)]] - rr[cell_idx[("agreed", bb)]])
                            for c in popn for bb in BIN_LABELS
                        )
                        o[f"{name}|all|excess_over_agreed"] = ex
            return o

        pt = est(bt.sums())
        dr = {k: [] for k in pt}
        for S in bt.draws():
            oo = est(S)
            for k in pt:
                dr[k].append(oo[k])
        for k, v in pt.items():
            metric, b, qty = k.split("|")
            lo, hi = ci(np.array(dr[k]))
            out_rows.append({"definition": dname, "metric": metric, "bin": b, "quantity": qty, "estimate": v, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(out_rows).to_csv(OUT / "population_estimates.tsv", sep="\t", index=False, float_format="%.6g")
    meta["share_none_not_v11_H"] = share_notH
    meta["training_upper_bound_neither"] = inv["neither"]["training_upper"]
    meta["note"] = "class totals are HomCheck universe counts (inventory.json) and include training domains (upper bound given)"
    (OUT / "population_inputs.json").write_text(json.dumps(meta, indent=2))
    log("wrote population estimates")


# ------------------------------------------------------------------ stage 3 (task 4): TED API

API = "https://ted.cathdb.info/api/v1/uniprot/summary/{acc}"
API_N = {"none": 3000, "foldclass_t": 3000, "agreed": 1500}
API_SLEEP = 0.2
API_MAX_CONSEC_ERRORS = 5
API_DIR = OUT / "api_cache"


def stage_api() -> None:
    import requests

    API_DIR.mkdir(parents=True, exist_ok=True)
    d = load_domains()
    e = d[d["evaluable"]]
    rng = np.random.default_rng(SEED)
    picks = []
    for c, n in API_N.items():
        ids = np.sort(e.loc[e["class"] == c, "domain"].values)
        picks.append(pd.DataFrame({"domain": rng.choice(ids, size=n, replace=False)}))
    pk = pd.concat(picks).merge(e[["domain", "accession", "class", "chopping", "nres", "nseg"]], on="domain")
    pk.to_csv(OUT / "api_sample.tsv", sep="\t", index=False)
    accs = pk["accession"].drop_duplicates().to_numpy()
    accs = accs[rng.permutation(len(accs))]  # random call order: a partial run is still a random subset
    log(f"API sample {len(pk)} domains, {len(accs)} proteins")
    sess = requests.Session()
    sess.headers["User-Agent"] = "contrasted-e3-small-domain-fragments (read-only research; contact: dmmiller597)"
    consec = n_done = n_cached = 0
    log_rows = []
    for i, acc in enumerate(accs):
        f = API_DIR / f"{acc}.json"
        if f.exists():
            n_cached += 1
            continue
        t0 = time.time()
        try:
            r = sess.get(API.format(acc=acc), timeout=30)
            status = r.status_code
        except requests.RequestException as ex:
            status, r = -1, None
            log(f"{acc}: {type(ex).__name__}")
        if status == 200:
            f.write_text(r.text)
            consec = 0
            n_done += 1
        elif status == 404:
            f.write_text(json.dumps({"data": [], "count": 0, "http_404": True}))  # record "not found"
            consec = 0
            n_done += 1
        else:
            consec += 1
            log(f"{acc}: HTTP {status}; consecutive errors {consec}")
            if status == 429 and r is not None:
                time.sleep(float(r.headers.get("Retry-After", 30)))
            if consec >= API_MAX_CONSEC_ERRORS:
                log("stopping: repeated errors")
                break
            time.sleep(5 * consec)
        log_rows.append((acc, status, round(time.time() - t0, 3)))
        if (i + 1) % 500 == 0:
            log(f"{i + 1}/{len(accs)} proteins, new {n_done}, cached {n_cached}")
        time.sleep(API_SLEEP)
    pd.DataFrame(log_rows, columns=["accession", "http_status", "seconds"]).to_csv(
        OUT / "api_call_log.tsv", sep="\t", index=False
    )
    log(f"done: new {n_done}, cached {n_cached}")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "domains"
    {"domains": stage_domains, "tables": stage_tables, "api": stage_api}[stage]()
