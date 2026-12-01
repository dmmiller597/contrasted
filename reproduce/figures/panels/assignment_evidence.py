"""Assignment evidence for the ContrasTED manuscript figures."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib.image as mpimg  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

from reproduce.figures.panels import figure_style as S  # noqa: E402
from reproduce.figures.panels import sequence_identity as D  # noqa: E402
from reproduce.figures.panels import foldseek_comparison as N4  # noqa: E402

STEM = "assignment_evidence"
HEIGHT = 174.5
FUNCTIONAL_EVIDENCE = ROOT / "outputs/analysis/functional_evidence"
E8 = ROOT / "outputs/analysis/assignment_quality/benchmark_evidence"
MID = ROOT / "outputs/analysis/sequence_structure/midnight_zone"

NAVY, SKY, RED, INK = S.NAVY, S.SKY, S.RED, S.INK
GREY, GREY_L, MUTED = S.GREY, S.GREY_LIGHT, S.MUTED
BOLD = {"fontweight": "bold"}


def tint(hex_: str, f: float) -> str:
    r, g, b = (int(hex_[i : i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(c + (255 - c) * f) for c in (r, g, b))


def T(ax, x, y, s, **kw):
    kw.setdefault("fontsize", S.FS_TICK)
    kw.setdefault("color", INK)
    kw.setdefault("ha", "left")
    kw.setdefault("va", "center")
    return ax.text(x, y, s, **kw)


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


# ---------------------------------------------------------------------------------------------------- a


def lens_area(r1: float, r2: float, d: float) -> float:
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return np.pi * min(r1, r2) ** 2
    a1 = np.arccos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1))
    a2 = np.arccos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
    return r1 * r1 * a1 + r2 * r2 * a2 - 0.5 * np.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))


def panel_a(cv, x0: float, y0: float) -> list[dict]:
    """Assignments of each method as circle areas (share of 1,491 queries); overlap = both assign."""
    cls = pd.read_csv(E8 / "e8_evidence_classes.tsv", sep="\t")
    comp = pd.read_csv(E8 / "e8_complementarity.tsv", sep="\t")
    comp = comp[comp["subset"] == "all"].set_index("quantity")
    n = 1491
    get = lambda g, q: float(cls[(cls["subset"] == "all") & (cls["group"] == g) & (cls["quantity"] == q)]["value"].iloc[0])  # noqa: E731
    agreed, co, fs = get("agreed", "share_of_queries"), get("contrasted_only_all", "share_of_queries"), get("foldseek_only", "share_of_queries")
    p_ag, p_co, p_fs = get("agreed", "precision_contrasted_label"), get("contrasted_only_all", "precision_contrasted_label"), get("foldseek_only", "precision_foldseek_label")
    disagree = 6 / n
    both_assigned = agreed + disagree
    a_assigned, b_assigned = both_assigned + co, both_assigned + fs
    k = 15.0 / np.sqrt(a_assigned / np.pi)  # mm per sqrt(unit area): circle A radius 15 mm
    ra, rb = k * np.sqrt(a_assigned / np.pi), k * np.sqrt(b_assigned / np.pi)
    target = both_assigned * k * k
    d = brentq(lambda dd: lens_area(ra, rb, dd) - target, abs(ra - rb) + 1e-6, ra + rb - 1e-6)
    cya = y0 + 17.0
    cxa = x0 + 44.0 - (ra + d + rb) / 2 + ra
    cxb = cxa + d
    cv.add_patch(Circle((cxa, cya), ra, facecolor=to_rgba(NAVY, 0.30), edgecolor=NAVY, lw=0.8, zorder=2))
    cv.add_patch(Circle((cxb, cya), rb, facecolor=to_rgba(SKY, 0.30), edgecolor=SKY, lw=0.8, zorder=2))
    T(cv, cxa - 1.5, y0 - 1.0, "ContrasTED", ha="right", color=NAVY, **BOLD)
    T(cv, cxb + 1.5, y0 - 1.0, "Foldseek", ha="left", color=S.SKY_EDGE, **BOLD)
    # left and right regions: horizontal leaders to labels beside the circles; the overlap is labelled below
    left_edge, right_edge = cxa - ra, cxb + rb
    lx_l, lx_r = left_edge - 4.0, right_edge + 4.0
    for ax_, lx, ha, share, prec in ((left_edge + 1.4, lx_l, "right", co, p_co), (right_edge - 1.4, lx_r, "left", fs, p_fs)):
        cv.plot([ax_, lx + (1.0 if ha == "right" else -1.0)], [cya, cya], color=INK, lw=0.4, zorder=1, solid_capstyle="butt")
        cv.plot([ax_], [cya], "o", color=INK, ms=1.6, zorder=4)
        T(cv, lx, cya - 2.0, f"{100*share:.1f}%", ha=ha, fontsize=S.FS, **BOLD)
        T(cv, lx, cya + 2.0, f"{100*prec:.1f}% correct", ha=ha)
    mx = (cxa + ra + cxb - rb) / 2
    ly = cya + max(ra, rb) + 4.0
    cv.plot([mx, mx], [cya, ly - 1.0], color=INK, lw=0.4, zorder=1, solid_capstyle="butt")
    cv.plot([mx], [cya], "o", color=INK, ms=1.6, zorder=4)
    T(cv, mx, ly + 1.2, f"{100*agreed:.1f}%", ha="center", fontsize=S.FS, **BOLD)
    T(cv, mx, ly + 5.0, f"{100*p_ag:.1f}% correct", ha="center")
    T(cv, x0 + 86.0, y0 + 1.0, f"{100*274/n:.1f}%", ha="right", fontsize=S.FS, **BOLD)
    T(cv, x0 + 86.0, y0 + 5.0, "unassigned", ha="right")
    ry = ly + 10.2
    rec = [comp.loc[q, "value"] for q in (
        "recall ContrasTED alone (correct call / queries)",
        "recall Foldseek alone (correct call / queries)",
        "union recall (at least one method makes a correct call)")]
    T(cv, x0, ry, "Correct assignment", **BOLD)
    for xx, v, name, col in ((x0 + 27.0, rec[0], "ContrasTED", NAVY), (x0 + 52.0, rec[1], "Foldseek", S.SKY_EDGE), (x0 + 73.0, rec[2], "either", INK)):
        T(cv, xx, ry, f"{100*v:.1f}%", color=col, **BOLD)
        T(cv, xx + 8.3, ry, name)
    rows = [
        {"panel": "a", "item": "ContrasTED only", "share": co, "precision": p_co}, {"panel": "a", "item": "agreed", "share": agreed, "precision": p_ag},
        {"panel": "a", "item": "Foldseek only", "share": fs, "precision": p_fs}, {"panel": "a", "item": "recall ContrasTED", "share": rec[0]},
        {"panel": "a", "item": "recall Foldseek", "share": rec[1]}, {"panel": "a", "item": "recall either", "share": rec[2]},
    ]
    return rows


# ---------------------------------------------------------------------------------------------------- b


def panel_b(cv, x0: float, y0: float) -> list[dict]:
    """Waffle of 100 squares: how many ContrasTED-only globular-like gains have structure, profile, both or neither."""
    s = pd.read_csv(FUNCTIONAL_EVIDENCE / "assignment_tiers/e2_summary.tsv", sep="\t")
    s = s[(s["class"] == "co_tonly") & (s["subset"] == "globular_like") & (s["arm"] == "cross")].set_index("tier")
    n = int(s["of"].iloc[0])
    cats = (
        ("both", "Structure and profile", NAVY, "white"),
        ("structure_only", "Structure only", SKY, INK),
        ("profile_only", "Profile only", S.GOLD, INK),
        ("neither", "Neither", RED, "white"),
    )
    share = np.array([float(s.loc[k, "share"]) for k, *_ in cats])
    cnt = np.floor(100 * share).astype(int)
    for i in np.argsort(-(100 * share - cnt))[: 100 - cnt.sum()]:  # largest remainders
        cnt[i] += 1
    pitch, side = 3.15, 2.65
    cell = np.repeat(np.arange(len(cats)), cnt)
    for i, c in enumerate(cell):
        r, col = divmod(i, 10)
        cv.add_patch(Rectangle((x0 + col * pitch, y0 + r * pitch), side, side, facecolor=cats[c][2], edgecolor="none", zorder=2))
    lx = x0 + 10 * pitch + 3.0
    ys = y0 + 1.2 + np.arange(len(cats)) * 7.4
    for (key, name, face, _), yy, v in zip(cats, ys, share):
        cv.add_patch(Rectangle((lx, yy - 1.3), 2.6, 2.6, facecolor=face, edgecolor="none"))
        T(cv, lx + 4.2, yy, f"{100*v:.1f}%", **BOLD)
        T(cv, lx + 13.4, yy, name)
    T(cv, lx, y0 + 10 * pitch - 1.0, "Each square is 1% of domains")
    return [{"panel": "d", "cell": k, "share": float(v), "squares": int(c), "n": n} for (k, *_), v, c in zip(cats, share, cnt)]


# ---------------------------------------------------------------------------------------------------- c


def support_by_band() -> pd.DataFrame:
    fr = pd.read_csv(FUNCTIONAL_EVIDENCE / "assignment_tiers/e2_tiers_by_domain.tsv", sep="\t")
    pa = pd.read_csv(MID / "pairs_annotated.tsv", sep="\t", low_memory=False, usecols=["domain", "distance"])
    d = fr.merge(pa, on="domain", how="left")
    d = d[(d["class"] == "co_tonly") & d.globular_like & d.ptier.notna()].copy()
    d["struct"] = d.tier.isin(("gate", "relaxed_e", "lower_rank", "exhaustive_only"))
    d["prof"] = d.ptier == "gate_same_sf"
    d["band"] = pd.cut(d.distance, [-1, 0.10, 0.15, 0.20, 0.2500001], labels=False)
    out = []
    for b, g in d.groupby("band"):
        sup = int((g.struct | g.prof).sum())
        lo, hi = wilson(sup, len(g))
        out.append({"band": int(b), "n": len(g), "est": sup / len(g), "lo": lo, "hi": hi})
    return pd.DataFrame(out)


def panel_c(fig, x: float, top: float, w: float, h: float) -> list[dict]:
    ax = S.axes_mm(fig, x, top, w, h)
    sup = support_by_band()
    ec = pd.read_csv(FUNCTIONAL_EVIDENCE / "e1a/ecod_concordance.tsv", sep="\t")
    ec = ec[(ec.cls == "gain_co") & (ec.theta == 10) & (ec.kind == "globular") & ec.band.notna()]
    conc = ec[ec.what == "concordance"].sort_values("band")
    dec = ec[ec.what == "decoy"].sort_values("band")
    xs = np.arange(4)
    ax.fill_between(xs, 100 * sup.lo, 100 * sup.hi, color=NAVY, alpha=0.16, lw=0, zorder=1)
    ax.plot(xs, 100 * sup.est, "-o", color=NAVY, lw=1.6, ms=3.6, zorder=4)
    ax.fill_between(xs, 100 * conc.lo, 100 * conc.hi, color=NAVY, alpha=0.16, lw=0, zorder=1)
    ax.plot(xs, 100 * conc.est, "-o", color=tint(NAVY, 0.35), lw=1.0, ms=3.0, zorder=3)
    ax.plot(xs, 100 * dec.est, "--", color=GREY, lw=1.0, zorder=3)
    ax.set(xlim=(-0.2, 3.2), ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    ax.set_xticks(xs)
    ax.set_xticklabels(["≤0.10", "0.10–\n0.15", "0.15–\n0.20", "0.20–\n0.25"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("ContrasTED distance", labelpad=2)
    ax.set_ylabel("Domains (%)", labelpad=2)
    S.apply_style(ax, "y")
    lab = dict(clip_on=False, fontsize=S.FS_TICK, color=INK, va="center", ha="left", linespacing=1.05)
    ax.text(3.28, 100 * sup.est.iloc[-1], "Independent\nsupport", **lab, **BOLD)
    ax.text(3.28, 100 * conc.est.iloc[-1] + 1.0, "ECOD\nconcordance", **lab)
    ax.text(3.28, 100 * dec.est.iloc[-1], "ECOD decoy\nconcordance", **lab)
    rows = [{"panel": "d", "series": "independent support", **r} for r in sup.to_dict("records")]
    rows += [{"panel": "d", "series": "ECOD concordance", "band": int(r.band), "n": int(r.n), "est": r.est, "lo": r.lo, "hi": r.hi} for r in conc.itertuples()]
    rows += [{"panel": "d", "series": "ECOD decoy", "band": int(r.band), "n": int(r.n), "est": r.est, "lo": r.lo, "hi": r.hi} for r in dec.itertuples()]
    return rows


# ------------------------------------------------------------------------------------------ support by identity

ID_EDGES = [-1, 5, 10, 15, 20, 30, 101]
ID_LABELS = ["<5", "5–10", "10–15", "15–20", "20–30", ">30"]


def support_by_identity(pairs: pd.DataFrame) -> pd.DataFrame:
    """Share of ContrasTED-only globular-like gains with structure or profile support, by identity to the nearest CATH S95 domain."""
    fr = pd.read_csv(FUNCTIONAL_EVIDENCE / "assignment_tiers/e2_tiers_by_domain.tsv", sep="\t")
    d = fr.merge(pairs[["domain", "aa_id_shorter"]], on="domain", how="left")
    d = d[(d["class"] == "co_tonly") & d.globular_like & d.ptier.notna()].copy()
    d["sup"] = d.tier.isin(("gate", "relaxed_e", "lower_rank", "exhaustive_only")) | (d.ptier == "gate_same_sf")
    d["bin"] = pd.cut(100 * d.aa_id_shorter, ID_EDGES, labels=False)
    out = []
    for b, g in d.groupby("bin"):
        lo, hi = wilson(int(g.sup.sum()), len(g))
        out.append({"bin": int(b), "label": ID_LABELS[int(b)], "n": len(g), "supported": int(g.sup.sum()), "est": g.sup.mean(), "lo": lo, "hi": hi})
    out = pd.DataFrame(out)
    out.attrs["overall"] = float(d.sup.mean())
    return out


def panel_support_identity(fig, cv, x: float, top: float, w: float, h: float, pairs: pd.DataFrame) -> list[dict]:
    t = support_by_identity(pairs)
    ax = S.axes_mm(fig, x, top, w, h)
    XL = (-0.6, 5.6)
    ax.add_patch(Rectangle((XL[0], 0), 3.5 - XL[0], 100, facecolor=D.BAND, edgecolor="none", zorder=0))
    ax.axvline(3.5, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ov = 100 * t.attrs["overall"]
    ax.axhline(ov, color=GREY, lw=0.8, ls=(0, (4, 2)), zorder=2)
    xs = t["bin"].to_numpy()
    ax.plot(xs, 100 * t.est, "-", color=NAVY, lw=1.0, zorder=3)
    ax.vlines(xs, 100 * t.lo, 100 * t.hi, color=NAVY, lw=1.2, zorder=3)
    ax.plot(xs, 100 * t.est, "o", color=NAVY, ms=4.2, zorder=4)
    ax.set(xlim=XL, ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{lab}\n({n})" for lab, n in zip(t.label, t.n)])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Sequence identity (%)", labelpad=2)
    ax.set_ylabel("Domains with support (%)", labelpad=2)
    S.apply_style(ax, "y")
    ax.text(XL[1] + 0.12, ov + 1.0, f"{ov:.0f}%", clip_on=False, fontsize=S.FS_TICK, color=INK, va="bottom", ha="left", **BOLD)
    ax.text(XL[1] + 0.12, ov - 1.0, "overall", clip_on=False, fontsize=S.FS_TICK, color=INK, va="top", ha="left")
    # midnight-zone bracket over the four bins below 20% identity
    mm = lambda pos: x + w * (pos - XL[0]) / (XL[1] - XL[0])  # noqa: E731
    bx0, bx1, by = mm(-0.45), mm(3.45), top - 1.0
    cv.plot([bx0, bx0, bx1, bx1], [by + 0.8, by, by, by + 0.8], color=INK, lw=0.5, solid_capstyle="butt")
    S.fig_text(fig, (bx0 + bx1) / 2, top - 5.0, "Midnight zone", ha="center", fontweight="bold")
    return [{"panel": "d", "series": "support by identity", "bin": r.label, "n": int(r.n), "supported": int(r.supported), "est": r.est, "lo": r.lo, "hi": r.hi} for r in t.itertuples()]


# ------------------------------------------------------------------------------ benchmark by what sequence search misses

DETECT = ROOT / "outputs/analysis/functional_evidence/sequence_detectability/e10_by_detectability.tsv"
DETECT_TIERS = ("all", "seq_fails", "seq_prof_fail")
DETECT_NAMES = ("All", "Sequence\nsearch fails", "Profile search\nalso fails")
DETECT_SERIES = (  # model, label, line colour, text colour, marker, linewidth, marker size
    ("ContrasTED", "ContrasTED", NAVY, NAVY, "o", 1.8, 4.5),
    ("Foldseek (sensitive)", "Foldseek", SKY, S.SKY_EDGE, "s", 1.2, 3.4),
    ("CATHe2", "CATHe2", S.COLORS[8], "#6F5F8F", "^", 1.2, 3.4),  # text darker than the line so the label reads
    ("TM-Vec (CATH)", "TM-Vec", S.COLORS[0], S.COLORS[0], "D", 1.2, 3.0),
)


def panel_detectability(fig, x: float, top: float, w: float, h: float) -> list[dict]:
    """H-level accuracy of the S20 test queries as sequence search, then profile search, fail (sequence_invisible.py)."""
    d = pd.read_csv(DETECT, sep="\t")
    ax = S.axes_mm(fig, x, top, w, h)
    XL, YL = (-0.25, 2.15), (40.0, 100.0)
    ends = []
    for m, lab, col, tcol, mk, lw, ms in DETECT_SERIES:
        t = d[d.model == m].set_index("tier").loc[list(DETECT_TIERS)]
        z = 4 if m == "ContrasTED" else 3
        ax.plot(range(3), t.acc, "-", color=col, lw=lw, zorder=z)
        ax.plot(range(3), t.acc, mk, color=col, ms=ms, zorder=z + 0.1)
        if m == "ContrasTED":
            ax.vlines(range(3), t.lo, t.hi, color=col, lw=1.1, zorder=3.5)
        ends.append([lab, float(t.acc.iloc[-1]), tcol, m == "ContrasTED"])
    ends.sort(key=lambda e: e[1])
    ys = [e[1] for e in ends]
    gap = 3.6 * (YL[1] - YL[0]) / h  # 3.6 mm of label pitch in axis units, so the three lower end labels do not crowd
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (lab, _, tcol, bold), yy in zip(ends, ys):
        ax.text(2.0 + 0.1, yy, lab, color=tcol, fontsize=S.FS_TICK, va="center", ha="left", clip_on=False, fontweight="bold" if bold else "normal")
    n = d[d.model == "ContrasTED"].set_index("tier").loc[list(DETECT_TIERS)].n.astype(int)
    ax.set(xlim=XL, ylim=YL, yticks=[40, 60, 80, 100])
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{name}\n({k:,})" for name, k in zip(DETECT_NAMES, n)])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("H-level accuracy (%)", labelpad=2)
    S.apply_style(ax, "y")
    keep = [m for m, *_ in DETECT_SERIES]
    return [{"panel": "b", "series": "benchmark by detectability", "model": r.model, "tier": r.tier, "n": int(r.n), "acc": r.acc, "lo": r.lo, "hi": r.hi}
            for r in d[d.model.isin(keep)].itertuples()]


# ---------------------------------------------------------------------------------------------------- d


def panel_d(fig, cv, x0: float, top: float, pairs: pd.DataFrame, examples: pd.DataFrame) -> dict:
    ctd, ref = D._prepare(pairs)
    st = D.summary(pairs)
    mh, mw, w, h = 5.0, 5.0, 36.0, 28.0
    XL, YL = (-4.0, 80.0), (0.3, 1.06)
    px, py = x0 + 11.0, top + mh + 1.0
    ax = S.axes_mm(fig, px, py, w, h)
    ax_t = S.axes_mm(fig, px, top, w, mh)
    ax_r = S.axes_mm(fig, px + w + 1.0, py, mw, h)
    ax.add_patch(Rectangle((XL[0], YL[0]), 20 - XL[0], YL[1] - YL[0], facecolor=D.BAND, edgecolor="none", zorder=0))
    ax.axvline(20, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
    xx, yy = np.meshgrid(np.linspace(-12, 100, 300), np.linspace(0, 1.12, 300))
    z = D._kde2(ctd, (xx, yy))
    lv = D._hdr_levels(z, (0.95, 0.80, 0.50))
    ax.contourf(xx, yy, z, levels=[*lv, float(z.max()) * 1.01], colors=[to_rgba(NAVY, a) for a in (0.16, 0.34, 0.62)], zorder=2)
    ax.contour(xx, yy, z, levels=lv[:1], colors=NAVY, linewidths=0.5, zorder=2)
    zr = D._kde2(ref, (xx, yy))
    ax.contour(xx, yy, zr, levels=D._hdr_levels(zr, (0.8,)), colors=INK, linewidths=0.9, zorder=3)
    offs = ((-13, 12), (14, 11), (12, -13))  # label offsets (points); each label joined to its ring by a short leader
    for i, r in enumerate(examples.itertuples(index=False)):
        xy = (100 * r.aa_sw_shorter, min(r.qtm, r.ttm))
        ax.plot(*xy, "o", mfc="white", mec=INK, mew=1.0, ms=5.0, zorder=5)
        ax.annotate(("i", "ii", "iii")[i], xy, xytext=offs[i], textcoords="offset points", fontsize=S.FS_TICK, color=INK, zorder=6, ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.5, shrinkA=2.5, shrinkB=3.2), **BOLD)
    S.apply_style(ax, None)
    ax.set(xlim=XL, ylim=YL, xticks=[0, 20, 40, 60, 80], yticks=[0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Sequence identity (%)", labelpad=2)
    ax.set_ylabel("TM-score", labelpad=2)
    xs, ys = np.linspace(*XL, 240), np.linspace(*YL, 240)
    for data, col, fill in ((ref, INK, False), (ctd, NAVY, True)):
        kx = gaussian_kde(100 * data["aa_id_shorter"], bw_method=0.18)(xs)
        ky = gaussian_kde(data["min_tm"], bw_method=0.18)(ys)
        kx, ky = kx / kx.max(), ky / ky.max()
        if fill:
            ax_t.fill_between(xs, kx, color=to_rgba(col, 0.35), lw=0)
            ax_r.fill_betweenx(ys, ky, color=to_rgba(col, 0.35), lw=0)
        ax_t.plot(xs, kx, color=col, lw=0.8)
        ax_r.plot(ky, ys, color=col, lw=0.8)
    ax_t.axvline(20, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ax_t.set_xlim(*XL)
    ax_r.set_ylim(*YL)
    for a in (ax_t, ax_r):
        a.axis("off")
    # midnight-zone label above the band
    S.fig_text(fig, px - 7.0, top - 4.6, "Midnight zone", fontsize=S.FS_TICK, fontweight="bold")
    S.fig_text(fig, px + 12.5, top - 4.6, "identity <20%", fontsize=S.FS_TICK)
    bx0, bx1, by = px, px + w * (20 - XL[0]) / (XL[1] - XL[0]), top - 0.8
    cv.plot([bx0, bx0, bx1, bx1], [by + 0.8, by, by, by + 0.8], color=INK, lw=0.5, solid_capstyle="butt")
    # key: one block per set, bold name then two plain facts
    kx0 = px + w + 1.0 + mw + 8.0
    rows = (
        (1, "Both methods", st["lt20_ref"], st["tm_med_ref"]),
        (0, "ContrasTED only", st["lt20_ctd"], st["tm_med_ctd"]),
    )
    for pos, (i, name, lt20, tm) in enumerate(rows):
        yy_ = py + 5.0 + pos * 12.5
        S.fig_text(fig, kx0, yy_, name, fontweight="bold")
        if i == 0:
            cv.add_patch(Rectangle((kx0 - 4.3, yy_ + 1.4), 3.0, 2.2, facecolor=to_rgba(NAVY, 0.55), edgecolor=NAVY, lw=0.4))
        else:
            cv.plot([kx0 - 4.3, kx0 - 1.3], [yy_ + 2.5, yy_ + 2.5], color=INK, lw=0.9)
        S.fig_text(fig, kx0, yy_ + 3.9, f"{100 * lt20:.0f}%", fontweight="bold")
        S.fig_text(fig, kx0 + 6.2, yy_ + 3.9, "midnight zone")
        S.fig_text(fig, kx0, yy_ + 7.4, f"{tm:.2f}", fontweight="bold")
        S.fig_text(fig, kx0 + 6.2, yy_ + 7.4, "median TM")
    return {"stats": st}


# ---------------------------------------------------------------------------------------------------- e


def strip(ax, y, label, q, t, ident, q_lane, r_lane):
    n = len(q)
    h, gap = 1.1, 0.35
    ax.text(-1.5, y + h + gap / 2, label, ha="right", va="center", fontsize=S.FS_TICK, fontweight="bold", color=INK)
    ax.text(101.5, y + h + gap / 2, ident, ha="left", va="center", fontsize=S.FS_TICK, color=INK)
    for lane_y, seq, colour in ((y + h + gap, q, q_lane), (y, t, r_lane)):
        ax.add_patch(Rectangle((0, lane_y), 100, h, facecolor="#F4F4F4", edgecolor="none"))
        present = np.array([c != "-" for c in seq] + [False])
        start = None
        for i, p in enumerate(present):
            if p and start is None:
                start = i
            elif not p and start is not None:
                ax.add_patch(Rectangle((100 * start / n, lane_y), 100 * (i - start) / n, h, facecolor=colour, edgecolor="none"))
                start = None
    for i, (a, b) in enumerate(zip(q, t, strict=True)):
        if a == b and a != "-":
            x = 100 * (i + 0.5) / n
            ax.plot([x, x], [y - 0.15, y + 2 * h + gap + 0.15], color=INK, lw=0.35, solid_capstyle="butt")


def short_id(dom: str) -> str:
    m = re.match(r"AF-(\w+)-F1-model_v4_(TED\d+)", dom)
    return f"{m.group(1)}_{m.group(2)}" if m else dom


def cropped(img, pad: float = 0.03):
    """Trim the white border of a rendered structure so it fills its axes."""
    mask = (img[..., :3] < 0.97).any(-1)
    if img.shape[-1] == 4:
        mask &= img[..., 3] > 0.05
    ys, xs = np.where(mask)
    py, px = int(pad * img.shape[0]), int(pad * img.shape[1])
    return img[max(ys.min() - py, 0) : ys.max() + py, max(xs.min() - px, 0) : xs.max() + px]


SF_NAMES = {  # CATH v4.4 superfamily names, shortened; 3.30.1380.10 has no name in CATH v4.4
    "1.10.357.10": "Tetracycline repressor, domain 2",
    "2.160.20.10": "Pectin lyase-like β-helix",
    "3.30.1380.10": "Unnamed in CATH v4.4",
}


def panel_e(fig, top: float, examples: pd.DataFrame, q_lane: str, r_lane: str) -> None:
    w = 58.0
    for i, r in enumerate(examples.itertuples(index=False)):
        src = json.loads((N4.EX / r.png.replace(".png", "_source.json")).read_text())
        x = 4.0 + i * w
        S.fig_text(fig, x, top, ("i", "ii", "iii")[i], fontweight="bold")
        S.fig_text(fig, x + 5.0, top, short_id(r.domain), fontweight="bold")
        S.fig_text(fig, x + 5.0, top + 4.0, f"CATH {r.cath_h}")
        S.fig_text(fig, x + 5.0, top + 7.6, SF_NAMES[r.cath_h])
        ax = S.axes_mm(fig, x + 3.0, top + 12.0, w - 9.0, 29.0)
        ax.imshow(cropped(mpimg.imread(N4.EX / r.png.replace(".png", "_core_alt.png"))))
        ax.axis("off")
        S.fig_text(fig, x + 3.0 + (w - 9.0) / 2, top + 43.0, f"d {r.d:.2f} · TM {min(r.qtm, r.ttm):.2f}",
                   ha="center")
        sa = S.axes_mm(fig, x + 8.0, top + 48.0, w - 20.0, 10.0)
        sa.set_xlim(0, 100)
        sa.set_ylim(-0.5, 7.0)
        sa.axis("off")
        aln = src["alignment"]
        # AA percentage: Smith-Waterman identity over the shorter domain, the measure plotted in c
        strip(sa, 3.6, "AA", aln["qaln"], aln["taln"], f"{100 * r.aa_sw_shorter:.1f}%", q_lane, r_lane)
        strip(sa, 0.0, "3Di", aln["q_3di_aln"], aln["t_3di_aln"], f"{100 * r.di3_id:.1f}%", q_lane, r_lane)


def panel_e_key(cv, top: float, q_lane: str, r_lane: str) -> None:
    for x, col, name in ((127.0, q_lane, "TED domain"), (152.0, r_lane, "CATH domain")):
        cv.add_patch(Rectangle((x, top - 1.3), 3.2, 2.6, facecolor=col, edgecolor="none"))
        T(cv, x + 4.6, top, name)


# ---------------------------------------------------------------------------------------------------- f


def panel_f(fig, cv, x0: float, top: float) -> list[dict]:
    e = pd.read_csv(FUNCTIONAL_EVIDENCE / "active_sites/e1b_summary.tsv", sep="\t").set_index("group")
    rows = (  # label, hom, ana, diff, lo, hi, n, faint
        ("Gains", e.loc["gain_co_ct", "excess_homologue"], e.loc["gain_co_ct", "excess_analogue"], e.loc["gain_co_ct", "difference"], e.loc["gain_co_ct", "lo"], e.loc["gain_co_ct", "hi"], int(e.loc["gain_co_ct", "query_domains"]), False),
        ("Control", e.loc["agreed_control", "excess_homologue"], e.loc["agreed_control", "excess_analogue"], e.loc["agreed_control", "difference"], e.loc["agreed_control", "lo"], e.loc["agreed_control", "hi"], int(e.loc["agreed_control", "query_domains"]), False),
        ("Gains", 0.703, 0.583, 0.120, 0.080, 0.179, 1610, True),
        ("Control", 0.500, 0.437, 0.063, 0.023, 0.108, 5992, True),
    )
    ax = S.axes_mm(fig, x0 + 34.0, top + 9.0, 30.0, 26.0)
    ys = np.array([0.0, 1.0, 2.6, 3.6])
    for y, (label, hom, ana, diff, lo, hi, n, faint) in zip(ys, rows):
        c = tint(NAVY, 0.55) if faint else NAVY
        ax.plot([ana, hom], [y, y], color=c, lw=1.6, zorder=2, solid_capstyle="butt")
        ax.plot([hom], [y], "o", mfc=c, mec=c, ms=5.0, zorder=3)
        ax.plot([ana], [y], "o", mfc="white", mec=c, mew=1.2, ms=5.0, zorder=3)
    S.apply_style(ax, "x")
    ax.set(xlim=(0.3, 1.0), ylim=(4.2, -0.6), xticks=[0.4, 0.6, 0.8, 1.0], yticks=[])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Site overlap excess", labelpad=2)
    for y, (label, hom, ana, diff, lo, hi, n, faint) in zip(ys, rows):
        yy = top + 9.0 + 26.0 * (y + 0.6) / 4.8
        T(cv, x0 + 32.0, yy, label, ha="right")
        T(cv, x0 + 66.0, yy, f"+{diff:.2f}", **BOLD)
        T(cv, x0 + 66.0 + 8.6, yy, f"[{lo:.2f}, {hi:.2f}]")
    yA = top + 9.0 + 26.0 * (0.5 + 0.6) / 4.8 - 0.0
    T(cv, x0 + 0.0, top + 9.0 + 26.0 * (0.5 + 0.6) / 4.8, "Catalytic\nresidues", ha="left", linespacing=1.05, **BOLD)
    T(cv, x0 + 0.0, top + 9.0 + 26.0 * (3.1 + 0.6) / 4.8, "All binding\nsites", ha="left", linespacing=1.05, **BOLD)
    T(cv, x0 + 66.0, top + 5.2, "Difference", **BOLD)
    cv.plot([x0 + 2.6], [top + 0.4], "o", mfc=NAVY, mec=NAVY, ms=5.0)
    T(cv, x0 + 5.4, top + 0.4, "same superfamily")
    cv.plot([x0 + 31.0], [top + 0.4], "o", mfc="white", mec=NAVY, mew=1.2, ms=5.0)
    T(cv, x0 + 33.8, top + 0.4, "same topology, other superfamily")
    return [{"panel": "f", "set": r[0], "sites": "all" if r[7] else "catalytic", "homologue": r[1], "analogue": r[2], "difference": r[3], "lo": r[4], "hi": r[5], "n": r[6]} for r in rows]


# ---------------------------------------------------------------------------------------------------- g


def smooth(t):
    return t * t * (3 - 2 * t)


def panel_g(cv, x0: float, top: float) -> list[dict]:
    e3 = pd.read_csv(FUNCTIONAL_EVIDENCE / "error_budget.tsv", sep="\t").set_index("tier")
    fc = pd.read_csv(FUNCTIONAL_EVIDENCE / "frame_cells.tsv", sep="\t")
    pop = lambda c: float(fc[fc.cls == c].population.sum())  # noqa: E731
    w = {
        "A": pop("gain_ag"), "B1": e3.loc[[i for i in e3.index if i.startswith("B1")][0], "frame_domains_weighted"],
        "B2": e3.loc[[i for i in e3.index if i.startswith("B2")][0], "frame_domains_weighted"],
        "B3": e3.loc[[i for i in e3.index if i.startswith("B3")][0], "frame_domains_weighted"],
        "B4": e3.loc[[i for i in e3.index if i.startswith("B4")][0], "frame_domains_weighted"],
        "C": e3.loc[[i for i in e3.index if i.startswith("C")][0], "frame_domains_weighted"],
        "E": pop("gain_ct"), "O": pop("gain_other"),
        "D": e3.loc[[i for i in e3.index if i.startswith("D")][0], "frame_domains_weighted"],
    }
    rng = {k: (100 * float(e3.loc[[i for i in e3.index if i.startswith(k)][0], "range_min"]), 100 * float(e3.loc[[i for i in e3.index if i.startswith(k)][0], "range_max"])) for k in ("A", "B1", "B2", "B3", "B4", "C", "E")}
    names = {"A": "Agreed", "B1": "Globular, d < 0.10", "B2": "Globular, 0.10–0.15", "B3": "Globular, 0.15–0.20", "B4": "Globular, 0.20–0.25",
             "C": "Non-globular", "E": "Foldseek topology", "O": "Other", "D": "Single helix"}
    order = ["A", "B1", "B2", "B3", "B4", "C", "E", "O", "D"]
    face = {"A": NAVY, "B1": tint(NAVY, 0.12), "B2": tint(NAVY, 0.28), "B3": tint(NAVY, 0.44), "B4": tint(NAVY, 0.60), "C": tint(NAVY, 0.72),
            "E": tint(NAVY, 0.2), "O": GREY_L, "D": "white"}
    total = sum(w.values())
    scale = 21.0 / total  # mm per domain
    gap = 1.2
    h = {k: w[k] * scale for k in order}
    right_h = sum(h.values()) + gap * (len(order) - 1)
    ytop_r = top + 9.0
    src_x0, src_x1, nx0, nx1 = x0 + 6.0, x0 + 8.6, x0 + 28.0, x0 + 30.6
    ytop_s = ytop_r + (right_h - 21.0) / 2
    # node positions
    ry, y = {}, ytop_r
    for k in order:
        ry[k] = y
        y += h[k] + gap
    sy, y = {}, ytop_s
    for k in order:
        sy[k] = y
        y += h[k]
    tt = np.linspace(0, 1, 40)
    for k in order:
        a0, a1 = sy[k], sy[k] + h[k]
        b0, b1 = ry[k], ry[k] + h[k]
        s = smooth(tt)
        xs = src_x1 + (nx0 - src_x1) * tt
        top_c, bot_c = a0 + (b0 - a0) * s, a1 + (b1 - a1) * s
        if k == "D":
            cv.fill_between(xs, top_c, bot_c, facecolor="white", edgecolor=GREY, lw=0.5, hatch="////", zorder=1)
            cv.fill_between(xs, top_c, bot_c, facecolor="none", edgecolor=GREY_L, lw=0.0, zorder=1)
        else:
            cv.fill_between(xs, top_c, bot_c, facecolor=to_rgba(face[k], 0.55), edgecolor="none", zorder=1)
        cv.add_patch(Rectangle((nx0, b0), nx1 - nx0, max(h[k], 0.25), facecolor=face[k] if k != "D" else "white", edgecolor=GREY if k == "D" else "none", lw=0.5, zorder=2))
    cv.add_patch(Rectangle((src_x0, ytop_s), src_x1 - src_x0, 21.0, facecolor=NAVY, edgecolor="none", zorder=2))
    T(cv, src_x0 - 2.0, ytop_s + 10.5, f"{total/1e6:.1f} M gains", ha="center", rotation=90, **BOLD)
    # labels, relaxed to a minimum spacing
    centres = np.array([ry[k] + h[k] / 2 for k in order])
    ly = centres.copy()
    pitch = 3.5
    for _ in range(200):
        for i in range(1, len(ly)):
            if ly[i] - ly[i - 1] < pitch:
                mid = (ly[i] + ly[i - 1]) / 2
                ly[i - 1], ly[i] = mid - pitch / 2, mid + pitch / 2
    lx = nx1 + 3.0
    vx, ax0, axw = x0 + 65.0, x0 + 67.5, 17.0  # value column right edge; precision axis
    T(cv, vx, top + 4.0, "M", ha="right", **BOLD)
    T(cv, ax0 + axw / 2, top + 4.0, "Precision (%)", ha="center", **BOLD)
    px = lambda v: ax0 + axw * (v - 90.0) / 10.0  # noqa: E731
    for tick in (90, 95, 100):
        cv.plot([px(tick), px(tick)], [ytop_r - 1.0, ytop_r + right_h + 1.0], color="#E6E6E6", lw=0.5, zorder=0)
        T(cv, px(tick), ytop_r + right_h + 3.2, str(tick), ha="center")
    rows = []
    for k, c, yy in zip(order, centres, ly):
        if abs(yy - c) > 0.6:
            cv.plot([nx1, nx1 + 1.5, lx - 0.6], [c, c, yy], color=INK, lw=0.35, zorder=1, solid_capstyle="butt") if False else cv.plot([nx1 + 0.3, lx - 0.8], [c, yy], color=INK, lw=0.35, zorder=1)
        T(cv, lx, yy, names[k])
        T(cv, vx, yy, f"{w[k]/1e6:.2f}", ha="right", **BOLD)
        if k in rng:
            lo, hi = rng[k]
            cv.plot([px(lo), px(hi)], [yy, yy], color=NAVY, lw=2.2, solid_capstyle="round", zorder=3)
        else:
            T(cv, ax0 + axw / 2, yy, "not assessed" if k == "D" else "–", ha="center")
        rows.append({"panel": "g", "tier": names[k], "domains": w[k], "precision_min": rng.get(k, (np.nan, np.nan))[0], "precision_max": rng.get(k, (np.nan, np.nan))[1]})
    return rows


# ---------------------------------------------------------------------------------------------------- build


def build() -> list[str]:
    examples = N4.prepare()
    S.init()
    pairs = pd.read_csv(MID / "pairs_annotated.tsv", sep="\t", low_memory=False)
    fig = S.new_figure(HEIGHT)
    cv = fig.add_axes((0, 0, 1, 1))
    cv.set_xlim(0, S.WIDTH)
    cv.set_ylim(HEIGHT, 0)
    cv.axis("off")
    cv.set_zorder(0)
    src: list[dict] = []

    # row 1: benchmark (a assignments, b accuracy as sequence and profile search fail) | row 2: TED (c where, d support)
    S.letter(fig, 0.5, 1, "a")
    src += panel_a(cv, 2.0, 9.0)
    S.letter(fig, 92.0, 1, "b")
    src += panel_detectability(fig, 106.0, 9.0, 46.0, 30.0)

    r2 = 58.0
    S.letter(fig, 0.5, r2, "c")
    src.append(panel_d(fig, cv, 0.0, r2 + 10.0, pairs, examples)["stats"] | {"panel": "c"})
    S.letter(fig, 92.0, r2, "d")
    src += panel_b(cv, 98.0, r2 + 10.0)

    # row 3
    r3 = 108.0
    S.letter(fig, 0.5, r3, "e")
    q_lane, r_lane = "#8CCFCB", "#E6A9CC"
    panel_e(fig, r3 + 6.5, examples, q_lane, r_lane)
    panel_e_key(cv, r3 + 1.8, q_lane, r_lane)
    src += examples.assign(panel="e", selection="post hoc").to_dict("records")

    pd.DataFrame(src).to_csv(S.MS_FIGS / f"{STEM}_source.tsv", sep="\t", index=False)
    return S.save(fig, STEM)


if __name__ == "__main__":
    build()
