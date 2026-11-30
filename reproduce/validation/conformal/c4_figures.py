"""Conformal threshold figures: main panel (choosing the threshold) and supplementary checks (stability, H50 cross-validation, exchangeability, seeds).

    uv run --frozen --no-sync python analysis/natcomms_v6/conformal/c4_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import c2_conformal as K  # noqa: E402
import common as C  # noqa: E402

S = C.S
D = K.D
RED, NAVY, GOLD, MUTED = C.RED, C.NAVY, C.GOLD, C.MUTED


def h50_curves(grid, P, H, W, same_h):
    raw, bound, cross = [], [], []
    dd = np.sort(H.loc[H["ok"], "d"].to_numpy())
    for g in grid:
        k = min(int(round(K.acceptance(P, g) * len(H))), len(dd))
        lh = dd[k - 1] if k > 0 else 0.0
        a = ((W["d"] <= lh) & (W["ratio"] >= K.RATIO)).astype(float)
        per = a.groupby(W["true_sf"]).mean()
        raw.append(per.mean())
        bound.append((per.sum() + 1) / (len(per) + 1))
        cross.append((a * ~same_h).groupby(W["true_sf"]).mean().mean())
    return np.array(raw), np.array(bound), np.array(cross)


def main_panel(res, P, H, W, same_h) -> None:
    fig, cv = C.new_fig(100.0)
    grid = np.round(np.arange(0.05, 0.40001, 0.0025), 4)
    wr = np.array([K.known_metrics(P, g)["wrong_rate"] for g in grid])
    wb = np.array([(K.known_metrics(P, g)["wrong"] + 1) / (len(P) + 1) for g in grid])
    cov = np.array([K.known_metrics(P, g)["coverage"] for g in grid])
    raw, bound, cross = h50_curves(grid, P, H, W, same_h)
    lam, l1, l2 = res["lambda"], res["lambda_1"]["test_only"] if res["lambda_1"]["deployed_from"] == "test_only" else res["lambda_1"]["pooled"], res["lambda_2"]["production_scale"]
    S.letter(fig, 0.5, 1.0, "a")
    ax = S.axes_mm(fig, 16, 6, 100, 50)
    ax.plot(grid, 100 * bound, color=RED, lw=1.4, label="Absent superfamily (H50), conformal bound")
    ax.plot(grid, 100 * raw, color=RED, lw=0.8, ls=(0, (2, 1.5)), label="Absent superfamily (H50), observed")
    ax.plot(grid, 100 * cross, color=RED, lw=0.8, ls=(0, (0.6, 1.2)), label="H50, other ECOD homology group only (post hoc)")
    ax.plot(grid, 100 * wb, color=NAVY, lw=1.4, label="Known superfamily, wrong assignment, conformal bound")
    ax.plot(grid, 100 * wr, color=NAVY, lw=0.8, ls=(0, (2, 1.5)), label="Known superfamily, observed")
    ax.axhline(100 * K.A2, color=RED, lw=0.5, alpha=0.6)
    ax.axhline(100 * K.A1, color=NAVY, lw=0.5, alpha=0.6)
    for x, c, t in ((l2, RED, "$\\lambda_2$"), (l1, NAVY, "$\\lambda_1$")):
        ax.axvline(x, color=c, lw=0.6, ls=(0, (1, 1)))
        ax.text(x, 13.3, t, color=c, ha="center", va="bottom", fontsize=S.FS_TICK)
    ax.axvline(0.25, color=MUTED, lw=0.5)
    ax.text(0.252, 13.3, "0.25", color=MUTED, ha="left", va="bottom", fontsize=S.FS_TICK)
    ax.text(100 * 0 + 0.052, 100 * K.A2 + 0.25, "$\\alpha_2$ = 5%", color=RED, fontsize=S.FS_TICK, va="bottom")
    ax.text(0.052, 100 * K.A1 + 0.25, "$\\alpha_1$ = 2%", color=NAVY, fontsize=S.FS_TICK, va="bottom")
    S.apply_style(ax, "y")
    ax.set(xlim=(0.05, 0.40), ylim=(0, 13), xticks=[0.1, 0.2, 0.3, 0.4])
    ax.set_xticklabels([])
    ax.set_ylabel("Risk (%)", labelpad=1.5)
    ax2 = S.axes_mm(fig, 16, 60, 100, 26)
    ax2.plot(grid, 100 * cov, color=NAVY, lw=1.2)
    ax2.axvline(lam, color=C.INK, lw=0.6)
    ax2.axvline(0.25, color=MUTED, lw=0.5)
    c_lam, c_025 = K.known_metrics(P, lam)["coverage"], K.known_metrics(P, 0.25)["coverage"]
    ax2.text(lam - 0.004, 100 * c_lam - 6, f"{100 * c_lam:.0f}%", ha="right", va="top", fontsize=S.FS_TICK, color=NAVY, weight="bold")
    ax2.text(0.254, 100 * c_025 - 6, f"{100 * c_025:.0f}%", ha="left", va="top", fontsize=S.FS_TICK, color=MUTED)
    S.apply_style(ax2, "y")
    ax2.set(xlim=(0.05, 0.40), ylim=(0, 100), xticks=[0.1, 0.2, 0.3, 0.4], yticks=[0, 50, 100])
    ax2.set_xlabel("Distance threshold λ (production model)", labelpad=1.5)
    ax2.set_ylabel("Recall (%)", labelpad=1.5)
    # legend at right
    items = [(RED, "-", 1.4, "Absent SF: conformal bound"), (RED, (0, (2, 1.5)), 0.8, "Absent SF: observed"), (RED, (0, (0.6, 1.2)), 0.8, "Absent SF: other ECOD H only\n(post hoc)"),
             (NAVY, "-", 1.4, "Known SF: conformal bound"), (NAVY, (0, (2, 1.5)), 0.8, "Known SF: observed")]
    for i, (c, ls, lw, t) in enumerate(items):
        y = 10 + i * 8.0
        cv.plot([122, 129], [y, y], color=c, ls=ls, lw=lw)
        C.T(cv, 131, y, t, va="center", linespacing=1.0)
    C.T(cv, 122, 54, f"Chosen λ = {lam:.3f}\n(absent-SF risk binds)", weight="bold", linespacing=1.1, va="top")
    C.T(cv, 122, 64, f"Known SF at λ: precision {100 * K.known_metrics(P, lam)['precision']:.1f}%,\nrecall {100 * c_lam:.1f}% (n = {len(P):,})", color=MUTED, linespacing=1.1, va="top")
    C.T(cv, 122, 76, f"At 0.25: H50 bound {100 * ((res['d025']['h50_absent']['rate_sf_weighted'] * 50 + 1) / 51):.1f}% > 5%;\nknown bound {100 * (res['d025']['known_pooled']['wrong'] + 1) / (len(P) + 1):.1f}% < 2%", color=MUTED, linespacing=1.1, va="top")
    C.save(fig, "nc6_conformal_threshold", [{"lambda": g, "known_wrong_rate": a, "known_bound": b, "recall": c, "h50_raw": r, "h50_bound": bb, "h50_cross_homology": x} for g, a, b, c, r, bb, x in zip(grid, wr, wb, cov, raw, bound, cross)])


def supp(res, P, H, W) -> None:
    fig, cv = C.new_fig(120.0)
    rs = pd.read_csv(D / "resplits.tsv", sep="\t")
    cvd = pd.read_csv(D / "cv_h50.tsv", sep="\t")
    # a: lambda_1 over resplits
    S.letter(fig, 0.5, 1.0, "a")
    ax = S.axes_mm(fig, 14, 7, 34, 34)
    ax.hist(rs["lambda_1"], bins=30, color=NAVY)
    ax.axvline(res["lambda_1"]["pooled"], color=C.INK, lw=0.6)
    S.apply_style(ax, "y")
    ax.set_xlabel("$\\lambda_1$ (2:1 re-splits)", labelpad=1.5)
    ax.set_ylabel("Re-splits", labelpad=1.5)
    # b: realised wrong rate
    S.letter(fig, 60.5, 1.0, "b")
    ax = S.axes_mm(fig, 74, 7, 34, 34)
    ax.hist(100 * rs["wrong_rate"], bins=25, color=NAVY)
    ax.axvline(100 * K.A1, color=RED, lw=0.6)
    ax.axvline(100 * rs["wrong_rate"].mean(), color=C.INK, lw=0.6, ls=(0, (2, 1.5)))
    S.apply_style(ax, "y")
    ax.set_xlabel("Held-out wrong rate (%)", labelpad=1.5)
    ax.text(0.98, 0.97, f"mean {100 * rs['wrong_rate'].mean():.2f}%", transform=ax.transAxes, ha="right", va="top", fontsize=S.FS_TICK)
    # c: H50 CV realised rate
    S.letter(fig, 120.5, 1.0, "c")
    ax = S.axes_mm(fig, 134, 7, 40, 34)
    ax.hist(100 * cvd["rate_sf_weighted"], bins=25, color=RED)
    ax.axvline(100 * K.A2, color=C.INK, lw=0.6)
    ax.axvline(100 * cvd["rate_sf_weighted"].mean(), color=C.INK, lw=0.6, ls=(0, (2, 1.5)))
    S.apply_style(ax, "y")
    ax.set_xlabel("Held-out H50 rate (%, 5-fold)", labelpad=1.5)
    ax.text(0.98, 0.97, f"mean {100 * cvd['rate_sf_weighted'].mean():.2f}%", transform=ax.transAxes, ha="right", va="top", fontsize=S.FS_TICK)
    # d: exchangeability ECDFs
    S.letter(fig, 0.5, 58.0, "d")
    ax = S.axes_mm(fig, 14, 64, 50, 40)
    for f, c, ls, lab in ((P[P["split"] == "val"], NAVY, "-", "validation, production"), (P[P["split"] == "test"], NAVY, (0, (2, 1.5)), "test, production"), (H, GOLD, "-", "all known, H50 model")):
        x = np.sort(f["d"])
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=c, ls=ls, lw=1.0, label=lab)
    S.apply_style(ax, "y")
    ax.set(xlim=(0, 0.6))
    ax.set_xlabel("Nearest-reference distance", labelpad=1.5)
    ax.set_ylabel("Cumulative share", labelpad=1.5)
    ax.legend(frameon=False, fontsize=S.FS_TICK, loc="lower right", handlelength=1.6)
    # e: seeds table
    S.letter(fig, 76.0, 58.0, "e")
    rows = [("Model", "$\\lambda_1$", "$\\lambda_2$ mapped", "λ", "Recall", "Precision")]
    for s, lab in (("prod_s40", "seed 40"), ("prod_s41", "seed 41"), ("prod_s42", "seed 42")):
        r = res["seeds"][s]
        rows.append((lab, f"{r['lambda_1']:.3f}", f"{r['lambda_2_mapped']:.3f}", f"{r['lambda']:.3f}", f"{100 * r['coverage']:.1f}%", f"{100 * r['precision']:.1f}%"))
    xs = [82, 102, 118, 139, 152, 166]
    for i, row in enumerate(rows):
        for x, t in zip(xs, row):
            C.T(cv, x, 66 + i * 6.5, t, weight="bold" if i == 0 else "normal", ha="left")
    C.T(cv, 82, 96, "$\\lambda_2$ mapped by matched acceptance of known queries;\nall three seeds accept 979 of 1,542 at λ.", color=MUTED, linespacing=1.1, va="top")
    C.save(fig, "nc6_figS_conformal", [{"panel": "a,b", **r} for r in rs.head(0).to_dict("records")])


def main() -> None:
    res = json.loads((D / "results.json").read_text())
    P, H = K.load_known("prod_s40"), K.load_known("h50")
    W = pd.read_csv(D / "withheld_h50.tsv", sep="\t")
    m = pd.read_csv(K.ROOT / "outputs/natcomms_figures_2026-10-29/ws_g_fig3_calibration/g2_ecod_adjudication/g2_domain_map.tsv.gz", sep="\t")
    h = {r.domain: ".".join(str(r.f_id).split(".")[:2]) for r in m.itertuples() if r.status == "mapped"}
    same_h = pd.Series([h.get(q) is not None and h.get(q) == h.get(t) for q, t in zip(W["query_id"], W["nn"])])
    main_panel(res, P, H, W, same_h)
    supp(res, P, H, W)


if __name__ == "__main__":
    main()
