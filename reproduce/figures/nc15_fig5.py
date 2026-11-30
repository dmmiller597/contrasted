"""Fig. 5 (v15): nc13_fig5 with T1 ('TED' instead of 'TED v1.1'; 'Putative new-superfamily domains (Fig. 6)'
/ 'Putative new superfamily' matching locked Fig. 1), F1 (keep Foldseek superfamily row in 5a), and U1
(crisp hollow light-grey rings for inactive dots in the 5d UpSet matrix).

    MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python analysis/natcomms_v15/nc15_fig5.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "reproduce/_compat/analysis/natcomms_v6", ROOT / "reproduce/_compat/analysis/natcomms_v11", ROOT / "reproduce"):
    sys.path.insert(0, str(p))

import common as C  # noqa: E402
import matplotlib.image as mpimg  # noqa: E402
import nc11_fig5 as N11  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from figs import colors as FC  # noqa: E402

S = C.S
S.MS_FIGS = ROOT / "_contrasted-manuscript/figures/nc15"
S.MS_FIGS.mkdir(parents=True, exist_ok=True)
STEM = "nc15_fig5"
HEIGHT = N11.HEIGHT
P = FC.PAPER
RENDERS = ROOT / "outputs/natcomms_v13/renders/fig5"

V9, V10, V11_EX = N11.V9, N11.V10, N11.V11_EX
INK = FC.INK
T = C.T
PLDDT_KEY = N11.PLDDT_KEY
SOURCE = N11.SOURCE
src = N11.src
FLOW_GREY = {"Short": FC.GREY, "Failed quality filters": FC.GREY_DARK}


# ------------------------------------------------------------------ a: Option A 3-outcome Sankey (consistent with pool filters)
def panel_a(cv, top: float) -> None:
    optA = json.loads((ROOT / "outputs/natcomms_v15/optionA_census.json").read_text())
    ct = pd.DataFrame(optA["crosstab"])
    total_all = int(optA["universe"])
    assert total_all == 121_851_827, total_all

    sources = [
        ("Foldseek topology", P["topology_foldseek"]),
        ("Foldclass topology", P["topology_foldclass"]),
        ("No label", P["unclassified"]),
    ]
    outcomes = [
        ("ContrasTED superfamily", ["ContrasTED superfamily"], "ContrasTED superfamily", P["superfamily_contrasted"], True),
        ("Discovery pool",         ["Discovery pool"],         "Retained for family discovery (Fig. 6)", P["unclassified"], True),
        ("Failed quality filters", ["Failed quality filters"], "Failed quality filters", P["excluded_quality"], False),
    ]
    plotted_cols = [c for _, cols, _, _, _ in outcomes for c in cols]
    ct_plot = ct[plotted_cols]
    total_plot = int(ct_plot.values.sum())
    fold_only_n = int(ct["Fold label only"].sum())
    fs_sf_n = int(ct["Foldseek superfamily"].sum())
    src(panel="a_omitted", outcome="Foldseek superfamily", domains=fs_sf_n, pct_of_unclassified=round(100 * fs_sf_n / total_all, 3))
    src(panel="a_omitted", outcome="Fold label only", domains=fold_only_n, pct_of_unclassified=round(100 * fold_only_n / total_all, 3))

    H = 60.0
    gap_s, gap_o = 2.2, 2.0
    k = (H - gap_o * (len(outcomes) - 1)) / total_plot
    xs0, xs1 = 30.0, 35.0
    xo0, xo1 = 87.0, 92.0
    y0 = top + 7.0

    src_h = total_plot * k + gap_s * (len(sources) - 1)
    sy, y = {}, y0 + (H - src_h) / 2
    for nm, col in sources:
        n = int(ct_plot.loc[nm].sum())
        h = n * k
        C.rect(cv, xs0, y, xs1 - xs0, h, col, edge="none")
        T(cv, xs0 - 1.8, y + h / 2 - 1.6, nm, ha="right")
        T(cv, xs0 - 1.8, y + h / 2 + 1.7, f"{n / 1e6:.1f} M", ha="right")
        sy[nm] = y
        y += h + gap_s
        src(panel="a", source=nm, domains=n)

    oy, y = {}, y0
    for key, cols, lab, col, strong in outcomes:
        n = int(ct_plot[cols].values.sum())
        h = max(n * k, 1.0)
        C.rect(cv, xo0, y, xo1 - xo0, h, col, edge="none")
        oy[key] = [y, h, n]
        y += h + gap_o

    ly, prev = {}, -1e9
    for key, _, _, _, _ in outcomes:
        c = oy[key][0] + oy[key][1] / 2
        ly[key] = max(c, prev + 3.8)
        prev = ly[key]

    xl = xo1 + 4.4
    x_dom = 162.5
    x_shr = 175.5
    for key, _, lab, col, strong in outcomes:
        yb, h, n = oy[key]
        c = yb + h / 2
        if abs(ly[key] - c) > 0.4:
            cv.plot([xo1 + 0.5, xo1 + 2.0, xl - 1.0], [c, ly[key], ly[key]], color=FC.GREY_LIGHT, lw=0.5, zorder=1)
        share = 100.0 * n / total_all
        T(cv, xl, ly[key], lab)
        T(cv, x_dom, ly[key], f"{n / 1e6:.1f} M", ha="right")
        T(cv, x_shr, ly[key], f"{share:.1f}%", ha="right")
        src(panel="a", outcome=key, domains=n, pct_of_unclassified=round(share, 2))

    t = np.linspace(0, 1, 64)
    s_ = t * t * (3 - 2 * t)
    xx = xs1 + (xo0 - xs1) * t
    run_o = {key: oy[key][0] for key in oy}
    for key, cols, lab, col, strong in outcomes:
        ntot = oy[key][2]
        for nm, _ in sources:
            n = int(ct_plot.loc[nm, cols].sum())
            if n == 0:
                continue
            ha = n * k
            hb = oy[key][1] * n / ntot
            a0, b0 = sy[nm], run_o[key]
            top_ = a0 + (b0 - a0) * s_
            bot_ = (a0 + ha) + ((b0 + hb) - (a0 + ha)) * s_
            cv.fill(
                np.r_[xx, xx[::-1]],
                np.r_[top_, bot_[::-1]],
                facecolor=col if strong else FC.tint(FLOW_GREY[key], 0.48),
                alpha=0.88 if strong else 0.50,
                lw=0,
                zorder=2 if strong else 1,
            )
            sy[nm] += ha
            run_o[key] += hb
            src(panel="a", source=nm, outcome=key, domains=n)

    T(cv, (xs0 + xs1) / 2, top + 2.4, "TED", ha="center", fontweight="bold")
    T(cv, (xo0 + xo1) / 2, top + 2.4, "Outcome", ha="center", fontweight="bold")
    T(cv, x_dom, top + 2.4, "Domains", ha="right", fontweight="bold")
    T(cv, x_shr, top + 2.4, "Share", ha="right", fontweight="bold")


# ------------------------------------------------------------------ b: 4 exemplary structures (T1)
def panel_b(fig, cv, top: float) -> None:
    T(cv, 6.0, top + 1.2, "Exemplary domains from the retained and excluded categories", fontweight="bold")

    tiles = [
        ("Retained for discovery", P["query_novel"], RENDERS / "pool_red_crop.png",
         "A0A7W4TPF5_TED02", "180 aa, 15 SSEs, pLDDT 91",
         dict(id="AF-A0A7W4TPF5-F1-model_v4_TED02", nres=180, nsse=15, plddt=91.4)),
        ("Short non-globular", P["excluded_quality"], V11_EX / "short_crop.png",
         "A0A0K2ZJR5_TED01", "37 aa, 2 SSEs, pLDDT 91",
         dict(id="AF-A0A0K2ZJR5-F1-model_v4_TED01", nres=37, nsse=2, plddt=90.5)),
        ("Elongated non-globular", P["excluded_quality"], V11_EX / "nonglob_crop.png",
         "A0A0A0KGR4_TED01", "266 aa, 17 SSEs, pLDDT 94",
         dict(id="AF-A0A0A0KGR4-F1-model_v4_TED01", nres=266, nsse=17, plddt=93.9)),
        ("Low confidence", "#FF7D45", V11_EX / "lowconf_crop.png",
         "A0A0J6E939_TED01", "121 aa, mean pLDDT 43",
         dict(id="AF-A0A0J6E939-F1-model_v4_TED01", nres=121, nsse=9, plddt=43.2)),
    ]

    col_w = 43.0
    gap = 1.6
    x_start = 2.0
    box_h = 25.0
    for idx, (title, sw_col, img_p, acc, meta, extra) in enumerate(tiles):
        cx = x_start + idx * (col_w + gap)
        mid = cx + col_w / 2
        if title != "Low confidence":
            tw = len(title) * 1.32
            sx = mid - tw / 2 - 2.0
            C.rect(cv, sx, top + 5.8 - 1.1, 2.4, 2.2, sw_col, edge="none")
            T(cv, sx + 3.2, top + 5.8, title, fontweight="bold")
        else:
            T(cv, mid, top + 5.8, title, ha="center", fontweight="bold")

        img = mpimg.imread(img_p)
        box_w = (col_w - 11.0) if title.startswith("Short") else (col_w - 4.0)
        bh_cur = 18.0 if title.startswith("Short") else box_h
        aspect = img.shape[1] / img.shape[0]
        if box_w / bh_cur > aspect:
            hh = bh_cur
            ww = hh * aspect
        else:
            ww = box_w
            hh = ww / aspect
        ax = S.axes_mm(fig, cx + (col_w - ww) / 2, top + 8.4 + (box_h - hh) / 2, ww, hh)
        ax.imshow(img, interpolation="lanczos")
        ax.axis("off")

        T(cv, mid, top + 36.2, acc, ha="center")
        T(cv, mid, top + 39.5, meta, ha="center")

        if title == "Low confidence":
            ky = top + 43.2
            xs_k = [cx + 0.5, cx + 10.6, cx + 22.0, cx + 33.4]
            for (klab, khex), kx in zip(PLDDT_KEY, xs_k):
                C.rect(cv, kx, ky - 1.0, 2.0, 2.0, khex, edge="none")
                T(cv, kx + 2.5, ky, klab, fontsize=S.FS_TICK)

        src(panel="b", category=title, **extra)


# ------------------------------------------------------------------ d: UpSet over ALL 77.9 M quality failures (Option A)
def panel_d(cv, top: float) -> None:
    fb = json.loads((ROOT / "outputs/natcomms_v15/optionA_census.json").read_text())
    tot = fb["failed_total"]
    filters = [
        ("consensus", "Consensus below high", fb["fail_consensus"]),
        ("plddt",     "Mean pLDDT ≤ 70",      fb["fail_plddt"]),
        ("globular",  "Not globular",         fb["fail_globularity"]),
    ]
    combos = []
    for k, v in fb["combos"].items():
        bits = {name: flag == "1" for name, flag in re.findall(r"([a-z]+)([01])", k)}
        combos.append((bits, v))
    combos.sort(key=lambda c: -c[1])
    assert sum(v for _, v in combos) == tot

    x0, lab_w, pitch, bar_h, row = 67.0, 31.0, 7.2, 20.5, 3.8
    mx = x0 + lab_w
    T(cv, x0, top + 1.4, f"Why {tot / 1e6:.1f} M domains fail the quality filters", fontweight="bold")
    base = top + 8.0 + bar_h
    vmax = combos[0][1]

    for j, (bits, v) in enumerate(combos):
        cx = mx + (j + 0.5) * pitch
        hgt = bar_h * v / vmax
        C.rect(cv, cx - 2.2, base - hgt, 4.4, hgt, FC.GREY_DARK, edge="none")
        T(cv, cx, base - hgt - 1.6, f"{v / 1e6:.1f}", ha="center")
        for i, (key, _, _) in enumerate(filters):
            yy = base + 3.4 + i * row
            on = bits[key]
            if on:
                cv.scatter([cx], [yy], s=15, facecolor=INK, edgecolor=INK, lw=0.5, zorder=4, clip_on=False)
            else:
                cv.scatter([cx], [yy], s=11, facecolor="white", edgecolor=FC.GREY_LIGHT, lw=0.75, zorder=4, clip_on=False)
        on_rows = [i for i, (key, _, _) in enumerate(filters) if bits[key]]
        if len(on_rows) > 1:
            cv.plot([cx, cx], [base + 3.4 + min(on_rows) * row, base + 3.4 + max(on_rows) * row], color=INK, lw=0.9, zorder=3)
        src(panel="d", consensus_fails=bits["consensus"], plddt_fails=bits["plddt"], globularity_fails=bits["globular"],
            domains=int(v), share=round(v / tot, 4))

    for i, (key, name, n) in enumerate(filters):
        yy = base + 3.4 + i * row
        T(cv, mx - 1.6, yy, name, ha="right")
        T(cv, mx + len(combos) * pitch + 1.6, yy, f"{n / 1e6:.1f} M ({100 * n / tot:.0f}%)")
        src(panel="d", filter=name, domains_failing=int(n), share=round(n / tot, 4))

    cv.plot([mx, mx + len(combos) * pitch], [base, base], color=FC.MUTED, lw=0.6)
    T(cv, mx - 1.6, base - bar_h / 2, "Domains (M)", ha="right")
    T(cv, mx + len(combos) * pitch + 1.6, base - 0.6, "per filter")


def build() -> None:
    fig, cv = C.new_fig(HEIGHT)
    S.letter(fig, 0.5, 1.0, "a")
    panel_a(cv, 2.0)

    r2 = 74.0
    S.letter(fig, 0.5, r2, "b")
    panel_b(fig, cv, r2 + 1.0)

    r3 = 127.0
    S.letter(fig, 0.5, r3, "c")
    N11.panel_c(fig, cv, r3 + 1.0)
    S.letter(fig, 63.0, r3, "d")
    panel_d(cv, r3 + 1.0)

    issues = C.save(fig, STEM, SOURCE)
    print(f"Wrote {S.MS_FIGS / STEM}.{{pdf,png,svg}}; audit issues: {len(issues)}", issues[:10])


if __name__ == "__main__":
    build()
