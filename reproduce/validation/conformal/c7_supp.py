"""Supplementary figure for the conformal cutoff at alpha = 2.5% (domain-weighted absent risk): re-split checks, whole-superfamily check, exchangeability, seeds.

    uv run --frozen --no-sync python analysis/natcomms_v6/conformal/c7_supp.py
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


def hist(ax, x, col, target, xlabel, note):
    ax.hist(100 * x, bins=24, color=col, edgecolor="white", linewidth=0.3)
    ax.axvline(100 * target, color=C.INK, lw=0.7)
    ax.axvline(100 * x.mean(), color=C.INK, lw=0.7, ls=(0, (2, 1.5)))
    S.apply_style(ax, "y")
    ax.set_xlabel(xlabel, labelpad=1.5)
    ax.text(1.0, 1.03, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=S.FS_TICK)


def main() -> None:
    res = json.loads((K.D / "final.json").read_text())
    ch = pd.read_csv(K.D / "final_checks.tsv", sep="\t")
    rs, cv = ch[ch.kind == "resplit"], ch[ch.kind == "sf_cv"]
    a = res["alpha"]
    fig, canvas = C.new_fig(118.0)
    S.letter(fig, 0.5, 1.0, "a")
    ax = S.axes_mm(fig, 14, 8, 44, 32)
    hist(ax, rs["known_wrong"], C.NAVY, a, "Wrong superfamily (%)", f"known, mean {100 * rs.known_wrong.mean():.2f}%")
    ax.set_ylabel("Re-splits", labelpad=1.5)
    S.letter(fig, 62, 1.0, "b")
    ax = S.axes_mm(fig, 74, 8, 44, 32)
    hist(ax, rs["absent_rate"], C.RED, a, "Absent domains assigned (%)", f"random splits, mean {100 * rs.absent_rate.mean():.2f}%")
    S.letter(fig, 122, 1.0, "c")
    ax = S.axes_mm(fig, 134, 8, 44, 32)
    hist(ax, cv["absent_rate"], C.RED, a, "Absent domains assigned (%)", f"superfamilies held out, mean {100 * cv.absent_rate.mean():.2f}%")
    ax.set_xlim(0, 25)
    ax.set_ylabel("Folds", labelpad=1.5)

    S.letter(fig, 0.5, 56.0, "d")
    P, H = K.load_known("prod_s40"), K.load_known("h50")
    ax = S.axes_mm(fig, 14, 62, 50, 40)
    for f, col, ls, lab in ((P[P["split"] == "val"], C.NAVY, "-", "validation (production)"), (P[P["split"] == "test"], C.NAVY, (0, (2, 1.5)), "test (production)"),
                            (H, C.GOLD, "-", "validation + test (H50 model)")):
        x = np.sort(f["d"])
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=col, ls=ls, lw=1.0, label=lab)
    S.apply_style(ax, "y")
    ax.set(xlim=(0, 0.6))
    ax.set_xlabel("Nearest-reference distance", labelpad=1.5)
    ax.set_ylabel("Cumulative share", labelpad=1.5)
    ax.legend(frameon=False, fontsize=S.FS_TICK, loc="lower right", handlelength=1.6)

    S.letter(fig, 76.0, 56.0, "e")
    head = ("Model", "Known", "Absent", "Cutoff", "Recall", "Precision")
    rows = [head]
    for s, lab in (("prod_s40", "Seed 40"), ("prod_s41", "Seed 41"), ("prod_s42", "Seed 42")):
        r = res["seeds"][s]
        rows.append((lab, f"{r['lambda_known']:.3f}", f"{r['lambda_absent']:.3f}", f"{r['lambda']:.3f}", f"{100 * r['coverage']:.1f}%", f"{100 * r['precision']:.1f}%"))
    xs = [82, 100, 116, 132, 148, 164]
    for i, row in enumerate(rows):
        for x, t in zip(xs, row):
            C.T(canvas, x, 64 + i * 6.5, t, weight="bold" if i == 0 else "normal")
    canvas.plot([82, 178], [67.3, 67.3], color=C.GREY, lw=0.5)
    C.T(canvas, 82, 94, "Conformal cutoffs at 2.5% for each error; the absent-superfamily\ncutoff is mapped from the H50 model by matched acceptance of\nknown queries, so all three seeds accept the same 1,153 of 1,542.", color=C.MUTED, va="top", linespacing=1.15)
    C.save(fig, "nc6_figS_conformal", [{"panel": "a-c", **r} for r in ch.head(0).to_dict("records")])


if __name__ == "__main__":
    main()
