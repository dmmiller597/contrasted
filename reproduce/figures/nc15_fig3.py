"""Fig. 3 (v15): Hybrid best-of-both combining nc7_fig3's high-contrast teal/plum 3D structures (3e)
with Option B consistency fixes:
  - 3b: y-axis 'Superfamily accuracy (%)' and Option B method colours (CATHe2 pink, TM-Vec rose) matching Fig. 2a
  - 3d: crisp 1-line header 'Support for ContrasTED-only domains'; navy/sky/gold supported categories + light-grey 'Neither'
  - 3e: teal/plum renders and alignment strips from nc7_fig3

    MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python analysis/natcomms_v15/nc15_fig3.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reproduce/_compat/analysis/natcomms_v2"))
sys.path.insert(0, str(ROOT / "reproduce"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from reproduce._compat.analysis.natcomms_v13 import nc13_fig3 as B13  # noqa: E402
from figs import colors as FC  # noqa: E402

S, F7, N4 = B13.S, B13.F7, B13.N4
P = FC.PAPER
STEM = "nc15_fig3"
S.MS_FIGS = ROOT / "_contrasted-manuscript/figures/nc15"
S.MS_FIGS.mkdir(parents=True, exist_ok=True)


def panel_waffle(cv, x0: float, y0: float) -> list[dict]:
    """Waffle of 100 squares: navy / sky / gold supported, light grey 'Neither', with a crisp 1-line header."""
    s = pd.read_csv(F7.V7 / "e2/e2_summary.tsv", sep="\t")
    s = s[(s["class"] == "co_tonly") & (s["subset"] == "globular_like") & (s["arm"] == "cross")].set_index("tier")
    n = int(s["of"].iloc[0])
    # Header aligned horizontally with panel c's 'Midnight zone' label (r2 + 2.5)
    F7.T(cv, x0, y0 - 7.5, "Support for ContrasTED-only domains", **F7.BOLD)
    cats = (
        ("both", "Structure and profile", P["contrasted"]),
        ("structure_only", "Structure only", P["foldseek"]),
        ("profile_only", "Profile only", FC.GOLD),
        ("neither", "Neither", FC.GREY_LIGHT),
    )
    share = np.array([float(s.loc[k, "share"]) for k, *_ in cats])
    cnt = np.floor(100 * share).astype(int)
    for i in np.argsort(-(100 * share - cnt))[: 100 - cnt.sum()]:
        cnt[i] += 1
    pitch, side = 3.15, 2.65
    cell = np.repeat(np.arange(len(cats)), cnt)
    for i, c in enumerate(cell):
        r, col = divmod(i, 10)
        cv.add_patch(Rectangle((x0 + col * pitch, y0 + r * pitch), side, side, facecolor=cats[c][2], edgecolor="none", zorder=2))
    lx = x0 + 10 * pitch + 3.0
    ys = y0 + 1.2 + np.arange(len(cats)) * 7.4
    for (key, name, face), yy, v in zip(cats, ys, share):
        cv.add_patch(Rectangle((lx, yy - 1.3), 2.6, 2.6, facecolor=face, edgecolor="none"))
        F7.T(cv, lx + 4.2, yy, f"{100*v:.1f}%", **F7.BOLD)
        F7.T(cv, lx + 13.4, yy, name)
    F7.T(cv, lx, y0 + 10 * pitch - 1.0, "Each square is 1% of domains")
    return [{"panel": "d", "cell": k, "share": float(v), "squares": int(c), "n": n} for (k, *_), v, c in zip(cats, share, cnt)]


def build() -> list[str]:
    examples = pd.read_csv(N4.EX / "examples_assets.tsv", sep="\t").sort_values("rank").reset_index(drop=True)
    assert tuple(examples.domain) == N4.PICKS
    S.init()
    pairs = pd.read_csv(F7.MID / "pairs_annotated.tsv", sep="\t", low_memory=False)
    fig = S.new_figure(F7.HEIGHT)
    cv = fig.add_axes((0, 0, 1, 1))
    cv.set_xlim(0, S.WIDTH)
    cv.set_ylim(F7.HEIGHT, 0)
    cv.axis("off")
    cv.set_zorder(0)
    src: list[dict] = []

    S.letter(fig, 0.5, 1, "a")
    src += F7.panel_a(cv, 2.0, 9.0)
    S.letter(fig, 92.0, 1, "b")
    src += B13.panel_detectability(fig, 106.0, 9.0, 46.0, 30.0)

    r2 = 58.0
    S.letter(fig, 0.5, r2, "c")
    src.append(F7.panel_d(fig, cv, 0.0, r2 + 10.0, pairs, examples)["stats"] | {"panel": "c"})
    S.letter(fig, 92.0, r2, "d")
    src += panel_waffle(cv, 98.0, r2 + 10.0)

    r3 = 108.0
    S.letter(fig, 0.5, r3, "e")
    q_lane, r_lane = "#8CCFCB", "#E6A9CC"
    F7.panel_e(fig, r3 + 6.5, examples, q_lane, r_lane)
    F7.panel_e_key(cv, r3 + 1.8, q_lane, r_lane)
    src += examples.assign(panel="e", selection="post hoc").to_dict("records")

    pd.DataFrame(src).to_csv(S.MS_FIGS / f"{STEM}_source.tsv", sep="\t", index=False)
    issues = S.save(fig, STEM)
    print(f"Wrote {S.MS_FIGS / STEM}.{{pdf,png,svg}}; audit issues: {len(issues)}", issues[:5])
    return issues


if __name__ == "__main__":
    build()
