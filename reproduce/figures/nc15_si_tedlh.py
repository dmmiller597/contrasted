#!/usr/bin/env python3
"""Generate the v15 TEDLH profile evaluation outputs replacing Section-3 Gene3D:

  1. _contrasted-manuscript/resources/generated/natcomms_v15_tab_tedlh_topo.tex
     Within-topology TEDLH superfamily agreement table for gated ContrasTED-only
     domains (n = 529), stratified by CATH v4.4 topology size (1, 2-4, 5-19,
     >=20, >=2, All), matching natcomms_v4_table_topology_body.tex exactly.

  2. _contrasted-manuscript/resources/generated/natcomms_v15_tedlh_stats.tex
     Letter-only LaTeX number macros for both ContrasTED-only (co_tonly, n = 529
     gated / 1,000 sampled) and ContrasTED + Foldseek T (chft_tonly, n = 679
     gated / 1,000 sampled), plus cross-support and distance-band summaries.

  3. _contrasted-manuscript/figures/nc15/nc15_figS_tedlh.{pdf,png}
     New Supplementary Fig. 6 (180 mm x 68 mm, three clean side-by-side panels):
       a. Orthogonal support (TEDLH profiles + exhaustive Foldseek) 100%-stacked
          horizontal bars for ContrasTED + Foldseek T and ContrasTED only.
       b. Graded TEDLH superfamily agreement (%) across ContrasTED cosine
          distance bands with 95% protein-bootstrap CIs.
       c. Within-topology TEDLH superfamily agreement (%) for ContrasTED only
          versus the largest-superfamily-in-fold baseline across topology-size
          strata with 95% protein-bootstrap CIs.

Run:
    MPLCONFIGDIR=/tmp/mpl_cache .venv/bin/python analysis/natcomms_v15/nc15_si_tedlh.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "reproduce", ROOT / "reproduce/_compat/analysis/natcomms_v2"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from reproduce._compat.analysis.natcomms_v2 import style_nc2 as S  # noqa: E402
from figs import colors as FC  # noqa: E402

PROFILE_ARM = ROOT / "outputs/natcomms_v7/e2/profile_arm.tsv"
E2_SUMMARY = ROOT / "outputs/natcomms_v7/e2/e2_summary.tsv"
PAIRS = ROOT / "outputs/natcomms_v2/midnight/pairs_annotated.tsv"
CATH_LIST = ROOT / "data/cath-domain-sf-list-c123-v4_4.txt"

GEN_DIR = ROOT / "_contrasted-manuscript/resources/generated"
FIG_DIR = ROOT / "_contrasted-manuscript/figures/nc15"
TAB_OUT = GEN_DIR / "natcomms_v15_tab_tedlh_topo.tex"
STATS_OUT = GEN_DIR / "natcomms_v15_tedlh_stats.tex"
FIG_STEM = "nc15_figS_tedlh"

N_BOOT = 2000
SEED = 42

TOPO_STRATA = (
    ("1", "1", lambda n: n == 1),
    ("2-4", "2--4", lambda n: (n >= 2) & (n <= 4)),
    ("5-19", "5--19", lambda n: (n >= 5) & (n <= 19)),
    (">=20", r"$\ge 20$", lambda n: n >= 20),
    (">=2", r"$\ge 2$", lambda n: n >= 2),
    ("all", "All", lambda n: pd.Series(True, index=n.index)),
)

DIST_BANDS = (
    ("<=0.10", "≤0.10", lambda d: d <= 0.10),
    ("0.10-0.15", "0.10–\n0.15", lambda d: (d > 0.10) & (d <= 0.15)),
    ("0.15-0.20", "0.15–\n0.20", lambda d: (d > 0.15) & (d <= 0.20)),
    ("0.20-0.25", "0.20–\n0.25", lambda d: (d > 0.20) & (d <= 0.25)),
)


# ---------------------------------------------------------------------------
# Formatting helpers (matching analysis/tables/natcomms_v4_macros.py)
# ---------------------------------------------------------------------------
def pct(x: float, nd: int = 1) -> str:
    return f"{100.0 * x:.{nd}f}"


def count(n: int | float) -> str:
    return f"{int(round(n)):,}".replace(",", "{,}")


def minus_pp(x: float, nd: int = 1) -> str:
    val = 100.0 * x
    # Avoid "-0.0" from floating-point rounding
    if abs(val) < 0.5 * 10 ** (-nd):
        val = 0.0
    return (r"\ensuremath{-}" if val < 0 else "") + f"{abs(val):.{nd}f}"


def interval_pct(val: float, lo: float, hi: float) -> str:
    return f"{pct(val)} [{pct(lo)}, {pct(hi)}]"


def interval_pp(val: float, lo: float, hi: float) -> str:
    return f"{minus_pp(val)} [{minus_pp(lo)}, {minus_pp(hi)}]"


# ---------------------------------------------------------------------------
# Data loading & CATH v4.4 topology annotation (identical to e1_analogue_discrimination.py)
# ---------------------------------------------------------------------------
def load_cath_topology_table() -> tuple[dict[str, int], dict[str, str]]:
    """Return (n_sf_per_topology, largest_sf_per_topology) from CATH v4.4 C1-3 domain list.

    Exact definition from analysis/natcomms_v4/e1_analogue_discrimination.py:
    largest superfamily per topology = most CATH v4.4 domains; ties broken by
    lexicographically smallest CATH superfamily code.
    """
    cath = pd.read_csv(CATH_LIST, sep=r"\s+", header=None, names=["dom", "sf"], dtype=str)
    sf_n = cath.groupby("sf").size().rename("n_dom").reset_index()
    sf_n["topology"] = sf_n["sf"].str.split(".").str[:3].str.join(".")
    srt = sf_n.sort_values(["topology", "n_dom", "sf"], ascending=[True, False, True])
    largest = srt.groupby("topology").first()["sf"].to_dict()
    n_sf = sf_n.groupby("topology").size().to_dict()
    return n_sf, largest


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and join profile_arm.tsv with pairs_annotated.tsv and CATH v4.4 topology metadata."""
    prof = pd.read_csv(PROFILE_ARM, sep="\t", dtype=str, keep_default_na=False)
    pairs = pd.read_csv(
        PAIRS,
        sep="\t",
        usecols=["domain", "accession", "class", "contrasted_h", "distance"],
        dtype=str,
        keep_default_na=False,
    )
    df = prof.merge(pairs, on="domain", how="left", suffixes=("", "_pairs"), validate="1:1")
    assert len(df) == 2000, f"expected 2,000 rows in profile_arm.tsv, got {len(df)}"
    assert df["accession"].notna().all() and (df["accession"] != "").all(), "missing accession after join"
    assert (df["class"] == df["class_pairs"]).all(), "class mismatch between profile_arm and pairs_annotated"
    assert (df["sf"] == df["contrasted_h"]).all(), "SF mismatch between profile_arm and pairs_annotated"

    df["distance"] = pd.to_numeric(df["distance"], errors="raise")
    n_sf, largest = load_cath_topology_table()

    df["c_topo"] = df["sf"].str.split(".").str[:3].str.join(".")
    df["c_nsf"] = df["c_topo"].map(n_sf).fillna(0).astype(int)
    assert (df["c_nsf"] > 0).all(), "unmapped CATH v4.4 topology encountered"
    df["largest_sf"] = df["c_topo"].map(largest).fillna("")
    assert (df["largest_sf"] != "").all(), "missing largest SF for topology"

    df["gated"] = df["tier"].isin(("gate_same_sf", "gate_other_sf"))
    df["c_ok"] = (df["sf"] == df["top_sf"]).astype(int)
    df["b1_ok"] = (df["largest_sf"] == df["top_sf"]).astype(int)
    df["one"] = 1

    gated = df[df["gated"]].copy()
    assert ((gated["tier"] == "gate_same_sf") == (gated["c_ok"] == 1)).all()
    assert len(gated[gated["class"] == "co_tonly"]) == 529
    assert len(gated[gated["class"] == "chft_tonly"]) == 679

    e2 = pd.read_csv(E2_SUMMARY, sep="\t")
    return df, e2


# ---------------------------------------------------------------------------
# Protein-level bootstrap (2,000 resamples over `accession`, seed 42)
# ---------------------------------------------------------------------------
def protein_bootstrap(df: pd.DataFrame, seed: int = SEED, n_boot: int = N_BOOT) -> dict:
    """Paired protein-cluster percentile bootstrap for ContrasTED and largest-SF agreement."""
    grp = df.groupby("accession", sort=True)[["c_ok", "b1_ok", "one"]].sum()
    c_arr = grp["c_ok"].to_numpy(float)
    b_arr = grp["b1_ok"].to_numpy(float)
    n_arr = grp["one"].to_numpy(float)
    n_prot = len(grp)
    n_dom = int(n_arr.sum())
    assert n_prot > 0 and n_dom > 0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_prot, size=(n_boot, n_prot))
    den = n_arr[idx].sum(axis=1)
    c_bs = c_arr[idx].sum(axis=1) / den
    b_bs = b_arr[idx].sum(axis=1) / den
    d_bs = c_bs - b_bs

    c_pt = float(c_arr.sum() / n_arr.sum())
    b_pt = float(b_arr.sum() / n_arr.sum())
    d_pt = c_pt - b_pt

    c_lo, c_hi = (float(v) for v in np.quantile(c_bs, [0.025, 0.975]))
    b_lo, b_hi = (float(v) for v in np.quantile(b_bs, [0.025, 0.975]))
    d_lo, d_hi = (float(v) for v in np.quantile(d_bs, [0.025, 0.975]))

    return {
        "n": n_dom,
        "n_prot": n_prot,
        "k_same": int(c_arr.sum()),
        "k_other": int(n_dom - c_arr.sum()),
        "c": (c_pt, c_lo, c_hi),
        "b": (b_pt, b_lo, b_hi),
        "d": (d_pt, d_lo, d_hi),
    }


def compute_topology_strata(gated: pd.DataFrame, cls: str) -> dict[str, dict]:
    sub_cls = gated[gated["class"] == cls]
    out: dict[str, dict] = {}
    for key, _, mask_fn in TOPO_STRATA:
        sub = sub_cls[mask_fn(sub_cls["c_nsf"])]
        out[key] = protein_bootstrap(sub, seed=SEED, n_boot=N_BOOT)
    assert out["1"]["d"] == (0.0, 0.0, 0.0), "single-SF topology difference must be identically zero"
    return out


def compute_distance_bands(gated: pd.DataFrame, cls: str) -> dict[str, dict]:
    sub_cls = gated[gated["class"] == cls]
    out: dict[str, dict] = {}
    total_n = 0
    for key, _, mask_fn in DIST_BANDS:
        sub = sub_cls[mask_fn(sub_cls["distance"])]
        out[key] = protein_bootstrap(sub, seed=SEED, n_boot=N_BOOT)
        total_n += out[key]["n"]
    assert total_n == len(sub_cls), f"distance bands did not partition {cls}: {total_n} != {len(sub_cls)}"
    return out


# ---------------------------------------------------------------------------
# Outputs 1 & 2: LaTeX table body and letter-only macros
# ---------------------------------------------------------------------------
def write_latex_table(co_topo: dict[str, dict]) -> str:
    lines = ["% Generated by analysis/natcomms_v15/nc15_si_tedlh.py. Do not edit by hand."]
    for key, tex_label, _ in TOPO_STRATA:
        st = co_topo[key]
        c_pt, c_lo, c_hi = st["c"]
        b_pt = st["b"][0]
        d_pt, d_lo, d_hi = st["d"]
        row = " & ".join(
            [
                tex_label,
                count(st["n"]),
                interval_pct(c_pt, c_lo, c_hi),
                pct(b_pt),
                interval_pp(d_pt, d_lo, d_hi),
            ]
        )
        lines.append(row + r" \\")
    text = "\n".join(lines) + "\n"
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    TAB_OUT.write_text(text)
    print(f"Wrote {TAB_OUT}")
    return text


def write_latex_macros(
    co_topo: dict[str, dict],
    chft_topo: dict[str, dict],
    co_dist: dict[str, dict],
    chft_dist: dict[str, dict],
    e2: pd.DataFrame,
) -> str:
    def cross_map(cls: str) -> dict[str, float]:
        sub = e2[(e2["class"] == cls) & (e2["subset"] == "globular_like") & (e2["arm"] == "cross")]
        return dict(zip(sub["tier"], sub["share"].astype(float)))

    co_x = cross_map("co_tonly")
    chft_x = cross_map("chft_tonly")
    co_sup = co_x["both"] + co_x["structure_only"] + co_x["profile_only"]
    chft_sup = chft_x["both"] + chft_x["structure_only"] + chft_x["profile_only"]

    macros: list[tuple[str, str, str]] = []

    def add(section: str, **kv: str) -> None:
        for name, val in kv.items():
            if not name.isalpha():
                raise ValueError(f"LaTeX macro name must contain letters only (no digits): {name}")
            macros.append((section, name, str(val)))

    add(
        "Orthogonal cross-support on 1,000 sampled globular-like domains per class (outputs/natcomms_v7/e2/e2_summary.tsv)",
        VxvTedlhSampleN=count(1000),
        VxvTedlhCoCrossPct=pct(co_sup),
        VxvTedlhCoBothPct=pct(co_x["both"]),
        VxvTedlhCoStructPct=pct(co_x["structure_only"]),
        VxvTedlhCoProfPct=pct(co_x["profile_only"]),
        VxvTedlhCoNeitherPct=pct(co_x["neither"]),
        VxvTedlhChftCrossPct=pct(chft_sup),
        VxvTedlhChftBothPct=pct(chft_x["both"]),
        VxvTedlhChftStructPct=pct(chft_x["structure_only"]),
        VxvTedlhChftProfPct=pct(chft_x["profile_only"]),
        VxvTedlhChftNeitherPct=pct(chft_x["neither"]),
    )

    co_all, co_s, co_m, co_cr = co_topo["all"], co_topo["1"], co_topo[">=2"], co_topo[">=20"]
    add(
        "ContrasTED-only gated TEDLH profile agreement and within-topology baseline (profile_arm.tsv + CATH v4.4; 2,000 protein bootstraps, seed 42)",
        VxvTedlhCoN=count(co_all["n"]),
        VxvTedlhCoSameN=count(co_all["k_same"]),
        VxvTedlhCoOtherN=count(co_all["k_other"]),
        VxvTedlhCoAgree=pct(co_all["c"][0]),
        VxvTedlhCoAgreeLo=pct(co_all["c"][1]),
        VxvTedlhCoAgreeHi=pct(co_all["c"][2]),
        VxvTedlhCoBase=pct(co_all["b"][0]),
        VxvTedlhCoDiff=minus_pp(co_all["d"][0]),
        VxvTedlhCoDiffLo=minus_pp(co_all["d"][1]),
        VxvTedlhCoDiffHi=minus_pp(co_all["d"][2]),
        VxvTedlhCoSingleN=count(co_s["n"]),
        VxvTedlhCoSingleAgree=pct(co_s["c"][0]),
        VxvTedlhCoMultiN=count(co_m["n"]),
        VxvTedlhCoMultiAgree=pct(co_m["c"][0]),
        VxvTedlhCoMultiAgreeLo=pct(co_m["c"][1]),
        VxvTedlhCoMultiAgreeHi=pct(co_m["c"][2]),
        VxvTedlhCoMultiBase=pct(co_m["b"][0]),
        VxvTedlhCoMultiDiff=minus_pp(co_m["d"][0]),
        VxvTedlhCoMultiDiffLo=minus_pp(co_m["d"][1]),
        VxvTedlhCoMultiDiffHi=minus_pp(co_m["d"][2]),
        VxvTedlhCoCrowdedN=count(co_cr["n"]),
        VxvTedlhCoCrowdedAgree=pct(co_cr["c"][0]),
        VxvTedlhCoCrowdedAgreeLo=pct(co_cr["c"][1]),
        VxvTedlhCoCrowdedAgreeHi=pct(co_cr["c"][2]),
        VxvTedlhCoCrowdedBase=pct(co_cr["b"][0]),
        VxvTedlhCoCrowdedDiff=minus_pp(co_cr["d"][0]),
        VxvTedlhCoCrowdedDiffLo=minus_pp(co_cr["d"][1]),
        VxvTedlhCoCrowdedDiffHi=minus_pp(co_cr["d"][2]),
    )

    ch_all, ch_m, ch_cr = chft_topo["all"], chft_topo[">=2"], chft_topo[">=20"]
    add(
        "ContrasTED + Foldseek T gated TEDLH profile agreement and within-topology baseline",
        VxvTedlhChftN=count(ch_all["n"]),
        VxvTedlhChftSameN=count(ch_all["k_same"]),
        VxvTedlhChftOtherN=count(ch_all["k_other"]),
        VxvTedlhChftAgree=pct(ch_all["c"][0]),
        VxvTedlhChftAgreeLo=pct(ch_all["c"][1]),
        VxvTedlhChftAgreeHi=pct(ch_all["c"][2]),
        VxvTedlhChftBase=pct(ch_all["b"][0]),
        VxvTedlhChftDiff=minus_pp(ch_all["d"][0]),
        VxvTedlhChftDiffLo=minus_pp(ch_all["d"][1]),
        VxvTedlhChftDiffHi=minus_pp(ch_all["d"][2]),
        VxvTedlhChftMultiN=count(ch_m["n"]),
        VxvTedlhChftMultiAgree=pct(ch_m["c"][0]),
        VxvTedlhChftMultiAgreeLo=pct(ch_m["c"][1]),
        VxvTedlhChftMultiAgreeHi=pct(ch_m["c"][2]),
        VxvTedlhChftMultiBase=pct(ch_m["b"][0]),
        VxvTedlhChftMultiDiff=minus_pp(ch_m["d"][0]),
        VxvTedlhChftCrowdedN=count(ch_cr["n"]),
        VxvTedlhChftCrowdedAgree=pct(ch_cr["c"][0]),
        VxvTedlhChftCrowdedBase=pct(ch_cr["b"][0]),
        VxvTedlhChftCrowdedDiff=minus_pp(ch_cr["d"][0]),
    )

    add(
        "Graded TEDLH superfamily agreement across ContrasTED cosine distance bands (<=0.10 vs 0.20-0.25)",
        VxvTedlhCoNearN=count(co_dist["<=0.10"]["n"]),
        VxvTedlhCoNearAgree=pct(co_dist["<=0.10"]["c"][0]),
        VxvTedlhCoFarN=count(co_dist["0.20-0.25"]["n"]),
        VxvTedlhCoFarAgree=pct(co_dist["0.20-0.25"]["c"][0]),
        VxvTedlhCoFarAgreeLo=pct(co_dist["0.20-0.25"]["c"][1]),
        VxvTedlhCoFarAgreeHi=pct(co_dist["0.20-0.25"]["c"][2]),
        VxvTedlhChftNearN=count(chft_dist["<=0.10"]["n"]),
        VxvTedlhChftNearAgree=pct(chft_dist["<=0.10"]["c"][0]),
        VxvTedlhChftFarN=count(chft_dist["0.20-0.25"]["n"]),
        VxvTedlhChftFarAgree=pct(chft_dist["0.20-0.25"]["c"][0]),
        VxvTedlhChftFarAgreeLo=pct(chft_dist["0.20-0.25"]["c"][1]),
        VxvTedlhChftFarAgreeHi=pct(chft_dist["0.20-0.25"]["c"][2]),
    )

    lines = ["% Generated by analysis/natcomms_v15/nc15_si_tedlh.py. Do not edit by hand."]
    seen: set[str] = set()
    cur_sec = None
    for sec, name, val in macros:
        assert name not in seen, f"duplicate macro {name}"
        seen.add(name)
        if sec != cur_sec:
            lines.extend(["", f"% {sec}"])
            cur_sec = sec
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    text = "\n".join(lines) + "\n"
    STATS_OUT.write_text(text)
    print(f"Wrote {STATS_OUT} ({len(macros)} macros)")
    return text


# ---------------------------------------------------------------------------
# Output 3: Supplementary Fig. 6 (nc15_figS_tedlh.{pdf,png})
# ---------------------------------------------------------------------------
def style_open_ax(ax: plt.Axes, grid_axis: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(FC.INK)
        ax.spines[sp].set_linewidth(0.6)
    ax.tick_params(colors=FC.INK, labelsize=6.8, length=2.4, width=0.6, pad=2.0)
    ax.xaxis.label.set_color(FC.INK)
    ax.yaxis.label.set_color(FC.INK)
    if grid_axis:
        ax.grid(axis=grid_axis, color=FC.GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def build_figure(
    co_topo: dict[str, dict],
    chft_topo: dict[str, dict],
    co_dist: dict[str, dict],
    chft_dist: dict[str, dict],
    e2: pd.DataFrame,
) -> None:
    S.init()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "legend.fontsize": 6.4,
            "text.color": FC.INK,
            "axes.labelcolor": FC.INK,
            "xtick.color": FC.INK,
            "ytick.color": FC.INK,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    W, H = 180.0, 68.0
    fig = S.new_figure(H, W)

    # Full-figure mm canvas for panel letters & titles (zero grey text: all FC.INK)
    cv = fig.add_axes((0, 0, 1, 1))
    cv.set_xlim(0, W)
    cv.set_ylim(H, 0)
    cv.axis("off")
    cv.set_zorder(0)

    def header(x_letter: float, letter: str, title: str) -> None:
        cv.text(x_letter, 2.2, letter, fontsize=9.0, fontweight="bold", color=FC.INK, va="top", ha="left")
        cv.text(x_letter + 4.3, 2.5, title, fontsize=7.5, fontweight="bold", color=FC.INK, va="top", ha="left")

    # Shared vertical axes band: top = 11.5 mm, height = 40.0 mm -> bottom spine at y = 51.5 mm
    AX_TOP = 11.5
    AX_H = 40.0

    # -----------------------------------------------------------------------
    # Panel a: Orthogonal support (100%-stacked horizontal bars)
    # -----------------------------------------------------------------------
    header(1.5, "a", "Orthogonal support")
    ax_a = S.axes_mm(fig, 3.5, AX_TOP, 58.0, AX_H)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.spines["left"].set_visible(False)
    ax_a.spines["bottom"].set_color(FC.INK)
    ax_a.spines["bottom"].set_linewidth(0.6)
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 10.2)
    ax_a.set_yticks([])
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.tick_params(axis="x", colors=FC.INK, labelsize=6.6, length=2.4, width=0.6, pad=2.0)
    ax_a.set_xlabel("Share of globular-like domains (%)", fontsize=7.2, color=FC.INK, labelpad=3.2)
    ax_a.grid(axis="x", color=FC.GRID, linewidth=0.5)
    ax_a.set_axisbelow(True)

    cats = (
        ("both", "Both", FC.NAVY, "white"),
        ("structure_only", "Structure only", FC.SKY, FC.INK),
        ("profile_only", "TEDLH profile only", FC.GOLD, FC.INK),
        ("neither", "Neither", FC.GREY_LIGHT, FC.INK),
    )

    # Compact 2x2 legend cleanly at the top of Panel a (row-major: Both | Structure only / TEDLH profile only | Neither)
    cat_map = {k: (lab, col) for k, lab, col, _ in cats}
    leg_order = ("both", "profile_only", "structure_only", "neither")
    handles = [Patch(facecolor=cat_map[k][1], edgecolor="none", label=cat_map[k][0]) for k in leg_order]
    ax_a.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.05),
        ncol=2,
        frameon=False,
        fontsize=6.2,
        labelcolor=FC.INK,
        handlelength=0.95,
        handleheight=0.75,
        handletextpad=0.4,
        columnspacing=1.0,
        borderpad=0.0,
        borderaxespad=0.0,
    )

    def get_cross(cls: str) -> dict[str, float]:
        sub = e2[(e2["class"] == cls) & (e2["subset"] == "globular_like") & (e2["arm"] == "cross")]
        return {r.tier: 100.0 * float(r.share) for r in sub.itertuples(index=False)}

    bars_spec = (
        ("chft_tonly", "ContrasTED + Foldseek T (n = 1,000)", 5.45),
        ("co_tonly", "ContrasTED only (n = 1,000)", 1.15),
    )
    bar_h = 1.65

    for cls, row_label, y_bot in bars_spec:
        vals = get_cross(cls)
        sup_total = vals["both"] + vals["structure_only"] + vals["profile_only"]
        # Row title left-aligned and total supported right-aligned above bar
        ax_a.text(0.0, y_bot + bar_h + 0.30, row_label, ha="left", va="bottom", fontsize=6.15, color=FC.INK)
        ax_a.text(
            100.0,
            y_bot + bar_h + 0.30,
            f"{sup_total:.1f}% supported",
            ha="right",
            va="bottom",
            fontsize=6.15,
            fontweight="bold",
            color=FC.INK,
        )

        left = 0.0
        for key, _, face, txt_col in cats:
            w_seg = vals[key]
            ax_a.add_patch(
                Rectangle(
                    (left, y_bot),
                    w_seg,
                    bar_h,
                    facecolor=face,
                    edgecolor="white",
                    linewidth=0.5,
                    zorder=3,
                )
            )
            mid = left + 0.5 * w_seg
            if w_seg >= 12.0:
                ax_a.text(
                    mid,
                    y_bot + 0.5 * bar_h,
                    f"{w_seg:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=6.2,
                    fontweight="bold",
                    color=txt_col,
                    zorder=4,
                )
            elif cls == "chft_tonly" and key == "profile_only":
                # Subtle leader below narrow 4.2% TEDLH-only segment on top bar
                ax_a.plot([mid, mid - 3.0], [y_bot - 0.08, y_bot - 0.58], color=FC.INK, lw=0.55, zorder=4)
                ax_a.text(
                    mid - 3.6,
                    y_bot - 0.62,
                    f"{w_seg:.1f}%",
                    ha="right",
                    va="center",
                    fontsize=6.0,
                    fontweight="bold",
                    color=FC.INK,
                    zorder=4,
                )
            left += w_seg

    # -----------------------------------------------------------------------
    # Panel b: Graded TEDLH superfamily agreement across distance bands
    # -----------------------------------------------------------------------
    header(65.5, "b", "TEDLH agreement by distance")
    ax_b = S.axes_mm(fig, 77.5, AX_TOP, 43.5, AX_H)
    style_open_ax(ax_b, grid_axis="y")

    xb = np.arange(len(DIST_BANDS), dtype=float)
    dx_b = 0.08
    series_b = (
        ("chft_tonly", chft_dist, f"ContrasTED + Foldseek T (n = {chft_topo['all']['n']})", FC.SKY_DARK, "s", -dx_b),
        ("co_tonly", co_dist, f"ContrasTED only (n = {co_topo['all']['n']})", FC.NAVY, "o", +dx_b),
    )

    for _, dmap, label, col, marker, dx in series_b:
        ys = np.array([100.0 * dmap[k]["c"][0] for k, *_ in DIST_BANDS])
        y_lo = np.array([100.0 * dmap[k]["c"][1] for k, *_ in DIST_BANDS])
        y_hi = np.array([100.0 * dmap[k]["c"][2] for k, *_ in DIST_BANDS])
        yerr = np.vstack([np.maximum(0.0, ys - y_lo), np.maximum(0.0, y_hi - ys)])
        ax_b.errorbar(
            xb + dx,
            ys,
            yerr=yerr,
            fmt=marker + "-",
            color=col,
            mfc=col,
            mec=col,
            ms=4.3,
            lw=1.15,
            elinewidth=0.95,
            capsize=0.0,
            label=label,
            zorder=4,
        )

    ax_b.set_xlim(-0.45, len(DIST_BANDS) - 0.55)
    ax_b.set_ylim(84.0, 101.8)
    ax_b.set_yticks([85, 90, 95, 100])
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lab for _, lab, _ in DIST_BANDS], fontsize=6.5, color=FC.INK)
    ax_b.set_ylabel("TEDLH superfamily agreement (%)", fontsize=7.2, color=FC.INK, labelpad=2.5)
    ax_b.set_xlabel("ContrasTED cosine distance", fontsize=7.2, color=FC.INK, labelpad=3.2)
    ax_b.legend(
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        frameon=False,
        fontsize=6.0,
        labelcolor=FC.INK,
        handlelength=1.25,
        handletextpad=0.35,
        labelspacing=0.32,
        borderpad=0.2,
    )

    # -----------------------------------------------------------------------
    # Panel c: Within-topology TEDLH agreement vs largest-SF-in-fold baseline
    # -----------------------------------------------------------------------
    header(125.5, "c", "Within-fold superfamily choice")
    ax_c = S.axes_mm(fig, 137.0, AX_TOP, 41.0, AX_H)
    style_open_ax(ax_c, grid_axis="y")

    c_keys = ("1", "2-4", "5-19", ">=20")
    c_labels = (
        f"1\n({co_topo['1']['n']})",
        f"2–4\n({co_topo['2-4']['n']})",
        f"5–19\n({co_topo['5-19']['n']})",
        f"≥ 20\n({co_topo['>=20']['n']})",
    )
    xc = np.arange(len(c_keys), dtype=float)
    dx_c = 0.08

    co_y = np.array([100.0 * co_topo[k]["c"][0] for k in c_keys])
    co_lo = np.array([100.0 * co_topo[k]["c"][1] for k in c_keys])
    co_hi = np.array([100.0 * co_topo[k]["c"][2] for k in c_keys])
    co_err = np.vstack([np.maximum(0.0, co_y - co_lo), np.maximum(0.0, co_hi - co_y)])

    bs_y = np.array([100.0 * co_topo[k]["b"][0] for k in c_keys])
    bs_lo = np.array([100.0 * co_topo[k]["b"][1] for k in c_keys])
    bs_hi = np.array([100.0 * co_topo[k]["b"][2] for k in c_keys])
    bs_err = np.vstack([np.maximum(0.0, bs_y - bs_lo), np.maximum(0.0, bs_hi - bs_y)])

    # ContrasTED only: filled NAVY circles + solid line (first in legend)
    ax_c.errorbar(
        xc - dx_c,
        co_y,
        yerr=co_err,
        fmt="o-",
        color=FC.NAVY,
        ecolor=FC.NAVY,
        mfc=FC.NAVY,
        mec=FC.NAVY,
        ms=4.5,
        lw=1.2,
        elinewidth=0.95,
        capsize=0.0,
        label=f"ContrasTED only (n = {co_topo['all']['n']})",
        zorder=4,
    )
    # Baseline: open circles (GREY_LIGHT fill with INK edge) + dashed line
    ax_c.errorbar(
        xc + dx_c,
        bs_y,
        yerr=bs_err,
        fmt="o--",
        color=FC.GREY_DARK,
        ecolor=FC.GREY,
        mfc=FC.GREY_LIGHT,
        mec=FC.INK,
        mew=0.85,
        ms=4.3,
        lw=0.95,
        elinewidth=0.9,
        capsize=0.0,
        label="Largest superfamily in fold",
        zorder=3,
    )

    # Clean vertical gap cue at crowded topologies (>=20 SFs), placed in open upper triangle
    diff_crowded = 100.0 * co_topo[">=20"]["d"][0]
    ax_c.annotate(
        "",
        xy=(3.0, co_y[3] - 4.5),
        xytext=(3.0, bs_y[3] + 7.5),
        arrowprops=dict(arrowstyle="<->", color=FC.INK, lw=0.65, shrinkA=0, shrinkB=0),
        zorder=3,
    )
    ax_c.text(
        2.90,
        78.0,
        f"+{diff_crowded:.1f} pp",
        ha="right",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=FC.INK,
        zorder=5,
    )

    ax_c.set_xlim(-0.45, len(c_keys) - 0.55)
    ax_c.set_ylim(0.0, 108.0)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(c_labels, fontsize=6.5, color=FC.INK)
    ax_c.set_ylabel("TEDLH agreement (%)", fontsize=7.2, color=FC.INK, labelpad=2.5)
    ax_c.set_xlabel("Superfamilies in CATH topology", fontsize=7.2, color=FC.INK, labelpad=3.2)
    ax_c.legend(
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        frameon=False,
        fontsize=6.0,
        labelcolor=FC.INK,
        handlelength=1.25,
        handletextpad=0.35,
        labelspacing=0.32,
        borderpad=0.2,
    )

    # Align all three x-axis titles onto the exact same horizontal baseline
    # (all three axes share AX_TOP and AX_H, so identical axes-fraction y aligns them exactly)
    for ax in (ax_a, ax_b, ax_c):
        ax.xaxis.set_label_coords(0.5, -0.245)

    # Audit for text overlaps or out-of-canvas clipping
    issues = S.audit(fig, min_pt=6.0)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(FIG_DIR / f"{FIG_STEM}{ext}", dpi=300)
    plt.close(fig)
    print(f"Wrote {FIG_DIR / FIG_STEM}.{{pdf,png}}; audit issues: {len(issues)}")
    for iss in issues:
        print("  AUDIT:", iss)


def main() -> None:
    df, e2 = load_data()
    gated = df[df["gated"]].copy()

    co_topo = compute_topology_strata(gated, "co_tonly")
    chft_topo = compute_topology_strata(gated, "chft_tonly")
    co_dist = compute_distance_bands(gated, "co_tonly")
    chft_dist = compute_distance_bands(gated, "chft_tonly")

    tab_tex = write_latex_table(co_topo)
    stats_tex = write_latex_macros(co_topo, chft_topo, co_dist, chft_dist, e2)
    build_figure(co_topo, chft_topo, co_dist, chft_dist, e2)

    print("\n--- natcomms_v15_tab_tedlh_topo.tex ---")
    print(tab_tex.rstrip())
    print("\n--- natcomms_v15_tedlh_stats.tex ---")
    print(stats_tex.rstrip())


if __name__ == "__main__":
    main()
