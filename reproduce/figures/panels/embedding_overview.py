"""Embedding overview for the ContrasTED manuscript figures."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from reproduce.figures.panels import common as C  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

S = C.S
STEM = "embedding_overview"
HEIGHT = 186.0
H_AB = 49.0  # old overview (training and assignment schematic), drawn by the shared assembler on its own y-up canvas
A_TOP = 50.0  # figure-mm top of the label-depth panel (c)
LOW_TOP = 102.0  # figure-mm top of the lower row (d, e); local y = 49 maps here


def fy(y: float) -> float:
    return LOW_TOP + (y - 49.0)
SOURCE: list[dict] = []
IDENT = {"co": 73.0, "agreed": 20.2}  # \MidPooledLtTwenty, \MidAgreedLtTwenty (Fig. 3d samples of 40,000 and 20,000 domains)


def src(**kw) -> None:
    SOURCE.append(kw)


def panel_a(ax, info) -> None:
    S.letter(ax.figure, 0.5, A_TOP + 1.0, "c")
    C.T(ax, 4.1, 2.58, "Assigning TED domains to superfamilies", weight="bold", fontsize=S.FS)
    # AFDB -> CATH: the structures being classified, and the hierarchy they are classified into
    DX = 13.5  # ladder shifted right to make room for the database icon
    database(ax, 7.0, 23.4, 8.6, 10.5)
    C.T(ax, 7.0, 32.0, "AFDB", ha="center", weight="bold")
    C.arrow(ax, 12.2, 23.4, 3.4 + DX, 23.4, color=C.INK, lw=0.6)
    # ladder
    names = ["Class", "Architecture", "Topology", "Homologous superfamily"]
    for i, (lab, nm) in enumerate(zip("CATH", names)):
        y = 11 + i * 6.4
        C.rect(ax, 4 + DX, y, 6.2, 5.2, C.GOLD if lab == "H" else C.GREY_L, edge="white")
        C.T(ax, 7.1 + DX, y + 2.7, lab, ha="center", color=C.INK, weight="bold")
        C.T(ax, 12 + DX, y + 2.7, nm)
    BX = 44.0 + DX  # brackets 2 mm right of the longest CATH level name
    ax.plot([BX, BX + 1.7, BX + 1.7, BX], [11.2, 11.2, 29.6, 29.6], color=C.MUTED, lw=0.6, zorder=2)
    C.T(ax, BX + 3.5, 20.4, "same fold", color=C.MUTED)
    ax.plot([BX, BX + 1.7, BX + 1.7, BX], [30.8, 30.8, 36.0, 36.0], color=C.NAVY, lw=0.6, zorder=2)
    C.T(ax, BX + 3.5, 33.4, "common ancestor", color=C.NAVY)
    # ribbons: the TED v1.1 domains without a superfamily (top) -> after ContrasTED (bottom); new superfamily calls in gold
    import matplotlib.patheffects as pe  # noqa: PLC0415

    x0, x1 = 98.0, S.WIDTH - 2.0
    yt, yb, hb = 15.5, 37.0, 6.5  # top bar top, bottom bar top, bar height
    pool = info["pool"]
    k = (x1 - x0) / pool
    fl = info["flows"]
    order = ("T_fs", "T_fc", "none")
    rem = {key: info[key] - fl[key] for key in order}
    cols = {"T_fs": C.SKY, "T_fc": C.MINT, "none": C.RED}
    gold_ink = shade(C.GOLD, 0.45)
    top, x = {}, x0
    for key in order:
        top[key] = x
        C.rect(ax, x, yt, info[key] * k, hb, cols[key])
        x += info[key] * k
    bot, x = {}, x0
    for key in order:
        bot[("gain", key)] = x
        x += fl[key] * k
    gain_w = x - x0
    C.rect(ax, x0, yb, gain_w, hb, C.GOLD)
    for key in order:
        bot[("rem", key)] = x
        C.rect(ax, x, yb, rem[key] * k, hb, cols[key])
        x += rem[key] * k

    def ribbon(xa, xb, wd, face, alpha, z):
        ys = np.linspace(0, 1, 40)
        s_ = ys * ys * (3 - 2 * ys)  # smoothstep: vertical tangents at both bars
        yy = yt + hb + (yb - yt - hb) * ys
        left = xa + (xb - xa) * s_
        ax.fill(np.r_[left, (left + wd)[::-1]], np.r_[yy, yy[::-1]], facecolor=face, alpha=alpha, lw=0, zorder=z)

    for key in order:  # each class: its new superfamily calls leave from the left of its segment
        ribbon(top[key] + fl[key] * k, bot[("rem", key)], rem[key] * k, C.tint(cols[key], 0.35), 0.45, 1)
        ribbon(top[key], bot[("gain", key)], fl[key] * k, C.GOLD, 0.9, 3)
    # top bar
    C.T(ax, x0 - 1.5, yt + hb / 2, "TED v1.1", ha="right", weight="bold")
    for key in order:
        C.T(ax, top[key] + info[key] * k / 2, yt + hb / 2, C.millions(info[key]), ha="center", weight="bold", color="white" if key == "none" else C.INK)
    by = yt - 2.0
    C.bracket(ax, x0 + 0.3, top["none"] - 0.3, by)
    C.T(ax, (x0 + top["none"]) / 2, by - 2.6, "Fold only", ha="center")
    C.bracket(ax, top["none"] + 0.3, x1 - 0.3, by)
    C.T(ax, (top["none"] + x1) / 2, by - 2.6, "No label", ha="center", color=C.RED)
    # what ContrasTED assigns from each class, beside the start of its ribbon
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]
    for key in order:  # first label left of its ribbon (no room inside the narrow Foldseek segment), the others right of theirs
        first = key == order[0]
        C.T(ax, top[key] - 1.0 if first else top[key] + fl[key] * k + 1.4, yt + hb + 1.9, f"+{C.millions(fl[key])}", ha="right" if first else "left",
            weight="bold", color=gold_ink, path_effects=halo, zorder=5)
    # bottom bar
    C.T(ax, x0 - 1.5, yb + hb / 2, "+ ContrasTED", ha="right", weight="bold", color=C.NAVY)
    C.bracket(ax, x0 + 0.3, x0 + gain_w - 0.3, yb + hb + 2.0, up=False)
    C.T(ax, x0, yb + hb + 5.0, f"{C.millions(info['gain'])} additional superfamily assignments", weight="bold", color=gold_ink)
    for key in order:
        src(panel="c", label=key, ted_v11=info[key], to_superfamily=fl[key], remaining=rem[key])
    src(panel="c", label="superfamily gained", domains=info["gain"], pct_of_pool=round(100 * info["gain"] / pool, 2))


def database(ax, x: float, y: float, w: float, h: float) -> None:
    """Database cylinder centred on (x, y) in a y-down mm canvas: pale fill, dark outline, two disk seams."""
    from matplotlib.patches import Ellipse, Rectangle  # noqa: PLC0415

    e = 0.22 * w  # ellipse height
    top, bot = y - h / 2 + e / 2, y + h / 2 - e / 2
    face, edge, lw = "#EEF0F3", C.INK, 0.6
    ax.add_patch(Rectangle((x - w / 2, top), w, bot - top, facecolor=face, edgecolor="none", zorder=2))
    ax.add_patch(Ellipse((x, bot), w, e, facecolor=face, edgecolor=edge, lw=lw, zorder=2))
    ax.add_patch(Rectangle((x - w / 2, top), w, bot - top, facecolor=face, edgecolor="none", zorder=2.1))
    th = np.linspace(0, np.pi, 40)
    for yy in (top + (bot - top) / 3, top + 2 * (bot - top) / 3):  # seams: front half-ellipses
        ax.plot(x + w / 2 * np.cos(th), yy + e / 2 * np.sin(th), color=edge, lw=lw * 0.8, zorder=2.2)
    ax.plot([x - w / 2, x - w / 2], [top, bot], color=edge, lw=lw, zorder=2.2)
    ax.plot([x + w / 2, x + w / 2], [top, bot], color=edge, lw=lw, zorder=2.2)
    ax.plot(x + w / 2 * np.cos(th), bot + e / 2 * np.sin(th), color=edge, lw=lw, zorder=2.2)
    ax.add_patch(Ellipse((x, top), w, e, facecolor="#DDE1E7", edgecolor=edge, lw=lw, zorder=2.3))


def embed(vecs: np.ndarray) -> np.ndarray:
    n = len(vecs)
    import umap

    return umap.UMAP(n_neighbors=min(15, n - 1), min_dist=0.5, metric="cosine", random_state=7, init="random").fit_transform(vecs)


UMAP_SAMPLE = C.D / "umap_top8_ted_sample_big.npz"
UMAP_XY = C.D / "umap_top8_xy.npy"
TOP8 = [  # superfamily, label, colour: hue = fold (shades within 3.40.50), avoiding the paper's reserved red, navy, sky blue and gold
    ("3.40.50.300", "P-loop NTPases", "#1D5E43"),
    ("3.40.50.720", "NAD(P)-binding Rossmann", "#3E9B6E"),
    ("3.40.50.2300", "Response regulator", "#7CC39C"),
    ("1.10.10.10", "Winged helix", "#3A78B5"),
    ("2.60.40.10", "Immunoglobulins", "#D4558F"),
    ("3.40.190.10", "Periplasmic binding protein-like II", "#9A6534"),
    ("1.20.1250.20", "MFS transporter", "#E3872D"),
    ("2.40.50.140", "OB fold", "#7E57C2"),
]
FOLD_BASE = {"3.40.50": "#3E9B6E", "1.10.10": "#3A78B5", "2.60.40": "#D4558F", "3.40.190": "#9A6534", "1.20.1250": "#E3872D", "2.40.50": "#7E57C2"}
LEFT = {"1.10.10.10", "1.20.1250.20", "3.40.190.10"}  # labels in the left column; the rest go right
OTHERS = "#D5D7DB"  # all other superfamilies
WRAP = {"Response regulator": "Response\nregulator", "Periplasmic binding protein-like II": "Periplasmic binding\nprotein-like II", "NAD(P)-binding Rossmann": "NAD(P)-binding\nRossmann"}


def shade(hex_: str, f: float) -> str:
    r, g, b = (int(hex_[k : k + 2], 16) for k in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(c * (1 - f)) for c in (r, g, b))


def umap_xy(emb: np.ndarray) -> np.ndarray:
    if UMAP_XY.exists():
        xy = np.load(UMAP_XY)
        if len(xy) == len(emb):
            return xy
    import umap

    xy = umap.UMAP(n_neighbors=300, min_dist=0.8, metric="cosine", random_state=7).fit_transform(emb)
    np.save(UMAP_XY, xy)
    return xy


def density(pts: np.ndarray, ext: tuple, n: int = 260, sigma: float = 2.4) -> np.ndarray:
    from scipy.ndimage import gaussian_filter  # noqa: PLC0415

    h, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=n, range=[ext[:2], ext[2:]])
    return gaussian_filter(h.T, sigma)


def leader_curve(a: np.ndarray, p1: np.ndarray, slot: tuple, k: int = 48) -> np.ndarray:
    """Cubic Bezier from anchor a to the label slot, entering the label horizontally."""
    sx, sy, ha = slot
    p3 = np.array([sx, sy])
    p2 = p3 + np.array([-2.5 if ha == "left" else 2.5, 0.0])
    t = np.linspace(0, 1, k)[:, None]
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3


def callouts(xy: np.ndarray, sf: np.ndarray, x_left: float, x_right: float, y_lo: float, y_hi: float, n_slots: int, terr: dict, ext: tuple, heights: dict) -> dict:
    """Place one label per superfamily in a left or right margin column, joined by a smooth leader.

    Fixed rule: candidate anchors are each superfamily's points in its own densest 40% within the territory that holds most of them, nearest that territory's centroid; the side of each label is set in LEFT; each leader is a cubic curve that enters its label horizontally, with the first
    control point at the anchor or offset from it. Every (superfamily, slot) pair takes the anchor and control point whose curve passes through the least territory and
    the fewest points of other superfamilies, then the shortest and least bent; superfamilies are assigned to slots by minimum total cost (Hungarian), labels on one side may not overlap (their wrapped heights) and leaders may not cross.
    """
    from itertools import combinations  # noqa: PLC0415

    from scipy.optimize import linear_sum_assignment  # noqa: PLC0415
    from scipy.spatial import cKDTree  # noqa: PLC0415

    order = [s for s, _, _ in TOP8]
    ys = np.linspace(y_hi, y_lo, n_slots)
    slots = [(x_left, y, "right") for y in ys] + [(x_right, y, "left") for y in ys]
    n = next(iter(terr.values())).shape[0]

    def cells(pts):
        ix = np.clip(((pts[..., 0] - ext[0]) / (ext[1] - ext[0]) * n).astype(int), 0, n - 1)
        iy = np.clip(((pts[..., 1] - ext[2]) / (ext[3] - ext[2]) * n).astype(int), 0, n - 1)
        return iy, ix

    from scipy.ndimage import label, maximum_filter  # noqa: PLC0415

    other_terr, other_pts, own_pts = {}, {}, {}
    for s in order:
        other_terr[s] = np.any([terr[o] for o in order if o != s], axis=0) & ~terr[s]
        g = np.zeros((n, n), bool)
        g[cells(xy[sf != s])] = True
        other_pts[s] = maximum_filter(g, size=3)
        g = np.zeros((n, n), bool)
        g[cells(xy[sf == s])] = True
        own_pts[s] = maximum_filter(g, size=3)
    offsets = [np.zeros(2)] + [r * np.array([np.cos(t), np.sin(t)]) for r in (3.0, 6.0, 9.0) for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    anchors = {}
    for s in order:
        p = xy[sf == s]
        d = cKDTree(p).query(p, k=40)[0][:, -1]
        comp, _ = label(terr[s])
        cid = comp[cells(p)]
        main = np.bincount(cid[cid > 0]).argmax()  # the territory holding most of the superfamily's points
        core = p[(d <= np.quantile(d, 0.4)) & (cid == main)]
        mid = p[cid == main].mean(axis=0)
        r = np.hypot(*(core - mid).T)
        sel = core[r <= max(2.5, np.sort(r)[min(30, len(r) - 1)])]  # anchors stay near the centre of the main body
        anchors[s] = sel[np.random.default_rng(0).choice(len(sel), min(60, len(sel)), replace=False)]
    cost = np.zeros((len(order), len(slots)))
    pick = {}
    for i, s in enumerate(order):
        for j, slot in enumerate(slots):
            if (slot[2] == "right") != (s in LEFT) or slot[1] - heights[s] / 2 < ext[2] or slot[1] + heights[s] / 2 > ext[3]:
                cost[i, j], pick[(s, j)] = 1e6, None
                continue
            best = None
            for a in anchors[s]:
                for off in offsets:
                    cur = leader_curve(a, a + off, slot)
                    iy, ix = cells(cur)
                    bad = int(other_terr[s][iy, ix].sum()) + int(other_pts[s][iy, ix].sum())
                    step = np.diff(cur, axis=0)
                    length = float(np.hypot(*step.T).sum())
                    ang = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
                    c = 80.0 * bad + length + 6.0 * float(np.abs(np.diff(ang)).sum())
                    if best is None or c < best[0]:
                        best = (c, cur)
            cost[i, j], pick[(s, j)] = best

    def crosses(c1, c2):
        p, q = c1[:-1, None, :], c1[1:, None, :]
        r, u = c2[None, :-1, :], c2[None, 1:, :]

        def o(a, b, c):
            return np.sign((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]))

        return bool(np.any((o(p, q, r) != o(p, q, u)) & (o(r, u, p) != o(r, u, q))))

    big = cost.copy()
    for _ in range(2000):
        r, c = linear_sum_assignment(big)
        segs = [(order[i], pick[(order[i], j)], j) for i, j in zip(r, c)]
        # labels on one side keep at least one empty slot between them; leaders may not cross
        bad = [(a, b) for a, b in combinations(segs, 2) if (a[2] < n_slots) == (b[2] < n_slots) and abs(slots[a[2]][1] - slots[b[2]][1]) < (heights[a[0]] + heights[b[0]]) / 2]
        # same side: labels keep the vertical order of their anchors
        bad += [(a, b) for a, b in combinations(segs, 2) if (a[2] < n_slots) == (b[2] < n_slots) and (a[2] - b[2]) * (b[1][0, 1] - a[1][0, 1]) < 0]
        bad += [(a, b) for a, b in combinations(segs, 2) if crosses(a[1], b[1])]
        if not bad:
            break
        for a, b in bad:
            big[order.index(a[0]), a[2]] += 200.0
            big[order.index(b[0]), b[2]] += 200.0
    else:
        raise RuntimeError("callout placement did not converge")
    return {s: (cur, slots[j]) for s, cur, j in segs}


X_E = 70.0  # figure-mm left edge of panel e (UMAP); panel d (sunburst + rank-size) sits left of it
LOW_BOT = 123.0  # local y of the bottom of the lower row
SF_COUNTS = C.D / "sf_counts_v11.tsv"
T_ONLY = C.D / "t_only_by_topology_v11.tsv"  # Robin: keep rows with a TED v1.1 topology-only label, by topology and source
N_FOLDS = 10
INCLUDE_FOLD_ONLY = False  # True adds TED v1.1 topology-only domains (reorders the folds: 1.20.5 single helix becomes #2)
CATH_NAMES = C.ROOT / "reproduce/data/cath-names-v4_4_0.txt"
WRAP_CHARS = 17  # official CATH names are wrapped at this many characters (superfamilies in e)
FOLD_WRAP = 24  # and fold names in d


def cath_names() -> dict:
    """Official CATH v4.4.0 names for every node (class to superfamily), from CathNames.v4.4.0."""
    out = {}
    for line in CATH_NAMES.read_text().splitlines():
        m = re.match(r"^(\S+)\s+\S+\s+:(.*)$", line)
        if m and not line.startswith("#"):
            out[m.group(1)] = m.group(2).strip()
    return out


NAMES = cath_names()
SHORT = {  # display names: the official CATH v4.4 name trimmed of suffixes (full names go to the source data)
    "3.40.50": "Rossmann fold", "1.10.10": "Arc Repressor Mutant", "2.60.40": "Immunoglobulin-like", "3.30.70": "Alpha-Beta Plaits",
    "3.20.20": "TIM Barrel", "3.40.190": "D-Maltodextrin-Binding Protein", "2.40.50": "OB fold", "2.60.120": "Jelly Rolls",
    "1.20.1250": "Growth Hormone", "3.30.420": "Nucleotidyltransferase",
    "3.40.50.300": "P-loop NTPases", "3.40.50.720": "NAD(P)-binding Rossmann-like", "3.40.50.2300": "Response regulator",
    "1.10.10.10": "Winged helix-like DNA-binding", "2.60.40.10": "Immunoglobulins", "3.40.190.10": "Periplasmic binding protein-like II",
    "1.20.1250.20": "MFS transporter", "2.40.50.140": "Nucleic acid-binding proteins",
}


def short(code: str) -> str:
    return SHORT.get(code, NAMES[code])


def wrap(s: str, width: int = WRAP_CHARS) -> str:
    import textwrap  # noqa: PLC0415

    return textwrap.fill(s, width, break_on_hyphens=True, break_long_words=False)


GREYS = ["#7E8187", "#9A9CA1", "#B2B4B8", "#C6C8CB"]  # top folds without a superfamily in e, by rank
OTHER_FOLDS = "#E3D3B4"  # all other folds (sand)
OTHER_TEXT = "#86704A"


def fold_of(sf: str) -> str:
    return sf.rsplit(".", 1)[0]


def fold_counts():
    import pandas as pd  # noqa: PLC0415

    h = pd.read_csv(SF_COUNTS, sep="\t").set_index("sf")["ted_v11"]
    h = h[h > 0]
    t = pd.read_csv(T_ONLY, sep="\t", names=["fold", "source", "n"]).groupby("fold")["n"].sum()
    hf = h.groupby(h.index.map(fold_of)).sum()
    folds = pd.DataFrame({"h": hf, "t": t}).fillna(0).astype(int)
    if not INCLUDE_FOLD_ONLY:
        folds = folds[folds.h > 0].assign(t=0)
    folds["n"] = folds.h + folds.t
    return h, folds.sort_values("n", ascending=False)


def fold_colours(top: list) -> dict:
    sf_col = {s: c for s, _, c in TOP8}
    out, g = {}, iter(GREYS)
    for f in top:
        mine = [c for s, c in sf_col.items() if fold_of(s) == f]
        out[f] = FOLD_BASE.get(f) if mine else next(g)
    return out


def panel_sunburst(ax) -> None:
    """d: TED domains with a CATH topology label by fold (inner ring) and, within each fold, by superfamily (outer ring); rank-size below."""
    import matplotlib.patheffects as pe  # noqa: F401, PLC0415
    from matplotlib.patches import Wedge  # noqa: PLC0415

    fig = ax.figure
    S.letter(fig, 0.5, fy(49.0), "d")
    C.T(ax, 4.1, 50.64, "Largest CATH folds in TED", weight="bold", fontsize=S.FS)
    h, folds = fold_counts()
    top = list(folds.index[:N_FOLDS])
    missing = {fold_of(s) for s, _, _ in TOP8} - set(top)
    assert not missing, f"folds of the UMAP superfamilies outside the top {N_FOLDS}: {missing}"
    total = int(folds.n.sum())
    fcol = fold_colours(top)
    sf_col = {s: c for s, _, c in TOP8}
    # geometry (mm, in the region's coordinates): ring centred at (cx, cy)
    R0, R1, R2, R3 = 7.0, 10.2, 10.9, 14.2  # inner ring R0-R1, outer ring R2-R3
    cx, cy = 15.5, 84.0
    deg = 360.0 / total

    def arc(a0, a1, r_in, r_out, face, edge="white", lw=0.5, z=3):
        # angles measured clockwise from 12 o'clock; matplotlib Wedge wants counter-clockwise degrees from 3 o'clock, and the region's y axis runs down
        ax.add_patch(Wedge((cx, cy), r_out, a0 - 90, a1 - 90, width=r_out - r_in, facecolor=face, edgecolor=edge, linewidth=lw, zorder=z))

    a = 0.0  # clockwise degrees from 12 o'clock
    mids = []
    for f in top:
        nf = int(folds.loc[f, "n"])
        span = nf * deg
        arc(a, a + span, R0, R1, fcol[f])
        # outer ring: UMAP superfamilies, the fold's other superfamilies, fold-label-only domains
        sub = sorted([s for s in sf_col if fold_of(s) == f], key=lambda s: -h[s])
        b = a
        for s in sub:
            arc(b, b + h[s] * deg, R2, R3, sf_col[s])
            b += h[s] * deg
        rest_h = int(folds.loc[f, "h"]) - sum(int(h[s]) for s in sub)
        arc(b, b + rest_h * deg, R2, R3, C.tint(fcol[f], 0.72))
        b += rest_h * deg
        arc(b, a + span, R2, R3, "white", edge=C.tint(fcol[f], 0.2), lw=0.35, z=2)
        mids.append((f, a + span / 2, nf))
        src(panel="d", fold=f, name=NAMES[f], domains=nf, sf_labelled=int(folds.loc[f, "h"]), fold_label_only=int(folds.loc[f, "t"]),
            pct=round(100 * nf / total, 2), **{f"sf_{s}": int(h[s]) for s in sub})
        a += span
    rest = folds.iloc[N_FOLDS:]
    span = int(rest.n.sum()) * deg
    arc(a, a + span, R0, R1, OTHER_FOLDS)
    arc(a, a + int(rest.h.sum()) * deg, R2, R3, C.tint(OTHER_FOLDS, 0.35))
    arc(a + int(rest.h.sum()) * deg, 360.0, R2, R3, "white", edge="#C9CBCE", lw=0.35, z=2)
    src(panel="d", fold=f"other ({len(rest)} folds)", domains=int(rest.n.sum()), sf_labelled=int(rest.h.sum()), fold_label_only=int(rest.t.sum()),
        pct=round(100 * rest.n.sum() / total, 2))
    C.T(ax, cx, cy - 1.6, f"{total / 1e6:.1f} M", ha="center", weight="bold")
    C.T(ax, cx, cy + 2.0, "domains", ha="center")
    # labels: one column right of the ring, leaders from the outer edge of each fold's arc
    lx = cx + R3 + 13.0  # names; percentages sit right-aligned just left of them
    ys = []
    for f, m, _ in mids:
        th = np.radians(m)
        ys.append(cy - (R3 + 1.2) * np.cos(th))
    ys = np.array(ys)
    LINE = 2.9  # mm per text line at 7.5 pt
    labels = [wrap(short(f), FOLD_WRAP) for f, _, _ in mids]
    hts = np.array([LINE * (s.count("\n") + 1) + 1.0 for s in labels])
    lo_y, hi_y = 58.5, LOW_BOT - 8.0
    need = (hts[:-1] + hts[1:]) / 2  # minimum centre-to-centre spacing
    lo_c = lo_y + hts[0] / 2 + np.concatenate([[0], np.cumsum(need)])
    hi_c = hi_y - hts[-1] / 2 - np.concatenate([np.cumsum(need[::-1])[::-1], [0]])
    ys = np.clip(ys, lo_c, hi_c)  # every label fits between lo_y and hi_y
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + need[i - 1])
    for (f, m, nf), y, lab in zip(mids, ys, labels):
        th = np.radians(m)
        x0, y0 = cx + (R3 + 0.4) * np.sin(th), cy - (R3 + 0.4) * np.cos(th)
        x1 = lx - 9.6
        ax.plot([x0, x1 - 1.5, x1], [y0, y, y], color=C.MUTED, lw=0.45, zorder=4, solid_joinstyle="round")
        col = shade(fcol[f], 0.2) if f in FOLD_BASE else C.INK
        C.T(ax, lx, y, lab, weight="bold", color=col, linespacing=1.05)
        C.T(ax, lx - 1.0, y, f"{100 * nf / total:.1f}%", ha="right")
    # the ten largest: bracket under the fold-name column, total below it
    bx0, bx1, by = lx - 9.6, X_E - 0.5, ys[-1] + hts[-1] / 2 + 1.2
    C.bracket(ax, bx0, bx1, by, up=False, color=C.INK, lw=0.6, h=1.2)  # ticks point up to the names
    C.T(ax, bx0, by + 2.3, f"{N_FOLDS} largest fold groups:\n{100 * (total - rest.n.sum()) / total:.1f}% of domains", weight="bold", linespacing=1.15, va="top")
    # the other folds: their total in their colour, on the line of the top-10 total
    C.T(ax, 0.5, by + 2.3, f"{len(rest):,} remaining folds:\n{100 * rest.n.sum() / total:.1f}% of domains", weight="bold", color=OTHER_TEXT,
        linespacing=1.15, va="top")  # same line as the top-10 total
    ang = np.radians(205.0)  # leader from the outer edge of the other-folds wedge, drawn like the fold leaders
    tx, ty = cx + (R3 + 0.4) * np.sin(ang), cy - (R3 + 0.4) * np.cos(ang)
    ax.plot([tx, tx], [ty, by + 1.4], color=C.MUTED, lw=0.45, zorder=4)
    if INCLUDE_FOLD_ONLY:
        C.rect(ax, 3.0, LOW_BOT - 4.0, 2.6, 2.6, "white", edge=C.MUTED, lw=0.35)
        C.T(ax, 6.6, LOW_BOT - 2.7, "fold label only")


def neighbour_agreement(emb: np.ndarray, sf: np.ndarray, kind: np.ndarray, k: int = 15) -> None:
    """Source data for the e legend and text: share of each ContrasTED-assigned domain's k nearest TED-labelled neighbours (128-d cosine) in the same
    superfamily, and in another superfamily of the same fold. Neighbours come only from the sampled domains of the eight superfamilies."""
    lab, gain = np.flatnonzero(kind == 0), np.flatnonzero(kind == 1)
    fold = np.array([fold_of(s) for s in sf])
    same, other = [], []
    for i in range(0, len(gain), 2000):
        q = gain[i : i + 2000]
        nn = lab[np.argpartition(-(emb[q] @ emb[lab].T), k, axis=1)[:, :k]]
        same.append((sf[nn] == sf[q][:, None]).mean(1))
        other.append(((fold[nn] == fold[q][:, None]) & (sf[nn] != sf[q][:, None])).mean(1))
    same, other = np.concatenate(same), np.concatenate(other)
    rossmann = np.array([fold_of(s) == "3.40.50" for s in sf[gain]])
    src(panel="e", item=f"mean share of {k} nearest TED-labelled neighbours in the same superfamily", value=round(float(same.mean()), 4), n=len(gain))
    src(panel="e", item=f"Rossmann-fold assignments: mean share of {k} nearest neighbours in another 3.40.50 superfamily", value=round(float(other[rossmann].mean()), 4),
        n=int(rossmann.sum()))


def panel_b(ax) -> None:
    import matplotlib.patheffects as pe

    fig = ax.figure
    S.letter(fig, X_E, fy(49.0), "e")
    C.T(ax, X_E + 3.6, 50.64, "The eight largest CATH superfamilies in TED", weight="bold", fontsize=S.FS)
    z = np.load(UMAP_SAMPLE)
    emb = z["emb"] / np.linalg.norm(z["emb"], axis=1, keepdims=True)
    sf, kind = z["sf"].astype(str), z["kind"]
    xy = umap_xy(emb)
    neighbour_agreement(emb, sf, kind)
    W_MM, H_MM = S.WIDTH - X_E - 2.5, LOW_BOT - 57.0
    axm = S.axes_mm(fig, X_E + 2.0, fy(55.5), W_MM, H_MM)
    col = {s: c for s, _, c in TOP8}
    # data window: cloud centred, equal aspect, margin columns for the callouts
    lo, hi = np.percentile(xy, 0.2, axis=0), np.percentile(xy, 99.8, axis=0)
    cy = (lo[1] + hi[1]) / 2
    LBL_MM = 24.5  # room for each label column
    k = max((hi[1] - lo[1] + 4.4) / H_MM, (hi[0] - lo[0] + 2.8) / (W_MM - 2 * LBL_MM))  # data units per mm
    yr, xr = k * H_MM / 2, k * W_MM / 2
    cx = (lo[0] + hi[0]) / 2
    ext = (cx - xr, cx + xr, cy - yr, cy + yr)
    axm.set_xlim(ext[0], ext[1])
    axm.set_ylim(ext[2], ext[3])
    axm.set_aspect("equal")
    axm.axis("off")
    # soft territories: per-superfamily density, one filled level plus a hairline outline
    terr = {}
    for s, _, c in TOP8:
        dens = density(xy[sf == s], ext)
        lvl = 0.04 * dens.max()
        terr[s] = dens >= lvl
        axm.contourf(dens, levels=[lvl, dens.max() + 1], colors=[C.tint(c, 0.82)], extent=ext, zorder=1, antialiased=True)
        axm.contour(dens, levels=[lvl], colors=[C.tint(c, 0.45)], linewidths=0.35, extent=ext, zorder=1.5)
    order = np.random.default_rng(1).permutation(len(xy))  # TED v1.1-labelled and ContrasTED-assigned domains drawn alike
    axm.scatter(xy[order, 0], xy[order, 1], s=1.1, c=[col[x] for x in sf[order]], alpha=0.6, lw=0, rasterized=True, zorder=2)
    # callouts in two margin columns, leaders routed through the gaps
    gapx = 1.4
    heights = {s: k * (2.9 * (wrap(short(s)).count("\n") + 1) + 1.2) for s, _, _ in TOP8}
    place = callouts(xy, sf, lo[0] - gapx, hi[0] + gapx, lo[1] - 4.0, hi[1] + 4.0, 15, terr, ext, heights)
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    for s, name, c in TOP8:
        cur, (sx, sy, ha) = place[s]
        a = cur[0]
        dark = shade(c, 0.28)
        axm.plot(cur[:, 0], cur[:, 1], color=dark, lw=0.5, zorder=4, solid_capstyle="round", path_effects=[pe.withStroke(linewidth=1.15, foreground="white")])
        axm.scatter([a[0]], [a[1]], s=7, facecolor=dark, edgecolor="white", lw=0.5, zorder=5)
        off = 0.5 if ha == "left" else -0.5
        axm.text(sx + off, sy, wrap(short(s)), ha=ha, va="center", fontsize=S.FS_TICK, weight="bold", color=dark, linespacing=1.1, zorder=6, path_effects=halo)
        src(panel="d", superfamily=s, name=NAMES[s], ted_v11_sampled=int(((sf == s) & (kind == 0)).sum()), contrasted_sampled=int(((sf == s) & (kind == 1)).sum()))


def panel_c(ax, info) -> None:
    S.letter(ax.figure, 112.0, fy(49.0), "e")
    C.T(ax, 117.5, 52.4, "Share resolved to a superfamily", weight="bold", fontsize=S.FS)
    rows = [("Foldseek topology", info["T_fs"], info["flows"]["T_fs"], C.SKY), ("Foldclass topology", info["T_fc"], info["flows"]["T_fc"], C.MINT), ("No label", info["none"], info["flows"]["none"], C.RED)]
    bx, bw = 141.0, 26.0
    for i, (nm, n, g, col) in enumerate(rows):
        y = 58.0 + i * 10.2
        share = g / n
        C.rect(ax, bx, y, bw, 5.0, C.tint(col, 0.45) if col != C.MINT else C.MINT, edge="white")
        C.rect(ax, bx, y, bw * share, 5.0, C.NAVY, edge="white")
        C.T(ax, bx - 1.5, y + 1.3, nm, ha="right")
        C.T(ax, bx - 1.5, y + 4.7, f"{C.millions(n)} → {C.millions(g)}", ha="right", color=C.MUTED)
        C.T(ax, bx + bw + 1.5, y + 2.5, f"{C.pct(share)}%", ha="left", weight="bold", color=C.NAVY)
        src(panel="e", start_label=nm, domains=n, resolved=g, pct=round(100 * share, 2))
    C.T(ax, 117.5, 89.3, "Identity to nearest CATH domain < 20%", weight="bold")
    for i, (nm, v, col) in enumerate([("ContrasTED only", IDENT["co"], C.NAVY), ("Both methods", IDENT["agreed"], S.GREY_DARK)]):
        y = 93.0 + i * 6.2
        C.rect(ax, bx, y, bw, 4.2, C.GREY_L if False else "#ECECEC", edge="white")
        C.rect(ax, bx, y, bw * v / 100, 4.2, col, edge="white")
        C.T(ax, bx - 1.5, y + 2.2, nm, ha="right")
        C.T(ax, bx + bw + 1.5, y + 2.2, f"{v:.0f}%", ha="left", weight="bold", color=C.NAVY if col == C.NAVY else C.INK)
        src(panel="e", identity_group=nm, pct_below_20=v)
    glob, short = C.gain_split()
    gain = info["gain"]
    C.T(ax, 117.5, 107.0, f"+{C.millions(gain)} superfamily ({C.pct(gain / info['pool'])}% of {C.millions(info['pool'])})", weight="bold", color=C.NAVY)
    C.rect(ax, 117.5, 110.0, 3.2, 2.6, C.NAVY)
    C.T(ax, 122.0, 111.3, f"{C.millions(glob)} globular-like")
    C.rect(ax, 117.5, 114.0, 3.2, 2.6, C.NAVY_T, edge=C.NAVY, lw=0.4)
    C.T(ax, 122.0, 115.3, f"{C.millions(short)} short or non-globular")
    src(panel="e", item="gain_total", value=gain)
    src(panel="e", item="gain_globular_like", value=glob)
    src(panel="e", item="gain_short_non_globular", value=short)


def region(fig, top: float, y_top: float, y_bot: float):
    """Axes covering the page width from figure-mm `top`, with local y running y_top..y_bot (so earlier coordinates still apply)."""
    ax = S.axes_mm(fig, 0, top, S.WIDTH, y_bot - y_top)
    ax.set_xlim(0, S.WIDTH)
    ax.set_ylim(y_bot, y_top)
    ax.axis("off")
    return ax
