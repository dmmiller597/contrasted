"""Superfamily discovery for the ContrasTED manuscript figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduce.figures.panels import common as C  # noqa: E402
import matplotlib.image as mpimg  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reproduce.plotting import colors as FC  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Rectangle  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

from reproduce.figures.panels import assignment_evidence as F3  # noqa: E402

S = C.S
STEM = "superfamily_discovery"
HEIGHT = 192.0

FAMILY_ANNOTATIONS = ROOT / "outputs/analysis/family_annotations"
DOMAIN_ARCHITECTURES = ROOT / "outputs/analysis/domain_architectures"
REND = DOMAIN_ARCHITECTURES / "renders"
GEN = ROOT / "outputs/tables"

# Colours: VanGogh2 only (figs/figs/met_brewer.py), with fixed meanings shared with Figs 1-5.
#   red    = superfamily absent from CATH (Fig. 1c "no label", Fig. 2d withheld) -> novel groups
#   gold   = known superfamily / homologues (Figs 2b, 4a)
#   forest = same-fold analogues; sky = reference structure; navy stays reserved for ContrasTED
INK = FC.INK
GREY_LIGHT, TRACK, SHADE = FC.GREY_LIGHT, FC.TRACK, FC.SHADE
GOLD, RED, FOREST, SKY = FC.GOLD, FC.RED, FC.FOREST, FC.SKY
P = FC.PAPER                      # the paper's fixed roles (figs/figs/colors.py)
NOVEL = P["novel"]
NOVEL_DARK = FC.RED_DARK          # novel labels, glyph ticks, size-matched novel bar
# Pfam-coverage and reference roles belong to panels the final Fig. 6 does not draw; the recovered
# palette does not define them.
PFAM_DARK, SPARSE, COVERED = P.get("pfam_dark"), P.get("pfam_sparse"), P.get("pfam_covered")
KNOWN = P["same_superfamily"]
KNOWN_DARK = FC.GOLD_DARK         # known-cluster labels
KNOWN_LIGHT = P["superfamily_existing"]
ANALOGUE = P["same_topology"]
REF = P.get("reference")
REF_DARK = P["reference_dark"]    # reference labels
FS = S.FS_TICK
T = C.T

SOURCE: list[dict] = []


def src(**kw) -> None:
    SOURCE.append(kw)


def macro(name: str) -> str:
    for f in GEN.rglob("*.tex"):
        for line in f.read_text().splitlines():
            if line.startswith(f"\\newcommand{{\\{name}}}"):
                return line.split("}{", 1)[1].rstrip("}").replace("{,}", ",")
    raise KeyError(name)


def title(cv, x, y, s):
    T(cv, x, y, s, fontweight="bold", fontsize=S.FS)


def tag(cv, x, y, s):
    cv.add_patch(Circle((x, y), 1.55, facecolor="white", edgecolor=INK, lw=0.7, zorder=6))
    T(cv, x, y + 0.05, s, ha="center", fontsize=FS, fontweight="bold", zorder=7)


def image(fig, path, x, y, w, h):
    img = F3.cropped(mpimg.imread(path), pad=0.01)
    asp = img.shape[1] / img.shape[0]
    hh, ww = (h, h * asp) if w / h > asp else (w / asp, w)
    ax = S.axes_mm(fig, x + (w - ww) / 2, y + (h - hh) / 2, ww, hh)
    ax.imshow(img, interpolation="lanczos")
    ax.axis("off")
    return ax


def crop_offset(path):
    full = mpimg.imread(path)
    ys, xs = np.where((full[..., :3] < 0.97).any(-1))
    return max(xs.min() - int(0.01 * full.shape[1]), 0), max(ys.min() - int(0.01 * full.shape[0]), 0)


def label_render(ax, stem, offsets):
    pts = json.loads((REND / f"{stem}_pts.json").read_text())["pts"]
    ox, oy = crop_offset(REND / f"{stem}.png")
    for key, (lab, dx, dy, ha, col) in offsets.items():
        px, py = pts[key]
        ax.annotate(lab, (px - ox, py - oy), xytext=(px - ox + dx, py - oy + dy), fontsize=FS, color=col, ha=ha,
                    va="center", fontweight="bold", annotation_clip=False, zorder=8,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6, shrinkA=0.5, shrinkB=2.0))


# ------------------------------------------------------------------ a: pipeline
def panel_a(cv, top: float) -> None:
    pool_unc, ctrl = (float(macro(k).replace(",", "")) for k in ("NnPoolUnclass", "NnPoolTedSf"))
    known_pct, same_sf, link = macro("NnPoolTedSfKnownPct"), macro("NnPoolTedSfSameSfPct"), macro("NnLinkPrecSf")
    clu_dom, all_groups = macro("NnClustersDomainsM"), macro("NnNovelGroups")
    gy = top + 8.0
    xs = [16.0, 62.0, 106.0, 158.0]

    for k, (ln, col) in enumerate([(12.5, NOVEL), (10.0, NOVEL), (11.8, NOVEL), (8.6, NOVEL), (11.0, KNOWN)]):
        C.rect(cv, xs[0] - 6.2, gy - 5.0 + 2.05 * k, ln, 1.15, col, edge="none", z=3)
    ex0, ey0 = xs[1] - 7.0, gy - 5.8
    cv.plot([ex0, ex0, ex0 + 14], [ey0, ey0 + 11.6, ey0 + 11.6], color=INK, lw=0.6, zorder=2)
    rng = np.random.default_rng(11)
    for cx, cy, col in [(ex0 + 4.0, ey0 + 3.5, NOVEL), (ex0 + 10.3, ey0 + 4.4, NOVEL), (ex0 + 7.0, ey0 + 8.6, KNOWN)]:
        cv.add_patch(Ellipse((cx, cy), 4.6, 3.4, facecolor=FC.tint(col, 0.75), edgecolor=col, lw=0.55, zorder=3))
        cv.scatter(cx + rng.normal(0, 0.8, 6), cy + rng.normal(0, 0.5, 6), s=3.0, color=col, lw=0, zorder=4)
    n_un, n_kn, n_rl = 466_392, 102_089, 16_732
    tot = n_un + n_kn + n_rl
    bw, bh = 5.0, 12.0
    fx, fy = xs[2] - bw / 2, gy - bh / 2
    h_un, h_kn = bh * n_un / tot, bh * n_kn / tot
    C.rect(cv, fx, fy, bw, h_un, NOVEL, edge="white", lw=0.4, z=3)
    C.rect(cv, fx, fy + h_un, bw, h_kn, KNOWN, edge="white", lw=0.4, z=3)
    C.rect(cv, fx, fy + h_un + h_kn, bw, bh - h_un - h_kn, KNOWN_LIGHT, edge="white", lw=0.4, z=3)
    px0, pw, ph = xs[3] - 7.0, 14.0, 2.4
    for yy in (gy - 4.6, gy + 2.2):
        C.rect(cv, px0, yy, pw, ph, FC.tint(NOVEL, 0.55), edge=NOVEL, lw=0.5, z=3)
    for tx in (1.4, 3.0, 4.3, 6.2, 7.7, 9.0, 10.8, 12.4):
        cv.plot([px0 + tx, px0 + tx], [gy - 2.2, gy + 2.2], color=NOVEL, lw=0.6, zorder=2)
        for yy in (gy - 4.6, gy + 2.2):
            C.rect(cv, px0 + tx - 0.35, yy, 0.7, ph, NOVEL_DARK, edge="none", z=4)

    arrows = [
        (xs[0] + 8.0, xs[1] - 9.0, "cluster by structure\n+ ContrasTED", None),
        (xs[1] + 9.0, fx - 2.5, "compare with\nCATH", f"controls: {known_pct}% known"),
        (fx + bw + 2.5, px0 - 2.5, "merge by\nprofile homology", f"links: {link}% precise"),
    ]
    for x0, x1, lab, note in arrows:
        C.arrow(cv, x0, gy, x1, gy, color=INK, lw=0.8)
        T(cv, (x0 + x1) / 2, gy - 1.4, lab, ha="center", va="bottom", linespacing=1.05)
        if note:
            T(cv, (x0 + x1) / 2, gy + 1.6, note, ha="center", va="top")
    counts = [(xs[0], f"{pool_unc / 1e6:.1f} M", f"domains (+ {ctrl / 1e6:.1f} M controls)"),
              (xs[1], "585,215", "clusters"),
              (xs[2], f"{n_un:,}", "without CATH homology"),
              (xs[3], "24,298", "novel groups (15.4 M domains)")]
    for x, n, line in counts:
        T(cv, x, gy + 12.0, n, ha="center", fontsize=S.FS, fontweight="bold")
        T(cv, x, gy + 15.3, line, ha="center")
    src(panel="a", pool_unclassified=int(pool_unc), pool_controls=int(ctrl), controls_known_pct=known_pct,
        controls_same_sf_pct=same_sf, clusters=585215, cluster_domains_m=clu_dom, known=n_kn, related=n_rl, unassigned=n_un,
        link_precision_sf=link, novel_groups_ge2=all_groups, novel_groups=24298, novel_domains_m=15.4)


# ------------------------------------------------------------------ b: tiers x Pfam (full width)
def panel_b(cv, top: float) -> None:
    gt = pd.read_csv(FAMILY_ANNOTATIONS / "group_tiers.tsv", sep="\t").query("s50 >= 20")
    pu = pd.read_csv(FAMILY_ANNOTATIONS / "pfam_units.tsv", sep="\t")
    pu = pu[pu.set == "novel"].assign(group=lambda d: d.unit.str[1:].astype(int))
    m = gt.merge(pu[["group", "coverage"]], on="group")
    assert len(m) == 24298
    mt = json.loads((FAMILY_ANNOTATIONS / "pfam_matched_top20.json").read_text())

    title(cv, 6.0, top + 1.2, "Most novel groups match a known fold, yet most are Pfam-dark")
    T(cv, 26.0, top + 6.0, "Structure first matched in", fontweight="bold")
    x0, x1, max_g = 26.0, 82.0, 18705
    bh, pitch, y0 = 4.8, 7.6, top + 9.0
    rows = [("cath", "CATH fold", "fold known; no profile link to its superfamilies"),
            ("ecod", "ECOD only", "largest: ABC exporter, drug/metabolite transporter"),
            ("pdb", "PDB only", None), ("never", "No match", "no match in CATH, ECOD or the PDB")]
    for i, (key, lab, note) in enumerate(rows):
        sub = m[m.tier == key]
        n = len(sub); dk = int((sub.coverage == "dark").sum()); sp = int((sub.coverage == "sparse").sum()); cvd = n - dk - sp
        dom = int(sub.domains.sum())
        y = y0 + i * pitch
        T(cv, x0 - 1.5, y + bh / 2, lab, ha="right")
        w = max(0.6, (x1 - x0) * n / max_g)
        xx = x0
        for k, col in ((dk, PFAM_DARK), (sp, SPARSE), (cvd, COVERED)):
            if k:
                C.rect(cv, xx, y, w * k / n, bh, col, edge="none", z=3)
            xx += w * k / n
        dtxt = f"{dom / 1e6:.1f} M" if dom >= 1e6 else f"{dom / 1e3:.0f} k"
        lx = x0 + w + 1.3
        rich(cv, lx, y + bh / 2 - (1.3 if note else 0), [(f"{n:,}", INK, "bold"), (f" groups · {dtxt} domains · {100 * dk / n:.0f}% dark", INK, "normal")])
        if note:
            T(cv, lx, y + bh / 2 + 1.8, note)
        src(panel="b_tiers", tier=key, groups=n, dark=dk, sparse=sp, covered=cvd, dark_pct=round(100 * dk / n, 1), domains=dom)
    tag(cv, 7.5, y0 + bh / 2, "c")
    tag(cv, 7.5, y0 + 3 * pitch + bh / 2, "d")
    ky = y0 + 4 * pitch + 1.5
    for x, col, lab in ((x0, PFAM_DARK, "Pfam-dark (no S50 representative covered)"), (x0 + 58.0, SPARSE, "sparse (< 10%)"),
                        (x0 + 82.0, COVERED, "covered")):
        C.rect(cv, x, ky - 1.0, 2.6, 2.0, col, edge="none")
        T(cv, x + 3.4, ky, lab)

    # right: size-matched darkness as two columns
    X0 = 142.0
    T(cv, X0 - 2.0, top + 6.0, "Pfam-dark, size-matched", fontweight="bold")
    T(cv, X0 - 2.0, top + 9.4, "20 largest S50 representatives")
    base, hmax, bw = top + 38.0, 24.0, 9.0
    cols = [("known\nCATH clusters", mt["known_top20"], KNOWN, X0 + 2.0), ("novel\ngroups", mt["novel_top20"], NOVEL_DARK, X0 + 20.0)]
    cv.plot([X0 - 1.0, X0 + 32.0], [base, base], color=INK, lw=0.6)
    for lab, d, col, x in cols:
        h = hmax * d["dark_pct"] / 100
        C.rect(cv, x, base - h, bw, h, col, edge="none", z=3)
        T(cv, x + bw / 2, base - h - 1.6, f"{d['dark_pct']:.0f}%", ha="center", fontweight="bold")
        T(cv, x + bw / 2, base + 3.4, lab, ha="center", linespacing=1.0)
        T(cv, x + bw / 2, base + 9.6, f"n = {d['n']:,}", ha="center")
        src(panel="b_matched_top20", set=lab.replace("\n", " "), n=d["n"], dark_pct=round(d["dark_pct"], 1))
    ratio = mt["novel_top20"]["dark_pct"] / mt["known_top20"]["dark_pct"]
    yk = base - hmax * mt["known_top20"]["dark_pct"] / 100; yn = base - hmax * mt["novel_top20"]["dark_pct"] / 100
    T(cv, X0 - 2.0, top + 13.0, f"novel groups {ratio:.1f}× as often")
    big = m[m.tier == "ecod"].sort_values("domains", ascending=False).head(2)
    src(panel="b_note", largest_ecod_only=" | ".join(f"G{g}: {x} ({d:,} domains)" for g, x, d in zip(big.group, big.ecod_best_x, big.domains)))


# ------------------------------------------------------------------ d, e: example cards (Shida et al. 2026 style)
# Overview of the whole fold with a dashed box -> zoom in the same orientation on the paper's shaded panel (as Fig. 4d),
# labelled residues and an atom-atom distance in angstroms; the two overlaid structures named in their own colours.
CARDS = ROOT / "outputs/analysis/superfamily_validation/structure_cards"
OVER_X, OVER_W, ZOOM_X, ZOOM_W, FACT_X = 4.0, 46.0, 57.0, 47.0, 111.0


_OV = {}


def overlay(fig):
    """Transparent mm canvas above every image axes, for card boxes, leaders and labels."""
    if fig not in _OV:
        ax = fig.add_axes((0, 0, 1, 1)); ax.set_xlim(0, S.WIDTH); ax.set_ylim(HEIGHT, 0); ax.axis("off")
        ax.set_zorder(20); ax.patch.set_alpha(0)
        _OV[fig] = ax
    return _OV[fig]


def rich(cv, x, y, parts, **kw):
    """Draw (text, colour, weight) pieces one after another on the mm canvas."""
    r = cv.figure.canvas.get_renderer()
    for txt, col, wt in parts:
        t = T(cv, x, y, txt, color=col, fontweight=wt, **kw)
        bb = t.get_window_extent(renderer=r).transformed(cv.transData.inverted())
        x = bb.x1


def card(fig, cv, top: float, stem: str):
    """Place overview and zoom; return (meta, mm-mapping for zoom pixels, mm-mapping for overview pixels)."""
    meta = json.loads((CARDS / f"{stem}.json").read_text())
    W, H = meta["size"]
    over = mpimg.imread(CARDS / f"{stem}_overview.png")
    ys, xs = np.where((over[..., :3] < 0.97).any(-1))
    b = meta["box"]
    x0p = int(max(0, min(xs.min(), b["x0"]) - 20)); x1p = int(min(W, max(xs.max(), b["x1"]) + 20))
    y0p = int(max(0, min(ys.min(), b["y0"]) - 20)); y1p = int(min(H, max(ys.max(), b["y1"]) + 20))
    crop = over[y0p:y1p, x0p:x1p]
    oh_max = 38.0
    sc = min(OVER_W / crop.shape[1], oh_max / crop.shape[0])          # mm per pixel
    ow, oh = crop.shape[1] * sc, crop.shape[0] * sc
    ox, oy = OVER_X + (OVER_W - ow) / 2, top + 9.0 + (oh_max - oh) / 2
    ax = S.axes_mm(fig, ox, oy, ow, oh); ax.imshow(crop, interpolation="lanczos"); ax.axis("off")
    o2mm = lambda px, py: (ox + (px - x0p) * sc, oy + (py - y0p) * sc)  # noqa: E731
    bx0, by0 = o2mm(b["x0"], b["y0"]); bx1, by1 = o2mm(b["x1"], b["y1"])
    ov = overlay(fig)
    ov.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, edgecolor=INK, lw=0.7, ls=(0, (2.5, 1.8)), zorder=5))
    zh = ZOOM_W * H / W
    zy = top + 9.0 + (oh_max - zh) / 2
    cv.add_patch(FancyBboxPatch((ZOOM_X, zy), ZOOM_W, zh, boxstyle="round,pad=0,rounding_size=2.2", facecolor=SHADE,
                                edgecolor="none", zorder=0))
    for (xa, ya), (xb, yb) in (((bx1, by0), (ZOOM_X, zy + 1.0)), ((bx1, by1), (ZOOM_X, zy + zh - 1.0))):
        ov.plot([xa, xb], [ya, yb], color=INK, lw=0.6, ls=(0, (1, 1.6)), zorder=2)
    zoom = mpimg.imread(CARDS / f"{stem}_zoom.png")
    axz = S.axes_mm(fig, ZOOM_X, zy, ZOOM_W, zh); im = axz.imshow(zoom, interpolation="lanczos"); axz.axis("off")
    r_px = 2.2 * W / ZOOM_W                                   # same corner radius as the shaded panel, in image pixels
    clip = FancyBboxPatch((0, 0), W, H, boxstyle=f"round,pad=0,rounding_size={r_px}", transform=axz.transData,
                          facecolor="none", edgecolor="none")
    axz.add_patch(clip); im.set_clip_path(clip)
    z2mm = lambda px, py: (ZOOM_X + px / W * ZOOM_W, zy + py / H * zh)  # noqa: E731
    return meta, z2mm, o2mm, (zy, zh)


def leader(cv, anchor, text_xy, s, col, ha=None):
    ha = "right" if text_xy[0] < anchor[0] else "left"    # text always on the far side of its leader
    cv.plot([anchor[0], text_xy[0]], [anchor[1], text_xy[1]], color=col, lw=0.6, zorder=8)
    cv.add_patch(Circle(anchor, 0.35, facecolor=col, edgecolor="none", zorder=9))
    T(cv, text_xy[0] + (-0.6 if ha == "right" else 0.6), text_xy[1], s, ha=ha, color=col, fontweight="bold", zorder=9)


def distance(cv, a, b, s, label_dx=1.2):
    cv.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=0.9, ls=(0, (1.2, 1.0)), zorder=8)
    T(cv, (a[0] + b[0]) / 2 + label_dx, (a[1] + b[1]) / 2, s, ha="left", zorder=9,
      bbox=dict(facecolor=SHADE, edgecolor="none", pad=0.6))


def facts(cv, top, rows, x=FACT_X, vx=FACT_X + 21.0):
    for k, (lab, val) in enumerate(rows):
        y = top + 10.5 + 4.2 * k
        T(cv, x, y, lab, fontweight="bold")
        T(cv, vx, y, val)


def panel_d(fig, cv, top: float) -> None:
    cv_base = cv
    title(cv, 6.0, top + 1.2, "G830 resembles a kinase N-terminal lobe")
    tm_o = json.loads((CARDS / "g830.json").read_text())["tm_ref"]
    rich(cv, 6.0, top + 5.6, [("G830", NOVEL_DARK, "bold"), ("  ///  ", INK, "normal"), ("OspG kinase N-lobe", REF_DARK, "bold"),
                               (f"   TM-score {tm_o:.2f}", INK, "normal")])
    meta, z2mm, _, _ = card(fig, cv, top, "g830")
    cv = overlay(fig)
    L = meta["labels"]
    lys, glu = z2mm(*L["Lys47"]), z2mm(*L["Glu72"])
    leader(cv, lys, (ZOOM_X + 6.5, lys[1] + 3.5), "Lys47", NOVEL_DARK, "left")
    leader(cv, z2mm(*L["Lys53"]), (ZOOM_X + ZOOM_W - 6.0, lys[1] + 5.5), "Lys53", REF_DARK, "right")
    leader(cv, glu, (ZOOM_X + 6.5, glu[1] - 3.0), "Glu72", NOVEL_DARK, "left")
    leader(cv, z2mm(*L["Glu72_ref"]), (ZOOM_X + ZOOM_W - 6.0, glu[1] - 4.5), "Glu72", REF_DARK, "right")
    dg = next(d for d in meta["distances"] if d["who"] == "g830")
    dr = next(d for d in meta["distances"] if d["who"] == "ref")
    distance(cv, z2mm(*dg["a"]), z2mm(*dg["b"]), f"{dg['d']:.1f} Å")

    sc = np.load(FAMILY_ANNOTATIONS / "examples/scores/N830.npy")
    pairs = pd.read_csv(DOMAIN_ARCHITECTURES / "closest_cath_matches.tsv", sep="\t")
    g = pairs[(pairs.set == "novel") & (pairs.id == 830)].iloc[0]
    arch = json.loads((DOMAIN_ARCHITECTURES / "g830_arch.json").read_text())
    cv = cv_base
    n_aph = int(pd.Series([a["next"] for a in arch]).str.startswith("3.90.1200").sum())
    facts(cv, top, [("Family", "760 S50 clusters, 5,083 domains"),
                    ("Profiles", "no Pfam or TEDLH match"),
                    ("Active site", f"β3-Lys–αC-Glu, {dg['d']:.1f} Å (OspG {dr['d']:.1f} Å)"),
                    ("Conservation", "Lys47 is the top-ranked residue"),
                    ("ContrasTED", f"d {g.d_pair:.2f}; nearest N-lobe {g.d_nn:.2f}")])
    yc = top + 37.5
    T(cv, FACT_X, yc - 4.0, f"Chain: kinase C-lobe follows in {n_aph}/{len(arch)} members", fontweight="bold")
    L_, x0, x1 = 520.0, FACT_X, 178.0
    sx = lambda r: x0 + (x1 - x0) * r / L_  # noqa: E731
    cv.plot([sx(1), sx(L_)], [yc, yc], color=GREY_LIGHT, lw=1.0, zorder=1)
    for a, b, col, lab, tc in [(2, 124, NOVEL, "G830", "white"), (131, 345, KNOWN, "kinase C-lobe", INK),
                               (352, 512, KNOWN_LIGHT, "P-loop", INK)]:
        C.box(cv, sx(a), yc - 2.3, sx(b) - sx(a), 4.6, face=col, edge="none", r=0.8, z=3)
        T(cv, (sx(a) + sx(b)) / 2, yc, lab, ha="center", color=tc, fontsize=FS, zorder=4)
    src(panel="c", reference="4q5eA01 (Shigella OspG kinase, CATH 3.30.200.20)", tm_norm_ref=tm_o,
        lys_nz_shift=round(meta["lys_shift"], 2), glu_cd_shift=round(meta["glu_shift"], 2),
        g830_salt_bridge_nz_oe=round(dg["d"], 2), ospg_salt_bridge_nz_oe=round(dr["d"], 2),
        lys47_scorecons=round(float(sc[45]), 3), lys47_rank=int((sc > sc[45]).sum()) + 1,
        d_pair=round(g.d_pair, 3), d_nearest_cath=round(g.d_nn, 3), nearest_sf=g.nn_sf,
        architecture="A0A1Y2R010: TED01 2-124 G830; TED02 131-345 3.90.1200.10 (APH C-lobe); TED03 352-512 3.40.50.300",
        sampled=len(arch), next_aph_fold=n_aph)


def panel_e(fig, cv, top: float) -> None:
    title(cv, 6.0, top + 1.2, "G1429 has a conserved disulfide core and no structural match")
    fs = pd.read_csv(DOMAIN_ARCHITECTURES / "fs1429.m8", sep="\t", header=None)
    best_tm = float(fs[3].max())
    rich(cv, 6.0, top + 5.6, [("G1429", NOVEL_DARK, "bold"), (f"   best CATH TM-score {best_tm:.2f}", INK, "normal")])
    meta, z2mm, o2mm, (zy, zh) = card(fig, cv, top, "g1429")
    cv0, cv = cv, overlay(fig)
    pts = {k: z2mm(*v) for k, v in meta["labels"].items()}
    # label positions in mm relative to each anchor (hand-placed into open space)
    offs = {"Cys93": (-6.0, -5.5, "right"), "Cys153": (5.5, -7.0, "left"), "Cys154": (-4.0, 7.0, "right"), "Cys166": (6.0, 4.0, "left")}
    for k, (px, py) in pts.items():
        dx, dy, ha = offs[k]
        leader(cv, (px, py), (px + dx, py + dy), k, NOVEL_DARK, ha)
    c28 = o2mm(*meta["c28_c61"])
    leader(cv, c28, (c28[0] + 3.0, c28[1] - 5.5), "Cys28–Cys61", NOVEL_DARK, "left")
    arch = json.loads((DOMAIN_ARCHITECTURES / "g1429_arch.json").read_text())
    single = sum(a["n_dom"] == 1 for a in arch)
    cv = cv0
    facts(cv, top, [("Family", "452 S50 clusters, 1,158 domains"),
                    ("Fold", "no CATH, ECOD or PDB match"),
                    ("Profiles", "Pfam-dark"),
                    ("Core", "Cys153–Cys154 bridge two disulfides"),
                    ("Conservation", "all six Cys ScoreCons ≥ 0.71"),
                    ("Context", f"fungal; single-domain in {single}/{len(arch)}")])
    src(panel="d", group=1429, anchor="AF-A0A0B4HA38-F1-model_v4_TED01", s50=452, domains=1158, best_cath50_tm=round(best_tm, 3),
        sampled=len(arch), single_domain=single, kingdom="Eukaryota; Fungi, Ascomycota in 15/15 checked",
        disulfides="C28-C61, C93-C153, C154-C166 (S-S %s A; ScoreCons 0.71-1.00)" % ", ".join(f"{d['d']:.2f}" for d in meta["distances"]))


def build() -> None:
    fig, cv = C.new_fig(HEIGHT)
    S.letter(fig, 0.5, 0.5, "a"); panel_a(cv, 1.5)
    r2 = 33.0
    S.letter(fig, 0.5, r2, "b"); panel_b(cv, r2)
    r3 = 88.0
    cv.plot([4.0, 176.0], [r3 - 3.0, r3 - 3.0], color=TRACK, lw=0.6)
    S.letter(fig, 0.5, r3, "c"); panel_d(fig, cv, r3)
    r4 = r3 + 52.0
    S.letter(fig, 0.5, r4, "d"); panel_e(fig, cv, r4)
    issues = C.save(fig, STEM, SOURCE)
    print("audit issues:", len(issues), issues[:10])


if __name__ == "__main__":
    build()
