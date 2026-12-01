"""Render G2989 (AF-A0A4Y8UW81-F1-model_v4_TED02) — putative novel all-alpha fold with a conserved
catalytic-like cleft (inner triad His357-Glu381-Asp395 + rim salt bridge Lys380-Asp384):
  - Overview: ConSurf-style ScoreCons conservation mapping (stone grey -> deep burgundy)
  - Zoom: bold dark-crimson inner triad + refined terracotta rim salt bridge (only the 5 labelled residues)

    /opt/homebrew/bin/pymol -cq reproduce/figures/render_group_2989.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pymol import cmd

ROOT = Path(__file__).resolve().parents[2]
E1 = ROOT / "outputs/analysis/superfamily_validation/conserved_sites"
OUT = ROOT / "outputs/analysis/superfamily_validation/structure_cards"
OUT.mkdir(parents=True, exist_ok=True)

G2989 = E1 / "pdb/AF-A0A4Y8UW81-F1-model_v4_TED02.pdb"
SC_2989 = E1 / "scores/N2989.npy"

NOVEL, NOVEL_DARK = "#bd3106", "#8d1c06"
SECOND_SHELL = "#c96d52"
W, H = 1600, 1200
FOV = 20.0


def hexrgb(h: str) -> list[float]:
    return [int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)]


def interp_cons_color(val: float) -> list[float]:
    """Smooth 5-stop ConSurf-style ramp harmonized with the paper's crimson palette."""
    stops = [
        (0.00, hexrgb("#d6d8db")),
        (0.42, hexrgb("#dcd5d2")),
        (0.68, hexrgb("#e2967d")),
        (0.84, hexrgb("#bd3106")),
        (1.00, hexrgb("#781102")),
    ]
    v = float(np.clip(val, 0.0, 1.0))
    for (x0, c0), (x1, c1) in zip(stops[:-1], stops[1:]):
        if v <= x1:
            t = (v - x0) / max(x1 - x0, 1e-6)
            return [c0[i] + t * (c1[i] - c0[i]) for i in range(3)]
    return stops[-1][1]


def style() -> None:
    cmd.bg_color("white")
    for k, v in {
        "orthoscopic": 1,
        "ray_shadows": 0,
        "ambient": 0.5,
        "direct": 0.55,
        "reflect": 0.25,
        "specular": 0.15,
        "antialias": 2,
        "cartoon_fancy_helices": 1,
        "cartoon_smooth_loops": 1,
        "cartoon_highlight_color": -1,
        "cartoon_discrete_colors": 1,
        "ray_trace_mode": 1,
        "ray_trace_color": "grey40",
        "ray_trace_gain": 0.12,
        "field_of_view": FOV,
        "depth_cue": 0,
        "stick_radius": 0.34,
        "sphere_scale": 0.42,
    }.items():
        cmd.set(k, v)
    for name, hexv in (("novel", NOVEL), ("novel_d", NOVEL_DARK), ("second_s", SECOND_SHELL)):
        cmd.set_color(name, hexrgb(hexv))


def project(view, xyz) -> list[float]:
    v = np.asarray(view)
    c = (np.asarray(xyz) - v[12:15]) @ v[:9].reshape(3, 3) + v[9:12]
    hh = -v[11] * np.tan(np.radians(FOV / 2))
    return [float(W / 2 + c[0] / hh * H / 2), float(H / 2 - c[1] / hh * H / 2)]


def zoom_view(overview, centre, half_height: float) -> list[float]:
    v = list(overview)
    hh_over = -v[11] * np.tan(np.radians(FOV / 2))
    v[12:15] = [float(x) for x in centre]
    v[9], v[10] = 0.0, 0.0
    v[11] = v[11] * half_height / hh_over
    v[15], v[16] = -v[11] - 60.0, -v[11] + 60.0
    return v


def box_in_overview(overview, centre, half_height: float) -> dict:
    v = np.asarray(overview)
    hh_over = -v[11] * np.tan(np.radians(FOV / 2))
    cx, cy = project(overview, centre)
    s = half_height / hh_over
    return {"x0": cx - s * W / 2, "x1": cx + s * W / 2, "y0": cy - s * H / 2, "y1": cy + s * H / 2}


def png(name: str, opaque: bool = True) -> None:
    cmd.set("ray_opaque_background", 1 if opaque else 0)
    cmd.png(str(OUT / f"{name}.png"), width=W, height=H, dpi=300, ray=1)


def xyz(sel: str) -> np.ndarray:
    return np.asarray(cmd.get_coords(sel))[0]


def render_g2989() -> None:
    scores = np.load(SC_2989)
    cmd.reinitialize()
    style()
    cmd.load(str(G2989), "g")
    cmd.remove("hydro")
    cmd.hide("everything")
    cmd.show("cartoon", "g")

    res_nums = []
    seen = set()
    for a in cmd.get_model("g and name CA").atom:
        ri = int(a.resi)
        if ri not in seen:
            seen.add(ri)
            res_nums.append(ri)
    assert len(res_nums) == len(scores)
    for ri, sc in zip(res_nums, scores):
        cname = f"sc_{ri}"
        cmd.set_color(cname, interp_cons_color(float(sc)))
        cmd.color(cname, f"g and resi {ri}")

    triad_sel = "g and resi 357+381+395 and not name N+C+O"
    rim_sel = "g and resi 380+384 and not name N+C+O"

    cmd.show("sticks", triad_sel)
    cmd.set("stick_radius", 0.34, triad_sel)
    cmd.color("novel_d", f"{triad_sel} and elem C")
    cmd.color("blue", f"{triad_sel} and elem N")
    cmd.color("red", f"{triad_sel} and elem O")

    # Orient camera along outward normal of the His357-Glu381-Asp395 triad with rx=48, ry=-5 deg tilt
    pH = xyz("g and resi 357 and name NE2")
    pE = xyz("g and resi 381 and name OE1")
    pD = xyz("g and resi 395 and name OD2")
    cen = np.asarray(cmd.get_coords("g and name CA")).mean(0)
    tri_c = (pH + pE + pD) / 3.0
    z_ax = np.cross(pE - pH, pD - pH)
    z_ax /= np.linalg.norm(z_ax)
    if float(z_ax @ (tri_c - cen)) < 0:
        z_ax = -z_ax
    pts = np.asarray(cmd.get_coords("g and name CA")) - cen
    pts_p = pts - np.outer(pts @ z_ax, z_ax)
    x_ax = np.linalg.eigh(np.cov(pts_p.T))[1][:, -1]
    x_ax = x_ax - (x_ax @ z_ax) * z_ax
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    R0 = np.column_stack([x_ax, y_ax, z_ax])
    rx, ry = np.radians(48.0), np.radians(-5.0)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(rx), -np.sin(rx)], [0.0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0.0, np.sin(ry)], [0.0, 1.0, 0.0], [-np.sin(ry), 0.0, np.cos(ry)]])
    R = R0 @ Rx @ Ry
    cmd.orient("g")
    v = list(cmd.get_view())
    v[:9] = R.flatten().tolist()
    cmd.set_view(v)
    cmd.zoom("g", 2.0)
    over = cmd.get_view()
    png("g2989_overview")

    # Zoom: centred on the 5 labelled cleft residues (bold inner triad + refined terracotta rim pair)
    site = np.asarray(cmd.get_coords("g and resi 357+380+381+384+395 and (sidechain or name CA)")).mean(0)
    HALF = 8.4
    zv = zoom_view(over, site, HALF)
    cmd.set("cartoon_transparency", 0.76, "g")

    cmd.show("sticks", rim_sel)
    cmd.set("stick_radius", 0.25, rim_sel)
    cmd.color("second_s", f"{rim_sel} and elem C")
    cmd.color("blue", f"{rim_sel} and elem N")
    cmd.color("red", f"{rim_sel} and elem O")

    cmd.set("stick_radius", 0.35, triad_sel)
    cmd.show("spheres", "(g and resi 357 and name NE2) or (g and resi 381 and name OE1) or (g and resi 395 and name OD2)")
    cmd.set("sphere_scale", 0.24)
    cmd.set_view(zv)
    png("g2989_zoom", opaque=False)

    p_h = xyz("g and resi 357 and name NE2")
    p_e = xyz("g and resi 381 and name OE1")
    p_d = xyz("g and resi 395 and name OD2")
    p_k80 = xyz("g and resi 380 and name NZ")
    p_d84 = xyz("g and resi 384 and name OD2")
    tri_cen = (p_h + p_e + p_d) / 3.0

    meta = {
        "box": box_in_overview(over, site, HALF),
        "labels": {
            "His357": project(zv, xyz("g and resi 357 and name CG")),
            "Glu381": project(zv, xyz("g and resi 381 and name CG")),
            "Asp395": project(zv, xyz("g and resi 395 and name CG")),
            "Lys380": project(zv, xyz("g and resi 380 and name CD")),
            "Asp384": project(zv, xyz("g and resi 384 and name CG")),
        },
        "centre": project(zv, tri_cen),
        "centre_dists": [float(np.linalg.norm(p - tri_cen)) for p in (p_h, p_e, p_d)],
        "distances": [
            {"a": project(zv, p_h), "b": project(zv, p_d), "d": float(np.linalg.norm(p_h - p_d)), "pair": "His357-Asp395"},
            {"a": project(zv, p_h), "b": project(zv, p_e), "d": float(np.linalg.norm(p_h - p_e)), "pair": "His357-Glu381"},
            {"a": project(zv, p_e), "b": project(zv, p_d), "d": float(np.linalg.norm(p_e - p_d)), "pair": "Glu381-Asp395"},
            {"a": project(zv, p_k80), "b": project(zv, p_d84), "d": float(np.linalg.norm(p_k80 - p_d84)), "pair": "Lys380-Asp384"},
        ],
        "size": [W, H],
    }
    (OUT / "g2989.json").write_text(json.dumps(meta, indent=1))
    print("G2989 rendered to", OUT)
    print("Labels (px):", {k: [round(x, 1) for x in v] for k, v in meta["labels"].items()})
    print("Dists (A):", [(d["pair"], round(d["d"], 2)) for d in meta["distances"]])


render_g2989()
