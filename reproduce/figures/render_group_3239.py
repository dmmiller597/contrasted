"""Render G3239 (AF-A0A7W7FRY3-F1-model_v4_TED01) superposed on Bacillus halodurans DERA (PDB 6D33)
in the exact Shida et al. 2026 + fig6_cards_renders.py Option B style (crimson query, sky reference).

    /opt/homebrew/bin/pymol -cq reproduce/figures/render_group_3239.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from pymol import cmd

ROOT = Path(__file__).resolve().parents[2]
E1 = ROOT / "outputs/analysis/superfamily_validation/conserved_sites"
OUT = ROOT / "outputs/analysis/superfamily_validation/structure_cards"
OUT.mkdir(parents=True, exist_ok=True)

G3239 = E1 / "pdb/AF-A0A7W7FRY3-F1-model_v4_TED01.pdb"
DERA = E1 / "ref/6d33A.pdb"

NOVEL, NOVEL_DARK = "#bd3106", "#8d1c06"
REF, REF_DARK = "#89a6bb", "#44728c"
W, H = 1600, 1200
FOV = 20.0


def hexrgb(h: str) -> list[float]:
    return [int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)]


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
    for name, hexv in (("novel", NOVEL), ("novel_d", NOVEL_DARK), ("ref", REF), ("ref_d", REF_DARK)):
        cmd.set_color(name, hexrgb(hexv))


def project(view, xyz) -> list[float]:
    v = np.asarray(view)
    c = (np.asarray(xyz) - v[12:15]) @ v[:9].reshape(3, 3) + v[9:12]
    hh = -v[11] * np.tan(np.radians(FOV / 2))
    return [float(W / 2 + c[0] / hh * H / 2), float(H / 2 - c[1] / hh * H / 2)]


def orient_to(site_sel: str, obj_sel: str, turn: tuple[str, float] | None = None) -> None:
    """Point active site straight at viewer (down the TIM barrel axis)."""
    cmd.orient(obj_sel)
    v = list(cmd.get_view())
    R = np.array(v[:9]).reshape(3, 3)
    cen = np.asarray(cmd.get_coords(f"({obj_sel}) and name CA")).mean(0)
    u = (np.asarray(cmd.get_coords(site_sel)).mean(0) - cen) @ R
    u /= np.linalg.norm(u)
    z = np.array([0.0, 0.0, 1.0])
    ax = np.cross(u, z)
    s, c = np.linalg.norm(ax), float(u @ z)
    if s > 1e-6:
        ax /= s
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        t = np.arctan2(s, c)
        R = R @ (np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K).T
    # Keep Glu114 on left and Lys173/Lys205 spread vertically on right for clean horizontal label space
    v[:9] = R.flatten().tolist()
    cmd.set_view(v)
    if turn:
        cmd.turn(*turn)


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


def nearest(sel_a: str, sel_b: str) -> tuple[np.ndarray, np.ndarray, float]:
    A, B = np.asarray(cmd.get_coords(sel_a)), np.asarray(cmd.get_coords(sel_b))
    d = np.linalg.norm(A[:, None] - B[None], axis=-1)
    i, j = np.unravel_index(d.argmin(), d.shape)
    return A[i], B[j], float(d[i, j])


def render_g3239() -> None:
    mat = OUT / "tm_mat_g3239.txt"
    out = subprocess.run(["/opt/homebrew/bin/TMalign", str(G3239), str(DERA), "-m", str(mat)], capture_output=True, text=True).stdout
    rows = [ln.split() for ln in mat.read_text().splitlines()[2:5]]
    t = np.array([float(r[1]) for r in rows])
    U = np.array([[float(x) for x in r[2:5]] for r in rows])
    tm_ref = float([ln for ln in out.splitlines() if "Structure_2" in ln and "TM-score" in ln][0].split("=")[1].split()[0])
    tm_q = float([ln for ln in out.splitlines() if "Structure_1" in ln and "TM-score" in ln][0].split("=")[1].split()[0])

    cmd.reinitialize()
    style()
    cmd.load(str(G3239), "g")
    cmd.load(str(DERA), "d")
    cmd.remove("hydro")
    cmd.remove("not alt ''+A")
    cmd.load_coords((np.array([a.coord for a in cmd.get_model("g").atom]) @ U.T + t).tolist(), "g")
    cmd.hide("everything")

    gs = "g and resi 114+173+205 and not name N+C+O"
    ds = "d and resi 92+155+184 and not name N+C+O"

    # Overview: TIM-barrel looking down the active-site pore
    cmd.show("cartoon", "g or d")
    cmd.color("novel", "g")
    cmd.color("ref", "d")
    cmd.set("cartoon_transparency", 0.42, "d")
    cmd.show("sticks", f"{gs} or {ds}")
    cmd.color("novel_d", f"{gs} and elem C")
    cmd.color("ref_d", f"{ds} and elem C")
    cmd.color("blue", f"({gs} or {ds}) and elem N")
    cmd.color("red", f"({gs} or {ds}) and elem O")

    # Overview: classic TIM-barrel top-down view along the barrel pore (cmd.orient aligns shortest axis = pore axis along Z)
    cmd.orient("g")
    # Ensure the active-site mouth faces TOWARDS the viewer (+Z in camera coordinates)
    v = list(cmd.get_view())
    R = np.array(v[:9]).reshape(3, 3)
    cen = np.asarray(cmd.get_coords("g and name CA")).mean(0)
    site_c = np.asarray(cmd.get_coords("g and resi 114+173+205 and name CA")).mean(0)
    if ((site_c - cen) @ R)[2] < 0:
        cmd.turn("y", 180)
    # Subtle tilt so crimson G3239 and sky-dark DERA side chains separate crisply in depth
    cmd.turn("x", 18)
    cmd.turn("y", -14)
    cmd.zoom("g or d", 2.0)
    over = cmd.get_view()
    png("g3239_overview")

    # Zoom: exact same orientation, centred on the 3 catalytic residue pairs; faded barrel background
    site = np.asarray(
        cmd.get_coords("(g and resi 114+173+205 and name CA+CD+NZ) or (d and resi 92+155+184 and name CA+CG+NZ)")
    ).mean(0)
    HALF = 8.4
    zv = zoom_view(over, site, HALF)
    cmd.set_view(zv)
    cmd.set("cartoon_transparency", 0.80, "g")
    cmd.set("cartoon_transparency", 0.86, "d")
    cmd.set("stick_radius", 0.38, gs)
    cmd.set("stick_radius", 0.30, ds)
    cmd.set("stick_transparency", 0.0, ds)
    cmd.show("spheres", f"({gs}) and name NZ+OE1+OE2")
    cmd.show("spheres", f"({ds}) and name NZ+OD1+OD2")
    cmd.set("sphere_scale", 0.28)
    png("g3239_zoom", opaque=False)

    oe_g, nz173_g, d_e_k173 = nearest("g and resi 114 and name OE1+OE2", "g and resi 173 and name NZ")
    oe2_g, nz205_g, d_e_k205 = nearest("g and resi 114 and name OE1+OE2", "g and resi 205 and name NZ")
    od_d, nz155_d, d_d_k155 = nearest("d and resi 92 and name OD1+OD2", "d and resi 155 and name NZ")
    od2_d, nz184_d, d_d_k184 = nearest("d and resi 92 and name OD1+OD2", "d and resi 184 and name NZ")

    meta = {
        "box": box_in_overview(over, site, HALF),
        "labels": {
            "Glu114": project(zv, xyz("g and resi 114 and name CG")),
            "Lys173": project(zv, xyz("g and resi 173 and name CD")),
            "Lys205": project(zv, xyz("g and resi 205 and name CD")),
            "Asp92": project(zv, xyz("d and resi 92 and name CB")),
            "Lys155": project(zv, xyz("d and resi 155 and name CD")),
            "Lys184": project(zv, xyz("d and resi 184 and name CD")),
        },
        "distances": [
            {"a": project(zv, oe_g), "b": project(zv, nz173_g), "d": d_e_k173, "who": "g3239_ek173"},
            {"a": project(zv, oe2_g), "b": project(zv, nz205_g), "d": d_e_k205, "who": "g3239_ek205"},
            {"a": project(zv, od_d), "b": project(zv, nz155_d), "d": d_d_k155, "who": "dera_dk155"},
            {"a": project(zv, od2_d), "b": project(zv, nz184_d), "d": d_d_k184, "who": "dera_dk184"},
        ],
        "tm_ref": tm_ref,
        "tm_q": tm_q,
        "shifts": {
            "E114_D92": float(np.linalg.norm(xyz("g and resi 114 and name CD") - xyz("d and resi 92 and name CG"))),
            "K173_K155": float(np.linalg.norm(xyz("g and resi 173 and name NZ") - xyz("d and resi 155 and name NZ"))),
            "K205_K184": float(np.linalg.norm(xyz("g and resi 205 and name NZ") - xyz("d and resi 184 and name NZ"))),
        },
        "size": [W, H],
    }
    (OUT / "g3239.json").write_text(json.dumps(meta, indent=1))
    print("G3239 rendered to", OUT)
    print("Labels (px):", meta["labels"])
    print("Dists (A):", [(d["who"], round(d["d"], 2)) for d in meta["distances"]])
    print("Shifts (A):", {k: round(v, 2) for k, v in meta["shifts"].items()})


render_g3239()
