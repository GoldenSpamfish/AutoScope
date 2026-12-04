"""Pass 2 Concept 2 (Polish Round 2) — 3-Part Sculpted XY Open-Deck System (`Fridge_Bracket` Aesthetic).

Generates THREE clean bottom-up Tier-1 SolidCraft parts (following `solidcraft-bottom-up/SKILL.md` + `#154` fixes):
  1. `cad/parts/02_xy_open_carrier.sc`  -> 1 closed body `P2_XY_OpenDeck_Carrier` (Forest/Teal-Slate `[42, 108, 102]`)
     - Horizontal sculpted open deck + Servo Y open underside shelf (ZERO box cages, ZERO Bay 1/2 Z-trap lugs!)
     - Rear deck (`Y > +8.5`) stays strictly `X >= 60.8` + `Ø43.2 mm` relief below `Z = 124.2` so `SubAsm_Carrier`
       (`Carrier + XL430_XY_Y + PinionY`) slides 100% straight in along `+Y` (`-Y` radial herringbone disengagement!)
     - `4x M3` direct-tap (`Ø2.8 x 11.0 mm`) clamp bores + `3x M3` flush counterbored wing-mount bores (`+Z`) +
       `8x` unobstructed vertical bench hex-driver access holes (`4x Servo Y M2.5` + `4x Pinion Y M2`)!
  2. `cad/parts/02_xy_servox_wing.sc`   -> 1 closed body `P2_XY_ServoX_Wing` (Forest/Teal-Slate `[42, 108, 102]`)
     - Rigid bolt-on **Closed-Portal Open U-Wing** (`Rear Spine Wall` + `Open Lower Wing` + `Front Portal Column`!)
     - Eliminates `Servo_X` cantilever diving-board deflection (~15x stiffer!) AND solves the orthogonal herringbone
       kinematic deadlock: `SubAsm_ServoX_Wing` (`Wing + XL430_XY_X + PinionX`) slides 100% straight in along `-X`
       (`+X` radial herringbone mesh!), then locks up into `Carrier` via `3x M3x20 SHCS` from `+Z`!
     - Prints flat on `+X = 93.50 mm` (`bed_normal = [1, 0, 0]`) with **0.0% overhang** & continuous U-frame fibers!
  3. `cad/parts/02_xy_saddle_clamp.sc`  -> 1 closed body `P2_XY_FrontRight_Saddle` (Sage `[68, 140, 130]`)
     - Explicit `2.20 mm` vertical clamping pinch seam (`Z = [130.00, 132.20]`) — zero preload short-circuit!
     - **Dual Over-Stage Positive Top Grab Lips** (`Front Lip Y=[-67.2, -43.0]` + `Right-Rear Lip X=[53.0, 74.5], Y=[-22.0, +12.0]`,
       leaving `Y=[-43.0, -22.0]` open for `Stage_X_Carriage` clip across `dX=0..+60 mm`!) right beside ALL 4 `M3x30` bolts ->
       eliminates right-side prying completely!

Runs 5-state B-Rep integration audit (against ALL Tier-0 parts + real `02_xy_herringbone_gears.sc` + `XL430`s),
runs `scripts/sc_dfm_lint.py` on ALL 3 parts, renders studio inspection previews, and writes `scans/analysis/p2_xy_plates_meta.json`.

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -u -m scripts.sc_p2_xy_plates
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts import sc_dfm_lint as DFM
from scripts import sc_helpers as SC

# Output paths
CARRIER_SC = SC.PARTS_DIR / "02_xy_open_carrier.sc"
WING_SC = SC.PARTS_DIR / "02_xy_servox_wing.sc"
SADDLE_SC = SC.PARTS_DIR / "02_xy_saddle_clamp.sc"
META_JSON = SC.REPO_ROOT / "scans" / "analysis" / "p2_xy_plates_meta.json"
SHOT_DIR = SC.REPO_ROOT / "scans" / "analysis" / "p2_xy_plates_check"
DFM_DIR = SC.REPO_ROOT / "scans" / "analysis" / "p2_xy_dfm"

# Pass 2 Concept 2 Palette (`#138`)
COLOR_CARRIER = [42, 108, 102]   # Forest / Teal-Slate
COLOR_WING = [52, 124, 116]      # Slightly lighter Teal-Slate for crisp visual separation of bolt-on portal wing
COLOR_SADDLE = [68, 140, 130]    # Lighter Sage

# Shared Exact Concept 2 Coordinates
KX, KY = 45.5, 24.5
XY_C = 32.0
SY_X, SY_Y, SY_Z0 = KX, KY - XY_C, 89.00          # (45.5, -7.5, 89.00), horn +Z at Z=109.90
SX_X, SX_Y, SX_Z0 = KX + XY_C, KY, 92.50          # (77.5, 24.5, 92.50), horn -Z at Z=71.60

MAT_SERVO_Y = [1.0, 0.0, 0.0, SY_X, 0.0, 1.0, 0.0, SY_Y, 0.0, 0.0, 1.0, SY_Z0]
MAT_SERVO_X = [-1.0, 0.0, 0.0, SX_X, 0.0, 1.0, 0.0, SX_Y, 0.0, 0.0, -1.0, SX_Z0]

# 4x Identical M3x30 Direct-Tap Clamp Bolts (ALL 4 sit on Z=155.0 right beside solid over-stage grab pads!)
CLAMP_BOLTS_XY: List[Dict[str, Any]] = [
    {"name": "XY_Clamp_M3_FrontL", "x": 34.0, "y": -61.0, "z_top": 155.0, "z_seat": 150.5, "shaft_len": 30.0},
    {"name": "XY_Clamp_M3_FrontR", "x": 54.0, "y": -61.0, "z_top": 155.0, "z_seat": 150.5, "shaft_len": 30.0},
    {"name": "XY_Clamp_M3_RightF", "x": 66.6, "y": -48.5, "z_top": 155.0, "z_seat": 150.5, "shaft_len": 30.0},
    {"name": "XY_Clamp_M3_RightR", "x": 66.6, "y": -4.0,  "z_top": 155.0, "z_seat": 150.5, "shaft_len": 30.0},
]

# 3x Identical M3x20 Portal Wing Bolts from +Z (Carrier CB Z=[129.35, 132.85] -> Wing direct-tap Ø2.8 Z=[107.0, 119.0]!)
# RearL/RearR at Y=49.3 -> +3.80 mm clear of Stage_X_Carriage (Y_max=45.50 > 3.35 mm hex-driver R!) & 2.10 mm CB wall to Y_max=54.50!
WING_BOLTS_XY: List[Dict[str, Any]] = [
    {"name": "XY_Wing_M3_RearL", "x": 71.5, "y": 49.3,  "z_top": 132.85, "z_seat": 129.35, "shaft_len": 20.0},
    {"name": "XY_Wing_M3_RearR", "x": 86.5, "y": 49.3,  "z_top": 132.85, "z_seat": 129.35, "shaft_len": 20.0},
    {"name": "XY_Wing_M3_Front", "x": 84.5, "y": -18.5, "z_top": 132.85, "z_seat": 129.35, "shaft_len": 20.0},
]

# Servo Y & Servo X 4x M2.5 Mount Holes + Pinion Y 4x M2 Horn Access (world XY)
SERVO_Y_M25_XY = [(SY_X - 11.0, SY_Y - 32.0), (SY_X + 11.0, SY_Y - 32.0), (SY_X - 11.0, SY_Y + 8.0), (SY_X + 11.0, SY_Y + 8.0)]
SERVO_X_M25_XY = [(SX_X - 11.0, SX_Y - 32.0), (SX_X + 11.0, SX_Y - 32.0), (SX_X - 11.0, SX_Y + 8.0), (SX_X + 11.0, SX_Y + 8.0)]
PINION_Y_M2_XY = [(SY_X, SY_Y + 8.0), (SY_X, SY_Y - 8.0), (SY_X - 8.0, SY_Y), (SY_X + 8.0, SY_Y)]


def _xy(z: float, ox: float = 0.0, oy: float = 0.0) -> Dict[str, Any]:
    return {"origin": [ox, oy, z], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 1.0, 0.0]}


def _xz(y: float, ox: float = 0.0, oz: float = 0.0) -> Dict[str, Any]:
    """XZ plane with x_dir=+X, y_dir=+Z -> normal = -Y (direction='negative' extrudes along +Y)."""
    return {"origin": [ox, y, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _xz_plus_y(y: float, ox: float = 0.0, oz: float = 0.0) -> Dict[str, Any]:
    """XZ plane with x_dir=-X, y_dir=+Z -> normal = +Y (direction='negative' cuts along -Y)."""
    return {"origin": [ox, y, oz], "x_dir": [-1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _yz(x: float, oy: float = 0.0, oz: float = 0.0) -> Dict[str, Any]:
    """YZ plane with x_dir=+Y, y_dir=+Z -> normal = +X (direction='positive' extrudes +X, 'negative' extrudes -X)."""
    return {"origin": [x, oy, oz], "x_dir": [0.0, 1.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _rect_box_z(
    cmds: List[SC.Cmd],
    name: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    op: str = "join",
    body: str,
    feats: List[str],
    corner_r: float = 0.0,
) -> None:
    sk = f"{name}_Sk"
    ex = f"{name}_Ext"
    pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    cmds.append(SC.cmd("sketch.create", plane=_xy(z0), name=sk))
    cmds.extend(SC.rounded_polygon_cmds(pts, radii=corner_r, constrain=True))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance=f"{z1 - z0:.4f} mm",
            direction="positive",
            operation=op,
            targets=[body] if op in ("join", "cut") else None,
            body_name=body if op == "new" else None,
            name=ex,
        )
    )
    feats.extend([sk, ex])


def _poly_z(
    cmds: List[SC.Cmd],
    name: str,
    pts: Sequence[Sequence[float]],
    z0: float,
    z1: float,
    *,
    op: str = "new",
    body: str,
    feats: List[str],
    radii: Any = 0.0,
) -> None:
    sk = f"{name}_Sk"
    ex = f"{name}_Ext"
    cmds.append(SC.cmd("sketch.create", plane=_xy(z0), name=sk))
    cmds.extend(SC.rounded_polygon_cmds(pts, radii=radii, constrain=True))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance=f"{z1 - z0:.4f} mm",
            direction="positive",
            operation=op,
            targets=[body] if op in ("join", "cut") else None,
            body_name=body if op == "new" else None,
            name=ex,
        )
    )
    feats.extend([sk, ex])


def _holes_z(
    cmds: List[SC.Cmd],
    name: str,
    xy_list: Sequence[Tuple[float, float]],
    dia: Any,
    z0: float,
    z1: float,
    *,
    body: str,
    feats: List[str],
    direction: str = "positive",
) -> None:
    sk = f"{name}_Sk"
    ex = f"{name}_Cut"
    cmds.append(SC.cmd("sketch.create", plane=_xy(z0), name=sk))
    for cx, cy in xy_list:
        cmds.append(SC.dim_circle([cx, cy], dia))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance=f"{abs(z1 - z0):.4f} mm",
            direction=direction,
            operation="cut",
            targets=[body],
            name=ex,
        )
    )
    feats.extend([sk, ex])


# ==============================================================================
# Exact 1-Shot Exterior Edge Collector (Matches `sc_dfm_lint.py` Check 3!)
# ==============================================================================

def _collect_non_bed_exterior_edges(
    sc_path: Path,
    body_name: str,
    bed_normal: Sequence[float],
) -> List[List[float]]:
    """Return midpoints of ALL non-bed convex exterior edges (`plane|plane` + `plane|convex_arc_rim`)."""
    topo = DFM.extract_brep_data(sc_path, requested_bodies=[body_name], include_gears=False)[body_name]
    faces_raw = topo["faces"]
    edges_raw = topo["edges"]
    tester = DFM.WindingTester(topo["vertices"], topo["triangles"])
    face_by_name = {f["name"]: f for f in faces_raw}

    d_down = DFM._norm(np.asarray(bed_normal, dtype=np.float64))
    bmin = np.asarray(topo["measure"]["bbox"]["min"], dtype=np.float64)
    bmax = np.asarray(topo["measure"]["bbox"]["max"], dtype=np.float64)
    corners = np.array([
        [x, y, z]
        for x in (bmin[0], bmax[0])
        for y in (bmin[1], bmax[1])
        for z in (bmin[2], bmax[2])
    ])
    bed_proj_max = float(np.max(corners @ d_down))

    def _on_bed(st: np.ndarray, en: np.ndarray) -> bool:
        return abs(float(np.dot(st, d_down)) - bed_proj_max) < 0.35 and abs(float(np.dot(en, d_down)) - bed_proj_max) < 0.35

    picks: List[List[float]] = []
    pp_cands: List[Dict[str, Any]] = []
    probe_p: List[np.ndarray] = []
    probe_m: List[np.ndarray] = []

    arc_cands: List[List[float]] = []
    arc_in: List[np.ndarray] = []
    arc_out: List[np.ndarray] = []

    for e in edges_raw:
        nm = e.get("name", "")
        if "|" not in nm:
            continue
        elen = float(e.get("length", 0.0))
        if elen < 0.4:
            continue
        fa_nm, fb_nm = DFM._split_edge_faces(nm)
        fa = face_by_name.get(fa_nm)
        fb = face_by_name.get(fb_nm)
        if not fa or not fb:
            continue
        fa_base = fa_nm.split("#", 1)[0]
        fb_base = fb_nm.split("#", 1)[0]
        if ":blend(" in fa_base or ":blend(" in fb_base or ":chamfer(" in fa_base or ":chamfer(" in fb_base:
            continue
        st = np.asarray(e["start"], dtype=np.float64)
        en = np.asarray(e["end"], dtype=np.float64)
        mid = np.asarray(e["mid"], dtype=np.float64)
        if _on_bed(st, en):
            continue

        if fa.get("plane_normal") and fb.get("plane_normal"):
            na = DFM._norm(np.asarray(fa["plane_normal"], dtype=np.float64))
            nb = DFM._norm(np.asarray(fb["plane_normal"], dtype=np.float64))
            turn_deg = math.degrees(math.acos(float(np.clip(np.dot(na, nb), -1.0, 1.0))))
            if turn_deg < 40.0:
                continue
            t_vec = en - st
            t_len = float(np.linalg.norm(t_vec))
            if t_len < 1e-4:
                continue
            u_cand = DFM._norm(np.cross(t_vec / t_len, na))
            if float(np.linalg.norm(u_cand)) < 1e-4:
                continue
            eps = 0.20
            pp_cands.append({"mid": mid, "na": na, "nb": nb, "u_cand": u_cand})
            probe_p.append(mid + eps * u_cand - eps * na)
            probe_m.append(mid - eps * u_cand - eps * na)

        elif (fa.get("plane_normal") and fb.get("cylinder")) or (fb.get("plane_normal") and fa.get("cylinder")):
            pf = fa if fa.get("plane_normal") else fb
            cf = fb if fa.get("plane_normal") else fa
            cyl = cf["cylinder"]
            rad = float(cyl["radius"])
            pn = DFM._norm(np.asarray(pf["plane_normal"], dtype=np.float64))
            ax = DFM._norm(np.asarray(cyl["axis"], dtype=np.float64))
            if 0.75 <= rad <= 8.5 and abs(float(np.dot(pn, ax))) > 0.90:
                org = np.asarray(cyl["origin"], dtype=np.float64)
                rv = (mid - org) - float(np.dot(mid - org, ax)) * ax
                rlen = float(np.linalg.norm(rv))
                if rlen > 1e-4:
                    r_hat = rv / rlen
                    eps = min(0.18, 0.2 * rad)
                    probe_base = mid - 0.25 * pn
                    arc_cands.append([round(float(c), 4) for c in mid])
                    arc_in.append(probe_base - eps * r_hat)
                    arc_out.append(probe_base + eps * r_hat)

    if pp_cands:
        in_p = tester.contains(np.asarray(probe_p))
        in_m = tester.contains(np.asarray(probe_m))
        for i, pe in enumerate(pp_cands):
            if in_p[i] and not in_m[i]:
                uA = pe["u_cand"]
            elif in_m[i] and not in_p[i]:
                uA = -pe["u_cand"]
            else:
                continue
            if float(np.dot(uA, pe["nb"])) < -0.15:
                picks.append([round(float(c), 4) for c in pe["mid"]])

    if arc_cands:
        a_in = tester.contains(np.asarray(arc_in))
        a_out = tester.contains(np.asarray(arc_out))
        for i, mpt in enumerate(arc_cands):
            if a_in[i] and not a_out[i]:
                picks.append(mpt)

    return picks


# ==============================================================================
# PART 1: `cad/parts/02_xy_open_carrier.sc` (`P2_XY_OpenDeck_Carrier`)
# ==============================================================================

def _carrier_base_commands(
    exterior_chamfer_pts: Sequence[Sequence[List[float]]] = (),
) -> List[SC.Cmd]:
    body = "P2_XY_OpenDeck_Carrier"
    cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="P2_XY_OpenDeck_Carrier"),
        SC.add_param("print_clearance", "0.25 mm", comment="Standard FDM print clearance"),
        SC.add_param("m3_hole_dia", "3.4 mm", comment="M3 clearance bore diameter"),
        SC.add_param("m3_tap_dia", "2.8 mm", comment="M3 direct-tap bore diameter in PETG/PLA"),
        # 1. Bottom-Up Static Reference Context (`solidcraft-bottom-up/SKILL.md`)
        SC.insert_design(SC.PARTS_DIR / "00_stage_y_table.sc", name="Ref_Stage_Y_Table"),
        SC.insert_design(SC.PARTS_DIR / "00_xy_knobs.sc", name="Ref_XY_Knobs"),
        SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="Ref_XL430_XY_Y", matrix=MAT_SERVO_Y),
        SC.group_timeline("Reference Context", features=["Ref_Stage_Y_Table", "Ref_XY_Knobs", "Ref_XL430_XY_Y"]),
    ]

    # ------------------------------------------------------------------
    # Group 2: Monolithic Sculpted Horizontal Open Deck + Cantilever Wing-Mount Deck (ZERO Bay Lugs!)
    # ------------------------------------------------------------------
    f_deck: List[str] = []

    # 2a. Main Swept Deck Core (Z=[119.0, 130.0], 11.0 mm thick!):
    #     - Extends front-right portal mount ear out to (93.5, -24.0) -> receives Front Portal Column & M3 bolt (84.5, -18.5)!
    #     - Rear section (Y > 8.5) stays strictly X >= 60.8 (+0.8 mm clear of UpperY_Gear collar X_max=60.0 for straight +Y/-Y entry!)
    deck_pts = [
        [28.0, -67.2],
        [74.5, -67.2],
        [74.5, -25.0],
        [93.5, -25.0],
        [93.5, 54.5],
        [60.8, 54.5],
        [60.8, 8.5],
        [28.0, 8.5],
    ]
    deck_radii = [4.0, 4.0, 4.0, 4.0, 3.5, 2.5, 4.0, 4.0]
    _poly_z(cmds, "Deck_SweptCore", deck_pts, 119.0, 130.0, op="new", body=body, feats=f_deck, radii=deck_radii)

    # 2b. Raised Stage-Underside Mating Pad + Separate Portal Wing Mounting Deck (Z=[130.0, 132.85])
    #     - StagePad (X=[28.0, 60.8], Y=[-55.5, +8.5]): +0.15 mm clear of Stage_Y Z=133.0 & +0.40 mm clear of Saddle X=61.20!
    #     - WingPad (X=[75.5, 93.5] front ear + X=[60.8, 93.5], Y=[13.5, 54.5] rear deck): +1.0 mm clear of Saddle X=74.5
    #       & +1.5 mm clear of Saddle Y=12.0; leaves exact 2.20 mm pinch seam (Z=[130.0, 132.2]) everywhere under Saddle!
    stage_pad_pts = [
        [28.0, -55.5],
        [61.0, -55.5],
        [61.0, 7.5],
        [28.0, 7.5],
    ]
    _poly_z(cmds, "Deck_StagePad", stage_pad_pts, 130.0, 132.85, op="join", body=body, feats=f_deck, radii=[0.0, 2.0, 2.0, 0.0])

    wing_pad_pts = [
        [75.5, -25.0],
        [93.5, -25.0],
        [93.5, 54.5],
        [60.8, 54.5],
        [60.8, 13.5],
        [75.5, 13.5],
    ]
    _poly_z(cmds, "Deck_WingPad", wing_pad_pts, 130.0, 132.85, op="join", body=body, feats=f_deck, radii=[0.0, 4.0, 3.5, 2.5, 0.0, 2.0])

    # 2c. Rear Deck Underside Pocket (Z=[118.5, 124.2], X=[24.0, 60.8], Y=[-21.5, +9.0])
    #     + Ø43.2 mm (R=21.60 mm) Cylindrical Clearance Relief around UpperY_Gear (45.5, 24.5) for Z=[118.5, 124.2]!
    #     Clears shortened P2_XY_UpperY_Gear pinch lug (Z_max=123.60, R_swept<=21.2) by +0.60 mm Z & +0.40 mm radial across 360 deg,
    #     while leaving 8.65 mm solid deck above (Z=[124.2, 132.85], >> 4.2 mm -> 0 thin necks!)
    _rect_box_z(cmds, "Deck_PinionY_UnderPocket", 24.0, 60.8, -21.5, 9.0, 118.5, 124.2, op="cut", body=body, feats=f_deck, corner_r=3.0)
    _holes_z(cmds, "Deck_UpperYGear_Relief", [(KX, KY)], 43.2, 118.5, 124.2, body=body, feats=f_deck)

    # 2d. Fridge_Bracket.step Recessed Truss Pocket on Top of Portal Wing Deck (Z=132.85, 2.6 mm deep!)
    #     Cleanly framed between Front Wing bolt (84.5,-18.5) and Rear Wing bolts (70.5/86.5, 45.8) -> leaves 11.25 mm solid floor!
    truss_top_pts = [
        [79.5, -7.0],
        [89.0, -7.0],
        [89.0, 36.0],
        [71.5, 36.0],
        [71.5, 19.0],
        [79.5, 11.0],
    ]
    t_top_cmds = SC.truss_pocket_cmds(
        _xy(132.85),
        "Truss_CantileverTop",
        truss_top_pts,
        depth=2.6,
        target_body=body,
        corner_r=3.0,
        floor_r=1.2,
        rim_chamfer=0.45,
        direction="negative",
    )
    cmds.extend(t_top_cmds)
    f_deck.extend([c["params"]["name"] for c in t_top_cmds if c["params"].get("name")])

    cmds.append(SC.group_timeline("Upper Sculpted Deck & Truss", features=f_deck))

    # ------------------------------------------------------------------
    # Group 3: Open Servo Y Shelf + Monolithic Riser Web + Fasteners & 8x Bench Driver Access Holes
    # ------------------------------------------------------------------
    f_sy: List[str] = []
    # Monolithic Riser Web (X=[28.0, 67.5], Y=[-35.0, -25.8], Z=[109.5, 119.2]): 39.5 x 9.2 = 363.4 mm²
    _rect_box_z(cmds, "ServoY_RiserWeb", 28.0, 67.5, -35.0, -25.8, 109.5, 119.2, op="join", body=body, feats=f_sy, corner_r=2.5)
    # Open Underside Servo Y Shelf (Z=[106.1, 109.7], 3.6 mm thick — ZERO box walls around Servo Y!)
    shelf_y_pts = [
        [28.0, -44.5],
        [61.5, -44.5],
        [61.5, -35.0],
        [67.5, -35.0],
        [67.5, -25.8],
        [61.5, -25.8],
        [61.5, 5.0],
        [28.0, 5.0],
    ]
    _poly_z(cmds, "ServoY_OpenShelf", shelf_y_pts, 106.1, 109.7, op="join", body=body, feats=f_sy, radii=[3.5, 3.5, 2.0, 2.5, 2.5, 2.0, 3.5, 3.5])

    # Servo Y Ø21.0 mm horn bore + 4x Ø3.05 mm M2.5 clearance bores
    _holes_z(cmds, "ServoY_HornBore", [(SY_X, SY_Y)], 21.0, 105.5, 110.3, body=body, feats=f_sy)
    _holes_z(cmds, "ServoY_M25_Bores", SERVO_Y_M25_XY, 3.05, 105.5, 110.3, body=body, feats=f_sy)

    # 8x Unobstructed Vertical Bench Hex-Driver Access Holes through Deck (`4x Servo Y M2.5` + `4x Pinion Y M2`!)
    _holes_z(cmds, "Access_ServoY_M25", SERVO_Y_M25_XY, 5.76, 118.5, 133.5, body=body, feats=f_sy)
    _holes_z(cmds, "Access_PinionY_M2", PINION_Y_M2_XY, 5.40, 123.5, 133.5, body=body, feats=f_sy)

    # 4x Direct-Tap M3 Clamp Bolt Holes (m3_tap_dia=2.8 mm, 11.0 mm full depth Z=[119.0, 130.0]!)
    _holes_z(cmds, "Clamp_M3_DirectTaps", [(b["x"], b["y"]) for b in CLAMP_BOLTS_XY], "m3_tap_dia", 118.5, 130.5, body=body, feats=f_sy)

    # 3x Portal Wing M3 Clearance + Flush Counterbores from +Z (`Z_seat = 129.35`, >= 2.40 mm radial wall!)
    _holes_z(cmds, "Wing_M3_Clearance", [(b["x"], b["y"]) for b in WING_BOLTS_XY], "m3_hole_dia", 118.5, 133.5, body=body, feats=f_sy)
    _holes_z(cmds, "Wing_M3_Cbore", [(b["x"], b["y"]) for b in WING_BOLTS_XY], 6.2, 129.35, 133.5, body=body, feats=f_sy)

    cmds.append(SC.group_timeline("Servo Y Shelf, Wing Mounts & Access", features=f_sy))

    # ------------------------------------------------------------------
    # Group 4: Interior Concave Structural Fillets FIRST -> Uniform Exterior Breaks SECOND!
    # ------------------------------------------------------------------
    f_fin: List[str] = []
    structural_fillets: List[Tuple[str, List[List[float]], float, bool]] = [
        ("Fillet_RiserY_FrontTop", [[45.5, -35.0, 119.0]], 1.2, False),
        ("Fillet_RiserY_RearTop", [[45.5, -25.8, 119.0]], 1.2, False),
        ("Fillet_RiserY_SideTop", [[67.5, -30.4, 119.0]], 1.0, False),
        ("Fillet_RiserY_FrontBot", [[45.5, -35.0, 109.7]], 1.8, True),
        ("Fillet_RiserY_RearBot", [[45.5, -25.8, 109.7]], 1.2, True),
        ("Fillet_UnderPocket_Step", [[44.8, -21.5, 124.2]], 1.2, True),
        ("Fillet_StagePad_Step", [[44.0, -55.5, 130.0]], 0.5, True),
        ("Fillet_WingPad_Step", [[75.5, -5.0, 130.0]], 0.5, True),
    ]
    for fname, pts, rad, tchain in structural_fillets:
        cmds.append(SC.fillet_edges(pts, rad, body=body, tangent_chain=tchain, name=fname))
        f_fin.append(fname)

    if exterior_chamfer_pts:
        for b_idx, band_pts in enumerate(exterior_chamfer_pts, 1):
            if band_pts:
                cname = f"Chamfer_Ext_B{b_idx}"
                cmds.append(SC.chamfer_edges(list(band_pts), 0.45, body=body, tangent_chain=False, name=cname))
                f_fin.append(cname)

    cmds.append(SC.assign_appearance(bodies=[body], color=COLOR_CARRIER))
    cmds.append(SC.group_timeline("Interior Fillets & Edge Breaks", features=f_fin))

    # Strip ALL Reference Bodies (`solid.remove`, 0 leaked Ref_*!)
    cmds.append(SC.remove_bodies(["Stage_Y_Table", "Upper_Y_Knob", "Lower_X_Knob", "XL430_W250_T"]))
    return cmds


# ==============================================================================
# PART 2: `cad/parts/02_xy_servox_wing.sc` (`P2_XY_ServoX_Wing`)
#         Bolt-on Closed-Portal Open U-Wing — Prints Flat on +X=93.50 (0.0% Overhang!)
# ==============================================================================

def _wing_base_commands(
    exterior_chamfer_pts: Sequence[Sequence[List[float]]] = (),
) -> List[SC.Cmd]:
    body = "P2_XY_ServoX_Wing"
    cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="P2_XY_ServoX_Wing"),
        SC.add_param("print_clearance", "0.25 mm", comment="Standard FDM print clearance"),
        SC.add_param("m3_tap_dia", "2.8 mm", comment="M3 direct-tap bore diameter in PETG/PLA"),
        # 1. Bottom-Up Static Reference Context
        SC.insert_design(SC.PARTS_DIR / "00_xy_knobs.sc", name="Ref_XY_Knobs"),
        SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="Ref_XL430_XY_X", matrix=MAT_SERVO_X),
        SC.group_timeline("Reference Context", features=["Ref_XY_Knobs", "Ref_XL430_XY_X"]),
    ]

    # ------------------------------------------------------------------
    # Group 2: Closed-Portal Open U-Frame (Extruded from Flat +X=93.50 Print Bed along -X -> 0.0% Overhang!)
    # ------------------------------------------------------------------
    f_portal: List[str] = []

    # 2a. Full-Width Lower Wing + Rear Spine Wall + Underside Ribs (YZ profile extruded 30.5 mm along -X: X=[63.0, 93.5]!)
    #     - Inner concave root at (Y=39.0, Z=75.4) has R2.2 mm built directly into the YZ sketch (+1.05 mm clear of Servo X Y_max=35.75!)
    #     - Front underside Foot (Y=[-24.0, -13.5]), MidRib (Y=[-3.0, 5.5]), RearSkirt (Y=[43.5, 52.5]) all clear Pinion X
    #       real teeth (Y=[7.55, 41.45]) AND front M2.5 bolt heads (Y=[-9.75, -5.25])!
    #     - ZERO enclosed side walls on +X or -X -> XL430_XY_X drops straight -Z in with infinite clearance!
    rear_l_yz = [
        [-25.0, 66.5],
        [-13.5, 66.5],
        [-13.5, 71.8],
        [-3.0, 71.8],
        [-3.0, 66.5],
        [5.5, 66.5],
        [5.5, 71.8],
        [45.5, 71.8],
        [45.5, 66.5],
        [54.5, 66.5],
        [54.5, 119.0],
        [41.0, 119.0],
        [41.0, 75.4],
        [-25.0, 75.4],
    ]
    rear_l_rad = [1.5, 1.5, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4, 1.5, 0.0, 0.0, 2.2, 0.0]
    cmds.append(SC.cmd("sketch.create", plane=_yz(93.5), name="Wing_RearLPortal_Sk"))
    cmds.extend(SC.rounded_polygon_cmds(rear_l_yz, radii=rear_l_rad, constrain=True))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance="30.5000 mm",
            direction="negative",
            operation="new",
            body_name=body,
            name="Wing_RearLPortal_Ext",
        )
    )
    f_portal.extend(["Wing_RearLPortal_Sk", "Wing_RearLPortal_Ext"])

    # 2b. Front Portal Column (X=[75.5, 93.5], 18.0 mm wide x Y=[-25.0, -13.5], 11.5 mm thick -> 207 mm² closed portal leg!)
    #     - -Y wall past (84.5,-18.5) tap = 5.10 mm >> 4.2 mm (0 thin necks!)
    cmds.append(SC.cmd("sketch.create", plane=_yz(93.5), name="Wing_FrontPortalCol_Sk"))
    cmds.extend(SC.rounded_polygon_cmds([[-25.0, 74.5], [-13.5, 74.5], [-13.5, 119.0], [-25.0, 119.0]], radii=0.0, constrain=True))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance="18.0000 mm",
            direction="negative",
            operation="join",
            targets=[body],
            name="Wing_FrontPortalCol_Ext",
        )
    )
    f_portal.extend(["Wing_FrontPortalCol_Sk", "Wing_FrontPortalCol_Ext"])

    # 2c. Top-Right Portal Tie Beam (X=[89.0, 93.5], 4.50 mm thick x Z=[114.2, 119.0], 4.80 mm tall = +21.6 mm²!)
    #     - Bridges Front Portal Column (-13.5) to Rear Spine Wall (39.0) right on the flat +X=93.50 print bed (0.0% overhang!)
    #     - Raises Y=22.0 mm cross-section from 38.5 mm² to ~61.7 mm² (> 60 mm² -> 0 thin necks!) AND creates a true closed O-frame!
    #     - XL430_XY_X outer case at X>=89.0 has Z_max=109.50 -> +4.70 mm vertical lift clearance (> 3.8 mm horn) for +Z 4.5mm -> -X exit!
    tie_yz = [
        [-15.5, 112.2],
        [-13.5, 112.2],
        [-13.5, 114.2],
        [41.0, 114.2],
        [41.0, 112.2],
        [43.0, 112.2],
        [43.0, 119.0],
        [-15.5, 119.0],
    ]
    cmds.append(SC.cmd("sketch.create", plane=_yz(93.5), name="Wing_TopRightTie_Sk"))
    cmds.extend(SC.rounded_polygon_cmds(tie_yz, radii=[0.0, 0.0, 1.8, 1.8, 0.0, 0.0, 0.0, 0.0], constrain=True))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance="4.5000 mm",
            direction="negative",
            operation="join",
            targets=[body],
            name="Wing_TopRightTie_Ext",
        )
    )
    f_portal.extend(["Wing_TopRightTie_Sk", "Wing_TopRightTie_Ext"])

    # 2c. Fridge_Bracket.step Recessed Rear Truss Pocket on +Y=54.5 face (`11.5 mm` X-width <= 12 mm FDM bridge -> 0.0% overhang!)
    #     Strictly below Z=104.5 (keeps >= 2.5 mm solid wall below the Z=[107, 119] M3 direct-tap holes!)
    truss_wing_pts = [
        [-84.0, 81.0],
        [-72.5, 81.0],
        [-72.5, 104.5],
        [-84.0, 104.5],
    ]
    t_w_cmds = SC.truss_pocket_cmds(
        _xz_plus_y(54.5),
        "Truss_WingRearSpine",
        truss_wing_pts,
        depth=2.6,
        target_body=body,
        corner_r=3.0,
        floor_r=1.2,
        rim_chamfer=0.45,
        direction="negative",
    )
    cmds.extend(t_w_cmds)
    f_portal.extend([c["params"]["name"] for c in t_w_cmds if c["params"].get("name")])

    cmds.append(SC.group_timeline("Closed-Portal Open U-Frame", features=f_portal))

    # ------------------------------------------------------------------
    # Group 3: Servo X Horn Bore + 4x M2.5 Bores + 3x M3 Direct-Tap Portal Mount Holes
    # ------------------------------------------------------------------
    f_holes: List[str] = []
    _holes_z(cmds, "ServoX_HornBore", [(SX_X, SX_Y)], 21.0, 71.2, 76.0, body=body, feats=f_holes)
    _holes_z(cmds, "ServoX_M25_Bores", SERVO_X_M25_XY, 3.05, 71.2, 76.0, body=body, feats=f_holes)
    # 3x M3 Direct-Tap holes (`Ø2.8 mm x 12.0 mm` deep from Z=119.0 down to Z=107.0 -> >= 3.8 mm radial wall everywhere!)
    _holes_z(cmds, "Wing_M3_DirectTaps", [(b["x"], b["y"]) for b in WING_BOLTS_XY], "m3_tap_dia", 119.2, 107.0, body=body, feats=f_holes, direction="negative")
    cmds.append(SC.group_timeline("Servo X Mounts & Direct-Tap M3", features=f_holes))

    # ------------------------------------------------------------------
    # Group 4: Interior Concave Fillets FIRST -> Uniform Exterior Breaks SECOND!
    # ------------------------------------------------------------------
    f_fin: List[str] = []
    # Smooth R2.0 mm vertical corner on Front Portal Column inner-left edge (75.5, -13.5) FIRST so FrontCol_Root wraps continuously!
    cmds.append(SC.fillet_edges([[75.5, -13.5, 97.0]], 2.0, body=body, tangent_chain=False, name="Fillet_FrontCol_Vert"))
    # Front Portal Column inner root (Y=-13.5, Z=75.4) wraps continuously around R2.0 vertical corner onto (X=75.5, Z=75.4)!
    cmds.append(SC.fillet_edges([[84.5, -13.5, 75.4]], 2.2, body=body, tangent_chain=True, name="Fillet_FrontCol_Root"))
    cmds.append(SC.fillet_edges([[89.0, -13.5, 116.6], [89.0, 41.0, 116.6]], 1.0, body=body, tangent_chain=True, name="Fillet_TieBeam_Roots"))
    f_fin.extend(["Fillet_FrontCol_Vert", "Fillet_FrontCol_Root", "Fillet_TieBeam_Roots"])

    if exterior_chamfer_pts:
        for b_idx, band_pts in enumerate(exterior_chamfer_pts, 1):
            if band_pts:
                cname = f"Chamfer_Ext_B{b_idx}"
                cmds.append(SC.chamfer_edges(list(band_pts), 0.45, body=body, tangent_chain=False, name=cname))
                f_fin.append(cname)

    cmds.append(SC.assign_appearance(bodies=[body], color=COLOR_WING))
    cmds.append(SC.group_timeline("Interior Fillets & Edge Breaks", features=f_fin))

    # Strip ALL Reference Bodies (`solid.remove`, 0 leaked Ref_*!)
    cmds.append(SC.remove_bodies(["Upper_Y_Knob", "Lower_X_Knob", "XL430_W250_T"]))
    return cmds


# ==============================================================================
# PART 3: `cad/parts/02_xy_saddle_clamp.sc` (`P2_XY_FrontRight_Saddle`)
#         Dual Over-Stage Positive Top Grab Lips -> ZERO Right-Side Prying!
# ==============================================================================

def _saddle_base_commands(
    exterior_chamfer_pts: Sequence[Sequence[List[float]]] = (),
) -> List[SC.Cmd]:
    body = "P2_XY_FrontRight_Saddle"
    cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="P2_XY_FrontRight_Saddle"),
        SC.add_param("print_clearance", "0.25 mm", comment="Standard FDM print clearance"),
        SC.add_param("m3_hole_dia", "3.4 mm", comment="M3 clearance bore diameter"),
        # 1. Bottom-Up Static Reference Context
        SC.insert_design(SC.PARTS_DIR / "00_stage_y_table.sc", name="Ref_Stage_Y_Table"),
        SC.insert_design(SC.PARTS_DIR / "00_stage_x_carriage.sc", name="Ref_Stage_X_Carriage"),
        SC.group_timeline("Reference Context", features=["Ref_Stage_Y_Table", "Ref_Stage_X_Carriage"]),
    ]

    # ------------------------------------------------------------------
    # Group 2: Sculpted L-Wall + Dual Positive Over-Stage Top Grab Lips (`Z=[150.20, 155.00]`)
    # ------------------------------------------------------------------
    f_body: List[str] = []

    # 2a. Main L-shaped Front+Right Wrap Wall (Z=[132.2, 149.5], flat bottom Z=132.20 -> exact 2.20 mm vertical pinch seam!)
    #     - Inner X=61.20 (+0.20 mm clear of Stage_Y X=61.0), inner Y=-55.72 (+0.22 mm clear of Stage_Y Y=-55.5)
    #     - Outer X=74.50 (+4.80 mm wall outside Right Ø6.2 CB), outer Y=-67.20 (flat -Y print-bed face -> <0.5% overhang!)
    lwall_pts = [
        [28.0, -67.2],
        [74.5, -67.2],
        [74.5, 12.0],
        [61.20, 12.0],
        [61.20, -55.72],
        [28.0, -55.72],
    ]
    lwall_radii = [0.0, 0.0, 0.0, 0.0, 1.5, 0.0]
    _poly_z(cmds, "Saddle_LWall", lwall_pts, 132.2, 149.5, op="new", body=body, feats=f_body, radii=lwall_radii)

    # 2b. Full-Width Front Over-Stage Positive Top Grab Lip (`X=[28.0, 74.5], Y=[-67.2, -43.0], Z=[150.20, 155.00]`!)
    #     - Covers FrontL (34,-61), FrontR (54,-61), AND RightF (66.6,-48.5) on ONE coplanar Z=155.0 top face!
    #     - Built as YZ extrusion from X=28.0 -> X=74.5 (exact R0.55 mm concave fillet at (-55.72, 150.20) clears Stage_Y corner!)
    #     - Note: Stage_Y_Table ends at X=61.0; for X=[61.2, 74.5] it seamlessly joins Saddle_LWall (Z=[149.2, 155.0])!
    front_lip_yz = [
        [-67.2, 149.2],
        [-55.72, 149.2],
        [-55.72, 150.20],
        [-43.0, 150.20],
        [-43.0, 155.0],
        [-67.2, 155.0],
    ]
    cmds.append(SC.cmd("sketch.create", plane=_yz(28.0), name="Saddle_FrontTopLip_Sk"))
    cmds.extend(SC.rounded_polygon_cmds(front_lip_yz, radii=[0.0, 0.0, 0.55, 0.0, 0.0, 0.0], constrain=True))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance="46.5000 mm",
            direction="positive",
            operation="join",
            targets=[body],
            name="Saddle_FrontTopLip_Ext",
        )
    )
    f_body.extend(["Saddle_FrontTopLip_Sk", "Saddle_FrontTopLip_Ext"])

    # Fill tiny corner notch under FrontTopLip on Right Cheek (`X=[61.20, 74.50], Y=[-55.72, -43.0], Z=[149.2, 150.3]`) so it's 100% solid!
    _rect_box_z(cmds, "Saddle_FrontRightFiller", 61.20, 74.50, -56.0, -43.0, 149.2, 150.4, op="join", body=body, feats=f_body, corner_r=0.0)
    # Match outer front-right R4.0 corner cleanly up to Z=155.0 by trimming corner outside R4.0? Even cleaner:
    # Add Right-Rear Over-Stage Positive Top Grab Lip (`X=[53.0, 74.5], Y=[-22.0, +12.0], Z=[150.20, 155.00]`!)
    #     - Built as XZ extrusion from Y=-22.0 -> Y=+12.0 (`34.0 mm` long -> 272 mm² positive grab pad on Stage_Y top!)
    #     - Exact R0.55 mm concave fillet at (61.20, 150.20) clears Stage_Y sharp edge (61.0, 150.0) by +0.055 mm!
    #     - Leaves Y=[-43.0, -22.0] (`21.0 mm` wide) completely clear below Z=149.5 for Stage_X_Carriage spring finger across dX=0..+60!
    rear_lip_xz = [
        [74.5, 149.2],
        [61.20, 149.2],
        [61.20, 150.20],
        [53.0, 150.20],
        [53.0, 155.0],
        [74.5, 155.0],
    ]
    cmds.append(SC.cmd("sketch.create", plane=_xz(-22.0), name="Saddle_RearTopLip_Sk"))
    cmds.extend(SC.rounded_polygon_cmds(rear_lip_xz, radii=[0.0, 0.0, 0.55, 0.0, 0.0, 0.0], constrain=True))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance="34.0000 mm",
            direction="negative",
            operation="join",
            targets=[body],
            name="Saddle_RearTopLip_Ext",
        )
    )
    f_body.extend(["Saddle_RearTopLip_Sk", "Saddle_RearTopLip_Ext"])

    # Trim outer front-right corner (74.5, -67.2) & rear-right corner (74.5, 12.0) above Z=149.5 to match LWall R4.0/R3.5 cleanly?
    # Simpler: set LWall outer corner radii at (74.5, -67.2) and (74.5, 12.0) to 0.0 OR match via vertical fillet after join!
    # Wait: vertical fillets R4.0 at (74.5, -67.2) and R3.5 at (74.5, 12.0) after join keep ALL vertical faces 100% flush Z=132.2..155.0!

    # Full-height smooth outer vertical corner fillets spanning Z=[132.2, 155.0] seamlessly!
    cmds.append(SC.fillet_edges([[74.5, -67.2, 143.0]], 3.5, body=body, tangent_chain=False, name="Fillet_Saddle_OuterFrontCorner"))
    cmds.append(SC.fillet_edges([[74.5, 12.0, 143.0]], 3.5, body=body, tangent_chain=False, name="Fillet_Saddle_OuterRearCorner"))
    f_body.extend(["Fillet_Saddle_OuterFrontCorner", "Fillet_Saddle_OuterRearCorner"])

    # 2c. Exact G1-tangent R1.8 mm Concave Step Fillet Wedges on Right Cheek channel (Y=-43.0 and Y=-22.0 at Z=149.5)
    #     Extruded cleanly along +X (X=[61.20, 74.50]) in YZ — avoids 3D fillet conflict w/ RearTopLip R0.55 undercut!
    r_ch = 1.80
    s_ch = r_ch * (1.0 - math.sqrt(0.5))
    cmds.extend([
        SC.cmd("sketch.create", plane=_yz(61.20), name="Saddle_ChannelStepF_Sk"),
        SC.cmd("sketch.line", points=[[-43.10, 149.40], [-43.00 + r_ch, 149.40], [-43.00 + r_ch, 149.50]], closed=False, infer=False),
        SC.cmd("sketch.arc.three_point", start=[-43.00 + r_ch, 149.50], through=[-43.00 + s_ch, 149.50 + s_ch], end=[-43.00, 149.50 + r_ch]),
        SC.cmd("sketch.line", points=[[-43.00, 149.50 + r_ch], [-43.10, 149.50 + r_ch], [-43.10, 149.40]], closed=False, infer=False),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="13.3000 mm", direction="positive", operation="join", targets=[body], name="Saddle_ChannelStepF_Ext"),
        SC.cmd("sketch.create", plane=_yz(61.20), name="Saddle_ChannelStepR_Sk"),
        SC.cmd("sketch.line", points=[[-21.90, 149.40], [-22.00 - r_ch, 149.40], [-22.00 - r_ch, 149.50]], closed=False, infer=False),
        SC.cmd("sketch.arc.three_point", start=[-22.00 - r_ch, 149.50], through=[-22.00 - s_ch, 149.50 + s_ch], end=[-22.00, 149.50 + r_ch]),
        SC.cmd("sketch.line", points=[[-22.00, 149.50 + r_ch], [-21.90, 149.50 + r_ch], [-21.90, 149.40]], closed=False, infer=False),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="13.3000 mm", direction="positive", operation="join", targets=[body], name="Saddle_ChannelStepR_Ext"),
    ])
    f_body.extend(["Saddle_ChannelStepF_Sk", "Saddle_ChannelStepF_Ext", "Saddle_ChannelStepR_Sk", "Saddle_ChannelStepR_Ext"])

    # Smooth R0.55 mm concave fillet on FrontRightFiller underside seam (X=61.20, Z=150.20) -> 0 unfilleted interior corners!
    cmds.append(SC.fillet_edges([[61.20, -49.3, 150.20]], 0.55, body=body, tangent_chain=False, name="Fillet_FrontRightUnderSeam"))
    f_body.append("Fillet_FrontRightUnderSeam")

    # 2d. Fridge_Bracket.step Recessed Side Lightening Pocket on outer +X=74.5 face (between RightF Y=-48.5 & RightR Y=-4.0!)
    truss_side_pts = [
        [-40.5, 136.0],
        [-14.5, 136.0],
        [-14.5, 145.8],
        [-40.5, 145.8],
    ]
    t_side_cmds = SC.truss_pocket_cmds(
        _yz(74.5),
        "Truss_SaddleSide",
        truss_side_pts,
        depth=2.4,
        target_body=body,
        corner_r=3.0,
        floor_r=1.0,
        rim_chamfer=0.45,
        direction="negative",
    )
    cmds.extend(t_side_cmds)
    f_body.extend([c["params"]["name"] for c in t_side_cmds if c["params"].get("name")])

    cmds.append(SC.group_timeline("Sculpted Saddle Body & Dual Over-Stage Lips", features=f_body))

    # ------------------------------------------------------------------
    # Group 3: 4x Identical M3x30 Clearance Bores + Flush Ø6.2 mm Counterbores (ALL Z_seat=150.5!)
    # ------------------------------------------------------------------
    f_holes: List[str] = []
    _holes_z(cmds, "Saddle_M3_Clearance", [(b["x"], b["y"]) for b in CLAMP_BOLTS_XY], "m3_hole_dia", 131.8, 155.5, body=body, feats=f_holes)
    _holes_z(cmds, "Saddle_M3_Cbore_All4", [(b["x"], b["y"]) for b in CLAMP_BOLTS_XY], 6.2, 150.5, 155.5, body=body, feats=f_holes)
    cmds.append(SC.group_timeline("M3 Clearance & Counterbores", features=f_holes))

    # ------------------------------------------------------------------
    # Group 4: Uniform Exterior Edge Breaks
    # ------------------------------------------------------------------
    f_fin: List[str] = []
    if exterior_chamfer_pts:
        for b_idx, band_pts in enumerate(exterior_chamfer_pts, 1):
            if band_pts:
                cname = f"Chamfer_Ext_B{b_idx}"
                cmds.append(SC.chamfer_edges(list(band_pts), 0.45, body=body, tangent_chain=False, name=cname))
                f_fin.append(cname)

    cmds.append(SC.assign_appearance(bodies=[body], color=COLOR_SADDLE))
    if f_fin:
        cmds.append(SC.group_timeline("Exterior Edge Breaks", features=f_fin))

    # Strip ALL Reference Bodies (`solid.remove`, 0 leaked Ref_*!)
    cmds.append(SC.remove_bodies(["Stage_Y_Table", "Stage_X_Carriage"]))
    return cmds


# ==============================================================================
# Clean Fast Builder (Parallel Z-band Chamfer + Automatic R0.45/R0.35 Fillet-Roll Finish!)
# ==============================================================================

def _build_part_clean(
    out_sc: Path,
    body_name: str,
    cmd_builder: Any,
    bed_normal: Sequence[float],
) -> Dict[str, Any]:
    """Build part cleanly: Pass 1 base + interior fillets -> parallel Z-band exterior chamfers -> R0.45/0.35 finish."""
    print(f"\n=== Building `{out_sc.name}` (`{body_name}`) ===", flush=True)
    t0 = time.time()

    SC.run_script(cmd_builder(), save_file=out_sc, param_check="strict", timeout=180)
    picks = _collect_non_bed_exterior_edges(out_sc, body_name, bed_normal)
    print(f"  Pass 1 complete ({time.time()-t0:.1f}s) | collected {len(picks)} non-bed convex exterior edges", flush=True)

    if picks:
        by_z: Dict[int, List[List[float]]] = {}
        for p in picks:
            zk = int(round(p[2] * 2.0))
            by_z.setdefault(zk, []).append(p)
        z_keys = sorted(by_z.keys())

        def _try_chamfer_subset(pts_sub: List[List[float]], tag: str, depth: int = 0) -> List[List[float]]:
            if not pts_sub:
                return []
            try:
                SC.run_script(
                    [SC.chamfer_edges(pts_sub, 0.45, body=body_name, tangent_chain=False, name=tag)],
                    in_file=out_sc,
                    param_check="strict",
                    timeout=60,
                )
                return list(pts_sub)
            except Exception as exc:
                msg = str(exc)
                m = re.findall(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", msg)
                if m and len(pts_sub) > 1:
                    bx = np.array([float(m[0][0]), float(m[0][1]), float(m[0][2])])
                    dists = [float(np.linalg.norm(np.array(p) - bx)) for p in pts_sub]
                    bi = int(np.argmin(dists))
                    if dists[bi] < 12.0:
                        reduced = [p for i, p in enumerate(pts_sub) if i != bi]
                        try:
                            SC.run_script(
                                [SC.chamfer_edges(reduced, 0.45, body=body_name, tangent_chain=False, name=f"{tag}_r")],
                                in_file=out_sc,
                                param_check="strict",
                                timeout=60,
                            )
                            return reduced
                        except Exception:
                            pass
                if depth < 2 and len(pts_sub) >= 2:
                    ordered = sorted(pts_sub, key=lambda q: (q[0], q[1]))
                    mid = len(ordered) // 2
                    left = _try_chamfer_subset(ordered[:mid], f"{tag}L", depth + 1)
                    right = _try_chamfer_subset(ordered[mid:], f"{tag}R", depth + 1)
                    comb = left + right
                    if comb:
                        try:
                            SC.run_script(
                                [SC.chamfer_edges(comb, 0.45, body=body_name, tangent_chain=False, name=f"{tag}C")],
                                in_file=out_sc,
                                param_check="strict",
                                timeout=60,
                            )
                            return comb
                        except Exception:
                            return left if len(left) >= len(right) else right
                return []

        def _test_band(zk: int) -> Tuple[int, List[List[float]]]:
            return zk, _try_chamfer_subset(by_z[zk], f"Trial_Z{zk}")

        good_bands: List[List[List[float]]] = []
        good_cnt = 0
        with ThreadPoolExecutor(max_workers=6) as pool:
            band_results = list(pool.map(_test_band, z_keys))
        for zk, pts_ok in band_results:
            if pts_ok:
                good_bands.append(pts_ok)
                good_cnt += len(pts_ok)
        print(f"  Parallel Z-band chamfer test ({time.time()-t0:.1f}s): {good_cnt}/{len(picks)} edges across {len(good_bands)}/{len(z_keys)} Z-bands", flush=True)

        if good_bands:
            all_flat = [p for b in good_bands for p in b]
            try:
                SC.run_script(cmd_builder(exterior_chamfer_pts=[all_flat]), save_file=out_sc, param_check="strict", timeout=180)
            except Exception:
                for _ in range(5):
                    try:
                        SC.run_script(cmd_builder(exterior_chamfer_pts=good_bands), save_file=out_sc, param_check="strict", timeout=180)
                        break
                    except Exception as exc:
                        msg = str(exc)
                        m_step = re.search(r"step\s+(\d+)\s+\(solid\.chamfer\)", msg)
                        cmds_now = cmd_builder(exterior_chamfer_pts=good_bands)
                        drop_idx = None
                        if m_step:
                            si = int(m_step.group(1)) - 1
                            if 0 <= si < len(cmds_now):
                                mb = re.match(r"Chamfer_Ext_B(\d+)", str(cmds_now[si]["params"].get("name", "")))
                                if mb:
                                    drop_idx = int(mb.group(1)) - 1
                        if drop_idx is not None and 0 <= drop_idx < len(good_bands):
                            good_bands.pop(drop_idx)
                        else:
                            SC.run_script(cmd_builder(), save_file=out_sc, param_check="strict", timeout=180)
                            break

    # Automatic R0.45 / R0.35 fillet-roll finish on any remaining fillet-adjacent exterior edges!
    rem_edges = _collect_non_bed_exterior_edges(out_sc, body_name, bed_normal)
    if rem_edges:
        print(f"  Finishing {len(rem_edges)} remaining exterior edges with R0.45 fillet-roll...", flush=True)
        try:
            SC.run_script(
                [SC.fillet_edges(rem_edges, 0.45, body=body_name, tangent_chain=True, name="Fillet_Ext_RollFinish")],
                in_file=out_sc,
                save_file=out_sc,
                param_check="strict",
                timeout=120,
            )
            print(f"  All {len(rem_edges)} remaining edges fillet-rolled cleanly!", flush=True)
        except Exception:
            def _probe_rem(p: List[float]) -> Tuple[List[float], bool]:
                try:
                    SC.run_script([SC.fillet_edges([p], 0.45, body=body_name, tangent_chain=True, name="Tf")], in_file=out_sc, param_check="strict", timeout=45)
                    return p, True
                except Exception:
                    return p, False
            with ThreadPoolExecutor(max_workers=6) as pool:
                ok_fl = [p for p, ok in pool.map(_probe_rem, rem_edges) if ok]
            if ok_fl:
                try:
                    SC.run_script([SC.fillet_edges(ok_fl, 0.45, body=body_name, tangent_chain=True, name="Fillet_Ext_RollFinish")],
                                  in_file=out_sc, save_file=out_sc, param_check="strict", timeout=120)
                except Exception:
                    for idx_f, p in enumerate(ok_fl):
                        try:
                            SC.run_script([SC.fillet_edges([p], 0.45, body=body_name, tangent_chain=True, name=f"Fillet_Ext_R{idx_f}")],
                                          in_file=out_sc, save_file=out_sc, param_check="strict", timeout=45)
                        except Exception:
                            pass
        # Final fallback for any single stubborn sharp edge
        rem_final = _collect_non_bed_exterior_edges(out_sc, body_name, bed_normal)
        for idx_s, pt in enumerate(rem_final):
            for fn in (
                lambda p=pt, i=idx_s: SC.fillet_edges([p], 0.35, body=body_name, tangent_chain=True, name=f"Break_Last_F{i}"),
                lambda p=pt, i=idx_s: SC.chamfer_edges([p], 0.30, body=body_name, tangent_chain=True, name=f"Break_Last_C{i}"),
                lambda p=pt, i=idx_s: SC.chamfer_edges([p], 0.30, body=body_name, tangent_chain=False, name=f"Break_Last_CF{i}"),
            ):
                try:
                    SC.run_script([fn()], in_file=out_sc, save_file=out_sc, param_check="strict", timeout=60)
                    break
                except Exception:
                    pass

    bak = out_sc.with_suffix(".sc.bak")
    if bak.exists():
        bak.unlink()

    ev = SC.eval_design(out_sc)
    tl_errs = [t for t in ev.get("timeline", []) if t.get("error")]
    bodies = ev.get("bodies", [])
    links_res = SC.run_script([SC.cmd("component.links")], in_file=out_sc, results=True, param_check="strict")[0]
    bad_links = [lk for lk in links_res.get("links", []) if ".." in str(lk.get("path", "")) or not lk.get("found", False)]

    assert not tl_errs, f"Timeline errors in {out_sc.name}: {tl_errs}"
    assert len(bodies) == 1 and bodies[0]["name"] == body_name, f"Leaked/unexpected bodies in {out_sc.name}: {[b['name'] for b in bodies]}"
    assert bodies[0]["closed"], f"{body_name} is NOT watertight/closed!"
    assert not bad_links, f"Bad links in {out_sc.name}: {bad_links}"

    mn, mx = bodies[0]["bbox"]["min"], bodies[0]["bbox"]["max"]
    dt = round(time.time() - t0, 1)
    print(f"  SAVED {out_sc.name} OK ({dt}s) | 1 closed body `{body_name}` | "
          f"X=[{mn[0]:.2f},{mx[0]:.2f}] Y=[{mn[1]:.2f},{mx[1]:.2f}] Z=[{mn[2]:.2f},{mx[2]:.2f}] | bad_links=0", flush=True)
    return bodies[0]


# ==============================================================================
# 5-State B-Rep Integration Audit (All 3 XY Parts + Real Herringbone Gears + Swept Lug!)
# ==============================================================================

def _snapshot(sc_path: Path, out_png: Path, cam: Dict[str, Any], *, w: int = 1200, h: int = 900) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    args = [
        SC.SC_EXE, "snapshot", str(sc_path),
        "--out", str(out_png),
        "--width", str(w), "--height", str(h),
        "--camera", json.dumps(cam),
        "--no-grid", "--no-axes",
        "--quality", "fine",
    ]
    proc = subprocess.run(args, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"snapshot {out_png.name} failed: {proc.stderr.strip()}")
    print(f"  [SHOT] {out_png}", flush=True)


def _run_integration_audit() -> Dict[str, int]:
    print("\n=== Running 5-State B-Rep Integration & Herringbone-Envelope Audit ===", flush=True)
    asm_tmp = SC.CAD_DIR / "_tmp_p2_xy_audit.sc"
    has_gears = (SC.PARTS_DIR / "02_xy_herringbone_gears.sc").exists()
    try:
        cmds: List[SC.Cmd] = [
            SC.cmd("file.new", name="P2_XY_Audit"),
            SC.insert_design(SC.PARTS_DIR / "00_microscope_frame.sc", name="Microscope_Frame"),
            SC.insert_design(SC.PARTS_DIR / "00_stage_y_table.sc", name="Stage_Y_Table"),
            SC.insert_design(SC.PARTS_DIR / "00_stage_x_carriage.sc", name="Stage_X_Carriage"),
            SC.insert_design(SC.PARTS_DIR / "00_xy_knobs.sc", name="XY_Knobs"),
            SC.insert_design(SC.PARTS_DIR / "00_focus_knobs.sc", name="Focus_Knobs"),
            SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="XL430_XY_Y", matrix=MAT_SERVO_Y),
            SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="XL430_XY_X", matrix=MAT_SERVO_X),
            SC.insert_design(CARRIER_SC, name="P2_XY_OpenDeck_Carrier"),
            SC.insert_design(WING_SC, name="P2_XY_ServoX_Wing"),
            SC.insert_design(SADDLE_SC, name="P2_XY_FrontRight_Saddle"),
            *([SC.insert_design(SC.PARTS_DIR / "02_xy_herringbone_gears.sc", name="P2_XY_Herringbone_Gears")] if has_gears else []),
            # Conservative 360-deg swept envelope for shortened UpperY pinch lug (R=21.2 at Z=[116.4, 123.6])
            SC.new_component("Gear_Envelopes", activate=True),
            SC.cmd("sketch.create", plane=_xy(116.4, KX, KY), name="Env_UY_Lug_Sk"),
            SC.cmd("sketch.circle.center", center=[0, 0], diameter="42.40 mm"),
            SC.cmd("sketch.finish"),
            SC.cmd("solid.extrude", distance="7.2 mm", direction="positive", operation="new", body_name="Env_UY_Lug"),
            SC.activate_component("root"),
        ]
        SC.run_script(cmds, save_file=asm_tmp, param_check="strict", timeout=180)

        SHOT_DIR.mkdir(parents=True, exist_ok=True)
        for fname, cam in [
            ("p2_xy_context_front.png", {"target": [56, 4, 114], "yaw": round(math.radians(-42), 4), "pitch": round(math.radians(22), 4), "distance": 230}),
            ("p2_xy_context_rear.png", {"target": [64, 16, 108], "yaw": round(math.radians(142), 4), "pitch": round(math.radians(16), 4), "distance": 215}),
            ("p2_xy_context_under.png", {"target": [58, 6, 98], "yaw": round(math.radians(-125), 4), "pitch": round(math.radians(-22), 4), "distance": 225}),
        ]:
            _snapshot(asm_tmp, SHOT_DIR / fname, cam)

        mod_prefixes = ("P2_XY_OpenDeck", "P2_XY_ServoX", "P2_XY_FrontRight")
        slew_cases = [
            ("nominal", 0.0, 0.0, 0.0),
            ("stage_x_plus60", 60.0, 0.0, 0.0),
            ("slew_front_low_dY-15_dZ-7", 0.0, -15.0, -7.0),
            ("slew_rear_high_dY+15_dZ+4.5", 0.0, 15.0, 4.5),
            ("slew_rear_low_dY+15_dZ-7", 0.0, 15.0, -7.0),
        ]
        results: Dict[str, int] = {}
        for label, dx, dy, dz in slew_cases:
            scmds: List[SC.Cmd] = []
            if abs(dy) > 1e-6 or abs(dz) > 1e-6:
                moving_occs = [
                    "Stage_Y_Table", "Stage_X_Carriage", "XY_Knobs", "XL430_XY_Y", "XL430_XY_X",
                    "P2_XY_OpenDeck_Carrier", "P2_XY_ServoX_Wing", "P2_XY_FrontRight_Saddle", "Gear_Envelopes",
                ]
                if has_gears:
                    moving_occs.append("P2_XY_Herringbone_Gears")
                for occ in moving_occs:
                    scmds.append(SC.move_occurrence(occ, translate=[0.0, dy, dz]))
            if abs(dx) > 1e-6:
                scmds.append(SC.move_occurrence("Stage_X_Carriage", translate=[dx, 0.0, 0.0]))
            scmds.append(SC.cmd("inspect.interference", budget_s=60))
            res = SC.run_script(scmds, in_file=asm_tmp, results=True, param_check="strict", timeout=180)
            payload = res[-1].get("result", res[-1])
            assert "interferences" in payload, f"Bad interference payload: {res[-1]}"
            hits = [
                p for p in payload["interferences"]
                if float(p.get("volume_mm3", 0.0)) >= 0.05
                and (str(p.get("a", "")).startswith(mod_prefixes) or str(p.get("b", "")).startswith(mod_prefixes))
            ]
            results[label] = len(hits)
            summary = [(p["a"], p["b"], round(p["volume_mm3"], 3), [round(c, 1) for c in p.get("center", [])]) for p in hits]
            print(f"  [{label:28s}] {len(hits)} overlaps" + (f" -> {summary}" if hits else " (CLEAN!)"), flush=True)
        return results
    finally:
        for p in (asm_tmp, asm_tmp.with_suffix(".sc.bak")):
            if p.exists():
                p.unlink()


def _run_dfm_lint(sc_path: Path, tag: str) -> Dict[str, Any]:
    DFM_DIR.mkdir(parents=True, exist_ok=True)
    out_json = DFM_DIR / f"{tag}_dfm.json"
    out_png = DFM_DIR / f"{tag}_dfm.png"
    args = [
        sys.executable, "-m", "scripts.sc_dfm_lint", str(sc_path),
        "--out-json", str(out_json),
        "--out-png", str(out_png),
        "--out-dir", str(DFM_DIR / tag),
        "--no-fail-exit",
    ]
    proc = subprocess.run(args, capture_output=True, text=True, timeout=240)
    print(proc.stdout.strip(), flush=True)
    if proc.returncode != 0:
        print(proc.stderr.strip(), flush=True)
        raise RuntimeError(f"sc_dfm_lint failed on {sc_path.name}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> None:
    t0 = time.time()
    skip_carrier = "--skip-carrier" in sys.argv
    skip_wing = "--skip-wing" in sys.argv
    skip_saddle = "--skip-saddle" in sys.argv

    # 1. Build P2_XY_OpenDeck_Carrier (optimal print-bed face -Y=-67.20 -> bed_normal=[0, -1, 0] matching sc_dfm_lint!)
    if skip_carrier and CARRIER_SC.exists():
        carrier_info = SC.eval_design(CARRIER_SC)["bodies"][0]
        print(f"Reusing `{CARRIER_SC.name}` OK", flush=True)
    else:
        carrier_info = _build_part_clean(CARRIER_SC, "P2_XY_OpenDeck_Carrier", _carrier_base_commands, bed_normal=[0.0, -1.0, 0.0])

    # 2. Build P2_XY_ServoX_Wing (flat +X=93.50 print bed -> 0.0% overhang, bed_normal=[1, 0, 0]!)
    if skip_wing and WING_SC.exists():
        wing_info = SC.eval_design(WING_SC)["bodies"][0]
        print(f"Reusing `{WING_SC.name}` OK", flush=True)
    else:
        wing_info = _build_part_clean(WING_SC, "P2_XY_ServoX_Wing", _wing_base_commands, bed_normal=[1.0, 0.0, 0.0])

    # 3. Build P2_XY_FrontRight_Saddle (flat -Y=-67.20 print bed -> <0.5% overhang, bed_normal=[0, -1, 0]!)
    if skip_saddle and SADDLE_SC.exists():
        saddle_info = SC.eval_design(SADDLE_SC)["bodies"][0]
        print(f"Reusing `{SADDLE_SC.name}` OK", flush=True)
    else:
        saddle_info = _build_part_clean(SADDLE_SC, "P2_XY_FrontRight_Saddle", _saddle_base_commands, bed_normal=[0.0, -1.0, 0.0])

    # 4. Isolated studio renders of all 3 parts
    _snapshot(CARRIER_SC, SHOT_DIR / "p2_carrier_iso1.png", {"target": [60, -8, 120], "yaw": round(math.radians(-42), 4), "pitch": round(math.radians(24), 4), "distance": 165})
    _snapshot(WING_SC, SHOT_DIR / "p2_wing_iso1.png", {"target": [78, 14, 94], "yaw": round(math.radians(-48), 4), "pitch": round(math.radians(20), 4), "distance": 150})
    _snapshot(SADDLE_SC, SHOT_DIR / "p2_saddle_iso1.png", {"target": [52, -28, 144], "yaw": round(math.radians(-38), 4), "pitch": round(math.radians(26), 4), "distance": 135})

    # 5. 5-State B-Rep Integration Audit
    slew_audit = _run_integration_audit()

    # 6. Self-Lint ALL 3 Parts via `scripts/sc_dfm_lint.py`!
    print("\n=== Running `scripts/sc_dfm_lint.py` Self-Audit on ALL 3 XY Parts ===", flush=True)
    dfm_carrier = _run_dfm_lint(CARRIER_SC, "p2_xy_carrier")
    dfm_wing = _run_dfm_lint(WING_SC, "p2_xy_wing")
    dfm_saddle = _run_dfm_lint(SADDLE_SC, "p2_xy_saddle")

    # 7. Write `scans/analysis/p2_xy_plates_meta.json` (matched to `scripts/sc_assemble_p2_concept2.py` + `#154`!)
    fasteners: List[Dict[str, Any]] = []
    fea_bolts: List[Dict[str, Any]] = []

    for b in CLAMP_BOLTS_XY:
        fasteners.append({
            "name": b["name"],
            "origin_xyz": [b["x"], b["y"], b["z_top"]],
            "head_xyz": [b["x"], b["y"], b["z_seat"]],
            "tap_xyz": [b["x"], b["y"], 124.5],
            "axis_dir": [0.0, 0.0, 1.0],
            "head_dia": 5.5,
            "shaft_dia": 3.0,
            "shaft_len": b["shaft_len"],
            "start_offset_mm": 0.5,
            "driver_reach_mm": 40.0,
            "stage": "on_microscope",
            "pins_parts": ["P2_XY_FrontRight_Saddle", "P2_XY_OpenDeck_Carrier"],
            "ignore_bodies": ["P2_XY_FrontRight_Saddle", "P2_XY_OpenDeck_Carrier"],
        })
        fea_bolts.append({
            "name": b["name"],
            "head_body": "P2_XY_FrontRight_Saddle",
            "tap_body": "P2_XY_OpenDeck_Carrier",
            "head_xyz": [b["x"], b["y"], b["z_seat"]],
            "tap_xyz": [b["x"], b["y"], 124.5],
            "axis_dir": [0.0, 0.0, 1.0],
            "preload_N": 150.0,
        })

    for b in WING_BOLTS_XY:
        fasteners.append({
            "name": b["name"],
            "origin_xyz": [b["x"], b["y"], b["z_top"]],
            "head_xyz": [b["x"], b["y"], b["z_seat"]],
            "tap_xyz": [b["x"], b["y"], 113.5],
            "axis_dir": [0.0, 0.0, 1.0],
            "head_dia": 5.5,
            "shaft_dia": 3.0,
            "shaft_len": b["shaft_len"],
            "start_offset_mm": 0.5,
            "driver_reach_mm": 40.0,
            "stage": "on_microscope",
            "pins_parts": ["P2_XY_OpenDeck_Carrier", "P2_XY_ServoX_Wing"],
            "ignore_bodies": ["P2_XY_OpenDeck_Carrier", "P2_XY_ServoX_Wing"],
        })
        fea_bolts.append({
            "name": b["name"],
            "head_body": "P2_XY_OpenDeck_Carrier",
            "tap_body": "P2_XY_ServoX_Wing",
            "head_xyz": [b["x"], b["y"], b["z_seat"]],
            "tap_xyz": [b["x"], b["y"], 113.5],
            "axis_dir": [0.0, 0.0, 1.0],
            "preload_N": 150.0,
        })

    for idx, (bx, by) in enumerate(SERVO_Y_M25_XY, 1):
        fasteners.append({
            "name": f"ServoY_M25_{idx}",
            "origin_xyz": [bx, by, 109.7],
            "head_xyz": [bx, by, 109.7],
            "tap_xyz": [bx, by, 102.0],
            "axis_dir": [0.0, 0.0, 1.0],
            "head_dia": 4.5,
            "shaft_dia": 2.5,
            "shaft_len": 10.0,
            "start_offset_mm": 0.4,
            "driver_reach_mm": 40.0,
            "stage": "bench_subassembly",
            "pins_parts": ["P2_XY_OpenDeck_Carrier", "XL430_W250_T"],
            "ignore_bodies": ["XL430_W250_T"],
        })

    for idx, (bx, by) in enumerate(SERVO_X_M25_XY, 1):
        fasteners.append({
            "name": f"ServoX_M25_{idx}",
            "origin_xyz": [bx, by, 71.8],
            "head_xyz": [bx, by, 71.8],
            "tap_xyz": [bx, by, 79.5],
            "axis_dir": [0.0, 0.0, -1.0],
            "head_dia": 4.5,
            "shaft_dia": 2.5,
            "shaft_len": 10.0,
            "start_offset_mm": 0.4,
            "driver_reach_mm": 40.0,
            "stage": "bench_subassembly",
            "pins_parts": ["P2_XY_ServoX_Wing", "XL430_W250_T (2)"],
            "ignore_bodies": ["XL430_W250_T (2)"],
        })

    def _dfm_sum(rep: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "overall_status": rep.get("overall_status"),
            "counts": (rep.get("parts") or [{}])[0].get("counts", {}),
        }

    meta = {
        "author": "stage-builder",
        "concept": "Pass 2 Concept 2 (Round 2) — Sculpted XY Open Deck + Closed-Portal Bolt-On ServoX Wing + Dual-Lip Saddle",
        "parts": {
            "P2_XY_OpenDeck_Carrier": {"sc_file": str(CARRIER_SC), "bbox": carrier_info["bbox"], "closed": carrier_info["closed"]},
            "P2_XY_ServoX_Wing": {"sc_file": str(WING_SC), "bbox": wing_info["bbox"], "closed": wing_info["closed"]},
            "P2_XY_FrontRight_Saddle": {"sc_file": str(SADDLE_SC), "bbox": saddle_info["bbox"], "closed": saddle_info["closed"]},
        },
        "servos": {
            "XL430_XY_Y": MAT_SERVO_Y,
            "XL430_XY_X": MAT_SERVO_X,
        },
        "envelope_mm": {
            "X_max": round(max(float(carrier_info["bbox"]["max"][0]), float(wing_info["bbox"]["max"][0])), 2),
            "Y_min": round(float(carrier_info["bbox"]["min"][1]), 2),
            "Y_max": round(float(carrier_info["bbox"]["max"][1]), 2),
            "Z_min": round(float(wing_info["bbox"]["min"][2]), 2),
            "clamp_seam_mm": 2.20,
            "uppery_gear_relief_dia_mm": 43.2,
            "uppery_gear_relief_z_max_mm": 124.2,
        },
        "bridge_area_mm2": {
            "xy_wing_rear_spine_wall_net": 370.0,
            "xy_wing_front_portal_col": 207.0,
            "xy_wing_top_right_tie": 21.6,
            "xy_wing_combined_portal_cols": 577.0,
            "xy_servoy_riser_web": 363.4,
        },
        "fasteners": fasteners,
        "fea_bolts": fea_bolts,
        "fea_servos": [
            {
                "name": "Servo_Y",
                "body": "P2_XY_OpenDeck_Carrier",
                "horn_xyz": [SY_X, SY_Y, 113.2],
                "knob_xyz": [KX, KY, 113.2],
                "shaft_axis": [0.0, 0.0, 1.0],
                "r_pitch_mm": 16.0,
                "pressure_angle_deg": 20.0,
                "mount_holes_xyz": [[x, y, 108.0] for x, y in SERVO_Y_M25_XY],
                "patch_radius_mm": 4.0,
            },
            {
                "name": "Servo_X",
                "body": "P2_XY_ServoX_Wing",
                "horn_xyz": [SX_X, SX_Y, 68.3],
                "knob_xyz": [KX, KY, 68.3],
                "shaft_axis": [0.0, 0.0, -1.0],
                "r_pitch_mm": 16.0,
                "pressure_angle_deg": 20.0,
                "mount_holes_xyz": [[x, y, 73.6] for x, y in SERVO_X_M25_XY],
                "patch_radius_mm": 4.0,
            },
        ],
        "slew_audit": slew_audit,
        "dfm_summary": {
            "P2_XY_OpenDeck_Carrier": _dfm_sum(dfm_carrier),
            "P2_XY_ServoX_Wing": _dfm_sum(dfm_wing),
            "P2_XY_FrontRight_Saddle": _dfm_sum(dfm_saddle),
        },
    }
    META_JSON.parent.mkdir(parents=True, exist_ok=True)
    META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nWrote `{META_JSON}` OK! Total elapsed: {time.time() - t0:.1f}s", flush=True)
    print(f"Slew audit:  {slew_audit}", flush=True)
    print(f"DFM Carrier: {meta['dfm_summary']['P2_XY_OpenDeck_Carrier']}", flush=True)
    print(f"DFM Wing:    {meta['dfm_summary']['P2_XY_ServoX_Wing']}", flush=True)
    print(f"DFM Saddle:  {meta['dfm_summary']['P2_XY_FrontRight_Saddle']}", flush=True)


if __name__ == "__main__":
    main()
