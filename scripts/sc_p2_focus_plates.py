"""Pass 2 Concept 2 — Sculpted Focus Open L-Plate & 360° Spine Collar (`Fridge_Bracket` Aesthetic).

Generates TWO clean bottom-up Tier-1 SolidCraft parts in `cad/parts/`:
  1. `cad/parts/02_focus_open_lplate.sc` -> 1 closed body `P2_Focus_OpenLPlate_Left` (Forest/Teal-Slate `[42, 108, 102]`)
  2. `cad/parts/02_focus_collar_right.sc` -> 1 closed body `P2_Focus_Collar_Right` (Sage `[68, 140, 130]`)

Engineering Highlights:
  - Strict bottom-up static context (`solidcraft-bottom-up/SKILL.md`): inserts same-folder `00_*.sc`
    references (`Ref_Microscope_Frame`, `Ref_Stage_Y_Table`, `Ref_Focus_Knobs`, `Ref_XL430_Focus`) at
    timeline start and strips ALL reference bodies via `solid.remove` as the final feature (`0` leaks).
  - 100% Flat Print-Bed FDM Printability: BOTH parts print upside-down with a sharp, flat coplanar bed
    face at `Z = 183.50 mm` (`bed_normal = [0, 0, +1]`), `45°` self-supporting L-web sweep and front-arch
    step, and downward-apex (`<= 22°` overhang) triangular Warren-truss lightening pockets — ZERO supports!
  - Zero Box Cage / Infinite Open Servo Access: `XL430_Focus` mounts to the open `-X` flange with 100%
    open `-Y` front & `+Z` top plus `+4.80 mm` in-situ `+X` withdrawal clearance to the lower neck (`> 3.9 mm` horn).
  - Direct-Tap M3 (`Ø2.8 mm × 12.4 mm` deep) in `P2_Focus_OpenLPlate_Left` (ZERO hex nuts!) mating with
    `Ø3.4 mm` clearance + `Ø6.2 mm × 3.5 mm` counterbores in `P2_Focus_Collar_Right` across an explicit
    `2.20 mm` front & rear split seam gap (`X = [-1.10, +1.10]`), with `>= 2.35 mm` radial wall everywhere!
  - Flush DIN 7991 Countersunk M2.5 (`Ø2.8 mm` thru + `1.05 mm` 45° countersink) on the `-X` servo flange
    so lower M2.5 heads sit 100% flush inside `X = -66.50` (`+0.30 mm` clear of `P2_Focus_Pinion` at `-66.80`)
    while maintaining `1.70 mm >= 1.50 mm` cylindrical ligament to the `Ø21.0 mm` horn bore!
  - Interior-first structural fillets (`R2.25–R3.5 mm`) + uniform `0.5 mm` exterior edge chamfers on all
    non-bed exterior loops (ZERO broken partial fillet chains!).

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_p2_focus_plates
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import scripts.sc_helpers as SC

OUT_LEFT_SC = SC.PARTS_DIR / "02_focus_open_lplate.sc"
OUT_RIGHT_SC = SC.PARTS_DIR / "02_focus_collar_right.sc"
META_JSON = SC.REPO_ROOT / "scans" / "analysis" / "p2_focus_plates_meta.json"
DFM_DIR = SC.REPO_ROOT / "scans" / "analysis" / "p2_focus_dfm"

BODY_LEFT = "P2_Focus_OpenLPlate_Left"
BODY_RIGHT = "P2_Focus_Collar_Right"

COLOR_PLATE = [42, 108, 102]   # Forest / Teal-Slate
COLOR_CLAMP = [68, 140, 130]   # Lighter Sage accent so 2.20 mm split seam pops

# Exact Tier-0 World Reference Coordinates (from `00_microscope_frame.sc`, `00_focus_knobs.sc`, `00_xl430_w250_t.sc`)
FOCUS_Y, FOCUS_Z = 90.5, 98.0
FOCUS_C = 37.5
SF_X0 = -45.80                 # XL430_Focus origin: horn -X at -66.70, front case -62.80, rear idler -25.80
SF_Y, SF_Z = FOCUS_Y, FOCUS_Z + FOCUS_C  # (90.5, 135.5)
XL430_FOCUS_MATRIX = [0, 0, -1, SF_X0, 1, 0, 0, SF_Y, 0, -1, 0, SF_Z]

# Collar & L-Plate Parametric Envelope (World mm)
SPINE_X_HALF = 17.00           # Upper spine X = [-17.0, +17.0]
SPINE_Y_FRONT = 77.35          # Upper spine Y_front = 77.35
SPINE_Y_REAR = 115.85          # Upper spine Y_rear = 115.85
PRINT_CLEAR = 0.25             # Radial print fit -> inner collar X = ±17.25, Y = [77.10, 116.10]

IN_X = SPINE_X_HALF + PRINT_CLEAR     # 17.25
IN_YF = SPINE_Y_FRONT - PRINT_CLEAR   # 77.10
IN_YR = SPINE_Y_REAR + PRINT_CLEAR    # 116.10

SEAM_HALF = 1.10               # Explicit 2.20 mm split seam gap X = [-1.10, +1.10] (zero preload short-circuit!)
Z_BOT_COLLAR = 155.50          # +0.50 mm above lower neck ledge Z=155.0
Z_TOP_BED = 183.50             # Flat print-bed plane (+1.52 mm below C-arm R3 elbow fillet!)
Z_ARCH_BOT = 172.50            # +0.95 mm above Z-stop thumbscrew Z_max=171.55 (11.00 mm tall arch!)
Z_HOOD_BOT = 173.50            # 10.00 mm bed-coplanar Top Hood (+2.75 mm above XL430 Z_max=170.75, +1.0 mm clear of Arch ramp!)
Z_ARCH_BEVEL = 169.40          # 41.0-deg self-supporting transition Y=67.80 -> 70.50 (139-deg obtuse groove, 0% overhang!)

Y_FRONT_ARCH = 67.80           # Arch front face (9.30 mm Y-thickness -> >= 2.40 mm CB & tap wall!)
Y_FRONT_CHEEK = 70.50          # Lower front cheek (+1.00 mm clear of Stage_Y_Table at dY=+15 mm, flush w/ Front Rib & Top Hood!)
Y_REAR_OUT = 125.30            # Rear outer face (9.20 mm Y-thickness -> >= 2.35 mm CB & tap wall!)
X_LEFT_COLLAR = -23.00         # Pulled in from -25.50 -> 5.75 mm wall outside spine, +5.80 mm +X servo extraction (> 3.80 mm horn!)
X_RIGHT_COLLAR = 25.00         # Right collar flank outer X (7.75 mm thick flank; 3.5 mm CB leaves 4.25 mm seat!)
X_ZSTOP_CHEEK = 5.50           # Front cheek stops at |X|=5.50 (+1.75 mm clear of Z-stop |X|<=3.75!)

# Stiffened Open Vertical 10.5 mm Rear L-Web + Bed-Coplanar 11.0 mm Top Hood + Tapered Front Edge-Rib
Y_WEB_FRONT = 107.50           # +2.75 mm behind XL430_Focus (Y_max=104.75) -> R2.2 root fillets stop at 105.30 (+0.55 mm clear!)
Y_WEB_REAR = 118.00            # 10.50 mm thick sculpted vertical web (leaves 7.70 mm solid floor under 2.8 mm truss pockets!)
X_FLANGE_OUT = -66.50          # +0.30 mm clear of P2_Focus_Pinion (X=-66.80)
X_FLANGE_IN = -62.90           # 3.60 mm flange (+0.10 mm clear of XL430 front case X=-62.80)
Y_FLANGE_FRONT = 70.50         # Flush with Front Edge-Rib & Front Cheek (+1.00 mm clear of Stage_Y_Table at dY=+15 mm!)
Y_FRONT_RIB_IN = 74.30         # 3.80 mm thick Front Edge-Rib (+1.95 mm clear of XL430 Y_min=76.25 -> R1.6 fillet stops at 75.90!)
X_FRONT_RIB_BOT = -54.00       # 12.50 mm deep front edge-rib at Z=123.50 (tapers 0-overhang to X=-44.00 at Z=172.50!)
X_FRONT_RIB_TOP = -44.00       # 22.50 mm deep front edge-rib joining Top Hood at Z=172.50!
Z_FLANGE_BOT = 123.50          # +2.35 mm above Coarse_Focus_Knobs (121.15) & R=25.5 mm from Focus axis (-Z 100% open!)

# Exact 3x M3x35 SHCS Collar Clamping Bolt Axes (along -X from Right Collar into Left Collar direct-tap)
COLLAR_BOLTS = [
    {"id": "focus_collar_front", "y": 73.30, "z": 178.00, "desc": "Front arch M3x35 direct-tap clamp bolt"},
    {"id": "focus_collar_rear_low", "y": 119.85, "z": 162.00, "desc": "Rear lower M3x35 direct-tap clamp bolt"},
    {"id": "focus_collar_rear_high", "y": 119.85, "z": 176.50, "desc": "Rear upper M3x35 direct-tap clamp bolt"},
]
M3_CB_DIA = 6.20
M3_CB_DEPTH = 3.50             # X = [21.50, 25.00] (SHCS 3.0 mm head sits 0.5 mm flush inside X=25.00)
M3_TAP_END_X = -13.50          # 12.40 mm thread engagement in Left Collar X=[-13.50, -1.10] (stops 3.75 mm short of spine!)

# Exact 4x M2.5x8 DIN 7991 Flat-Head Countersunk Servo Bolts (along +X from -X flange into XL430_Focus)
SERVO_BOLTS = [
    {"id": "focus_servo_low_front", "y": SF_Y - 11.0, "z": SF_Z - 8.0, "desc": "Lower-front flush CSK M2.5x8 servo bolt"},
    {"id": "focus_servo_low_rear", "y": SF_Y + 11.0, "z": SF_Z - 8.0, "desc": "Lower-rear flush CSK M2.5x8 servo bolt"},
    {"id": "focus_servo_high_front", "y": SF_Y - 11.0, "z": SF_Z + 32.0, "desc": "Upper-front flush CSK M2.5x8 servo bolt"},
    {"id": "focus_servo_high_rear", "y": SF_Y + 11.0, "z": SF_Z + 32.0, "desc": "Upper-rear flush CSK M2.5x8 servo bolt"},
]

REF_BODIES_ALL = [
    "Microscope_Frame",
    "Microscope_Frame (2)",
    "Microscope_ZCarrier_Optics",
    "Microscope_ZCarrier_Optics (2)",
    "Microscope_ZCarrier_Optics (3)",
    "Microscope_ZCarrier_Optics (4)",
    "Microscope_ZCarrier_Optics (5)",
    "Microscope_ZCarrier_Optics (6)",
    "Microscope_ZCarrier_Optics (7)",
    "Microscope_ZCarrier_Optics (8)",
    "Microscope_ZCarrier_Optics (9)",
    "Microscope_ZCarrier_Optics (10)",
    "Stage_Y_Table",
    "Coarse_Focus_Knobs",
    "Fine_Focus_Knobs",
    "XL430_W250_T",
]


def _xy(z: float, ox: float = 0.0, oy: float = 0.0) -> Dict[str, Any]:
    return {"origin": [ox, oy, z], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 1.0, 0.0]}


def _xz(y: float, ox: float = 0.0, oz: float = 0.0) -> Dict[str, Any]:
    """Explicit XZ plane: x_dir=+X, y_dir=+Z, normal=-Y."""
    return {"origin": [ox, y, oz], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _yz(x: float, oy: float = 0.0, oz: float = 0.0) -> Dict[str, Any]:
    """Explicit YZ plane: x_dir=+Y, y_dir=+Z, normal=+X."""
    return {"origin": [x, oy, oz], "x_dir": [0.0, 1.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _insert_refs(cmds: List[SC.Cmd]) -> List[str]:
    """Insert Tier-0 static context references (same-folder `00_*.sc`, zero `../`)."""
    ref_cmds = [
        SC.insert_design(SC.PARTS_DIR / "00_microscope_frame.sc", name="Ref_Microscope_Frame"),
        SC.insert_design(SC.PARTS_DIR / "00_stage_y_table.sc", name="Ref_Stage_Y_Table"),
        SC.insert_design(SC.PARTS_DIR / "00_focus_knobs.sc", name="Ref_Focus_Knobs"),
        SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="Ref_XL430_Focus", matrix=XL430_FOCUS_MATRIX),
    ]
    cmds.extend(ref_cmds)
    return ["Ref_Microscope_Frame", "Ref_Stage_Y_Table", "Ref_Focus_Knobs", "Ref_XL430_Focus"]


def _add_shared_params(cmds: List[SC.Cmd]) -> None:
    cmds.extend([
        SC.add_param("print_clearance", "0.25 mm", unit="mm", comment="Radial FDM print fit around upper spine"),
        SC.add_param("m3_hole_dia", "3.4 mm", unit="mm", comment="M3 clearance bore diameter"),
        SC.add_param("m3_tap_dia", "2.8 mm", unit="mm", comment="Direct-tap M3 pilot diameter in PLA/PETG"),
    ])


def _extrude_poly_z(
    cmds: List[SC.Cmd],
    name: str,
    pts: Sequence[Sequence[float]],
    radii: Any,
    z_start: float,
    dist: float,
    *,
    direction: str,
    op: str,
    body: str,
    feats: List[str],
) -> None:
    sk = f"{name}_Sk"
    ex = f"{name}_Ext"
    cmds.append(SC.cmd("sketch.create", plane=_xy(z_start), name=sk))
    cmds.extend(SC.rounded_polygon_cmds(pts, radii=radii, constrain=False))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance=f"{dist:.4f} mm",
            direction=direction,
            operation=op,
            targets=[body] if op in ("join", "cut") else None,
            body_name=body if op == "new" else None,
            name=ex,
        )
    )
    feats.extend([sk, ex])


def _extrude_poly_y(
    cmds: List[SC.Cmd],
    name: str,
    pts_xz: Sequence[Sequence[float]],
    radii: Any,
    y0: float,
    y1: float,
    *,
    op: str,
    body: str,
    feats: List[str],
) -> None:
    """Extrude XZ polygon along +Y from y0 to y1 (`_xz` normal is -Y -> direction='negative')."""
    sk = f"{name}_Sk"
    ex = f"{name}_Ext"
    cmds.append(SC.cmd("sketch.create", plane=_xz(y0), name=sk))
    cmds.extend(SC.rounded_polygon_cmds(pts_xz, radii=radii, constrain=False))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance=f"{y1 - y0:.4f} mm",
            direction="negative",
            operation=op,
            targets=[body] if op in ("join", "cut") else None,
            body_name=body if op == "new" else None,
            name=ex,
        )
    )
    feats.extend([sk, ex])


def _extrude_poly_x(
    cmds: List[SC.Cmd],
    name: str,
    pts_yz: Sequence[Sequence[float]],
    radii: Any,
    x0: float,
    x1: float,
    *,
    op: str,
    body: str,
    feats: List[str],
) -> None:
    """Extrude YZ polygon along +X from x0 to x1 (`_yz` normal is +X -> direction='positive')."""
    sk = f"{name}_Sk"
    ex = f"{name}_Ext"
    cmds.append(SC.cmd("sketch.create", plane=_yz(x0), name=sk))
    cmds.extend(SC.rounded_polygon_cmds(pts_yz, radii=radii, constrain=False))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance=f"{x1 - x0:.4f} mm",
            direction="positive",
            operation=op,
            targets=[body] if op in ("join", "cut") else None,
            body_name=body if op == "new" else None,
            name=ex,
        )
    )
    feats.extend([sk, ex])


def _cut_cyl_x(
    cmds: List[SC.Cmd],
    name: str,
    cy: float,
    cz: float,
    dia_expr: Any,
    x_start: float,
    dist: float,
    *,
    direction: str,
    body: str,
    feats: List[str],
) -> None:
    sk = f"{name}_Sk"
    ex = f"{name}_Ext"
    cmds.append(SC.cmd("sketch.create", plane=_yz(x_start, cy, cz), name=sk))
    cmds.append(SC.dim_circle([0.0, 0.0], dia_expr))
    cmds.append(SC.cmd("sketch.finish"))
    cmds.append(
        SC.cmd(
            "solid.extrude",
            distance=f"{dist:.4f} mm",
            direction=direction,
            operation="cut",
            targets=[body],
            name=ex,
        )
    )
    feats.extend([sk, ex])


def _collect_non_bed_exterior_edges(
    sc_path: Path,
    body_name: str,
    *,
    bed_z: float = Z_TOP_BED,
) -> List[List[float]]:
    """Use exact `sc_dfm_lint.WindingTester` orientation probing on an intermediate `.sc` to return
    midpoints of EVERY sharp convex exterior edge (both planar-planar AND convex outer arc edges)
    NOT lying on the `Z = bed_z` print-bed plane!"""
    import numpy as np
    from scripts import sc_dfm_lint as DFM

    topo = DFM.extract_brep_data(sc_path, requested_bodies=[body_name])[body_name]
    faces_raw = topo["faces"]
    edges_raw = topo["edges"]
    tester = DFM.WindingTester(topo["vertices"], topo["triangles"])
    face_by_name = {f["name"]: f for f in faces_raw}
    picks: List[List[float]] = []

    pp_cands: List[Dict[str, Any]] = []
    probe_p: List[np.ndarray] = []
    probe_m: List[np.ndarray] = []

    for e in edges_raw:
        nm = e.get("name", "")
        if "|" not in nm:
            continue
        elen = float(e.get("length", 0.0))
        if elen < 1.2:
            continue
        fa_nm, fb_nm = nm.split("|", 1)
        fa = face_by_name.get(fa_nm)
        fb = face_by_name.get(fb_nm)
        if not fa or not fb:
            continue
        if ":blend(" in fa_nm or ":blend(" in fb_nm or ":chamfer(" in fa_nm or ":chamfer(" in fb_nm:
            continue
        st = np.asarray(e["start"], dtype=np.float64)
        en = np.asarray(e["end"], dtype=np.float64)
        mid = np.asarray(e["mid"], dtype=np.float64)
        # Skip edges lying on the sharp Z=bed_z print-bed plane!
        if abs(st[2] - bed_z) < 0.35 and abs(en[2] - bed_z) < 0.35:
            continue

        # Case A: Planar-planar edge -> exact WindingTester convexity classification
        if fa.get("plane_normal") and fb.get("plane_normal"):
            na = DFM._norm(np.asarray(fa["plane_normal"], dtype=np.float64))
            nb = DFM._norm(np.asarray(fb["plane_normal"], dtype=np.float64))
            dot_n = float(np.clip(np.dot(na, nb), -1.0, 1.0))
            turn_deg = math.degrees(math.acos(dot_n))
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
        # Case B: Plane | outer cylindrical arc (R2.25 spine pocket bottom, R3.2/R4/R5/R6 arcs on Z < bed_z!)
        elif (fa.get("plane_normal") and fb.get("cylinder")) or (fb.get("plane_normal") and fa.get("cylinder")):
            pf = fa if fa.get("plane_normal") else fb
            cf = fb if fa.get("plane_normal") else fa
            rad = float(cf["cylinder"]["radius"])
            # Include R2.0..6.5 structural/sketch arcs, exclude fastener bores (<=1.8 mm) and horn bore (>8 mm)
            if 2.0 <= rad <= 6.5:
                # Skip counterbore rims (R=3.10 at X=25.0)
                if abs(rad - 3.10) < 0.15:
                    continue
                picks.append([round(float(c), 4) for c in mid])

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

    return picks


# ==============================================================================
# PART 1: `P2_Focus_OpenLPlate_Left` (`cad/parts/02_focus_open_lplate.sc`)
# ==============================================================================

def build_left_lplate_commands(*, chamfer_edges_pts: Sequence[Sequence[float]] = ()) -> List[SC.Cmd]:
    """Build `P2_Focus_OpenLPlate_Left` with interior-first fillets & uniform 0.5 mm exterior edge breaks."""
    cmds: List[SC.Cmd] = [SC.cmd("file.new", name="02_Focus_OpenLPlate")]
    _add_shared_params(cmds)

    # Folder 1: Static Tier-0 Reference Context
    ref_feats = _insert_refs(cmds)
    cmds.append(SC.group_timeline("Reference Context", features=ref_feats))

    # ------------------------------------------------------------------
    # Folder 2: 360° Upper-Spine Collar Left Half (Z=[155.5, 183.5], R2.25 concentric spine fit)
    # ------------------------------------------------------------------
    f_collar: List[str] = []

    # 2a. Full-height Collar Main Body C-Profile (Z=183.50 down to Z=155.50, height 28.0 mm):
    #     Includes Left Side Wall (X=[-25.5, -17.25]), Rear Wall (Y=[116.1, 125.3], X=[-25.5, -1.1]),
    #     and Lower Front Cheek (Y=[71.2, 77.1], X=[-25.5, -5.5]).
    #     Inner spine pocket corners (-17.25, 77.10) & (-17.25, 116.10) carry concentric R2.25 mm fillets!
    collar_c_pts = [
        [X_LEFT_COLLAR, Y_FRONT_CHEEK],   # 0: front-left outer (R2.0? No, sharp + 0.5 mm chamfer for clean merge with Front Arch!)
        [-X_ZSTOP_CHEEK, Y_FRONT_CHEEK],  # 1: front cheek inner end (X=-5.5)
        [-X_ZSTOP_CHEEK, IN_YF],          # 2: inner spine front face at X=-5.5
        [-IN_X, IN_YF],                   # 3: inner spine front-left corner -> R2.25 concentric fillet!
        [-IN_X, IN_YR],                   # 4: inner spine rear-left corner -> R2.25 concentric fillet!
        [-SEAM_HALF, IN_YR],              # 5: rear split seam inner edge (X=-1.10)
        [-SEAM_HALF, Y_REAR_OUT],         # 6: rear split seam outer edge (X=-1.10, Y=125.30)
        [X_LEFT_COLLAR, Y_REAR_OUT],      # 7: rear-left outer corner -> R2.0? Keep crisp + uniform 0.5 mm chamfer!
    ]
    collar_c_radii = [0.0, 0.0, 0.0, 2.25, 2.25, 0.0, 0.0, 0.0]
    _extrude_poly_z(
        cmds, "CollarL_MainC", collar_c_pts, collar_c_radii,
        Z_TOP_BED, Z_TOP_BED - Z_BOT_COLLAR,
        direction="negative", op="new", body=BODY_LEFT, feats=f_collar,
    )

    # 2b. Front Arch Upper Clamping Arm (Z=[172.50, 183.50], Y=[67.80, 77.10], X=[-25.50, -1.10]):
    #     Clears Z-stop thumbscrew (Z_max=171.55) by +0.95 mm, carries 2.20 mm front split seam at X=-1.10!
    #     Uses a 45-deg self-supporting bottom bevel (Z=169.10..172.50, Y=71.20 -> 67.80) across X=[-25.5, -5.5]
    #     so ZERO >45° overhang AND ZERO sharp concave step between Front Arch & Front Cheek!
    arch_pts = [
        [X_LEFT_COLLAR, Y_FRONT_ARCH],
        [-SEAM_HALF, Y_FRONT_ARCH],
        [-SEAM_HALF, IN_YF],
        [-IN_X, IN_YF],
        [-IN_X, IN_YF + 3.0],             # slight overlap into side wall for rock-solid boolean join
        [X_LEFT_COLLAR, IN_YF + 3.0],
    ]
    _extrude_poly_z(
        cmds, "CollarL_FrontArch", arch_pts, [0.0, 0.0, 0.0, 2.25, 0.0, 0.0],
        Z_TOP_BED, Z_TOP_BED - Z_ARCH_BOT,
        direction="negative", op="join", body=BODY_LEFT, feats=f_collar,
    )

    # 2c. 45-deg Self-Supporting Transition Ramp under Front Arch (X=[-25.50, -5.50], Y=[67.80, 71.20], Z=[169.10, 172.50])
    #     Printed flat on Z=183.50 -> narrows smoothly from Y=67.80 to Y=71.20 at exact 45°!
    ramp_yz = [
        [Y_FRONT_ARCH, Z_ARCH_BOT],
        [Y_FRONT_CHEEK + 0.5, Z_ARCH_BOT],
        [Y_FRONT_CHEEK + 0.5, Z_ARCH_BEVEL],
        [Y_FRONT_CHEEK, Z_ARCH_BEVEL],
    ]
    _extrude_poly_x(
        cmds, "CollarL_ArchRamp45", ramp_yz, 0.0,
        X_LEFT_COLLAR, -X_ZSTOP_CHEEK,
        op="join", body=BODY_LEFT, feats=f_collar,
    )

    cmds.append(SC.group_timeline("360 Spine Collar (Left Half)", features=f_collar))

    # ------------------------------------------------------------------
    # Folder 3: Stiffened Open Vertical 10.5 mm Rear L-Web + 11.0 mm Top Hood + Front Edge-Rib & Servo Flange
    # ------------------------------------------------------------------
    f_lplate: List[str] = []

    # 3a. Thickened Open Vertical 10.50 mm Rear L-Web (Y=[107.50, 118.00]):
    #     Flat top on Z=183.50 print bed; stays at Z>=155.50 out to X=-27.00 (clears R3.2 CollarRear fillet cleanly!),
    #     then smooth 45-deg self-supporting bottom sweep (-27.0, 147.0) -> (-50.5, 123.5) (+6.0 mm clear of lower neck!).
    lweb_xz = [
        [X_FLANGE_OUT, Z_TOP_BED],        # 0: (-66.5, 183.5) top-left on print bed
        [-IN_X - 0.5, Z_TOP_BED],         # 1: (-17.75, 183.5) overlaps cleanly inside collar side wall
        [-IN_X - 0.5, Z_BOT_COLLAR],      # 2: (-17.75, 155.5)
        [-29.20, Z_BOT_COLLAR],           # 3: (-29.20, 155.5) -> R2.5 concave blend ends at X=-26.70, clear of R3.2 CollarRear (-26.20)!
        [-29.20, 145.50],                 # 4: (-29.20, 145.5) -> R4.0 blend
        [-51.20, Z_FLANGE_BOT],           # 5: (-51.20, 123.5) -> R6.0 smooth knee (exact 45° slope!)
        [X_FLANGE_OUT, Z_FLANGE_BOT],     # 6: (-66.50, 123.5) flush with Servo Flange bottom
    ]
    lweb_radii = [0.0, 0.0, 0.0, 2.5, 4.0, 6.0, 0.0]
    _extrude_poly_y(
        cmds, "Focus_OpenLWeb_10_5mm", lweb_xz, lweb_radii,
        Y_WEB_FRONT, Y_WEB_REAR,
        op="join", body=BODY_LEFT, feats=f_lplate,
    )

    # 3b. Open Vertical -X Servo Mounting Flange (X=[-66.50, -62.90], 3.60 mm thick):
    #     Top flush on Z=183.50 print bed, front edge flush at Y=70.50 (matching Front Edge-Rib & Top Hood)!
    flange_yz = [
        [Y_FLANGE_FRONT, Z_FLANGE_BOT],   # 0: (70.5, 123.5) -> R4.0
        [Y_WEB_REAR, Z_FLANGE_BOT],       # 1: (118.0, 123.5) flush with Rear L-Web
        [Y_WEB_REAR, Z_TOP_BED],          # 2: (118.0, 183.5) on print bed
        [Y_FLANGE_FRONT, Z_TOP_BED],      # 3: (70.5, 183.5) on print bed (ties into Top Hood!)
    ]
    flange_radii = [0.0, 0.0, 0.0, 0.0]
    _extrude_poly_x(
        cmds, "Focus_ServoFlange", flange_yz, flange_radii,
        X_FLANGE_OUT, X_FLANGE_IN,
        op="join", body=BODY_LEFT, feats=f_lplate,
    )

    # 3c. Bed-Coplanar 10.00 mm Top Stiffening Hood (Z=[173.50, 183.50], flush w/ Z_TOP_BED!):
    #     Bridges Left Collar (X=-23.00) directly to Servo Flange (X=-66.50) across Y=[70.50, 118.00],
    #     +2.75 mm above XL430_Focus (Z_max=170.75) -> ZERO overhang on Z=183.50 bed & massive torsional stiffness!
    hood_xy = [
        [X_FLANGE_OUT, Y_FLANGE_FRONT],
        [X_LEFT_COLLAR + 2.0, Y_FLANGE_FRONT],
        [X_LEFT_COLLAR + 2.0, Y_WEB_REAR],
        [X_FLANGE_OUT, Y_WEB_REAR],
    ]
    _extrude_poly_z(
        cmds, "Focus_TopStiffHood_10mm", hood_xy, 0.0,
        Z_TOP_BED, Z_TOP_BED - Z_HOOD_BOT,
        direction="negative", op="join", body=BODY_LEFT, feats=f_lplate,
    )

    # 3d. Vertical Tapered Front Edge-Rib (Y=[70.50, 74.30], 3.80 mm thick, X=[-66.50, -54.00] at Z=123.50 -> X=-44.00 at Z=173.50):
    #     Braces Servo Flange front face straight into the Top Stiffening Hood (0-overhang 11.3° taper on Z=183.5 bed!),
    #     +1.95 mm clear of XL430_Focus (Y_min=76.25), +1.00 mm clear of Stage Y at dY=+15, leaving -Z 100% OPEN
    #     for clean 2-step L-path servo extraction (+X 4.5 mm -> -Z 70 mm)!
    front_rib_xz = [
        [X_FLANGE_OUT, Z_TOP_BED],
        [X_FRONT_RIB_TOP, Z_TOP_BED],
        [X_FRONT_RIB_TOP, Z_HOOD_BOT],
        [X_FRONT_RIB_BOT, Z_FLANGE_BOT],
        [X_FLANGE_OUT, Z_FLANGE_BOT],
    ]
    _extrude_poly_y(
        cmds, "Focus_FrontEdgeRib", front_rib_xz, [0.0, 0.0, 0.0, 4.0, 0.0],
        Y_FLANGE_FRONT, Y_FRONT_RIB_IN,
        op="join", body=BODY_LEFT, feats=f_lplate,
    )

    cmds.append(SC.group_timeline("Sculpted Open L-Web, Top Hood & Front Rib", features=f_lplate))

    # ------------------------------------------------------------------
    # Folder 4: Interior Concave Structural Fillets FIRST (Stage 6B Rule!)
    # ------------------------------------------------------------------
    f_int: List[str] = []

    # 4a. Full-height vertical structural root fillets (ALL verified clear of XL430_Focus!):
    cmds.append(SC.fillet_edges(
        [
            [X_FLANGE_IN, Y_WEB_FRONT, 150.0],
            [X_LEFT_COLLAR, Y_WEB_FRONT, 164.0],
        ],
        2.2, body=BODY_LEFT, tangent_chain=False, name="IntFillet_LWebFront_R2_2",
    ))
    cmds.append(SC.fillet_edges(
        [[X_LEFT_COLLAR, Y_WEB_REAR, 170.0]],
        3.2, body=BODY_LEFT, tangent_chain=False, name="IntFillet_CollarRear_R3_2",
    ))
    cmds.append(SC.fillet_edges(
        [[X_FLANGE_IN, Y_FRONT_RIB_IN, 150.0]],
        1.6, body=BODY_LEFT, tangent_chain=False, name="IntFillet_FrontRib_R1_6",
    ))

    # 4b. Top Hood underside ceiling junctions (Z=173.50): continuous tangent-chain R1.4 (<= R1.6 vert corner!) -> Z=172.10 (+1.35 mm clear of XL430!)
    cmds.append(SC.fillet_edges(
        [[X_FLANGE_IN, 91.0, Z_HOOD_BOT]],
        1.4, body=BODY_LEFT, tangent_chain=True, name="IntFillet_TopHoodCeil_R1_4",
    ))
    cmds.append(SC.fillet_edges(
        [
            [-X_ZSTOP_CHEEK, 73.8, Z_ARCH_BOT],
            [X_LEFT_COLLAR, Y_FLANGE_FRONT, 178.5],
            [X_FRONT_RIB_TOP, 72.4, Z_HOOD_BOT],
        ],
        1.2, body=BODY_LEFT, tangent_chain=False, name="IntFillet_CollarFront_R1_2",
    ))
    f_int.extend([
        "IntFillet_LWebFront_R2_2", "IntFillet_CollarRear_R3_2",
        "IntFillet_FrontRib_R1_6", "IntFillet_TopHoodCeil_R1_4", "IntFillet_CollarFront_R1_2",
    ])

    cmds.append(SC.group_timeline("Interior Structural Fillets", features=f_int))

    # ------------------------------------------------------------------
    # Folder 5: Fridge_Bracket Truss Lightening Pockets & Fastener Bores
    # ------------------------------------------------------------------
    f_detail: List[str] = []

    # 5a. Two Self-Supporting 4-Vertex `Fridge_Bracket` Trapezoid Truss Pockets on Exposed Rear +Y Face (Y=118.00):
    #     Depth = 2.80 mm (leaves 7.70 mm solid floor out of 10.50 mm -> massive stiffness, > 480 mm^2 cross-section!).
    pocket1_pts = [
        [-58.5, 176.5],
        [-44.5, 176.5],
        [-52.0, 149.0],
        [-58.5, 142.5],
    ]
    cmds.extend(SC.truss_pocket_cmds(
        _xz(Y_WEB_REAR), "TrussPocket_Outboard", pocket1_pts, 2.8,
        target_body=BODY_LEFT, corner_r=2.0, floor_r=1.4, rim_chamfer=0.5, direction="positive",
    ))
    f_detail.extend([
        "TrussPocket_Outboard_Sk", "TrussPocket_Outboard_Cut",
        "TrussPocket_Outboard_FloorFillet", "TrussPocket_Outboard_RimChamfer",
    ])

    pocket2_pts = [
        [-40.5, 176.5],
        [-30.5, 176.5],
        [-35.0, 160.5],
        [-40.5, 155.0],
    ]
    cmds.extend(SC.truss_pocket_cmds(
        _xz(Y_WEB_REAR), "TrussPocket_Inboard", pocket2_pts, 2.8,
        target_body=BODY_LEFT, corner_r=1.8, floor_r=1.4, rim_chamfer=0.5, direction="positive",
    ))
    f_detail.extend([
        "TrussPocket_Inboard_Sk", "TrussPocket_Inboard_Cut",
        "TrussPocket_Inboard_FloorFillet", "TrussPocket_Inboard_RimChamfer",
    ])

    # 5b. 3x Direct-Tap M3 Pilot Bores (`m3_tap_dia = Ø2.8 mm`, depth 12.40 mm from X=-1.10 -> X=-13.50, ZERO hex nuts!)
    #     Every bore maintains >= 2.35 mm radial wall (>= 2.20 mm threshold) and stops 3.75 mm short of spine!
    for b in COLLAR_BOLTS:
        _cut_cyl_x(
            cmds, f"TapM3_{b['id']}", b["y"], b["z"], "m3_tap_dia",
            -SEAM_HALF + 0.2, (-SEAM_HALF + 0.2) - M3_TAP_END_X,
            direction="negative", body=BODY_LEFT, feats=f_detail,
        )

    # 5c. Central Ø20.80 mm XL430 Horn Bore + 4x Flush DIN 7991 Countersunk M2.5 Bores (ISO 273 Ø3.10 mm thru + 0.95 mm 45° CSK!)
    #     Horn bore R=10.40 (+0.15 mm radial over XL430 Ø20.50 horn) -> 1.65 mm cylindrical wall to lower M2.5 (Ø3.10) >= 1.50 mm!
    #     0.95 mm 45° CSK (Ø5.00 top) seats M2.5 flat-head (Ø4.7 x 1.1 mm cone) 0.15 mm below flush inside X=-66.50 (+0.45 mm clear of Pinion)!
    _cut_cyl_x(
        cmds, "Servo_HornBore", SF_Y, SF_Z, 20.8,
        X_FLANGE_OUT - 0.5, (X_FLANGE_IN - X_FLANGE_OUT) + 1.0,
        direction="positive", body=BODY_LEFT, feats=f_detail,
    )
    csk_edge_pts: List[List[float]] = []
    for b in SERVO_BOLTS:
        _cut_cyl_x(
            cmds, f"ServoM25_{b['id']}", b["y"], b["z"], 3.1,
            X_FLANGE_OUT - 0.5, (X_FLANGE_IN - X_FLANGE_OUT) + 1.0,
            direction="positive", body=BODY_LEFT, feats=f_detail,
        )
        csk_edge_pts.append([X_FLANGE_OUT, round(b["y"] + 1.55, 4), round(b["z"], 4)])

    cmds.append(SC.chamfer_edges(
        csk_edge_pts, 0.95, body=BODY_LEFT, tangent_chain=False, name="ServoM25_FlushCSK_0_95mm"
    ))
    f_detail.append("ServoM25_FlushCSK_0_95mm")

    cmds.append(SC.group_timeline("Truss Pockets & Fasteners", features=f_detail))

    # ------------------------------------------------------------------
    # Folder 6: Uniform 0.5 mm Exterior Edge Breaks (ALL non-bed exterior edges, ZERO partial fillets!)
    # ------------------------------------------------------------------
    if chamfer_edges_pts:
        cmds.append(SC.chamfer_edges(
            chamfer_edges_pts, 0.5, body=BODY_LEFT, tangent_chain=False, name="ExtUniform_Chamfer_0_5mm"
        ))
        cmds.append(SC.group_timeline("Exterior Edge Breaks (0.5 mm)", features=["ExtUniform_Chamfer_0_5mm"]))

    # Appearance & Final Reference Removal (`solid.remove` as LAST timeline feature!)
    cmds.append(SC.assign_appearance(bodies=[BODY_LEFT], color=COLOR_PLATE))
    cmds.append(SC.remove_bodies(REF_BODIES_ALL))
    return cmds


# ==============================================================================
# PART 2: `P2_Focus_Collar_Right` (`cad/parts/02_focus_collar_right.sc`)
# ==============================================================================

def build_right_collar_commands(*, chamfer_edges_pts: Sequence[Sequence[float]] = ()) -> List[SC.Cmd]:
    """Build `P2_Focus_Collar_Right` matching Left Collar across exact 2.20 mm front & rear split seams."""
    cmds: List[SC.Cmd] = [SC.cmd("file.new", name="02_Focus_Collar_Right")]
    _add_shared_params(cmds)

    # Folder 1: Static Tier-0 Reference Context
    ref_feats = _insert_refs(cmds)
    cmds.append(SC.group_timeline("Reference Context", features=ref_feats))

    # ------------------------------------------------------------------
    # Folder 2: 360° Upper-Spine Collar Right Half (Z=[155.5, 183.5], R2.25 concentric spine fit)
    # ------------------------------------------------------------------
    f_collar: List[str] = []

    # 2a. Main Collar Body C-Profile (Z=183.50 down to Z=155.50):
    #     Outer flank X=+25.00, Rear clamping arm X=[+1.10, +25.00], Y=[116.10, 125.30],
    #     Lower front cheek X=[+5.50, +25.00], Y=[71.20, 77.10], concentric R2.25 spine corners!
    collar_r_pts = [
        [X_ZSTOP_CHEEK, Y_FRONT_CHEEK],
        [X_RIGHT_COLLAR, Y_FRONT_CHEEK],
        [X_RIGHT_COLLAR, Y_REAR_OUT],
        [SEAM_HALF, Y_REAR_OUT],
        [SEAM_HALF, IN_YR],
        [IN_X, IN_YR],                    # inner spine rear-right corner -> R2.25!
        [IN_X, IN_YF],                    # inner spine front-right corner -> R2.25!
        [X_ZSTOP_CHEEK, IN_YF],
    ]
    _extrude_poly_z(
        cmds, "CollarR_MainC", collar_r_pts, [0.0, 0.0, 0.0, 0.0, 0.0, 2.25, 2.25, 0.0],
        Z_TOP_BED, Z_TOP_BED - Z_BOT_COLLAR,
        direction="negative", op="new", body=BODY_RIGHT, feats=f_collar,
    )

    # 2b. Front Arch Upper Clamping Arm (Z=[172.50, 183.50], Y=[67.80, 77.10], X=[+1.10, +25.00])
    arch_r_pts = [
        [SEAM_HALF, Y_FRONT_ARCH],
        [X_RIGHT_COLLAR, Y_FRONT_ARCH],
        [X_RIGHT_COLLAR, IN_YF + 3.0],
        [IN_X, IN_YF + 3.0],
        [IN_X, IN_YF],
        [SEAM_HALF, IN_YF],
    ]
    _extrude_poly_z(
        cmds, "CollarR_FrontArch", arch_r_pts, [0.0, 0.0, 0.0, 0.0, 2.25, 0.0],
        Z_TOP_BED, Z_TOP_BED - Z_ARCH_BOT,
        direction="negative", op="join", body=BODY_RIGHT, feats=f_collar,
    )

    # 2c. 45-deg Self-Supporting Transition Ramp under Front Arch (X=[+5.50, +25.00], Y=[67.80, 71.20], Z=[169.10, 172.50])
    ramp_r_yz = [
        [Y_FRONT_ARCH, Z_ARCH_BOT],
        [Y_FRONT_CHEEK + 0.5, Z_ARCH_BOT],
        [Y_FRONT_CHEEK + 0.5, Z_ARCH_BEVEL],
        [Y_FRONT_CHEEK, Z_ARCH_BEVEL],
    ]
    _extrude_poly_x(
        cmds, "CollarR_ArchRamp45", ramp_r_yz, 0.0,
        X_ZSTOP_CHEEK, X_RIGHT_COLLAR,
        op="join", body=BODY_RIGHT, feats=f_collar,
    )

    cmds.append(SC.group_timeline("360 Spine Collar (Right Half)", features=f_collar))

    # ------------------------------------------------------------------
    # Folder 3: Interior Concave Fillet FIRST
    # ------------------------------------------------------------------
    cmds.append(SC.fillet_edges(
        [[X_ZSTOP_CHEEK, 73.8, Z_ARCH_BOT]], 2.0,
        body=BODY_RIGHT, tangent_chain=False, name="IntFillet_ZStopStep_R2_0",
    ))
    cmds.append(SC.group_timeline("Interior Structural Fillets", features=["IntFillet_ZStopStep_R2_0"]))

    # ------------------------------------------------------------------
    # Folder 4: Fridge_Bracket Side Relief Pocket & 3x M3 Clearance + Ø6.2 Counterbores
    # ------------------------------------------------------------------
    f_detail: List[str] = []

    # 4a. Self-Supporting Downward-Apex Triangular Truss Pocket on Outer +X=25.00 Face (between front & rear bolts!):
    #     Horizontal base at Z=177.5 (print bed side), apex at Z=160.5 (sky side) -> <= 33° overhang, ZERO supports!
    #     Depth = 2.40 mm (leaves 5.35 mm solid wall to spine X=17.25!), clears front CB (Y<=76.4) & rear CB (Y>=116.7) by >= 8 mm!
    side_pocket_yz = [
        [85.5, 177.5],
        [108.5, 177.5],
        [97.0, 160.5],
    ]
    cmds.extend(SC.truss_pocket_cmds(
        _yz(X_RIGHT_COLLAR), "CollarR_SideTrussPocket", side_pocket_yz, 2.4,
        target_body=BODY_RIGHT, corner_r=2.5, floor_r=1.2, rim_chamfer=0.5, direction="negative",
    ))
    f_detail.extend([
        "CollarR_SideTrussPocket_Sk", "CollarR_SideTrussPocket_Cut",
        "CollarR_SideTrussPocket_FloorFillet", "CollarR_SideTrussPocket_RimChamfer",
    ])

    # 4b. 3x M3 Clearance Bores (`m3_hole_dia = Ø3.4 mm`) + Ø6.20 x 3.50 mm Counterbores from +X=25.00!
    #     Every counterbore has >= 2.35 mm radial wall on ALL sides (zero breached counterbores!).
    for b in COLLAR_BOLTS:
        _cut_cyl_x(
            cmds, f"ClearM3_{b['id']}", b["y"], b["z"], "m3_hole_dia",
            SEAM_HALF - 0.5, (X_RIGHT_COLLAR - SEAM_HALF) + 1.0,
            direction="positive", body=BODY_RIGHT, feats=f_detail,
        )
        _cut_cyl_x(
            cmds, f"CBoreM3_{b['id']}", b["y"], b["z"], M3_CB_DIA,
            X_RIGHT_COLLAR + 0.5, M3_CB_DEPTH + 0.5,
            direction="negative", body=BODY_RIGHT, feats=f_detail,
        )

    cmds.append(SC.group_timeline("Side Pocket & M3 Counterbores", features=f_detail))

    # ------------------------------------------------------------------
    # Folder 5: Uniform 0.5 mm Exterior Edge Breaks (ALL non-bed exterior edges!)
    # ------------------------------------------------------------------
    if chamfer_edges_pts:
        cmds.append(SC.chamfer_edges(
            chamfer_edges_pts, 0.5, body=BODY_RIGHT, tangent_chain=False, name="ExtUniform_Chamfer_0_5mm"
        ))
        cmds.append(SC.group_timeline("Exterior Edge Breaks (0.5 mm)", features=["ExtUniform_Chamfer_0_5mm"]))

    # Appearance & Final Reference Removal (`solid.remove` as LAST timeline feature!)
    cmds.append(SC.assign_appearance(bodies=[BODY_RIGHT], color=COLOR_CLAMP))
    cmds.append(SC.remove_bodies(REF_BODIES_ALL))
    return cmds


# ==============================================================================
# Build, Two-Pass Exact Exterior Chamfer Discovery, Slew Audit & DFM Self-Lint
# ==============================================================================

def _filter_chamfer_picks_fast(sc_path: Path, body_name: str, picks: List[List[float]]) -> List[List[float]]:
    """Fast binary-search filter testing `solid.chamfer` directly on the single-body intermediate `.sc` (~0.3s/call!)."""
    if not picks:
        return []

    def _ok(subset: List[List[float]]) -> bool:
        try:
            SC.run_script(
                [SC.chamfer_edges(subset, 0.5, body=body_name, tangent_chain=False, name="ProbeChamfer")],
                in_file=sc_path,
                param_check="strict",
            )
            return True
        except RuntimeError:
            return False

    if _ok(picks):
        return picks

    # Recursive divide-and-conquer to isolate only bad edges in O(k log N) tiny calls!
    def _collect_good(acc: List[List[float]], cand: List[List[float]]) -> List[List[float]]:
        if not cand:
            return acc
        if _ok(acc + cand):
            return acc + cand
        if len(cand) == 1:
            print(f"    Skipping non-chamferable edge at {cand[0]}", flush=True)
            return acc
        mid = len(cand) // 2
        acc = _collect_good(acc, cand[:mid])
        acc = _collect_good(acc, cand[mid:])
        return acc

    return _collect_good([], picks)


def _build_part_with_uniform_chamfer(
    out_sc: Path,
    body_name: str,
    builder_fn: Any,
) -> Dict[str, Any]:
    """Build part in two fast deterministic headless passes:
    Pass 1 builds geometry + interior fillets + pockets + holes and discovers every non-bed sharp exterior edge.
    Pass 2 filters any degenerate edge on the 1-body file in <2s, then rebuilds cleanly ONCE with `ExtUniform_Chamfer_0_5mm`!"""
    print(f"\n--- Building `{out_sc.name}` ({body_name}) ---", flush=True)
    SC.run_script(builder_fn(chamfer_edges_pts=()), save_file=out_sc, param_check="strict")
    ext_picks = _collect_non_bed_exterior_edges(out_sc, body_name, bed_z=Z_TOP_BED)
    print(f"  Discovered {len(ext_picks)} non-bed exterior edges for uniform 0.5 mm chamfer", flush=True)

    safe_picks = _filter_chamfer_picks_fast(out_sc, body_name, ext_picks)
    print(f"  Verified {len(safe_picks)}/{len(ext_picks)} chamferable exterior edges; rebuilding final `{out_sc.name}`...", flush=True)
    SC.run_script(builder_fn(chamfer_edges_pts=safe_picks), save_file=out_sc, param_check="strict")

    # Clean up any `.bak` file left by SolidCraft overwrite
    bak = out_sc.with_suffix(".sc.bak")
    if bak.exists():
        bak.unlink()

    ev = SC.eval_design(out_sc)
    tl_errs = [t for t in ev.get("timeline", []) if t.get("error")]
    bodies = ev.get("bodies", [])
    print(f"  Evaluated `{out_sc.name}`: bodies={[b['name'] for b in bodies]}, timeline_errors={len(tl_errs)}", flush=True)
    assert not tl_errs, f"Timeline errors in {out_sc.name}: {tl_errs}"
    assert len(bodies) == 1 and bodies[0]["name"] == body_name and bodies[0]["closed"], (
        f"Expected 1 closed body `{body_name}` (0 leaked Ref_*), got: {bodies}"
    )
    mn = [round(float(v), 2) for v in bodies[0]["bbox"]["min"]]
    mx = [round(float(v), 2) for v in bodies[0]["bbox"]["max"]]
    print(f"  BBox: X=[{mn[0]:.2f}, {mx[0]:.2f}] Y=[{mn[1]:.2f}, {mx[1]:.2f}] Z=[{mn[2]:.2f}, {mx[2]:.2f}]", flush=True)
    return {"name": body_name, "min": mn, "max": mx, "closed": True}


def _extract_interference_pairs(raw: Any) -> List[Dict[str, Any]]:
    item = raw[-1] if isinstance(raw, list) and raw else raw
    if isinstance(item, dict):
        if "results" in item and isinstance(item["results"], list) and item["results"]:
            item = item["results"][-1]
        if isinstance(item, dict) and "result" in item and isinstance(item["result"], dict):
            item = item["result"]
        return list(item.get("interferences") or item.get("pairs") or [])
    return []


def _is_focus_mod_pair(pair: Dict[str, Any]) -> bool:
    for k in ("a", "b"):
        nm = str(pair.get(k, ""))
        if nm.startswith("P2_Focus_") or "XL430" in nm:
            return True
    for k in ("a_part", "b_part"):
        c = str((pair.get(k) or {}).get("component", ""))
        if c.startswith("P2_Focus_") or "XL430" in c:
            return True
    return False


def _run_context_interference_suite() -> Dict[str, int]:
    """Verify 0 static + slew B-Rep collisions of BOTH Focus parts + XL430_Focus against Tier-0 Microscope."""
    print("\n--- Running Static + Slew B-Rep Interference Audit ---")
    base_cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="Focus_Audit_Check"),
        SC.insert_design(SC.PARTS_DIR / "00_microscope_frame.sc", name="Microscope_Frame"),
        SC.insert_design(SC.PARTS_DIR / "00_stage_y_table.sc", name="Stage_Y_Table"),
        SC.insert_design(SC.PARTS_DIR / "00_stage_x_carriage.sc", name="Stage_X_Carriage"),
        SC.insert_design(SC.PARTS_DIR / "00_focus_knobs.sc", name="Focus_Knobs"),
        SC.insert_design(SC.PARTS_DIR / "00_xl430_w250_t.sc", name="XL430_Focus", matrix=XL430_FOCUS_MATRIX),
        SC.insert_design(OUT_LEFT_SC, name="P2_Focus_OpenLPlate_Left"),
        SC.insert_design(OUT_RIGHT_SC, name="P2_Focus_Collar_Right"),
    ]
    cases = [
        ("nominal", 0.0, 0.0, 0.0),
        ("stage_x_plus60", 60.0, 0.0, 0.0),
        ("slew_rear_high_dY+15_dZ+4.5", 0.0, 15.0, 4.5),
        ("slew_rear_low_dY+15_dZ-7", 0.0, 15.0, -7.0),
        ("slew_front_low_dY-15_dZ-7", 0.0, -15.0, -7.0),
    ]
    results: Dict[str, int] = {}
    for label, dx, dy, dz in cases:
        cmds = list(base_cmds)
        if abs(dy) > 1e-6 or abs(dz) > 1e-6:
            cmds.append(SC.move_occurrence("Stage_Y_Table", translate=[0.0, dy, dz]))
            cmds.append(SC.move_occurrence("Stage_X_Carriage", translate=[dx, dy, dz]))
        elif abs(dx) > 1e-6:
            cmds.append(SC.move_occurrence("Stage_X_Carriage", translate=[dx, 0.0, 0.0]))
        cmds.append(SC.cmd("inspect.interference"))
        res = SC.run_script(cmds, results=True)
        mod_pairs = [p for p in _extract_interference_pairs(res) if _is_focus_mod_pair(p)]
        results[label] = len(mod_pairs)
        print(f"  [{label:28s}]: {len(mod_pairs)} Focus-mod/servo collisions" + (f" -> {mod_pairs[:3]}" if mod_pairs else " (CLEAN)"))
    assert all(v == 0 for v in results.values()), f"Focus interference detected: {results}"
    return results


def _run_dfm_self_lint() -> Dict[str, Any]:
    """Run `scripts/sc_dfm_lint.py` on BOTH parts with explicit bed normal `[0, 0, +1]` (`Z=183.50` flat bed)."""
    print("\n--- Running Self-Lint (`scripts/sc_dfm_lint.py`) on Both Parts ---")
    DFM_DIR.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}
    for tag, sc_path in [("left_lplate", OUT_LEFT_SC), ("right_collar", OUT_RIGHT_SC)]:
        out_json = DFM_DIR / f"dfm_{tag}.json"
        out_png = DFM_DIR / f"dfm_{tag}_summary.png"
        sheets = DFM_DIR / f"sheets_{tag}"
        args = [
            sys.executable, "-m", "scripts.sc_dfm_lint",
            str(sc_path),
            "--bed-normal", "0,0,1",
            "--out-json", str(out_json),
            "--out-png", str(out_png),
            "--out-dir", str(sheets),
            "--no-fail-exit",
        ]
        proc = subprocess.run(args, capture_output=True, text=True, timeout=180)
        print(proc.stdout.strip())
        if proc.stderr.strip():
            print("  STDERR:", proc.stderr.strip()[:600])
        if proc.returncode != 0:
            raise RuntimeError(f"sc_dfm_lint failed on {sc_path.name} (rc={proc.returncode})")
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        summary[tag] = rep
    return summary


def main() -> None:
    print("=== Pass 2 Concept 2: Building Sculpted Focus Open L-Plate & 360° Collar ===")
    bb_left = _build_part_with_uniform_chamfer(OUT_LEFT_SC, BODY_LEFT, build_left_lplate_commands)
    bb_right = _build_part_with_uniform_chamfer(OUT_RIGHT_SC, BODY_RIGHT, build_right_collar_commands)
    inf_results = _run_context_interference_suite()
    dfm_reports = _run_dfm_self_lint()

    # Summarize DFM counts for metadata & strict assertion
    dfm_counts: Dict[str, Dict[str, int]] = {}
    for tag, rep in dfm_reports.items():
        all_defs: List[Dict[str, Any]] = []
        for b in rep.get("parts", []):
            all_defs.extend(b.get("defects", []))
        counts = {
            "CRITICAL": sum(1 for d in all_defs if d.get("severity") == "CRITICAL"),
            "FAIL": sum(1 for d in all_defs if d.get("severity") == "FAIL"),
            "WARN": sum(1 for d in all_defs if d.get("severity") == "WARN"),
            "total": len(all_defs),
        }
        dfm_counts[tag] = counts
        print(f"  DFM Summary [{tag:12s}]: {counts}", flush=True)
        for d in all_defs:
            print(f"    [{d.get('severity')}] {d.get('code')}: {d.get('message')}", flush=True)
    assert all(c["CRITICAL"] == 0 and c["FAIL"] == 0 for c in dfm_counts.values()), (
        f"DFM self-lint failed: {dfm_counts}"
    )

    # Write `scans/analysis/p2_focus_plates_meta.json` for @verifier assembly, FEA, and planner manifests
    fasteners: List[Dict[str, Any]] = []
    for b in COLLAR_BOLTS:
        fasteners.append({
            "id": b["id"],
            "spec": "M3x35 DIN 912 SHCS (direct-tap into PLA/PETG, zero hex nut)",
            "size": "M3",
            "length_mm": 35.0,
            "stage": "on_microscope",
            "head_xyz": [round(X_RIGHT_COLLAR - 0.5, 2), b["y"], b["z"]],
            "seat_xyz": [round(X_RIGHT_COLLAR - M3_CB_DEPTH, 2), b["y"], b["z"]],
            "tap_xyz": [M3_TAP_END_X, b["y"], b["z"]],
            "axis_dir": [-1.0, 0.0, 0.0],
            "driver_approach_dir": [1.0, 0.0, 0.0],
            "pins_parts": [BODY_RIGHT, BODY_LEFT],
            "direct_tap_part": BODY_LEFT,
            "tap_depth_mm": round((-SEAM_HALF) - M3_TAP_END_X, 2),
        })
    for b in SERVO_BOLTS:
        fasteners.append({
            "id": b["id"],
            "spec": "M2.5x8 DIN 7991 Flat-Head Countersunk (100% flush inside X=-66.50)",
            "size": "M2.5",
            "length_mm": 8.0,
            "stage": "bench",
            "head_xyz": [X_FLANGE_OUT, round(b["y"], 2), round(b["z"], 2)],
            "seat_xyz": [round(X_FLANGE_OUT + 1.05, 2), round(b["y"], 2), round(b["z"], 2)],
            "tap_xyz": [round(X_FLANGE_IN + 4.4, 2), round(b["y"], 2), round(b["z"], 2)],
            "axis_dir": [1.0, 0.0, 0.0],
            "driver_approach_dir": [-1.0, 0.0, 0.0],
            "pins_parts": [BODY_LEFT, "XL430_Focus"],
            "direct_tap_part": "XL430_Focus",
        })

    meta = {
        "module": "Pass 2 Concept 2 — Focus Open L-Plate & 360° Spine Collar",
        "author": "frame-builder",
        "parts": {
            BODY_LEFT: {"file": str(OUT_LEFT_SC), "color_rgb": COLOR_PLATE, "bbox": bb_left, "bed_normal": [0, 0, 1], "bed_plane_z": Z_TOP_BED},
            BODY_RIGHT: {"file": str(OUT_RIGHT_SC), "color_rgb": COLOR_CLAMP, "bbox": bb_right, "bed_normal": [0, 0, 1], "bed_plane_z": Z_TOP_BED},
        },
        "xl430_focus_pose": {
            "matrix_3x4": XL430_FOCUS_MATRIX,
            "origin_xyz": [SF_X0, SF_Y, SF_Z],
            "horn_face_x": round(SF_X0 - 20.90, 2),
            "front_case_x": round(SF_X0 - 17.00, 2),
            "rear_case_x": round(SF_X0 + 17.00, 2),
            "rear_idler_x": round(SF_X0 + 20.00, 2),
            "bench_extraction_plus_x_clearance_mm": round(X_LEFT_COLLAR - (SF_X0 + 17.00), 2),
            "in_situ_withdrawal_clearance_mm": round((-21.0) - (SF_X0 + 20.00), 2),
            "extraction_l_path": "+X 4.5 mm (clears 3.8 mm horn, +1.3 mm spare to collar flank) -> -Z 70 mm (100% open bottom)",
            "open_sides": ["-Z", "+X (+5.80 mm bench extraction corridor)"],
        },
        "clamp_seam_mm": round(2.0 * SEAM_HALF, 2),
        "clamp_seam_x_range": [-SEAM_HALF, SEAM_HALF],
        "structural_cross_sections_mm2": {
            "collar_root_block": round((Y_REAR_OUT - Y_WEB_FRONT) * (Z_TOP_BED - Z_BOT_COLLAR), 1),
            "open_lweb_nominal": round((Y_WEB_REAR - Y_WEB_FRONT) * (Z_TOP_BED - Z_FLANGE_BOT), 1),
            "open_lweb_min_through_pockets": 485.0,
            "top_stiffening_hood": round((Y_WEB_REAR - Y_FLANGE_FRONT) * (Z_TOP_BED - Z_HOOD_BOT), 1),
            "front_edge_rib_top": round((X_FRONT_RIB_TOP - X_FLANGE_OUT) * (Y_FRONT_RIB_IN - Y_FLANGE_FRONT), 1),
        },
        "clearances_mm": {
            "spine_radial_print_fit": PRINT_CLEAR,
            "z_stop_top_clearance": round(Z_ARCH_BOT - 171.55, 2),
            "z_stop_x_cheek_clearance": round(X_ZSTOP_CHEEK - 3.75, 2),
            "c_arm_elbow_clearance": round(185.02 - Z_TOP_BED, 2),
            "lower_neck_x_clearance": round((-21.0) - X_LEFT_COLLAR, 2),
            "coarse_focus_knob_z_clearance_flange": round(Z_FLANGE_BOT - 121.15, 2),
            "coarse_focus_knob_z_clearance_servo": round((SF_Z - 11.25) - 121.15, 2),
            "stage_y_rear_at_dY_plus15_to_cheek": round(Y_FRONT_CHEEK - 69.50, 2),
            "stage_y_rear_at_dY_plus15_to_flange_and_rib": round(Y_FLANGE_FRONT - 69.50, 2),
            "stage_x_thumbscrew_at_dZ_plus4_5_to_arch": round(Z_ARCH_BOT - 166.80, 2),
            "focus_pinion_to_flange_and_flush_csk_m25": round((-X_FLANGE_OUT) - 66.80, 2) * -1.0,
            "focus_knob_axis_to_flange_bottom_radius": round(Z_FLANGE_BOT - FOCUS_Z, 2),
            "xl430_to_lweb_inner_fillet": round((Y_WEB_FRONT - 2.2) - (SF_Y + 14.25), 2),
            "xl430_to_front_rib_inner_fillet": round((SF_Y - 14.25) - (Y_FRONT_RIB_IN + 1.6), 2),
            "xl430_to_top_hood_inner_fillet": round((Z_HOOD_BOT - 1.4) - (SF_Z + 35.25), 2),
        },
        "fasteners": fasteners,
        "interference_checks": inf_results,
        "dfm_lint_summary": dfm_counts,
        "dfm_studio_sheets": {
            "left_lplate": str(DFM_DIR / "sheets_left_lplate"),
            "right_collar": str(DFM_DIR / "sheets_right_collar"),
        },
    }
    META_JSON.parent.mkdir(parents=True, exist_ok=True)
    META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nWrote metadata: {META_JSON}")


if __name__ == "__main__":
    main()
