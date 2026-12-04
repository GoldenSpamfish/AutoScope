"""Phase 1: Build 100% Native Editable SolidCraft Base Microscope Frame (`cad/parts/00_microscope_frame.sc`).

Zero STEP imports — 100% native SolidCraft sketches, extrudes, revolves, fillets, and chamfers
in World Coordinates (Z=0 tabletop, X=0 symmetry, Y=0 optical axis, -Y front, +Y rear),
preserving ALL user live edits:
  - Lower neck housing: 42 x 51 mm (X=[-21.0, +21.0], Y=[62.0, 113.0], Z=[52.5, 155.0])
  - Narrow upper spine: 34 x 38.5 mm (X=[-17.0, +17.0], Y=[77.35, 115.85], Z=[52.5, 197.0])
  - Focus shaft through-bore: Ø14.5 mm centered at (Y=90.5, Z=98.0)
  - 5-rib illuminator bellows: flat Z=97.50 mm top rim (7.50 mm optical gap to Stage condenser Z=105)
  - Full optical envelope: X=[-67.0, 67.0], Y=[-131.55, 122.50], Z=[0.00, 389.00]

Outputs 2 clean closed solid bodies (matching `solidcraft-bottom-up/SKILL.md` Tier-0 conventions):
  1. `Microscope_Frame`           (Enamel White: cast base, 2-tier neck & C-arm, spherical dome,
                                   rounded trinocular head, conical camera neck)
  2. `Microscope_ZCarrier_Optics` (Matte Black w/ realistic accent faces: sub-base & 4 feet,
                                   controls [switch, red dimmer, DC jack, Z-stop], 5-rib bellows &
                                   frosted lens, Z-carrier & condenser knob & chrome tension screw,
                                   swivel collar, 22.5-deg turret & silver disk, 4 splayed
                                   multi-color objectives, 4-stage camera tube, 30.5-deg binocular
                                   prism pods, IPD dial, & flared hollow eyepieces)

Organized into 6 clean collapsible timeline folders:
  1. Base & Feet
  2. Controls & Bellows
  3. Two-Tier Neck & C-Arm
  4. Z-Carrier & Optics
  5. Nosepiece Dome & Turret
  6. Trinocular & Binocular Head
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import scripts.sc_helpers as SC

OUT_SC = SC.CAD_DIR / "parts" / "00_microscope_frame.sc"
META_OUT = SC.REPO_ROOT / "scans" / "analysis" / "sc_native_frame_meta.json"
RENDER_OUT = Path(r"C:\Users\Fish\.gemini\antigravity\brain\7367a685-5476-4dcc-97d4-f5c587914017\scratch\native_frame_iso.png")

COLOR_GLASS_FROSTED = [182, 196, 206]
COLOR_OBJ_BLUE = [35, 115, 205]
COLOR_OBJ_RED = [200, 45, 40]
COLOR_OBJ_YELLOW = [225, 180, 30]


# ------------------------------------------------------------------------------
# Geometry & Plane Helpers
# ------------------------------------------------------------------------------

def _plane_xy(z: float) -> Dict[str, Any]:
    return {"origin": [0.0, 0.0, round(z, 6)], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 1.0, 0.0]}


def _plane_xz(y: float) -> Dict[str, Any]:
    """Sketch (x,y)=(+X,+Z), normal=-Y (direction='negative' extrudes +Y)."""
    return {"origin": [0.0, round(y, 6), 0.0], "x_dir": [1.0, 0.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _plane_yz(x: float) -> Dict[str, Any]:
    """Sketch (x,y)=(+Y,+Z), normal=+X (direction='negative' extrudes -X)."""
    return {"origin": [round(x, 6), 0.0, 0.0], "x_dir": [0.0, 1.0, 0.0], "y_dir": [0.0, 0.0, 1.0]}


def _pts2d(pts: Sequence[Tuple[float, float]]) -> List[List[float]]:
    return [[round(p[0], 4), round(p[1], 4)] for p in pts]


def _revolve_plane(
    origin_3d: Sequence[float],
    axis_3d: Sequence[float],
    rad_3d: Sequence[float],
) -> Dict[str, Any]:
    """Build an exact local sketch plane where sketch x = s (along axis) and sketch y = r (radial >= 0).

    Keeping r=0 directly on the sketch x-axis guarantees zero floating-point drift against
    tilted revolve axes so SMLib always produces a watertight closed solid.
    """
    ax = _norm3(axis_3d)
    rd = _norm3(rad_3d)
    return {
        "origin": [round(origin_3d[0], 6), round(origin_3d[1], 6), round(origin_3d[2], 6)],
        "x_dir": [round(v, 8) for v in ax],
        "y_dir": [round(v, 8) for v in rd],
    }


def _slotted_knob_poly(r_outer: float, r_slot: float, num_ribs: int, cu: float, cv: float) -> List[List[float]]:
    pts: List[List[float]] = []
    step = 2.0 * math.pi / num_ribs
    rib_half = step * 0.28
    trans = step * 0.08
    for k in range(num_ribs):
        c = k * step
        for ang, r in [
            (c - rib_half - trans, r_slot),
            (c - rib_half, r_outer),
            (c + rib_half, r_outer),
            (c + rib_half + trans, r_slot),
        ]:
            pts.append([round(cu + r * math.cos(ang), 4), round(cv + r * math.sin(ang), 4)])
    return pts


def _norm3(v: Sequence[float]) -> List[float]:
    ln = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return [v[0] / ln, v[1] / ln, v[2] / ln]


def _cross3(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _build_objective_cmds(
    prefix: str,
    origin_3d: Sequence[float],
    axis_3d: Sequence[float],
    *,
    length_mm: float,
    collar_end_mm: float,
    band_end_mm: float,
    barrel_end_mm: float,
    r_collar: float,
    r_barrel: float,
    r_tip: float,
    target_body: str,
    accent_faces: List[Tuple[List[float], List[int]]],
    band_color: List[int],
) -> Tuple[List[SC.Cmd], List[str]]:
    """Build 1 complete 3D-oriented objective lens (collar + band + barrel + tapered nose cone) via native Revolve."""
    ax = _norm3(axis_3d)
    # Build orthonormal radial vector perpendicular to ax
    ref = [0.0, 1.0, 0.0] if abs(ax[1]) < 0.9 else [1.0, 0.0, 0.0]
    rad = _norm3(_cross3(ax, ref))
    # Sketch plane: x_dir = ax (s coordinate), y_dir = rad (r coordinate)
    plane = {"origin": [round(origin_3d[0], 4), round(origin_3d[1], 4), round(origin_3d[2], 4)], "x_dir": ax, "y_dir": rad}

    s0 = -4.0  # embedded 4 mm cleanly inside silver turret disk
    s_c = collar_end_mm
    s_b = band_end_mm
    s_bar = barrel_end_mm
    s_L = length_mm

    # Single stepped profile with crisp collar rim, color band groove, black barrel & tapered nose cone
    sr_pts = [
        (s0, 0.0),
        (s0, r_collar - 1.0),
        (0.0, r_collar - 1.0),
        (0.0, r_collar),
        (s_c - 0.3, r_collar),
        (s_c, r_collar - 0.3),
        (s_c, r_barrel + 0.15),
        (s_b, r_barrel + 0.15),
        (s_b, r_barrel),
        (s_bar, r_barrel),
        (s_bar + 0.6, r_barrel - 0.7),
        (s_L - 1.2, r_tip),
        (s_L, r_tip - 0.9),
        (s_L, 2.2),
        (s_L - 1.0, 2.2),
        (s_L - 1.0, 0.0),
    ]
    sk_nm = f"{prefix}_Sk"
    rev_nm = f"{prefix}_Rev"
    cmds = [
        SC.cmd("sketch.create", plane=plane, name=sk_nm),
        SC.cmd("sketch.line", points=_pts2d(sr_pts), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.revolve",
            axis={"origin": plane["origin"], "dir": ax},
            angle="360 deg",
            operation="new",
            name=rev_nm,
            body_name=f"{prefix}_Body",
        ),
    ]
    # Record face probe points for accent coloring after combine (collar silver, color band, nose silver)
    def _wpt(s: float, r: float) -> List[float]:
        return [round(origin_3d[k] + s * ax[k] + r * rad[k], 3) for k in range(3)]

    accent_faces.append((_wpt(0.5 * s_c, r_collar), SC.COLOR_CHROME_SILVER))
    accent_faces.append((_wpt(0.5 * (s_c + s_b), r_barrel + 0.15), band_color))
    accent_faces.append((_wpt(0.5 * (s_bar + 0.6 + s_L - 1.2), 0.5 * (r_barrel - 0.7 + r_tip)), SC.COLOR_CHROME_SILVER))
    return cmds, [sk_nm, rev_nm]


# ------------------------------------------------------------------------------
# Main Native Frame Builder
# ------------------------------------------------------------------------------

def build_native_frame_commands() -> List[SC.Cmd]:
    """Return the complete 100% native SolidCraft command sequence for `00_microscope_frame.sc`."""
    cmds: List[SC.Cmd] = [SC.cmd("file.new", name="00_Microscope_Frame")]

    white_main = "Microscope_Frame"
    black_main = "Microscope_ZCarrier_Optics"
    black_parts_to_combine: List[str] = []
    white_parts_to_combine: List[str] = []
    accent_faces: List[Tuple[List[float], List[int]]] = []

    f_base: List[str] = []
    f_ctrl: List[str] = []
    f_neck: List[str] = []
    f_zcar: List[str] = []
    f_dome: List[str] = []
    f_head: List[str] = []

    def _add(cmd_list: List[SC.Cmd], folder: List[str], feat_names: Sequence[str]) -> None:
        cmds.extend(cmd_list)
        folder.extend(feat_names)

    # ==========================================================================
    # FOLDER 1: BASE & FEET (White Crowned Octagonal Base + Black Sub-Base + 4 Feet)
    # ==========================================================================
    # 1a. White Octagonal Cast Base (134 x 173.5 mm, Z=[18.0, 52.5], 2 deg inward wall draft!)
    white_oct = [
        (-67.0, -46.0), (-27.5, -53.5), (27.5, -53.5), (67.0, -46.0),
        (67.0, 114.0), (27.5, 120.0), (-27.5, 120.0), (-67.0, 114.0),
    ]
    _add([
        SC.cmd("sketch.create", plane=_plane_xy(18.0), name="Base_WhiteOct_Sk"),
        SC.cmd("sketch.line", points=_pts2d(white_oct), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="34.5 mm",
            taper="-2 deg",
            operation="new",
            name="Base_WhiteOct_Ext",
            body_name=white_main,
        ),
    ], f_base, ["Base_WhiteOct_Sk", "Base_WhiteOct_Ext"])

    # 1b. Crowned 8.13-deg Outboard Wing Slope Cuts (leaves 55 mm central plateau at Z=52.5, outer walls Z=47.0!)
    wing_slope = (52.5 - 47.0) / (66.0 - 27.5)
    z_at_76 = 52.5 - (76.0 - 27.5) * wing_slope
    _add([
        SC.cmd("sketch.create", plane=_plane_xz(0.0), name="Base_WingCuts_Sk"),
        SC.cmd("sketch.line", points=_pts2d([(-27.5, 52.5), (-76.0, z_at_76), (-76.0, 62.0), (-27.5, 62.0)]), closed=True),
        SC.cmd("sketch.line", points=_pts2d([(27.5, 52.5), (76.0, z_at_76), (76.0, 62.0), (27.5, 62.0)]), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="260 mm",
            direction="symmetric",
            operation="cut",
            targets=[white_main],
            name="Base_WingCuts_Cut",
        ),
        # R2.0 outer perimeter fillets on crowned white base
        SC.cmd(
            "solid.fillet",
            body=white_main,
            edges=[
                [0.0, -52.3, 52.5],     # Front plateau top edge
                [0.0, 118.8, 52.5],     # Rear plateau top edge
                [-65.8, 34.0, 47.0],    # Left wing outer top edge
                [65.8, 34.0, 47.0],     # Right wing outer top edge
                [-66.4, -45.4, 33.0],   # Front-left vertical bevel edge
                [66.4, -45.4, 33.0],    # Front-right vertical bevel edge
                [-66.4, 113.4, 33.0],   # Rear-left vertical bevel edge
                [66.4, 113.4, 33.0],    # Rear-right vertical bevel edge
            ],
            radius="2 mm",
            tangent_chain=True,
            fit="reduce",
            name="Base_WhiteFillets_R2",
        ),
    ], f_base, ["Base_WingCuts_Sk", "Base_WingCuts_Cut", "Base_WhiteFillets_R2"])

    # 1c. Black Octagonal Beveled Sub-Base (Z=[9.0, 17.95], inward bottom bevel via -21.25 deg draft down!)
    sub_oct = [
        (-66.0, -45.0), (-27.0, -52.5), (27.0, -52.5), (66.0, -45.0),
        (66.0, 113.0), (27.0, 119.0), (-27.0, 119.0), (-66.0, 113.0),
    ]
    _add([
        SC.cmd("sketch.create", plane=_plane_xy(17.95), name="Base_SubPlate_Sk"),
        SC.cmd("sketch.line", points=_pts2d(sub_oct), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="8.95 mm",
            direction="negative",
            taper="-21.25 deg",
            operation="new",
            name="Base_SubPlate_Ext",
            body_name=black_main,
        ),
    ], f_base, ["Base_SubPlate_Sk", "Base_SubPlate_Ext"])

    # 1d. 4 Tapered Cylindrical Rubber Feet (Z=[0.0, 9.0], Ø18 at Z=9 -> Ø15 at Z=0 -> -9.46 deg taper down!)
    _add([
        SC.cmd("sketch.create", plane=_plane_xy(9.0), name="Base_RubberFeet_Sk"),
        SC.cmd("sketch.circle.center", center=[-51.0, -30.0], diameter="18 mm"),
        SC.cmd("sketch.circle.center", center=[ 51.0, -30.0], diameter="18 mm"),
        SC.cmd("sketch.circle.center", center=[-51.0,  96.0], diameter="18 mm"),
        SC.cmd("sketch.circle.center", center=[ 51.0,  96.0], diameter="18 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="9 mm",
            direction="negative",
            taper="-9.46 deg",
            operation="join",
            targets=[black_main],
            name="Base_RubberFeet_Ext",
        ),
    ], f_base, ["Base_RubberFeet_Sk", "Base_RubberFeet_Ext"])

    # ==========================================================================
    # FOLDER 2: CONTROLS & BELLOWS (5-Rib Bellows, Frosted Lens, Switch, Red Dimmer, DC Jack, Z-Stop)
    # ==========================================================================
    # 2a. 5-Rib Illuminator Bellows (Z=[52.55, 97.5], Ø55 crest / Ø45 valley, exact flat Z=97.50 top rim!)
    bellows_pts: List[Tuple[float, float]] = [(0.0, 52.55), (25.0, 52.55), (22.5, 53.5)]
    for i in range(5):
        z0 = 52.5 + i * 9.0
        if i < 4:
            bellows_pts.extend([
                (22.5, z0 + 2.0), (27.5, z0 + 3.8), (27.5, z0 + 6.4), (22.5, z0 + 8.2), (22.5, z0 + 9.0),
            ])
        else:
            bellows_pts.extend([
                (22.5, z0 + 2.0), (27.5, z0 + 3.8), (27.5, 97.5), (19.0, 97.5), (19.0, 92.0), (0.0, 92.0),
            ])
    _add([
        SC.cmd("sketch.create", plane=_plane_yz(0.0), name="Ctrl_Bellows_Sk"),
        SC.cmd("sketch.line", points=_pts2d(bellows_pts), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.revolve",
            axis={"origin": [0.0, 0.0, 52.55], "dir": [0.0, 0.0, 1.0]},
            angle="360 deg",
            operation="new",
            name="Ctrl_Bellows_Rev",
            body_name="Tmp_Bellows",
        ),
    ], f_ctrl, ["Ctrl_Bellows_Sk", "Ctrl_Bellows_Rev"])
    black_parts_to_combine.append("Tmp_Bellows")

    # 2b. Frosted Collector Lens (Ø37.6 recessed in bellows top, gently domed to Z=96.5; starts Z=91.5 to avoid coplanar union!)
    _add([
        SC.cmd("sketch.create", plane=_plane_yz(0.0), name="Ctrl_Lens_Sk"),
        SC.cmd("sketch.line", points=[[0.0, 91.5], [18.8, 91.5], [18.8, 94.5]]),
        SC.cmd("sketch.arc.three_point", start=[18.8, 94.5], end=[0.0, 96.5], through=[9.4, 96.0]),
        SC.cmd("sketch.line", points=[[0.0, 96.5], [0.0, 91.5]]),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.revolve",
            axis={"origin": [0.0, 0.0, 91.5], "dir": [0.0, 0.0, 1.0]},
            angle="360 deg",
            operation="new",
            name="Ctrl_Lens_Rev",
            body_name="Tmp_Lens",
        ),
    ], f_ctrl, ["Ctrl_Lens_Sk", "Ctrl_Lens_Rev"])
    black_parts_to_combine.append("Tmp_Lens")
    accent_faces.append(([0.0, 5.0, 96.36], COLOR_GLASS_FROSTED))

    # 2c. Power Rocker Switch on +8.13-deg Right Wing at (46.5, 76.0, 49.786), flush outside white wing (+0.05 mm)
    w_ang = math.atan(wing_slope)
    wt_x, wt_z = math.cos(w_ang), -math.sin(w_ang)
    wn_x, wn_z = math.sin(w_ang), math.cos(w_ang)
    sw_cx = 46.5
    sw_cz = 52.5 - (sw_cx - 27.5) * wing_slope
    sw_bez = [
        (sw_cx - 7.5 * wt_x + 0.05 * wn_x, sw_cz - 7.5 * wt_z + 0.05 * wn_z),
        (sw_cx + 7.5 * wt_x + 0.05 * wn_x, sw_cz + 7.5 * wt_z + 0.05 * wn_z),
        (sw_cx + 7.5 * wt_x + 2.2 * wn_x,  sw_cz + 7.5 * wt_z + 2.2 * wn_z),
        (sw_cx - 7.5 * wt_x + 2.2 * wn_x,  sw_cz - 7.5 * wt_z + 2.2 * wn_z),
    ]
    sw_tog = [
        (sw_cx - 5.2 * wt_x + 1.2 * wn_x, sw_cz - 5.2 * wt_z + 1.2 * wn_z),
        (sw_cx + 5.2 * wt_x + 1.2 * wn_x, sw_cz + 5.2 * wt_z + 1.2 * wn_z),
        (sw_cx + 5.2 * wt_x + 6.5 * wn_x, sw_cz + 5.2 * wt_z + 6.5 * wn_z),
        (sw_cx - 5.2 * wt_x + 6.5 * wn_x, sw_cz - 5.2 * wt_z + 6.5 * wn_z),
    ]
    _add([
        SC.cmd("sketch.create", plane=_plane_xz(65.5), name="Ctrl_PowerSwitch_Sk"),
        SC.cmd("sketch.line", points=_pts2d(sw_bez), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="21 mm", direction="negative", operation="new", name="Ctrl_PowerSwitch_Ext", body_name="Tmp_Switch"),
        SC.cmd("sketch.create", plane=_plane_xz(68.0), name="Ctrl_PowerToggle_Sk"),
        SC.cmd("sketch.line", points=_pts2d(sw_tog), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="16 mm", direction="negative", operation="join", targets=["Tmp_Switch"], name="Ctrl_PowerToggle_Ext"),
        SC.cmd("sketch.create", plane=_plane_yz(32.0), name="Ctrl_PowerCut_Sk"),
        SC.cmd("sketch.line", points=_pts2d([(67.0, 55.6), (85.0, 52.0), (85.0, 62.0), (67.0, 62.0)]), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="30 mm", direction="positive", operation="cut", targets=["Tmp_Switch"], name="Ctrl_PowerCut_Cut"),
    ], f_ctrl, ["Ctrl_PowerSwitch_Sk", "Ctrl_PowerSwitch_Ext", "Ctrl_PowerToggle_Sk", "Ctrl_PowerToggle_Ext", "Ctrl_PowerCut_Sk", "Ctrl_PowerCut_Cut"])
    black_parts_to_combine.append("Tmp_Switch")

    # 2d. Red-Capped Rotary Dimmer on -8.13-deg Left Wing at (-47.5, 56.0, 49.643) via exact local revolve plane!
    dm_cx = -47.5
    dm_cz = 52.5 - (47.5 - 27.5) * wing_slope
    dmn_x, dmn_z = -math.sin(w_ang), math.cos(w_ang)
    dmr_x, dmr_z = math.cos(w_ang), math.sin(w_ang)
    dm_plane = _revolve_plane([dm_cx, 56.0, dm_cz], [dmn_x, 0.0, dmn_z], [dmr_x, 0.0, dmr_z])
    dim_sr = [(0.05, 0.0), (0.05, 7.25), (12.8, 5.85), (13.5, 5.25), (15.4, 5.25), (16.0, 4.5), (16.0, 0.0)]
    _add([
        SC.cmd("sketch.create", plane=dm_plane, name="Ctrl_Dimmer_Sk"),
        SC.cmd("sketch.line", points=_pts2d(dim_sr), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.revolve",
            axis={"origin": dm_plane["origin"], "dir": dm_plane["x_dir"]},
            angle="360 deg",
            operation="new",
            name="Ctrl_Dimmer_Rev",
            body_name="Tmp_Dimmer",
        ),
    ], f_ctrl, ["Ctrl_Dimmer_Sk", "Ctrl_Dimmer_Rev"])
    black_parts_to_combine.append("Tmp_Dimmer")
    accent_faces.append(([round(dm_cx + 16.0 * dmn_x, 3), 56.0, round(dm_cz + 16.0 * dmn_z, 3)], SC.COLOR_RED_CAP))
    accent_faces.append(([round(dm_cx + 14.5 * dmn_x + 5.25 * dmr_x, 3), 56.0, round(dm_cz + 14.5 * dmn_z + 5.25 * dmr_z, 3)], SC.COLOR_RED_CAP))

    # 2e. Rear DC Power Jack (0, 119.85, 33.0 — clear of -2-deg drafted rear base wall!) + Vertical Z-Stop Thumbscrew (0, 70.0, 155.05..171.5)
    dc_plane = _revolve_plane([0.0, 119.85, 33.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    dc_sr = [(0.0, 0.0), (0.0, 8.75), (2.1, 8.75), (2.7, 8.15), (2.7, 3.25), (0.6, 3.25), (0.6, 1.0), (2.1, 1.0), (2.1, 0.0)]
    zs_plane = _revolve_plane([0.0, 70.0, 155.05], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0])
    zs_sr = [(0.0, 0.0), (0.0, 2.0), (4.0, 2.0), (4.4, 3.75), (16.0, 3.75), (16.5, 3.25), (16.5, 0.0)]
    _add([
        SC.cmd("sketch.create", plane=dc_plane, name="Ctrl_DCJack_Sk"),
        SC.cmd("sketch.line", points=_pts2d(dc_sr), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.revolve", axis={"origin": dc_plane["origin"], "dir": dc_plane["x_dir"]}, angle="360 deg", operation="new", name="Ctrl_DCJack_Rev", body_name="Tmp_DCJack"),
        SC.cmd("sketch.create", plane=zs_plane, name="Ctrl_ZStop_Sk"),
        SC.cmd("sketch.line", points=_pts2d(zs_sr), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.revolve", axis={"origin": zs_plane["origin"], "dir": zs_plane["x_dir"]}, angle="360 deg", operation="new", name="Ctrl_ZStop_Rev", body_name="Tmp_ZStop"),
    ], f_ctrl, ["Ctrl_DCJack_Sk", "Ctrl_DCJack_Rev", "Ctrl_ZStop_Sk", "Ctrl_ZStop_Rev"])
    black_parts_to_combine.extend(["Tmp_DCJack", "Tmp_ZStop"])

    # ==========================================================================
    # FOLDER 3: TWO-TIER NECK & C-ARM (User's Live 42x51 mm Lower Neck + 34x38.5 mm Upper Spine!)
    # ==========================================================================
    # 3a. Narrow Full-Height Rear Vertical Spine + Tapered Slanted C-Arm (X=[-17.0, +17.0] = 34 mm!)
    top_slope = (239.0 - 197.0) / (115.85 - 28.5)
    bot_slope = (226.5 - 186.5) / (77.35 - 25.5)
    z_carm_top_18 = 239.0 + (28.5 - 18.0) * top_slope
    z_carm_bot_18 = 226.5 + (25.5 - 18.0) * bot_slope
    spine_pts = [
        (77.35, 50.5),
        (115.85, 50.5),
        (115.85, 197.0),
        (18.0, round(z_carm_top_18, 3)),
        (18.0, round(z_carm_bot_18, 3)),
        (77.35, 186.5),
    ]
    _add([
        SC.cmd("sketch.create", plane=_plane_yz(0.0), name="Neck_SpineCArm_Sk"),
        SC.cmd("sketch.line", points=_pts2d(spine_pts), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="34 mm",  # Preserves user's live edited 34.0 mm spine (X=[-17.0, +17.0])!
            direction="symmetric",
            operation="join",
            targets=[white_main],
            name="Neck_SpineCArm_Ext",
        ),
    ], f_neck, ["Neck_SpineCArm_Sk", "Neck_SpineCArm_Ext"])

    # 3b. User's Live Edited 42 x 51 mm Wider Lower Neck Housing (X=[-21.0, +21.0], Y=[62.0, 113.0], Z=[52.5, 155.0])
    _add([
        SC.cmd("sketch.create", plane=_plane_xy(52.5), name="Neck_Lower42x51_Sk"),
        SC.cmd("sketch.line", points=_pts2d([(-21.0, 62.0), (21.0, 62.0), (21.0, 113.0), (-21.0, 113.0)]), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="102.5 mm",  # Z = [52.5, 155.0]
            operation="join",
            targets=[white_main],
            name="Neck_Lower42x51_Ext",
        ),
        # Coaxial Focus Shaft Through-Bore (Ø14.5 mm centered at Y=90.5, Z=98.0)
        SC.cmd("sketch.create", plane=_plane_yz(0.0), name="Neck_FocusBore_Sk"),
        SC.cmd("sketch.circle.center", center=[90.5, 98.0], diameter="14.5 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="60 mm",
            direction="symmetric",
            operation="cut",
            targets=[white_main],
            name="Neck_FocusBore_Cut",
        ),
        # R3.0 C-Arm elbow fillets + R2.0 outer neck & spine vertical/shoulder fillets
        SC.cmd(
            "solid.fillet",
            body=white_main,
            edges=[
                [0.0, 115.85, 197.0],  # Upper rear C-arm elbow
                [0.0, 77.35, 186.5],   # Inner front C-arm elbow
            ],
            radius="3 mm",
            tangent_chain=False,
            fit="reduce",
            name="Neck_CArmElbows_R3",
        ),
        SC.cmd(
            "solid.fillet",
            body=white_main,
            edges=[
                [-21.0, 62.0, 102.0],   # Lower neck front-left vertical
                [ 21.0, 62.0, 102.0],   # Lower neck front-right vertical
                [-21.0, 113.0, 102.0],  # Lower neck rear-left vertical
                [ 21.0, 113.0, 102.0],  # Lower neck rear-right vertical
                [-21.0, 88.0, 155.0],   # Lower neck left shoulder outer edge
                [ 21.0, 88.0, 155.0],   # Lower neck right shoulder outer edge
                [  0.0, 62.0, 155.0],   # Lower neck front shoulder outer edge
                [-17.0, 115.85, 130.0], # Rear spine left vertical edge
                [ 17.0, 115.85, 130.0], # Rear spine right vertical edge
                [-17.0, 77.35, 170.0],  # Upper spine front-left vertical edge
                [ 17.0, 77.35, 170.0],  # Upper spine front-right vertical edge
            ],
            radius="2 mm",
            tangent_chain=False,
            fit="reduce",
            name="Neck_OuterEdges_R2",
        ),
    ], f_neck, ["Neck_Lower42x51_Sk", "Neck_Lower42x51_Ext", "Neck_FocusBore_Sk", "Neck_FocusBore_Cut", "Neck_CArmElbows_R3", "Neck_OuterEdges_R2"])

    # ==========================================================================
    # FOLDER 4: Z-CARRIER & OPTICS (Black Dovetail Column + Stage Arm + Condenser Knob + Chrome Screw)
    # ==========================================================================
    # Note: Rear face sits cleanly at Y=61.95 (zero interference with White Neck Y=62.0!),
    #       Stage arm top at Z=132.5 (0.50 mm below Stage_Y_Table bottom Z=133.0 -> zero interference!)
    _add([
        SC.cmd("sketch.create", plane=_plane_xz(61.95), name="ZCar_Column_Sk"),
        SC.cmd("sketch.line", points=_pts2d([(-24.0, 64.0), (24.0, 64.0), (24.0, 132.5), (-24.0, 132.5)]), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="25.95 mm", direction="positive", operation="new", name="ZCar_Column_Ext", body_name="Tmp_ZCar"),
        # Rear upper slide rail (Y=[55.0, 61.95], Z=[131.5, 148.0]) behind stage
        SC.cmd("sketch.create", plane=_plane_xz(61.95), name="ZCar_RearRail_Sk"),
        SC.cmd("sketch.line", points=_pts2d([(-24.0, 131.5), (24.0, 131.5), (24.0, 148.0), (-24.0, 148.0)]), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="6.95 mm", direction="positive", operation="join", targets=["Tmp_ZCar"], name="ZCar_RearRail_Ext"),
        # Stage support arm (Y=[18, 38], Z=[118, 132.5], X=[-20, +20])
        SC.cmd("sketch.create", plane=_plane_yz(0.0), name="ZCar_StageArm_Sk"),
        SC.cmd("sketch.line", points=_pts2d([(38.0, 118.0), (26.0, 118.0), (26.0, 125.0), (18.0, 125.0), (18.0, 132.5), (38.0, 132.5)]), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="40 mm", direction="symmetric", operation="join", targets=["Tmp_ZCar"], name="ZCar_StageArm_Ext"),
        # Left condenser focus bracket (X=[-24, -18], Y=[19, 38], Z=[92, 118])
        SC.cmd("sketch.create", plane=_plane_yz(-18.0), name="ZCar_CondBrk_Sk"),
        SC.cmd("sketch.line", points=_pts2d([(19.0, 92.0), (38.0, 92.0), (38.0, 118.0), (19.0, 118.0)]), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="6 mm", direction="negative", operation="join", targets=["Tmp_ZCar"], name="ZCar_CondBrk_Ext"),
        # Left tapered 12-rib condenser focus knob (X=[-44.0, -23.5], centered (Y=24.0, Z=100.0))
        SC.cmd("sketch.create", plane=_plane_yz(-23.5), name="ZCar_CondKnob_Sk"),
        SC.cmd("sketch.line", points=_slotted_knob_poly(8.6, 7.9, 12, 24.0, 100.0), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="20.5 mm", direction="negative", taper="-2.5 deg", operation="join", targets=["Tmp_ZCar"], name="ZCar_CondKnob_Ext"),
        # Right slotted chrome tension screw (X=[23.5, 27.0], centered (Y=44.0, Z=98.0), Ø8.5 mm)
        SC.cmd("sketch.create", plane=_plane_yz(23.5), name="ZCar_TensionScrew_Sk"),
        SC.cmd("sketch.circle.center", center=[44.0, 98.0], diameter="8.5 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="3.5 mm", direction="positive", operation="join", targets=["Tmp_ZCar"], name="ZCar_TensionScrew_Ext"),
        SC.cmd("sketch.create", plane=_plane_yz(25.8), name="ZCar_ScrewSlot_Sk"),
        SC.cmd("sketch.line", points=_pts2d([(40.0, 97.4), (48.0, 97.4), (48.0, 98.6), (40.0, 98.6)]), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="2 mm", direction="positive", operation="cut", targets=["Tmp_ZCar"], name="ZCar_ScrewSlot_Cut"),
    ], f_zcar, [
        "ZCar_Column_Sk", "ZCar_Column_Ext", "ZCar_RearRail_Sk", "ZCar_RearRail_Ext",
        "ZCar_StageArm_Sk", "ZCar_StageArm_Ext", "ZCar_CondBrk_Sk", "ZCar_CondBrk_Ext",
        "ZCar_CondKnob_Sk", "ZCar_CondKnob_Ext", "ZCar_TensionScrew_Sk", "ZCar_TensionScrew_Ext",
        "ZCar_ScrewSlot_Sk", "ZCar_ScrewSlot_Cut",
    ])
    black_parts_to_combine.append("Tmp_ZCar")
    accent_faces.append(([27.0, 44.0, 100.5], SC.COLOR_CHROME_SILVER))

    # ==========================================================================
    # FOLDER 5: NOSEPIECE DOME & TURRET (True Spherical Dome + 22.5-deg Turret + 4 Splayed Objectives)
    # ==========================================================================
    # 5a. TRUE Spherical Nosepiece Dome (center=(0, 2.0, 236.5), R=30.5 mm, Z=[214.0, 249.5], collar Ø42)
    dome_cy, dome_cz, dome_r, r_col = 2.0, 236.5, 30.5, 21.0
    dz_bot = -math.sqrt(dome_r * dome_r - r_col * r_col)
    z_col_join = round(dome_cz + dz_bot, 4)
    dz_top = 249.5 - dome_cz
    r_top = round(math.sqrt(dome_r * dome_r - dz_top * dz_top), 4)
    _add([
        SC.cmd("sketch.create", plane=_plane_yz(0.0), name="Dome_Sphere_Sk"),
        SC.cmd("sketch.line", points=[[dome_cy, 214.0], [dome_cy + r_col, 214.0], [dome_cy + r_col, z_col_join]]),
        SC.cmd("sketch.arc.three_point", start=[dome_cy + r_col, z_col_join], end=[round(dome_cy + r_top, 4), 249.5], through=[dome_cy + dome_r, dome_cz]),
        SC.cmd("sketch.line", points=[[round(dome_cy + r_top, 4), 249.5], [dome_cy, 249.5], [dome_cy, 214.0]]),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.revolve",
            axis={"origin": [0.0, dome_cy, 214.0], "dir": [0.0, 0.0, 1.0]},
            angle="360 deg",
            operation="join",
            targets=[white_main],
            name="Dome_Sphere_Rev",
        ),
    ], f_dome, ["Dome_Sphere_Sk", "Dome_Sphere_Rev"])

    # 5b. 22.5-deg Revolving Turret (Upper Black Ring trimmed cleanly at Z=213.90 + Brushed Silver Turret Disk Ø69 mm)
    t_rad = math.radians(22.5)
    nt_y, nt_z = -math.sin(t_rad), -math.cos(t_rad)
    rt_y, rt_z = math.cos(t_rad), -math.sin(t_rad)
    ct_y, ct_z = -8.5, 204.5
    t_plane = _revolve_plane([0.0, ct_y, ct_z], [0.0, nt_y, nt_z], [0.0, rt_y, rt_z])
    tring_sr = [(-22.0, 0.0), (-22.0, 20.5), (-10.0, 20.5), (-10.0, 28.4), (-9.4, 29.0), (-3.0, 29.0), (-3.0, 0.0)]
    tdisk_sr = [(-4.0, 0.0), (-4.0, 33.7), (-3.3, 34.5), (1.8, 34.5), (4.0, 28.5), (4.0, 0.0)]
    _add([
        SC.cmd("sketch.create", plane=t_plane, name="Turret_BlackRing_Sk"),
        SC.cmd("sketch.line", points=_pts2d(tring_sr), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.revolve", axis={"origin": t_plane["origin"], "dir": t_plane["x_dir"]}, angle="360 deg", operation="new", name="Turret_BlackRing_Rev", body_name="Tmp_TurretRing"),
        # Trim top of tilted black collar cleanly at Z=213.90 (flush below white dome collar Z=214.0 -> zero overlap!)
        SC.cmd("sketch.create", plane=_plane_yz(0.0), name="Turret_TopTrim_Sk"),
        SC.cmd("sketch.line", points=_pts2d([(-50.0, 213.90), (50.0, 213.90), (50.0, 240.0), (-50.0, 240.0)]), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="90 mm", direction="symmetric", operation="cut", targets=["Tmp_TurretRing"], name="Turret_TopTrim_Cut"),
        SC.cmd("sketch.create", plane=t_plane, name="Turret_SilverDisk_Sk"),
        SC.cmd("sketch.line", points=_pts2d(tdisk_sr), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.revolve", axis={"origin": t_plane["origin"], "dir": t_plane["x_dir"]}, angle="360 deg", operation="new", name="Turret_SilverDisk_Rev", body_name="Tmp_TurretDisk"),
    ], f_dome, ["Turret_BlackRing_Sk", "Turret_BlackRing_Rev", "Turret_TopTrim_Sk", "Turret_TopTrim_Cut", "Turret_SilverDisk_Sk", "Turret_SilverDisk_Rev"])
    black_parts_to_combine.extend(["Tmp_TurretRing", "Tmp_TurretDisk"])
    accent_faces.append(([0.0, round(ct_y + 34.5 * rt_y, 3), round(ct_z + 34.5 * rt_z, 3)], SC.COLOR_CHROME_SILVER))

    # 5c. 4 True 3D Splayed Multi-Color Objectives (40x Blue Vertical, 4x Red 45-deg, 10x Yellow Right, 100x White Left!)
    inv_s2 = 1.0 / math.sqrt(2.0)
    s225, c225 = math.sin(t_rad), math.cos(t_rad)
    # True 3D splayed axes on the 22.5-deg tilted splay plane (normal = (0, -c225, +s225), in-plane up = (0, +s225, +c225))
    # Right 10x (+X): (+s225, -s225*c225, -c225*c225), Left 100x (-X): (-s225, -s225*c225, -c225*c225)
    obj_specs = [
        ("Obj40x",  [0.0, 0.0, 200.0],    [0.0, 0.0, -1.0],                   45.5, 10.5, 13.0, 36.5, 10.75, 10.25, 5.5,  COLOR_OBJ_BLUE),
        ("Obj4x",   [0.0, -26.8, 207.2],  [0.0, -inv_s2, -inv_s2],            31.0,  7.5, 10.0, 23.8, 10.5,  10.25, 7.0,  COLOR_OBJ_RED),
        ("Obj10x",  [16.5, -13.0, 204.5], [s225, -s225 * c225, -c225 * c225], 38.0,  9.5, 12.0, 30.0, 10.5,  10.25, 6.25, COLOR_OBJ_YELLOW),
        ("Obj100x", [-16.5, -13.0, 204.5],[-s225, -s225 * c225, -c225 * c225],47.0, 11.0, 13.5, 38.0, 10.75, 10.25, 5.25, SC.COLOR_ENAMEL_WHITE),
    ]
    for pfx, org, ax3, L, ce, be, bare, rc, rb, rt, col in obj_specs:
        ocmds, ofeats = _build_objective_cmds(
            pfx, org, ax3,
            length_mm=L, collar_end_mm=ce, band_end_mm=be, barrel_end_mm=bare,
            r_collar=rc, r_barrel=rb, r_tip=rt, target_body=black_main,
            accent_faces=accent_faces, band_color=col,
        )
        _add(ocmds, f_dome, ofeats)
        black_parts_to_combine.append(f"{pfx}_Body")

    # ==========================================================================
    # FOLDER 6: TRINOCULAR & BINOCULAR HEAD (Swivel Collar, White Head + Neck, 4-Stage Cam, Bino Pods, IPD, Eyepieces)
    # ==========================================================================
    # 6a. Black Head Swivel Collar (center (0, 2.0), Z=[249.55, 252.45], Ø59.0 — 0.05 mm clear of dome & head!)
    swiv_pts = [(2.0, 249.55), (29.2, 249.55), (29.5, 249.85), (29.5, 252.15), (29.2, 252.45), (2.0, 252.45)]
    _add([
        SC.cmd("sketch.create", plane=_plane_yz(0.0), name="Head_SwivelCollar_Sk"),
        SC.cmd("sketch.line", points=_pts2d(swiv_pts), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.revolve", axis={"origin": [0.0, 2.0, 249.55], "dir": [0.0, 0.0, 1.0]}, angle="360 deg", operation="new", name="Head_SwivelCollar_Rev", body_name="Tmp_Swivel"),
    ], f_head, ["Head_SwivelCollar_Sk", "Head_SwivelCollar_Rev"])
    black_parts_to_combine.append("Tmp_Swivel")

    # 6b. Rounded White Trinocular Prism Head (Y=[-50.5, 40.0], Z=[252.5, 295.0], exact 30.5-deg front face, exact G1-tangent R24 rear arc, R10 arch fillets!)
    h_cx, h_cy, h_r = 16.0, 259.5, 24.0
    h_top_front_y = round(-50.5 + (295.0 - 252.5) * math.tan(math.radians(30.5)), 4)
    # Exact G1 tangency angle from top-front vertex to rear R24 circle
    _dx_h, _dz_h = h_top_front_y - h_cx, 295.0 - h_cy
    h_ang_end = math.degrees(math.atan2(_dz_h, _dx_h) - math.acos(h_r / math.hypot(_dx_h, _dz_h)))
    h_arc_y = round(h_cx + h_r * math.cos(math.radians(h_ang_end)), 4)
    h_arc_z = round(h_cy + h_r * math.sin(math.radians(h_ang_end)), 4)
    h_mid_y = round(h_cx + h_r * math.cos(math.radians(0.5 * h_ang_end)), 4)
    h_mid_z = round(h_cy + h_r * math.sin(math.radians(0.5 * h_ang_end)), 4)
    h_x_top = round(37.9 - (288.4 - 252.0) * 6.4 / 43.5, 3)
    h_x_arc = round(37.9 - (h_mid_z - 252.0) * 6.4 / 43.5, 3)
    _add([
        SC.cmd("sketch.create", plane=_plane_yz(0.0), name="Head_WhitePrism_Sk"),
        SC.cmd("sketch.line", points=[[-50.5, 252.5], [40.0, 252.5], [40.0, 259.5]]),
        SC.cmd("sketch.arc.three_point", start=[40.0, 259.5], end=[h_arc_y, h_arc_z], through=[h_mid_y, h_mid_z]),
        SC.cmd("sketch.line", points=[[h_arc_y, h_arc_z], [h_top_front_y, 295.0], [-50.5, 252.5]]),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="76 mm", direction="symmetric", operation="new", name="Head_WhitePrism_Ext", body_name="Tmp_WhiteHead"),
        # 8.6-deg drafted side taper cuts
        SC.cmd("sketch.create", plane=_plane_xz(0.0), name="Head_SideTaper_Sk"),
        SC.cmd("sketch.line", points=_pts2d([(-37.9, 252.0), (-31.5, 295.5), (-45.0, 295.5), (-45.0, 252.0)]), closed=True),
        SC.cmd("sketch.line", points=_pts2d([( 37.9, 252.0), ( 31.5, 295.5), ( 45.0, 295.5), ( 45.0, 252.0)]), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="140 mm", direction="symmetric", operation="cut", targets=["Tmp_WhiteHead"], name="Head_SideTaper_Cut"),
        # Lush R10.0 mm arch fillets along left & right top roof + rear dome arch (tangent_chain=False avoids 7 mm bottom vertical wall!)
        SC.cmd(
            "solid.fillet",
            body="Tmp_WhiteHead",
            edges=[
                [-h_x_top, 0.0, 288.4],      # Left top roof edge
                [ h_x_top, 0.0, 288.4],      # Right top roof edge
                [-h_x_arc, h_mid_y, h_mid_z],# Left rear dome arc edge
                [ h_x_arc, h_mid_y, h_mid_z],# Right rear dome arc edge
            ],
            radius="10 mm",
            tangent_chain=False,
            fit="reduce",
            name="Head_ArchFillets_R10",
        ),
        # Conical White Camera Neck (Z=[282.5, 310.5], Ø31 -> Ø24 mm)
        SC.cmd("sketch.create", plane=_plane_yz(0.0), name="Head_CameraNeck_Sk"),
        SC.cmd("sketch.line", points=_pts2d([(0.0, 282.5), (16.6, 282.5), (15.5, 289.5), (12.0, 310.5), (0.0, 310.5)]), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.revolve", axis={"origin": [0.0, 0.0, 282.5], "dir": [0.0, 0.0, 1.0]}, angle="360 deg", operation="join", targets=["Tmp_WhiteHead"], name="Head_CameraNeck_Rev"),
    ], f_head, ["Head_WhitePrism_Sk", "Head_WhitePrism_Ext", "Head_SideTaper_Sk", "Head_SideTaper_Cut", "Head_ArchFillets_R10", "Head_CameraNeck_Sk", "Head_CameraNeck_Rev"])
    white_parts_to_combine.append("Tmp_WhiteHead")

    # 6c. 4-Stage Stepped Black Camera Tube (Z=[310.55, 389.0] — flush 0.05 mm above white camera neck!)
    cam_pts = [
        (0.0, 310.55), (12.0, 310.55), (12.0, 322.0), (14.25, 322.0), (14.75, 339.0), (14.5, 339.0),
        (15.5, 340.0), (15.5, 349.0), (14.5, 350.0), (13.75, 350.0), (11.5, 387.5),
        (10.0, 389.0), (2.6, 389.0), (2.6, 386.0), (0.0, 386.0),
    ]
    _add([
        SC.cmd("sketch.create", plane=_plane_yz(0.0), name="Head_CamTube_Sk"),
        SC.cmd("sketch.line", points=_pts2d(cam_pts), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.revolve", axis={"origin": [0.0, 0.0, 310.55], "dir": [0.0, 0.0, 1.0]}, angle="360 deg", operation="new", name="Head_CamTube_Rev", body_name="Tmp_CamTube"),
    ], f_head, ["Head_CamTube_Sk", "Head_CamTube_Rev"])
    black_parts_to_combine.append("Tmp_CamTube")

    # 6d. 30.5-deg Dual-Lobe Rounded Black Binocular Pods + Bridge + IPD Dial + Twin Flared Eyepieces
    b_rad = math.radians(30.5)
    bu_y, bu_z = -math.cos(b_rad), math.sin(b_rad)
    bv_y, bv_z = math.sin(b_rad), math.cos(b_rad)
    sh_y, sh_z = -79.0, 297.35
    pod_len = 47.15  # Rear pod plane sits exactly 0.17 mm clear of white head 30.5-deg front face!
    m_y, m_z = sh_y - pod_len * bu_y, sh_z - pod_len * bu_z
    half_h = 17.75
    pod_pts = [
        (m_y - half_h * bv_y, m_z - half_h * bv_z),
        (m_y + half_h * bv_y, m_z + half_h * bv_z),
        (sh_y + half_h * bv_y, sh_z + half_h * bv_z),
        (sh_y - half_h * bv_y, sh_z - half_h * bv_z),
    ]
    mid_y, mid_z = 0.5 * (m_y + sh_y), 0.5 * (m_z + sh_z)
    for side, x0, ddir, x_out, x_in in [("Right", 7.5, "positive", 50.5, 7.5), ("Left", -7.5, "negative", -50.5, -7.5)]:
        bpod = f"Tmp_Pod{side}"
        _add([
            SC.cmd("sketch.create", plane=_plane_yz(x0), name=f"Head_Pod{side}_Sk"),
            SC.cmd("sketch.line", points=_pts2d(pod_pts), closed=True),
            SC.cmd("sketch.finish"),
            SC.cmd("solid.extrude", distance="43 mm", direction=ddir, operation="new", name=f"Head_Pod{side}_Ext", body_name=bpod),
            SC.cmd(
                "solid.fillet",
                body=bpod,
                edges=[
                    [x_out, round(mid_y + half_h * bv_y, 3), round(mid_z + half_h * bv_z, 3)],
                    [x_out, round(mid_y - half_h * bv_y, 3), round(mid_z - half_h * bv_z, 3)],
                ],
                radius="15 mm",
                tangent_chain=False,
                fit="reduce",
                name=f"Head_Pod{side}_OutFil",
            ),
            SC.cmd(
                "solid.fillet",
                body=bpod,
                edges=[
                    [x_in, round(mid_y + half_h * bv_y, 3), round(mid_z + half_h * bv_z, 3)],
                    [x_in, round(mid_y - half_h * bv_y, 3), round(mid_z - half_h * bv_z, 3)],
                ],
                radius="11 mm",
                tangent_chain=False,
                fit="reduce",
                name=f"Head_Pod{side}_InFil",
            ),
        ], f_head, [f"Head_Pod{side}_Sk", f"Head_Pod{side}_Ext", f"Head_Pod{side}_OutFil", f"Head_Pod{side}_InFil"])
        black_parts_to_combine.append(bpod)

    # Central Bridge + IPD Dial (bh=6.5 sits cleanly inside pod flat inner wall ±6.75, zero fillet grazing!)
    bm_y, bm_z = m_y + 0.6 * bu_y, m_z + 0.6 * bu_z
    br_y, br_z = m_y + 34.0 * bu_y, m_z + 34.0 * bu_z
    bh = 6.5
    bridge_pts = [
        (bm_y - bh * bv_y, bm_z - bh * bv_z), (bm_y + bh * bv_y, bm_z + bh * bv_z),
        (br_y + bh * bv_y, br_z + bh * bv_z), (br_y - bh * bv_y, br_z - bh * bv_z),
    ]
    ipd_plane = _revolve_plane([0.0, sh_y, sh_z], [0.0, bu_y, bu_z], [0.0, bv_y, bv_z])
    ipd_sr = [(-16.0, 0.0), (-16.0, 6.0), (2.0, 6.0), (2.0, 15.5), (10.0, 15.5), (10.8, 14.7), (10.8, 0.0)]
    _add([
        SC.cmd("sketch.create", plane=_plane_yz(0.0), name="Head_Bridge_Sk"),
        SC.cmd("sketch.line", points=_pts2d(bridge_pts), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="24 mm", direction="symmetric", operation="new", name="Head_Bridge_Ext", body_name="Tmp_Bridge"),
        SC.cmd("sketch.create", plane=ipd_plane, name="Head_IPDDial_Sk"),
        SC.cmd("sketch.line", points=_pts2d(ipd_sr), closed=True),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.revolve", axis={"origin": ipd_plane["origin"], "dir": ipd_plane["x_dir"]}, angle="360 deg", operation="new", name="Head_IPDDial_Rev", body_name="Tmp_IPDDial"),
    ], f_head, ["Head_Bridge_Sk", "Head_Bridge_Ext", "Head_IPDDial_Sk", "Head_IPDDial_Rev"])
    black_parts_to_combine.extend(["Tmp_Bridge", "Tmp_IPDDial"])

    # Twin Stepped Flared Hollow Eyepieces (IPD=64 mm -> X=+-32.0, Ø27.5->30.5->33.5, Ø22 hollow bore!)
    eyepiece_sr = [
        (-4.0, 0.0), (-4.0, 13.75), (23.5, 13.75), (24.2, 15.25), (35.5, 15.25),
        (36.3, 14.2), (38.5, 14.2), (40.0, 15.2), (50.7, 16.75), (51.5, 16.1),
        (51.5, 11.4), (50.8, 11.0), (29.5, 11.0), (29.5, 0.0),
    ]
    for side, x_ep in [("Right", 32.0), ("Left", -32.0)]:
        ep_plane = _revolve_plane([x_ep, sh_y, sh_z], [0.0, bu_y, bu_z], [0.0, bv_y, bv_z])
        _add([
            SC.cmd("sketch.create", plane=ep_plane, name=f"Head_Eyepiece{side}_Sk"),
            SC.cmd("sketch.line", points=_pts2d(eyepiece_sr), closed=True),
            SC.cmd("sketch.finish"),
            SC.cmd("solid.revolve", axis={"origin": ep_plane["origin"], "dir": ep_plane["x_dir"]}, angle="360 deg", operation="new", name=f"Head_Eyepiece{side}_Rev", body_name=f"Tmp_Eyepiece{side}"),
        ], f_head, [f"Head_Eyepiece{side}_Sk", f"Head_Eyepiece{side}_Rev"])
        black_parts_to_combine.append(f"Tmp_Eyepiece{side}")

    # ==========================================================================
    # CONSOLIDATE TO EXACTLY 2 CLEAN CLOSED BODIES + REALISTIC APPEARANCES + 6 FOLDERS
    # ==========================================================================
    cmds.extend([
        SC.cmd("solid.combine", target=white_main, tools=white_parts_to_combine, operation="join", touching="one_body"),
        SC.cmd("solid.combine", target=black_main, tools=black_parts_to_combine, operation="join", touching="one_body"),
        SC.assign_appearance(bodies=[white_main], color=SC.COLOR_ENAMEL_WHITE, pbr={"metallic": 0.0, "roughness": 0.28, "dielectric_ior": 1.50}),
        SC.assign_appearance(bodies=[black_main], color=SC.COLOR_MATTE_BLACK, pbr={"metallic": 0.05, "roughness": 0.50, "dielectric_ior": 1.49}),
    ])
    f_head.extend(["Combine1", "Combine2"])

    # Paint realistic material accent faces (silver turret/objectives, color bands, red dimmer cap, frosted lens, chrome screw)
    for pt, rgb in accent_faces:
        cmds.append(SC.cmd("appearance.assign", faces=[pt], body=black_main, color=rgb))

    # 6 Collapsible Timeline Folders per #93!
    cmds.extend([
        SC.group_timeline("1. Base & Feet", features=f_base),
        SC.group_timeline("2. Controls & Bellows", features=f_ctrl),
        SC.group_timeline("3. Two-Tier Neck & C-Arm", features=f_neck),
        SC.group_timeline("4. Z-Carrier & Optics", features=f_zcar),
        SC.group_timeline("5. Nosepiece Dome & Turret", features=f_dome),
        SC.group_timeline("6. Trinocular & Binocular Head", features=f_head),
    ])
    return cmds


def main() -> None:
    print("=== Building 100% Native SolidCraft Frame (cad/parts/00_microscope_frame.sc) ===")
    cmds = build_native_frame_commands()
    print(f"Generated {len(cmds)} commands. Running headless with --param-check strict...")
    res = SC.run_script(cmds, save_file=OUT_SC, param_check="strict")
    bodies = res.get("bodies") or []
    print(f"Saved: {OUT_SC} | Total bodies: {len(bodies)}")

    all_min = [1e9, 1e9, 1e9]
    all_max = [-1e9, -1e9, -1e9]
    manifest_bodies = []
    for b in bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        for k in range(3):
            all_min[k] = min(all_min[k], mn[k])
            all_max[k] = max(all_max[k], mx[k])
        print(
            f"  {b['name']:28s} | closed={str(b.get('closed')):5s} | "
            f"X:[{mn[0]:7.2f},{mx[0]:7.2f}] Y:[{mn[1]:7.2f},{mx[1]:7.2f}] Z:[{mn[2]:7.2f},{mx[2]:7.2f}]"
        )
        manifest_bodies.append({
            "name": b["name"],
            "closed": b.get("closed"),
            "bbox_min": [round(v, 3) for v in mn],
            "bbox_max": [round(v, 3) for v in mx],
        })
    print(
        f"  {'OVERALL ENVELOPE':28s} | "
        f"X:[{all_min[0]:7.2f},{all_max[0]:7.2f}] Y:[{all_min[1]:7.2f},{all_max[1]:7.2f}] Z:[{all_min[2]:7.2f},{all_max[2]:7.2f}]"
    )

    # Verify exact B-Rep interference between our 2 bodies (should be 0!)
    int_res = SC.run_script([SC.cmd("inspect.interference")], in_file=OUT_SC, results=True)
    r_int = int_res[0] if isinstance(int_res, list) else int_res
    interfs = r_int.get("interferences") or []
    print(f"\nSelf-interference check (Frame vs ZCarrier_Optics): {len(interfs)} collisions")
    for it in interfs:
        print(f"  OVERLAP: {it.get('a')} <-> {it.get('b')} | center={it.get('center') or it.get('centre')}")

    # Render fast GPU verification PNG
    proc = subprocess.run(
        [SC.SC_EXE, "render", str(OUT_SC), "--out", str(RENDER_OUT), "--width", "900", "--height", "750", "--overwrite"],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode == 0:
        print(f"Rendered inspection PNG: {RENDER_OUT}")
    else:
        print(f"[WARN] Render failed: {proc.stderr.strip()[:300]}")

    meta = {
        "file": str(OUT_SC),
        "body_count": len(bodies),
        "bodies": manifest_bodies,
        "overall_bbox_mm": {"min": [round(v, 3) for v in all_min], "max": [round(v, 3) for v in all_max]},
        "neck_geometry_mm": {
            "lower_neck": {"X": [-21.0, 21.0], "Y": [62.0, 113.0], "Z": [52.5, 155.0]},
            "upper_spine": {"X": [-17.0, 17.0], "Y": [77.35, 115.85], "Z": [155.0, 186.5]},
            "focus_bore_axis": {"Y": 90.5, "Z": 98.0, "dia": 14.5},
            "bellows_top_z": 97.5,
        },
        "self_interferences": len(interfs),
    }
    META_OUT.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved metadata: {META_OUT}")

    assert len(bodies) == 2, f"Expected 2 closed bodies, got {len(bodies)}"
    assert all(b.get("closed") for b in bodies), "Found open/non-manifold body!"
    print("\n00_MICROSCOPE_FRAME.SC BUILD SUCCEEDED!")


if __name__ == "__main__":
    main()
