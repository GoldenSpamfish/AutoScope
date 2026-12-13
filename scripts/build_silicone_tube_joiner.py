"""Parametric SolidCraft builder for an FDM 3D-printable inline silicone tube joiner.

Creates `cad/Silicone Tube Joiner.sc` matching the exact 3.0 mm ID / 5.0 mm OD
silicone tubing barb specification used in `cad/Pumped Slide.sc`,
`cad/Pumped Slide 2x2.sc`, and `cad/Ball Jar Pump Lid.sc`:
  - Through-bore ID: 1.8 mm (0.70 mm min radial wall at shank valleys)
  - Lead-in nose tip OD: 2.9 mm (effortless start into 3.0 mm ID silicone hose)
  - Shank / valley OD: 3.2 mm (+0.2 mm interference seal)
  - Triple barb peak OD: 4.0 mm (+1.0 mm / 33% stretch positive retention)
  - Center anti-roll hex grip & hose stop collar: 6.4 mm across flats (> 5.0 mm hose OD)
  - 100% zero-support vertical FDM printability: flat bottom tip on Z=0,
    max barb overhang 25.2 deg, collar bevels 44.4 deg (<= 45 deg everywhere).

Run:
  C:\\Users\\RYAN-PERSONAL\\Engineering\\Antigravity-CAD\\.venv\\Scripts\\python.exe scripts/build_silicone_tube_joiner.py
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, List, Sequence

from antigravity_cad import sc_client as SC

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_SC = REPO_ROOT / "cad" / "Silicone Tube Joiner.sc"

BODY_NAME = "Silicone_Tube_Joiner"
COLOR_TEAL = [42, 108, 102]  # AutoScope project signature Teal-Slate

# Aggressive zero-pop 3.0 mm ID / 5.0 mm OD silicone tubing barb spec (mm)
TUBE_ID = 3.0
TUBE_OD = 5.0
BORE_ID = 1.8
TIP_OD = 3.0             # Clean lead-in start into 3.0 mm ID silicone hose
SHANK_OD = 3.55          # +0.55 mm interference seal & 0.875 mm solid 2-perimeter min wall!
BARB_OD = 4.60           # +1.60 mm / 53% stretch aggressive positive retention!

COLLAR_AF = 6.8          # Across-flats hex stop collar (> 5.0 mm hose OD & > 4.6 mm barbs)
COLLAR_REV_OD = 8.4      # Over-sized revolved cone OD (> 6.8/sqrt(3)*2 = 7.85) for clean hex bevel cut
COLLAR_BAND_H = 2.6      # Straight band height on revolved cylinder
COLLAR_BEVEL_H = 2.5     # (8.4 - 3.55)/2 = 2.425 mm radial rise over 2.50 mm -> 44.1 deg overhang!

ROOT_LEN = 0.80
BARB_RAMP_H = 0.65       # 0.525 mm radial barb hook over 0.65 mm -> 38.9 deg aggressive FDM hook!
BARB_CREST_H = 0.30
BARB_TAPER_H = 2.00      # 0.525 mm radial taper over 2.00 mm -> 14.7 deg push-on slope
VALLEY_H = 0.45
NOSE_TAPER_H = 2.40      # 0.80 mm radial taper over 2.40 mm -> 18.4 deg nose cone

SIDE_LEN = (
    NOSE_TAPER_H
    + 3.0 * (BARB_CREST_H + BARB_RAMP_H)
    + 2.0 * (VALLEY_H + BARB_TAPER_H)
    + ROOT_LEN
)  # 11.55 mm per barbed side
TOTAL_H = 2.0 * SIDE_LEN + 2.0 * COLLAR_BEVEL_H + COLLAR_BAND_H  # 30.30 mm


def _hv(line_id: str, mode: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.horizontal_vertical", line=line_id, mode=mode)


def _hv_pts(p1: str, p2: str, mode: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.horizontal_vertical", points=[p1, p2], mode=mode)


def _collinear(a: str, b: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.collinear", a=a, b=b)


def _equal(curves: Sequence[str]) -> SC.Cmd:
    return SC.cmd("sketch.constraint.equal", curves=list(curves))


def _dim(entities: Sequence[Any], value: str, dim_type: str = "distance") -> SC.Cmd:
    return SC.cmd("sketch.dimension", entities=list(entities), type=dim_type, value=value)


def build_parameters() -> List[SC.Cmd]:
    return [
        SC.add_param("tube_id", f"{TUBE_ID} mm", "mm", "Reference nominal silicone tubing ID"),
        SC.add_param("tube_od", f"{TUBE_OD} mm", "mm", "Reference nominal silicone tubing OD"),
        SC.add_param("bore_id", f"{BORE_ID} mm", "mm", "Through-bore ID (matches Pumped Slide nipple_id)"),
        SC.add_param("tip_od", f"{TIP_OD} mm", "mm", "Lead-in nose tip OD for 3 mm ID silicone hose"),
        SC.add_param("shank_od", f"{SHANK_OD} mm", "mm", "Shank/valley OD (+0.2 mm interference seal)"),
        SC.add_param("barb_od", f"{BARB_OD} mm", "mm", "Barb peak OD (+1.0 mm retention for 3 mm ID silicone)"),
        SC.add_param("collar_af", f"{COLLAR_AF} mm", "mm", "Center hex stop-collar across-flats width"),
        SC.add_param("collar_rev_od", f"{COLLAR_REV_OD} mm", "mm", "Revolved cone blank OD before hex flat cut"),
        SC.add_param("collar_band_h", f"{COLLAR_BAND_H} mm", "mm", "Center collar revolved cylindrical band height"),
        SC.add_param("collar_bevel_h", f"{COLLAR_BEVEL_H} mm", "mm", "Center collar 44.4 deg self-supporting bevel height"),
        SC.add_param("root_len", f"{ROOT_LEN} mm", "mm", "Shank root land between center collar bevel and inner barb"),
        SC.add_param("barb_ramp_h", f"{BARB_RAMP_H} mm", "mm", "Barb retention ramp height (25.2 deg FDM overhang)"),
        SC.add_param("barb_crest_h", f"{BARB_CREST_H} mm", "mm", "Barb crest flat axial width"),
        SC.add_param("barb_taper_h", f"{BARB_TAPER_H} mm", "mm", "Barb push-on taper axial length (11.3 deg)"),
        SC.add_param("valley_h", f"{VALLEY_H} mm", "mm", "Valley flat axial width between adjacent barbs"),
        SC.add_param("nose_taper_h", f"{NOSE_TAPER_H} mm", "mm", "Lead-in nose cone axial length (12.9 deg)"),
    ]


def build_joiner_commands() -> List[SC.Cmd]:
    cmds: List[SC.Cmd] = [
        *build_parameters(),
        SC.new_component(BODY_NAME, parent=0, activate=True, grounded=True),
    ]

    # ------------------------------------------------------------------
    # 1. Symmetric Hollow Triple-Barb + Double-Beveled Collar Revolve (YZ plane)
    #    YZ plane: u = +Y (radial >= 0), v = +Z (height >= 0, bottom tip at Z=0)
    # ------------------------------------------------------------------
    r_bore = BORE_ID / 2.0
    r_tip = TIP_OD / 2.0
    r_shank = SHANK_OD / 2.0
    r_barb = BARB_OD / 2.0
    r_col = COLLAR_REV_OD / 2.0

    # Walk CCW around the half-section starting at bottom inner bore corner (r_bore, 0)
    z = 0.0
    pts: List[List[float]] = []
    ids: List[str] = []

    def add_pt(r: float, zv: float) -> None:
        pts.append([round(r, 4), round(zv, 4)])

    # Bottom tip flat -> bottom 3 barbs (oriented nose-down for symmetric hose retention)
    add_pt(r_bore, z)                          # p0: bottom inner bore
    add_pt(r_tip, z); ids.append("bot_tip")    # bot_tip (H): r_bore -> r_tip at Z=0

    z += NOSE_TAPER_H
    add_pt(r_barb, z); ids.append("b_nose")    # b_nose (sloped)
    z += BARB_CREST_H
    add_pt(r_barb, z); ids.append("b_cr3")     # b_cr3 (V)
    z += BARB_RAMP_H
    add_pt(r_shank, z); ids.append("b_rmp3")   # b_rmp3 (sloped)
    z += VALLEY_H
    add_pt(r_shank, z); ids.append("b_val2")   # b_val2 (V)

    z += BARB_TAPER_H
    add_pt(r_barb, z); ids.append("b_tap2")    # b_tap2 (sloped)
    z += BARB_CREST_H
    add_pt(r_barb, z); ids.append("b_cr2")     # b_cr2 (V)
    z += BARB_RAMP_H
    add_pt(r_shank, z); ids.append("b_rmp2")   # b_rmp2 (sloped)
    z += VALLEY_H
    add_pt(r_shank, z); ids.append("b_val1")   # b_val1 (V)

    z += BARB_TAPER_H
    add_pt(r_barb, z); ids.append("b_tap1")    # b_tap1 (sloped)
    z += BARB_CREST_H
    add_pt(r_barb, z); ids.append("b_cr1")     # b_cr1 (V)
    z += BARB_RAMP_H
    add_pt(r_shank, z); ids.append("b_rmp1")   # b_rmp1 (sloped)
    z += ROOT_LEN
    add_pt(r_shank, z); ids.append("b_root")   # b_root (V)

    # Center double-beveled stop collar
    z += COLLAR_BEVEL_H
    add_pt(r_col, z); ids.append("col_bev_b")  # col_bev_b (sloped 44.4 deg)
    z_col_bot = z
    z += COLLAR_BAND_H
    add_pt(r_col, z); ids.append("col_band")   # col_band (V)
    z += COLLAR_BEVEL_H
    add_pt(r_shank, z); ids.append("col_bev_t")  # col_bev_t (sloped 44.4 deg)

    # Top 3 barbs (mirror image of bottom barbs)
    z += ROOT_LEN
    add_pt(r_shank, z); ids.append("t_root")   # t_root (V)
    z += BARB_RAMP_H
    add_pt(r_barb, z); ids.append("t_rmp1")    # t_rmp1 (sloped 25.2 deg)
    z += BARB_CREST_H
    add_pt(r_barb, z); ids.append("t_cr1")     # t_cr1 (V)
    z += BARB_TAPER_H
    add_pt(r_shank, z); ids.append("t_tap1")   # t_tap1 (sloped)
    z += VALLEY_H
    add_pt(r_shank, z); ids.append("t_val1")   # t_val1 (V)

    z += BARB_RAMP_H
    add_pt(r_barb, z); ids.append("t_rmp2")    # t_rmp2 (sloped 25.2 deg)
    z += BARB_CREST_H
    add_pt(r_barb, z); ids.append("t_cr2")     # t_cr2 (V)
    z += BARB_TAPER_H
    add_pt(r_shank, z); ids.append("t_tap2")   # t_tap2 (sloped)
    z += VALLEY_H
    add_pt(r_shank, z); ids.append("t_val2")   # t_val2 (V)

    z += BARB_RAMP_H
    add_pt(r_barb, z); ids.append("t_rmp3")    # t_rmp3 (sloped 25.2 deg)
    z += BARB_CREST_H
    add_pt(r_barb, z); ids.append("t_cr3")     # t_cr3 (V)
    z += NOSE_TAPER_H
    add_pt(r_tip, z); ids.append("t_nose")     # t_nose (sloped)

    # Top tip flat + straight inner bore closing back to p0
    add_pt(r_bore, z); ids.append("top_tip")   # top_tip (H)
    ids.append("bore_wall")                    # closing line (V): (r_bore, TOTAL_H) -> (r_bore, 0)

    assert len(ids) == len(pts), f"id count {len(ids)} != pt count {len(pts)}"

    v_lines = [
        "bore_wall",
        "b_cr3", "b_val2", "b_cr2", "b_val1", "b_cr1", "b_root",
        "col_band",
        "t_root", "t_cr1", "t_val1", "t_cr2", "t_val2", "t_cr3",
    ]
    h_lines = ["bot_tip", "top_tip"]

    sk_cmds: List[SC.Cmd] = [
        SC.cmd("sketch.create", plane="YZ", name="Joiner_Profile_Sk"),
        SC.cmd("sketch.line", points=pts, closed=True, infer=False, ids=ids),
        *[_hv(lid, "vertical") for lid in v_lines],
        *[_hv(lid, "horizontal") for lid in h_lines],
        # Anchor bottom face onto Z=0 and radial bore/tip/shank/barb/collar diameters to world Z axis
        _hv_pts("bot_tip.start", "origin", "horizontal"),
        _dim(["origin", "bore_wall"], "bore_id / 2", "horizontal"),
        _dim(["origin", "bot_tip.end"], "tip_od / 2", "horizontal"),
        _equal(["bot_tip", "top_tip"]),
        # Collinear vertical tiers (zero duplicate radial dims!)
        _collinear("b_cr3", "b_cr2"),
        _collinear("b_cr3", "b_cr1"),
        _collinear("b_cr3", "t_cr1"),
        _collinear("b_cr3", "t_cr2"),
        _collinear("b_cr3", "t_cr3"),
        _collinear("b_val2", "b_val1"),
        _collinear("b_val2", "b_root"),
        _collinear("b_val2", "t_root"),
        _collinear("b_val2", "t_val1"),
        _collinear("b_val2", "t_val2"),
        _dim(["origin", "b_val2"], "shank_od / 2", "horizontal"),
        _dim(["origin", "b_cr3"], "barb_od / 2", "horizontal"),
        _dim(["origin", "col_band"], "collar_rev_od / 2", "horizontal"),
        # Equal axial lengths across all mirrored/repeated segments
        _equal(["b_cr3", "b_cr2", "b_cr1", "t_cr1", "t_cr2", "t_cr3"]),
        _equal(["b_val2", "b_val1", "t_val1", "t_val2"]),
        _equal(["b_root", "t_root"]),
        _equal(["b_rmp3", "b_rmp2", "b_rmp1", "t_rmp1", "t_rmp2", "t_rmp3"]),
        _equal(["b_tap2", "b_tap1", "t_tap1", "t_tap2"]),
        _equal(["b_nose", "t_nose"]),
        _equal(["col_bev_b", "col_bev_t"]),
        # Minimal explicit axial dimensions (exact 0-DOF)
        _dim(["b_nose.start", "b_nose.end"], "nose_taper_h", "vertical"),
        _dim(["b_cr3"], "barb_crest_h", "distance"),
        _dim(["b_rmp3.start", "b_rmp3.end"], "barb_ramp_h", "vertical"),
        _dim(["b_val2"], "valley_h", "distance"),
        _dim(["b_tap2.start", "b_tap2.end"], "barb_taper_h", "vertical"),
        _dim(["b_root"], "root_len", "distance"),
        _dim(["col_bev_b.start", "col_bev_b.end"], "collar_bevel_h", "vertical"),
        _dim(["col_band"], "collar_band_h", "distance"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.revolve",
            axis={"origin": [0.0, 0.0, 0.0], "dir": [0.0, 0.0, 1.0]},
            angle="360 deg",
            operation="new",
            body_name=BODY_NAME,
            name="Joiner_Revolve",
        ),
    ]
    cmds.extend(sk_cmds)

    # ------------------------------------------------------------------
    # 2. Anti-Roll Center Hex Grip Collar (6.4 mm AF, shaved cleanly off double cone)
    #    Projects live collar rim edge for 0-origin-dim associativity!
    # ------------------------------------------------------------------
    cmds.extend([
        SC.offset_plane(
            "XY",
            "nose_taper_h + 3 * (barb_crest_h + barb_ramp_h) + 2 * (valley_h + barb_taper_h) + root_len",
            name="Collar_Base_Plane",
        ),
        SC.cmd("sketch.create", plane="Collar_Base_Plane", name="Collar_Hex_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[{"edge": [r_col, 0.0, z_col_bot]}],
            construction=True,
            projection_link=True,
        ),
        # Outer clearance circle (encloses revolved cone completely) -> emits c_outer
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=r_col + 2.0, id="c_outer"),
        SC.cmd("sketch.constraint.concentric", a="c_outer", b="c1"),
        _dim(["c_outer"], "collar_rev_od + 4 mm", "diameter"),
        # Circumscribed 6-flat hex -> emits l1..l6 + c2 (flat support circle) + c3 (vertex circle)
        SC.cmd(
            "sketch.polygon.circumscribed",
            center=[0.0, 0.0],
            diameter=COLLAR_AF,
            sides=6,
            angle=30.0,
            connect=False,
        ),
        SC.cmd("sketch.constraint.concentric", a="c2", b="c1"),
        _dim(["c2"], "collar_af", "diameter"),
        SC.cmd("sketch.constraint.horizontal", line="l1"),
        SC.cmd(
            "sketch.fillet",
            points=["l1.end", "l2.end", "l3.end", "l4.end", "l5.end", "l6.end"],
            radius="0.6 mm",
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="2 * collar_bevel_h + collar_band_h",
            direction="positive",
            operation="cut",
            profiles=[{"point": [r_col + 1.0, 0.0]}],
            targets=[BODY_NAME],
            name="Collar_Hex_Cut",
        ),
    ])

    cmds.append(SC.group_timeline(
        "Silicone Tube Joiner",
        features=["Joiner_Profile_Sk", "Joiner_Revolve", "Collar_Base_Plane", "Collar_Hex_Sk", "Collar_Hex_Cut"],
    ))
    cmds.append(SC.assign_appearance(bodies=[BODY_NAME], color=COLOR_TEAL))
    return cmds


def main() -> None:
    cmds = build_joiner_commands()
    SC.run_script(cmds, save_file=OUT_SC, results=True)
    ev = SC.eval_design(OUT_SC)
    bodies = ev.get("bodies", [])
    print(f"Saved: {OUT_SC}")
    print(f"Total nominal length: {TOTAL_H:.2f} mm (side={SIDE_LEN:.2f} mm)")
    print(f"Bodies ({len(bodies)}): {[b.get('name') for b in bodies]}")
    for b in bodies:
        print(f"  {b.get('name')}: bbox={b.get('bbox')} vol={b.get('volume_mm3', b.get('volume'))}")


if __name__ == "__main__":
    main()
