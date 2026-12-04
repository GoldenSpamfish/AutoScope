"""Tier-0 Native SolidCraft Part: `cad/parts/00_focus_knobs.sc` (2 closed bodies, World Coordinates).

100% native editable SolidCraft feature tree (NO STEP imports, ZERO `type: "custom"` floating planes!),
face-chained coaxial knob stacks so editing shaft/drum/barrel lengths propagates smoothly outward,
black 0-DOF sketches, visible dimensions, collapsible timeline folders (`Coarse Focus Knobs`, `Fine Focus Knobs`).

Architecture (pure sequential face-chained drafted extrudes — crisp full-length flutes, zero revolve-seam artifacts):
  - `Coarse_Focus_Knobs`: Ø14.0 through-shaft on YZ (X=-21..+21) -> R/L Ø46.3 base rims on ±21 end faces (|X|=21..23)
    -> R/L 12-flute 2.3 deg tapered scalloped drums on ±23 faces (|X|=23..38) -> R/L smooth shoulder lands on ±38 faces
    -> R/L tapered shoulder domes on ±38.8 faces (|X|=38.8..41.5) + Ø8.0 hollow bore + R1.2/R0.5 fillets.
  - `Fine_Focus_Knobs`: Ø7.5 concentric inner shaft on YZ (X=-41.55..+41.55) -> R/L conical flanges on ±41.55 end faces
    (|X|=41.55..45.0, Ø34.5->Ø24.5) -> R/L 18-rib 3.7 deg tapered scalloped barrels on ±45 faces (|X|=45..59)
    -> R/L 40 deg beveled end caps on ±59 faces (|X|=59..60.5) + Ø3.0 set-screw dimples on named Focus_Axis_XY_Plane + R0.5 fillets.

World Coordinates:
  - Axis of revolution along world X through (0, 90.5, 98.0), symmetric across X = 0.
  - Body 1 `Coarse_Focus_Knobs`: X=[-41.50, +41.50], Y=[67.35, 113.65], Z=[74.85, 121.15]
  - Body 2 `Fine_Focus_Knobs`:   X=[-60.50, +60.50], Y=[73.25, 107.75], Z=[80.75, 115.25]
"""

from __future__ import annotations

import json
import math
import zipfile
from typing import Any, Dict, List

import scripts.sc_helpers as SC

AXIS_Y = 90.5
AXIS_Z = 98.0
OUT_SC = SC.PARTS_DIR / "00_focus_knobs.sc"


def _concentric_circle_cmds(
    *,
    proj_ref: Dict[str, Any],
    center_uv: List[float],
    diameter_mm: float,
) -> List[SC.Cmd]:
    """Project parent circular edge/face (`c1`, center `p1`) and draw 0-DOF concentric circle `c2` with visible dim."""
    return [
        SC.cmd("sketch.project", refs=[proj_ref], construction=True, projection_link=True),
        SC.cmd("sketch.circle.center", center=[round(center_uv[0], 5), round(center_uv[1], 5)], diameter=round(diameter_mm, 4)),
        SC.cmd("sketch.constraint.coincident", a="c2.center", b="p1"),
        SC.cmd("sketch.dimension", entities=["c2"], type="diameter", value=f"{diameter_mm:.4f} mm"),
    ]


def build_focus_knobs_commands(*, in_master: bool = False) -> List[SC.Cmd]:
    """Build face-chained `Focus_Knobs` commands with ZERO `type: "custom"` inline planes.

    `Coarse_Shaft_Sk`, `Coarse_Bore_Sk`, and `Fine_Shaft_Sk` sit on built-in origin plane `"YZ"`,
    `Fine_SetScrew_Sk` sits on named `construct.plane.offset("XY", "98.0 mm", name="Focus_Axis_XY_Plane")`,
    and all 16 stacked R/L knob features chain directly onto their preceding real planar face!
    (Works identically with `in_master=False` standalone and `in_master=True` inside master.)
    """
    _ = in_master  # Reserved for master stitcher contract parity (YZ symmetric shaft has identical faces in both modes)

    # Verified dimensions matched to user's 42.0 mm lower neck (X = ±21.0 mm)
    neck_width = 42.0
    x_neck = neck_width / 2.0            # 21.0 mm
    d_coarse_shaft = 14.0                # Ø14.0 mm hollow outer coarse shaft
    d_coarse_bore = 8.0                  # Ø8.0 mm through-bore (+0.25 mm radial clearance)
    d_fine_shaft = 7.5                   # Ø7.5 mm concentric inner fine shaft

    d_coarse = 46.30                     # Ground-truth Mitutoyo caliper OD
    r_coarse = d_coarse / 2.0            # 23.15 mm
    rim_len = 2.0                        # |X| = 21.0 .. 23.0 mm
    flute_len = 15.0                     # |X| = 23.0 .. 38.0 mm
    coarse_draft_deg = 2.3
    x_rim_end = x_neck + rim_len         # 23.0 mm
    x_drum_end = x_rim_end + flute_len   # 38.0 mm

    dome_land_len = 0.8                  # |X| = 38.0 .. 38.8 mm smooth shoulder land
    dome_taper_len = 2.7                 # |X| = 38.8 .. 41.5 mm tapered dome cone
    x_dome_land = x_drum_end + dome_land_len  # 38.8 mm
    x_dome_end = x_drum_end + 3.5        # 41.5 mm
    r_dome_start = 22.50                 # Ø45.00 mm (cleanly avoids nanometer tangency w/ 22.5475 drum)
    r_dome_end = 18.0                    # Ø36.0 mm
    dome_taper_deg = math.degrees(math.atan2(r_dome_start - r_dome_end, dome_taper_len))

    flange_x_in = x_dome_end + 0.05      # 41.55 mm (+0.05 mm axial running gap!)
    flange_lip = 0.50                    # |X| = 41.55 .. 42.05 mm cylindrical base rim
    flange_cone_len = 2.95               # |X| = 42.05 .. 45.00 mm tapered conical flange
    flange_x_lip = flange_x_in + flange_lip  # 42.05 mm
    flange_x_out = x_dome_end + 3.5      # 45.0 mm
    d_flange_base = 34.50                # Ø34.50 mm
    r_flange_base = d_flange_base / 2.0  # 17.25 mm

    d_fine = 24.50                       # Ø24.50 mm
    r_fine = d_fine / 2.0                # 12.25 mm
    flange_taper_deg = math.degrees(math.atan2(r_flange_base - r_fine, flange_cone_len))
    fine_rib_len = 14.0                  # |X| = 45.0 .. 59.0 mm
    fine_cap_len = 1.5                   # |X| = 59.0 .. 60.5 mm (121.0 mm tip-to-tip)
    fine_draft_deg = 3.7
    x_fine_rib_end = flange_x_out + fine_rib_len  # 59.0 mm
    x_tip_end = x_fine_rib_end + fine_cap_len     # 60.5 mm
    r_fine_cap_start = 11.25             # Ø22.50 mm
    r_fine_cap_end = r_fine_cap_start - fine_cap_len * math.tan(math.radians(40.0))  # 9.9914 mm
    x_set_screw = flange_x_out + 2.3     # 47.3 mm

    coarse_feats: List[str] = []
    fine_feats: List[str] = []
    cmds: List[SC.Cmd] = [SC.cmd("file.new", name="00_Focus_Knobs")]

    # =========================================================================
    # BODY 1: COARSE FOCUS KNOBS (L+R)  [X = -41.5 .. +41.5 mm]
    # =========================================================================
    # Built-in origin plane "YZ": x_dir = [0, +1, 0], y_dir = [0, 0, +1], normal = [+1, 0, 0].
    cmds.extend([
        SC.cmd("sketch.create", plane="YZ", name="Coarse_Shaft_Sk"),
        SC.dim_circle([AXIS_Y, AXIS_Z], d_coarse_shaft),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{neck_width:.2f} mm",
            direction="symmetric",
            operation="new",
            name="Coarse_Shaft_Ext",
            body_name="Coarse_Focus_Knobs",
        ),
    ])
    coarse_feats.extend(["Coarse_Shaft_Sk", "Coarse_Shaft_Ext"])

    for label, sgn in [("R", +1), ("L", -1)]:
        # On +X face: x_dir=[0,+1,0], y_dir=[0,0,+1] -> center=(+AXIS_Y, AXIS_Z)
        # On -X face: x_dir=[0,-1,0], y_dir=[0,0,+1] -> center=(-AXIS_Y, AXIS_Z)
        uv_side = [sgn * AXIS_Y, AXIS_Z]
        cmds.extend([
            # 1. Smooth Ø46.30 base rim directly on Coarse_Shaft_Ext's ±21.0 end face (|X| = 21.0 .. 23.0)
            SC.cmd(
                "sketch.create",
                plane={"face": [sgn * x_neck, AXIS_Y, AXIS_Z]},
                activate_part=False,
                project_edges=False,
                name=f"Coarse_Rim_{label}_Sk",
            ),
            *_concentric_circle_cmds(
                proj_ref={"face": [sgn * x_neck, AXIS_Y, AXIS_Z], "body": "Coarse_Focus_Knobs"},
                center_uv=uv_side,
                diameter_mm=d_coarse,
            ),
            SC.cmd("sketch.finish"),
            SC.cmd(
                "solid.extrude",
                distance=f"{rim_len:.3f} mm",
                direction="positive",
                operation="join",
                targets=["Coarse_Focus_Knobs"],
                name=f"Coarse_Rim_{label}_Ext",
            ),
            # 2. Full-length 12-flute tapered drum directly on Coarse_Rim outer face (|X| = 23.0 .. 38.0)
            SC.cmd(
                "sketch.create",
                plane={"face": [sgn * x_rim_end, AXIS_Y, AXIS_Z]},
                activate_part=False,
                project_edges=False,
                name=f"Coarse_Drum_{label}_Sk",
            ),
            SC.cmd("sketch.project", refs=[{"face": [sgn * x_rim_end, AXIS_Y, AXIS_Z], "body": "Coarse_Focus_Knobs"}], construction=True, projection_link=True),
            *SC.scalloped_knob_sketch_cmds(r_outer=r_coarse, r_slot=r_coarse - 1.30, num_ribs=12, rib_fraction=0.54, center=(sgn * AXIS_Y, AXIS_Z)),
            SC.cmd("sketch.finish"),
            SC.cmd(
                "solid.extrude",
                distance=f"{flute_len:.3f} mm",
                direction="positive",
                taper=f"{-coarse_draft_deg:.2f} deg",
                operation="join",
                targets=["Coarse_Focus_Knobs"],
                name=f"Coarse_Drum_{label}_Ext",
            ),
            # 3. Smooth drum end land directly on Coarse_Drum outer face (|X| = 38.0 .. 38.8)
            # Project clean outer circular edge of Coarse_Rim at |X|=21.0 for single live center `p1`.
            SC.cmd(
                "sketch.create",
                plane={"face": [sgn * x_drum_end, AXIS_Y, AXIS_Z]},
                activate_part=False,
                project_edges=False,
                name=f"Coarse_Land_{label}_Sk",
            ),
            *_concentric_circle_cmds(
                proj_ref={"edge": [sgn * x_neck, AXIS_Y + r_coarse, AXIS_Z], "body": "Coarse_Focus_Knobs"},
                center_uv=uv_side,
                diameter_mm=2.0 * r_dome_start,
            ),
            SC.cmd("sketch.finish"),
            SC.cmd(
                "solid.extrude",
                distance=f"{dome_land_len:.3f} mm",
                direction="positive",
                operation="join",
                targets=["Coarse_Focus_Knobs"],
                name=f"Coarse_Land_{label}_Ext",
            ),
            # 4. Tapered dome cone directly on Coarse_Land outer face (|X| = 38.8 .. 41.5 -> Ø36.0)
            SC.cmd(
                "sketch.create",
                plane={"face": [sgn * x_dome_land, AXIS_Y, AXIS_Z]},
                activate_part=False,
                project_edges=False,
                name=f"Coarse_Dome_{label}_Sk",
            ),
            *_concentric_circle_cmds(
                proj_ref={"face": [sgn * x_dome_land, AXIS_Y, AXIS_Z], "body": "Coarse_Focus_Knobs"},
                center_uv=uv_side,
                diameter_mm=2.0 * r_dome_start,
            ),
            SC.cmd("sketch.finish"),
            SC.cmd(
                "solid.extrude",
                distance=f"{dome_taper_len:.3f} mm",
                direction="positive",
                taper=f"{-dome_taper_deg:.4f} deg",
                operation="join",
                targets=["Coarse_Focus_Knobs"],
                name=f"Coarse_Dome_{label}_Ext",
            ),
        ])
        coarse_feats.extend([
            f"Coarse_Rim_{label}_Sk", f"Coarse_Rim_{label}_Ext",
            f"Coarse_Drum_{label}_Sk", f"Coarse_Drum_{label}_Ext",
            f"Coarse_Land_{label}_Sk", f"Coarse_Land_{label}_Ext",
            f"Coarse_Dome_{label}_Sk", f"Coarse_Dome_{label}_Ext",
        ])

    # Hollow Ø8.0 through-bore on built-in YZ plane (concentric to projected shaft edge) + R1.2/R0.5 fillets
    cmds.extend([
        SC.cmd("sketch.create", plane="YZ", name="Coarse_Bore_Sk"),
        *_concentric_circle_cmds(
            proj_ref={"edge": [x_neck, AXIS_Y + r_coarse, AXIS_Z], "body": "Coarse_Focus_Knobs"},
            center_uv=[AXIS_Y, AXIS_Z],
            diameter_mm=d_coarse_bore,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="85 mm",
            direction="symmetric",
            operation="cut",
            targets=["Coarse_Focus_Knobs"],
            name="Coarse_Bore_Cut",
        ),
        SC.fillet_edges(
            [[x_dome_land, AXIS_Y, AXIS_Z + r_dome_start], [-x_dome_land, AXIS_Y, AXIS_Z + r_dome_start]],
            1.2,
            body="Coarse_Focus_Knobs",
            name="Coarse_Shoulder_Fillets",
        ),
        SC.fillet_edges(
            [[x_dome_end, AXIS_Y, AXIS_Z + r_dome_end], [-x_dome_end, AXIS_Y, AXIS_Z + r_dome_end]],
            0.5,
            body="Coarse_Focus_Knobs",
            name="Coarse_Rim_Fillets",
        ),
    ])
    coarse_feats.extend(["Coarse_Bore_Sk", "Coarse_Bore_Cut", "Coarse_Shoulder_Fillets", "Coarse_Rim_Fillets"])

    # =========================================================================
    # BODY 2: FINE FOCUS KNOBS (L+R)  [X = -60.5 .. +60.5 mm]
    # =========================================================================
    cmds.extend([
        SC.cmd("sketch.create", plane="YZ", name="Fine_Shaft_Sk"),
        *_concentric_circle_cmds(
            proj_ref={"edge": [x_dome_end, AXIS_Y + d_coarse_bore / 2.0, AXIS_Z], "body": "Coarse_Focus_Knobs"},
            center_uv=[AXIS_Y, AXIS_Z],
            diameter_mm=d_fine_shaft,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{2.0 * flange_x_in:.2f} mm",
            direction="symmetric",
            operation="new",
            name="Fine_Shaft_Ext",
            body_name="Fine_Focus_Knobs",
        ),
    ])
    fine_feats.extend(["Fine_Shaft_Sk", "Fine_Shaft_Ext"])

    for label, sgn in [("R", +1), ("L", -1)]:
        uv_side = [sgn * AXIS_Y, AXIS_Z]
        cmds.extend([
            # 1. Cylindrical base lip directly on Fine_Shaft_Ext's ±41.55 end face (|X| = 41.55 .. 42.05)
            SC.cmd(
                "sketch.create",
                plane={"face": [sgn * flange_x_in, AXIS_Y, AXIS_Z]},
                activate_part=False,
                project_edges=False,
                name=f"Fine_FlangeLip_{label}_Sk",
            ),
            *_concentric_circle_cmds(
                proj_ref={"face": [sgn * flange_x_in, AXIS_Y, AXIS_Z], "body": "Fine_Focus_Knobs"},
                center_uv=uv_side,
                diameter_mm=d_flange_base,
            ),
            SC.cmd("sketch.finish"),
            SC.cmd(
                "solid.extrude",
                distance=f"{flange_lip:.3f} mm",
                direction="positive",
                operation="join",
                targets=["Fine_Focus_Knobs"],
                name=f"Fine_FlangeLip_{label}_Ext",
            ),
            # 2. Tapered conical flange directly on Fine_FlangeLip outer face (|X| = 42.05 .. 45.00)
            SC.cmd(
                "sketch.create",
                plane={"face": [sgn * flange_x_lip, AXIS_Y, AXIS_Z]},
                activate_part=False,
                project_edges=False,
                name=f"Fine_FlangeCone_{label}_Sk",
            ),
            *_concentric_circle_cmds(
                proj_ref={"face": [sgn * flange_x_lip, AXIS_Y, AXIS_Z], "body": "Fine_Focus_Knobs"},
                center_uv=uv_side,
                diameter_mm=d_flange_base,
            ),
            SC.cmd("sketch.finish"),
            SC.cmd(
                "solid.extrude",
                distance=f"{flange_cone_len:.3f} mm",
                direction="positive",
                taper=f"{-flange_taper_deg:.4f} deg",
                operation="join",
                targets=["Fine_Focus_Knobs"],
                name=f"Fine_FlangeCone_{label}_Ext",
            ),
            # 3. Full-length 18-rib tapered barrel directly on Fine_FlangeCone outer face (|X| = 45.0 .. 59.0)
            SC.cmd(
                "sketch.create",
                plane={"face": [sgn * flange_x_out, AXIS_Y, AXIS_Z]},
                activate_part=False,
                project_edges=False,
                name=f"Fine_Ribs_{label}_Sk",
            ),
            SC.cmd("sketch.project", refs=[{"face": [sgn * flange_x_out, AXIS_Y, AXIS_Z], "body": "Fine_Focus_Knobs"}], construction=True, projection_link=True),
            *SC.scalloped_knob_sketch_cmds(r_outer=r_fine, r_slot=r_fine - 0.65, num_ribs=18, rib_fraction=0.48, center=(sgn * AXIS_Y, AXIS_Z)),
            SC.cmd("sketch.finish"),
            SC.cmd(
                "solid.extrude",
                distance=f"{fine_rib_len:.3f} mm",
                direction="positive",
                taper=f"{-fine_draft_deg:.2f} deg",
                operation="join",
                targets=["Fine_Focus_Knobs"],
                name=f"Fine_Ribs_{label}_Ext",
            ),
            # 4. Closed solid beveled end cap directly on Fine_Ribs outer face (|X| = 59.0 .. 60.5)
            # Project clean circular edge of Fine_FlangeLip at |X|=flange_x_in for single live center `p1`.
            SC.cmd(
                "sketch.create",
                plane={"face": [sgn * x_fine_rib_end, AXIS_Y, AXIS_Z]},
                activate_part=False,
                project_edges=False,
                name=f"Fine_Cap_{label}_Sk",
            ),
            *_concentric_circle_cmds(
                proj_ref={"edge": [sgn * flange_x_in, AXIS_Y + r_flange_base, AXIS_Z], "body": "Fine_Focus_Knobs"},
                center_uv=uv_side,
                diameter_mm=2.0 * r_fine_cap_start,
            ),
            SC.cmd("sketch.finish"),
            SC.cmd(
                "solid.extrude",
                distance=f"{fine_cap_len:.3f} mm",
                direction="positive",
                taper="-40 deg",
                operation="join",
                targets=["Fine_Focus_Knobs"],
                name=f"Fine_Cap_{label}_Ext",
            ),
        ])
        fine_feats.extend([
            f"Fine_FlangeLip_{label}_Sk", f"Fine_FlangeLip_{label}_Ext",
            f"Fine_FlangeCone_{label}_Sk", f"Fine_FlangeCone_{label}_Ext",
            f"Fine_Ribs_{label}_Sk", f"Fine_Ribs_{label}_Ext",
            f"Fine_Cap_{label}_Sk", f"Fine_Cap_{label}_Ext",
        ])

    # Recessed Ø3.0 mm side set-screw dimples on named construct.plane.offset("XY", "98.0 mm") + R0.5 end-cap fillets
    cmds.extend([
        SC.cmd("construct.plane.offset", base="XY", offset=f"{AXIS_Z:.3f} mm", name="Focus_Axis_XY_Plane"),
        SC.cmd("sketch.create", plane="Focus_Axis_XY_Plane", name="Fine_SetScrew_Sk"),
        SC.dim_circle([x_set_screw, AXIS_Y], 3.0),
        SC.dim_circle([-x_set_screw, AXIS_Y], 3.0),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="3.5 mm",
            start_offset="10.2 mm",
            operation="cut",
            targets=["Fine_Focus_Knobs"],
            name="Fine_SetScrew_Cut",
        ),
        SC.fillet_edges(
            [[x_tip_end, AXIS_Y, AXIS_Z + r_fine_cap_end], [-x_tip_end, AXIS_Y, AXIS_Z + r_fine_cap_end]],
            0.5,
            body="Fine_Focus_Knobs",
            name="Fine_Cap_Fillets",
        ),
    ])
    fine_feats.extend(["Focus_Axis_XY_Plane", "Fine_SetScrew_Sk", "Fine_SetScrew_Cut", "Fine_Cap_Fillets"])

    cmds.extend([
        SC.assign_appearance(bodies=["Coarse_Focus_Knobs", "Fine_Focus_Knobs"], color=SC.COLOR_MATTE_BLACK),
        SC.group_timeline("Coarse Focus Knobs", features=coarse_feats),
        SC.group_timeline("Fine Focus Knobs", features=fine_feats),
        SC.group_browser("Focus Knobs", items=["Coarse_Focus_Knobs", "Fine_Focus_Knobs"], folder="bodies"),
    ])
    return cmds


def _count_custom_planes(sc_path) -> List[str]:
    with zipfile.ZipFile(sc_path) as zf:
        doc = json.loads(zf.read("document.json"))
    custom = []
    def _walk(o: Any) -> None:
        if isinstance(o, dict):
            if o.get("type") == "sketch":
                pl = o.get("plane", {})
                if isinstance(pl, dict) and pl.get("type") == "custom":
                    custom.append(str(o.get("name", "?")))
            for v in o.values():
                _walk(v)
        elif isinstance(o, list):
            for v in o:
                _walk(v)
    _walk(doc)
    return custom


def main() -> None:
    print(f"\n--- Building Tier-0 Native {OUT_SC} (face-chained, headless strict) ---")
    SC.run_script(build_focus_knobs_commands(in_master=False), save_file=OUT_SC, param_check="strict")
    bak = OUT_SC.with_suffix(".sc.bak")
    if bak.exists():
        bak.unlink()
    ev = SC.eval_design(OUT_SC)
    bodies = ev.get("bodies", [])
    sketches = ev.get("sketches", [])
    tl_errs = [t for t in ev.get("timeline", []) if t.get("error")]
    custom_planes = _count_custom_planes(OUT_SC)
    print(f"Saved {OUT_SC} OK! bodies={len(bodies)}, timeline_errors={len(tl_errs)}, custom_planes={custom_planes}")
    for b in bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        print(f"  {b['name']:22s} closed={b['closed']} "
              f"X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")
    bad_sk = [(s["name"], s.get("dof"), s.get("status")) for s in sketches if s.get("dof", 0) != 0 or s.get("status") != "solved"]
    print(f"Sketches: {len(sketches)} total, non-0-DOF={bad_sk}")
    assert len(bodies) == 2 and all(b["closed"] for b in bodies), "Expected 2 closed solid bodies!"
    assert not tl_errs, f"Timeline errors: {tl_errs}"
    assert not bad_sk, f"Underconstrained sketches: {bad_sk}"
    assert not custom_planes, f"Found floating custom planes: {custom_planes}"

    inf = SC.run_script([SC.cmd("inspect.interference")], in_file=OUT_SC, results=True)
    pairs = (inf[-1] if isinstance(inf, list) else inf).get("interferences") or (inf[-1] if isinstance(inf, list) else inf).get("pairs") or []
    print(f"Interference check (Coarse vs Fine): {len(pairs)} pairs")
    assert len(pairs) == 0, f"Unexpected Coarse/Fine interference: {pairs}"

    # Verify live face-chained propagation: shorten Coarse_Drum_L_Ext (15 -> 12 mm) & Fine_Ribs_L_Ext (14 -> 11 mm)!
    prop = SC.run_script([
        SC.cmd("timeline.edit", feature="Coarse_Drum_L_Ext", set={"extent.distance": "12.0 mm"}),
        SC.cmd("timeline.edit", feature="Fine_Ribs_L_Ext", set={"extent.distance": "11.0 mm"}),
        SC.cmd("inspect.measure"),
    ], in_file=OUT_SC, results=True)
    p_bodies = {b["name"]: b["bbox"] for b in prop[-1].get("bodies", [])}
    c_xmin = round(p_bodies["Coarse_Focus_Knobs"]["min"][0], 2)
    f_xmin = round(p_bodies["Fine_Focus_Knobs"]["min"][0], 2)
    print(f"Focus-Stack Propagation (L drum/ribs -3 mm): Coarse X_min={c_xmin} (exp -38.5), Fine X_min={f_xmin} (exp -57.5)")
    assert abs(c_xmin - (-38.5)) < 0.05 and abs(f_xmin - (-57.5)) < 0.05, "Focus stack propagation failed!"
    print("Focus_Knobs standalone + live propagation PASSED!")


if __name__ == "__main__":
    main()
