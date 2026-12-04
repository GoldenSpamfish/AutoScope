"""Tier-0 Native SolidCraft Part: `cad/parts/00_xy_knobs.sc` (2 closed bodies, World Coordinates).

100% native editable SolidCraft feature tree (NO STEP imports, ZERO `type: "custom"` floating planes!),
face-chained coaxial knob stack so editing any collar/flute length propagates cleanly down the entire stack,
black 0-DOF sketches, visible dimensions, collapsible timeline folders (`Upper Y Knob`, `Lower X Knob`).

World Coordinates:
  - Coaxial drop-down XY knobs centered at (X = 45.5, Y = 24.5) along world Z.
  - Body 1 `Upper_Y_Knob`: Z=[89.00, 124.00], Ø24.5->Ø20.2 (3.5 deg taper), 14 flutes, R0.6 rim fillets.
  - Body 2 `Lower_X_Knob`: Z=[62.00,  89.00], Ø16.5->Ø13.8 (2.9 deg taper), 14 flutes, R2.0 bottom fillet.
"""

from __future__ import annotations

import json
import math
import zipfile
from typing import Any, Dict, List

import scripts.sc_helpers as SC

KX = 45.5
KY = 24.5
OUT_SC = SC.PARTS_DIR / "00_xy_knobs.sc"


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


def build_xy_knobs_commands(*, in_master: bool = False) -> List[SC.Cmd]:
    """Build face-chained `XY_Knobs` commands with ZERO `type: "custom"` inline planes.

    When `in_master=True`, attaches `UpperY_TopCollar_Sk` directly to `Stage_Y_Table`'s `XY_Pinion_Neck`
    bottom face (`Z = 124.0, n = [0, 0, -1]`) and projects its circular edge for live concentric center `p1`.
    When `in_master=False` (standalone `cad/parts/00_xy_knobs.sc`), uses ONE named
    `construct.plane.offset("XY", "124.0 mm", name="XY_Knobs_Top_Plane")` with `flip="x"` so every
    subsequent `-Z`-normal face-chained feature is 100% identical in both modes!
    """
    t35 = math.tan(math.radians(3.5))
    t29 = math.tan(math.radians(2.9))

    # Upper Y-Knob (Z = 124.0 -> 89.0, 35.0 mm total, 3.5 deg inward downward)
    r_u0 = 12.25                    # Ø24.50 mm at Z = 124.0
    r_u1 = r_u0 - 2.5 * t35         # at Z = 121.5
    r_u2 = r_u0 - 32.5 * t35        # at Z = 91.5
    r_ubot = r_u0 - 35.0 * t35      # at Z = 89.0 (Ø20.22 mm)

    # Lower X-Knob (Z = 89.0 -> 62.0, 27.0 mm total, 2.9 deg inward downward)
    r_l0 = 8.25                     # Ø16.50 mm at Z = 89.0
    r_l1 = r_l0 - 1.5 * t29         # at Z = 87.5
    r_l2 = r_l0 - 24.0 * t29        # at Z = 65.0
    r_lbot = r_l0 - 27.0 * t29      # at Z = 62.0 (Ø13.76 mm)

    # On all -Z bottom faces (normal=[0,0,-1]): local x_dir=[+1,0,0], y_dir=[0,-1,0] -> knob axis is (KX, -KY)!
    # Extruding along `direction="positive"` goes DOWNWARD along -Z (normal direction)!
    uv_negz = [KX, -KY]

    cmds: List[SC.Cmd] = [SC.cmd("file.new", name="00_XY_Knobs")]
    upper_feats: List[str] = []

    # =========================================================================
    # BODY 1: UPPER Y-KNOB  [Z = 89.0 .. 124.0 mm]
    # =========================================================================
    if in_master:
        cmds.extend([
            SC.cmd(
                "sketch.create",
                plane={"face": [KX, KY, 124.0]},
                activate_part=False,
                project_edges=False,
                name="UpperY_TopCollar_Sk",
            ),
            *_concentric_circle_cmds(
                proj_ref={"face": [KX, KY, 124.0], "body": "Stage_Y_Table"},
                center_uv=uv_negz,
                diameter_mm=2.0 * r_u0,
            ),
            SC.cmd("sketch.finish"),
        ])
    else:
        cmds.extend([
            SC.cmd("construct.plane.offset", base="XY", offset="124.0 mm", name="XY_Knobs_Top_Plane"),
            SC.cmd("sketch.create", plane="XY_Knobs_Top_Plane", flip="x", name="UpperY_TopCollar_Sk"),
            SC.dim_circle(uv_negz, 2.0 * r_u0),
            SC.cmd("sketch.finish"),
        ])
        upper_feats.append("XY_Knobs_Top_Plane")

    cmds.extend([
        SC.cmd(
            "solid.extrude",
            distance="2.5 mm",
            direction="positive",
            taper="-3.5 deg",
            operation="new",
            name="UpperY_TopCollar_Ext",
            body_name="Upper_Y_Knob",
        ),

        # Chained directly onto UpperY_TopCollar_Ext's bottom face (Z = 121.5, normal = -Z)!
        SC.cmd(
            "sketch.create",
            plane={"face": [KX, KY, 121.5]},
            activate_part=False,
            project_edges=False,
            name="UpperY_Flutes_Sk",
        ),
        SC.cmd("sketch.project", refs=[{"face": [KX, KY, 121.5], "body": "Upper_Y_Knob"}], construction=True, projection_link=True),
        *SC.scalloped_knob_sketch_cmds(r_outer=r_u1, r_slot=r_u1 - 0.70, num_ribs=14, rib_fraction=0.56, center=(KX, -KY)),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="30.0 mm",
            direction="positive",
            taper="-3.5 deg",
            operation="join",
            targets=["Upper_Y_Knob"],
            name="UpperY_Flutes_Ext",
        ),

        # Chained directly onto UpperY_Flutes_Ext's bottom face (Z = 91.5, normal = -Z) — NO MORE FLOATING!
        # Project clean circular top edge of Upper_Y_Knob (Z = 124.0) for single live center `p1`.
        SC.cmd(
            "sketch.create",
            plane={"face": [KX, KY, 91.5]},
            activate_part=False,
            project_edges=False,
            name="UpperY_BotCollar_Sk",
        ),
        *_concentric_circle_cmds(
            proj_ref={"edge": [KX + r_u0, KY, 124.0], "body": "Upper_Y_Knob"},
            center_uv=uv_negz,
            diameter_mm=2.0 * round(r_u2, 4),
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="2.5 mm",
            direction="positive",
            taper="-3.5 deg",
            operation="join",
            targets=["Upper_Y_Knob"],
            name="UpperY_BotCollar_Ext",
        ),

        SC.fillet_edges(
            [[KX + r_u0, KY, 124.0], [KX + r_ubot, KY, 89.0]],
            0.6,
            body="Upper_Y_Knob",
            name="UpperY_Rim_Fillets",
        ),

        # =====================================================================
        # BODY 2: LOWER X-KNOB  [Z = 62.0 .. 89.0 mm]
        # Chained directly onto Upper_Y_Knob's bottom flat face (Z = 89.0, normal = -Z)!
        # =====================================================================
        SC.cmd(
            "sketch.create",
            plane={"face": [KX, KY, 89.0]},
            activate_part=False,
            project_edges=False,
            name="LowerX_TopCollar_Sk",
        ),
        *_concentric_circle_cmds(
            proj_ref={"face": [KX, KY, 89.0], "body": "Upper_Y_Knob"},
            center_uv=uv_negz,
            diameter_mm=2.0 * r_l0,
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="1.5 mm",
            direction="positive",
            taper="-2.9 deg",
            operation="new",
            name="LowerX_TopCollar_Ext",
            body_name="Lower_X_Knob",
        ),

        # Chained directly onto LowerX_TopCollar_Ext's bottom face (Z = 87.5, normal = -Z)!
        SC.cmd(
            "sketch.create",
            plane={"face": [KX, KY, 87.5]},
            activate_part=False,
            project_edges=False,
            name="LowerX_Flutes_Sk",
        ),
        SC.cmd("sketch.project", refs=[{"face": [KX, KY, 87.5], "body": "Lower_X_Knob"}], construction=True, projection_link=True),
        *SC.scalloped_knob_sketch_cmds(r_outer=r_l1, r_slot=r_l1 - 0.60, num_ribs=14, rib_fraction=0.56, center=(KX, -KY)),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="22.5 mm",
            direction="positive",
            taper="-2.9 deg",
            operation="join",
            targets=["Lower_X_Knob"],
            name="LowerX_Flutes_Ext",
        ),

        # Chained directly onto LowerX_Flutes_Ext's bottom face (Z = 65.0, normal = -Z)!
        SC.cmd(
            "sketch.create",
            plane={"face": [KX, KY, 65.0]},
            activate_part=False,
            project_edges=False,
            name="LowerX_BotCollar_Sk",
        ),
        *_concentric_circle_cmds(
            proj_ref={"edge": [KX + r_l0, KY, 89.0], "body": "Lower_X_Knob"},
            center_uv=uv_negz,
            diameter_mm=2.0 * round(r_l2, 4),
        ),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="3.0 mm",
            direction="positive",
            taper="-2.9 deg",
            operation="join",
            targets=["Lower_X_Knob"],
            name="LowerX_BotCollar_Ext",
        ),

        SC.fillet_edges(
            [[KX + r_lbot, KY, 62.0]],
            2.0,
            body="Lower_X_Knob",
            name="LowerX_Bot_Fillet",
        ),
    ])

    upper_feats.extend([
        "UpperY_TopCollar_Sk", "UpperY_TopCollar_Ext",
        "UpperY_Flutes_Sk", "UpperY_Flutes_Ext",
        "UpperY_BotCollar_Sk", "UpperY_BotCollar_Ext",
        "UpperY_Rim_Fillets",
    ])
    lower_feats = [
        "LowerX_TopCollar_Sk", "LowerX_TopCollar_Ext",
        "LowerX_Flutes_Sk", "LowerX_Flutes_Ext",
        "LowerX_BotCollar_Sk", "LowerX_BotCollar_Ext",
        "LowerX_Bot_Fillet",
    ]

    cmds.extend([
        SC.assign_appearance(bodies=["Upper_Y_Knob", "Lower_X_Knob"], color=SC.COLOR_MATTE_BLACK),
        SC.group_timeline("Upper Y Knob", features=upper_feats),
        SC.group_timeline("Lower X Knob", features=lower_feats),
        SC.group_browser("XY Knobs", items=["Upper_Y_Knob", "Lower_X_Knob"], folder="bodies"),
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
    SC.run_script(build_xy_knobs_commands(in_master=False), save_file=OUT_SC, param_check="strict")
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
    print(f"Interference check (Upper vs Lower): {len(pairs)} pairs")
    assert len(pairs) == 0, f"Unexpected Upper/Lower interference: {pairs}"

    # Verify standalone knob-stack live propagation: shorten UpperY_Flutes_Ext 30 mm -> 26 mm!
    prop = SC.run_script([
        SC.cmd("timeline.edit", feature="UpperY_Flutes_Ext", set={"extent.distance": "26.0 mm"}),
        SC.cmd("inspect.measure"),
    ], in_file=OUT_SC, results=True)
    p_bodies = {b["name"]: b["bbox"] for b in prop[-1].get("bodies", [])}
    u_zmin = round(p_bodies["Upper_Y_Knob"]["min"][2], 2)
    l_zmin = round(p_bodies["Lower_X_Knob"]["min"][2], 2)
    l_zmax = round(p_bodies["Lower_X_Knob"]["max"][2], 2)
    print(f"Knob-Stack Propagation (UpperY_Flutes 30->26 mm): Upper Z_min={u_zmin} (exp 93.0), Lower Z=[{l_zmin}, {l_zmax}] (exp [66.0, 93.0])")
    assert abs(u_zmin - 93.0) < 0.05 and abs(l_zmin - 66.0) < 0.05 and abs(l_zmax - 93.0) < 0.05, "Propagation failed!"
    print("XY_Knobs standalone + live propagation PASSED!")


if __name__ == "__main__":
    main()
