"""Pass 2: Build tapered, slotted coaxial Focus Knobs (native Onshape Sketch + Drafted Extrudes)."""

from __future__ import annotations

import asyncio
import math
import os
from dotenv import load_dotenv

load_dotenv(r"c:\Code\Microscope\tools\onshape-mcp\.env")

from loguru import logger

logger.remove()

from onshape_mcp.api.client import OnshapeClient, OnshapeCredentials
from onshape_mcp.api.entities import EntityManager
from onshape_mcp.api.partstudio import PartStudioManager
from onshape_mcp.api.variables import VariableManager
from onshape_mcp.builders.sketch import SketchBuilder, SketchPlane

import scripts.cad_helpers as H


def make_slotted_knob_polygon(
    r_outer: float,
    r_slot: float,
    num_ribs: int,
    rib_fraction: float = 0.52,
) -> list[tuple[float, float]]:
    """Generate a clean closed polygon of alternating raised ribs and recessed axial slots."""
    pts: list[tuple[float, float]] = []
    step = 2.0 * math.pi / num_ribs
    rib_half = 0.5 * step * rib_fraction
    trans = 0.06 * step  # crisp small chamfered transition between rib and slot wall
    for k in range(num_ribs):
        c = k * step
        # Slot floor before rib -> climb to rib -> rib crest -> drop to next slot floor
        a0 = c - rib_half - trans
        a1 = c - rib_half
        a2 = c + rib_half
        a3 = c + rib_half + trans
        pts.append((r_slot * math.cos(a0), r_slot * math.sin(a0)))
        pts.append((r_outer * math.cos(a1), r_outer * math.sin(a1)))
        pts.append((r_outer * math.cos(a2), r_outer * math.sin(a2)))
        pts.append((r_slot * math.cos(a3), r_slot * math.sin(a3)))
    return pts


async def main() -> None:
    creds = OnshapeCredentials(
        access_key=os.environ["ONSHAPE_ACCESS_KEY"],
        secret_key=os.environ["ONSHAPE_SECRET_KEY"],
    )
    async with OnshapeClient(creds) as client:
        # First update Variable Studio with photo-verified Pass 2 coordinates!
        vm = VariableManager(client)
        vars_list = [
            {"name": "base_width", "expression": "172 mm", "description": "Overall cast base rear width"},
            {"name": "base_depth", "expression": "188 mm", "description": "Overall base front-to-rear depth"},
            {"name": "base_height", "expression": "68 mm", "description": "Base top deck height above tabletop"},
            {"name": "neck_width", "expression": "56 mm", "description": "Width of vertical lower neck base (motor mount target)"},
            {"name": "neck_depth", "expression": "59 mm", "description": "Front-to-rear depth of lower neck base"},
            {"name": "neck_base_height", "expression": "93 mm", "description": "Height of lower neck base above base deck (Z=71..164)"},
            {"name": "z_guide_depth", "expression": "17.5 mm", "description": "Z-axis dovetail carrier depth in front of neck (Y=43.5..61)"},
            {"name": "knob_axis_y", "expression": "95 mm", "description": "Focus shaft Y behind optical axis (photo calibrated)"},
            {"name": "knob_axis_z", "expression": "105 mm", "description": "Focus shaft Z height above tabletop (photo calibrated)"},
            {"name": "coarse_knob_dia", "expression": "46.3 mm", "description": "Coarse focus knob base OD (Mitutoyo caliper exact)"},
            {"name": "coarse_knob_width", "expression": "13 mm", "description": "Coarse focus knob slotted barrel width"},
            {"name": "fine_knob_dia", "expression": "26 mm", "description": "Fine focus knob base OD"},
            {"name": "fine_knob_width", "expression": "13.5 mm", "description": "Fine focus knob slotted barrel width"},
            {"name": "stage_top_z", "expression": "158 mm", "description": "Nominal XY stage top surface Z above tabletop"},
            {"name": "stage_center_y", "expression": "-15 mm", "description": "Stage center Y offset forward of optical axis"},
            {"name": "stage_width", "expression": "140 mm", "description": "Main stage plate width (X)"},
            {"name": "stage_depth", "expression": "116 mm", "description": "Main stage plate front-to-rear depth (Mitutoyo exact)"},
            {"name": "stage_skirt_height", "expression": "15 mm", "description": "Main stage cast frame skirt thickness"},
            {"name": "stage_underside_pocket_depth", "expression": "9 mm", "description": "Depth of main recessed cavity on stage underside"},
            {"name": "stage_rib_box_width", "expression": "30 mm", "description": "Outer width of right-side underside 3-bay rib box"},
            {"name": "stage_rib_pocket_width", "expression": "22.9 mm", "description": "Inner width of underside rib pockets (Mitutoyo exact)"},
            {"name": "xy_knob_upper_dia", "expression": "22.5 mm", "description": "Drop-down Y stage knob base OD"},
            {"name": "xy_knob_lower_dia", "expression": "17.4 mm", "description": "Drop-down X stage coaxial knob base OD"},
        ]
        await vm.set_variables(H.DOC_ID, H.WS_ID, H.VS_ID, vars_list, replace_all=True)

        psm = PartStudioManager(client)
        em = EntityManager(client)
        await H.clear_part_studio(psm, H.PS_KNOBS)

        right_id = await psm.get_plane_id(H.DOC_ID, H.WS_ID, H.PS_KNOBS, "Right")

        # 1. Central Through-Shaft (Ø14 mm spanning X = -28..+28 mm = #neck_width)
        sk_shaft = SketchBuilder(name="Focus Through-Shaft Sketch", plane=SketchPlane.RIGHT, plane_id=right_id)
        sk_shaft.add_circle((0, 0), radius=7.0)
        sk_shaft_id = await H.apply_checked(client, H.PS_KNOBS, "Focus Through-Shaft Sketch", sk_shaft.build())
        await H.apply_checked(
            client, H.PS_KNOBS, "Focus Through-Shaft Extrude",
            H.build_extrude("Focus Through-Shaft Extrude", sk_shaft_id, 56, variable_depth="neck_width", operation_type="NEW", symmetric=True),
        )

        # Build symmetric Right (+X) and Left (-X) Tapered & Slotted Coaxial Knobs
        for side, sign, x0 in [("Right", "+", 28.0), ("Left", "-", -28.0)]:
            axis = f"{sign}X"
            s = 1.0 if sign == "+" else -1.0

            # 2. Inner Tension Ring & Base Collar (Ø38 mm -> Ø46.3 mm flared base at |X|=28..31 mm)
            f0 = await H.find_plane_face(em, H.PS_KNOBS, axis, x0, coord_idx=0)
            sk_col = SketchBuilder(name=f"{side} Tension Collar Sketch", plane_id=f0)
            sk_col.add_circle((0, 0), radius=19.0)
            sk_col_id = await H.apply_checked(client, H.PS_KNOBS, f"{side} Tension Collar Sketch", sk_col.build())
            await H.apply_checked(
                client, H.PS_KNOBS, f"{side} Tension Collar Extrude",
                H.build_extrude(f"{side} Tension Collar Extrude", sk_col_id, "3 mm", operation_type="ADD"),
            )

            # 3. Coarse Focus Knob Base Rim (Ø46.3 mm smooth base flange, 1.5 mm thick)
            x1 = x0 + s * 3.0
            f1 = await H.find_plane_face(em, H.PS_KNOBS, axis, x1, coord_idx=0)
            sk_cb = SketchBuilder(name=f"{side} Coarse Base Rim Sketch", plane_id=f1)
            sk_cb.add_entity_spec({"type": "point", "id": "orig", "at": [0, 0]})
            sk_cb.add_entity_spec({"type": "circle", "id": "rim", "center": [0, 0], "radius": 23.15})
            sk_cb.add_constraint_spec({"type": "COINCIDENT", "entities": ["rim.center", "orig"]})
            sk_cb.add_constraint_spec({"type": "DIAMETER", "entity": "rim", "value": "#coarse_knob_dia"})
            sk_cb_id = await H.apply_checked(client, H.PS_KNOBS, f"{side} Coarse Base Rim Sketch", sk_cb.build())
            await H.apply_checked(
                client, H.PS_KNOBS, f"{side} Coarse Base Rim Extrude",
                H.build_extrude(f"{side} Coarse Base Rim Extrude", sk_cb_id, "1.5 mm", operation_type="ADD"),
            )

            # 4. Coarse Focus Knob TAPERED & SLOTTED Barrel (16 ribs, 4.5 deg inward draft, #coarse_knob_width = 13 mm!)
            x2 = x1 + s * 1.5
            f2 = await H.find_plane_face(em, H.PS_KNOBS, axis, x2, coord_idx=0)
            sk_cr = SketchBuilder(name=f"{side} Coarse Tapered Slotted Barrel Sketch", plane_id=f2)
            H.add_polygon(sk_cr, make_slotted_knob_polygon(r_outer=23.15, r_slot=21.75, num_ribs=16, rib_fraction=0.56), f"{side[0]}c")
            sk_cr_id = await H.apply_checked(client, H.PS_KNOBS, f"{side} Coarse Tapered Slotted Barrel Sketch", sk_cr.build())
            await H.apply_checked(
                client, H.PS_KNOBS, f"{side} Coarse Tapered Slotted Barrel Extrude",
                H.build_extrude(
                    f"{side} Coarse Tapered Slotted Barrel Extrude",
                    sk_cr_id, 13, variable_depth="coarse_knob_width",
                    operation_type="ADD", draft_angle_deg=4.5, draft_inward=True,
                ),
            )

            # 5. Coarse Focus Knob Tapered Dome Shoulder (smooth conical shoulder tapering down to fine knob base!)
            x3 = x2 + s * 13.0
            f3 = await H.find_plane_face(em, H.PS_KNOBS, axis, x3, coord_idx=0)
            sk_cs = SketchBuilder(name=f"{side} Coarse Tapered Shoulder Sketch", plane_id=f3)
            # At x3, radius after 13mm @ 4.5 deg taper is 22.12 mm -> taper sharply at 38 deg over 3.5 mm down to Ø38.8 mm!
            sk_cs.add_circle((0, 0), radius=21.5)
            sk_cs_id = await H.apply_checked(client, H.PS_KNOBS, f"{side} Coarse Tapered Shoulder Sketch", sk_cs.build())
            await H.apply_checked(
                client, H.PS_KNOBS, f"{side} Coarse Tapered Shoulder Extrude",
                H.build_extrude(
                    f"{side} Coarse Tapered Shoulder Extrude",
                    sk_cs_id, "3.5 mm", operation_type="ADD", draft_angle_deg=36.0, draft_inward=True,
                ),
            )

            # 6. Fine Focus Knob TAPERED & SLOTTED Barrel (18 crisp ribs, 4.0 deg inward draft, #fine_knob_width = 13.5 mm)
            x4 = x3 + s * 3.5
            f4 = await H.find_plane_face(em, H.PS_KNOBS, axis, x4, coord_idx=0)
            sk_fr = SketchBuilder(name=f"{side} Fine Tapered Slotted Barrel Sketch", plane_id=f4)
            H.add_polygon(sk_fr, make_slotted_knob_polygon(r_outer=13.0, r_slot=12.05, num_ribs=18, rib_fraction=0.50), f"{side[0]}f")
            sk_fr_id = await H.apply_checked(client, H.PS_KNOBS, f"{side} Fine Tapered Slotted Barrel Sketch", sk_fr.build())
            await H.apply_checked(
                client, H.PS_KNOBS, f"{side} Fine Tapered Slotted Barrel Extrude",
                H.build_extrude(
                    f"{side} Fine Tapered Slotted Barrel Extrude",
                    sk_fr_id, 13.5, variable_depth="fine_knob_width",
                    operation_type="ADD", draft_angle_deg=4.0, draft_inward=True,
                ),
            )

            # 7. Fine Focus Knob Beveled Solid End Cap (closed cap like IMG_0360, 2.0 mm @ 35 deg inward draft!)
            x5 = x4 + s * 13.5
            f5 = await H.find_plane_face(em, H.PS_KNOBS, axis, x5, coord_idx=0)
            sk_fc = SketchBuilder(name=f"{side} Fine Beveled End Cap Sketch", plane_id=f5)
            sk_fc.add_circle((0, 0), radius=11.6)
            sk_fc_id = await H.apply_checked(client, H.PS_KNOBS, f"{side} Fine Beveled End Cap Sketch", sk_fc.build())
            await H.apply_checked(
                client, H.PS_KNOBS, f"{side} Fine Beveled End Cap Extrude",
                H.build_extrude(
                    f"{side} Fine Beveled End Cap Extrude",
                    sk_fc_id, "2.0 mm", operation_type="ADD", draft_angle_deg=35.0, draft_inward=True,
                ),
            )

        # Style the part with TRUE Matte Black appearance (57f3fb8efa3416c06701d60c)!
        bids = await H.get_body_ids(client, H.PS_KNOBS)
        for bid in bids:
            await H.style_part(client, H.PS_KNOBS, bid, "Coaxial Focus Knobs", H.COLOR_MATTE_BLACK)
        print("Styled Focus Knobs matte black OK! Bodies:", bids)


if __name__ == "__main__":
    asyncio.run(main())
