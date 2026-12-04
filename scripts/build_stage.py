"""Pass 2: Build photo-verified 'Stage & Underside' with tapered slotted XY knobs & dual colors."""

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
from onshape_mcp.builders.sketch import SketchBuilder, SketchPlane

import scripts.cad_helpers as H
from scripts.build_knobs import make_slotted_knob_polygon


async def main() -> None:
    creds = OnshapeCredentials(
        access_key=os.environ["ONSHAPE_ACCESS_KEY"],
        secret_key=os.environ["ONSHAPE_SECRET_KEY"],
    )
    async with OnshapeClient(creds) as client:
        psm = PartStudioManager(client)
        em = EntityManager(client)
        await H.clear_part_studio(psm, H.PS_STAGE)

        top_id = await psm.get_plane_id(H.DOC_ID, H.WS_ID, H.PS_STAGE, "Top")

        # Stage spans X = [-70, +70] (#stage_width=140), Y = [-73, +43] (#stage_depth=116, centered at Y=-15mm!)
        # Optical axis (illuminator / condenser / active objective) is at (X=0, Y=0)!

        # 1. Main Cast Stage Frame (Z = 0 down to -15 mm = #stage_skirt_height)
        sk_frame = SketchBuilder(name="Stage Cast Frame Sketch", plane=SketchPlane.TOP, plane_id=top_id)
        sk_frame.add_rectangle((-70, -73), (70, 43), variable_width="stage_width", variable_height="stage_depth")
        sk_frame_id = await H.apply_checked(client, H.PS_STAGE, "Stage Cast Frame Sketch", sk_frame.build())
        await H.apply_checked(
            client, H.PS_STAGE, "Stage Cast Frame Extrude",
            H.build_extrude(
                "Stage Cast Frame Extrude", sk_frame_id, 15,
                variable_depth="stage_skirt_height", operation_type="NEW", opposite_direction=True,
            ),
        )
        stage_body_id = (await H.get_body_ids(client, H.PS_STAGE))[0]

        # 2. Upper XY Slide Plate (Z = 0 .. +3 mm)
        top_face = await H.find_plane_face(em, H.PS_STAGE, "+Z", 0.0, body_id=stage_body_id)
        sk_up = SketchBuilder(name="Upper XY Slide Plate Sketch", plane_id=top_face)
        sk_up.add_rectangle((-70, -73), (70, 43), variable_width="stage_width", variable_height="stage_depth")
        sk_up_id = await H.apply_checked(client, H.PS_STAGE, "Upper XY Slide Plate Sketch", sk_up.build())
        await H.apply_checked(
            client, H.PS_STAGE, "Upper XY Slide Plate Extrude",
            H.build_extrude("Upper XY Slide Plate Extrude", sk_up_id, "3 mm", operation_type="ADD", scope_body_ids=[stage_body_id]),
        )

        # 3. Right-Side Underside 3-Bay Rib Housing Boss (Z = -15 .. -19 mm)
        # Note: on -Z face (Z=-15), sketch-x = +X, sketch-y = -Y!
        # World Y in [-73, +43] -> sketch-y in [-43, +73]!
        bot_face = await H.find_plane_face(em, H.PS_STAGE, "-Z", -15.0, body_id=stage_body_id)
        sk_rbox = SketchBuilder(name="Underside Right Rib Box Sketch", plane_id=bot_face)
        sk_rbox.add_rectangle((40, -43), (70, 73), variable_width="stage_rib_box_width", variable_height="stage_depth")
        sk_rbox_id = await H.apply_checked(client, H.PS_STAGE, "Underside Right Rib Box Sketch", sk_rbox.build())
        await H.apply_checked(
            client, H.PS_STAGE, "Underside Right Rib Box Extrude",
            H.build_extrude("Underside Right Rib Box Extrude", sk_rbox_id, "4 mm", operation_type="ADD", scope_body_ids=[stage_body_id]),
        )

        # 4. Underside Main Cavity Pocket Cut (Z = -15 up to -6 mm, depth = #stage_underside_pocket_depth = 9 mm)
        bot_main = await H.find_plane_face(em, H.PS_STAGE, "-Z", -15.0, body_id=stage_body_id)
        sk_cav = SketchBuilder(name="Underside Main Cavity Sketch", plane_id=bot_main)
        sk_cav.add_rectangle((-64, -37), (40, 67))
        sk_cav_id = await H.apply_checked(client, H.PS_STAGE, "Underside Main Cavity Sketch", sk_cav.build())
        await H.apply_checked(
            client, H.PS_STAGE, "Underside Main Cavity Cut",
            H.build_extrude(
                "Underside Main Cavity Cut", sk_cav_id, 9,
                variable_depth="stage_underside_pocket_depth", operation_type="REMOVE",
                opposite_direction=True, scope_body_ids=[stage_body_id],
            ),
        )

        # 5. Underside Right-Side 22.9mm Rib Pockets (Mitutoyo caliper exact: #stage_rib_pocket_width = 22.9 mm!)
        # Front bay: world Y = [-68, -36] -> sketch-y = [+36, +68]
        # Middle bay: world Y = [-31, -1]  -> sketch-y = [+1, +31]
        # Rear bay: world Y = [+4, +39] holds coaxial XY stage knobs centered at (X=+55, Y=+21)!
        rib_bot = await H.find_plane_face(em, H.PS_STAGE, "-Z", -19.0, body_id=stage_body_id)
        sk_pock = SketchBuilder(name="Underside 22.9mm Rib Pockets Sketch", plane_id=rib_bot)
        sk_pock.add_rectangle((43.55, 36), (66.45, 68), variable_width="stage_rib_pocket_width")
        sk_pock.add_rectangle((43.55, 1), (66.45, 31), variable_width="stage_rib_pocket_width")
        sk_pock_id = await H.apply_checked(client, H.PS_STAGE, "Underside 22.9mm Rib Pockets Sketch", sk_pock.build())
        await H.apply_checked(
            client, H.PS_STAGE, "Underside 22.9mm Rib Pockets Cut",
            H.build_extrude(
                "Underside 22.9mm Rib Pockets Cut", sk_pock_id, "13 mm",
                operation_type="REMOVE", opposite_direction=True, scope_body_ids=[stage_body_id],
            ),
        )

        # 6. Central Optical Light Bore (Ø30 mm through stage at optical center X=0, Y=0)
        sk_bore = SketchBuilder(name="Stage Optical Aperture Sketch", plane=SketchPlane.TOP, plane_id=top_id)
        sk_bore.add_circle((0, 0), radius=15.0)
        sk_bore_id = await H.apply_checked(client, H.PS_STAGE, "Stage Optical Aperture Sketch", sk_bore.build())
        await H.apply_checked(
            client, H.PS_STAGE, "Stage Optical Aperture Cut",
            H.build_extrude(
                "Stage Optical Aperture Cut", sk_bore_id, "40 mm",
                operation_type="REMOVE", symmetric=True, scope_body_ids=[stage_body_id],
            ),
        )

        # 7. Abbe Condenser Carrier Ring, Barrel & Iris Control Lever (centered at X=0, Y=0)
        cav_floor = await H.find_plane_face(em, H.PS_STAGE, "-Z", -6.0, body_id=stage_body_id)
        sk_cr = SketchBuilder(name="Abbe Condenser Mount Ring Sketch", plane_id=cav_floor)
        sk_cr.add_circle((0, 0), radius=30.0)
        sk_cr.add_circle((0, 0), radius=15.0)
        sk_cr_id = await H.apply_checked(client, H.PS_STAGE, "Abbe Condenser Mount Ring Sketch", sk_cr.build())
        await H.apply_checked(
            client, H.PS_STAGE, "Abbe Condenser Mount Ring Extrude",
            H.build_extrude("Abbe Condenser Mount Ring Extrude", sk_cr_id, "20 mm", operation_type="ADD", scope_body_ids=[stage_body_id]),
        )

        cond_ring_bot = await H.find_plane_face(em, H.PS_STAGE, "-Z", -26.0, body_id=stage_body_id)
        sk_cb = SketchBuilder(name="Abbe Condenser Barrel Sketch", plane_id=cond_ring_bot)
        sk_cb.add_circle((0, 0), radius=24.0)
        sk_cb_id = await H.apply_checked(client, H.PS_STAGE, "Abbe Condenser Barrel Sketch", sk_cb.build())
        await H.apply_checked(
            client, H.PS_STAGE, "Abbe Condenser Barrel Extrude",
            H.build_extrude("Abbe Condenser Barrel Extrude", sk_cb_id, "21 mm", operation_type="ADD", scope_body_ids=[stage_body_id]),
        )

        # 8. TAPERED & SLOTTED Coaxial Drop-Down XY Stage Control Knobs!
        # Located in rear-right underside bay at world (X=+55, Y=+21) -> sketch (55, -21) on -Z face Z=-19!
        rib_bot2 = await H.find_plane_face(em, H.PS_STAGE, "-Z", -19.0, body_id=stage_body_id)

        # 8a. Upper Y-Axis Knob Smooth Mount Collar (Ø22.5 mm x 3 mm)
        sk_xy1_base = SketchBuilder(name="XY Upper Knob Collar Sketch", plane_id=rib_bot2)
        sk_xy1_base.add_circle((55, -21), radius=11.25)
        sk_xy1_base_id = await H.apply_checked(client, H.PS_STAGE, "XY Upper Knob Collar Sketch", sk_xy1_base.build())
        await H.apply_checked(
            client, H.PS_STAGE, "XY Upper Knob Collar Extrude",
            H.build_extrude("XY Upper Knob Collar Extrude", sk_xy1_base_id, "3 mm", operation_type="ADD", scope_body_ids=[stage_body_id]),
        )

        # 8b. Upper Y-Axis Knob TAPERED (2.8 deg) & 16-RIB SLOTTED Barrel (Z = -22 down to -51 mm = 29 mm long)
        xy1_col_bot = await H.find_plane_face(em, H.PS_STAGE, "-Z", -22.0, body_id=stage_body_id)
        sk_xy1_rib = SketchBuilder(name="XY Upper Tapered Slotted Knob Sketch", plane_id=xy1_col_bot)
        pts_u = [(55.0 + x, -21.0 + y) for x, y in make_slotted_knob_polygon(11.25, 10.35, num_ribs=16, rib_fraction=0.52)]
        H.add_polygon(sk_xy1_rib, pts_u, "xyu")
        sk_xy1_rib_id = await H.apply_checked(client, H.PS_STAGE, "XY Upper Tapered Slotted Knob Sketch", sk_xy1_rib.build())
        await H.apply_checked(
            client, H.PS_STAGE, "XY Upper Tapered Slotted Knob Extrude",
            H.build_extrude(
                "XY Upper Tapered Slotted Knob Extrude", sk_xy1_rib_id, "29 mm",
                operation_type="ADD", draft_angle_deg=2.8, draft_inward=True, scope_body_ids=[stage_body_id],
            ),
        )

        # 8c. Lower X-Axis Coaxial Knob TAPERED (2.5 deg) & 16-RIB SLOTTED Barrel (Z = -51 down to -78 mm = 27 mm long)
        xy1_bot = await H.find_plane_face(em, H.PS_STAGE, "-Z", -51.0, body_id=stage_body_id)
        sk_xy2_rib = SketchBuilder(name="XY Lower Coaxial Tapered Slotted Knob Sketch", plane_id=xy1_bot)
        pts_l = [(55.0 + x, -21.0 + y) for x, y in make_slotted_knob_polygon(8.7, 7.95, num_ribs=16, rib_fraction=0.52)]
        H.add_polygon(sk_xy2_rib, pts_l, "xyl")
        sk_xy2_rib_id = await H.apply_checked(client, H.PS_STAGE, "XY Lower Coaxial Tapered Slotted Knob Sketch", sk_xy2_rib.build())
        await H.apply_checked(
            client, H.PS_STAGE, "XY Lower Coaxial Tapered Slotted Knob Extrude",
            H.build_extrude(
                "XY Lower Coaxial Tapered Slotted Knob Extrude", sk_xy2_rib_id, "27 mm",
                operation_type="ADD", draft_angle_deg=2.5, draft_inward=True, scope_body_ids=[stage_body_id],
            ),
        )

        # 9. Separate Brushed Silver Part: Specimen Slide Rail, Protruding X-Rack & Exposed Y-Rack Block!
        top_plate_face = await H.find_plane_face(em, "+Z", 3.0, body_id=stage_body_id)
        sk_rail = SketchBuilder(name="Silver Specimen Guide & X-Rack Sketch", plane_id=top_plate_face)
        # Rear X-axis slide rail overhanging +X out to +94 mm (clearly visible in IMG_0356!)
        sk_rail.add_rectangle((-64, 21), (94, 34))
        # Specimen finger clip arm on left side
        sk_rail.add_rectangle((-64, -22), (-54, 21))
        sk_rail_id = await H.apply_checked(client, H.PS_STAGE, "Silver Specimen Guide & X-Rack Sketch", sk_rail.build())
        await H.apply_checked(
            client, H.PS_STAGE, "Silver Specimen Guide & X-Rack Extrude",
            H.build_extrude("Silver Specimen Guide & X-Rack Extrude", sk_rail_id, "4.5 mm", operation_type="NEW"),
        )

        # Small exposed silver Y-rack block on right rear underside (IMG_0357 & IMG_0358!)
        rib_bot3 = await H.find_plane_face(em, "-Z", -19.0, body_id=stage_body_id)
        sk_yrack = SketchBuilder(name="Silver Exposed Y-Rack Boss Sketch", plane_id=rib_bot3)
        sk_yrack.add_rectangle((70, -32), (77, -18))
        sk_yrack_id = await H.apply_checked(client, H.PS_STAGE, "Silver Exposed Y-Rack Boss Sketch", sk_yrack.build())
        await H.apply_checked(
            client, H.PS_STAGE, "Silver Exposed Y-Rack Boss Extrude",
            H.build_extrude("Silver Exposed Y-Rack Boss Extrude", sk_yrack_id, "8 mm", operation_type="NEW", opposite_direction=True),
        )

        # Style parts with TRUE Matte Black & Brushed Chrome Silver appearances!
        all_bids = await H.get_body_ids(client, H.PS_STAGE)
        await H.style_part(client, H.PS_STAGE, stage_body_id, "XY Stage & Underside", H.COLOR_MATTE_BLACK)
        for bid in all_bids:
            if bid != stage_body_id:
                await H.style_part(client, H.PS_STAGE, bid, "Stage Metal Racks", H.COLOR_CHROME_SILVER)
        print("Styled Stage & Underside (Black + Chrome Silver) OK! Bodies:", all_bids)


if __name__ == "__main__":
    asyncio.run(main())
