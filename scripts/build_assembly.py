"""Assemble Frame & Neck, XY Stage & Underside, and Coaxial Focus Knobs in Assembly 1."""

from __future__ import annotations

import asyncio
import os
from dotenv import load_dotenv

load_dotenv(r"c:\Code\Microscope\tools\onshape-mcp\.env")

from loguru import logger

logger.remove()

from onshape_mcp.analysis.positioning import build_absolute_translation_matrix
from onshape_mcp.api.assemblies import AssemblyManager
from onshape_mcp.api.client import OnshapeClient, OnshapeCredentials
from onshape_mcp.api.entities import EntityManager
from onshape_mcp.api.feature_apply import apply_assembly_feature_and_check
from onshape_mcp.builders.mate import MateBuilder, MateConnectorBuilder, MateType

DOC_ID = "120e8af9f0545fb54a205133"
WS_ID = "2f10e8d520dd39fa06f890f4"
ASM_ID = "62768162e49799fbb422074f"  # Assembly 1

PS_FRAME = "720d5bf0e3771ca63aca8568"
PS_STAGE = "a87fba3c0c309837e6c6bac6"
PS_KNOBS = "6014bbcbc73141e2e325edb0"


async def main() -> None:
    creds = OnshapeCredentials(
        access_key=os.environ["ONSHAPE_ACCESS_KEY"],
        secret_key=os.environ["ONSHAPE_SECRET_KEY"],
    )
    async with OnshapeClient(creds) as client:
        am = AssemblyManager(client)
        em = EntityManager(client)

        # Clean Assembly 1
        asm_def = await am.get_assembly_definition(DOC_ID, WS_ID, ASM_ID)
        root = asm_def.get("rootAssembly", {})
        for feat in reversed(root.get("features") or []):
            fid = feat.get("featureId") or feat.get("id")
            if fid:
                await am.delete_feature(DOC_ID, WS_ID, ASM_ID, fid)
        for inst in root.get("instances") or []:
            iid = inst.get("id")
            if iid:
                await am.delete_instance(DOC_ID, WS_ID, ASM_ID, iid)

        # Insert each part directly by part_id="JHD" so part names & appearances & mates work cleanly!
        await am.add_instance(DOC_ID, WS_ID, ASM_ID, PS_FRAME, part_id="JHD")
        await am.add_instance(DOC_ID, WS_ID, ASM_ID, PS_STAGE, part_id="JHD")
        await am.add_instance(DOC_ID, WS_ID, ASM_ID, PS_KNOBS, part_id="JHD")

        asm_def2 = await am.get_assembly_definition(DOC_ID, WS_ID, ASM_ID)
        instances = asm_def2.get("rootAssembly", {}).get("instances", [])
        by_elem = {inst["elementId"]: inst["id"] for inst in instances}
        frame_iid = by_elem[PS_FRAME]
        stage_iid = by_elem[PS_STAGE]
        knobs_iid = by_elem[PS_KNOBS]

        # Set exact initial positions
        await am.transform_occurrences(
            DOC_ID, WS_ID, ASM_ID,
            [{"path": [frame_iid], "transform": build_absolute_translation_matrix(0, 0, 0)}],
            is_relative=False,
        )
        await am.transform_occurrences(
            DOC_ID, WS_ID, ASM_ID,
            [{"path": [stage_iid], "transform": build_absolute_translation_matrix(0, 0, 152)}],
            is_relative=False,
        )
        await am.transform_occurrences(
            DOC_ID, WS_ID, ASM_ID,
            [{"path": [knobs_iid], "transform": build_absolute_translation_matrix(0, 98, 96)}],
            is_relative=False,
        )

        # 1. Focus Shaft Revolute Mate (planar annular inner face of Right Tension Collar at X=+28mm <-> Neck +X side face JgG at X=+28mm!)
        f_px28 = await em.list_entities(DOC_ID, WS_ID, PS_FRAME, geometry_type="PLANE", outward_axis="+X", kinds=["faces"])
        neck_right_face = [f for f in f_px28["bodies"][0]["faces"] if abs(f["origin"][0] * 1000.0 - 28.0) < 0.5][0]
        k_mx28 = await em.list_entities(DOC_ID, WS_ID, PS_KNOBS, geometry_type="PLANE", outward_axis="-X", kinds=["faces"])
        collar_inner_face = [f for f in k_mx28["bodies"][0]["faces"] if abs(f["origin"][0] * 1000.0 - 28.0) < 0.5][0]

        mc_k1 = MateConnectorBuilder("Knob Shaft MC", face_id=collar_inner_face["id"], occurrence_path=[knobs_iid])
        mc_k1.set_flip_primary(True)  # flip -X normal to +X so Right stays +X!
        r1 = await apply_assembly_feature_and_check(client, DOC_ID, WS_ID, ASM_ID, mc_k1.build())
        mc_k2 = MateConnectorBuilder("Neck Bore MC", face_id=neck_right_face["id"], occurrence_path=[frame_iid])
        # Neck +X face spans Y=[68..128] (centroid Y=98) and Z=[50..172] (centroid Z=111) -> shift -15mm along Z to Z=96mm bore center!
        mc_k2.set_translation(0, "-15.35 mm", 0)
        r2 = await apply_assembly_feature_and_check(client, DOC_ID, WS_ID, ASM_ID, mc_k2.build())
        m_rev = MateBuilder("Focus Shaft Revolute", mate_type=MateType.REVOLUTE)
        m_rev.set_first_connector(r1.feature_id).set_second_connector(r2.feature_id)
        r3 = await apply_assembly_feature_and_check(client, DOC_ID, WS_ID, ASM_ID, m_rev.build())
        print("Focus Shaft Revolute:", r1.status, r2.status, r3.status, r3.error_message)

        # 2. Stage Z-Travel Slider Mate (Illuminator Lens Rim +Z annular face at Z=91mm <-> Condenser Barrel -Z annular face at Z=-52mm!)
        # Wait: both annular planar faces are concentric with (X=0, Y=0)!
        # Let's check: Illuminator Lens Rim +Z face is at (0, 0, +91 mm) with normal +Z!
        # Condenser Barrel -Z face is at (0, 0, -52 mm) with normal -Z (flip_primary=True -> +Z!).
        # At nominal Stage Z=+152 mm, Condenser Barrel -Z face is at world Z = 152 - 52 = +100 mm,
        # which is +9.0 mm above Illuminator Lens Rim Z=+91 mm!
        f_top91 = await em.list_entities(DOC_ID, WS_ID, PS_FRAME, geometry_type="PLANE", outward_axis="+Z", at_z_mm=91.0, at_z_tol_mm=0.5, kinds=["faces"])
        illum_top_fid = f_top91["bodies"][0]["faces"][0]["id"]
        s_bot52 = await em.list_entities(DOC_ID, WS_ID, PS_STAGE, geometry_type="PLANE", outward_axis="-Z", at_z_mm=-52.0, at_z_tol_mm=0.5, kinds=["faces"])
        # Pick the one centered at (0,0,-52) (condenser bottom), not the XY knob at (58,0,-52)!
        cond_bot_fid = [f["id"] for f in s_bot52["bodies"][0]["faces"] if abs(f["origin"][0]) < 0.01][0]

        mc_s1 = MateConnectorBuilder("Stage Optical Axis MC", face_id=cond_bot_fid, occurrence_path=[stage_iid])
        mc_s1.set_flip_primary(True)  # flip -Z normal to +Z so Stage doesn't invert!
        rs1 = await apply_assembly_feature_and_check(client, DOC_ID, WS_ID, ASM_ID, mc_s1.build())

        mc_s2 = MateConnectorBuilder("Frame Optical Axis MC", face_id=illum_top_fid, occurrence_path=[frame_iid])
        mc_s2.set_translation(0, 0, "9 mm")  # nominal Z=100mm (9mm optical gap above Z=91mm illuminator!)
        rs2 = await apply_assembly_feature_and_check(client, DOC_ID, WS_ID, ASM_ID, mc_s2.build())

        m_sld = MateBuilder("Stage Z-Focus Slider", mate_type=MateType.SLIDER)
        m_sld.set_first_connector(rs1.feature_id).set_second_connector(rs2.feature_id)
        m_sld.set_limits("-8 mm", "11 mm")
        rs3 = await apply_assembly_feature_and_check(client, DOC_ID, WS_ID, ASM_ID, m_sld.build())
        print("Stage Z-Focus Slider:", rs1.status, rs2.status, rs3.status, rs3.error_message)


if __name__ == "__main__":
    asyncio.run(main())
