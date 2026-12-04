"""Build native Onshape features for 'Part Studio 1' (Frame, Neck Base & Optics)."""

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
from onshape_mcp.api.feature_apply import apply_feature_and_check
from onshape_mcp.api.partstudio import PartStudioManager
from onshape_mcp.api.variables import VariableManager
from onshape_mcp.builders.chamfer import ChamferBuilder
from onshape_mcp.builders.extrude import ExtrudeBuilder, ExtrudeEndType, ExtrudeType
from onshape_mcp.builders.fillet import FilletBuilder
from onshape_mcp.builders.sketch import SketchBuilder, SketchPlane

DOC_ID = "120e8af9f0545fb54a205133"
WS_ID = "2f10e8d520dd39fa06f890f4"
VS_ID = "628b14d32b6dc98b6056b807"
ELEM_ID = "720d5bf0e3771ca63aca8568"  # Part Studio 1


async def clear_existing_features(psm: PartStudioManager) -> None:
    feats = await psm.get_features(DOC_ID, WS_ID, ELEM_ID)
    for f in reversed(feats.get("features") or []):
        fid = f.get("featureId")
        if fid:
            await psm.delete_feature(DOC_ID, WS_ID, ELEM_ID, fid)


async def apply_checked(client: OnshapeClient, name: str, payload: dict) -> str:
    res = await apply_feature_and_check(client, DOC_ID, WS_ID, ELEM_ID, payload)
    print(f"[{res.status:7s}] {name:44s} -> id={res.feature_id} err={res.error_message}")
    if not res.ok:
        raise RuntimeError(f"Feature {name} failed: {res.status} - {res.error_message}")
    return res.feature_id


def add_polygon(sk: SketchBuilder, pts: list[tuple[float, float]], prefix: str = "p") -> None:
    n = len(pts)
    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        sk.add_entity_spec({"type": "line", "id": f"{prefix}_{i}", "start": [p1[0], p1[1]], "end": [p2[0], p2[1]]})
    for i in range(n):
        nxt = (i + 1) % n
        sk.add_constraint_spec({"type": "COINCIDENT", "entities": [f"{prefix}_{i}.end", f"{prefix}_{nxt}.start"]})


async def find_plane_face(
    em: EntityManager,
    axis: str,
    target_mm: float,
    coord_idx: int = 2,
    tol: float = 1.0,
) -> str:
    listing = await em.list_entities(DOC_ID, WS_ID, ELEM_ID, geometry_type="PLANE", outward_axis=axis, kinds=["faces"])
    best_id, best_err = None, 1e9
    for body in listing.get("bodies", []):
        for f in body.get("faces", []):
            orig = f.get("origin")
            if orig:
                err = abs(orig[coord_idx] * 1000.0 - target_mm)
                if err <= tol and err < best_err:
                    best_err = err
                    best_id = f["id"]
    if best_id:
        return best_id
    raise RuntimeError(f"Could not find {axis} face near coord[{coord_idx}]={target_mm} mm")


async def main() -> None:
    creds = OnshapeCredentials(
        access_key=os.environ["ONSHAPE_ACCESS_KEY"],
        secret_key=os.environ["ONSHAPE_SECRET_KEY"],
    )
    async with OnshapeClient(creds) as client:
        psm = PartStudioManager(client)
        em = EntityManager(client)
        await clear_existing_features(psm)

        top_id = await psm.get_plane_id(DOC_ID, WS_ID, ELEM_ID, "Top")
        right_id = await psm.get_plane_id(DOC_ID, WS_ID, ELEM_ID, "Right")
        front_id = await psm.get_plane_id(DOC_ID, WS_ID, ELEM_ID, "Front")

        # ------------------------------------------------------------------
        # 1. Cast Base Footprint (6-sided faceted front matching IMG_0356)
        #    Z = 0 .. #base_height (50 mm), Y = -53 (front) .. +128 (rear), X = -85 .. +85
        # ------------------------------------------------------------------
        sk_base = SketchBuilder(name="Cast Base Footprint Sketch", plane=SketchPlane.TOP, plane_id=top_id)
        base_pts = [
            (-85, 128),
            (85, 128),
            (85, -18),
            (66, -53),
            (-66, -53),
            (-85, -18),
        ]
        add_polygon(sk_base, base_pts, "base")
        sk_base_id = await apply_checked(client, "Cast Base Footprint Sketch", sk_base.build())

        ex_base = ExtrudeBuilder(
            name="Cast Base Extrude",
            sketch_feature_id=sk_base_id,
            depth=50,
            operation_type=ExtrudeType.NEW,
        )
        ex_base.set_depth(50, "base_height")
        await apply_checked(client, "Cast Base Extrude", ex_base.build())

        # Chamfer upper front/side edges of Base to create the sloped cast deck (IMG_0355 & IMG_0356)
        edges_top = await em.list_entities(DOC_ID, WS_ID, ELEM_ID, geometry_type="LINE", at_z_mm=50.0, at_z_tol_mm=0.8, kinds=["edges"])
        chamfer_edge_ids = []
        for b in edges_top.get("bodies", []):
            for e in b.get("edges", []):
                mid = e.get("midpoint") or [0, 0, 0]
                # Chamfer all top perimeter edges EXCEPT the rear edge (Y=128) where the vertical neck rises flush!
                if mid[1] * 1000.0 < 120.0:
                    chamfer_edge_ids.append(e["id"])
        if chamfer_edge_ids:
            ch_base = ChamferBuilder(name="Base Upper Deck Slope Chamfer", distance="12 mm")
            for eid in chamfer_edge_ids:
                ch_base.add_edge(eid)
            await apply_checked(client, "Base Upper Deck Slope Chamfer", ch_base.build())

        # 2. 4 Rubber Feet on Bottom Face (Z = 0 .. -6 mm)
        bot_base_face = await find_plane_face(em, "-Z", 0.0)
        sk_feet = SketchBuilder(name="Rubber Feet Sketch", plane_id=bot_base_face)
        # Note: -Z face has sketch-x = +X, sketch-y = -Y
        for fx, fy in [(-64, -108), (64, -108), (-54, 34), (54, 34)]:
            sk_feet.add_circle((fx, fy), radius=11.0)
        sk_feet_id = await apply_checked(client, "Rubber Feet Sketch", sk_feet.build())

        ex_feet = ExtrudeBuilder(
            name="Rubber Feet Extrude",
            sketch_feature_id=sk_feet_id,
            depth="6 mm",
            operation_type=ExtrudeType.ADD,
        )
        await apply_checked(client, "Rubber Feet Extrude", ex_feet.build())

        # 3. Right-Side Power Rocker Switch Boss (seen in IMG_0355 & IMG_0360)
        right_base_face = await find_plane_face(em, "+X", 85.0, coord_idx=0)
        sk_sw = SketchBuilder(name="Power Switch Boss Sketch", plane_id=right_base_face)
        # Check +X face sketch axes: sketch-x = +Y, sketch-y = +Z!
        sk_sw.add_rectangle((74, 22), (98, 34))
        sk_sw_id = await apply_checked(client, "Power Switch Boss Sketch", sk_sw.build())

        ex_sw = ExtrudeBuilder(
            name="Power Switch Boss Extrude",
            sketch_feature_id=sk_sw_id,
            depth="3.5 mm",
            operation_type=ExtrudeType.ADD,
        )
        await apply_checked(client, "Power Switch Boss Extrude", ex_sw.build())

        # ------------------------------------------------------------------
        # 4. Base Illuminator / Collector Lens Housing (Z = 50 .. 88 mm at X=0, Y=0)
        # ------------------------------------------------------------------
        top_base_face = await find_plane_face(em, "+Z", 50.0)
        sk_illum = SketchBuilder(name="Base Illuminator Barrel Sketch", plane_id=top_base_face)
        sk_illum.add_circle((0, 0), radius=29.0)
        sk_illum_id = await apply_checked(client, "Base Illuminator Barrel Sketch", sk_illum.build())

        ex_illum = ExtrudeBuilder(
            name="Base Illuminator Barrel Extrude",
            sketch_feature_id=sk_illum_id,
            depth="36 mm",
            operation_type=ExtrudeType.ADD,
        )
        await apply_checked(client, "Base Illuminator Barrel Extrude", ex_illum.build())

        # Ribbed cooling fins on illuminator (iconic horizontal rings in IMG_0355 & IMG_0356)
        sk_fins = SketchBuilder(name="Illuminator Fin Rings Profile", plane=SketchPlane.RIGHT, plane_id=right_id)
        # Simple concentric fin collars via Top-parallel face at Z=86 downward? Even cleaner:
        # Extrude 3 fin discs at Z=58..62, 66..70, 74..78 using Right-plane? Wait: circles need XY plane!
        # Let's add a crisp stepped collector lens rim on top of the illuminator (Z = 86 .. 91 mm)!
        illum_top_face = await find_plane_face(em, "+Z", 86.0)
        sk_lens = SketchBuilder(name="Illuminator Lens Rim Sketch", plane_id=illum_top_face)
        sk_lens.add_circle((0, 0), radius=32.0)
        sk_lens.add_circle((0, 0), radius=21.0)
        sk_lens_id = await apply_checked(client, "Illuminator Lens Rim Sketch", sk_lens.build())

        ex_lens = ExtrudeBuilder(
            name="Illuminator Lens Rim Extrude",
            sketch_feature_id=sk_lens_id,
            depth="5 mm",
            operation_type=ExtrudeType.ADD,
        )
        await apply_checked(client, "Illuminator Lens Rim Extrude", ex_lens.build())

        # ------------------------------------------------------------------
        # 5. BASE OF THE NECK — Vertical Column (PRIORITY EDITABLE TARGET!)
        #    Driven by #neck_width (56 mm), #neck_depth (60 mm), #neck_base_height (122 mm)
        #    Spans X = [-28, +28], Y = [+68, +128], Z = 50 .. 172 mm
        # ------------------------------------------------------------------
        top_base_face2 = await find_plane_face(em, "+Z", 50.0)
        sk_neck = SketchBuilder(name="Neck Base Column Sketch", plane_id=top_base_face2)
        sk_neck.add_rectangle((-28, 68), (28, 128), variable_width="neck_width", variable_height="neck_depth")
        sk_neck_id = await apply_checked(client, "Neck Base Column Sketch", sk_neck.build())

        ex_neck = ExtrudeBuilder(
            name="Neck Base Column Extrude",
            sketch_feature_id=sk_neck_id,
            depth=122,
            operation_type=ExtrudeType.ADD,
        )
        ex_neck.set_depth(122, "neck_base_height")
        await apply_checked(client, "Neck Base Column Extrude", ex_neck.build())

        # Focus Shaft Bore through Neck Base at (Y = +98 mm, Z = +96 mm above base bottom = 102 mm above feet)
        sk_nbore = SketchBuilder(name="Neck Focus Shaft Bore Sketch", plane=SketchPlane.RIGHT, plane_id=right_id)
        sk_nbore.add_circle((98, 96), radius=7.25)
        sk_nbore_id = await apply_checked(client, "Neck Focus Shaft Bore Sketch", sk_nbore.build())

        ex_nbore = ExtrudeBuilder(
            name="Neck Focus Shaft Bore Cut",
            sketch_feature_id=sk_nbore_id,
            depth="80 mm",
            operation_type=ExtrudeType.REMOVE,
            end_type=ExtrudeEndType.SYMMETRIC,
        )
        await apply_checked(client, "Neck Focus Shaft Bore Cut", ex_nbore.build())

        # ------------------------------------------------------------------
        # 6. Z-Axis Stage Dovetail Carrier Block on Front of Neck (Y = +38 .. +68 mm, Z = 60 .. 152 mm)
        # ------------------------------------------------------------------
        neck_front_face = await find_plane_face(em, "-Y", 68.0, coord_idx=1)
        sk_zguide = SketchBuilder(name="Z-Focus Guide Carrier Sketch", plane_id=neck_front_face)
        # On -Y face: sketch-x = +X, sketch-y = +Z!
        sk_zguide.add_rectangle((-24, 60), (24, 150))
        sk_zguide_id = await apply_checked(client, "Z-Focus Guide Carrier Sketch", sk_zguide.build())

        ex_zguide = ExtrudeBuilder(
            name="Z-Focus Guide Carrier Extrude",
            sketch_feature_id=sk_zguide_id,
            depth=30,
            operation_type=ExtrudeType.ADD,
        )
        ex_zguide.set_depth(30, "z_guide_depth")
        await apply_checked(client, "Z-Focus Guide Carrier Extrude", ex_zguide.build())

        # ------------------------------------------------------------------
        # 7. Slanted Upper C-Arm (Right-plane side profile extruded SYMMETRIC 38 mm)
        # ------------------------------------------------------------------
        sk_arm = SketchBuilder(name="Upper Slanted C-Arm Sketch", plane=SketchPlane.RIGHT, plane_id=right_id)
        # Right plane: sketch-x = +Y (rear), sketch-y = +Z (up)
        arm_pts = [
            (72, 166),
            (128, 166),
            (128, 174),
            (34, 244),
            (-8, 244),
            (-8, 226),
        ]
        add_polygon(sk_arm, arm_pts, "arm")
        sk_arm_id = await apply_checked(client, "Upper Slanted C-Arm Sketch", sk_arm.build())

        ex_arm = ExtrudeBuilder(
            name="Upper Slanted C-Arm Extrude",
            sketch_feature_id=sk_arm_id,
            depth="38 mm",
            operation_type=ExtrudeType.ADD,
            end_type=ExtrudeEndType.SYMMETRIC,
        )
        await apply_checked(client, "Upper Slanted C-Arm Extrude", ex_arm.build())

        # ------------------------------------------------------------------
        # 8. Nosepiece Dome, Revolving Turret & Objective Lenses
        # ------------------------------------------------------------------
        arm_top_face = await find_plane_face(em, "+Z", 244.0)
        sk_dome = SketchBuilder(name="Nosepiece Dome Sketch", plane_id=arm_top_face)
        sk_dome.add_circle((6, 0), radius=29.0)  # Wait: check sketch-x / sketch-y on +Z face: (+X, +Y) -> (0, 6)!
        # Let's fix before building: on +Z face, sketch-x = +X, sketch-y = +Y, so optical center is (0, 6)!
        sk_dome.entities.clear()
        sk_dome.add_circle((0, 6), radius=29.0)
        sk_dome_id = await apply_checked(client, "Nosepiece Dome Sketch", sk_dome.build())

        ex_dome = ExtrudeBuilder(
            name="Nosepiece Dome Extrude",
            sketch_feature_id=sk_dome_id,
            depth="26 mm",
            operation_type=ExtrudeType.ADD,
            opposite_direction=True,  # downward Z = 244 .. 218 mm
        )
        await apply_checked(client, "Nosepiece Dome Extrude", ex_dome.build())

        # Revolving Turret Disk (Ø64 mm, Z = 218 .. 209 mm)
        dome_bot_face = await find_plane_face(em, "-Z", 218.0)
        sk_turret = SketchBuilder(name="Objective Turret Disk Sketch", plane_id=dome_bot_face)
        # On -Z face: sketch-x = +X, sketch-y = -Y -> world (0, +4) is (0, -4)
        sk_turret.add_circle((0, -4), radius=32.0)
        sk_turret_id = await apply_checked(client, "Objective Turret Disk Sketch", sk_turret.build())

        ex_turret = ExtrudeBuilder(
            name="Objective Turret Disk Extrude",
            sketch_feature_id=sk_turret_id,
            depth="9 mm",
            operation_type=ExtrudeType.ADD,
        )
        await apply_checked(client, "Objective Turret Disk Extrude", ex_turret.build())

        # Active Vertical Objective Barrel (at X=0, Y=0, Z = 209 .. 168 mm -> 16 mm working distance above Z=152 stage!)
        turret_bot_face = await find_plane_face(em, "-Z", 209.0)
        sk_obj1 = SketchBuilder(name="Active Objective Upper Barrel Sketch", plane_id=turret_bot_face)
        sk_obj1.add_circle((0, 0), radius=11.5)
        # Plus two flanking objective mounts on the turret ring for authentic 4-position turret look
        sk_obj1.add_circle((-18, 10), radius=10.5)
        sk_obj1.add_circle((18, 10), radius=10.5)
        sk_obj1_id = await apply_checked(client, "Active Objective Upper Barrel Sketch", sk_obj1.build())

        ex_obj1 = ExtrudeBuilder(
            name="Objective Upper Barrels Extrude",
            sketch_feature_id=sk_obj1_id,
            depth="27 mm",
            operation_type=ExtrudeType.ADD,
        )
        await apply_checked(client, "Objective Upper Barrels Extrude", ex_obj1.build())

        # Stepped tip on active central objective (Z = 182 .. 168 mm)
        obj_bot_face = await find_plane_face(em, "-Z", 182.0)
        sk_obj_tip = SketchBuilder(name="Active Objective Nose Tip Sketch", plane_id=obj_bot_face)
        sk_obj_tip.add_circle((0, 0), radius=7.5)
        sk_obj_tip_id = await apply_checked(client, "Active Objective Nose Tip Sketch", sk_obj_tip.build())

        ex_obj_tip = ExtrudeBuilder(
            name="Active Objective Nose Tip Extrude",
            sketch_feature_id=sk_obj_tip_id,
            depth="14 mm",
            operation_type=ExtrudeType.ADD,
        )
        await apply_checked(client, "Active Objective Nose Tip Extrude", ex_obj_tip.build())

        # ------------------------------------------------------------------
        # 9. Trinocular Head Collar & Sculpted Prism Housing (Z = 244 .. 288 mm)
        # ------------------------------------------------------------------
        arm_top_face2 = await find_plane_face(em, "+Z", 244.0)
        sk_hcol = SketchBuilder(name="Head Rotation Collar Sketch", plane_id=arm_top_face2)
        sk_hcol.add_circle((0, 6), radius=33.0)
        sk_hcol_id = await apply_checked(client, "Head Rotation Collar Sketch", sk_hcol.build())

        ex_hcol = ExtrudeBuilder(
            name="Head Rotation Collar Extrude",
            sketch_feature_id=sk_hcol_id,
            depth="7 mm",
            operation_type=ExtrudeType.ADD,
        )
        await apply_checked(client, "Head Rotation Collar Extrude", ex_hcol.build())

        # Sculpted White Trinocular Prism Body on Right plane (SYMMETRIC 80 mm)
        sk_head = SketchBuilder(name="Trinocular Head Prism Body Sketch", plane=SketchPlane.RIGHT, plane_id=right_id)
        # Front face tilted at 60 deg from horizontal so its outward normal points forward (-Y) & up (+Z) at 30 deg!
        # Check normal: vector from (-34, 251) to (-14, 285.64): dx = +20, dy = +34.64 (60 deg above +Y),
        # so outward normal to the left/up is (-34.64, +20) = (-cos 30°, +sin 30°) -> EXACTLY 30° inclined eyepieces!!
        head_pts = [
            (-34.0, 251.0),
            (42.0, 251.0),
            (42.0, 274.0),
            (22.0, 288.0),
            (-12.66, 288.0),
        ]
        add_polygon(sk_head, head_pts, "head")
        sk_head_id = await apply_checked(client, "Trinocular Head Prism Body Sketch", sk_head.build())

        ex_head = ExtrudeBuilder(
            name="Trinocular Head Prism Body Extrude",
            sketch_feature_id=sk_head_id,
            depth="80 mm",
            operation_type=ExtrudeType.ADD,
            end_type=ExtrudeEndType.SYMMETRIC,
        )
        await apply_checked(client, "Trinocular Head Prism Body Extrude", ex_head.build())

        # ------------------------------------------------------------------
        # 10. Vertical Trinocular Camera Port & C-Mount Tube (Z = 288 .. 396 mm)
        # ------------------------------------------------------------------
        head_top_face = await find_plane_face(em, "+Z", 288.0)
        sk_trino1 = SketchBuilder(name="Trinocular Port Base Collar Sketch", plane_id=head_top_face)
        sk_trino1.add_circle((0, 6), radius=17.5)
        sk_trino1_id = await apply_checked(client, "Trinocular Port Base Collar Sketch", sk_trino1.build())

        ex_trino1 = ExtrudeBuilder(
            name="Trinocular Port Base Collar Extrude",
            sketch_feature_id=sk_trino1_id,
            depth="22 mm",
            operation_type=ExtrudeType.ADD,
        )
        await apply_checked(client, "Trinocular Port Base Collar Extrude", ex_trino1.build())

        trino1_top = await find_plane_face(em, "+Z", 310.0)
        sk_trino2 = SketchBuilder(name="Camera Focus Barrel Sketch", plane_id=trino1_top)
        sk_trino2.add_circle((0, 6), radius=19.0)
        sk_trino2_id = await apply_checked(client, "Camera Focus Barrel Sketch", sk_trino2.build())

        ex_trino2 = ExtrudeBuilder(
            name="Camera Focus Barrel Extrude",
            sketch_feature_id=sk_trino2_id,
            depth="46 mm",
            operation_type=ExtrudeType.ADD,
        )
        await apply_checked(client, "Camera Focus Barrel Extrude", ex_trino2.build())

        trino2_top = await find_plane_face(em, "+Z", 356.0)
        sk_trino3 = SketchBuilder(name="Camera Upper C-Mount Tube Sketch", plane_id=trino2_top)
        sk_trino3.add_circle((0, 6), radius=15.0)
        sk_trino3_id = await apply_checked(client, "Camera Upper C-Mount Tube Sketch", sk_trino3.build())

        ex_trino3 = ExtrudeBuilder(
            name="Camera Upper C-Mount Tube Extrude",
            sketch_feature_id=sk_trino3_id,
            depth="40 mm",
            operation_type=ExtrudeType.ADD,
        )
        await apply_checked(client, "Camera Upper C-Mount Tube Extrude", ex_trino3.build())

        # ------------------------------------------------------------------
        # 11. 30-Degree Inclined Siedentopf Binocular Housing & True Cylindrical Eyepieces!
        #     Find the 30-deg tilted planar front face of the Trinocular Head!
        # ------------------------------------------------------------------
        all_planes = await em.list_entities(DOC_ID, WS_ID, ELEM_ID, geometry_type="PLANE", kinds=["faces"])
        tilted_face = None
        for b in all_planes.get("bodies", []):
            for f in b.get("faces", []):
                n = f.get("outward_normal") or f.get("normal") or [0, 0, 0]
                orig = f.get("origin") or [0, 0, 0]
                # Looking for normal ~ (0, -0.866, +0.5) at Z ~ 270 mm!
                if n[1] < -0.7 and n[2] > 0.35 and orig[2] * 1000.0 > 245.0:
                    tilted_face = f
                    break
        if not tilted_face:
            raise RuntimeError("Could not find 30-deg tilted front face on Trinocular Head!")
        print("Found 30-deg tilted head face:", tilted_face["description"], "sketch_x:", tilted_face["sketch_x_world"], "sketch_y:", tilted_face["sketch_y_world"])

        # Extrude Siedentopf Binocular Bridge Housing (rounded rectangle 98 x 38 mm x 52 mm along 30-deg axis)
        # Compute local sketch coordinates of world point (0, -23.33, 269.5) relative to face sketch frame!
        # Actually inspect how Onshape defines sketch origin on a tilted face by placing a small test or using tilted_face origin:
        # Let's print tilted_face details and build Siedentopf bridge via Right-plane rectangle tilted at 30 deg (100% deterministic world coords!)
        sk_bino = SketchBuilder(name="Binocular Siedentopf Housing Sketch", plane=SketchPlane.RIGHT, plane_id=right_id)
        # Axis dir u = (-cos30, +sin30) = (-0.866025, 0.5), perp v = (0.5, 0.866025)
        # Base midpoint on tilted head face: m0 = (-23.33, 269.5). Width along v = +-18 mm, length along u = 54 mm!
        ux, uy = -math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        vx, vy = math.sin(math.radians(30.0)), math.cos(math.radians(30.0))
        m0x, m0y = -22.5, 269.0  # slight 1mm overlap into head so ADD boolean unions cleanly!
        bino_pts = [
            (m0x - 18 * vx, m0y - 18 * vy),
            (m0x + 18 * vx, m0y + 18 * vy),
            (m0x + 18 * vx + 55 * ux, m0y + 18 * vy + 55 * uy),
            (m0x - 18 * vx + 55 * ux, m0y - 18 * vy + 55 * uy),
        ]
        add_polygon(sk_bino, [(round(x, 3), round(y, 3)) for x, y in bino_pts], "bino")
        sk_bino_id = await apply_checked(client, "Binocular Siedentopf Housing Sketch", sk_bino.build())

        ex_bino = ExtrudeBuilder(
            name="Binocular Siedentopf Housing Extrude",
            sketch_feature_id=sk_bino_id,
            depth="98 mm",
            operation_type=ExtrudeType.ADD,
            end_type=ExtrudeEndType.SYMMETRIC,
        )
        await apply_checked(client, "Binocular Siedentopf Housing Extrude", ex_bino.build())

        # Now find the new outer 30-deg end face of the Siedentopf housing (around Y ~ -70 mm, Z ~ 296 mm)!
        all_planes2 = await em.list_entities(DOC_ID, WS_ID, ELEM_ID, geometry_type="PLANE", kinds=["faces"])
        bino_end_face = None
        for b in all_planes2.get("bodies", []):
            for f in b.get("faces", []):
                n = f.get("outward_normal") or f.get("normal") or [0, 0, 0]
                orig = f.get("origin") or [0, 0, 0]
                if n[1] < -0.75 and n[2] > 0.4 and orig[1] * 1000.0 < -55.0:
                    bino_end_face = f
                    break
        if not bino_end_face:
            raise RuntimeError("Could not find outer 30-deg end face of Siedentopf housing!")
        print("Found Siedentopf end face:", bino_end_face)

        # Compute exact sketch (u_s, v_s) coordinates of the face center!
        # Note: in Onshape, a sketch on a planar face puts sketch (0,0) at the projection of world Origin (0,0,0) onto that plane!
        # Let's verify using sketch_x_world & sketch_y_world from list_entities!
        sx = bino_end_face["sketch_x_world"]
        sy = bino_end_face["sketch_y_world"]
        f_orig_mm = [c * 1000.0 for c in bino_end_face["origin"]]  # midpoint of the Siedentopf end face (X=0, Y_mid, Z_mid)!
        #Projection of true center (X=0, Y_mid, Z_mid) onto sketch axes (world origin projects to (0,0)):
        # Note: bino_end_face["origin"] has X=+49mm (a corner of the face), whereas world center has X=0!
        # And bino_end_face["origin"][1], [2] is at one Y/Z edge (-70.131, 296.5) vs true midpoint of 36mm-tall face!
        # Let's compute the EXACT 3D midpoint of the Siedentopf outer end face from our polygon math:
        end_mid_y = m0x + 55.0 * ux  # -22.5 + 55*(-0.866025) = -70.131 mm
        end_mid_z = m0y + 55.0 * uy  # 269.0 + 55*(0.5) = 296.5 mm! (Exact midpoint in Y,Z already!)
        u_mid = 0.0 * sx[0] + end_mid_y * sx[1] + end_mid_z * sx[2]
        v_mid = 0.0 * sy[0] + end_mid_y * sy[1] + end_mid_z * sy[2]
        du_31 = 31.0 * sx[0]
        dv_31 = 31.0 * sy[0]

        # Fillet the 4 long side edges of the Siedentopf bridge (radius 16 mm) for rounded butterfly housing look!
        bino_edges = await em.list_entities(DOC_ID, WS_ID, ELEM_ID, geometry_type="LINE", length_range_mm=[53.0, 57.0], kinds=["edges"])
        bino_fillet_ids = []
        for b in bino_edges.get("bodies", []):
            for e in b.get("edges", []):
                mid = e.get("midpoint") or [0, 0, 0]
                if abs(abs(mid[0] * 1000.0) - 49.0) < 2.0 and mid[2] * 1000.0 > 260.0:
                    bino_fillet_ids.append(e["id"])
        if bino_fillet_ids:
            fl_bino = FilletBuilder(name="Binocular Housing Butterfly Fillet", radius="15 mm")
            for eid in bino_fillet_ids:
                fl_bino.add_edge(eid)
            await apply_checked(client, "Binocular Housing Butterfly Fillet", fl_bino.build())

        # Re-fetch outer 30-deg end face ID after fillet
        all_planes2b = await em.list_entities(DOC_ID, WS_ID, ELEM_ID, geometry_type="PLANE", kinds=["faces"])
        for b in all_planes2b.get("bodies", []):
            for f in b.get("faces", []):
                n = f.get("outward_normal") or f.get("normal") or [0, 0, 0]
                orig = f.get("origin") or [0, 0, 0]
                if n[1] < -0.75 and n[2] > 0.4 and orig[1] * 1000.0 < -55.0:
                    bino_end_face = f
                    break

        sk_eyetubes = SketchBuilder(name="Dual 30-Deg Eyepiece Barrels Sketch", plane_id=bino_end_face["id"])
        sk_eyetubes.add_circle((round(u_mid + du_31, 3), round(v_mid + dv_31, 3)), radius=15.5)
        sk_eyetubes.add_circle((round(u_mid - du_31, 3), round(v_mid - dv_31, 3)), radius=15.5)
        sk_eyetubes_id = await apply_checked(client, "Dual 30-Deg Eyepiece Barrels Sketch", sk_eyetubes.build())

        ex_eyetubes = ExtrudeBuilder(
            name="Dual 30-Deg Eyepiece Barrels Extrude",
            sketch_feature_id=sk_eyetubes_id,
            depth="46 mm",
            operation_type=ExtrudeType.ADD,
        )
        await apply_checked(client, "Dual 30-Deg Eyepiece Barrels Extrude", ex_eyetubes.build())

        # Hollow ocular bores into the eyepiece ends (Ø21 mm x 18 mm deep)
        all_planes3 = await em.list_entities(DOC_ID, WS_ID, ELEM_ID, geometry_type="PLANE", kinds=["faces"])
        eye_tip_faces = []
        for b in all_planes3.get("bodies", []):
            for f in b.get("faces", []):
                n = f.get("outward_normal") or f.get("normal") or [0, 0, 0]
                orig = f.get("origin") or [0, 0, 0]
                if n[1] < -0.75 and n[2] > 0.4 and orig[1] * 1000.0 < -95.0:
                    eye_tip_faces.append(f)
        if eye_tip_faces:
            tf = eye_tip_faces[0]
            tsx, tsy = tf["sketch_x_world"], tf["sketch_y_world"]
            tu_mid = 0.0 * tsx[0] + end_mid_y * tsx[1] + end_mid_z * tsx[2]
            tv_mid = 0.0 * tsy[0] + end_mid_y * tsy[1] + end_mid_z * tsy[2]
            tdu = 31.0 * tsx[0]
            tdv = 31.0 * tsy[0]
            sk_bore_eye = SketchBuilder(name="Eyepiece Ocular Bore Sketch", plane_id=tf["id"])
            sk_bore_eye.add_circle((round(tu_mid + tdu, 3), round(tv_mid + tdv, 3)), radius=10.5)
            sk_bore_eye.add_circle((round(tu_mid - tdu, 3), round(tv_mid - tdv, 3)), radius=10.5)
            sk_bore_eye_id = await apply_checked(client, "Eyepiece Ocular Bore Sketch", sk_bore_eye.build())

            ex_bore_eye = ExtrudeBuilder(
                name="Eyepiece Ocular Bore Cut",
                sketch_feature_id=sk_bore_eye_id,
                depth="18 mm",
                operation_type=ExtrudeType.REMOVE,
                opposite_direction=True,
            )
            await apply_checked(client, "Eyepiece Ocular Bore Cut", ex_bore_eye.build())


if __name__ == "__main__":
    asyncio.run(main())
