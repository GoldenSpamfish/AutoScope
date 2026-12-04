"""Build high-fidelity, multi-part, realistically colored, 100% NATIVE Onshape
feature tree for 'Frame & Neck v2' strictly following microscope_spec.json.
"""

from __future__ import annotations

import asyncio
import math
import os
import sys
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv(r"c:\Code\Microscope\tools\onshape-mcp\.env")

from loguru import logger

logger.remove()

from onshape_mcp.api.client import OnshapeClient, OnshapeCredentials
from onshape_mcp.builders.offset_plane import OffsetPlaneBuilder
from onshape_mcp.builders.sketch import SketchBuilder, SketchPlane

import scripts.cad_helpers as H

ELEM_ID = "509bba58860e1eb08cf2aa92"  # Frame & Neck v2


# ---------------------------------------------------------------------------
# Lean Native Feature & Geometry Helpers
# ---------------------------------------------------------------------------

def apply_sketch_constraints(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Attach the verified full geometric & dimensional constraint set from
    scripts.constrain_frame_v2 to any BTMSketch-151 feature payload so fresh
    re-builds are 100% constrained and dimensioned automatically."""
    feat = payload.get("feature")
    if isinstance(feat, dict) and feat.get("btType") == "BTMSketch-151":
        from scripts.constrain_frame_v2 import build_constraints_for_sketch

        new_ents, new_csts = build_constraints_for_sketch(feat)
        feat["entities"] = new_ents
        feat["constraints"] = new_csts
    return payload


async def post_feature_constrained(
    client: OnshapeClient,
    elem_id: str,
    label: str,
    payload: Dict[str, Any],
) -> str:
    """Drop-in wrapper around H.post_feature_lean that fully constrains every
    BTMSketch-151 payload before posting."""
    return await H.post_feature_lean(client, elem_id, label, apply_sketch_constraints(payload))


def sketch_on_cplane(sk: SketchBuilder, cplane_fid: str) -> Dict[str, Any]:
    """Attach a SketchBuilder to a construction plane created by feature `cplane_fid`."""
    payload = sk.build(plane_id="DUMMY")
    payload["feature"]["parameters"][0]["queries"] = [
        {
            "btType": "BTMIndividualQuery-138",
            "queryString": f'query = qCreatedBy(id + "{cplane_fid}", EntityType.FACE);',
            "deterministicIds": [],
        }
    ]
    return payload


def build_line_angle_cplane(
    name: str,
    ref_plane_cplane_fid: str,
    line_sketch_fid: str,
    line_entity_id: str,
    angle_deg: float,
    opposite_direction: bool = False,
) -> Dict[str, Any]:
    """Native Onshape cPlane (LINE_ANGLE) rotating a plane around a sketch line."""
    return {
        "btType": "BTFeatureDefinitionCall-1406",
        "feature": {
            "btType": "BTMFeature-134",
            "featureType": "cPlane",
            "name": name,
            "suppressed": False,
            "namespace": "",
            "parameters": [
                {
                    "btType": "BTMParameterEnum-145",
                    "namespace": "",
                    "enumName": "CPlaneType",
                    "value": "LINE_ANGLE",
                    "parameterId": "cplaneType",
                    "parameterName": "",
                    "libraryRelationType": "NONE",
                },
                {
                    "btType": "BTMParameterQueryList-148",
                    "queries": [
                        {
                            "btType": "BTMIndividualQuery-138",
                            "queryString": f'query = qCreatedBy(id + "{ref_plane_cplane_fid}", EntityType.FACE);',
                            "deterministicIds": [],
                        },
                        {
                            "btType": "BTMIndividualQuery-138",
                            "queryString": f'query = sketchEntityQuery(id + "{line_sketch_fid}", EntityType.EDGE, "{line_entity_id}");',
                            "deterministicIds": [],
                        },
                    ],
                    "parameterId": "entities",
                    "parameterName": "",
                    "libraryRelationType": "NONE",
                },
                {
                    "btType": "BTMParameterQuantity-147",
                    "isInteger": False,
                    "value": math.radians(abs(angle_deg)),
                    "units": "",
                    "expression": f"{abs(angle_deg):.4f} deg",
                    "parameterId": "angle",
                    "parameterName": "",
                    "libraryRelationType": "NONE",
                },
                {
                    "btType": "BTMParameterBoolean-144",
                    "value": opposite_direction,
                    "parameterId": "oppositeDirection",
                    "parameterName": "",
                    "libraryRelationType": "NONE",
                },
            ],
        },
    }


def add_closed_loop(sk: SketchBuilder, entities: List[Dict[str, Any]]) -> None:
    """Add an ordered list of connected line/arc entity specs and close with COINCIDENT constraints."""
    for ent in entities:
        sk.add_entity_spec(ent)
    n = len(entities)
    for i in range(n):
        cur_id = entities[i]["id"]
        nxt_id = entities[(i + 1) % n]["id"]
        sk.add_constraint_spec({
            "type": "COINCIDENT",
            "entities": [f"{cur_id}.end", f"{nxt_id}.start"],
        })


def rev_pts_in_frame(
    origin_2d: Tuple[float, float],
    axis_2d: Tuple[float, float],
    rad_2d: Tuple[float, float],
    sr_pairs: List[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    """Convert (s_along_axis, r_radial) profile coordinates into 2D sketch (u, v)."""
    ou, ov = origin_2d
    au, av = axis_2d
    ru, rv = rad_2d
    return [(round(ou + s * au + r * ru, 4), round(ov + s * av + r * rv, 4)) for s, r in sr_pairs]


def make_revolve_sketch_polygon(
    sk: SketchBuilder,
    pts: List[Tuple[float, float]],
    prefix: str,
) -> str:
    """Add a closed revolve half-profile where the LAST edge (pts[-1] -> pts[0]) lies on the axis.
    Returns the entityId of that axis edge.
    """
    H.add_polygon(sk, pts, prefix)
    return f"{prefix}_{len(pts) - 1}"


def body_bbox_mm(body: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    """Compute tight (xmin, xmax, ymin, ymax, zmin, zmax) in mm from bodydetails vertices & edge geometry."""
    xs: List[float] = []
    ys: List[float] = []
    zs: List[float] = []
    for v in body.get("vertices", []):
        p = v.get("point") or {}
        xs.append(p.get("x", 0.0) * 1000.0)
        ys.append(p.get("y", 0.0) * 1000.0)
        zs.append(p.get("z", 0.0) * 1000.0)
    for e in body.get("edges", []):
        g = e.get("geometry") or {}
        for k in ("startPoint", "endPoint", "midPoint"):
            if k in g:
                xs.append(g[k]["x"] * 1000.0)
                ys.append(g[k]["y"] * 1000.0)
                zs.append(g[k]["z"] * 1000.0)
        c = e.get("curve") or {}
        if c.get("type") == "CIRCLE" and "origin" in c and "radius" in c:
            r = c["radius"] * 1000.0
            o = c["origin"]
            ox, oy, oz = o["x"] * 1000.0, o["y"] * 1000.0, o["z"] * 1000.0
            n = c.get("normal") or {"x": 0, "y": 0, "z": 1}
            nx, ny, nz = n.get("x", 0.0), n.get("y", 0.0), n.get("z", 0.0)
            xs.extend([ox - r * math.sqrt(max(0.0, 1.0 - nx * nx)), ox + r * math.sqrt(max(0.0, 1.0 - nx * nx))])
            ys.extend([oy - r * math.sqrt(max(0.0, 1.0 - ny * ny)), oy + r * math.sqrt(max(0.0, 1.0 - ny * ny))])
            zs.extend([oz - r * math.sqrt(max(0.0, 1.0 - nz * nz)), oz + r * math.sqrt(max(0.0, 1.0 - nz * nz))])
    if not xs:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


def new_bodies_since(bd: Dict[str, Any], seen: set[str]) -> List[Dict[str, Any]]:
    out = []
    for b in bd.get("bodies", []):
        if b["id"] not in seen:
            out.append(b)
    return out


async def build_multicolor_objective(
    client: OnshapeClient,
    label: str,
    plane_ref: str,
    is_cplane: bool,
    origin_2d: Tuple[float, float],
    axis_2d: Tuple[float, float],
    rad_2d: Tuple[float, float],
    length_mm: float,
    collar_end_mm: float,
    band_end_mm: float,
    barrel_end_mm: float,
    r_collar: float,
    r_barrel: float,
    r_tip: float,
    band_rgb: Dict[str, int],
    band_color_name: str,
) -> List[Tuple[str, Dict[str, int]]]:
    """Build 4 crisp native Revolve zones for a multi-color microscope objective:
    (1) Silver upper collar, (2) Color-coded magnification band,
    (3) Matte-black barrel, (4) Tapered silver nose cone.
    Returns expected [(part_name, rgb), ...] in creation order.
    """
    zones = [
        (
            f"{label} Silver Collar",
            H.COLOR_CHROME_SILVER,
            [
                (-4.0, 0.0),
                (-4.0, r_collar - 0.8),
                (-0.5, r_collar - 0.8),
                (0.0, r_collar),
                (collar_end_mm - 0.8, r_collar),
                (collar_end_mm, r_barrel + 0.1),
                (collar_end_mm, 0.0),
            ],
        ),
        (
            f"{label} {band_color_name} Band",
            band_rgb,
            [
                (collar_end_mm, 0.0),
                (collar_end_mm, r_barrel + 0.12),
                (band_end_mm, r_barrel + 0.12),
                (band_end_mm, 0.0),
            ],
        ),
        (
            f"{label} Black Barrel",
            H.COLOR_MATTE_BLACK,
            [
                (band_end_mm, 0.0),
                (band_end_mm, r_barrel),
                (barrel_end_mm - 0.8, r_barrel),
                (barrel_end_mm, r_barrel - 0.7),
                (barrel_end_mm, 0.0),
            ],
        ),
        (
            f"{label} Silver Nose Cone",
            H.COLOR_CHROME_SILVER,
            [
                (barrel_end_mm, 0.0),
                (barrel_end_mm, r_barrel - 0.75),
                (barrel_end_mm + 2.0, r_barrel - 1.2),
                (length_mm - 1.0, r_tip + 0.6),
                (length_mm, r_tip),
                (length_mm, max(2.2, r_tip - 1.6)),
                (length_mm - 1.2, max(2.2, r_tip - 1.6)),
                (length_mm - 1.2, 0.0),
            ],
        ),
    ]

    created_meta: List[Tuple[str, Dict[str, int]]] = []
    for idx, (zname, rgb, sr) in enumerate(zones):
        sk = SketchBuilder(name=f"{zname} Sketch", plane=SketchPlane.RIGHT, plane_id=plane_ref)
        pts = rev_pts_in_frame(origin_2d, axis_2d, rad_2d, sr)
        axis_id = make_revolve_sketch_polygon(sk, pts, f"o{idx}")
        sk_payload = sketch_on_cplane(sk, plane_ref) if is_cplane else sk.build()
        sk_fid = await post_feature_constrained(client, ELEM_ID, f"{zname} Sketch", sk_payload)
        await post_feature_constrained(
            client,
            ELEM_ID,
            f"{zname} Revolve",
            H.build_revolve(f"{zname} Revolve", sk_fid, axis_id, operation_type="NEW"),
        )
        created_meta.append((zname, rgb))
    return created_meta


async def style_part_safe(
    client: OnshapeClient, elem_id: str, part_id: str, name: str, rgb: Dict[str, int]
) -> None:
    """URL-encode part_id (some deterministic IDs contain '+', e.g. 'R+CD') before styling."""
    encoded_pid = urllib.parse.quote(part_id, safe="")
    await H.style_part(client, elem_id, encoded_pid, name, rgb)


def classify_all_bodies(bd: Dict[str, Any]) -> Dict[str, Tuple[str, Dict[str, int]]]:
    """Deterministically classify and assign realistic material colors to every body in Frame & Neck v2 by 3D geometry."""
    styles: Dict[str, Tuple[str, Dict[str, int]]] = {}
    obj_groups: Dict[str, List[Tuple[float, str]]] = {"40x": [], "4x": [], "10x": [], "100x": []}

    for b in bd.get("bodies", []):
        bid = b["id"]
        x0, x1, y0, y1, z0, z1 = body_bbox_mm(b)
        cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
        wx, wy, wz = x1 - x0, y1 - y0, z1 - z0

        if z1 < 10.0:
            lr = "L" if cx < 0 else "R"
            fr = "F" if cy < 30 else "R"
            styles[bid] = (f"Rubber Foot {fr}{lr}", H.COLOR_DARK_RUBBER)
        elif z0 >= 8.5 and z1 <= 18.5:
            styles[bid] = ("Black Sub-Base Plate", H.COLOR_MATTE_BLACK)
        elif wx > 125.0 and z1 > 240.0:
            styles[bid] = ("White Main Cast Frame", H.COLOR_ENAMEL_WHITE)
        elif 248.5 <= z0 <= 250.5 and 251.5 <= z1 <= 253.5:
            styles[bid] = ("Head Swivel Collar", H.COLOR_MATTE_BLACK)
        elif 251.5 <= z0 <= 253.5 and 308.0 <= z1 <= 312.0:
            styles[bid] = ("White Trinocular Head", H.COLOR_ENAMEL_WHITE)
        elif z1 > 370.0:
            styles[bid] = ("Black 4-Stage Camera Tube", H.COLOR_MATTE_BLACK)
        elif z1 > 320.0 and abs(cx) > 20.0:
            side = "Right" if cx > 0 else "Left"
            styles[bid] = (f"Binocular Eyepiece {side}", H.COLOR_MATTE_BLACK)
        elif z0 > 270.0 and abs(cx) < 5.0 and y0 < -90.0:
            styles[bid] = ("Binocular IPD Dial", H.COLOR_MATTE_BLACK)
        elif z0 > 245.0 and abs(cx) < 5.0 and y0 > -85.0:
            styles[bid] = ("Binocular Central Bridge", H.COLOR_MATTE_BLACK)
        elif z0 > 245.0 and abs(cx) > 15.0 and y0 > -95.0:
            side = "Right" if cx > 0 else "Left"
            styles[bid] = (f"Binocular Prism Pod {side}", H.COLOR_MATTE_BLACK)
        elif 51.0 <= z0 <= 54.0 and 96.0 <= z1 <= 99.0 and abs(cx) < 5.0:
            styles[bid] = ("Illuminator Bellows", H.COLOR_MATTE_BLACK)
        elif 91.0 <= z0 <= 93.0 and 93.5 <= z1 <= 97.0 and abs(cx) < 5.0:
            styles[bid] = ("Collector Lens (Frosted)", H.COLOR_GLASS_FROSTED)
        elif cx > 35.0 and 45.0 <= z0 <= 52.0 and z1 < 60.0:
            styles[bid] = ("Power Rocker Switch", H.COLOR_MATTE_BLACK)
        elif cx < -35.0 and 45.0 <= z0 <= 64.0 and z1 < 70.0:
            if z0 > 58.0:
                styles[bid] = ("Dimmer Red Cap", H.COLOR_RED_CAP)
            else:
                styles[bid] = ("Dimmer Knob Body", H.COLOR_MATTE_BLACK)
        elif y1 > 115.0 and z1 < 45.0:
            styles[bid] = ("Rear DC Power Jack", H.COLOR_MATTE_BLACK)
        elif y0 > 64.0 and z0 > 150.0 and z1 < 175.0:
            styles[bid] = ("Z-Stop Thumbscrew", H.COLOR_MATTE_BLACK)
        elif 60.0 <= z0 <= 66.0 and 145.0 <= z1 <= 150.0:
            styles[bid] = ("Black Z-Carrier Column", H.COLOR_MATTE_BLACK)
        elif 22.0 <= x0 <= 25.0 and x1 <= 29.0 and 90.0 <= z0 <= 96.0:
            styles[bid] = ("Right Chrome Tension Screw", H.COLOR_CHROME_SILVER)
        elif wx > 65.0 and 185.0 <= z0 <= 225.0:
            styles[bid] = ("Turret Silver Disk", H.COLOR_CHROME_SILVER)
        elif 54.0 <= wx <= 62.0 and 195.0 <= z0 <= 235.0:
            styles[bid] = ("Turret Upper Black Ring", H.COLOR_MATTE_BLACK)
        else:
            # One of the 16 multi-color objective bodies!
            if cx > 10.0:
                obj_groups["10x"].append((cz, bid))
            elif cx < -10.0:
                obj_groups["100x"].append((cz, bid))
            elif cy < -12.0:
                obj_groups["4x"].append((cz, bid))
            else:
                obj_groups["40x"].append((cz, bid))

    obj_zone_meta = {
        "40x": ("Obj 40x", H.COLOR_OBJ_BLUE, "Blue"),
        "4x": ("Obj 4x", H.COLOR_OBJ_RED, "Red"),
        "10x": ("Obj 10x", H.COLOR_OBJ_YELLOW, "Yellow"),
        "100x": ("Obj 100x", H.COLOR_ENAMEL_WHITE, "White"),
    }
    for key, (lbl, band_rgb, band_name) in obj_zone_meta.items():
        ordered = sorted(obj_groups[key], key=lambda item: -item[0])
        zone_defs = [
            (f"{lbl} Silver Collar", H.COLOR_CHROME_SILVER),
            (f"{lbl} {band_name} Band", band_rgb),
            (f"{lbl} Black Barrel", H.COLOR_MATTE_BLACK),
            (f"{lbl} Silver Nose Cone", H.COLOR_CHROME_SILVER),
        ]
        for (_, bid), (pname, rgb) in zip(ordered, zone_defs):
            styles[bid] = (pname, rgb)
    return styles


def find_mate_faces(bd: Dict[str, Any], styles: Dict[str, Tuple[str, Dict[str, int]]]) -> Dict[str, str]:
    """Identify the two key assembly mate faces on Frame & Neck v2."""
    out: Dict[str, str] = {}
    frame_bid = next((bid for bid, (nm, _) in styles.items() if nm == "White Main Cast Frame"), None)
    bellows_bid = next((bid for bid, (nm, _) in styles.items() if nm == "Illuminator Bellows"), None)
    if frame_bid:
        # Focus Shaft Revolute: +X planar side face of lower neck housing at X=+29.5 mm
        f_neck = H.find_planar_face_in_bd(
            bd,
            normal_approx=(1.0, 0.0, 0.0),
            origin_pred=lambda om, f: abs(om[0] - 29.5) < 0.8 and 50.0 < om[2] < 160.0,
            body_id=frame_bid,
        )
        out["focus_neck_plus_x_face"] = f"{f_neck['id']} (body={frame_bid}, origin={tuple(round(c,2) for c in f_neck['origin_mm'])})"
    if bellows_bid:
        # Stage Z-Focus Slider: +Z top planar rim face of Illuminator Bellows at Z=97.5 mm
        f_bel = H.find_planar_face_in_bd(
            bd,
            normal_approx=(0.0, 0.0, 1.0),
            origin_pred=lambda om, f: abs(om[2] - 97.5) < 0.5,
            body_id=bellows_bid,
        )
        out["bellows_top_z97_5_face"] = f"{f_bel['id']} (body={bellows_bid}, origin={tuple(round(c,2) for c in f_bel['origin_mm'])})"
    return out


async def clear_if_nonempty(client: OnshapeClient) -> None:
    """Check current features in 1 GET; delete any pre-existing features only if present."""
    feats = await client.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{ELEM_ID}/features")
    existing = feats.get("features") or []
    if existing:
        print(f"Clearing {len(existing)} existing features in Frame & Neck v2...")
        for f in reversed(existing):
            fid = f.get("featureId")
            if fid:
                await client.delete(
                    f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{ELEM_ID}/features/featureid/{fid}"
                )


# ---------------------------------------------------------------------------
# Main Build Pipeline
# ---------------------------------------------------------------------------

async def main() -> None:
    resume = "--resume" in sys.argv
    spec = H.load_spec()
    creds = OnshapeCredentials(
        access_key=os.environ["ONSHAPE_ACCESS_KEY"],
        secret_key=os.environ["ONSHAPE_SECRET_KEY"],
    )
    async with OnshapeClient(creds) as client:
        TOP = "JDC"
        FRONT = "JCC"
        RIGHT = "JEC"

        seen_ids: set[str] = set()
        part_styles: Dict[str, Tuple[str, Dict[str, int]]] = {}
        white_frame_id = ""
        white_head_id = ""
        wing_slope = (52.5 - 47.0) / (66.0 - 27.5)  # 5.5 / 38.5 = 0.142857 = tan(8.130 deg)

        if resume:
            print("Resuming after Black Head Swivel Collar...")
            bd = await H.get_bodydetails_raw(client, ELEM_ID)
            for b in bd.get("bodies", []):
                bid = b["id"]
                seen_ids.add(bid)
                x0, x1, y0, y1, z0, z1 = body_bbox_mm(b)
                if z1 < 10.0:
                    lr = "L" if (x0 + x1) < 0 else "R"
                    fr = "F" if (y0 + y1) < 30 else "R"
                    part_styles[bid] = (f"Rubber Foot {fr}{lr}", H.COLOR_DARK_RUBBER)
                elif z1 < 20.0:
                    part_styles[bid] = ("Black Sub-Base Plate", H.COLOR_MATTE_BLACK)
                elif z1 < 248.0:
                    white_frame_id = bid
                    part_styles[bid] = ("White Main Cast Frame", H.COLOR_ENAMEL_WHITE)
                elif z1 < 255.0:
                    part_styles[bid] = ("Head Swivel Collar", H.COLOR_MATTE_BLACK)
                else:
                    white_head_id = bid
                    part_styles[bid] = ("White Trinocular Head", H.COLOR_ENAMEL_WHITE)
            assert white_frame_id, "Resume requires White Frame to exist!"
        else:
            await clear_if_nonempty(client)

        if not resume:
            # ==================================================================
            # SECTION 1: 4 TAPERED RUBBER FEET & BLACK BEVELED SUB-BASE PLATE
            # ==================================================================
            # 1a. 4 Tapered Cylindrical Rubber Feet (Z = 0..9 mm, Ø18 top -> Ø15 bottom)
            sk_feet = SketchBuilder(name="Rubber Feet Sketch", plane=SketchPlane.TOP, plane_id=TOP)
            for fx, fy in spec["base"]["rubber_feet"]["centers_XY_mm"]:
                sk_feet.add_circle((fx, fy), radius=9.0)
            sk_feet_id = await post_feature_constrained(client, ELEM_ID, "Rubber Feet Sketch", sk_feet.build())
            foot_draft = math.degrees(math.atan(1.5 / 9.0))  # 9.462 deg inward from Ø18 down to Ø15
            await post_feature_constrained(
                client,
                ELEM_ID,
                "Rubber Feet Extrude",
                H.build_extrude(
                    "Rubber Feet Extrude",
                    sk_feet_id,
                    9.0,
                    operation_type="NEW",
                    opposite_direction=True,
                    start_offset_mm=9.0,
                    draft_angle_deg=foot_draft,
                    draft_inward=True,
                ),
            )

            # 1b. Octagonal Beveled Black Sub-Base Plate (Z = 9..18 mm, 1mm inset top, 3.5mm bottom bevel)
            sub_pts = [
                (-66.0, -45.0),
                (-27.0, -52.5),
                (27.0, -52.5),
                (66.0, -45.0),
                (66.0, 113.0),
                (27.0, 119.0),
                (-27.0, 119.0),
                (-66.0, 113.0),
            ]
            sk_sub = SketchBuilder(name="Black Sub-Base Sketch", plane=SketchPlane.TOP, plane_id=TOP)
            H.add_polygon(sk_sub, sub_pts, "sub")
            sk_sub_id = await post_feature_constrained(client, ELEM_ID, "Black Sub-Base Sketch", sk_sub.build())
            sub_draft = math.degrees(math.atan(3.5 / 9.0))  # 21.25 deg inward bevel
            await post_feature_constrained(
                client,
                ELEM_ID,
                "Black Sub-Base Extrude",
                H.build_extrude(
                    "Black Sub-Base Extrude",
                    sk_sub_id,
                    9.0,
                    operation_type="NEW",
                    opposite_direction=True,
                    start_offset_mm=18.0,
                    draft_angle_deg=sub_draft,
                    draft_inward=True,
                ),
            )

            # ==================================================================
            # SECTION 2: WHITE CROWNED CAST BASE + TWO-TIER NECK + SPHERICAL DOME
            # ==================================================================
            # 2a. Octagonal Drafted White Base Block (Z = 18..52.5 mm, 2 deg wall draft)
            base_pts = [tuple(p) for p in spec["base"]["planform_octagonal_XY_mm"]]
            sk_base = SketchBuilder(name="White Base Octagon Sketch", plane=SketchPlane.TOP, plane_id=TOP)
            H.add_polygon(sk_base, base_pts, "base")
            sk_base_id = await post_feature_constrained(client, ELEM_ID, "White Base Octagon Sketch", sk_base.build())
            await post_feature_constrained(
                client,
                ELEM_ID,
                "White Base Octagon Extrude",
                H.build_extrude(
                    "White Base Octagon Extrude",
                    sk_base_id,
                    34.5,
                    operation_type="NEW",
                    start_offset_mm=18.0,
                    draft_angle_deg=2.0,
                    draft_inward=True,
                ),
            )

            # Checkpoint bd #1: Identify feet, black sub-base, and white cast frame body IDs
            bd = await H.get_bodydetails_raw(client, ELEM_ID)
            white_frame_id = ""
            for b in new_bodies_since(bd, seen_ids):
                bid = b["id"]
                seen_ids.add(bid)
                x0, x1, y0, y1, z0, z1 = body_bbox_mm(b)
                if z1 < 10.0:
                    lr = "L" if (x0 + x1) < 0 else "R"
                    fr = "F" if (y0 + y1) < 30 else "R"
                    part_styles[bid] = (f"Rubber Foot {fr}{lr}", H.COLOR_DARK_RUBBER)
                elif z1 < 20.0:
                    part_styles[bid] = ("Black Sub-Base Plate", H.COLOR_MATTE_BLACK)
                else:
                    white_frame_id = bid
                    part_styles[bid] = ("White Main Cast Frame", H.COLOR_ENAMEL_WHITE)
            assert white_frame_id, "Failed to locate White Main Cast Frame body ID"

            # 2b. Crowned 8.13-deg Wing Deck Cuts (Front plane: u=+X, v=+Z)
            # Slope from (+-27.5, 52.5) down to (+-66.0, 47.0), extended cleanly to +-76.0
            wing_slope = (52.5 - 47.0) / (66.0 - 27.5)  # 5.5 / 38.5 = 0.142857 = tan(8.130 deg)
            z_at_76 = 52.5 - (76.0 - 27.5) * wing_slope
            sk_wings = SketchBuilder(name="Base Crowned Wing Slope Cut Sketch", plane=SketchPlane.FRONT, plane_id=FRONT)
            H.add_polygon(
                sk_wings,
                [(-27.5, 52.5), (-76.0, z_at_76), (-76.0, 62.0), (-27.5, 62.0)],
                "wl",
            )
            H.add_polygon(
                sk_wings,
                [(27.5, 52.5), (76.0, z_at_76), (76.0, 62.0), (27.5, 62.0)],
                "wr",
            )
            sk_wings_id = await post_feature_constrained(client, ELEM_ID, "Base Crowned Wing Slope Cut Sketch", sk_wings.build())
            await post_feature_constrained(
                client,
                ELEM_ID,
                "Base Crowned Wing Slope Cut",
                H.build_extrude(
                    "Base Crowned Wing Slope Cut",
                    sk_wings_id,
                    260.0,
                    operation_type="REMOVE",
                    symmetric=True,
                    scope_body_ids=[white_frame_id],
                ),
            )

            # Checkpoint bd #2: Fillet outer perimeter & vertical edges of white cast base (R2.0 mm)
            bd = await H.get_bodydetails_raw(client, ELEM_ID)
            base_fillet_edges = H.find_edges_in_bd(
                bd,
                lambda mid, p0, p1, ln, ct, e: (
                    # Exclude bottom seam at Z = 18 mm so base sits flush on black sub-base
                    not (abs(p0[2] - 18.0) < 0.8 and abs(p1[2] - 18.0) < 0.8)
                ),
                body_id=white_frame_id,
            )
            if base_fillet_edges:
                await post_feature_constrained(
                    client,
                    ELEM_ID,
                    "White Base Outer Edge Fillets",
                    H.build_fillet("White Base Outer Edge Fillets", base_fillet_edges, 2.0),
                )

            # 2c. Narrow Full-Height Rear Vertical Spine + Tapered Slanted C-Arm (#spine_width = 37 mm)
            # Right plane: u=+Y, v=+Z. Top slope 25.8 deg, bottom slope 37.9 deg.
            # Front tip extended along exact slopes to Y=18.0 so outer X=+-18.5 edges terminate cleanly INSIDE R30.5 sphere!
            top_slope = (239.0 - 197.0) / (115.5 - 28.5)
            bot_slope = (226.5 - 186.5) / (77.0 - 25.5)
            z_carm_top_18 = 239.0 + (28.5 - 18.0) * top_slope
            z_carm_bot_18 = 226.5 + (25.5 - 18.0) * bot_slope
            spine_pts = [
                (77.0, 50.5),
                (116.5, 50.5),
                (115.5, 197.0),
                (18.0, round(z_carm_top_18, 3)),
                (18.0, round(z_carm_bot_18, 3)),
                (77.0, 186.5),
            ]
            sk_spine = SketchBuilder(name="Narrow Spine and C-Arm Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
            H.add_polygon(sk_spine, spine_pts, "sp")
            sk_spine_id = await post_feature_constrained(client, ELEM_ID, "Narrow Spine and C-Arm Sketch", sk_spine.build())
            await post_feature_constrained(
                client,
                ELEM_ID,
                "Narrow Spine and C-Arm Extrude",
                H.build_extrude(
                    "Narrow Spine and C-Arm Extrude",
                    sk_spine_id,
                    37.0,
                    variable_depth="spine_width",
                    operation_type="ADD",
                    symmetric=True,
                    scope_body_ids=[white_frame_id],
                ),
            )

            # 2d. Wider Lower Neck Housing (#neck_width=59, #neck_depth=46, #neck_base_height=102.5)
            # Spans X=[-29.5, +29.5], Y=[62.0, 108.0], Z=[52.5, 155.0], stepping 8.5mm forward of spine rear!
            sk_lneck = SketchBuilder(name="Wider Lower Neck Housing Sketch", plane=SketchPlane.TOP, plane_id=TOP)
            sk_lneck.add_rectangle(
                (-29.5, 62.0),
                (29.5, 108.0),
                variable_width="neck_width",
                variable_height="neck_depth",
            )
            sk_lneck_id = await post_feature_constrained(client, ELEM_ID, "Wider Lower Neck Housing Sketch", sk_lneck.build())
            await post_feature_constrained(
                client,
                ELEM_ID,
                "Wider Lower Neck Housing Extrude",
                H.build_extrude(
                    "Wider Lower Neck Housing Extrude",
                    sk_lneck_id,
                    102.5,
                    variable_depth="neck_base_height",
                    operation_type="ADD",
                    start_offset_mm=52.5,
                    scope_body_ids=[white_frame_id],
                ),
            )

            # 2e. Coaxial Focus Shaft Through-Bore (Ø14.5 mm at Y=90.5, Z=98.0)
            sk_fbore = SketchBuilder(name="Focus Shaft Through-Bore Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
            sk_fbore.add_circle((90.5, 98.0), radius=7.25)
            sk_fbore_id = await post_feature_constrained(client, ELEM_ID, "Focus Shaft Through-Bore Sketch", sk_fbore.build())
            await post_feature_constrained(
                client,
                ELEM_ID,
                "Focus Shaft Through-Bore Cut",
                H.build_extrude(
                    "Focus Shaft Through-Bore Cut",
                    sk_fbore_id,
                    80.0,
                    operation_type="REMOVE",
                    symmetric=True,
                    scope_body_ids=[white_frame_id],
                ),
            )

            # 2f. TRUE Spherical Nosepiece Dome (Native 360-deg Revolve of true circular arc!)
            # Center = (0, 2.0, 236.5), R = 30.5 mm, flat top clip Z = 249.5 (Ø55.2), lower collar Ø42 (r=21) to Z = 212.0
            dome_cy, dome_cz, dome_r = 2.0, 236.5, 30.5
            r_collar = 21.0
            dz_bot = -math.sqrt(dome_r * dome_r - r_collar * r_collar)  # -22.119 mm -> Z = 214.381
            z_collar_join = dome_cz + dz_bot
            dz_top = 249.5 - dome_cz  # +13.0 mm
            r_top = math.sqrt(dome_r * dome_r - dz_top * dz_top)  # 27.591 mm (Ø55.18 mm)
            ang_bot = 360.0 + math.degrees(math.atan2(dz_bot, r_collar))  # 313.513 deg
            ang_top = 360.0 + math.degrees(math.atan2(dz_top, r_top))     # 385.229 deg

            sk_dome = SketchBuilder(name="Spherical Nosepiece Dome Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
            dome_loop = [
                {"type": "line", "id": "d_bot", "start": [dome_cy, 212.0], "end": [dome_cy + r_collar, 212.0]},
                {"type": "line", "id": "d_col", "start": [dome_cy + r_collar, 212.0], "end": [dome_cy + r_collar, round(z_collar_join, 4)]},
                {
                    "type": "arc",
                    "id": "d_arc",
                    "center": [dome_cy, dome_cz],
                    "radius": dome_r,
                    "start_angle": round(ang_bot, 4),
                    "end_angle": round(ang_top, 4),
                    "short_arc": True,
                },
                {"type": "line", "id": "d_top", "start": [round(dome_cy + r_top, 4), 249.5], "end": [dome_cy, 249.5]},
                {"type": "line", "id": "d_axis", "start": [dome_cy, 249.5], "end": [dome_cy, 212.0]},
            ]
            add_closed_loop(sk_dome, dome_loop)
            sk_dome_id = await post_feature_constrained(client, ELEM_ID, "Spherical Nosepiece Dome Sketch", sk_dome.build())
            await post_feature_constrained(
                client,
                ELEM_ID,
                "Spherical Nosepiece Dome Revolve",
                H.build_revolve(
                    "Spherical Nosepiece Dome Revolve",
                    sk_dome_id,
                    "d_axis",
                    operation_type="ADD",
                    scope_body_ids=[white_frame_id],
                ),
            )

            # Checkpoint bd #3: Fillet C-arm elbows (R3.0 mm) + Spine/Lower-Neck outer edges (R2.0 mm)
            bd = await H.get_bodydetails_raw(client, ELEM_ID)
            elbow_edges = H.find_edges_in_bd(
                bd,
                lambda mid, p0, p1, ln, ct, e: (
                    ct == "LINE"
                    and abs(p0[1] - p1[1]) < 0.5
                    and abs(p0[2] - p1[2]) < 0.5
                    and ln > 30.0
                    and (
                        (abs(mid[1] - 115.5) < 2.0 and abs(mid[2] - 197.0) < 2.0)
                        or (abs(mid[1] - 77.0) < 2.0 and abs(mid[2] - 186.5) < 2.0)
                    )
                ),
                body_id=white_frame_id,
            )
            if elbow_edges:
                await post_feature_constrained(
                    client,
                    ELEM_ID,
                    "C-Arm Elbow Fillets R3",
                    H.build_fillet("C-Arm Elbow Fillets R3", elbow_edges, 3.0),
                )

            bd = await H.get_bodydetails_raw(client, ELEM_ID)
            neck_outer_edges = H.find_edges_in_bd(
                bd,
                lambda mid, p0, p1, ln, ct, e: (
                    ct == "LINE"
                    and mid[2] > 55.0
                    and mid[1] > 28.0
                    and ln > 8.0
                    and (
                        # Spine & C-arm outer side edges (|X| ~ 18.5, Z > 155 or rear Y > 113)
                        (abs(abs(mid[0]) - 18.5) < 1.2 and (mid[2] > 157.0 or mid[1] > 113.0))
                        # Lower neck vertical corner edges (|X| ~ 29.5, Y ~ 62 or 108)
                        or (
                            abs(abs(mid[0]) - 29.5) < 1.2
                            and abs(p0[0] - p1[0]) < 0.5
                            and abs(p0[1] - p1[1]) < 0.5
                            and (abs(mid[1] - 62.0) < 1.2 or abs(mid[1] - 108.0) < 1.2)
                        )
                        # Lower neck top ledge outer perimeter (Z ~ 155, front Y ~ 62 or sides |X| ~ 29.5)
                        or (
                            abs(mid[2] - 155.0) < 0.8
                            and abs(p0[2] - p1[2]) < 0.5
                            and (abs(mid[1] - 62.0) < 1.2 or abs(abs(mid[0]) - 29.5) < 1.2)
                        )
                    )
                ),
                body_id=white_frame_id,
            )
            if neck_outer_edges:
                await post_feature_constrained(
                    client,
                    ELEM_ID,
                    "Neck and Spine Outer Fillets R2",
                    H.build_fillet("Neck and Spine Outer Fillets R2", neck_outer_edges, 2.0),
                )

            # ==================================================================
            # SECTION 3: BLACK HEAD SWIVEL COLLAR & WHITE TRINOCULAR HEAD + NECK
            # ==================================================================
            # 3a. Recessed Black Head Swivel Seam Collar (center (0, 2.0), Z=249.5..252.5, Ø55.0 x 3.0 mm)
            sk_swiv = SketchBuilder(name="Black Head Swivel Collar Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
            swiv_pts = [
                (2.0, 249.5),
                (29.2, 249.5),
                (29.5, 249.8),
                (29.5, 252.2),
                (29.2, 252.5),
                (2.0, 252.5),
            ]
            swiv_ax = make_revolve_sketch_polygon(sk_swiv, swiv_pts, "swiv")
            sk_swiv_id = await post_feature_constrained(client, ELEM_ID, "Black Head Swivel Collar Sketch", sk_swiv.build())
            await post_feature_constrained(
                client,
                ELEM_ID,
                "Black Head Swivel Collar Revolve",
                H.build_revolve("Black Head Swivel Collar Revolve", sk_swiv_id, swiv_ax, operation_type="NEW"),
            )

        if not white_head_id:
            # 3b. Rounded White Trinocular Prism Head (76mm bottom width, continuous downward slope from (-26.5,295) to R24 rear cheek!)
            # Rear dome arc: center (16.0, 259.5), R = 24.0 mm, 0 deg -> 75.811 deg (EXACT G1 tangent to sloped roof!)
            h_cx, h_cy, h_r = 16.0, 259.5, 24.0
            h_ang_end = 75.811
            h_arc_end_y = h_cx + h_r * math.cos(math.radians(h_ang_end))  # 21.884
            h_arc_end_z = h_cy + h_r * math.sin(math.radians(h_ang_end))  # 282.768
            sk_head = SketchBuilder(name="White Trinocular Head Profile Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
            head_loop = [
                {"type": "line", "id": "h_bot", "start": [-50.5, 252.5], "end": [40.0, 252.5]},
                {"type": "line", "id": "h_rear", "start": [40.0, 252.5], "end": [40.0, 259.5]},
                {
                    "type": "arc",
                    "id": "h_arc",
                    "center": [h_cx, h_cy],
                    "radius": h_r,
                    "start_angle": 0.0,
                    "end_angle": h_ang_end,
                    "short_arc": True,
                },
                {"type": "line", "id": "h_top", "start": [round(h_arc_end_y, 4), round(h_arc_end_z, 4)], "end": [-26.5, 295.0]},
                {"type": "line", "id": "h_front", "start": [-26.5, 295.0], "end": [-50.5, 252.5]},
            ]
            add_closed_loop(sk_head, head_loop)
            sk_head_id = await post_feature_constrained(client, ELEM_ID, "White Trinocular Head Profile Sketch", sk_head.build())
            await post_feature_constrained(
                client,
                ELEM_ID,
                "White Trinocular Head Extrude",
                H.build_extrude(
                    "White Trinocular Head Extrude",
                    sk_head_id,
                    76.0,
                    operation_type="NEW",
                    symmetric=True,
                ),
            )

            # Checkpoint bd #4: Grab swivel_collar_id (if fresh) & white_head_id
            bd = await H.get_bodydetails_raw(client, ELEM_ID)
            for b in new_bodies_since(bd, seen_ids):
                bid = b["id"]
                seen_ids.add(bid)
                _, _, _, _, _, z1 = body_bbox_mm(b)
                if z1 < 255.0:
                    part_styles[bid] = ("Head Swivel Collar", H.COLOR_MATTE_BLACK)
                else:
                    white_head_id = bid
                    part_styles[bid] = ("White Trinocular Head", H.COLOR_ENAMEL_WHITE)
            assert white_head_id, "Failed to locate White Trinocular Head body ID"

        # 3c. Drafted Side Wall Trim on White Trinocular Head (clean 8.6-deg draft cutting cleanly through Z=252.5!)
        sk_htrim = SketchBuilder(name="Trinocular Head Side Taper Cut Sketch", plane=SketchPlane.FRONT, plane_id=FRONT)
        H.add_polygon(sk_htrim, [(-37.9, 252.0), (-31.5, 295.5), (-45.0, 295.5), (-45.0, 252.0)], "hl")
        H.add_polygon(sk_htrim, [(37.9, 252.0), (31.5, 295.5), (45.0, 295.5), (45.0, 252.0)], "hr")
        sk_htrim_id = await post_feature_constrained(client, ELEM_ID, "Trinocular Head Side Taper Cut Sketch", sk_htrim.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Trinocular Head Side Taper Cut",
            H.build_extrude(
                "Trinocular Head Side Taper Cut",
                sk_htrim_id,
                140.0,
                operation_type="REMOVE",
                symmetric=True,
                scope_body_ids=[white_head_id],
            ),
        )

        # Checkpoint bd #5: Lush R11.5 mm arch fillets on complete G1-tangent left & right arch chains (rear + dome + top)!
        bd = await H.get_bodydetails_raw(client, ELEM_ID)
        head_arch_edges = H.find_edges_in_bd(
            bd,
            lambda mid, p0, p1, ln, ct, e: (
                abs(mid[0]) > 28.0
                and mid[1] > -27.0
                and not (abs(p0[2] - 252.5) < 0.6 and abs(p1[2] - 252.5) < 0.6)
                and not (abs(p0[1] - p1[1]) < 0.5 and abs(p0[2] - p1[2]) < 0.5)
            ),
            body_id=white_head_id,
        )
        if head_arch_edges:
            await post_feature_constrained(
                client,
                ELEM_ID,
                "Trinocular Head Arch Fillets R11.5",
                H.build_fillet("Trinocular Head Arch Fillets R11.5", head_arch_edges, 11.5),
            )

        # 3d. Conical White Camera Neck (Z = 289.5..310.5, Ø31 -> Ø24 mm, buried to Z=282.5 into sloped head roof!)
        sk_cneck = SketchBuilder(name="Conical White Camera Neck Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        cneck_pts = [
            (0.0, 282.5),
            (16.6, 282.5),
            (15.5, 289.5),
            (12.0, 310.5),
            (0.0, 310.5),
        ]
        cneck_ax = make_revolve_sketch_polygon(sk_cneck, cneck_pts, "cn")
        sk_cneck_id = await post_feature_constrained(client, ELEM_ID, "Conical White Camera Neck Sketch", sk_cneck.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Conical White Camera Neck Revolve",
            H.build_revolve(
                "Conical White Camera Neck Revolve",
                sk_cneck_id,
                cneck_ax,
                operation_type="ADD",
                scope_body_ids=[white_head_id],
            ),
        )

        # ==================================================================
        # SECTION 4: 4-STAGE STEPPED BLACK CAMERA TUBE (Z = 310.5..389.0 mm)
        # ==================================================================
        sk_cam = SketchBuilder(name="4-Stage Black Camera Tube Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        cam_pts = [
            (0.0, 309.0),
            (12.0, 309.0),     # Stage 1: Ø24.0 mm flush with white cone top
            (12.0, 322.0),
            (14.25, 322.0),    # Stage 2: Ø28.5 -> Ø29.5 mm
            (14.75, 339.0),
            (14.5, 339.0),     # Stage 3: Ø31.0 mm with 1.0 mm chamfers
            (15.5, 340.0),
            (15.5, 349.0),
            (14.5, 350.0),
            (13.75, 350.0),    # Stage 4: Ø27.5 -> Ø23.0 mm with 1.5 mm top bevel
            (11.5, 387.5),
            (10.0, 389.0),
            (2.6, 389.0),
            (2.6, 386.0),
            (0.0, 386.0),
        ]
        cam_ax = make_revolve_sketch_polygon(sk_cam, cam_pts, "cam")
        sk_cam_id = await post_feature_constrained(client, ELEM_ID, "4-Stage Black Camera Tube Sketch", sk_cam.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "4-Stage Black Camera Tube Revolve",
            H.build_revolve("4-Stage Black Camera Tube Revolve", sk_cam_id, cam_ax, operation_type="NEW"),
        )

        # ==================================================================
        # SECTION 5: 30.5-DEG DUAL-LOBE BINOCULAR HEAD + IPD DIAL + EYEPIECES
        # ==================================================================
        b_rad = math.radians(30.5)
        bu_y, bu_z = -math.cos(b_rad), math.sin(b_rad)  # (-0.86163, +0.50754) along eyepiece axis
        bv_y, bv_z = math.sin(b_rad), math.cos(b_rad)   # (+0.50754, +0.86163) upward perpendicular

        # Shifted +10 mm in +Z: mount_base_center (-38.5, 273.5) -> bottom-rear >= Z=255 mm (never below Z=252.5!),
        # top meets white head front peak (~Z=294 mm), front shoulder = (-79.0, 297.35)!
        sh_y, sh_z = -79.0, 297.35
        pod_len = 51.0  # 47 mm proud of mount_base_center (-38.5, 273.5) + 4 mm embedded into white head
        m_y, m_z = sh_y - pod_len * bu_y, sh_z - pod_len * bu_z  # (-35.06, 271.47)
        half_h = 17.75  # 35.5 mm sleek perpendicular height

        sk_pods = SketchBuilder(name="Dual-Lobe Binocular Pods Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        pod_pts = [
            (m_y - half_h * bv_y, m_z - half_h * bv_z),
            (m_y + half_h * bv_y, m_z + half_h * bv_z),
            (sh_y + half_h * bv_y, sh_z + half_h * bv_z),
            (sh_y - half_h * bv_y, sh_z - half_h * bv_z),
        ]
        H.add_polygon(sk_pods, pod_pts, "pod")
        sk_pods_id = await post_feature_constrained(client, ELEM_ID, "Dual-Lobe Binocular Pods Sketch", sk_pods.build())

        # Sleek 43 mm stadium pods: Right X = +7.5..+50.5, Left X = -50.5..-7.5 (total width 101 mm!)
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Binocular Right Pod Extrude",
            H.build_extrude(
                "Binocular Right Pod Extrude",
                sk_pods_id,
                43.0,
                operation_type="NEW",
                start_offset_mm=7.5,
            ),
        )
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Binocular Left Pod Extrude",
            H.build_extrude(
                "Binocular Left Pod Extrude",
                sk_pods_id,
                43.0,
                operation_type="NEW",
                opposite_direction=True,
                start_offset_mm=7.5,
                start_offset_opposite=True,
            ),
        )

        # Checkpoint bd #6: Identify camera tube & binocular pod bodies + generous stadium rounding R15 / R11!
        bd = await H.get_bodydetails_raw(client, ELEM_ID)
        pod_ids: List[str] = []
        for b in new_bodies_since(bd, seen_ids):
            bid = b["id"]
            seen_ids.add(bid)
            x0, x1, _, _, _, z1 = body_bbox_mm(b)
            if z1 > 340.0:
                part_styles[bid] = ("Black 4-Stage Camera Tube", H.COLOR_MATTE_BLACK)
            else:
                pod_ids.append(bid)
                side_lbl = "Right" if (x0 + x1) > 0 else "Left"
                part_styles[bid] = (f"Binocular Prism Pod {side_lbl}", H.COLOR_MATTE_BLACK)

        outer_pod_edges: List[str] = []
        inner_pod_edges: List[str] = []
        for pid in pod_ids:
            outer_pod_edges.extend(
                H.find_edges_in_bd(
                    bd,
                    lambda mid, p0, p1, ln, ct, e: ct == "LINE" and ln > 46.0 and abs(mid[0]) > 48.0,
                    body_id=pid,
                )
            )
            inner_pod_edges.extend(
                H.find_edges_in_bd(
                    bd,
                    lambda mid, p0, p1, ln, ct, e: ct == "LINE" and ln > 46.0 and 5.5 < abs(mid[0]) < 9.5,
                    body_id=pid,
                )
            )
        if outer_pod_edges:
            await post_feature_constrained(
                client,
                ELEM_ID,
                "Binocular Pods Outer Fillets R15",
                H.build_fillet("Binocular Pods Outer Fillets R15", outer_pod_edges, 15.0),
            )
        if inner_pod_edges:
            await post_feature_constrained(
                client,
                ELEM_ID,
                "Binocular Pods Inner Fillets R11",
                H.build_fillet("Binocular Pods Inner Fillets R11", inner_pod_edges, 11.0),
            )

        # Central Hinge Bridge connecting both binocular pods cleanly behind the IPD dial
        bridge_len = 38.0
        br_y, br_z = m_y + bridge_len * bu_y, m_z + bridge_len * bu_z
        bh = 13.5
        sk_bridge = SketchBuilder(name="Binocular Central Bridge Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        H.add_polygon(
            sk_bridge,
            [
                (m_y - bh * bv_y, m_z - bh * bv_z),
                (m_y + bh * bv_y, m_z + bh * bv_z),
                (br_y + bh * bv_y, br_z + bh * bv_z),
                (br_y - bh * bv_y, br_z - bh * bv_z),
            ],
            "br",
        )
        sk_bridge_id = await post_feature_constrained(client, ELEM_ID, "Binocular Central Bridge Sketch", sk_bridge.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Binocular Central Bridge Extrude",
            H.build_extrude(
                "Binocular Central Bridge Extrude",
                sk_bridge_id,
                24.0,
                operation_type="NEW",
                symmetric=True,
            ),
        )

        # Central IPD Dial (Ø31 x 8 mm centered at (0, -88, 303), facing along 30.5-deg axis!)
        sk_ipd = SketchBuilder(name="Central IPD Dial Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        ipd_sr = [
            (-14.0, 0.0),
            (-14.0, 8.5),
            (2.0, 8.5),
            (2.0, 15.5),
            (10.0, 15.5),
            (10.8, 14.7),
            (10.8, 0.0),
        ]
        ipd_pts = rev_pts_in_frame((sh_y, sh_z), (bu_y, bu_z), (bv_y, bv_z), ipd_sr)
        ipd_ax = make_revolve_sketch_polygon(sk_ipd, ipd_pts, "ipd")
        sk_ipd_id = await post_feature_constrained(client, ELEM_ID, "Central IPD Dial Sketch", sk_ipd.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Central IPD Dial Revolve",
            H.build_revolve("Central IPD Dial Revolve", sk_ipd_id, ipd_ax, operation_type="NEW"),
        )

        # Twin Stepped Flared Hollow Eyepieces (IPD=64 -> X=+-32.0, Ø27.5->30.5->33.5, Ø22 hollow bore)
        # Built cleanly via native Revolve on two offset Right planes at X=+32.0 and X=-32.0!
        eyepiece_sr = [
            (-4.0, 0.0),
            (-4.0, 13.75),     # Ø27.5 tube embedded 4 mm into pod
            (23.5, 13.75),
            (24.2, 15.25),     # Ø30.5 diopter collar
            (35.5, 15.25),
            (36.3, 14.2),      # neck groove before eyecup
            (38.5, 14.2),
            (40.0, 15.2),      # flared rubber eyecup base
            (50.7, 16.75),     # Ø33.5 flared eyecup rim!
            (51.5, 16.1),      # rounded lip outer
            (51.5, 11.4),      # rounded lip inner
            (50.8, 11.0),      # Ø22.0 hollow ocular bore!
            (29.5, 11.0),      # 22 mm deep ocular recess
            (29.5, 0.0),
        ]
        for side_lbl, flip_flag in [("Right", False), ("Left", True)]:
            ep_plane = OffsetPlaneBuilder(
                name=f"Eyepiece {side_lbl} Plane X32",
                reference_id=RIGHT,
                offset=32.0,
                flip=flip_flag,
            )
            ep_plane_fid = await post_feature_constrained(
                client, ELEM_ID, f"Eyepiece {side_lbl} Plane X32", ep_plane.build()
            )
            sk_ep = SketchBuilder(name=f"Eyepiece {side_lbl} Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
            ep_pts = rev_pts_in_frame((sh_y, sh_z), (bu_y, bu_z), (bv_y, bv_z), eyepiece_sr)
            ep_ax = make_revolve_sketch_polygon(sk_ep, ep_pts, f"ep{side_lbl[0]}")
            sk_ep_id = await post_feature_constrained(
                client, ELEM_ID, f"Eyepiece {side_lbl} Sketch", sketch_on_cplane(sk_ep, ep_plane_fid)
            )
            await post_feature_constrained(
                client,
                ELEM_ID,
                f"Eyepiece {side_lbl} Revolve",
                H.build_revolve(f"Eyepiece {side_lbl} Revolve", sk_ep_id, ep_ax, operation_type="NEW"),
            )

        # ==================================================================
        # SECTION 6: 5-RIB ILLUMINATOR BELLOWS & FROSTED COLLECTOR LENS
        # ==================================================================
        # 6a. 5-Rib Illuminator Bellows (Z=52.5..97.5 mm, Ø55 crest / Ø45 valley, flat Z=97.5 top rim!)
        bellows_pts: List[Tuple[float, float]] = [(0.0, 52.5), (25.0, 52.5), (22.5, 53.5)]
        for i in range(5):
            z0 = 52.5 + i * 9.0
            if i < 4:
                bellows_pts.extend([
                    (22.5, z0 + 2.0),
                    (27.5, z0 + 3.8),
                    (27.5, z0 + 6.4),
                    (22.5, z0 + 8.2),
                    (22.5, z0 + 9.0),
                ])
            else:
                # 5th (top) rib ends in exact flat horizontal +Z planar rim at Z = 97.500 mm (for Stage Z-Slider mate!)
                bellows_pts.extend([
                    (22.5, z0 + 2.0),
                    (27.5, z0 + 3.8),
                    (27.5, 97.5),
                    (19.0, 97.5),
                    (19.0, 92.0),
                    (0.0, 92.0),
                ])
        sk_bel = SketchBuilder(name="5-Rib Illuminator Bellows Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        bel_ax = make_revolve_sketch_polygon(sk_bel, bellows_pts, "bel")
        sk_bel_id = await post_feature_constrained(client, ELEM_ID, "5-Rib Illuminator Bellows Sketch", sk_bel.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "5-Rib Illuminator Bellows Revolve",
            H.build_revolve("5-Rib Illuminator Bellows Revolve", sk_bel_id, bel_ax, operation_type="NEW"),
        )

        # 6b. Frosted Glass Collector Lens (Ø38 mm recessed in bellows top, gently domed to Z=96.5)
        r_lens = 18.8
        sag = 2.0
        R_sph = (r_lens * r_lens + sag * sag) / (2.0 * sag)  # 89.36 mm
        lens_cz = 96.5 - R_sph  # 7.14 mm
        lens_ang_start = math.degrees(math.atan2(94.5 - lens_cz, r_lens))  # 77.856 deg
        sk_lens = SketchBuilder(name="Frosted Collector Lens Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        lens_loop = [
            {"type": "line", "id": "l_bot", "start": [0.0, 92.0], "end": [r_lens, 92.0]},
            {"type": "line", "id": "l_rim", "start": [r_lens, 92.0], "end": [r_lens, 94.5]},
            {
                "type": "arc",
                "id": "l_dome",
                "center": [0.0, round(lens_cz, 4)],
                "radius": round(R_sph, 4),
                "start_angle": round(lens_ang_start, 4),
                "end_angle": 90.0,
                "short_arc": True,
            },
            {"type": "line", "id": "l_axis", "start": [0.0, 96.5], "end": [0.0, 92.0]},
        ]
        add_closed_loop(sk_lens, lens_loop)
        sk_lens_id = await post_feature_constrained(client, ELEM_ID, "Frosted Collector Lens Sketch", sk_lens.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Frosted Collector Lens Revolve",
            H.build_revolve("Frosted Collector Lens Revolve", sk_lens_id, "l_axis", operation_type="NEW"),
        )

        # ==================================================================
        # SECTION 7: BASE CONTROLS (SWITCH, RED DIMMER, DC JACK, Z-STOP)
        # ==================================================================
        # 7a. Power Rocker Switch on +8.13-deg Right Wing at (46.5, 76.0, 49.786)
        w_ang = math.atan(wing_slope)  # 8.130 deg
        wt_x, wt_z = math.cos(w_ang), -math.sin(w_ang)   # tangent down right wing
        wn_x, wn_z = math.sin(w_ang), math.cos(w_ang)    # outward normal of right wing
        sw_cx, sw_cz = 46.5, 52.5 - (46.5 - 27.5) * wing_slope  # (46.5, 49.786)

        sk_sw_bez = SketchBuilder(name="Power Switch Bezel Sketch", plane=SketchPlane.FRONT, plane_id=FRONT)
        sw_bez_pts = [
            (sw_cx - 7.5 * wt_x - 1.5 * wn_x, sw_cz - 7.5 * wt_z - 1.5 * wn_z),
            (sw_cx + 7.5 * wt_x - 1.5 * wn_x, sw_cz + 7.5 * wt_z - 1.5 * wn_z),
            (sw_cx + 7.5 * wt_x + 2.0 * wn_x, sw_cz + 7.5 * wt_z + 2.0 * wn_z),
            (sw_cx - 7.5 * wt_x + 2.0 * wn_x, sw_cz - 7.5 * wt_z + 2.0 * wn_z),
        ]
        H.add_polygon(sk_sw_bez, sw_bez_pts, "swb")
        sk_sw_bez_id = await post_feature_constrained(client, ELEM_ID, "Power Switch Bezel Sketch", sk_sw_bez.build())
        # Front normal is -Y -> start_offset_opposite=True starts at Y=+65.5, opposite_direction=True extrudes +Y to 86.5!
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Power Switch Bezel Extrude",
            H.build_extrude(
                "Power Switch Bezel Extrude",
                sk_sw_bez_id,
                21.0,
                operation_type="NEW",
                opposite_direction=True,
                start_offset_mm=65.5,
                start_offset_opposite=True,
            ),
        )

        # Checkpoint bd #7: Grab bridge, IPD, eyepieces, bellows, lens, and switch_id
        bd = await H.get_bodydetails_raw(client, ELEM_ID)
        switch_id = ""
        for b in new_bodies_since(bd, seen_ids):
            bid = b["id"]
            seen_ids.add(bid)
            x0, x1, y0, y1, z0, z1 = body_bbox_mm(b)
            cx = 0.5 * (x0 + x1)
            if z1 > 320.0 and abs(cx) > 15.0:
                side_lbl = "Right" if cx > 0 else "Left"
                part_styles[bid] = (f"Binocular Eyepiece {side_lbl}", H.COLOR_MATTE_BLACK)
            elif z1 > 300.0 and abs(cx) < 5.0:
                part_styles[bid] = ("Binocular IPD Dial", H.COLOR_MATTE_BLACK)
            elif z1 > 240.0:
                part_styles[bid] = ("Binocular Central Bridge", H.COLOR_MATTE_BLACK)
            elif z1 > 97.0:
                part_styles[bid] = ("Illuminator Bellows", H.COLOR_MATTE_BLACK)
            elif z1 > 90.0:
                part_styles[bid] = ("Collector Lens (Frosted)", H.COLOR_GLASS_FROSTED)
            else:
                switch_id = bid
                part_styles[bid] = ("Power Rocker Switch", H.COLOR_MATTE_BLACK)
        assert switch_id, "Failed to locate Power Rocker Switch body ID"

        # Add Rocker Toggle & cut authentic angled toggle wedge ('I' front raised, 'O' rear depressed)
        sk_sw_tog = SketchBuilder(name="Power Switch Rocker Toggle Sketch", plane=SketchPlane.FRONT, plane_id=FRONT)
        sw_tog_pts = [
            (sw_cx - 5.2 * wt_x + 1.0 * wn_x, sw_cz - 5.2 * wt_z + 1.0 * wn_z),
            (sw_cx + 5.2 * wt_x + 1.0 * wn_x, sw_cz + 5.2 * wt_z + 1.0 * wn_z),
            (sw_cx + 5.2 * wt_x + 6.5 * wn_x, sw_cz + 5.2 * wt_z + 6.5 * wn_z),
            (sw_cx - 5.2 * wt_x + 6.5 * wn_x, sw_cz - 5.2 * wt_z + 6.5 * wn_z),
        ]
        H.add_polygon(sk_sw_tog, sw_tog_pts, "swt")
        sk_sw_tog_id = await post_feature_constrained(client, ELEM_ID, "Power Switch Rocker Toggle Sketch", sk_sw_tog.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Power Switch Rocker Toggle Extrude",
            H.build_extrude(
                "Power Switch Rocker Toggle Extrude",
                sk_sw_tog_id,
                16.0,
                operation_type="ADD",
                opposite_direction=True,
                start_offset_mm=68.0,
                start_offset_opposite=True,
                scope_body_ids=[switch_id],
            ),
        )

        sk_sw_cut = SketchBuilder(name="Power Switch Rocker Angle Cut Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        H.add_polygon(sk_sw_cut, [(67.0, 55.6), (85.0, 52.0), (85.0, 62.0), (67.0, 62.0)], "swc")
        sk_sw_cut_id = await post_feature_constrained(client, ELEM_ID, "Power Switch Rocker Angle Cut Sketch", sk_sw_cut.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Power Switch Rocker Angle Cut",
            H.build_extrude(
                "Power Switch Rocker Angle Cut",
                sk_sw_cut_id,
                30.0,
                operation_type="REMOVE",
                start_offset_mm=32.0,
                scope_body_ids=[switch_id],
            ),
        )

        # 7b. Red-Capped Rotary Dimmer on -8.13-deg Left Wing at (-47.5, 56.0, 49.643)
        # Revolved cleanly on an Offset Front Plane at Y = +56.0 mm (flip=True because Front normal is -Y!)
        dim_plane = OffsetPlaneBuilder(
            name="Dimmer Knob Plane Y56",
            reference_id=FRONT,
            offset=56.0,
            flip=True,
        )
        dim_plane_fid = await post_feature_constrained(client, ELEM_ID, "Dimmer Knob Plane Y56", dim_plane.build())
        dm_cx = -47.5
        dm_cz = 52.5 - (47.5 - 27.5) * wing_slope  # 49.643 mm
        dmn_x, dmn_z = -math.sin(w_ang), math.cos(w_ang)   # left-wing outward normal (-0.1414, +0.9899)
        dmr_x, dmr_z = math.cos(w_ang), math.sin(w_ang)    # radial perpendicular to normal

        sk_dim_body = SketchBuilder(name="Dimmer Knob Body Sketch", plane=SketchPlane.FRONT, plane_id=FRONT)
        dim_body_pts = rev_pts_in_frame(
            (dm_cx, dm_cz),
            (dmn_x, dmn_z),
            (dmr_x, dmr_z),
            [(-1.5, 0.0), (-1.5, 7.25), (0.0, 7.25), (12.8, 5.85), (13.5, 5.3), (13.5, 0.0)],
        )
        dim_b_ax = make_revolve_sketch_polygon(sk_dim_body, dim_body_pts, "dmb")
        sk_dim_b_id = await post_feature_constrained(
            client, ELEM_ID, "Dimmer Knob Body Sketch", sketch_on_cplane(sk_dim_body, dim_plane_fid)
        )
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Dimmer Knob Body Revolve",
            H.build_revolve("Dimmer Knob Body Revolve", sk_dim_b_id, dim_b_ax, operation_type="NEW"),
        )

        sk_dim_cap = SketchBuilder(name="Dimmer Red Cap Sketch", plane=SketchPlane.FRONT, plane_id=FRONT)
        dim_cap_pts = rev_pts_in_frame(
            (dm_cx, dm_cz),
            (dmn_x, dmn_z),
            (dmr_x, dmr_z),
            [(13.5, 0.0), (13.5, 5.25), (15.4, 5.25), (16.0, 4.5), (16.0, 0.0)],
        )
        dim_c_ax = make_revolve_sketch_polygon(sk_dim_cap, dim_cap_pts, "dmc")
        sk_dim_c_id = await post_feature_constrained(
            client, ELEM_ID, "Dimmer Red Cap Sketch", sketch_on_cplane(sk_dim_cap, dim_plane_fid)
        )
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Dimmer Red Cap Revolve",
            H.build_revolve("Dimmer Red Cap Revolve", sk_dim_c_id, dim_c_ax, operation_type="NEW"),
        )

        # 7c. Rear DC Power Jack at (0, 120.0, 33.0), Ø17.5 x 3 mm bezel + Ø6.5 bore + center pin
        sk_dc = SketchBuilder(name="Rear DC Power Jack Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        dc_pts = rev_pts_in_frame(
            (119.5, 33.0),
            (1.0, 0.0),
            (0.0, 1.0),
            [
                (-2.0, 0.0),
                (-2.0, 8.75),
                (2.4, 8.75),
                (3.0, 8.15),
                (3.0, 3.25),
                (0.2, 3.25),
                (0.2, 1.0),
                (2.4, 1.0),
                (2.4, 0.0),
            ],
        )
        dc_ax = make_revolve_sketch_polygon(sk_dc, dc_pts, "dc")
        sk_dc_id = await post_feature_constrained(client, ELEM_ID, "Rear DC Power Jack Sketch", sk_dc.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Rear DC Power Jack Revolve",
            H.build_revolve("Rear DC Power Jack Revolve", sk_dc_id, dc_ax, operation_type="NEW"),
        )

        # 7d. Vertical Z-Stop Thumbscrew at (0, 70.0, 155..171.5)
        sk_zstop = SketchBuilder(name="Z-Stop Thumbscrew Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        zstop_pts = rev_pts_in_frame(
            (70.0, 155.0),
            (0.0, 1.0),
            (1.0, 0.0),
            [
                (-1.5, 0.0),
                (-1.5, 2.0),
                (4.0, 2.0),
                (4.4, 3.75),
                (16.0, 3.75),
                (16.5, 3.25),
                (16.5, 0.0),
            ],
        )
        zstop_ax = make_revolve_sketch_polygon(sk_zstop, zstop_pts, "zs")
        sk_zstop_id = await post_feature_constrained(client, ELEM_ID, "Z-Stop Thumbscrew Sketch", sk_zstop.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Z-Stop Thumbscrew Revolve",
            H.build_revolve("Z-Stop Thumbscrew Revolve", sk_zstop_id, zstop_ax, operation_type="NEW"),
        )

        # ==================================================================
        # SECTION 8: BLACK Z-CARRIER DOVETAIL COLUMN + CONDENSER KNOB + SCREW
        # ==================================================================
        # 8a. Main Z-Carrier Column (X=-24..+24, Y=36..62 via #z_guide_depth, Z=64..132.5 so stage slides cleanly!)
        sk_zcar = SketchBuilder(name="Black Z-Carrier Column Sketch", plane=SketchPlane.FRONT, plane_id=FRONT)
        sk_zcar.add_rectangle((-24.0, 64.0), (24.0, 132.5))
        sk_zcar_id = await post_feature_constrained(client, ELEM_ID, "Black Z-Carrier Column Sketch", sk_zcar.build())
        # Front normal is -Y -> start_offset_opposite=True puts start at Y=+62, opposite_direction=False extrudes -Y by #z_guide_depth (26mm) to Y=36!
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Black Z-Carrier Column Extrude",
            H.build_extrude(
                "Black Z-Carrier Column Extrude",
                sk_zcar_id,
                26.0,
                variable_depth="z_guide_depth",
                operation_type="NEW",
                opposite_direction=False,
                start_offset_mm=62.0,
                start_offset_opposite=True,
            ),
        )

        # Checkpoint bd #8: Identify dimmer body/cap, DC jack, Z-stop, and zcarrier_id
        bd = await H.get_bodydetails_raw(client, ELEM_ID)
        zcarrier_id = ""
        for b in new_bodies_since(bd, seen_ids):
            bid = b["id"]
            seen_ids.add(bid)
            x0, x1, y0, y1, z0, z1 = body_bbox_mm(b)
            if y1 > 110.0:
                part_styles[bid] = ("Rear DC Power Jack", H.COLOR_MATTE_BLACK)
            elif z1 > 160.0:
                part_styles[bid] = ("Z-Stop Thumbscrew", H.COLOR_MATTE_BLACK)
            elif x0 < -35.0:
                if z0 > 58.0:
                    part_styles[bid] = ("Dimmer Red Cap", H.COLOR_RED_CAP)
                else:
                    part_styles[bid] = ("Dimmer Knob Body", H.COLOR_MATTE_BLACK)
            else:
                zcarrier_id = bid
                part_styles[bid] = ("Black Z-Carrier Column", H.COLOR_MATTE_BLACK)
        assert zcarrier_id, "Failed to locate Black Z-Carrier Column body ID"

        # 8b. Rear Upper Slide Guide Rail (Y=55..62 behind stage, Z=131.5..148 -> zero stage skirt interference!)
        sk_zrail = SketchBuilder(name="Z-Carrier Rear Upper Rail Sketch", plane=SketchPlane.FRONT, plane_id=FRONT)
        sk_zrail.add_rectangle((-24.0, 131.5), (24.0, 148.0))
        sk_zrail_id = await post_feature_constrained(client, ELEM_ID, "Z-Carrier Rear Upper Rail Sketch", sk_zrail.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Z-Carrier Rear Upper Rail Extrude",
            H.build_extrude(
                "Z-Carrier Rear Upper Rail Extrude",
                sk_zrail_id,
                7.0,
                operation_type="ADD",
                opposite_direction=False,
                start_offset_mm=62.0,
                start_offset_opposite=True,
                scope_body_ids=[zcarrier_id],
            ),
        )

        # 8c. Stage Support Arm (Y=18..38 at Z=125..132.5 + Y=26..38 at Z=118..125 -> clears stage & Abbe condenser!)
        sk_sarm = SketchBuilder(name="Z-Carrier Stage Support Arm Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        H.add_polygon(sk_sarm, [(38.0, 118.0), (26.0, 118.0), (26.0, 125.0), (18.0, 125.0), (18.0, 132.5), (38.0, 132.5)], "sa")
        sk_sarm_id = await post_feature_constrained(client, ELEM_ID, "Z-Carrier Stage Support Arm Sketch", sk_sarm.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Z-Carrier Stage Support Arm Extrude",
            H.build_extrude(
                "Z-Carrier Stage Support Arm Extrude",
                sk_sarm_id,
                40.0,
                operation_type="ADD",
                symmetric=True,
                scope_body_ids=[zcarrier_id],
            ),
        )

        # 8d. Condenser Focus Bracket Arm on -X side (X=-24..-18, Y=19..38, Z=92..118)
        sk_carm_b = SketchBuilder(name="Condenser Knob Bracket Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        sk_carm_b.add_rectangle((19.0, 92.0), (38.0, 118.0))
        sk_carm_b_id = await post_feature_constrained(client, ELEM_ID, "Condenser Knob Bracket Sketch", sk_carm_b.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Condenser Knob Bracket Extrude",
            H.build_extrude(
                "Condenser Knob Bracket Extrude",
                sk_carm_b_id,
                6.0,
                operation_type="ADD",
                opposite_direction=True,
                start_offset_mm=18.0,
                start_offset_opposite=True,
                scope_body_ids=[zcarrier_id],
            ),
        )

        # 8e. Left Condenser Focus Knob (-X, Y=24.0, Z=100.0, X=-44..-24, Ø17 x 20 mm tapered fluted!)
        sk_cknob = SketchBuilder(name="Left Condenser Focus Knob Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        ck_poly = [(u + 24.0, v + 100.0) for u, v in H.make_slotted_knob_polygon(8.6, 7.9, num_ribs=12)]
        H.add_polygon(sk_cknob, ck_poly, "ck")
        sk_cknob_id = await post_feature_constrained(client, ELEM_ID, "Left Condenser Focus Knob Sketch", sk_cknob.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Left Condenser Focus Knob Extrude",
            H.build_extrude(
                "Left Condenser Focus Knob Extrude",
                sk_cknob_id,
                20.5,
                operation_type="ADD",
                opposite_direction=True,
                start_offset_mm=23.5,
                start_offset_opposite=True,
                draft_angle_deg=2.5,
                draft_inward=True,
                scope_body_ids=[zcarrier_id],
            ),
        )

        # 8f. Right Chrome Tension Screw (+X side of Z-carrier, X=23.5..27.0, Y=44.0, Z=98.0, Ø8.5 mm)
        sk_screw = SketchBuilder(name="Right Chrome Tension Screw Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        sk_screw.add_circle((44.0, 98.0), radius=4.25)
        sk_screw_id = await post_feature_constrained(client, ELEM_ID, "Right Chrome Tension Screw Sketch", sk_screw.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Right Chrome Tension Screw Extrude",
            H.build_extrude(
                "Right Chrome Tension Screw Extrude",
                sk_screw_id,
                3.5,
                operation_type="NEW",
                start_offset_mm=23.5,
            ),
        )

        # ==================================================================
        # SECTION 9: 22.5-DEG REVOLVING TURRET (BLACK RING + SILVER DISK)
        # ==================================================================
        t_rad = math.radians(22.5)
        nt_y, nt_z = -math.sin(t_rad), -math.cos(t_rad)  # (0, -0.38268, -0.92388) down & forward
        rt_y, rt_z = math.cos(t_rad), -math.sin(t_rad)   # (0, +0.92388, -0.38268) radial toward rear
        ct_y, ct_z = -8.5, 204.5

        # 9a. Upper Black Stationary Turret Ring (Ø58 x 6 mm + Ø41 mounting neck seated cleanly into dome)
        sk_tring = SketchBuilder(name="Turret Upper Black Ring Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        tring_pts = rev_pts_in_frame(
            (ct_y, ct_z),
            (nt_y, nt_z),
            (rt_y, rt_z),
            [
                (-22.0, 0.0),
                (-22.0, 20.5),
                (-10.0, 20.5),
                (-10.0, 28.4),
                (-9.4, 29.0),
                (-4.0, 29.0),
                (-4.0, 0.0),
            ],
        )
        tring_ax = make_revolve_sketch_polygon(sk_tring, tring_pts, "tr")
        sk_tring_id = await post_feature_constrained(client, ELEM_ID, "Turret Upper Black Ring Sketch", sk_tring.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Turret Upper Black Ring Revolve",
            H.build_revolve("Turret Upper Black Ring Revolve", sk_tring_id, tring_ax, operation_type="NEW"),
        )

        # 9b. Brushed Silver Turret Disk (Ø69 x 8.0 mm sleek disk, s = -4.0..+4.0, beveled knurl rim)
        sk_tdisk = SketchBuilder(name="Turret Brushed Silver Disk Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        tdisk_pts = rev_pts_in_frame(
            (ct_y, ct_z),
            (nt_y, nt_z),
            (rt_y, rt_z),
            [
                (-4.0, 0.0),
                (-4.0, 33.7),
                (-3.3, 34.5),
                (1.8, 34.5),
                (4.0, 28.5),
                (4.0, 0.0),
            ],
        )
        tdisk_ax = make_revolve_sketch_polygon(sk_tdisk, tdisk_pts, "td")
        sk_tdisk_id = await post_feature_constrained(client, ELEM_ID, "Turret Brushed Silver Disk Sketch", sk_tdisk.build())
        await post_feature_constrained(
            client,
            ELEM_ID,
            "Turret Brushed Silver Disk Revolve",
            H.build_revolve("Turret Brushed Silver Disk Revolve", sk_tdisk_id, tdisk_ax, operation_type="NEW"),
        )

        # Checkpoint bd #9: Grab tension screw + turret ring + turret disk (+ slot cut on tension screw)
        bd = await H.get_bodydetails_raw(client, ELEM_ID)
        tension_screw_id = ""
        for b in new_bodies_since(bd, seen_ids):
            bid = b["id"]
            seen_ids.add(bid)
            x0, x1, y0, y1, z0, z1 = body_bbox_mm(b)
            if z1 < 130.0:
                tension_screw_id = bid
                part_styles[bid] = ("Right Chrome Tension Screw", H.COLOR_CHROME_SILVER)
            elif (x1 - x0) > 62.0:
                part_styles[bid] = ("Turret Silver Disk", H.COLOR_CHROME_SILVER)
            else:
                part_styles[bid] = ("Turret Upper Black Ring", H.COLOR_MATTE_BLACK)

        if tension_screw_id:
            sk_slot = SketchBuilder(name="Tension Screw Slot Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
            sk_slot.add_rectangle((40.0, 97.4), (48.0, 98.6))
            sk_slot_id = await post_feature_constrained(client, ELEM_ID, "Tension Screw Slot Sketch", sk_slot.build())
            await post_feature_constrained(
                client,
                ELEM_ID,
                "Tension Screw Slot Cut",
                H.build_extrude(
                    "Tension Screw Slot Cut",
                    sk_slot_id,
                    2.0,
                    operation_type="REMOVE",
                    start_offset_mm=25.8,
                    scope_body_ids=[tension_screw_id],
                ),
            )

        # ==================================================================
        # SECTION 10: 4 TRUE 3D SPLAYED MULTI-COLOR OBJECTIVES
        # ==================================================================
        # 10a. Active Vertical 40x (Blue Ring) — axis (0, 0, -1), base (0, 0, 200.0), L = 45.5 -> tip Z = 154.5!
        obj_queue: List[Tuple[str, Dict[str, int]]] = []
        obj_queue.extend(
            await build_multicolor_objective(
                client,
                label="Obj 40x",
                plane_ref=RIGHT,
                is_cplane=False,
                origin_2d=(0.0, 200.0),
                axis_2d=(0.0, -1.0),
                rad_2d=(1.0, 0.0),
                length_mm=45.5,
                collar_end_mm=10.5,
                band_end_mm=13.0,
                barrel_end_mm=36.5,
                r_collar=10.75,
                r_barrel=10.25,
                r_tip=5.5,
                band_rgb=H.COLOR_OBJ_BLUE,
                band_color_name="Blue",
            )
        )

        # 10b. Front Splayed 4x (Red Ring) — 45 deg forward, base (0, -25.5, 208.5), L = 32.5!
        inv_s2 = 1.0 / math.sqrt(2.0)
        obj_queue.extend(
            await build_multicolor_objective(
                client,
                label="Obj 4x",
                plane_ref=RIGHT,
                is_cplane=False,
                origin_2d=(-25.5, 208.5),
                axis_2d=(-inv_s2, -inv_s2),
                rad_2d=(inv_s2, -inv_s2),
                length_mm=32.5,
                collar_end_mm=8.5,
                band_end_mm=11.0,
                barrel_end_mm=25.0,
                r_collar=10.5,
                r_barrel=10.25,
                r_tip=7.0,
                band_rgb=H.COLOR_OBJ_RED,
                band_color_name="Red",
            )
        )

        # 10c. Native 22.5-deg Tilted Splay Plane P_splay containing BOTH Right 10x & Left 100x!
        # Passes through (0, -13.0, 204.5) with normal (0, -cos(22.5), +sin(22.5)) so u'=+X, v'=-n_t=(0, +0.3827, +0.9239)!
        front_m13 = OffsetPlaneBuilder(
            name="Turret Splay Ref Plane Y-13",
            reference_id=FRONT,
            offset=13.0,
            flip=False,  # Front normal is -Y -> offset +13 mm places plane at Y = -13.0 mm!
        )
        front_m13_fid = await post_feature_constrained(client, ELEM_ID, "Turret Splay Ref Plane Y-13", front_m13.build())

        sk_hinge = SketchBuilder(name="Turret Splay Hinge Line Sketch", plane=SketchPlane.FRONT, plane_id=FRONT)
        sk_hinge.add_entity_spec({
            "type": "line",
            "id": "hinge_x",
            "start": [-30.0, 204.5],
            "end": [30.0, 204.5],
            "construction": True,
        })
        hinge_sk_fid = await post_feature_constrained(
            client, ELEM_ID, "Turret Splay Hinge Line Sketch", sketch_on_cplane(sk_hinge, front_m13_fid)
        )

        splay_plane_fid = await post_feature_constrained(
            client,
            ELEM_ID,
            "Objectives 22.5-Deg Splay Plane",
            build_line_angle_cplane(
                "Objectives 22.5-Deg Splay Plane",
                front_m13_fid,
                hinge_sk_fid,
                "hinge_x",
                22.5,
                opposite_direction=True,
            ),
        )

        # Compute exact projected (u, v) of base (+-16.5, -13.0, 204.5) on P_splay:
        # Note: LINE_ANGLE cPlane with oppositeDirection=True has sketch u' = (-1, 0, 0) = -X, v' = (0, +sin(22.5), +cos(22.5))!
        # Therefore +X (Right 10x Yellow) maps to u = -16.5, axis_u = -sin(22.5),
        # and -X (Left 100x White) maps to u = +16.5, axis_u = +sin(22.5)!
        v_splay_base = (-13.0) * math.sin(t_rad) + 204.5 * math.cos(t_rad)
        s_225, c_225 = math.sin(t_rad), math.cos(t_rad)

        # Right Splayed 10x (Yellow Ring) on +X side: u = -16.5, axis = (-sin(22.5), -cos(22.5)), L = 38.0 mm
        obj_queue.extend(
            await build_multicolor_objective(
                client,
                label="Obj 10x",
                plane_ref=splay_plane_fid,
                is_cplane=True,
                origin_2d=(-16.5, v_splay_base),
                axis_2d=(-s_225, -c_225),
                rad_2d=(c_225, -s_225),
                length_mm=38.0,
                collar_end_mm=9.5,
                band_end_mm=12.0,
                barrel_end_mm=30.0,
                r_collar=10.5,
                r_barrel=10.25,
                r_tip=6.25,
                band_rgb=H.COLOR_OBJ_YELLOW,
                band_color_name="Yellow",
            )
        )

        # Left Splayed 100x Oil (White Ring) on -X side: u = +16.5, axis = (+sin(22.5), -cos(22.5)), L = 47.0 mm
        obj_queue.extend(
            await build_multicolor_objective(
                client,
                label="Obj 100x",
                plane_ref=splay_plane_fid,
                is_cplane=True,
                origin_2d=(16.5, v_splay_base),
                axis_2d=(s_225, -c_225),
                rad_2d=(c_225, s_225),
                length_mm=47.0,
                collar_end_mm=11.0,
                band_end_mm=13.5,
                barrel_end_mm=38.0,
                r_collar=10.75,
                r_barrel=10.25,
                r_tip=5.25,
                band_rgb=H.COLOR_ENAMEL_WHITE,
                band_color_name="White",
            )
        )

        # Final checkpoint: Classify ALL bodies geometrically, style with URL-encoded part IDs, & report mate faces!
        bd = await H.get_bodydetails_raw(client, ELEM_ID)
        part_styles = classify_all_bodies(bd)

        print(f"\nStyling {len(part_styles)} bodies in Frame & Neck v2...")
        for bid, (pname, rgb) in part_styles.items():
            await style_part_safe(client, ELEM_ID, bid, pname, rgb)

        # Print complete body manifest with exact 3D bounding boxes!
        print("\n=== FRAME & NECK v2 BODY MANIFEST ===")
        for b in bd.get("bodies", []):
            bid = b["id"]
            pname = part_styles.get(bid, ("UNKNOWN", {}))[0]
            x0, x1, y0, y1, z0, z1 = body_bbox_mm(b)
            print(
                f"  {bid:6s} | {pname:30s} | "
                f"X:[{x0:7.2f}, {x1:7.2f}] Y:[{y0:7.2f}, {y1:7.2f}] Z:[{z0:7.2f}, {z1:7.2f}]"
            )
        print(f"Total bodies: {len(bd.get('bodies', []))}")
        mates = find_mate_faces(bd, part_styles)
        print("\n=== ASSEMBLY MATE FACES ===")
        for k, v in mates.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    asyncio.run(main())
