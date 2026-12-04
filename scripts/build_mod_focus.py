"""Build the 3D-printable Left-Side Fine Focus Motorization Mod in 'Focus Motorization Mod'.

Coordinate frame: World frame matching 'Frame & Neck v2' (mm):
  - X = 0 symmetry plane (-X = Left / Fine Focus Mod, +X = Right)
  - Focus shaft axis: (Y = #knob_axis_y = 90.5, Z = #knob_axis_z = 98.0) along X
  - White lower neck: X=[-29.5, +29.5], Y=[62.0, 108.0], Z=[52.5, 155.0]
  - Narrow rear spine: X=[-18.5, +18.5], Y=[77.0, ~116.0], Z=[52.5, 197.0]
  - Left Coarse Knob: X=[-29.5, -50.0], R_max=23.15 (Z_max=121.15)
  - Left Graduated Collar: X=[-50.0, -53.5], R=17.25
  - Left Fine Focus Knob: X=[-53.5, -69.0], R=12.25 -> 11.345 (3.7 deg taper)

4 Print-Ready Support-Free Parts (0.4 mm FDM clearances, M3 bolts + captive hex nuts):
  1. Neck Clamp Left Body + Focus Servo Bracket (Matte Slate-Blue)
  2. Neck Clamp Right Backing Strap + Rear TTL Cable Clip (Matte Slate-Blue)
  3. Fine Focus Split-Collar Clamp Gear (Amber-Orange, parametric #focus_knob_teeth)
  4. Focus Motor Pinion Gear (Teal-Cyan, parametric #focus_motor_teeth)

All sketches are 100% Origin-anchored, fully constrained (0 FIX), and parametrically
driven by Microscope Parameters (#focus_center_dist, #focus_gear_module, #focus_motor_teeth,
#focus_knob_teeth, #gear_face_width, #gear_pressure_angle, #gear_backlash, #print_clearance,
#m3_hole_dia, #m3_nut_af, #neck_width, #spine_width, #knob_axis_y, #knob_axis_z).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv(r"c:\Code\Microscope\tools\onshape-mcp\.env")

from loguru import logger

logger.remove()

from onshape_mcp.api.client import OnshapeClient, OnshapeCredentials
from onshape_mcp.builders.offset_plane import OffsetPlaneBuilder
from onshape_mcp.builders.sketch import SketchBuilder, SketchPlane, serialize_entity_spec

import scripts.cad_helpers as H

# 3D-print visual palette (matching XY Stage Motorization Mod)
COLOR_SLATE_BLUE = {"red": 58, "green": 92, "blue": 134}
COLOR_AMBER_ORANGE = {"red": 228, "green": 136, "blue": 36}
COLOR_TEAL_CYAN = {"red": 32, "green": 162, "blue": 168}

# Key nominal World-frame geometry constants (mm) — all critical dims driven by #vars!
AXIS_Y = 90.5
AXIS_Z = 98.0
CENTER_DIST = 37.5
SERVO_Z = AXIS_Z + CENTER_DIST          # 135.5 mm
X_CASE_FRONT = -68.50                   # XL430 front case face (back=-34.5, idler=-31.5)
X_PLATE_OUT = -71.80                    # 3.3 mm stiff front mounting plate (-68.5..-71.8)
X_HORN_FACE = X_CASE_FRONT - 3.90       # -72.40 mm (0.60 mm clear of mounting plate!)
X_GEAR_IN = X_HORN_FACE                 # -72.40 mm (Pinion & Knob Gear inner face)
X_GEAR_OUT = X_GEAR_IN - 8.00           # -80.40 mm (8.0 mm = #gear_face_width)
X_SERVO_CENTER = X_CASE_FRONT + 17.00   # -51.50 mm (XL430 local origin Z=0)

FRONT = "JCC"
TOP = "JDC"
RIGHT = "JEC"

META_OUT_PATH = Path(r"c:\Code\Microscope\scans\analysis\mod_focus_meta.json")


# ---------------------------------------------------------------------------
# Signed-Distance & Fully-Constrained Sketch Helpers (Zero FIX, Origin-Pinned)
# ---------------------------------------------------------------------------

def _orig_anchor_entities() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return [_orig point entity], [COINCIDENT _orig to Sketch Origin]."""
    pt, c = H.make_origin_anchor_point("_orig")
    return [pt], [c]


def _signed_hd(p1: str, u1: float, p2: str, u2: float, expr: str, cid: str) -> Dict[str, Any]:
    """HORIZONTAL_DISTANCE ordered [smaller_u, larger_u] so positive expr never flips."""
    ents = [p1, p2] if u1 <= u2 else [p2, p1]
    return H.make_constraint("HORIZONTAL_DISTANCE", entities=ents, value=expr, constraint_id=cid)


def _signed_vd(p1: str, v1: float, p2: str, v2: float, expr: str, cid: str) -> Dict[str, Any]:
    """VERTICAL_DISTANCE ordered [smaller_v, larger_v] so positive expr never flips."""
    ents = [p1, p2] if v1 <= v2 else [p2, p1]
    return H.make_constraint("VERTICAL_DISTANCE", entities=ents, value=expr, constraint_id=cid)


def _orig_hd(pt: str, u_val: float, expr: str, cid: str) -> Dict[str, Any]:
    return _signed_hd("_orig", 0.0, pt, u_val, expr, cid)


def _orig_vd(pt: str, v_val: float, expr: str, cid: str) -> Dict[str, Any]:
    return _signed_vd("_orig", 0.0, pt, v_val, expr, cid)


def _finalize_sketch_payload(
    sk: SketchBuilder,
    extra_entities: List[Dict[str, Any]],
    constraints: List[Dict[str, Any]],
    cplane_fid: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a BTMSketch-151 payload, optionally bound to a cPlane, with Origin pin & full constraints."""
    payload = sk.build(plane_id="DUMMY" if cplane_fid else None)
    if cplane_fid:
        payload["feature"]["parameters"][0]["queries"] = [
            {
                "btType": "BTMIndividualQuery-138",
                "queryString": f'query = qCreatedBy(id + "{cplane_fid}", EntityType.FACE);',
                "deterministicIds": [],
            }
        ]
    feat = payload["feature"]
    feat["entities"] = list(feat.get("entities") or []) + list(extra_entities)
    feat["constraints"] = list(constraints)
    return payload


def _add_polygon_raw(sk: SketchBuilder, pts: List[Tuple[float, float]], prefix: str) -> List[str]:
    """Add line segments without auto-adding duplicate constraints (returns list of edge IDs)."""
    lids: List[str] = []
    n = len(pts)
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        lid = f"{prefix}_{i}"
        sk.add_entity_spec({
            "type": "line",
            "id": lid,
            "start": [round(p0[0], 6), round(p0[1], 6)],
            "end": [round(p1[0], 6), round(p1[1], 6)],
        })
        lids.append(lid)
    return lids


def _close_loop_coincidents(lids: List[str], prefix: str) -> List[Dict[str, Any]]:
    n = len(lids)
    return [
        H.make_constraint("COINCIDENT", entities=[f"{lids[i]}.end", f"{lids[(i + 1) % n]}.start"], constraint_id=f"{prefix}_c{i}")
        for i in range(n)
    ]


def _constrain_ortho_polygon(
    lids: List[str],
    pts: List[Tuple[float, float]],
    u_exprs: Dict[int, str],
    v_exprs: Dict[int, str],
    prefix: str,
) -> List[Dict[str, Any]]:
    """Fully constrain a strictly axis-aligned (orthogonal) closed polygon with exact DOF balance.

    Every horizontal edge receives HORIZONTAL, every vertical edge receives VERTICAL,
    and every unique horizontal run / vertical run is dimensioned from _orig via `u_exprs` / `v_exprs`
    keyed by vertex index (using exact `#var` expressions wherever provided!).
    """
    csts = _close_loop_coincidents(lids, prefix)
    n = len(pts)
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        if abs(p1[1] - p0[1]) < 1e-4:
            csts.append(H.make_constraint("HORIZONTAL", entity=lids[i], constraint_id=f"{prefix}_h{i}"))
        elif abs(p1[0] - p0[0]) < 1e-4:
            csts.append(H.make_constraint("VERTICAL", entity=lids[i], constraint_id=f"{prefix}_v{i}"))
        else:
            raise ValueError(f"Non-orthogonal edge {lids[i]}: {p0} -> {p1}")

    for idx, expr in u_exprs.items():
        csts.append(_orig_hd(f"{lids[idx]}.start", pts[idx][0], expr, f"{prefix}_u{idx}"))
    for idx, expr in v_exprs.items():
        csts.append(_orig_vd(f"{lids[idx]}.start", pts[idx][1], expr, f"{prefix}_z{idx}"))
    return csts


def _add_vertical_stadium_slot(
    sk: SketchBuilder,
    csts: List[Dict[str, Any]],
    uc: float,
    vc: float,
    radius: float,
    half_travel: float,
    u_expr: str,
    v_bot_expr: str,
    travel_expr: str,
    rad_expr: str,
    prefix: str,
) -> None:
    """Add a vertical stadium (obround) slot centered at (uc, vc) with exact 18==18 DOF balance."""
    vt = vc + half_travel
    vb = vc - half_travel
    # 4 entities: top arc (0..180), left line (top->bot), bot arc (180..360), right line (bot->top)
    sk.add_entity_spec({
        "type": "arc",
        "id": f"{prefix}_ta",
        "center": [round(uc, 6), round(vt, 6)],
        "radius": round(radius, 6),
        "start_angle": 0.0,
        "end_angle": 180.0,
        "short_arc": False,
    })
    sk.add_entity_spec({
        "type": "line",
        "id": f"{prefix}_ll",
        "start": [round(uc - radius, 6), round(vt, 6)],
        "end": [round(uc - radius, 6), round(vb, 6)],
    })
    sk.add_entity_spec({
        "type": "arc",
        "id": f"{prefix}_ba",
        "center": [round(uc, 6), round(vb, 6)],
        "radius": round(radius, 6),
        "start_angle": 180.0,
        "end_angle": 360.0,
        "short_arc": False,
    })
    sk.add_entity_spec({
        "type": "line",
        "id": f"{prefix}_rl",
        "start": [round(uc + radius, 6), round(vb, 6)],
        "end": [round(uc + radius, 6), round(vt, 6)],
    })
    lids = [f"{prefix}_ta", f"{prefix}_ll", f"{prefix}_ba", f"{prefix}_rl"]
    csts.extend(_close_loop_coincidents(lids, prefix))
    csts.extend([
        H.make_constraint("VERTICAL", entity=f"{prefix}_ll", constraint_id=f"{prefix}_vl"),
        H.make_constraint("VERTICAL", entity=f"{prefix}_rl", constraint_id=f"{prefix}_vr"),
        H.make_constraint("TANGENT", entities=[f"{prefix}_ll", f"{prefix}_ta"], constraint_id=f"{prefix}_t1"),
        H.make_constraint("TANGENT", entities=[f"{prefix}_rl", f"{prefix}_ta"], constraint_id=f"{prefix}_t2"),
        H.make_constraint("TANGENT", entities=[f"{prefix}_ll", f"{prefix}_ba"], constraint_id=f"{prefix}_t3"),
        H.make_constraint("TANGENT", entities=[f"{prefix}_rl", f"{prefix}_ba"], constraint_id=f"{prefix}_t4"),
        H.make_constraint("RADIUS", entity=f"{prefix}_ta", value=rad_expr, constraint_id=f"{prefix}_r"),
        _orig_hd(f"{prefix}_ta.center", uc, u_expr, f"{prefix}_u"),
        _orig_vd(f"{prefix}_ba.center", vb, v_bot_expr, f"{prefix}_vb"),
        _signed_vd(f"{prefix}_ba.center", vb, f"{prefix}_ta.center", vt, travel_expr, f"{prefix}_tr"),
    ])


def _add_captive_hex_pocket(
    sk: SketchBuilder,
    csts: List[Dict[str, Any]],
    uc: float,
    vc: float,
    af_mm: float,
    af_expr: str,
    u_expr: str,
    v_expr: str,
    prefix: str,
) -> None:
    """Add a flat-topped regular hexagon (captive M3 nut pocket) fully constrained via inscribed circle (0 FIX)."""
    r_in = af_mm / 2.0
    r_circ = af_mm / math.sqrt(3.0)
    # Inscribed construction circle of diameter #m3_nut_af
    sk.add_entity_spec({
        "type": "circle",
        "id": f"{prefix}_in",
        "center": [round(uc, 6), round(vc, 6)],
        "radius": round(r_in, 6),
        "construction": True,
    })
    csts.extend([
        H.make_constraint("DIAMETER", entity=f"{prefix}_in", value=af_expr, constraint_id=f"{prefix}_af"),
        _orig_hd(f"{prefix}_in.center", uc, u_expr, f"{prefix}_u"),
        _orig_vd(f"{prefix}_in.center", vc, v_expr, f"{prefix}_v"),
    ])
    # 6 vertices starting at 0 deg (flat edges top & bottom: 60..120 and 240..300)
    pts = [
        (uc + r_circ * math.cos(math.radians(60.0 * k)), vc + r_circ * math.sin(math.radians(60.0 * k)))
        for k in range(6)
    ]
    lids = _add_polygon_raw(sk, pts, prefix)
    csts.extend(_close_loop_coincidents(lids, prefix))
    for i, lid in enumerate(lids):
        csts.append(H.make_constraint("TANGENT", entities=[lid, f"{prefix}_in"], constraint_id=f"{prefix}_tan{i}"))
    csts.append(H.make_constraint("HORIZONTAL", entity=lids[1], constraint_id=f"{prefix}_htop"))
    for i in range(5):
        csts.append(H.make_constraint("EQUAL", entities=[lids[i], lids[i + 1]], constraint_id=f"{prefix}_eq{i}"))


def _build_spur_gear_on_cplane(
    name: str,
    cplane_fid: str,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Wrap H.build_spur_gear_feature to reference a cPlane via stable qCreatedBy query."""
    payload = H.build_spur_gear_feature(name, "DUMMY", **kwargs)
    payload["feature"]["parameters"][0]["queries"] = [
        {
            "btType": "BTMIndividualQuery-138",
            "queryString": f'query = qCreatedBy(id + "{cplane_fid}", EntityType.FACE);',
            "deterministicIds": [],
        }
    ]
    return payload


def _build_offset_plane_parametric(
    name: str,
    reference_id: str,
    offset_mm: float,
    expr: str,
    flip: bool = False,
) -> Dict[str, Any]:
    """OffsetPlaneBuilder with an explicit `#variable` expression."""
    payload = OffsetPlaneBuilder(name=name, reference_id=reference_id, offset=offset_mm, flip=flip).build()
    for p in payload["feature"]["parameters"]:
        if p.get("parameterId") == "offset":
            p["expression"] = expr
    return payload


async def style_part_safe(client: OnshapeClient, elem_id: str, part_id: str, name: str, rgb: Dict[str, int]) -> None:
    enc = urllib.parse.quote(part_id, safe="")
    await client.post(
        f"/api/v6/parts/d/{H.DOC_ID}/w/{H.WS_ID}/e/{elem_id}/partid/{enc}/metadata",
        data={
            "name": name,
            "appearance": {
                "color": rgb,
                "opacity": 255,
                "isGenerated": False,
            },
        },
    )


def body_bbox_mm(body: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    xs, ys, zs = [], [], []
    for f in body.get("faces") or []:
        box = f.get("box") or {}
        mc, xc = box.get("minCorner"), box.get("maxCorner")
        if isinstance(mc, dict) and isinstance(xc, dict):
            xs.extend([mc["x"] * 1000.0, xc["x"] * 1000.0])
            ys.extend([mc["y"] * 1000.0, xc["y"] * 1000.0])
            zs.extend([mc["z"] * 1000.0, xc["z"] * 1000.0])
        elif isinstance(mc, list) and isinstance(xc, list):
            xs.extend([mc[0] * 1000.0, xc[0] * 1000.0])
            ys.extend([mc[1] * 1000.0, xc[1] * 1000.0])
            zs.extend([mc[2] * 1000.0, xc[2] * 1000.0])
    if not xs:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


async def clear_mod_focus_features(client: OnshapeClient, elem_id: str) -> None:
    resp = await client.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{elem_id}/features")
    feats = resp.get("features") or []
    for f in reversed(feats):
        await client.delete(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{elem_id}/features/featureid/{f['featureId']}")
    if feats:
        print(f"Cleared {len(feats)} existing feature(s) in Focus Motorization Mod.")


# ---------------------------------------------------------------------------
# Main Build Routine
# ---------------------------------------------------------------------------

async def main() -> None:
    tabs = H.load_mod_tabs()
    xl_spec = H.load_xl430_spec()
    ELEM_ID = tabs["ps_mod_focus"]
    print(f"Building Focus Motorization Mod in Part Studio: {ELEM_ID}")

    # Verify exact XL430 horn protrusion matches our stack-up
    horn_protr = float(xl_spec["key_z_planes_mm"]["horn_protrusion_mm"])
    assert abs(horn_protr - 3.9) < 0.05, f"Unexpected XL430 horn protrusion: {horn_protr}"

    creds = OnshapeCredentials(
        access_key=os.environ["ONSHAPE_ACCESS_KEY"],
        secret_key=os.environ["ONSHAPE_SECRET_KEY"],
    )

    audit_only = "--audit-only" in sys.argv
    async with OnshapeClient(creds) as client:
        if audit_only:
            parts = await client.get(f"/api/v6/parts/d/{H.DOC_ID}/w/{H.WS_ID}/e/{ELEM_ID}")
            by_name = {p["name"]: p["partId"] for p in parts}
            left_body_id = by_name["Neck Clamp Left Body + Focus Servo Bracket"]
            right_body_id = by_name["Neck Clamp Right Backing Strap"]
            clamp_gear_id = by_name["Fine Focus Split-Collar Clamp Gear"]
            pinion_gear_id = by_name["Focus Motor Pinion Gear"]
            await _finalize_and_audit(client, ELEM_ID, tabs, left_body_id, right_body_id, clamp_gear_id, pinion_gear_id, restyle=False)
            return

        await clear_mod_focus_features(client, ELEM_ID)

        # ==================================================================
        # PART 1: NECK CLAMP LEFT BODY + FOCUS SERVO BRACKET
        # ==================================================================
        # 1a. Left Rear Clamp Block + Spine Step Key + Left M3 Bolt Ear
        #     Top plane (u=+X, v=+Y), extruded Z = [124.0, 155.25] (height = 31.25 mm)
        sk_lclamp = SketchBuilder(name="Left Neck Clamp Body Sketch", plane=SketchPlane.TOP, plane_id=TOP)
        orig_e, csts = _orig_anchor_entities()
        lclamp_pts = [
            (-34.00, 105.50),  # 0: outer rear web join
            (-29.75, 105.50),  # 1: left neck contact wall (-#neck_width/2 - #print_clearance)
            (-29.75, 108.25),  # 2: rear of lower neck (108 + #print_clearance)
            (-18.75, 108.25),  # 3: spine side (-#spine_width/2 - #print_clearance)
            (-18.75, 116.35),  # 4: spine rear (116.1 + #print_clearance)
            ( -1.00, 116.35),  # 5: split gap left face (-1.0 mm)
            ( -1.00, 135.00),  # 6: bolt ear rear right
            ( -7.50, 135.00),  # 7: bolt ear rear left
            ( -7.50, 123.50),  # 8: rear bridge join
            (-34.00, 123.50),  # 9: outer rear corner
        ]
        lids = _add_polygon_raw(sk_lclamp, lclamp_pts, "lc")
        csts.extend(_constrain_ortho_polygon(
            lids, lclamp_pts,
            u_exprs={
                0: "#neck_width / 2 + #print_clearance + 4.25 mm",
                1: "#neck_width / 2 + #print_clearance",
                3: "#spine_width / 2 + #print_clearance",
                5: "1 mm",
                7: "7.5 mm",
            },
            v_exprs={
                0: "105.5 mm",
                2: "108 mm + #print_clearance",
                4: "116.1 mm + #print_clearance",
                6: "135 mm",
                8: "123.5 mm",
            },
            prefix="lc",
        ))
        sk_lclamp_id = await H.post_feature_lean(
            client, ELEM_ID, "Left Neck Clamp Body Sketch",
            _finalize_sketch_payload(sk_lclamp, orig_e, csts),
        )
        await H.post_feature_lean(
            client, ELEM_ID, "Left Neck Clamp Body Extrude",
            H.build_extrude(
                "Left Neck Clamp Body Extrude",
                sk_lclamp_id,
                31.25,
                variable_depth="print_clearance + 31 mm",
                operation_type="NEW",
                start_offset_mm=124.0,
            ),
        )

        # Grab Left Body ID immediately so all subsequent ADD/REMOVE features target it cleanly
        bd = await H.get_bodydetails_raw(client, ELEM_ID)
        left_body_id = bd["bodies"][0]["id"]

        # 1b. Left Top Shoulder Hook (Z = [155.25, 160.25], X = [-34.0, -18.75], Y = [78.0, 123.5]
        #     plus front bridge lip X = [-34.0, -29.75], Y = [70.5, 78.0] tying cleanly into Front Web!)
        sk_lhook = SketchBuilder(name="Left Top Shoulder Hook Sketch", plane=SketchPlane.TOP, plane_id=TOP)
        orig_e, csts = _orig_anchor_entities()
        lhook_pts = [
            (-34.00,  70.50),  # 0: front web outer corner
            (-29.75,  70.50),  # 1: front web neck wall (stays outboard of neck until Y=78!)
            (-29.75,  78.00),  # 2: shoulder hook starts strictly at Y >= 78 mm (clear of Z-stop!)
            (-18.75,  78.00),  # 3: spine side (-#spine_width/2 - #print_clearance)
            (-18.75, 123.50),  # 4: rear bridge join
            (-34.00, 123.50),  # 5: outer rear corner
        ]
        lids = _add_polygon_raw(sk_lhook, lhook_pts, "lh")
        csts.extend(_constrain_ortho_polygon(
            lids, lhook_pts,
            u_exprs={
                0: "#neck_width / 2 + #print_clearance + 4.25 mm",
                1: "#neck_width / 2 + #print_clearance",
                3: "#spine_width / 2 + #print_clearance",
            },
            v_exprs={
                0: "70.5 mm",
                2: "78 mm",
                4: "123.5 mm",
            },
            prefix="lh",
        ))
        sk_lhook_id = await H.post_feature_lean(
            client, ELEM_ID, "Left Top Shoulder Hook Sketch",
            _finalize_sketch_payload(sk_lhook, orig_e, csts),
        )
        await H.post_feature_lean(
            client, ELEM_ID, "Left Top Shoulder Hook Extrude",
            H.build_extrude(
                "Left Top Shoulder Hook Extrude",
                sk_lhook_id,
                5.0,
                operation_type="ADD",
                start_offset_mm=155.25,
                scope_body_ids=[left_body_id],
            ),
        )

        # 1c. Front & Rear Trapezoidal Gusset Side Webs (Front plane JCC: u=+X, v=+Z)
        #     Tapers from X=-72.0 (Z=[124.0, Z_m + 39.0]) smoothly back to X=-29.75 (Z=[124.0, 160.25])!
        #     Self-supporting 20 deg slope when printed flat on X=-72.0!
        sk_webs = SketchBuilder(name="Focus Bracket Side Webs Sketch", plane=SketchPlane.FRONT, plane_id=FRONT)
        orig_e, csts = _orig_anchor_entities()
        web_pts = [
            (-71.80, 124.00),          # 0: outer bottom
            (-29.75, 124.00),          # 1: neck wall bottom
            (-29.75, 160.25),          # 2: shoulder top
            (-68.50, SERVO_Z + 39.0),  # 3: front plate inner top (#knob_axis_z + #focus_center_dist + 39 mm)
            (-71.80, SERVO_Z + 39.0),  # 4: front plate outer top
        ]
        lids = _add_polygon_raw(sk_webs, web_pts, "wb")
        csts.extend(_close_loop_coincidents(lids, "wb"))
        csts.extend([
            H.make_constraint("HORIZONTAL", entity=lids[0], constraint_id="wb_hb"),
            H.make_constraint("VERTICAL", entity=lids[1], constraint_id="wb_vr"),
            H.make_constraint("HORIZONTAL", entity=lids[3], constraint_id="wb_ht"),
            H.make_constraint("VERTICAL", entity=lids[4], constraint_id="wb_vl"),
            _orig_hd(f"{lids[0]}.start", -71.80, "71.8 mm", "wb_xo"),
            _orig_vd(f"{lids[0]}.start", 124.00, "124 mm", "wb_zb"),
            _orig_hd(f"{lids[1]}.start", -29.75, "#neck_width / 2 + #print_clearance", "wb_xi"),
            _orig_vd(f"{lids[2]}.start", 160.25, "160 mm + #print_clearance", "wb_zs"),
            _orig_hd(f"{lids[3]}.start", -68.50, "68.5 mm", "wb_xp"),
            _orig_vd(f"{lids[3]}.start", SERVO_Z + 39.0, "#knob_axis_z + #focus_center_dist + 39 mm", "wb_zt"),
        ])
        sk_webs_id = await H.post_feature_lean(
            client, ELEM_ID, "Focus Bracket Side Webs Sketch",
            _finalize_sketch_payload(sk_webs, orig_e, csts),
        )
        # Front plane normal is -Y -> start_offset_opposite=True puts start at +Y; opposite_direction=True extrudes +Y!
        # Front Web: Y = [70.5, 75.5] (5.0 mm thick, +0.75 mm clear of XL430 Y_min=76.25!)
        await H.post_feature_lean(
            client, ELEM_ID, "Focus Bracket Front Web Extrude",
            H.build_extrude(
                "Focus Bracket Front Web Extrude",
                sk_webs_id,
                5.0,
                operation_type="ADD",
                opposite_direction=True,
                start_offset_mm=70.5,
                start_offset_opposite=True,
                scope_body_ids=[left_body_id],
            ),
        )
        # Rear Web: Y = [105.5, 110.5] (5.0 mm thick, +0.75 mm clear of XL430 Y_max=104.75!)
        await H.post_feature_lean(
            client, ELEM_ID, "Focus Bracket Rear Web Extrude",
            H.build_extrude(
                "Focus Bracket Rear Web Extrude",
                sk_webs_id,
                5.0,
                operation_type="ADD",
                opposite_direction=True,
                start_offset_mm=105.5,
                start_offset_opposite=True,
                scope_body_ids=[left_body_id],
            ),
        )

        # 1d. Stiff 3.5 mm XL430 Front Mounting Plate (X = [-68.50, -72.00])
        #     Sketched on Right plane (JEC: u=+Y, v=+Z), 100% parametric on #knob_axis_y & #focus_center_dist!
        sk_fplate = SketchBuilder(name="XL430 Front Mounting Plate Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        orig_e, csts = _orig_anchor_entities()
        fp_pts = [
            ( 70.50, SERVO_Z - 15.0),
            (110.50, SERVO_Z - 15.0),
            (110.50, SERVO_Z + 39.0),
            ( 70.50, SERVO_Z + 39.0),
        ]
        lids = _add_polygon_raw(sk_fplate, fp_pts, "fp")
        csts.extend(_constrain_ortho_polygon(
            lids, fp_pts,
            u_exprs={0: "#knob_axis_y - 20 mm", 1: "#knob_axis_y + 20 mm"},
            v_exprs={
                0: "#knob_axis_z + #focus_center_dist - 15 mm",
                2: "#knob_axis_z + #focus_center_dist + 39 mm",
            },
            prefix="fp",
        ))
        sk_fplate_id = await H.post_feature_lean(
            client, ELEM_ID, "XL430 Front Mounting Plate Sketch",
            _finalize_sketch_payload(sk_fplate, orig_e, csts),
        )
        # Right plane normal is +X -> start_offset_opposite=True starts at -X=-68.50, opposite_direction=True extrudes -X to -71.80!
        await H.post_feature_lean(
            client, ELEM_ID, "XL430 Front Mounting Plate Extrude",
            H.build_extrude(
                "XL430 Front Mounting Plate Extrude",
                sk_fplate_id,
                3.3,
                operation_type="ADD",
                opposite_direction=True,
                start_offset_mm=68.5,
                start_offset_opposite=True,
                scope_body_ids=[left_body_id],
            ),
        )

        # 1e. XL430 Front Plate Cutouts: Ø23 mm Horn Backlash Slot + 4x M2.5 (±3.0 mm radial backlash slots!)
        #     All 5 stadium slots wired directly to #knob_axis_y and #knob_axis_z + #focus_center_dist!
        sk_slots = SketchBuilder(name="XL430 Horn Bore and M2.5 Backlash Slots Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        orig_e, csts = _orig_anchor_entities()
        # Center Ø23.0 mm horn clearance slot (±3.0 mm vertical travel -> 6.0 mm center-to-center)
        _add_vertical_stadium_slot(
            sk_slots, csts,
            uc=AXIS_Y, vc=SERVO_Z, radius=11.5, half_travel=3.0,
            u_expr="#knob_axis_y",
            v_bot_expr="#knob_axis_z + #focus_center_dist - 3 mm",
            travel_expr="6 mm",
            rad_expr="11.5 mm",
            prefix="hs",
        )
        # 4x M2.5 front-case screws (22.0 x 40.0 mm pattern: ±11 mm in Y, -8 mm & +32 mm in Z)
        # Each slot is Ø2.8 mm (r=1.4 mm) with ±3.0 mm radial backlash adjustment!
        slot_specs = [
            ("m1", AXIS_Y - 11.0, SERVO_Z - 8.0, "#knob_axis_y - 11 mm", "#knob_axis_z + #focus_center_dist - 11 mm"),
            ("m2", AXIS_Y + 11.0, SERVO_Z - 8.0, "#knob_axis_y + 11 mm", "#knob_axis_z + #focus_center_dist - 11 mm"),
            ("m3", AXIS_Y - 11.0, SERVO_Z + 32.0, "#knob_axis_y - 11 mm", "#knob_axis_z + #focus_center_dist + 29 mm"),
            ("m4", AXIS_Y + 11.0, SERVO_Z + 32.0, "#knob_axis_y + 11 mm", "#knob_axis_z + #focus_center_dist + 29 mm"),
        ]
        for pfx, su, sv, su_e, svb_e in slot_specs:
            _add_vertical_stadium_slot(
                sk_slots, csts,
                uc=su, vc=sv, radius=1.4, half_travel=3.0,
                u_expr=su_e,
                v_bot_expr=svb_e,
                travel_expr="6 mm",
                rad_expr="1.4 mm",
                prefix=pfx,
            )
        sk_slots_id = await H.post_feature_lean(
            client, ELEM_ID, "XL430 Horn Bore and M2.5 Backlash Slots Sketch",
            _finalize_sketch_payload(sk_slots, orig_e, csts),
        )
        await H.post_feature_lean(
            client, ELEM_ID, "XL430 Front Plate Slots Cut",
            H.build_extrude(
                "XL430 Front Plate Slots Cut",
                sk_slots_id,
                6.0,
                operation_type="REMOVE",
                opposite_direction=True,
                start_offset_mm=67.5,
                start_offset_opposite=True,
                scope_body_ids=[left_body_id],
            ),
        )

        # 1f. Recessed 1.3 mm-deep Counterbore Slots (Ø5.2 mm width, X=-70.50..-71.80) around all 4x M2.5
        #     backlash slots so M2.5 low-profile / FHS screw heads sit 100% flush clear of the rotating pinion!
        sk_scb = SketchBuilder(name="XL430 M2.5 Counterbore Slots Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        orig_e, csts = _orig_anchor_entities()
        for pfx, su, sv, su_e, svb_e in slot_specs:
            _add_vertical_stadium_slot(
                sk_scb, csts,
                uc=su, vc=sv, radius=2.6, half_travel=3.0,
                u_expr=su_e,
                v_bot_expr=svb_e,
                travel_expr="6 mm",
                rad_expr="2.6 mm",
                prefix=f"cb{pfx}",
            )
        sk_scb_id = await H.post_feature_lean(
            client, ELEM_ID, "XL430 M2.5 Counterbore Slots Sketch",
            _finalize_sketch_payload(sk_scb, orig_e, csts),
        )
        await H.post_feature_lean(
            client, ELEM_ID, "XL430 M2.5 Counterbore Slots Cut",
            H.build_extrude(
                "XL430 M2.5 Counterbore Slots Cut",
                sk_scb_id,
                2.0,  # Cuts X=-70.50 outward to -72.50 -> exact 1.3 mm recess in -71.80 plate, 2.0 mm clamp web!
                operation_type="REMOVE",
                opposite_direction=True,
                start_offset_mm=70.5,
                start_offset_opposite=True,
                scope_body_ids=[left_body_id],
            ),
        )

        # ==================================================================
        # PART 2: NECK CLAMP RIGHT BACKING STRAP + REAR TTL CABLE CLIP
        # ==================================================================
        # 2a. Right Backing Strap Main U-Body (Top plane JDC, Z = [124.0, 155.25])
        sk_rstrap = SketchBuilder(name="Right Neck Backing Strap Sketch", plane=SketchPlane.TOP, plane_id=TOP)
        orig_e, csts = _orig_anchor_entities()
        rstrap_pts = [
            (29.75,  74.00),  # 0: right neck wall front (+#neck_width/2 + #print_clearance)
            (34.50,  74.00),  # 1: right outer wall front
            (34.50, 123.50),  # 2: right outer rear corner
            ( 7.50, 123.50),  # 3: rear bridge to right bolt ear
            ( 7.50, 135.00),  # 4: right bolt ear outer rear
            ( 1.00, 135.00),  # 5: split gap right face (+1.0 mm)
            ( 1.00, 116.35),  # 6: spine rear (+#print_clearance)
            (18.75, 116.35),  # 7: spine right corner (+#spine_width/2 + #print_clearance)
            (18.75, 108.25),  # 8: lower neck rear step (108 + #print_clearance)
            (29.75, 108.25),  # 9: right neck wall rear
        ]
        lids = _add_polygon_raw(sk_rstrap, rstrap_pts, "rs")
        csts.extend(_constrain_ortho_polygon(
            lids, rstrap_pts,
            u_exprs={
                0: "#neck_width / 2 + #print_clearance",
                1: "#neck_width / 2 + #print_clearance + 4.75 mm",
                3: "7.5 mm",
                5: "1 mm",
                7: "#spine_width / 2 + #print_clearance",
            },
            v_exprs={
                0: "74 mm",
                2: "123.5 mm",
                4: "135 mm",
                6: "116.1 mm + #print_clearance",
                8: "108 mm + #print_clearance",
            },
            prefix="rs",
        ))
        sk_rstrap_id = await H.post_feature_lean(
            client, ELEM_ID, "Right Neck Backing Strap Sketch",
            _finalize_sketch_payload(sk_rstrap, orig_e, csts),
        )
        await H.post_feature_lean(
            client, ELEM_ID, "Right Neck Backing Strap Extrude",
            H.build_extrude(
                "Right Neck Backing Strap Extrude",
                sk_rstrap_id,
                31.25,
                variable_depth="print_clearance + 31 mm",
                operation_type="NEW",
                start_offset_mm=124.0,
            ),
        )

        bd = await H.get_bodydetails_raw(client, ELEM_ID)
        right_body_id = [b["id"] for b in bd["bodies"] if b["id"] != left_body_id][0]

        # 2b. Right Top Shoulder Hook (Z = [155.25, 160.25], X = [+18.75, +34.50], Y = [78.0, 123.5])
        sk_rhook = SketchBuilder(name="Right Top Shoulder Hook Sketch", plane=SketchPlane.TOP, plane_id=TOP)
        orig_e, csts = _orig_anchor_entities()
        rhook_pts = [
            (18.75,  78.00),
            (34.50,  78.00),
            (34.50, 123.50),
            (18.75, 123.50),
        ]
        lids = _add_polygon_raw(sk_rhook, rhook_pts, "rh")
        csts.extend(_constrain_ortho_polygon(
            lids, rhook_pts,
            u_exprs={
                0: "#spine_width / 2 + #print_clearance",
                1: "#neck_width / 2 + #print_clearance + 4.75 mm",
            },
            v_exprs={0: "78 mm", 2: "123.5 mm"},
            prefix="rh",
        ))
        sk_rhook_id = await H.post_feature_lean(
            client, ELEM_ID, "Right Top Shoulder Hook Sketch",
            _finalize_sketch_payload(sk_rhook, orig_e, csts),
        )
        await H.post_feature_lean(
            client, ELEM_ID, "Right Top Shoulder Hook Extrude",
            H.build_extrude(
                "Right Top Shoulder Hook Extrude",
                sk_rhook_id,
                5.0,
                operation_type="ADD",
                start_offset_mm=155.25,
                scope_body_ids=[right_body_id],
            ),
        )

        # 2c. Rear TTL Daisy-Chain Cable Routing C-Clip on Right Backing Strap
        #     Sketched on Right plane (JEC: u=+Y, v=+Z), extruded X = [+17.0, +29.0] (12 mm wide snap-in clip!)
        #     5.0 mm x 5.6 mm wire channel with 2.6 mm rear snap-in opening at Y=131.5!
        sk_clip = SketchBuilder(name="Rear TTL Cable Clip Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        orig_e, csts = _orig_anchor_entities()
        clip_pts = [
            (123.00, 138.00),  # 0: base buried 0.5 mm into rear bridge (Y=123.5)
            (131.50, 138.00),  # 1: lower outer corner
            (131.50, 141.70),  # 2: lower snap jaw tip
            (129.00, 141.70),  # 3: lower snap jaw inner
            (129.00, 140.20),  # 4: inner channel bottom
            (124.00, 140.20),  # 5: inner channel front-bottom
            (124.00, 145.80),  # 6: inner channel front-top
            (129.00, 145.80),  # 7: inner channel top
            (129.00, 144.30),  # 8: upper snap jaw inner
            (131.50, 144.30),  # 9: upper snap jaw tip (2.6 mm gap: 141.7..144.3)
            (131.50, 148.00),  # 10: upper outer corner
            (123.00, 148.00),  # 11: base top
        ]
        lids = _add_polygon_raw(sk_clip, clip_pts, "cl")
        csts.extend(_constrain_ortho_polygon(
            lids, clip_pts,
            u_exprs={0: "123 mm", 1: "131.5 mm", 3: "129 mm", 5: "124 mm", 7: "129 mm", 9: "131.5 mm"},
            v_exprs={
                0: "138 mm",
                2: "141.7 mm",
                4: "140.2 mm",
                6: "145.8 mm",
                8: "144.3 mm",
                10: "148 mm",
            },
            prefix="cl",
        ))
        sk_clip_id = await H.post_feature_lean(
            client, ELEM_ID, "Rear TTL Cable Clip Sketch",
            _finalize_sketch_payload(sk_clip, orig_e, csts),
        )
        await H.post_feature_lean(
            client, ELEM_ID, "Rear TTL Cable Clip Extrude",
            H.build_extrude(
                "Rear TTL Cable Clip Extrude",
                sk_clip_id,
                12.0,
                operation_type="ADD",
                start_offset_mm=17.0,
                scope_body_ids=[right_body_id],
            ),
        )

        # 2d. 2x M3 Rear Clamp Bolt Through-Holes (#m3_hole_dia) across BOTH Left & Right Bolt Ears
        sk_cbolts = SketchBuilder(name="Rear Clamp M3 Bolt Holes Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        orig_e, csts = _orig_anchor_entities()
        for idx, (bz, bz_e) in enumerate([(132.0, "132 mm"), (147.0, "147 mm")]):
            cid = f"cb{idx}"
            sk_cbolts.add_entity_spec({"type": "circle", "id": cid, "center": [129.5, bz], "radius": 1.65})
            csts.extend([
                H.make_constraint("DIAMETER", entity=cid, value="#m3_hole_dia", constraint_id=f"{cid}_d"),
                _orig_hd(f"{cid}.center", 129.5, "129.5 mm", f"{cid}_y"),
                _orig_vd(f"{cid}.center", bz, bz_e, f"{cid}_z"),
            ])
        sk_cbolts_id = await H.post_feature_lean(
            client, ELEM_ID, "Rear Clamp M3 Bolt Holes Sketch",
            _finalize_sketch_payload(sk_cbolts, orig_e, csts),
        )
        await H.post_feature_lean(
            client, ELEM_ID, "Rear Clamp M3 Bolt Holes Cut",
            H.build_extrude(
                "Rear Clamp M3 Bolt Holes Cut",
                sk_cbolts_id,
                18.0,
                operation_type="REMOVE",
                symmetric=True,
                scope_body_ids=[left_body_id, right_body_id],
            ),
        )

        # 2e. 2x Captive M3 Hex Nut Pockets (#m3_nut_af) recessed 3.2 mm into Left Bolt Ear (X = -7.5..-4.3)
        sk_cnuts = SketchBuilder(name="Rear Clamp Captive M3 Nut Pockets Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        orig_e, csts = _orig_anchor_entities()
        _add_captive_hex_pocket(sk_cnuts, csts, 129.5, 132.0, 5.7, "#m3_nut_af", "129.5 mm", "132 mm", "cn0")
        _add_captive_hex_pocket(sk_cnuts, csts, 129.5, 147.0, 5.7, "#m3_nut_af", "129.5 mm", "147 mm", "cn1")
        sk_cnuts_id = await H.post_feature_lean(
            client, ELEM_ID, "Rear Clamp Captive M3 Nut Pockets Sketch",
            _finalize_sketch_payload(sk_cnuts, orig_e, csts),
        )
        await H.post_feature_lean(
            client, ELEM_ID, "Rear Clamp Captive M3 Nut Pockets Cut",
            H.build_extrude(
                "Rear Clamp Captive M3 Nut Pockets Cut",
                sk_cnuts_id,
                3.7,
                operation_type="REMOVE",
                opposite_direction=False,  # +X from X=-8.0 to X=-4.3 -> 3.2 mm deep inside X=-7.5 ear!
                start_offset_mm=8.0,
                start_offset_opposite=True,
                scope_body_ids=[left_body_id],
            ),
        )

        # ==================================================================
        # SHARED GEAR OFFSET PLANE (X = -72.40 mm = XL430 Horn Front Face!)
        # ==================================================================
        gear_plane_fid = await H.post_feature_lean(
            client, ELEM_ID, "Focus Gears Plane X-72.4",
            _build_offset_plane_parametric(
                "Focus Gears Plane X-72.4",
                reference_id=RIGHT,
                offset_mm=72.4,
                expr="72.4 mm",
                flip=True,
            ),
        )

        # ==================================================================
        # PART 3: FINE FOCUS SPLIT-COLLAR CLAMP GEAR (Parametric Involute!)
        # ==================================================================
        # 3a. Parametric Involute Spur Gear (#focus_knob_teeth, #focus_gear_module, #gear_face_width)
        #     rotation_angle = 90 deg -> tooth #0 center points straight UP (+Z) at the pitch point!
        await H.post_feature_lean(
            client, ELEM_ID, "Fine Focus Knob Spur Gear",
            _build_spur_gear_on_cplane(
                "Fine Focus Knob Spur Gear",
                gear_plane_fid,
                module="#focus_gear_module",
                num_teeth="#focus_knob_teeth",
                face_width="#gear_face_width",
                pressure_angle="#gear_pressure_angle",
                backlash="#gear_backlash",
                bore_dia="14 mm",
                center_x="#knob_axis_y",
                center_y="#knob_axis_z",
                rotation_angle="90 deg",
                flip_direction=True,  # Extrudes -X from -72.40 to -80.40 mm!
                operation_type="NEW",
            ),
        )

        bd = await H.get_bodydetails_raw(client, ELEM_ID)
        clamp_gear_id = [b["id"] for b in bd["bodies"] if b["id"] not in (left_body_id, right_body_id)][0]

        # 3b. Offset Front Plane at Y = #knob_axis_y (90.5 mm) for Native 360-deg Tapered Collar Revolve!
        axis_y_plane_fid = await H.post_feature_lean(
            client, ELEM_ID, "Focus Axis Plane Y90.5",
            _build_offset_plane_parametric(
                "Focus Axis Plane Y90.5",
                reference_id=FRONT,
                offset_mm=AXIS_Y,
                expr="#knob_axis_y",
                flip=True,  # Front normal is -Y -> flip=True shifts to Y = +90.5 mm!
            ),
        )

        # 3c. Tapered Split Pinch-Collar Sleeve + Solid Transition Hub (Native Revolve ADD to clamp_gear_id)
        #     X = [-72.60, -54.00]:
        #       - Outer barrel R_out = 15.60 mm (Ø31.20 mm, clears 30T root R=17.19 & 36T root R=20.94!)
        #       - Hub inner bore X=[-72.60, -69.25]: R = 7.00 mm (matches Ø14 mm gear bore + end-stop lip!)
        #       - Tapered grip bore X=[-69.25, -54.00]: exact 3.7 deg taper matching fine focus knob + #print_clearance!
        r_bore_in = 12.25 - 0.5 * math.tan(math.radians(3.7)) + 0.25   # 12.4677 mm at X=-54.00
        r_bore_out = 12.25 - 15.75 * math.tan(math.radians(3.7)) + 0.25  # 11.4813 mm at X=-69.25
        sk_collar = SketchBuilder(name="Fine Focus Tapered Collar Sketch", plane=SketchPlane.FRONT, plane_id=FRONT)
        orig_e, csts = _orig_anchor_entities()
        # Construction axis line along Z = #knob_axis_z (98.0)
        sk_collar.add_entity_spec({
            "type": "line",
            "id": "col_ax",
            "start": [-80.0, AXIS_Z],
            "end": [-50.0, AXIS_Z],
            "construction": True,
        })
        csts.extend([
            H.make_constraint("HORIZONTAL", entity="col_ax", constraint_id="ca_h"),
            _orig_hd("col_ax.start", -80.0, "80 mm", "ca_x0"),
            _orig_hd("col_ax.end", -50.0, "50 mm", "ca_x1"),
            _orig_vd("col_ax.start", AXIS_Z, "#knob_axis_z", "ca_z"),
        ])
        col_pts = [
            (-72.60, AXIS_Z + 7.00),          # 0: gear bore join (0.2 mm inside gear face -72.40)
            (-69.25, AXIS_Z + 7.00),          # 1: axial end-stop shoulder inner (0.25 mm clear of knob tip -69.0)
            (-69.25, AXIS_Z + r_bore_out),    # 2: tapered bore outer end
            (-54.00, AXIS_Z + r_bore_in),     # 3: tapered bore inner end (0.5 mm clear of graduated collar -53.5)
            (-54.00, AXIS_Z + 15.60),         # 4: outer sleeve inner end
            (-72.60, AXIS_Z + 15.60),         # 5: outer sleeve gear join
        ]
        lids = _add_polygon_raw(sk_collar, col_pts, "col")
        csts.extend(_close_loop_coincidents(lids, "col"))
        csts.extend([
            H.make_constraint("HORIZONTAL", entity=lids[0], constraint_id="col_h0"),
            H.make_constraint("VERTICAL", entity=lids[1], constraint_id="col_v1"),
            H.make_constraint("VERTICAL", entity=lids[3], constraint_id="col_v3"),
            H.make_constraint("HORIZONTAL", entity=lids[4], constraint_id="col_h4"),
            H.make_constraint("VERTICAL", entity=lids[5], constraint_id="col_v5"),
            _orig_hd(f"{lids[0]}.start", -72.60, "72.6 mm", "col_x0"),
            _orig_hd(f"{lids[1]}.start", -69.25, "69 mm + #print_clearance", "col_x1"),
            _orig_hd(f"{lids[3]}.start", -54.00, "54 mm", "col_x3"),
            _signed_vd("col_ax.start", AXIS_Z, f"{lids[0]}.start", AXIS_Z + 7.00, "7 mm", "col_r0"),
            _signed_vd("col_ax.start", AXIS_Z, f"{lids[2]}.start", AXIS_Z + r_bore_out, "11.231 mm + #print_clearance", "col_r2"),
            _signed_vd("col_ax.start", AXIS_Z, f"{lids[3]}.start", AXIS_Z + r_bore_in, "12.218 mm + #print_clearance", "col_r3"),
            _signed_vd("col_ax.start", AXIS_Z, f"{lids[4]}.start", AXIS_Z + 15.60, "15.6 mm", "col_ro"),
        ])
        sk_collar_id = await H.post_feature_lean(
            client, ELEM_ID, "Fine Focus Tapered Collar Sketch",
            _finalize_sketch_payload(sk_collar, orig_e, csts, cplane_fid=axis_y_plane_fid),
        )
        await H.post_feature_lean(
            client, ELEM_ID, "Fine Focus Tapered Collar Revolve",
            H.build_revolve(
                "Fine Focus Tapered Collar Revolve",
                sk_collar_id,
                "col_ax",
                operation_type="ADD",
                full=True,
                scope_body_ids=[clamp_gear_id],
            ),
        )

        # 3d. Support-Free M3 Tangential Pinch Ears on bottom (-Z, 180 deg away from motor!)
        #     45-deg self-supporting ramp from gear face (-72.40) down to ear tip (-67.50) so printing
        #     flat on X=-80.40 needs ZERO supports!
        sk_ears = SketchBuilder(name="Fine Focus Pinch Ears Sketch", plane=SketchPlane.FRONT, plane_id=FRONT)
        orig_e, csts = _orig_anchor_entities()
        ear_pts = [
            (-72.60, AXIS_Z - 14.50),   # 0: buried cleanly into hub/gear
            (-55.00, AXIS_Z - 14.50),   # 1: inner collar join (+1.5 mm clear of graduated collar -53.5)
            (-55.00, AXIS_Z - 23.50),   # 2: ear bottom inner
            (-67.50, AXIS_Z - 23.50),   # 3: ear bottom outer (45 deg ramp starts here!)
            (-72.60, AXIS_Z - 18.40),   # 4: 45 deg ramp meets hub face cleanly (18.4 - 14.5 = 3.9 mm)
        ]
        lids = _add_polygon_raw(sk_ears, ear_pts, "ear")
        csts.extend(_close_loop_coincidents(lids, "ear"))
        csts.extend([
            H.make_constraint("HORIZONTAL", entity=lids[0], constraint_id="ear_h0"),
            H.make_constraint("VERTICAL", entity=lids[1], constraint_id="ear_v1"),
            H.make_constraint("HORIZONTAL", entity=lids[2], constraint_id="ear_h2"),
            H.make_constraint("VERTICAL", entity=lids[4], constraint_id="ear_v4"),
            _orig_hd(f"{lids[0]}.start", -72.60, "72.6 mm", "ear_x0"),
            _orig_hd(f"{lids[1]}.start", -55.00, "55 mm", "ear_x1"),
            _orig_hd(f"{lids[3]}.start", -67.50, "67.5 mm", "ear_x3"),
            _orig_vd(f"{lids[0]}.start", AXIS_Z - 14.50, "#knob_axis_z - 14.5 mm", "ear_zt"),
            _orig_vd(f"{lids[2]}.start", AXIS_Z - 23.50, "#knob_axis_z - 23.5 mm", "ear_zb"),
            _orig_vd(f"{lids[4]}.start", AXIS_Z - 18.40, "#knob_axis_z - 18.4 mm", "ear_zr"),
        ])
        sk_ears_id = await H.post_feature_lean(
            client, ELEM_ID, "Fine Focus Pinch Ears Sketch",
            _finalize_sketch_payload(sk_ears, orig_e, csts),
        )
        # Centered on Y = 90.5 mm -> Y = [84.0, 97.0] (13.0 mm total across split)
        await H.post_feature_lean(
            client, ELEM_ID, "Fine Focus Pinch Ears Extrude",
            H.build_extrude(
                "Fine Focus Pinch Ears Extrude",
                sk_ears_id,
                13.0,
                operation_type="ADD",
                opposite_direction=True,
                start_offset_mm=AXIS_Y - 6.5,
                start_offset_opposite=True,
                scope_body_ids=[clamp_gear_id],
            ),
        )

        # 3e. Axial Split Relief Slot (1.8 mm wide, X = [-53.5, -68.5] — stops BEFORE hub & gear teeth!)
        sk_split = SketchBuilder(name="Fine Focus Collar Split Slot Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        orig_e, csts = _orig_anchor_entities()
        sp_pts = [
            (AXIS_Y - 0.9, AXIS_Z - 25.0),
            (AXIS_Y + 0.9, AXIS_Z - 25.0),
            (AXIS_Y + 0.9, AXIS_Z - 6.0),
            (AXIS_Y - 0.9, AXIS_Z - 6.0),
        ]
        lids = _add_polygon_raw(sk_split, sp_pts, "sp")
        csts.extend(_constrain_ortho_polygon(
            lids, sp_pts,
            u_exprs={0: "#knob_axis_y - 0.9 mm", 1: "#knob_axis_y + 0.9 mm"},
            v_exprs={0: "#knob_axis_z - 25 mm", 2: "#knob_axis_z - 6 mm"},
            prefix="sp",
        ))
        sk_split_id = await H.post_feature_lean(
            client, ELEM_ID, "Fine Focus Collar Split Slot Sketch",
            _finalize_sketch_payload(sk_split, orig_e, csts),
        )
        await H.post_feature_lean(
            client, ELEM_ID, "Fine Focus Collar Split Slot Cut",
            H.build_extrude(
                "Fine Focus Collar Split Slot Cut",
                sk_split_id,
                15.0,  # X = -53.5 .. -68.5 (clears solid hub -69.25 and unbroken 360-deg gear -72.40!)
                operation_type="REMOVE",
                opposite_direction=True,
                start_offset_mm=53.5,
                start_offset_opposite=True,
                scope_body_ids=[clamp_gear_id],
            ),
        )

        # 3f. M3 Tangential Pinch Bolt Bore (#m3_hole_dia) + Captive M3 Hex Nut Pocket (#m3_nut_af)
        sk_pbolt = SketchBuilder(name="Fine Focus Pinch M3 Bolt Hole Sketch", plane=SketchPlane.FRONT, plane_id=FRONT)
        orig_e, csts = _orig_anchor_entities()
        sk_pbolt.add_entity_spec({"type": "circle", "id": "pb", "center": [-61.25, AXIS_Z - 19.0], "radius": 1.65})
        csts.extend([
            H.make_constraint("DIAMETER", entity="pb", value="#m3_hole_dia", constraint_id="pb_d"),
            _orig_hd("pb.center", -61.25, "61.25 mm", "pb_x"),
            _orig_vd("pb.center", AXIS_Z - 19.0, "#knob_axis_z - 19 mm", "pb_z"),
        ])
        sk_pbolt_id = await H.post_feature_lean(
            client, ELEM_ID, "Fine Focus Pinch M3 Bolt Hole Sketch",
            _finalize_sketch_payload(sk_pbolt, orig_e, csts),
        )
        await H.post_feature_lean(
            client, ELEM_ID, "Fine Focus Pinch M3 Bolt Hole Cut",
            H.build_extrude(
                "Fine Focus Pinch M3 Bolt Hole Cut",
                sk_pbolt_id,
                16.0,
                operation_type="REMOVE",
                opposite_direction=True,
                start_offset_mm=AXIS_Y - 8.0,
                start_offset_opposite=True,
                scope_body_ids=[clamp_gear_id],
            ),
        )

        sk_pnut = SketchBuilder(name="Fine Focus Pinch Captive M3 Nut Sketch", plane=SketchPlane.FRONT, plane_id=FRONT)
        orig_e, csts = _orig_anchor_entities()
        _add_captive_hex_pocket(
            sk_pnut, csts, -61.25, AXIS_Z - 19.0, 5.7, "#m3_nut_af", "61.25 mm", "#knob_axis_z - 19 mm", "pn"
        )
        sk_pnut_id = await H.post_feature_lean(
            client, ELEM_ID, "Fine Focus Pinch Captive M3 Nut Sketch",
            _finalize_sketch_payload(sk_pnut, orig_e, csts),
        )
        # Cut 3.2 mm deep into +Y pinch ear (Y = 93.8..97.5 mm)
        await H.post_feature_lean(
            client, ELEM_ID, "Fine Focus Pinch Captive M3 Nut Cut",
            H.build_extrude(
                "Fine Focus Pinch Captive M3 Nut Cut",
                sk_pnut_id,
                3.7,
                operation_type="REMOVE",
                opposite_direction=True,
                start_offset_mm=AXIS_Y + 3.3,
                start_offset_opposite=True,
                scope_body_ids=[clamp_gear_id],
            ),
        )

        # ==================================================================
        # PART 4: FOCUS MOTOR PINION GEAR (Parametric Involute + HN11-N101 Horn!)
        # ==================================================================
        # 4a. Parametric Involute Spur Gear (#focus_motor_teeth, #focus_gear_module, #gear_face_width)
        #     rotation_angle = 270 deg + 180 deg / #focus_motor_teeth -> valley center straight DOWN (-Z),
        #     interlocking dead-center with Knob Gear tooth #0 for EVERY tooth count!
        await H.post_feature_lean(
            client, ELEM_ID, "Focus Motor Pinion Spur Gear",
            _build_spur_gear_on_cplane(
                "Focus Motor Pinion Spur Gear",
                gear_plane_fid,
                module="#focus_gear_module",
                num_teeth="#focus_motor_teeth",
                face_width="#gear_face_width",
                pressure_angle="#gear_pressure_angle",
                backlash="#gear_backlash",
                bore_dia="8.5 mm",  # Exact Ø8.5 mm center bore over Ø8.0 mm HN11-N101 boss!
                center_x="#knob_axis_y",
                center_y="#knob_axis_z + #focus_center_dist",
                rotation_angle="270 deg + 180 deg / #focus_motor_teeth",
                flip_direction=True,  # Extrudes -X from -72.40 to -80.40 mm!
                operation_type="NEW",
            ),
        )

        bd = await H.get_bodydetails_raw(client, ELEM_ID)
        pinion_gear_id = [
            b["id"] for b in bd["bodies"] if b["id"] not in (left_body_id, right_body_id, clamp_gear_id)
        ][0]

        # 4b. 4x M2.0 Horn Mounting Through-Holes (Ø2.3 mm on Ø16.0 mm PCD) wired to #focus_center_dist!
        sk_pm2 = SketchBuilder(name="Focus Pinion M2 Horn Holes Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        orig_e, csts = _orig_anchor_entities()
        pcd_pts = [
            ("pm0", AXIS_Y + 8.0, SERVO_Z,       "#knob_axis_y + 8 mm", "#knob_axis_z + #focus_center_dist"),
            ("pm1", AXIS_Y - 8.0, SERVO_Z,       "#knob_axis_y - 8 mm", "#knob_axis_z + #focus_center_dist"),
            ("pm2", AXIS_Y,       SERVO_Z + 8.0, "#knob_axis_y",        "#knob_axis_z + #focus_center_dist + 8 mm"),
            ("pm3", AXIS_Y,       SERVO_Z - 8.0, "#knob_axis_y",        "#knob_axis_z + #focus_center_dist - 8 mm"),
        ]
        for cid, cu, cv, cu_e, cv_e in pcd_pts:
            sk_pm2.add_entity_spec({"type": "circle", "id": cid, "center": [cu, cv], "radius": 1.15})
            csts.extend([
                H.make_constraint("DIAMETER", entity=cid, value="2.3 mm", constraint_id=f"{cid}_d"),
                _orig_hd(f"{cid}.center", cu, cu_e, f"{cid}_y"),
                _orig_vd(f"{cid}.center", cv, cv_e, f"{cid}_z"),
            ])
        sk_pm2_id = await H.post_feature_lean(
            client, ELEM_ID, "Focus Pinion M2 Horn Holes Sketch",
            _finalize_sketch_payload(sk_pm2, orig_e, csts),
        )
        await H.post_feature_lean(
            client, ELEM_ID, "Focus Pinion M2 Horn Holes Cut",
            H.build_extrude(
                "Focus Pinion M2 Horn Holes Cut",
                sk_pm2_id,
                12.0,
                operation_type="REMOVE",
                opposite_direction=True,
                start_offset_mm=71.0,
                start_offset_opposite=True,
                scope_body_ids=[pinion_gear_id],
            ),
        )

        # 4c. 4x Ø4.4 mm SHCS Counterbores from outer face (leaves 3.5 mm stiff clamping web at horn!)
        sk_pcb = SketchBuilder(name="Focus Pinion M2 Counterbores Sketch", plane=SketchPlane.RIGHT, plane_id=RIGHT)
        orig_e, csts = _orig_anchor_entities()
        for cid, cu, cv, cu_e, cv_e in pcd_pts:
            cbid = cid.replace("pm", "cb")
            sk_pcb.add_entity_spec({"type": "circle", "id": cbid, "center": [cu, cv], "radius": 2.2})
            csts.extend([
                H.make_constraint("DIAMETER", entity=cbid, value="4.4 mm", constraint_id=f"{cbid}_d"),
                _orig_hd(f"{cbid}.center", cu, cu_e, f"{cbid}_y"),
                _orig_vd(f"{cbid}.center", cv, cv_e, f"{cbid}_z"),
            ])
        sk_pcb_id = await H.post_feature_lean(
            client, ELEM_ID, "Focus Pinion M2 Counterbores Sketch",
            _finalize_sketch_payload(sk_pcb, orig_e, csts),
        )
        # Cut from X = -75.90 outward (-X) so 3.5 mm solid web remains (-72.40..-75.90) for ANY gear_face_width >= 6 mm!
        await H.post_feature_lean(
            client, ELEM_ID, "Focus Pinion M2 Counterbores Cut",
            H.build_extrude(
                "Focus Pinion M2 Counterbores Cut",
                sk_pcb_id,
                10.0,
                operation_type="REMOVE",
                opposite_direction=True,
                start_offset_mm=75.9,
                start_offset_opposite=True,
                scope_body_ids=[pinion_gear_id],
            ),
        )

        # ==================================================================
        # STYLE ALL 4 BODIES + VERIFY FEATURE TREE & SAVE ASSEMBLY METADATA
        # ==================================================================
        await _finalize_and_audit(client, ELEM_ID, tabs, left_body_id, right_body_id, clamp_gear_id, pinion_gear_id, restyle=True)


async def _finalize_and_audit(
    client: OnshapeClient,
    ELEM_ID: str,
    tabs: Dict[str, Any],
    left_body_id: str,
    right_body_id: str,
    clamp_gear_id: str,
    pinion_gear_id: str,
    *,
    restyle: bool = True,
) -> None:
    part_map = {
        left_body_id: ("Neck Clamp Left Body + Focus Servo Bracket", COLOR_SLATE_BLUE),
        right_body_id: ("Neck Clamp Right Backing Strap", COLOR_SLATE_BLUE),
        clamp_gear_id: ("Fine Focus Split-Collar Clamp Gear", COLOR_AMBER_ORANGE),
        pinion_gear_id: ("Focus Motor Pinion Gear", COLOR_TEAL_CYAN),
    }
    if restyle:
        print(f"\nStyling {len(part_map)} bodies in Focus Motorization Mod...")
        for bid, (pname, rgb) in part_map.items():
            await style_part_safe(client, ELEM_ID, bid, pname, rgb)

    fresp = await client.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{ELEM_ID}/features")
    feats = fresp.get("features") or []
    fstates = fresp.get("featureStates") or {}
    bad_feats = [
        (f["name"], f["featureId"], (fstates.get(f["featureId"]) or {}).get("featureStatus"))
        for f in feats
        if (fstates.get(f["featureId"]) or {}).get("featureStatus") != "OK"
    ]
    sketches = [f for f in feats if f.get("btType") == "BTMSketch-151"]
    tot_con = sum(len(s.get("constraints") or []) for s in sketches)
    tot_fix = sum(
        1 for s in sketches for c in (s.get("constraints") or []) if c.get("constraintType") == "FIX"
    )
    print("\n=== FOCUS MOTORIZATION MOD VERIFICATION ===")
    print(f"  Total features : {len(feats)} (non-OK: {len(bad_feats)})")
    if bad_feats:
        print(f"  BAD FEATURES   : {bad_feats}")
    print(f"  Total sketches : {len(sketches)} (total constraints: {tot_con}, FIX count: {tot_fix})")

    bd_final = await H.get_bodydetails_raw(client, ELEM_ID)
    bodies_meta = {}
    print("\n=== BODY MANIFEST (World Frame mm) ===")
    for b in bd_final.get("bodies") or []:
        bid = b["id"]
        pname = part_map.get(bid, ("UNKNOWN", {}))[0]
        bb = body_bbox_mm(b)
        bodies_meta[pname] = {
            "body_id": bid,
            "bbox_mm": {
                "X": [round(bb[0], 3), round(bb[1], 3)],
                "Y": [round(bb[2], 3), round(bb[3], 3)],
                "Z": [round(bb[4], 3), round(bb[5], 3)],
            },
        }
        print(
            f"  {bid:6s} | {pname:42s} | "
            f"X:[{bb[0]:7.2f}, {bb[1]:7.2f}] Y:[{bb[2]:7.2f}, {bb[3]:7.2f}] Z:[{bb[4]:7.2f}, {bb[5]:7.2f}]"
        )

    t_m = [X_SERVO_CENTER / 1000.0, AXIS_Y / 1000.0, SERVO_Z / 1000.0]
    servo_t4x4_m = [
        0.0,  0.0, -1.0, t_m[0],
        1.0,  0.0,  0.0, t_m[1],
        0.0, -1.0,  0.0, t_m[2],
        0.0,  0.0,  0.0, 1.0,
    ]
    identity_4x4 = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
    meta = {
        "part_studio_name": "Focus Motorization Mod",
        "element_id": ELEM_ID,
        "coordinate_frame": "World frame matching Frame & Neck v2 (all 4 printed parts built in final World poses!)",
        "default_gear_ratio": {
            "module_mm": 1.25,
            "motor_teeth": 24,
            "knob_teeth": 36,
            "ratio": 1.5,
            "center_dist_mm": CENTER_DIST,
            "face_width_mm": 8.0,
            "backlash_mm": 0.18,
        },
        "parts": bodies_meta,
        "assembly_placements": {
            "clamp_left": {
                "element_id": ELEM_ID,
                "body_id": left_body_id,
                "name": "Neck Clamp Left Body + Focus Servo Bracket",
                "rigid_group": "Frame Rigid Group",
                "transform_4x4_m": identity_4x4,
            },
            "clamp_right": {
                "element_id": ELEM_ID,
                "body_id": right_body_id,
                "name": "Neck Clamp Right Backing Strap",
                "rigid_group": "Frame Rigid Group",
                "transform_4x4_m": identity_4x4,
            },
            "clamp_gear_focus": {
                "element_id": ELEM_ID,
                "body_id": clamp_gear_id,
                "name": "Fine Focus Split-Collar Clamp Gear",
                "rigid_group": "Knobs Rigid Group",
                "transform_4x4_m": identity_4x4,
            },
            "pinion_focus": {
                "element_id": ELEM_ID,
                "body_id": pinion_gear_id,
                "name": "Focus Motor Pinion Gear",
                "rigid_group": "Frame Rigid Group",
                "transform_4x4_m": identity_4x4,
                "shaft_axis_world_mm": {"Y": AXIS_Y, "Z": SERVO_Z, "X_span": [X_GEAR_OUT, X_GEAR_IN]},
            },
            "servo_focus": {
                "element_id": tabs["ps_xl430"],
                "name": "XL430-W250-T Focus Servo",
                "rigid_group": "Frame Rigid Group",
                "transform_4x4_m": servo_t4x4_m,
                "rotation_3x3": [[0, 0, -1], [1, 0, 0], [0, -1, 0]],
                "translation_mm": [X_SERVO_CENTER, AXIS_Y, SERVO_Z],
                "world_planes_mm": {
                    "horn_front_face_X": X_HORN_FACE,
                    "case_front_face_X": X_CASE_FRONT,
                    "case_rear_face_X": X_CASE_FRONT + 34.0,
                    "rear_idler_tip_X": X_CASE_FRONT + 37.0,
                    "shaft_Y": AXIS_Y,
                    "shaft_Z": SERVO_Z,
                },
            },
        },
        "hardware_bom": [
            "2x M3x18 SHCS + 2x M3 Hex Nuts (rear 2-piece neck clamp joint)",
            "1x M3x16 SHCS + 1x M3 Hex Nut (fine focus split-collar pinch ear)",
            "4x M2.5x14 FHS / Low-Profile Screws (XL430 front-case mounting through recessed ±3 mm backlash slots)",
            "4x M2x8 SHCS (Focus Motor Pinion Gear onto XL430 HN11-N101 horn, counterbored)",
        ],
    }
    META_OUT_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved Assembly metadata to {META_OUT_PATH}")
    assert len(bad_feats) == 0, f"Found non-OK features: {bad_feats}"
    assert len(bd_final.get("bodies") or []) == 4, f"Expected 4 solid bodies, got {len(bd_final.get('bodies') or [])}"
    assert tot_fix == 0, f"Expected 0 FIX constraints, got {tot_fix}"
    print("\nFOCUS MOTORIZATION MOD BUILD SUCCEEDED 100% CLEANLY!")


if __name__ == "__main__":
    asyncio.run(main())
