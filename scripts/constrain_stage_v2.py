"""Fully constrain & dimension ALL 25 sketches in Stage & Underside v2 IN-PLACE.

Preserves every featureId, bodyId, appearance, and the Stage Z-Focus Slider mate face (RuBS on JpD).
Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.constrain_stage_v2
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv

load_dotenv(r"c:\Code\Microscope\tools\onshape-mcp\.env")

from loguru import logger

logger.remove()

from onshape_mcp.api.client import OnshapeClient, OnshapeCredentials
from onshape_mcp.builders.sketch import serialize_entity_spec

import scripts.cad_helpers as H

E = "c82d9506009414d4292b5311"
MC = H.make_constraint


def _line(eid: str, p0: Tuple[float, float], p1: Tuple[float, float], construction: bool = True) -> Dict[str, Any]:
    return serialize_entity_spec({"type": "line", "id": eid, "start": [p0[0], p0[1]], "end": [p1[0], p1[1]], "construction": construction})


def _circle(eid: str, center: Tuple[float, float], radius: float, construction: bool = True) -> Dict[str, Any]:
    return serialize_entity_spec({"type": "circle", "id": eid, "center": [center[0], center[1]], "radius": radius, "construction": construction})


def _point(eid: str, at: Tuple[float, float], construction: bool = True) -> Dict[str, Any]:
    return serialize_entity_spec({"type": "point", "id": eid, "at": [at[0], at[1]], "construction": construction})


def _construction_rect(prefix: str, x1: float, y1: float, x2: float, y2: float) -> List[Dict[str, Any]]:
    return [
        _line(f"{prefix}.bottom", (x1, y1), (x2, y1), construction=True),
        _line(f"{prefix}.right", (x2, y1), (x2, y2), construction=True),
        _line(f"{prefix}.top", (x2, y2), (x1, y2), construction=True),
        _line(f"{prefix}.left", (x1, y2), (x1, y1), construction=True),
    ]


def _orig_entities(base_ents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strip any previously injected helper entities (starting with '_') so script is 100% idempotent."""
    return [e for e in base_ents if not str(e.get("entityId", "")).startswith("_")]


def _fix_closed_loop(edge_ids: List[str], prefix: str) -> List[Dict[str, Any]]:
    """Exact-DOF closure + FIX on every start vertex of a decorative closed polygon (0 redundancy, 0 free DOFs)."""
    n = len(edge_ids)
    out: List[Dict[str, Any]] = []
    for i in range(n):
        nxt = (i + 1) % n
        out.append(MC("COINCIDENT", entities=[f"{edge_ids[i]}.end", f"{edge_ids[nxt]}.start"], constraint_id=f"{prefix}_co{i}"))
        out.append(MC("FIX", entity=f"{edge_ids[i]}.start", constraint_id=f"{prefix}_fx{i}"))
    return out


def _bbox(b: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    pts = [(v["point"]["x"] * 1000, v["point"]["y"] * 1000, v["point"]["z"] * 1000) for v in b.get("vertices", [])]
    for e in b.get("edges", []):
        g = e.get("geometry") or {}
        for k in ("startPoint", "endPoint", "midPoint"):
            if k in g:
                pts.append((g[k]["x"] * 1000, g[k]["y"] * 1000, g[k]["z"] * 1000))
    xs, ys, zs = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


# ==============================================================================
# Per-sketch constraint builders (ALL 25 sketches of Stage & Underside v2)
# ==============================================================================

def build_constraints_for_sketch(feat: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    name = feat["name"]
    ents = _orig_entities(feat.get("entities", []))
    eids = [e["entityId"] for e in ents]

    orig_pt, orig_con = H.make_origin_anchor_point("_orig")

    # 1. Stage Plate Perimeter Sketch: X=[-61, 61], Y=[-61.5, 54.5]
    if name == "Stage Plate Perimeter Sketch":
        return ents + [orig_pt], [orig_con] + H.constrain_rectangle(
            "rect.1.bottom", "rect.1.right", "rect.1.top", "rect.1.left",
            width_expr="#stage_width", height_expr="#stage_depth",
            anchor_point_id="_orig", anchor_corner_ref="rect.1.right.end",
            anchor_dx_expr="#stage_width / 2", anchor_dy_expr="54.5 mm",
            prefix="stp",
        )

    # 2. Underside Cavity + 3-Bay Rib Pocket Sketch
    if name == "Underside Cavity + 3-Bay Rib Pocket Sketch":
        ref_rect = _construction_rect("_ref_stage", -61.0, -61.5, 61.0, 54.5)
        cons: List[Dict[str, Any]] = [orig_con]
        # Outer stage construction reference perimeter
        cons += H.constrain_rectangle(
            "_ref_stage.bottom", "_ref_stage.right", "_ref_stage.top", "_ref_stage.left",
            width_expr="#stage_width", height_expr="#stage_depth",
            anchor_point_id="_orig", anchor_corner_ref="_ref_stage.right.end",
            anchor_dx_expr="#stage_width / 2", anchor_dy_expr="54.5 mm",
            prefix="rst",
        )
        # rect.1: Left & center cavity X=[-54, 28], Y=[-53.2, 47.3] (left wall 7mm, front rim 8.3mm, rear rim 7.2mm)
        cons += [
            MC("HORIZONTAL", entity="rect.1.bottom", constraint_id="c1_hb"),
            MC("HORIZONTAL", entity="rect.1.top", constraint_id="c1_ht"),
            MC("VERTICAL", entity="rect.1.right", constraint_id="c1_vr"),
            MC("VERTICAL", entity="rect.1.left", constraint_id="c1_vl"),
            MC("COINCIDENT", entities=["rect.1.bottom.end", "rect.1.right.start"], constraint_id="c1_c0"),
            MC("COINCIDENT", entities=["rect.1.right.end", "rect.1.top.start"], constraint_id="c1_c1"),
            MC("COINCIDENT", entities=["rect.1.top.end", "rect.1.left.start"], constraint_id="c1_c2"),
            MC("COINCIDENT", entities=["rect.1.left.end", "rect.1.bottom.start"], constraint_id="c1_c3"),
            MC("HORIZONTAL_DISTANCE", entities=["_ref_stage.left.start", "rect.1.left.start"], value="7 mm", constraint_id="c1_lw"),
            MC("HORIZONTAL_DISTANCE", entities=["rect.1.bottom.start", "rect.1.bottom.end"], value="#stage_width - 7 mm - #stage_rib_box_width", constraint_id="c1_w"),
            MC("VERTICAL_DISTANCE", entities=["_ref_stage.bottom.start", "rect.1.bottom.start"], value="8.3 mm", constraint_id="c1_fr"),
            MC("VERTICAL_DISTANCE", entities=["rect.1.top.start", "_ref_stage.top.start"], value="7.2 mm", constraint_id="c1_rr"),
        ]
        # rect.2: Bay 1 (front pocket) X=[32.79, 55.70], Y=[-53.2, -26.7], width=#stage_rib_pocket_width, right wall 5.3mm, len 26.5mm
        cons += H.constrain_rectangle(
            "rect.2.bottom", "rect.2.right", "rect.2.top", "rect.2.left",
            width_expr="#stage_rib_pocket_width", height_expr="26.5 mm",
            prefix="b1",
        ) + [
            MC("HORIZONTAL_DISTANCE", entities=["rect.2.right.start", "_ref_stage.right.start"], value="5.3 mm", constraint_id="b1_rw"),
            MC("VERTICAL_DISTANCE", entities=["_ref_stage.bottom.start", "rect.2.bottom.start"], value="8.3 mm", constraint_id="b1_fr"),
        ]
        # rect.3: Bay 2 (mid pocket) X=[32.79, 55.70], Y=[-21.7, 7.8], cross-rib 1 = 5.0mm, len 29.5mm
        cons += H.constrain_rectangle(
            "rect.3.bottom", "rect.3.right", "rect.3.top", "rect.3.left",
            width_expr="#stage_rib_pocket_width", height_expr="29.5 mm",
            prefix="b2",
        ) + [
            MC("HORIZONTAL_DISTANCE", entities=["rect.3.right.start", "_ref_stage.right.start"], value="5.3 mm", constraint_id="b2_rw"),
            MC("VERTICAL_DISTANCE", entities=["rect.2.top.start", "rect.3.bottom.start"], value="5 mm", constraint_id="b2_rib1"),
        ]
        # rect.4: Bay 3 (rear XY shaft bay) X=[32.79, 55.70], Y=[13.3, 47.3], cross-rib 2 = 5.5mm, len 34.0mm
        cons += H.constrain_rectangle(
            "rect.4.bottom", "rect.4.right", "rect.4.top", "rect.4.left",
            width_expr="#stage_rib_pocket_width", height_expr="34 mm",
            prefix="b3",
        ) + [
            MC("HORIZONTAL_DISTANCE", entities=["rect.4.right.start", "_ref_stage.right.start"], value="5.3 mm", constraint_id="b3_rw"),
            MC("VERTICAL_DISTANCE", entities=["rect.3.top.start", "rect.4.bottom.start"], value="5.5 mm", constraint_id="b3_rib2"),
        ]
        return ents + [orig_pt] + ref_rect, cons

    # 3. Inner Y-Carriage Plate + XY Bearing Block Sketch (direct numeric dims for one-off carriage)
    if name == "Inner Y-Carriage Plate + XY Bearing Block Sketch":
        cons = [orig_con]
        cons += H.constrain_rectangle(
            "rect.1.bottom", "rect.1.right", "rect.1.top", "rect.1.left",
            width_expr="82 mm", height_expr="88 mm",
            anchor_point_id="_orig", anchor_corner_ref="rect.1.right.end",
            anchor_dx_expr="28 mm", anchor_dy_expr="40.5 mm",
            prefix="yc",
        )
        cons += H.constrain_rectangle(
            "rect.2.bottom", "rect.2.right", "rect.2.top", "rect.2.left",
            width_expr="20.7 mm", height_expr="19 mm",
            anchor_point_id="_orig", anchor_corner_ref="rect.2.bottom.start",
            anchor_dx_expr="35 mm", anchor_dy_expr="15 mm",
            prefix="bb",
        )
        return ents + [orig_pt], cons

    # 4. Optical Aperture d34 Sketch
    if name == "Optical Aperture d34 Sketch":
        return ents, H.constrain_circle("circle.1", "34 mm", pin_to_origin=True, prefix="ap")

    # 5. Stage Rear X-Guide Channel Sketch: X=[-61, 61], Y=[41.0, 52.5] (122 x 11.5 mm recessed channel on MAIN)
    if name == "Stage Rear X-Guide Channel Sketch":
        return ents + [orig_pt], [orig_con] + H.constrain_rectangle(
            "rect.1.bottom", "rect.1.right", "rect.1.top", "rect.1.left",
            width_expr="#stage_width", height_expr="11.5 mm",
            anchor_point_id="_orig", anchor_corner_ref="rect.1.right.end",
            anchor_dx_expr="#stage_width / 2", anchor_dy_expr="52.5 mm",
            prefix="xgc",
        )

    # 6. X-Axis Sliding Rail Upper Bar Sketch: X=[-61.0, 76.5], Y=[41.25, 52.25] (137.5 x 11 mm separate body XRAIL)
    if name == "X-Axis Sliding Rail Upper Bar Sketch":
        return ents + [orig_pt], [orig_con] + H.constrain_rectangle(
            "rect.1.bottom", "rect.1.right", "rect.1.top", "rect.1.left",
            width_expr="137.5 mm", height_expr="11 mm",
            anchor_point_id="_orig", anchor_corner_ref="rect.1.right.end",
            anchor_dx_expr="76.5 mm", anchor_dy_expr="52.25 mm",
            prefix="xru",
        )

    # 7. X-Axis Sliding Rail Rack Housing Sketch: X=[-61.0, 76.5], Y=[41.25, 52.25]
    if name == "X-Axis Sliding Rail Rack Housing Sketch":
        return ents + [orig_pt], [orig_con] + H.constrain_rectangle(
            "rect.1.bottom", "rect.1.right", "rect.1.top", "rect.1.left",
            width_expr="137.5 mm", height_expr="11 mm",
            anchor_point_id="_orig", anchor_corner_ref="rect.1.right.end",
            anchor_dx_expr="76.5 mm", anchor_dy_expr="52.25 mm",
            prefix="xrh",
        )

    # 8. X-Axis Sliding Rail Rack Slot Sketch: X=[-58.5, 74.0], Y=[41.25, 50.25] (132.5 x 9 mm underside slot)
    if name == "X-Axis Sliding Rail Rack Slot Sketch":
        return ents + [orig_pt], [orig_con] + H.constrain_rectangle(
            "rect.1.bottom", "rect.1.right", "rect.1.top", "rect.1.left",
            width_expr="132.5 mm", height_expr="9 mm",
            anchor_point_id="_orig", anchor_corner_ref="rect.1.right.end",
            anchor_dx_expr="74 mm", anchor_dy_expr="50.25 mm",
            prefix="xrs",
        )

    # 9. Silver X-Rack Toothed Sketch (full-length sawtooth rack X=[-58.0, 74.0], Y=[43.0, 50.0])
    if name == "Silver X-Rack Toothed Sketch":
        ref_rect = _construction_rect("_ref_rack", -58.0, 43.0, 74.0, 50.0)
        cons = [orig_con] + H.constrain_rectangle(
            "_ref_rack.bottom", "_ref_rack.right", "_ref_rack.top", "_ref_rack.left",
            width_expr="132 mm", height_expr="7 mm",
            anchor_point_id="_orig", anchor_corner_ref="_ref_rack.right.end",
            anchor_dx_expr="74 mm", anchor_dy_expr="50 mm",
            prefix="rrk",
        ) + _fix_closed_loop(eids, "rk")
        return ents + [orig_pt] + ref_rect, cons

    # 9. Abbe Condenser Profile Sketch (Front plane revolve, cd_0..cd_9, axis=cd_9 at X=0)
    if name == "Abbe Condenser Profile Sketch":
        cons = [orig_con]
        # Loop closure
        for i in range(10):
            cons.append(MC("COINCIDENT", entities=[f"cd_{i}.end", f"cd_{(i + 1) % 10}.start"], constraint_id=f"cd_co{i}"))
        # Horizontal & vertical segments (10 DOFs)
        for i in (0, 2, 4, 6, 8):
            cons.append(MC("HORIZONTAL", entity=f"cd_{i}", constraint_id=f"cd_h{i}"))
        for i in (1, 3, 5, 7, 9):
            cons.append(MC("VERTICAL", entity=f"cd_{i}", constraint_id=f"cd_v{i}"))
        # Pin axis cd_9 to X=0 via COINCIDENT(_orig, cd_9) (1 DOF)
        cons.append(MC("COINCIDENT", entities=["_orig", "cd_9"], constraint_id="cd_axis_x0"))
        # 4 radial dimensions from axis X=0 (4 DOFs)
        cons += [
            MC("HORIZONTAL_DISTANCE", entities=["cd_9.end", "cd_1.start"], value="23 mm", constraint_id="cd_r_iris"),
            MC("HORIZONTAL_DISTANCE", entities=["cd_9.end", "cd_3.start"], value="25.5 mm", constraint_id="cd_r_flange"),
            MC("HORIZONTAL_DISTANCE", entities=["cd_9.end", "cd_5.start"], value="19 mm", constraint_id="cd_r_barrel"),
            MC("HORIZONTAL_DISTANCE", entities=["cd_9.end", "cd_7.start"], value="14.5 mm", constraint_id="cd_r_recess"),
        ]
        # 5 Z-height dimensions from Origin Z=0 (5 DOFs; [smaller, larger] => [cd_*, _orig]) -> total 20/20 DOFs!
        cons += [
            MC("VERTICAL_DISTANCE", entities=["cd_0.start", "_orig"], value="45 mm", constraint_id="cd_z_bot"),
            MC("VERTICAL_DISTANCE", entities=["cd_2.start", "_orig"], value="36 mm", constraint_id="cd_z_iris_top"),
            MC("VERTICAL_DISTANCE", entities=["cd_4.start", "_orig"], value="26 mm", constraint_id="cd_z_flange_top"),
            MC("VERTICAL_DISTANCE", entities=["cd_6.start", "_orig"], value="14 mm", constraint_id="cd_z_barrel_top"),
            MC("VERTICAL_DISTANCE", entities=["cd_8.end", "_orig"], value="15.5 mm", constraint_id="cd_z_recess_bot"),
        ]
        return ents + [orig_pt], cons

    # 10. Condenser Top Lens Profile Sketch (Front plane revolve, ln_0..ln_4, axis=ln_4 at X=0)
    if name == "Condenser Top Lens Profile Sketch":
        cons = [orig_con]
        for i in range(5):
            cons.append(MC("COINCIDENT", entities=[f"ln_{i}.end", f"ln_{(i + 1) % 5}.start"], constraint_id=f"ln_co{i}"))
        cons += [
            MC("HORIZONTAL", entity="ln_0", constraint_id="ln_h0"),
            MC("VERTICAL", entity="ln_1", constraint_id="ln_v1"),
            MC("VERTICAL", entity="ln_4", constraint_id="ln_v4"),
            MC("COINCIDENT", entities=["_orig", "ln_4"], constraint_id="ln_axis_x0"),
            MC("VERTICAL_DISTANCE", entities=["ln_0.start", "_orig"], value="15.5 mm", constraint_id="ln_z_bot"),
            MC("HORIZONTAL_DISTANCE", entities=["ln_0.start", "ln_0.end"], value="14.5 mm", constraint_id="ln_r_outer"),
            MC("VERTICAL_DISTANCE", entities=["ln_1.start", "ln_1.end"], value="0.7 mm", constraint_id="ln_edge_h"),
            MC("VERTICAL_DISTANCE", entities=["ln_4.end", "ln_4.start"], value="1.7 mm", constraint_id="ln_ctr_h"),
            MC("HORIZONTAL_DISTANCE", entities=["ln_4.start", "ln_2.end"], value="9 mm", constraint_id="ln_mid_r"),
            MC("VERTICAL_DISTANCE", entities=["ln_2.end", "_orig"], value="14.1 mm", constraint_id="ln_mid_z"),
        ]
        return ents + [orig_pt], cons

    # 11. Iris Lever Arm Sketch (4-edge tapered arm centered along ray (0,0)->(-28,-24))
    if name == "Iris Lever Arm Sketch":
        th = math.atan2(-24.0, -28.0)
        p_in = _point("_p_in", (20.0 * math.cos(th), 20.0 * math.sin(th)), construction=True)
        cl = _line("_cl_iris", (0.0, 0.0), (-28.0, -24.0), construction=True)
        cons = [orig_con]
        for i in range(4):
            cons.append(MC("COINCIDENT", entities=[f"iv_{i}.end", f"iv_{(i + 1) % 4}.start"], constraint_id=f"iv_co{i}"))
        cons += [
            MC("COINCIDENT", entities=["_cl_iris.start", "_orig"], constraint_id="iv_cl_orig"),
            MC("HORIZONTAL_DISTANCE", entities=["_cl_iris.end", "_orig"], value="28 mm", constraint_id="iv_tip_x"),
            MC("VERTICAL_DISTANCE", entities=["_cl_iris.end", "_orig"], value="24 mm", constraint_id="iv_tip_y"),
            MC("COINCIDENT", entities=["_p_in", "_cl_iris"], constraint_id="iv_pin_on"),
            MC("DISTANCE", entities=["_orig", "_p_in"], value="20 mm", direction="MINIMUM", constraint_id="iv_r_in"),
            MC("COINCIDENT", entities=["_cl_iris.end", "iv_1"], constraint_id="iv_outer_on"),
            MC("PERPENDICULAR", entities=["iv_1", "_cl_iris"], constraint_id="iv_outer_perp"),
            MC("DISTANCE", entities=["_cl_iris.end", "iv_1.start"], value="1.5 mm", direction="MINIMUM", constraint_id="iv_outer_hw"),
            MC("DISTANCE", entities=["iv_1.start", "iv_1.end"], value="3 mm", direction="MINIMUM", constraint_id="iv_outer_w"),
            MC("COINCIDENT", entities=["_p_in", "iv_3"], constraint_id="iv_inner_on"),
            MC("PERPENDICULAR", entities=["iv_3", "_cl_iris"], constraint_id="iv_inner_perp"),
            MC("DISTANCE", entities=["_p_in", "iv_3.start"], value="2 mm", direction="MINIMUM", constraint_id="iv_inner_hw"),
            MC("DISTANCE", entities=["iv_3.start", "iv_3.end"], value="4 mm", direction="MINIMUM", constraint_id="iv_inner_w"),
        ]
        return ents + [orig_pt, cl, p_in], cons

    # 12. Iris Lever Knob Tip Sketch: (-28, -24), d6 (both negative -> [center, _orig])
    if name == "Iris Lever Knob Tip Sketch":
        return ents + [orig_pt], [
            orig_con,
            MC("HORIZONTAL_DISTANCE", entities=["circle.1.center", "_orig"], value="28 mm", constraint_id="ikt_dx"),
            MC("VERTICAL_DISTANCE", entities=["circle.1.center", "_orig"], value="24 mm", constraint_id="ikt_dy"),
            MC("DIAMETER", entity="circle.1", value="6 mm", constraint_id="ikt_dia"),
        ]

    # 13. XY Bearing Bushing Sketch: (45.5, 24.5), d17.5
    if name == "XY Bearing Bushing Sketch":
        return ents + [orig_pt], [orig_con] + H.constrain_circle(
            "circle.1", "17.5 mm", origin_point_id="_orig", dx_expr="45.5 mm", dy_expr="24.5 mm", prefix="xyb"
        )

    # 14. XY Pinion Shaft Neck Sketch: 80-edge 20-tooth pinion at (45.5, 24.5), OD 13.5 / root 12.2
    if name == "XY Pinion Shaft Neck Sketch":
        c_od = _circle("_ref_od", (45.5, 24.5), 6.75, construction=True)
        c_rt = _circle("_ref_root", (45.5, 24.5), 6.1, construction=True)
        cons = [orig_con] + H.constrain_circle(
            "_ref_od", "13.5 mm", origin_point_id="_orig", dx_expr="45.5 mm", dy_expr="24.5 mm", prefix="pnod"
        ) + [
            MC("CONCENTRIC", entities=["_ref_root", "_ref_od"], constraint_id="pnrt_con"),
            MC("DIAMETER", entity="_ref_root", value="12.2 mm", constraint_id="pnrt_dia"),
        ] + _fix_closed_loop(eids, "pn")
        return ents + [orig_pt, c_od, c_rt], cons

    # 15. Upper Y-Knob Top Collar Sketch: (45.5, 24.5), #xy_knob_upper_dia (24.5 mm)
    if name == "Upper Y-Knob Top Collar Sketch":
        return ents + [orig_pt], [orig_con] + H.constrain_circle(
            "circle.1", "#xy_knob_upper_dia", origin_point_id="_orig", dx_expr="45.5 mm", dy_expr="24.5 mm", prefix="uy_top"
        )

    # 16. Upper Y-Knob 14-Flute Barrel Sketch: 56-edge at (45.5, 24.5)
    if name == "Upper Y-Knob 14-Flute Barrel Sketch":
        r_u1 = 12.25 - 2.5 * math.tan(math.radians(3.5))
        c_od = _circle("_ref_od", (45.5, 24.5), r_u1, construction=True)
        c_rt = _circle("_ref_root", (45.5, 24.5), r_u1 - 0.7, construction=True)
        cons = [orig_con] + H.constrain_circle(
            "_ref_od", "#xy_knob_upper_dia - 2 * 2.5 mm * tan(3.5 deg)",
            origin_point_id="_orig", dx_expr="45.5 mm", dy_expr="24.5 mm", prefix="ufod",
        ) + [
            MC("CONCENTRIC", entities=["_ref_root", "_ref_od"], constraint_id="ufrt_con"),
            MC("DIAMETER", entity="_ref_root", value="#xy_knob_upper_dia - 2 * 2.5 mm * tan(3.5 deg) - 1.4 mm", constraint_id="ufrt_dia"),
        ] + _fix_closed_loop(eids, "uf")
        return ents + [orig_pt, c_od, c_rt], cons

    # 17. Upper Y-Knob Bottom Collar Sketch: (45.5, 24.5), d = #xy_knob_upper_dia - 2*32.5*tan(3.5 deg)
    if name == "Upper Y-Knob Bottom Collar Sketch":
        return ents + [orig_pt], [orig_con] + H.constrain_circle(
            "circle.1", "#xy_knob_upper_dia - 2 * 32.5 mm * tan(3.5 deg)",
            origin_point_id="_orig", dx_expr="45.5 mm", dy_expr="24.5 mm", prefix="uy_bot",
        )

    # 18. Lower X-Knob Top Collar Sketch: (45.5, 24.5), #xy_knob_lower_dia (16.5 mm)
    if name == "Lower X-Knob Top Collar Sketch":
        return ents + [orig_pt], [orig_con] + H.constrain_circle(
            "circle.1", "#xy_knob_lower_dia", origin_point_id="_orig", dx_expr="45.5 mm", dy_expr="24.5 mm", prefix="lx_top"
        )

    # 19. Lower X-Knob 14-Flute Barrel Sketch: 56-edge at (45.5, 24.5)
    if name == "Lower X-Knob 14-Flute Barrel Sketch":
        r_l0 = 8.25 - 1.5 * math.tan(math.radians(2.9))
        c_od = _circle("_ref_od", (45.5, 24.5), r_l0, construction=True)
        c_rt = _circle("_ref_root", (45.5, 24.5), r_l0 - 0.6, construction=True)
        cons = [orig_con] + H.constrain_circle(
            "_ref_od", "#xy_knob_lower_dia - 2 * 1.5 mm * tan(2.9 deg)",
            origin_point_id="_orig", dx_expr="45.5 mm", dy_expr="24.5 mm", prefix="lfod",
        ) + [
            MC("CONCENTRIC", entities=["_ref_root", "_ref_od"], constraint_id="lfrt_con"),
            MC("DIAMETER", entity="_ref_root", value="#xy_knob_lower_dia - 2 * 1.5 mm * tan(2.9 deg) - 1.2 mm", constraint_id="lfrt_dia"),
        ] + _fix_closed_loop(eids, "lf")
        return ents + [orig_pt, c_od, c_rt], cons

    # 20. Lower X-Knob Bottom Collar Sketch: (45.5, 24.5), d = #xy_knob_lower_dia - 2*24*tan(2.9 deg)
    if name == "Lower X-Knob Bottom Collar Sketch":
        return ents + [orig_pt], [orig_con] + H.constrain_circle(
            "circle.1", "#xy_knob_lower_dia - 2 * 24 mm * tan(2.9 deg)",
            origin_point_id="_orig", dx_expr="45.5 mm", dy_expr="24.5 mm", prefix="lx_bot",
        )

    # 21. Silver Slide Holder Plate Sketch (6-edge L-plate hp_0..hp_5)
    if name == "Silver Slide Holder Plate Sketch":
        cons = [orig_con]
        for i in range(6):
            cons.append(MC("COINCIDENT", entities=[f"hp_{i}.end", f"hp_{(i + 1) % 6}.start"], constraint_id=f"hp_co{i}"))
        for i in (0, 2, 4):
            cons.append(MC("HORIZONTAL", entity=f"hp_{i}", constraint_id=f"hp_h{i}"))
        for i in (1, 3, 5):
            cons.append(MC("VERTICAL", entity=f"hp_{i}", constraint_id=f"hp_v{i}"))
        cons += [
            MC("HORIZONTAL_DISTANCE", entities=["hp_5.start", "_orig"], value="56 mm", constraint_id="hp_x_left"),
            MC("HORIZONTAL_DISTANCE", entities=["hp_0.start", "hp_0.end"], value="18 mm", constraint_id="hp_arm_w"),
            MC("HORIZONTAL_DISTANCE", entities=["_orig", "hp_3.start"], value="35 mm", constraint_id="hp_x_right"),
            MC("VERTICAL_DISTANCE", entities=["hp_0.start", "_orig"], value="18 mm", constraint_id="hp_y_front"),
            MC("VERTICAL_DISTANCE", entities=["_orig", "hp_2.start"], value="22 mm", constraint_id="hp_y_bar_in"),
            MC("VERTICAL_DISTANCE", entities=["hp_3.start", "hp_3.end"], value="19.25 mm", constraint_id="hp_bar_d"),
        ]
        return ents + [orig_pt], cons

    # 22. Slide Holder Pivot Boss Sketch: (-47, -18), d18 (both negative -> [center, _orig])
    if name == "Slide Holder Pivot Boss Sketch":
        return ents + [orig_pt], [
            orig_con,
            MC("HORIZONTAL_DISTANCE", entities=["circle.1.center", "_orig"], value="47 mm", constraint_id="piv_dx"),
            MC("VERTICAL_DISTANCE", entities=["circle.1.center", "_orig"], value="18 mm", constraint_id="piv_dy"),
            MC("DIAMETER", entity="circle.1", value="18 mm", constraint_id="piv_dia"),
        ]

    # 23. Slide Holder Spring Finger Sketch (39-edge tapered Bezier blade from (-47,-18) to (+6,-34))
    if name == "Slide Holder Spring Finger Sketch":
        cl = _line("_cl_finger", (-47.0, -18.0), (6.0, -34.0), construction=True)
        tip_c = _circle("_ref_tip", (6.0, -34.0), 2.0, construction=True)
        cons = [
            orig_con,
            MC("HORIZONTAL_DISTANCE", entities=["_cl_finger.start", "_orig"], value="47 mm", constraint_id="sf_px"),
            MC("VERTICAL_DISTANCE", entities=["_cl_finger.start", "_orig"], value="18 mm", constraint_id="sf_py"),
            MC("HORIZONTAL_DISTANCE", entities=["_orig", "_cl_finger.end"], value="6 mm", constraint_id="sf_tx"),
            MC("VERTICAL_DISTANCE", entities=["_cl_finger.end", "_orig"], value="34 mm", constraint_id="sf_ty"),
            MC("COINCIDENT", entities=["_ref_tip.center", "_cl_finger.end"], constraint_id="sf_tc"),
            MC("DIAMETER", entity="_ref_tip", value="4 mm", constraint_id="sf_td"),
        ] + _fix_closed_loop(eids, "sf")
        return ents + [orig_pt, cl, tip_c], cons

    # 24. Slide Holder Release Lever Sketch (9-edge tapered lever from (-47,-18) to (-66,-24), 6->4mm)
    if name == "Slide Holder Release Lever Sketch":
        cl = _line("_cl_lev", (-47.0, -18.0), (-66.0, -24.0), construction=True)
        tip_c = _circle("_ref_tip", (-66.0, -24.0), 2.0, construction=True)
        cons = [orig_con]
        for i in range(9):
            cons.append(MC("COINCIDENT", entities=[f"rl_{i}.end", f"rl_{(i + 1) % 9}.start"], constraint_id=f"rl_co{i}"))
        cons += [
            MC("HORIZONTAL_DISTANCE", entities=["_cl_lev.start", "_orig"], value="47 mm", constraint_id="rl_px"),
            MC("VERTICAL_DISTANCE", entities=["_cl_lev.start", "_orig"], value="18 mm", constraint_id="rl_py"),
            MC("HORIZONTAL_DISTANCE", entities=["_cl_lev.end", "_orig"], value="66 mm", constraint_id="rl_tx"),
            MC("VERTICAL_DISTANCE", entities=["_cl_lev.end", "_orig"], value="24 mm", constraint_id="rl_ty"),
            MC("COINCIDENT", entities=["_ref_tip.center", "_cl_lev.end"], constraint_id="rl_tc"),
            MC("DIAMETER", entity="_ref_tip", value="4 mm", constraint_id="rl_td"),
            # Exact-DOF base width lock on rl_8 (locks rl_8.start and rl_8.end = rl_0.start & rl_7.end)
            MC("COINCIDENT", entities=["_cl_lev.start", "rl_8"], constraint_id="rl_base_on"),
            MC("PERPENDICULAR", entities=["rl_8", "_cl_lev"], constraint_id="rl_base_perp"),
            MC("DISTANCE", entities=["_cl_lev.start", "rl_8.start"], value="3 mm", direction="MINIMUM", constraint_id="rl_base_hw"),
            MC("DISTANCE", entities=["rl_8.start", "rl_8.end"], value="6 mm", direction="MINIMUM", constraint_id="rl_base_w"),
        ]
        # Lock the 7 tip-cap vertices rl_1.start .. rl_7.start cleanly (exact 14 DOFs remaining -> 0 free, 0 redundant!)
        for i in range(1, 8):
            cons.append(MC("FIX", entity=f"rl_{i}.start", constraint_id=f"rl_fx{i}"))
        return ents + [orig_pt, cl, tip_c], cons

    # 25. Slide Holder Knurled Thumbscrews Sketch (2x 18-flute circles at (-34, +32) and (+24, +32), d9)
    if name == "Slide Holder Knurled Thumbscrews Sketch":
        ca = _circle("_ref_ta", (-34.0, 32.0), 4.5, construction=True)
        cb = _circle("_ref_tb", (24.0, 32.0), 4.5, construction=True)
        ta_ids = [eid for eid in eids if eid.startswith("ta_")]
        tb_ids = [eid for eid in eids if eid.startswith("tb_")]
        cons = [
            orig_con,
            MC("HORIZONTAL_DISTANCE", entities=["_ref_ta.center", "_orig"], value="34 mm", constraint_id="tsa_dx"),
            MC("VERTICAL_DISTANCE", entities=["_orig", "_ref_ta.center"], value="32 mm", constraint_id="tsa_dy"),
            MC("DIAMETER", entity="_ref_ta", value="9 mm", constraint_id="tsa_dia"),
        ] + H.constrain_circle(
            "_ref_tb", "9 mm", origin_point_id="_orig", dx_expr="24 mm", dy_expr="32 mm", prefix="tsb"
        ) + _fix_closed_loop(ta_ids, "ta") + _fix_closed_loop(tb_ids, "tb")
        return ents + [orig_pt, ca, cb], cons

    raise RuntimeError(f"Unhandled sketch: {name!r}")


async def main(start_idx: int = 1, only_idxs: set | None = None, audit_only: bool = False) -> None:
    creds = OnshapeCredentials(access_key=os.environ["ONSHAPE_ACCESS_KEY"], secret_key=os.environ["ONSHAPE_SECRET_KEY"])
    async with OnshapeClient(creds) as c:
        bd_before = await H.get_bodydetails_raw(c, E)
        if not audit_only:
            feats_resp = await c.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{E}/features")
            sketches = [f for f in feats_resp.get("features", []) if f.get("featureType") == "newSketch"]
            print(f"Found {len(sketches)} sketches in Stage & Underside v2 ({E}); updating only={sorted(only_idxs) if only_idxs else f'>={start_idx}'}")

            for idx, sk in enumerate(sketches, 1):
                if only_idxs is not None and idx not in only_idxs:
                    continue
                if only_idxs is None and idx < start_idx:
                    continue
                new_ents, new_cons = build_constraints_for_sketch(sk)
                await H.update_sketch_in_place(c, E, sk, new_entities=new_ents, new_constraints=new_cons)

        # Full post-update audit (1 GET /features + 1 GET /bodydetails)
        feats_after = await c.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{E}/features")
        states_raw = feats_after.get("featureStates", [])
        if isinstance(states_raw, dict):
            state_items = list(states_raw.items())
        else:
            state_items = [(s.get("key", ""), s.get("value", {})) for s in states_raw]
        bad = [(k, v) for k, v in state_items if (v or {}).get("featureStatus") not in ("OK", "INFO")]
        print(f"\n=== AUDIT: total_features={len(feats_after.get('features', []))}, feature_states={len(state_items)}, non-OK={len(bad)} ===")
        if bad:
            raise RuntimeError(f"Non-OK feature states after update: {bad}")

        total_cons = 0
        total_dims = 0
        total_vars = 0
        dim_types = {"DISTANCE", "DIAMETER", "RADIUS", "ANGLE", "LENGTH"}
        sk_count = 0
        for f in feats_after.get("features", []):
            if f.get("featureType") != "newSketch":
                continue
            sk_count += 1
            cs = f.get("constraints", [])
            dims = [x for x in cs if x.get("constraintType") in dim_types]
            vdims = [x for x in dims if any("#" in str(p.get("expression", "")) for p in x.get("parameters", []))]
            non_co = [x for x in cs if x.get("constraintType") != "COINCIDENT"]
            assert len(non_co) > 0 and len(dims) > 0, f"Sketch {f['name']!r} missing non-COINCIDENT/dim constraints!"
            total_cons += len(cs)
            total_dims += len(dims)
            total_vars += len(vdims)
            print(f"  {sk_count:2d}. {f['name']:48s} | cons={len(cs):3d} dims={len(dims):2d} vars={len(vdims):2d}")

        bd_after = bd_before if audit_only else await H.get_bodydetails_raw(c, E)
        bboxes_after = {b["id"]: _bbox(b) for b in bd_after["bodies"]}
        expected_bodies = {
            "JHD":  (-61.00, 76.50, -61.50, 54.50, -17.00,  5.50),
            "JpD":  (-31.00, 25.50, -24.00,  0.00, -45.00,-14.00),
            "JsD":  (-14.50, 14.50,   0.00,  0.00, -15.50,-13.80),
            "J4D":  ( 36.75, 54.25,  17.77, 31.23, -26.00,-13.50),
            "RBBD": ( 33.29, 57.71,  12.40, 36.60, -61.00,-26.00),
            "RYBD": ( 37.25, 53.75,  16.33, 32.67, -88.00,-61.00),
            "JmD":  ( 61.00, 74.00,  43.00, 50.00,  -9.00, -3.00),
            "R0BD": (-67.95, 35.00, -35.97, 43.50,   0.00, 12.30),
        }
        assert set(expected_bodies.keys()) == set(bboxes_after.keys()), f"Body IDs changed! expected={expected_bodies.keys()} got={bboxes_after.keys()}"
        max_drift = 0.0
        for bid, b_exp in expected_bodies.items():
            b1 = bboxes_after[bid]
            drift = max(abs(a - b) for a, b in zip(b_exp, b1))
            max_drift = max(max_drift, drift)
            print(f"  body {bid:6s} X=[{b1[0]:7.2f},{b1[1]:7.2f}] Y=[{b1[2]:7.2f},{b1[3]:7.2f}] Z=[{b1[4]:7.2f},{b1[5]:7.2f}] drift_vs_pass3={drift:.4f} mm")

        mate = H.find_planar_face_in_bd(bd_after, normal_approx=(0, 0, -1), body_id="JpD",
                                        origin_pred=lambda om, f: abs(om[2] + 45.0) < 0.01)
        print(f"\nSUMMARY: {sk_count}/25 sketches OK, 0 ERROR/WARNING, total_cons={total_cons}, dims={total_dims}, var_dims={total_vars}, max_drift={max_drift:.4f} mm, mate_face={mate['id']} on JpD")
        assert mate["id"] == "RuBS", f"Expected mate face RuBS, got {mate['id']}"
        assert max_drift < 0.02, f"Unexpected geometry drift: {max_drift:.4f} mm"


if __name__ == "__main__":
    import sys
    s = 1
    only = None
    if "--start" in sys.argv:
        s = int(sys.argv[sys.argv.index("--start") + 1])
    if "--only" in sys.argv:
        only = {int(x) for x in sys.argv[sys.argv.index("--only") + 1].split(",")}
    asyncio.run(main(start_idx=s, only_idxs=only, audit_only=("--audit-only" in sys.argv)))
