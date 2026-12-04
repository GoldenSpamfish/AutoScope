"""Lean, high-fidelity native Onshape CAD feature builders (extrude with draft/offset/scope, revolve, fillet, chamfer, colors)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from onshape_mcp.api.client import OnshapeClient
from onshape_mcp.builders._units import parse_length
from onshape_mcp.builders.sketch import SketchBuilder

DOC_ID = "120e8af9f0545fb54a205133"
WS_ID = "2f10e8d520dd39fa06f890f4"
VS_ID = "628b14d32b6dc98b6056b807"

SPEC_PATH = Path(r"c:\Code\Microscope\scans\analysis\microscope_spec.json")
TABS_V2_PATH = Path(r"c:\Code\Microscope\scans\analysis\tabs_v2.json")
TABS_MOD_PATH = Path(r"c:\Code\Microscope\scans\analysis\tabs_mod.json")
XL430_SPEC_PATH = Path(r"c:\Code\Microscope\scans\analysis\xl430_spec.json")

# Realistic microscope material colors (RGB 0..255)
COLOR_ENAMEL_WHITE = {"red": 236, "green": 233, "blue": 225}
COLOR_MATTE_BLACK = {"red": 34, "green": 37, "blue": 42}
COLOR_DARK_RUBBER = {"red": 26, "green": 28, "blue": 31}
COLOR_CHROME_SILVER = {"red": 204, "green": 209, "blue": 215}
COLOR_RED_CAP = {"red": 205, "green": 42, "blue": 36}
COLOR_GLASS_FROSTED = {"red": 182, "green": 196, "blue": 206}
COLOR_OBJ_BLUE = {"red": 35, "green": 115, "blue": 205}
COLOR_OBJ_YELLOW = {"red": 225, "green": 180, "blue": 30}
COLOR_OBJ_RED = {"red": 200, "green": 45, "blue": 40}


def load_spec() -> Dict[str, Any]:
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))


def load_v2_tabs() -> Dict[str, str]:
    return json.loads(TABS_V2_PATH.read_text(encoding="utf-8"))


def load_mod_tabs() -> Dict[str, str]:
    return json.loads(TABS_MOD_PATH.read_text(encoding="utf-8"))


def load_xl430_spec() -> Dict[str, Any]:
    return json.loads(XL430_SPEC_PATH.read_text(encoding="utf-8"))


async def get_standard_planes(client: OnshapeClient, elem_id: str) -> Dict[str, str]:
    """Fetch Top, Front, Right deterministic plane IDs in ONE single API call."""
    # Standard Onshape default plane deterministic IDs are always: Top='JDC', Front='JCC', Right='JEC'
    # Verify via 1 GET /features on fresh Part Studio!
    feats = await client.get(f"/api/v9/partstudios/d/{DOC_ID}/w/{WS_ID}/e/{elem_id}/features")
    # Also map via defaultFeatures or fallback standard IDs
    # Note: in Onshape, standard plane deterministic IDs are ALWAYS Top=JDC, Front=JCC, Right=JEC; verify via eval only if needed.
    return {"Front": "JCC", "Top": "JDC", "Right": "JEC"}


async def post_feature_lean(client: OnshapeClient, elem_id: str, name: str, payload: dict) -> str:
    """POST a feature in 1 single API call and check featureStatus directly from the response."""
    path = f"/api/v9/partstudios/d/{DOC_ID}/w/{WS_ID}/e/{elem_id}/features"
    resp = await client.post(path, data=payload)
    state = resp.get("featureState") or {}
    status = state.get("featureStatus", "UNKNOWN")
    fid = (resp.get("feature") or {}).get("featureId", "")
    print(f"[{status:7s}] {name:48s} -> id={fid}")
    if status not in ("OK", "INFO"):
        raise RuntimeError(f"Feature {name!r} failed: status={status} state={state}")
    return fid


def add_polygon(sk: SketchBuilder, pts: List[Tuple[float, float]], prefix: str = "p") -> None:
    n = len(pts)
    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        sk.add_entity_spec({
            "type": "line",
            "id": f"{prefix}_{i}",
            "start": [round(p1[0], 4), round(p1[1], 4)],
            "end": [round(p2[0], 4), round(p2[1], 4)],
        })
    for i in range(n):
        nxt = (i + 1) % n
        sk.add_constraint_spec({"type": "COINCIDENT", "entities": [f"{prefix}_{i}.end", f"{prefix}_{nxt}.start"]})


def make_slotted_knob_polygon(
    r_outer: float,
    r_slot: float,
    num_ribs: int,
    rib_fraction: float = 0.54,
) -> List[Tuple[float, float]]:
    """Closed polygon of alternating smooth ribs and axial flutes for tapered knobs."""
    pts: List[Tuple[float, float]] = []
    step = 2.0 * math.pi / num_ribs
    rib_half = 0.5 * step * rib_fraction
    trans = 0.06 * step
    for k in range(num_ribs):
        c = k * step
        for ang, r in [
            (c - rib_half - trans, r_slot),
            (c - rib_half, r_outer),
            (c + rib_half, r_outer),
            (c + rib_half + trans, r_slot),
        ]:
            pts.append((r * math.cos(ang), r * math.sin(ang)))
    return pts


def build_extrude(
    name: str,
    sketch_feature_id: str,
    depth: Union[float, int, str],
    *,
    variable_depth: Optional[str] = None,
    operation_type: str = "ADD",
    opposite_direction: bool = False,
    symmetric: bool = False,
    draft_angle_deg: Optional[float] = None,
    draft_inward: bool = True,
    scope_body_ids: Optional[List[str]] = None,
    start_offset_mm: Optional[float] = None,
    start_offset_opposite: bool = False,
) -> Dict[str, Any]:
    if variable_depth:
        depth_expr = f"#{variable_depth}"
        depth_m = 0.0
    else:
        parsed = parse_length(depth)
        depth_expr = parsed.expression
        depth_m = parsed.meters

    params: List[Dict[str, Any]] = [
        {
            "btType": "BTMParameterQueryList-148",
            "queries": [
                {
                    "btType": "BTMIndividualSketchRegionQuery-140",
                    "queryStatement": None,
                    "filterInnerLoops": True,
                    "queryString": f'query = qSketchRegion(id + "{sketch_feature_id}", true);',
                    "featureId": sketch_feature_id,
                    "deterministicIds": [],
                }
            ],
            "parameterId": "entities",
        },
        {
            "btType": "BTMParameterEnum-145",
            "namespace": "",
            "enumName": "NewBodyOperationType",
            "value": operation_type,
            "parameterId": "operationType",
        },
        {
            "btType": "BTMParameterQuantity-147",
            "isInteger": False,
            "value": depth_m,
            "units": "",
            "expression": depth_expr,
            "parameterId": "depth",
        },
        {
            "btType": "BTMParameterBoolean-144",
            "value": opposite_direction,
            "parameterId": "oppositeDirection",
        },
        {
            "btType": "BTMParameterBoolean-144",
            "value": symmetric,
            "parameterId": "symmetric",
        },
    ]

    if start_offset_mm is not None and abs(start_offset_mm) > 1e-6:
        params.extend([
            {"btType": "BTMParameterBoolean-144", "value": True, "parameterId": "startOffset"},
            {"btType": "BTMParameterEnum-145", "namespace": "", "enumName": "StartOffsetType", "value": "BLIND", "parameterId": "startOffsetBound"},
            {"btType": "BTMParameterQuantity-147", "isInteger": False, "value": abs(start_offset_mm) / 1000.0, "units": "", "expression": f"{abs(start_offset_mm):.3f} mm", "parameterId": "startOffsetDistance"},
            {"btType": "BTMParameterBoolean-144", "value": start_offset_opposite, "parameterId": "startOffsetOppositeDirection"},
        ])

    if draft_angle_deg is not None and abs(draft_angle_deg) > 1e-6:
        params.extend([
            {"btType": "BTMParameterBoolean-144", "value": True, "parameterId": "hasDraft"},
            {
                "btType": "BTMParameterQuantity-147",
                "isInteger": False,
                "value": math.radians(abs(draft_angle_deg)),
                "units": "",
                "expression": f"{abs(draft_angle_deg):.3f} deg",
                "parameterId": "draftAngle",
            },
            {"btType": "BTMParameterBoolean-144", "value": draft_inward, "parameterId": "draftPullDirection"},
        ])

    if operation_type in ("ADD", "REMOVE", "INTERSECT"):
        if scope_body_ids:
            params.extend([
                {"btType": "BTMParameterBoolean-144", "value": False, "parameterId": "defaultScope"},
                {
                    "btType": "BTMParameterQueryList-148",
                    "queries": [{"btType": "BTMIndividualQuery-138", "deterministicIds": list(scope_body_ids)}],
                    "parameterId": "booleanScope",
                },
            ])
        else:
            params.append({"btType": "BTMParameterBoolean-144", "value": True, "parameterId": "defaultScope"})

    return {
        "btType": "BTFeatureDefinitionCall-1406",
        "feature": {
            "btType": "BTMFeature-134",
            "featureType": "extrude",
            "name": name,
            "suppressed": False,
            "namespace": "",
            "parameters": params,
        },
    }


def build_revolve(
    name: str,
    sketch_feature_id: str,
    axis_entity_id: str,
    *,
    operation_type: str = "NEW",
    full: bool = True,
    angle_deg: float = 360.0,
    scope_body_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    params: List[Dict[str, Any]] = [
        {
            "btType": "BTMParameterEnum-145",
            "namespace": "",
            "enumName": "NewBodyOperationType",
            "value": operation_type,
            "parameterId": "operationType",
        },
        {
            "btType": "BTMParameterQueryList-148",
            "queries": [
                {
                    "btType": "BTMIndividualSketchRegionQuery-140",
                    "queryStatement": None,
                    "filterInnerLoops": True,
                    "queryString": f'query = qSketchRegion(id + "{sketch_feature_id}", true);',
                    "featureId": sketch_feature_id,
                    "deterministicIds": [],
                }
            ],
            "parameterId": "entities",
        },
        {
            "btType": "BTMParameterQueryList-148",
            "queries": [
                {
                    "btType": "BTMIndividualQuery-138",
                    "queryString": f'query = sketchEntityQuery(id + "{sketch_feature_id}", EntityType.EDGE, "{axis_entity_id}");',
                    "deterministicIds": [],
                }
            ],
            "parameterId": "axis",
        },
        {
            "btType": "BTMParameterBoolean-144",
            "value": full,
            "parameterId": "fullRevolve",
        },
    ]
    if not full:
        params.append({
            "btType": "BTMParameterQuantity-147",
            "isInteger": False,
            "value": math.radians(angle_deg),
            "units": "",
            "expression": f"{angle_deg} deg",
            "parameterId": "angle",
        })
    if operation_type in ("ADD", "REMOVE", "INTERSECT"):
        if scope_body_ids:
            params.extend([
                {"btType": "BTMParameterBoolean-144", "value": False, "parameterId": "defaultScope"},
                {
                    "btType": "BTMParameterQueryList-148",
                    "queries": [{"btType": "BTMIndividualQuery-138", "deterministicIds": list(scope_body_ids)}],
                    "parameterId": "booleanScope",
                },
            ])
        else:
            params.append({"btType": "BTMParameterBoolean-144", "value": True, "parameterId": "defaultScope"})

    return {
        "btType": "BTFeatureDefinitionCall-1406",
        "feature": {
            "btType": "BTMFeature-134",
            "featureType": "revolve",
            "name": name,
            "suppressed": False,
            "namespace": "",
            "parameters": params,
        },
    }


def build_fillet(name: str, edge_ids: List[str], radius_mm: float) -> Dict[str, Any]:
    return {
        "btType": "BTFeatureDefinitionCall-1406",
        "feature": {
            "btType": "BTMFeature-134",
            "featureType": "fillet",
            "name": name,
            "suppressed": False,
            "namespace": "",
            "parameters": [
                {
                    "btType": "BTMParameterQueryList-148",
                    "queries": [{"btType": "BTMIndividualQuery-138", "deterministicIds": list(edge_ids)}],
                    "parameterId": "entities",
                },
                {
                    "btType": "BTMParameterQuantity-147",
                    "isInteger": False,
                    "value": radius_mm / 1000.0,
                    "units": "",
                    "expression": f"{radius_mm:.3f} mm",
                    "parameterId": "radius",
                },
            ],
        },
    }


def build_chamfer(name: str, edge_ids: List[str], distance_mm: float) -> Dict[str, Any]:
    return {
        "btType": "BTFeatureDefinitionCall-1406",
        "feature": {
            "btType": "BTMFeature-134",
            "featureType": "chamfer",
            "name": name,
            "suppressed": False,
            "namespace": "",
            "parameters": [
                {
                    "btType": "BTMParameterQueryList-148",
                    "queries": [{"btType": "BTMIndividualQuery-138", "deterministicIds": list(edge_ids)}],
                    "parameterId": "entities",
                },
                {
                    "btType": "BTMParameterEnum-145",
                    "namespace": "",
                    "enumName": "ChamferType",
                    "value": "EQUAL_OFFSETS",
                    "parameterId": "chamferType",
                },
                {
                    "btType": "BTMParameterQuantity-147",
                    "isInteger": False,
                    "value": distance_mm / 1000.0,
                    "units": "",
                    "expression": f"{distance_mm:.3f} mm",
                    "parameterId": "width",
                },
            ],
        },
    }


async def get_bodydetails_raw(client: OnshapeClient, elem_id: str) -> Dict[str, Any]:
    """Single lean GET /bodydetails (1 API call, zero FeatureScript eval overhead)."""
    return await client.get(f"/api/v9/partstudios/d/{DOC_ID}/w/{WS_ID}/e/{elem_id}/bodydetails")


def find_planar_face_in_bd(
    bd: Dict[str, Any],
    *,
    normal_approx: Tuple[float, float, float],
    origin_pred=None,
    body_id: Optional[str] = None,
    dot_min: float = 0.92,
) -> Dict[str, Any]:
    """Find a planar face from raw bodydetails JSON without any extra API call!"""
    nx, ny, nz = normal_approx
    nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen
    for b in bd.get("bodies", []):
        if body_id and b["id"] != body_id:
            continue
        for f in b.get("faces", []):
            surf = f.get("surface") or {}
            if surf.get("type") != "PLANE":
                continue
            n = surf.get("normal") or {}
            ori = surf.get("origin") or {}
            # Note: Onshape bodydetails face['orientation'] False means outward normal = -surface.normal!
            sign = 1.0 if f.get("orientation", True) else -1.0
            fnx, fny, fnz = sign * n.get("x", 0.0), sign * n.get("y", 0.0), sign * n.get("z", 0.0)
            dot = fnx * nx + fny * ny + fnz * nz
            if dot >= dot_min:
                om = (ori.get("x", 0.0) * 1000.0, ori.get("y", 0.0) * 1000.0, ori.get("z", 0.0) * 1000.0)
                if origin_pred is None or origin_pred(om, f):
                    return {
                        "id": f["id"],
                        "body_id": b["id"],
                        "origin_mm": om,
                        "outward_normal": (fnx, fny, fnz),
                        "raw": f,
                    }
    raise RuntimeError(f"No planar face matched normal={normal_approx} body={body_id}")


def find_edges_in_bd(bd: Dict[str, Any], pred, body_id: Optional[str] = None) -> List[str]:
    """Select edge deterministic IDs from raw bodydetails using a predicate on (mid_mm, p0_mm, p1_mm, length_mm, curve_type)."""
    out: List[str] = []
    for b in bd.get("bodies", []):
        if body_id and b["id"] != body_id:
            continue
        verts = {v["id"]: (v["point"]["x"] * 1000.0, v["point"]["y"] * 1000.0, v["point"]["z"] * 1000.0) for v in b.get("vertices", [])}
        for e in b.get("edges", []):
            c = e.get("curve") or {}
            ctype = c.get("type", "")
            g = e.get("geometry") or {}
            p0 = (g["startPoint"]["x"] * 1000.0, g["startPoint"]["y"] * 1000.0, g["startPoint"]["z"] * 1000.0) if "startPoint" in g else (0.0, 0.0, 0.0)
            p1 = (g["endPoint"]["x"] * 1000.0, g["endPoint"]["y"] * 1000.0, g["endPoint"]["z"] * 1000.0) if "endPoint" in g else p0
            mid = (g["midPoint"]["x"] * 1000.0, g["midPoint"]["y"] * 1000.0, g["midPoint"]["z"] * 1000.0) if "midPoint" in g else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, (p0[2] + p1[2]) / 2)
            length_mm = (g.get("length", 0.0) or 0.0) * 1000.0
            if pred(mid, p0, p1, length_mm, ctype, e):
                out.append(e["id"])
    return out


async def style_part(client: OnshapeClient, elem_id: str, part_id: str, name: str, rgb: Dict[str, int]) -> None:
    meta_path = f"/api/v6/metadata/d/{DOC_ID}/w/{WS_ID}/e/{elem_id}/p/{part_id}"
    payload = {
        "properties": [
            {"propertyId": "57f3fb8efa3416c06701d60d", "value": name},
            {
                "propertyId": "57f3fb8efa3416c06701d60c",
                "value": {"color": rgb, "opacity": 255, "isGenerated": False},
            },
        ]
    }
    await client.post(meta_path, data=payload)


# ==============================================================================
# Sketch Constraint & In-Place Update Helpers (verified live on Onshape v9 API)
# ==============================================================================

from onshape_mcp.builders import sketch_constraints as _sc
from onshape_mcp.builders.sketch import serialize_entity_spec as _serialize_entity


def make_origin_coincident(local_point_ref: str, constraint_id: Optional[str] = None) -> Dict[str, Any]:
    """Pin a local sketch point (e.g. 'circle.1.center' or '_orig') to Onshape's Origin vertex."""
    out: Dict[str, Any] = {
        **_sc._CONSTRAINT_DEFAULTS,
        "constraintType": "COINCIDENT",
        "parameters": [
            {"btType": "BTMParameterString-149", "value": local_point_ref, "parameterId": "localFirst"},
            {
                "btType": "BTMParameterQueryList-148",
                "parameterId": "externalSecond",
                "queries": [{
                    "btType": "BTMIndividualQuery-138",
                    "queryString": 'query = qCreatedBy(makeId("Origin"), EntityType.VERTEX);',
                    "deterministicIds": [],
                }],
            },
        ],
    }
    if constraint_id:
        out["entityId"] = constraint_id
    return out


def make_constraint(
    ctype: str,
    *,
    entity: Optional[str] = None,
    entities: Optional[List[str]] = None,
    value: Optional[Any] = None,
    direction: Optional[str] = None,
    constraint_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build any verified BTMSketchConstraint-2 (including FIX and ORIGIN_COINCIDENT)."""
    norm = ctype.upper().replace("-", "_").replace(" ", "_")
    if norm == "ORIGIN_COINCIDENT":
        ref = entity if entity is not None else (entities[0] if entities else None)
        if not ref:
            raise ValueError("ORIGIN_COINCIDENT requires entity='<point_ref>'")
        return make_origin_coincident(ref, constraint_id=constraint_id)
    if norm == "FIX":
        ref = entity if entity is not None else (entities[0] if entities else None)
        if not ref:
            raise ValueError("FIX requires entity='<entity_or_point_ref>'")
        out: Dict[str, Any] = {
            **_sc._CONSTRAINT_DEFAULTS,
            "constraintType": "FIX",
            "parameters": [
                {"btType": "BTMParameterString-149", "value": ref, "parameterId": "localFirst"},
            ],
        }
        if constraint_id:
            out["entityId"] = constraint_id
        return out
    return _sc.serialize(
        norm,
        entities=entities,
        entity=entity,
        value=value,
        direction=direction,
        constraint_id=constraint_id,
    )


def make_origin_anchor_point(point_id: str = "_orig") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (construction_point_entity, origin_coincident_constraint) pinned at sketch (0, 0)."""
    pt = _serialize_entity({"type": "point", "id": point_id, "at": [0.0, 0.0], "construction": True})
    c = make_origin_coincident(point_id, constraint_id=f"{point_id}_pin")
    return pt, c


async def update_sketch_in_place(
    client: OnshapeClient,
    elem_id: str,
    feature_dict: Dict[str, Any],
    new_entities: Optional[List[Dict[str, Any]]] = None,
    new_constraints: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Update an existing sketch feature in-place (1 API call), preserving featureId & downstream refs.

    Strictly checks featureStatus == 'OK' and raises RuntimeError on WARNING or ERROR.
    """
    fid = feature_dict["featureId"]
    name = feature_dict.get("name", fid)
    updated = dict(feature_dict)
    if new_entities is not None:
        updated["entities"] = new_entities
    if new_constraints is not None:
        updated["constraints"] = new_constraints
    path = f"/api/v9/partstudios/d/{DOC_ID}/w/{WS_ID}/e/{elem_id}/features/featureid/{fid}"
    resp = await client.post(path, data={"btType": "BTFeatureDefinitionCall-1406", "feature": updated})
    state = resp.get("featureState") or {}
    status = state.get("featureStatus", "UNKNOWN")
    ent_n = len((resp.get("feature") or updated).get("entities", []))
    con_n = len((resp.get("feature") or updated).get("constraints", []))
    print(f"[{status:7s}] Update sketch {name:42s} -> ent={ent_n:3d} con={con_n:3d}")
    if status != "OK":
        raise RuntimeError(f"Sketch update {name!r} ({fid}) not OK: status={status} state={state}")
    return resp.get("feature") or updated


def constrain_circle(
    circle_id: str,
    diameter_expr: Any,
    *,
    origin_point_id: Optional[str] = None,
    dx_expr: Optional[Any] = None,
    dy_expr: Optional[Any] = None,
    pin_to_origin: bool = True,
    prefix: str = "c",
) -> List[Dict[str, Any]]:
    """Build constraints for a circle: centered on Origin OR dimensioned from origin_point_id + DIAMETER."""
    out: List[Dict[str, Any]] = []
    center_ref = f"{circle_id}.center"
    if dx_expr is None and dy_expr is None:
        if pin_to_origin:
            out.append(make_origin_coincident(center_ref, constraint_id=f"{prefix}_orig"))
        elif origin_point_id:
            out.append(make_constraint("COINCIDENT", entities=[center_ref, origin_point_id], constraint_id=f"{prefix}_orig"))
    else:
        if not origin_point_id:
            raise ValueError("origin_point_id is required when dx_expr or dy_expr is specified")
        if dx_expr is not None:
            out.append(make_constraint("HORIZONTAL_DISTANCE", entities=[origin_point_id, center_ref], value=dx_expr, constraint_id=f"{prefix}_dx"))
        if dy_expr is not None:
            out.append(make_constraint("VERTICAL_DISTANCE", entities=[origin_point_id, center_ref], value=dy_expr, constraint_id=f"{prefix}_dy"))
    out.append(make_constraint("DIAMETER", entity=circle_id, value=diameter_expr, constraint_id=f"{prefix}_dia"))
    return out


def constrain_rectangle(
    bottom_id: str,
    right_id: str,
    top_id: str,
    left_id: str,
    *,
    width_expr: Any,
    height_expr: Any,
    anchor_point_id: Optional[str] = None,
    anchor_corner_ref: Optional[str] = None,
    anchor_dx_expr: Optional[Any] = None,
    anchor_dy_expr: Optional[Any] = None,
    include_coincident: bool = True,
    prefix: str = "rect",
) -> List[Dict[str, Any]]:
    """Build full geometric + dimensional constraints for an axis-aligned rectangle."""
    out: List[Dict[str, Any]] = [
        make_constraint("HORIZONTAL", entity=bottom_id, constraint_id=f"{prefix}_hb"),
        make_constraint("HORIZONTAL", entity=top_id, constraint_id=f"{prefix}_ht"),
        make_constraint("VERTICAL", entity=right_id, constraint_id=f"{prefix}_vr"),
        make_constraint("VERTICAL", entity=left_id, constraint_id=f"{prefix}_vl"),
    ]
    if include_coincident:
        for i, (p1, p2) in enumerate([
            (f"{bottom_id}.end", f"{right_id}.start"),
            (f"{right_id}.end", f"{top_id}.start"),
            (f"{top_id}.end", f"{left_id}.start"),
            (f"{left_id}.end", f"{bottom_id}.start"),
        ]):
            out.append(make_constraint("COINCIDENT", entities=[p1, p2], constraint_id=f"{prefix}_c{i}"))
    out.append(make_constraint("HORIZONTAL_DISTANCE", entities=[f"{bottom_id}.start", f"{bottom_id}.end"], value=width_expr, constraint_id=f"{prefix}_w"))
    out.append(make_constraint("VERTICAL_DISTANCE", entities=[f"{right_id}.start", f"{right_id}.end"], value=height_expr, constraint_id=f"{prefix}_h"))
    if anchor_point_id and anchor_corner_ref:
        if anchor_dx_expr is not None:
            out.append(make_constraint("HORIZONTAL_DISTANCE", entities=[anchor_point_id, anchor_corner_ref], value=anchor_dx_expr, constraint_id=f"{prefix}_ax"))
        if anchor_dy_expr is not None:
            out.append(make_constraint("VERTICAL_DISTANCE", entities=[anchor_point_id, anchor_corner_ref], value=anchor_dy_expr, constraint_id=f"{prefix}_ay"))
    return out


def constrain_revolve_profile(
    axis_id: str,
    *,
    axis_orientation: str = "HORIZONTAL",
    pin_axis_to_origin: bool = True,
    horizontal_lines: Optional[List[str]] = None,
    vertical_lines: Optional[List[str]] = None,
    parallel_pairs: Optional[List[Tuple[str, str]]] = None,
    perpendicular_pairs: Optional[List[Tuple[str, str]]] = None,
    tangent_pairs: Optional[List[Tuple[str, str]]] = None,
    equal_pairs: Optional[List[Tuple[str, str]]] = None,
    coincident_pairs: Optional[List[Tuple[str, str]]] = None,
    radii: Optional[List[Tuple[str, Any]]] = None,
    h_dims: Optional[List[Tuple[str, str, Any]]] = None,
    v_dims: Optional[List[Tuple[str, str, Any]]] = None,
    angles: Optional[List[Tuple[str, str, Any]]] = None,
    prefix: str = "rev",
) -> List[Dict[str, Any]]:
    """Build clean geometric + dimensional constraints for any revolved cross-section sketch."""
    out: List[Dict[str, Any]] = []
    out.append(make_constraint(axis_orientation, entity=axis_id, constraint_id=f"{prefix}_ax_ori"))
    if pin_axis_to_origin:
        out.append(make_origin_coincident(f"{axis_id}.start", constraint_id=f"{prefix}_ax_pin"))
    for i, lid in enumerate(horizontal_lines or []):
        out.append(make_constraint("HORIZONTAL", entity=lid, constraint_id=f"{prefix}_h{i}"))
    for i, lid in enumerate(vertical_lines or []):
        out.append(make_constraint("VERTICAL", entity=lid, constraint_id=f"{prefix}_v{i}"))
    for i, (a, b) in enumerate(parallel_pairs or []):
        out.append(make_constraint("PARALLEL", entities=[a, b], constraint_id=f"{prefix}_par{i}"))
    for i, (a, b) in enumerate(perpendicular_pairs or []):
        out.append(make_constraint("PERPENDICULAR", entities=[a, b], constraint_id=f"{prefix}_perp{i}"))
    for i, (a, b) in enumerate(tangent_pairs or []):
        out.append(make_constraint("TANGENT", entities=[a, b], constraint_id=f"{prefix}_tan{i}"))
    for i, (a, b) in enumerate(equal_pairs or []):
        out.append(make_constraint("EQUAL", entities=[a, b], constraint_id=f"{prefix}_eq{i}"))
    for i, (a, b) in enumerate(coincident_pairs or []):
        out.append(make_constraint("COINCIDENT", entities=[a, b], constraint_id=f"{prefix}_co{i}"))
    for i, (arc_id, r_expr) in enumerate(radii or []):
        out.append(make_constraint("RADIUS", entity=arc_id, value=r_expr, constraint_id=f"{prefix}_rad{i}"))
    for i, (a, b, expr) in enumerate(h_dims or []):
        out.append(make_constraint("HORIZONTAL_DISTANCE", entities=[a, b], value=expr, constraint_id=f"{prefix}_hd{i}"))
    for i, (a, b, expr) in enumerate(v_dims or []):
        out.append(make_constraint("VERTICAL_DISTANCE", entities=[a, b], value=expr, constraint_id=f"{prefix}_vd{i}"))
    for i, (a, b, expr) in enumerate(angles or []):
        out.append(make_constraint("ANGLE", entities=[a, b], value=expr, constraint_id=f"{prefix}_ang{i}"))
    return out


# ==============================================================================
# Parametric Involute Spur Gear Custom Feature Helper
# ==============================================================================

def _qty_expr(val: Union[float, int, str], default_unit: str = "mm") -> str:
    if isinstance(val, str):
        return val
    return f"{val} {default_unit}" if default_unit else str(val)


def build_spur_gear_feature(
    name: str,
    plane_id: str,
    *,
    module: Union[float, str] = "#xy_gear_module",
    num_teeth: Union[int, str] = "#xy_motor_teeth",
    face_width: Union[float, str] = "#gear_face_width",
    pressure_angle: Union[float, str] = "#gear_pressure_angle",
    backlash: Union[float, str] = "#gear_backlash",
    bore_dia: Union[float, str] = "0 mm",
    center_x: Union[float, str] = "0 mm",
    center_y: Union[float, str] = "0 mm",
    rotation_angle: Union[float, str] = "0 deg",
    flip_direction: bool = False,
    operation_type: str = "NEW",
    merge_scope_body_ids: Optional[List[str]] = None,
    fs_namespace: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a BTMFeature-134 payload for our ISO 53 `involuteSpurGear` FeatureScript custom feature.

    Supports Variable Studio `#var` expressions for all numeric/length/angle parameters
    (e.g., module="#xy_gear_module", num_teeth="#xy_motor_teeth", center_x="#xy_center_dist").
    `plane_id` can be a standard plane ("JDC"=Top, "JCC"=Front, "JEC"=Right) or any planar face ID.
    """
    ns = fs_namespace or load_mod_tabs()["fs_spur_gear_namespace"]
    op_val = operation_type.upper()
    if op_val not in ("NEW", "ADD"):
        raise ValueError(f"operation_type must be 'NEW' or 'ADD', got {operation_type!r}")

    params: List[Dict[str, Any]] = [
        {
            "btType": "BTMParameterQueryList-148",
            "parameterId": "sketchPlane",
            "queries": [{"btType": "BTMIndividualQuery-138", "deterministicIds": [plane_id]}],
        },
        {"btType": "BTMParameterQuantity-147", "parameterId": "module", "isInteger": False, "value": 0.0, "units": "", "expression": _qty_expr(module, "mm")},
        {"btType": "BTMParameterQuantity-147", "parameterId": "numTeeth", "isInteger": True, "value": 0.0, "units": "", "expression": _qty_expr(num_teeth, "")},
        {"btType": "BTMParameterQuantity-147", "parameterId": "pressureAngle", "isInteger": False, "value": 0.0, "units": "", "expression": _qty_expr(pressure_angle, "deg")},
        {"btType": "BTMParameterQuantity-147", "parameterId": "faceWidth", "isInteger": False, "value": 0.0, "units": "", "expression": _qty_expr(face_width, "mm")},
        {"btType": "BTMParameterQuantity-147", "parameterId": "backlash", "isInteger": False, "value": 0.0, "units": "", "expression": _qty_expr(backlash, "mm")},
        {"btType": "BTMParameterQuantity-147", "parameterId": "boreDia", "isInteger": False, "value": 0.0, "units": "", "expression": _qty_expr(bore_dia, "mm")},
        {"btType": "BTMParameterQuantity-147", "parameterId": "centerX", "isInteger": False, "value": 0.0, "units": "", "expression": _qty_expr(center_x, "mm")},
        {"btType": "BTMParameterQuantity-147", "parameterId": "centerY", "isInteger": False, "value": 0.0, "units": "", "expression": _qty_expr(center_y, "mm")},
        {"btType": "BTMParameterQuantity-147", "parameterId": "rotationAngle", "isInteger": False, "value": 0.0, "units": "", "expression": _qty_expr(rotation_angle, "deg")},
        {"btType": "BTMParameterBoolean-144", "parameterId": "flipDirection", "value": bool(flip_direction)},
        {
            "btType": "BTMParameterEnum-145",
            "parameterId": "operationType",
            "enumName": "GearOperationType",
            "namespace": ns,
            "value": op_val,
        },
    ]
    if op_val == "ADD" and merge_scope_body_ids:
        params.append({
            "btType": "BTMParameterQueryList-148",
            "parameterId": "mergeScope",
            "queries": [{"btType": "BTMIndividualQuery-138", "deterministicIds": list(merge_scope_body_ids)}],
        })

    return {
        "btType": "BTFeatureDefinitionCall-1406",
        "feature": {
            "btType": "BTMFeature-134",
            "featureType": "involuteSpurGear",
            "name": name,
            "namespace": ns,
            "suppressed": False,
            "parameters": params,
        },
    }


# ==============================================================================
# Native Derive / Transform / Delete Part / External-Ref Helpers (live-verified)
# ==============================================================================

async def get_element_microversion(
    client: OnshapeClient,
    source_element_id: str,
    *,
    doc_id: str = DOC_ID,
    ws_id: str = WS_ID,
) -> str:
    """Fetch an element's own microversionId (required for BTMImport-136; NOT document microversion)."""
    elems = await client.get(f"/api/v6/documents/d/{doc_id}/w/{ws_id}/elements")
    for e in elems:
        if e.get("id") == source_element_id:
            return e["microversionId"]
    raise RuntimeError(f"Element {source_element_id!r} not found in d/{doc_id}/w/{ws_id}")


def build_derive_feature(
    name: str,
    source_element_id: str,
    source_element_microversion: str,
    *,
    query_string: str = "query = qBodyType(qEverything(EntityType.BODY), BodyType.SOLID);",
) -> Dict[str, Any]:
    """Build native Onshape `importDerived` (Derive) feature deriving live bodies from a same-workspace Part Studio.

    By default derives all solid bodies in `source_element_id`; pass a custom `query_string`
    (e.g. `query = qCreatedBy(makeId("<featId>"), EntityType.BODY);`) to derive specific bodies.
    """
    ns = f"e{source_element_id}::m{source_element_microversion}"
    return {
        "btType": "BTFeatureDefinitionCall-1406",
        "feature": {
            "btType": "BTMFeature-134",
            "featureType": "importDerived",
            "name": name,
            "namespace": "",
            "suppressed": False,
            "parameters": [
                {"btType": "BTMParameterBoolean-144", "parameterId": "newUI", "value": False},
                {
                    "btType": "BTMParameterDerived-864",
                    "parameterId": "buildFunction",
                    "namespace": ns,
                    "imports": [{
                        "btType": "BTMImport-136",
                        "namespace": ns,
                        "path": source_element_id,
                        "version": source_element_microversion,
                    }],
                },
                {
                    "btType": "BTMParameterQueryList-148",
                    "parameterId": "parts",
                    "queries": [{
                        "btType": "BTMIndividualQuery-138",
                        "deterministicIds": [],
                        "queryString": query_string,
                    }],
                },
            ],
        },
    }


async def post_derive_lean(
    client: OnshapeClient,
    target_elem_id: str,
    name: str,
    source_element_id: str,
    *,
    query_string: str = "query = qBodyType(qEverything(EntityType.BODY), BodyType.SOLID);",
) -> str:
    """Fetch source element microversion and POST a live native Derive feature."""
    elem_mv = await get_element_microversion(client, source_element_id)
    payload = build_derive_feature(name, source_element_id, elem_mv, query_string=query_string)
    return await post_feature_lean(client, target_elem_id, name, payload)


def build_transform_bodies_feature(
    name: str,
    body_ids: List[str],
    dx: Union[float, int, str] = 0.0,
    dy: Union[float, int, str] = 0.0,
    dz: Union[float, int, str] = 0.0,
    *,
    make_copy: bool = False,
) -> Dict[str, Any]:
    """Build native Onshape `transform` (`TransformType.TRANSLATION_3D`) feature for derived/solid bodies."""
    return {
        "btType": "BTFeatureDefinitionCall-1406",
        "feature": {
            "btType": "BTMFeature-134",
            "featureType": "transform",
            "name": name,
            "namespace": "",
            "suppressed": False,
            "parameters": [
                {
                    "btType": "BTMParameterQueryList-148",
                    "parameterId": "entities",
                    "queries": [{"btType": "BTMIndividualQuery-138", "deterministicIds": list(body_ids)}],
                },
                {
                    "btType": "BTMParameterEnum-145",
                    "parameterId": "transformType",
                    "enumName": "TransformType",
                    "namespace": "",
                    "value": "TRANSLATION_3D",
                },
                {"btType": "BTMParameterQuantity-147", "parameterId": "dx", "isInteger": False, "value": 0.0, "units": "", "expression": _qty_expr(dx, "mm")},
                {"btType": "BTMParameterQuantity-147", "parameterId": "dy", "isInteger": False, "value": 0.0, "units": "", "expression": _qty_expr(dy, "mm")},
                {"btType": "BTMParameterQuantity-147", "parameterId": "dz", "isInteger": False, "value": 0.0, "units": "", "expression": _qty_expr(dz, "mm")},
                {"btType": "BTMParameterBoolean-144", "parameterId": "makeCopy", "value": bool(make_copy)},
            ],
        },
    }


def build_delete_bodies_feature(name: str, body_ids: List[str]) -> Dict[str, Any]:
    """Build native Onshape `deleteBodies` (Delete part) feature to remove derived reference bodies at end of tree."""
    return {
        "btType": "BTFeatureDefinitionCall-1406",
        "feature": {
            "btType": "BTMFeature-134",
            "featureType": "deleteBodies",
            "name": name,
            "namespace": "",
            "suppressed": False,
            "parameters": [
                {
                    "btType": "BTMParameterEnum-145",
                    "parameterId": "compositePartOption",
                    "enumName": "CompositePartDeleteOptions",
                    "namespace": "",
                    "value": "DELETE",
                },
                {
                    "btType": "BTMParameterQueryList-148",
                    "parameterId": "entities",
                    "queries": [{"btType": "BTMIndividualQuery-138", "deterministicIds": list(body_ids)}],
                },
            ],
        },
    }


def make_external_constraint(
    ctype: str,
    local_ref: str,
    external_entity_id: str,
    *,
    value: Optional[Any] = None,
    direction: Optional[str] = None,
    constraint_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build an associative sketch constraint between a local entity/point and a derived face/edge/vertex (`externalSecond`).

    Supports: COINCIDENT, PARALLEL, PERPENDICULAR, TANGENT, CONCENTRIC,
    DISTANCE, HORIZONTAL_DISTANCE, VERTICAL_DISTANCE.
    """
    norm = ctype.upper().replace("-", "_").replace(" ", "_")
    if norm == "HORIZONTAL_DISTANCE":
        norm = "DISTANCE"
        direction = "HORIZONTAL"
    elif norm == "VERTICAL_DISTANCE":
        norm = "DISTANCE"
        direction = "VERTICAL"

    params: List[Dict[str, Any]] = [
        {"btType": "BTMParameterString-149", "value": local_ref, "parameterId": "localFirst"},
        {
            "btType": "BTMParameterQueryList-148",
            "parameterId": "externalSecond",
            "queries": [{"btType": "BTMIndividualQuery-138", "deterministicIds": [external_entity_id]}],
        },
    ]
    if norm == "DISTANCE":
        if value is None:
            raise ValueError("DISTANCE external constraint requires value")
        params.extend([
            {"btType": "BTMParameterEnum-145", "namespace": "", "enumName": "DimensionDirection", "value": (direction or "MINIMUM").upper(), "parameterId": "direction"},
            {"btType": "BTMParameterQuantity-147", "isInteger": False, "value": 0.0, "units": "", "expression": _qty_expr(value, "mm"), "parameterId": "length"},
            {"btType": "BTMParameterEnum-145", "namespace": "", "enumName": "DimensionAlignment", "value": "ALIGNED", "parameterId": "alignment"},
        ])
    out: Dict[str, Any] = {
        **_sc._CONSTRAINT_DEFAULTS,
        "constraintType": norm,
        "parameters": params,
    }
    if constraint_id:
        out["entityId"] = constraint_id
    return out
