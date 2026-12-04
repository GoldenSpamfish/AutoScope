"""Part 1: Surgical in-place update of Stage & Underside v2 (c82d9506009414d4292b5311).

NEVER calls clear_studio! Preserves all human user UI edits (110 mm stage Y=[-55.5, 54.5],
separate Rear X-Rail body JYD at Y=[33.5, 45.5], Z=[-7, 0]), updates underside pockets & Y-carriage
in-place to direct numeric dimensions matching 110 mm stage, cuts the recessed X-guide channel in
MAIN (JHD), re-scopes X-Rack End Cap & Slot Cut to JYD, aligns Silver X-Rack inside JYD's underside
channel for collision-free 0..60 mm X-axis sliding, styles JYD, and audits 0 ERROR/WARNING!

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.update_stage_v2_inplace
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv

load_dotenv(r"c:\Code\Microscope\tools\onshape-mcp\.env")

from loguru import logger

logger.remove()

from onshape_mcp.api.client import OnshapeClient, OnshapeCredentials
from onshape_mcp.builders.sketch import SketchBuilder, serialize_entity_spec

import scripts.cad_helpers as H

E = "c82d9506009414d4292b5311"
TOP = "JDC"
OUT_JSON = Path(r"c:\Code\Microscope\scans\analysis\stage_v2_bodies.json")
MC = H.make_constraint


def _line(eid: str, p0: Tuple[float, float], p1: Tuple[float, float], construction: bool = False) -> Dict[str, Any]:
    return serialize_entity_spec({
        "type": "line", "id": eid,
        "start": [round(p0[0], 5), round(p0[1], 5)],
        "end": [round(p1[0], 5), round(p1[1], 5)],
        "construction": construction,
    })


def _rect_entities(prefix: str, x0: float, y0: float, x1: float, y1: float, construction: bool = False) -> List[Dict[str, Any]]:
    return [
        _line(f"{prefix}.bottom", (x0, y0), (x1, y0), construction=construction),
        _line(f"{prefix}.right", (x1, y0), (x1, y1), construction=construction),
        _line(f"{prefix}.top", (x1, y1), (x0, y1), construction=construction),
        _line(f"{prefix}.left", (x0, y1), (x0, y0), construction=construction),
    ]


def _sawtooth_rack(x0: float, x1: float, y_tip: float, y_root: float, y_back: float, pitch: float = 2.0) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    n = int(round((x1 - x0) / pitch))
    for i in range(n):
        xa = x0 + i * pitch
        pts.append((xa, y_root))
        pts.append((xa + pitch / 2.0, y_tip))
    pts.append((x1, y_root))
    pts.append((x1, y_back))
    pts.append((x0, y_back))
    return pts


def _bbox(b: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    pts = [(v["point"]["x"] * 1000, v["point"]["y"] * 1000, v["point"]["z"] * 1000) for v in b.get("vertices", [])]
    for e in b.get("edges", []):
        g = e.get("geometry") or {}
        for k in ("startPoint", "endPoint", "midPoint"):
            if k in g:
                pts.append((g[k]["x"] * 1000, g[k]["y"] * 1000, g[k]["z"] * 1000))
    xs, ys, zs = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


async def _update_feature(c: OnshapeClient, fid: str, name: str, feat_dict: Dict[str, Any]) -> None:
    path = f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{E}/features/featureid/{fid}"
    resp = await c.post(path, data={"btType": "BTFeatureDefinitionCall-1406", "feature": feat_dict})
    state = resp.get("featureState") or {}
    st = state.get("featureStatus", "UNKNOWN")
    print(f"[{st:7s}] Update feature {name:44s} -> id={fid}")
    if st != "OK":
        raise RuntimeError(f"Feature update {name!r} ({fid}) failed: status={st} state={state}")


def _set_extrude_params(
    feat: Dict[str, Any],
    *,
    depth_mm: float | None = None,
    operation_type: str | None = None,
    scope_body_ids: List[str] | None = None,
    start_offset_mm: float | None = None,
    start_offset_opposite: bool = False,
) -> Dict[str, Any]:
    """Surgically update extrude parameters while keeping its sketch query & featureId intact."""
    updated = dict(feat)
    params = [dict(p) for p in feat.get("parameters", [])]
    # Remove any existing startOffset / booleanScope / defaultScope if overriding
    drop = set()
    if start_offset_mm is not None:
        drop.update({"startOffset", "startOffsetBound", "startOffsetDistance", "startOffsetOppositeDirection"})
    if scope_body_ids is not None:
        drop.update({"defaultScope", "booleanScope"})
    params = [p for p in params if p.get("parameterId") not in drop]

    for p in params:
        pid = p.get("parameterId")
        if pid == "depth" and depth_mm is not None:
            p["expression"] = f"{depth_mm:.3f} mm"
            p["value"] = depth_mm / 1000.0
            p["units"] = ""
        elif pid == "operationType" and operation_type is not None:
            p["value"] = operation_type

    if start_offset_mm is not None and abs(start_offset_mm) > 1e-6:
        params.extend([
            {"btType": "BTMParameterBoolean-144", "value": True, "parameterId": "startOffset"},
            {"btType": "BTMParameterEnum-145", "namespace": "", "enumName": "StartOffsetType", "value": "BLIND", "parameterId": "startOffsetBound"},
            {"btType": "BTMParameterQuantity-147", "isInteger": False, "value": abs(start_offset_mm) / 1000.0, "units": "", "expression": f"{abs(start_offset_mm):.3f} mm", "parameterId": "startOffsetDistance"},
            {"btType": "BTMParameterBoolean-144", "value": start_offset_opposite, "parameterId": "startOffsetOppositeDirection"},
        ])
    if scope_body_ids is not None:
        params.extend([
            {"btType": "BTMParameterBoolean-144", "value": False, "parameterId": "defaultScope"},
            {
                "btType": "BTMParameterQueryList-148",
                "queries": [{"btType": "BTMIndividualQuery-138", "deterministicIds": list(scope_body_ids)}],
                "parameterId": "booleanScope",
            },
        ])
    updated["parameters"] = params
    return updated


async def main() -> None:
    creds = OnshapeCredentials(access_key=os.environ["ONSHAPE_ACCESS_KEY"], secret_key=os.environ["ONSHAPE_SECRET_KEY"])
    async with OnshapeClient(creds) as c:
        feats_resp = await c.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{E}/features")
        f_by_name = {f.get("name"): f for f in feats_resp.get("features", [])}

        # ------------------------------------------------------------------
        # 1. Update `Underside Cavity + 3-Bay Rib Pocket Sketch` IN-PLACE
        #    Direct numeric dimensions matching user's 110 mm stage (Y=[-55.5, 54.5])
        #    and caliper 22.91 mm pocket width (X=[32.79, 55.70]):
        #    Front rim [-55.5,-47.2] (8.3), Bay 1 [-47.2,-23.7] (23.5), Rib 1 [-23.7,-18.7] (5.0),
        #    Bay 2 [-18.7,+7.8] (26.5), Rib 2 [+7.8,+13.3] (5.5), Bay 3 [+13.3,+47.3] (34.0), Rear rim [+47.3,+54.5] (7.2)
        # ------------------------------------------------------------------
        orig_pt, orig_con = H.make_origin_anchor_point("_orig")
        sk_cav = f_by_name["Underside Cavity + 3-Bay Rib Pocket Sketch"]
        cav_ents = (
            _rect_entities("rect.1", -54.0, -47.2, 28.0, 47.3)
            + _rect_entities("rect.2", 32.79, -47.2, 55.70, -23.7)
            + _rect_entities("rect.3", 32.79, -18.7, 55.70, 7.8)
            + _rect_entities("rect.4", 32.79, 13.3, 55.70, 47.3)
            + [orig_pt]
            + _rect_entities("_ref_stage", -61.0, -55.5, 61.0, 54.5, construction=True)
        )
        cav_cons: List[Dict[str, Any]] = [orig_con]
        cav_cons += H.constrain_rectangle(
            "_ref_stage.bottom", "_ref_stage.right", "_ref_stage.top", "_ref_stage.left",
            width_expr="122 mm", height_expr="110 mm",
            anchor_point_id="_orig", anchor_corner_ref="_ref_stage.right.end",
            anchor_dx_expr="61 mm", anchor_dy_expr="54.5 mm",
            prefix="rst",
        )
        cav_cons += [
            MC("HORIZONTAL", entity="rect.1.bottom", constraint_id="c1_hb"),
            MC("HORIZONTAL", entity="rect.1.top", constraint_id="c1_ht"),
            MC("VERTICAL", entity="rect.1.right", constraint_id="c1_vr"),
            MC("VERTICAL", entity="rect.1.left", constraint_id="c1_vl"),
            MC("COINCIDENT", entities=["rect.1.bottom.end", "rect.1.right.start"], constraint_id="c1_c0"),
            MC("COINCIDENT", entities=["rect.1.right.end", "rect.1.top.start"], constraint_id="c1_c1"),
            MC("COINCIDENT", entities=["rect.1.top.end", "rect.1.left.start"], constraint_id="c1_c2"),
            MC("COINCIDENT", entities=["rect.1.left.end", "rect.1.bottom.start"], constraint_id="c1_c3"),
            MC("HORIZONTAL_DISTANCE", entities=["_ref_stage.left.start", "rect.1.left.start"], value="7 mm", constraint_id="c1_lw"),
            MC("HORIZONTAL_DISTANCE", entities=["rect.1.bottom.start", "rect.1.bottom.end"], value="82 mm", constraint_id="c1_w"),
            MC("VERTICAL_DISTANCE", entities=["_ref_stage.bottom.start", "rect.1.bottom.start"], value="8.3 mm", constraint_id="c1_fr"),
            MC("VERTICAL_DISTANCE", entities=["rect.1.top.start", "_ref_stage.top.start"], value="7.2 mm", constraint_id="c1_rr"),
        ]
        cav_cons += H.constrain_rectangle(
            "rect.2.bottom", "rect.2.right", "rect.2.top", "rect.2.left",
            width_expr="22.91 mm", height_expr="23.5 mm", prefix="b1",
        ) + [
            MC("HORIZONTAL_DISTANCE", entities=["rect.2.right.start", "_ref_stage.right.start"], value="5.3 mm", constraint_id="b1_rw"),
            MC("VERTICAL_DISTANCE", entities=["_ref_stage.bottom.start", "rect.2.bottom.start"], value="8.3 mm", constraint_id="b1_fr"),
        ]
        cav_cons += H.constrain_rectangle(
            "rect.3.bottom", "rect.3.right", "rect.3.top", "rect.3.left",
            width_expr="22.91 mm", height_expr="26.5 mm", prefix="b2",
        ) + [
            MC("HORIZONTAL_DISTANCE", entities=["rect.3.right.start", "_ref_stage.right.start"], value="5.3 mm", constraint_id="b2_rw"),
            MC("VERTICAL_DISTANCE", entities=["rect.2.top.start", "rect.3.bottom.start"], value="5 mm", constraint_id="b2_rib1"),
        ]
        cav_cons += H.constrain_rectangle(
            "rect.4.bottom", "rect.4.right", "rect.4.top", "rect.4.left",
            width_expr="22.91 mm", height_expr="34 mm", prefix="b3",
        ) + [
            MC("HORIZONTAL_DISTANCE", entities=["rect.4.right.start", "_ref_stage.right.start"], value="5.3 mm", constraint_id="b3_rw"),
            MC("VERTICAL_DISTANCE", entities=["rect.3.top.start", "rect.4.bottom.start"], value="5.5 mm", constraint_id="b3_rib2"),
        ]
        await H.update_sketch_in_place(c, E, sk_cav, new_entities=cav_ents, new_constraints=cav_cons)

        # ------------------------------------------------------------------
        # 2. Update `Inner Y-Carriage Plate + XY Bearing Block Sketch` IN-PLACE
        #    Fit cleanly inside Y=[-47.2, 47.3] -> Y=[-43.5, 40.5] (84 mm) with direct numeric dims
        # ------------------------------------------------------------------
        sk_yc = f_by_name["Inner Y-Carriage Plate + XY Bearing Block Sketch"]
        yc_ents = _rect_entities("rect.1", -54.0, -43.5, 28.0, 40.5) + _rect_entities("rect.2", 35.0, 15.0, 55.7, 34.0) + [orig_pt]
        yc_cons = [orig_con] + H.constrain_rectangle(
            "rect.1.bottom", "rect.1.right", "rect.1.top", "rect.1.left",
            width_expr="82 mm", height_expr="84 mm",
            anchor_point_id="_orig", anchor_corner_ref="rect.1.right.end",
            anchor_dx_expr="28 mm", anchor_dy_expr="40.5 mm", prefix="yc",
        ) + H.constrain_rectangle(
            "rect.2.bottom", "rect.2.right", "rect.2.top", "rect.2.left",
            width_expr="20.7 mm", height_expr="19 mm",
            anchor_point_id="_orig", anchor_corner_ref="rect.2.bottom.start",
            anchor_dx_expr="35 mm", anchor_dy_expr="15 mm", prefix="bb",
        )
        await H.update_sketch_in_place(c, E, sk_yc, new_entities=yc_ents, new_constraints=yc_cons)

        # ------------------------------------------------------------------
        # 3. Update cPlanes & re-scope X-Rack End Cap + X-Rack Slot Cut to JYD (separate Black X-Axis Sliding Rail!)
        #    JYD spans X=[-61, 61], Y=[33.5, 45.5], Z=[-7.0, 0.0] (user's exact geometry!).
        #    First drop JYJ/JYN from Stage Outer Corner Fillets R2.0 so merging End Cap onto JYD doesn't orphan JYD's X=+61 edge!
        #    Update Plane Z=-9.5 -> Z=-7.0 so End Cap (depth 7) spans Z=[-7.0, 0.0] & Slot Cut (depth 4.5) cuts Z=[-7.0, -2.5].
        # ------------------------------------------------------------------
        fil_stage = f_by_name["Stage Outer Corner Fillets R2.0"]
        fil_upd = dict(fil_stage)
        fil_params = []
        for p in fil_stage.get("parameters", []):
            p2 = dict(p)
            if p2.get("parameterId") == "entities":
                p2["queries"] = [{"btType": "BTMIndividualQuery-138", "deterministicIds": ["JHB", "JHF", "JHJ", "JHN"]}]
            fil_params.append(p2)
        fil_upd["parameters"] = fil_params
        await _update_feature(c, fil_stage["featureId"], "Stage Outer Corner Fillets R2.0", fil_upd)

        def _update_cplane_offset(feat: Dict[str, Any], offset_mm: float, new_name: str) -> Dict[str, Any]:
            upd = dict(feat)
            upd["name"] = new_name
            ps = []
            for p in feat.get("parameters", []):
                p2 = dict(p)
                if p2.get("parameterId") == "offset":
                    p2["expression"] = f"{offset_mm:g} mm"
                    p2["value"] = offset_mm / 1000.0
                    p2["units"] = ""
                ps.append(p2)
            upd["parameters"] = ps
            return upd

        pl_cap = f_by_name.get("Plane Z=-9.5 (world 140.5)") or f_by_name["Plane Z=-7.0 (X-Rail Bottom)"]
        await _update_feature(
            c, pl_cap["featureId"], "Plane Z=-7.0 (X-Rail Bottom)",
            _update_cplane_offset(pl_cap, 7.0, "Plane Z=-7.0 (X-Rail Bottom)"),
        )

        sk_ec = f_by_name["X-Rack End Cap Sketch"]
        ec_ents = _rect_entities("rect.1", 61.0, 33.5, 76.5, 45.5) + [orig_pt]
        ec_cons = [orig_con] + H.constrain_rectangle(
            "rect.1.bottom", "rect.1.right", "rect.1.top", "rect.1.left",
            width_expr="15.5 mm", height_expr="12 mm",
            anchor_point_id="_orig", anchor_corner_ref="rect.1.bottom.start",
            anchor_dx_expr="61 mm", anchor_dy_expr="33.5 mm", prefix="ec",
        )
        await H.update_sketch_in_place(c, E, sk_ec, new_entities=ec_ents, new_constraints=ec_cons)

        ex_ec = f_by_name["X-Rack End Cap Extrude"]
        await _update_feature(
            c, ex_ec["featureId"], "X-Rack End Cap Extrude",
            _set_extrude_params(ex_ec, depth_mm=7.0, operation_type="ADD", scope_body_ids=["JYD"], start_offset_mm=0.0),
        )

        sk_sl = f_by_name["X-Rack Slot Sketch"]
        sl_ents = _rect_entities("rect.1", 0.0, 33.5, 74.0, 43.5) + [orig_pt]
        sl_cons = [orig_con] + [
            MC("HORIZONTAL", entity="rect.1.bottom", constraint_id="sl_hb"),
            MC("HORIZONTAL", entity="rect.1.top", constraint_id="sl_ht"),
            MC("VERTICAL", entity="rect.1.right", constraint_id="sl_vr"),
            MC("VERTICAL", entity="rect.1.left", constraint_id="sl_vl"),
            MC("COINCIDENT", entities=["rect.1.bottom.end", "rect.1.right.start"], constraint_id="sl_c0"),
            MC("COINCIDENT", entities=["rect.1.right.end", "rect.1.top.start"], constraint_id="sl_c1"),
            MC("COINCIDENT", entities=["rect.1.top.end", "rect.1.left.start"], constraint_id="sl_c2"),
            MC("COINCIDENT", entities=["rect.1.left.end", "rect.1.bottom.start"], constraint_id="sl_c3"),
            MC("COINCIDENT", entities=["_orig", "rect.1.left"], constraint_id="sl_x0"),
            MC("HORIZONTAL_DISTANCE", entities=["rect.1.bottom.start", "rect.1.bottom.end"], value="74 mm", constraint_id="sl_w"),
            MC("VERTICAL_DISTANCE", entities=["rect.1.right.start", "rect.1.right.end"], value="10 mm", constraint_id="sl_h"),
            MC("VERTICAL_DISTANCE", entities=["_orig", "rect.1.bottom.start"], value="33.5 mm", constraint_id="sl_y0"),
        ]
        await H.update_sketch_in_place(c, E, sk_sl, new_entities=sl_ents, new_constraints=sl_cons)

        ex_sl = f_by_name["X-Rack Slot Cut"]
        await _update_feature(
            c, ex_sl["featureId"], "X-Rack Slot Cut",
            _set_extrude_params(ex_sl, depth_mm=4.5, operation_type="REMOVE", scope_body_ids=["JYD"], start_offset_mm=0.0),
        )

        # ------------------------------------------------------------------
        # 4. Update Silver Toothed X-Rack IN-PLACE to nest inside JYD's underside slot
        #    Plane Z=-9.0 -> Z=-6.75; Extrude depth 4.0 mm -> Z=[-6.75, -2.75]
        #    X=[1.0, 73.0], Y=[35.5, 43.0] (0.25 mm clear of JYD & 0.50 mm above MAIN channel floor -7.25!)
        # ------------------------------------------------------------------
        pl_rk = f_by_name.get("Plane Z=-9.0 (world 141.0)") or f_by_name["Plane Z=-6.75 (Silver X-Rack Bottom)"]
        await _update_feature(
            c, pl_rk["featureId"], "Plane Z=-6.75 (Silver X-Rack Bottom)",
            _update_cplane_offset(pl_rk, 6.75, "Plane Z=-6.75 (Silver X-Rack Bottom)"),
        )

        sk_rk = f_by_name["Silver X-Rack Toothed Sketch"]
        rk_pts = _sawtooth_rack(1.0, 73.0, 35.5, 36.2, 43.0, pitch=2.0)
        rk_ents = [_line(f"rk_{i}", rk_pts[i], rk_pts[(i + 1) % len(rk_pts)]) for i in range(len(rk_pts))]
        ref_rk = _rect_entities("_ref_rack", 1.0, 35.5, 73.0, 43.0, construction=True)
        rk_cons = [orig_con] + H.constrain_rectangle(
            "_ref_rack.bottom", "_ref_rack.right", "_ref_rack.top", "_ref_rack.left",
            width_expr="72 mm", height_expr="7.5 mm",
            anchor_point_id="_orig", anchor_corner_ref="_ref_rack.bottom.start",
            anchor_dx_expr="1 mm", anchor_dy_expr="35.5 mm", prefix="rrk",
        )
        for i in range(len(rk_pts)):
            rk_cons.append(MC("COINCIDENT", entities=[f"rk_{i}.end", f"rk_{(i + 1) % len(rk_pts)}.start"], constraint_id=f"rk_co{i}"))
            rk_cons.append(MC("FIX", entity=f"rk_{i}.start", constraint_id=f"rk_fx{i}"))
        await H.update_sketch_in_place(c, E, sk_rk, new_entities=rk_ents + [orig_pt] + ref_rk, new_constraints=rk_cons)

        ex_rk = f_by_name["Silver X-Rack Extrude"]
        await _update_feature(
            c, ex_rk["featureId"], "Silver X-Rack Extrude",
            _set_extrude_params(ex_rk, depth_mm=4.0, start_offset_mm=0.0),
        )

        # ------------------------------------------------------------------
        # 5. Add Recessed Stage X-Guide Channel Cut ONLY on MAIN (JHD) at end of tree
        #    (or update if already added): X=[-61, 61], Y=[33.25, 45.75], Z=[-7.25, 0.0]
        #    Leaves +0.25 mm clean sliding clearance around JYD (Y=[33.5,45.5], Z=[-7.0,0.0]) & 8.75 mm rear scale lip!
        # ------------------------------------------------------------------
        ch_ents = _rect_entities("rect.1", -61.0, 33.25, 61.0, 45.75) + [orig_pt]
        ch_cons = [orig_con] + H.constrain_rectangle(
            "rect.1.bottom", "rect.1.right", "rect.1.top", "rect.1.left",
            width_expr="122 mm", height_expr="12.5 mm",
            anchor_point_id="_orig", anchor_corner_ref="rect.1.right.end",
            anchor_dx_expr="61 mm", anchor_dy_expr="45.75 mm", prefix="xgc",
        )
        if "Stage X-Guide Channel Sketch" in f_by_name:
            await H.update_sketch_in_place(c, E, f_by_name["Stage X-Guide Channel Sketch"], new_entities=ch_ents, new_constraints=ch_cons)
        else:
            sk_payload = {
                "btType": "BTFeatureDefinitionCall-1406",
                "feature": {
                    "btType": "BTMSketch-151",
                    "featureType": "newSketch",
                    "name": "Stage X-Guide Channel Sketch",
                    "suppressed": False,
                    "parameters": [{
                        "btType": "BTMParameterQueryList-148",
                        "queries": [{"btType": "BTMIndividualQuery-138", "deterministicIds": [TOP]}],
                        "parameterId": "sketchPlane",
                    }],
                    "entities": ch_ents,
                    "constraints": ch_cons,
                },
            }
            sk_ch_id = await H.post_feature_lean(c, E, "Stage X-Guide Channel Sketch", sk_payload)
            await H.post_feature_lean(
                c, E, "Stage X-Guide Channel Cut",
                H.build_extrude("Stage X-Guide Channel Cut", sk_ch_id, 7.25,
                                operation_type="REMOVE", opposite_direction=True, scope_body_ids=["JHD"]),
            )

        # ------------------------------------------------------------------
        # 6. Style JYD cleanly as Matte Black `Black X-Axis Sliding Rail`
        # ------------------------------------------------------------------
        await H.style_part(c, E, "JYD", "Black X-Axis Sliding Rail", H.COLOR_MATTE_BLACK)
        print("styled JYD    Black X-Axis Sliding Rail")

        # ------------------------------------------------------------------
        # 7. Full Audit (0 ERROR / 0 WARNING, all 9 bodies, exact mate faces)
        # ------------------------------------------------------------------
        feats_after = await c.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{E}/features")
        states_raw = feats_after.get("featureStates", [])
        state_items = list(states_raw.items()) if isinstance(states_raw, dict) else [(s.get("key", ""), s.get("value", {})) for s in states_raw]
        bad = [(k, v) for k, v in state_items if (v or {}).get("featureStatus") not in ("OK", "INFO")]
        print(f"\n=== STAGE v2 AUDIT: features={len(feats_after.get('features', []))}, non-OK={len(bad)} ===")
        if bad:
            raise RuntimeError(f"Non-OK features in Stage & Underside v2: {bad}")

        bd = await H.get_bodydetails_raw(c, E)
        parts_api = await c.get(f"/api/v9/parts/d/{H.DOC_ID}/w/{H.WS_ID}/e/{E}")
        pmap = {p["partId"]: p.get("name", "") for p in parts_api}
        bboxes = {}
        for b in bd["bodies"]:
            bb = _bbox(b)
            bboxes[b["id"]] = [round(v, 3) for v in bb]
            print(f"  {b['id']:6s} | {pmap.get(b['id'], '?'):44s} | X=[{bb[0]:7.2f},{bb[1]:7.2f}] Y=[{bb[2]:7.2f},{bb[3]:7.2f}] Z=[{bb[4]:7.2f},{bb[5]:7.2f}]")

        # Identify exact body IDs by name/role
        def find_bid(substr: str) -> str:
            for pid, nm in pmap.items():
                if substr in nm:
                    return pid
            raise RuntimeError(f"Body matching {substr!r} not found in {pmap}")

        MAIN = find_bid("XY Mechanical Stage")
        XRAIL = find_bid("Black X-Axis Sliding Rail")
        RACK = find_bid("Silver Toothed X-Rack")
        COND = find_bid("Abbe Condenser")
        LENS = find_bid("Condenser Top Lens")
        BUSH = find_bid("Bearing Bushing")
        UKNOB = find_bid("Upper Y-Knob")
        LKNOB = find_bid("Lower X-Knob")
        HOLD = find_bid("Silver Slide Holder")

        mate_z = H.find_planar_face_in_bd(bd, normal_approx=(0, 0, -1), body_id=COND,
                                          origin_pred=lambda om, f: abs(om[2] + 45.0) < 0.05)
        mate_main_y = H.find_planar_face_in_bd(bd, normal_approx=(0, -1, 0), body_id=MAIN,
                                               origin_pred=lambda om, f: abs(om[1] - 45.75) < 0.05)
        mate_xrail_y = H.find_planar_face_in_bd(bd, normal_approx=(0, 1, 0), body_id=XRAIL,
                                                origin_pred=lambda om, f: abs(om[1] - 45.50) < 0.05)
        mate_main_z = H.find_planar_face_in_bd(bd, normal_approx=(0, 0, 1), body_id=MAIN,
                                               origin_pred=lambda om, f: abs(om[2] + 7.25) < 0.05)
        mate_xrail_z = H.find_planar_face_in_bd(bd, normal_approx=(0, 0, -1), body_id=XRAIL,
                                                origin_pred=lambda om, f: abs(om[2] + 7.00) < 0.05)

        report = {
            "element_id": E,
            "frame": "local Z=0 stage top (world Z=+150); X=Y=0 optical axis",
            "user_edits_preserved": {
                "stage_depth_mm": 110.0,
                "stage_Y_range_mm": [-55.5, 54.5],
                "x_rail_Y_range_mm": [33.5, 45.5],
                "x_rail_Z_range_mm": [-7.0, 0.0],
            },
            "bodies": {pid: pmap.get(pid, "") for pid in bboxes},
            "bboxes_mm": bboxes,
            "rigid_groups": {
                "stage_y_table": [MAIN, COND, LENS, BUSH, UKNOB, LKNOB],
                "stage_x_carriage": [XRAIL, RACK, HOLD],
            },
            "condenser_bottom_face_Zlocal_-45": {"face_id": mate_z["id"], "body_id": COND, "origin_mm": mate_z["origin_mm"]},
            "x_slider_mate_faces": {
                "main_rear_guide_wall_Y45_75": {"face_id": mate_main_y["id"], "body_id": MAIN, "origin_mm": mate_main_y["origin_mm"]},
                "xrail_rear_slide_wall_Y45_50": {"face_id": mate_xrail_y["id"], "body_id": XRAIL, "origin_mm": mate_xrail_y["origin_mm"]},
                "main_channel_floor_Z-7_25": {"face_id": mate_main_z["id"], "body_id": MAIN, "origin_mm": mate_main_z["origin_mm"]},
                "xrail_bottom_Z-7_00": {"face_id": mate_xrail_z["id"], "body_id": XRAIL, "origin_mm": mate_xrail_z["origin_mm"]},
            },
        }
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
