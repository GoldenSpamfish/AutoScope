"""Constrain and dimension ALL 11 sketches in Focus Knobs v2 in-place.

Preserves EVERY featureId, bodyId, appearance, bounding box (138.00 x 46.30 x 46.30 mm),
and Assembly mate face (JLC at X = +29.50 mm).
"""

from __future__ import annotations

import asyncio
import math
import os
from typing import Any, Dict, List

from dotenv import load_dotenv

load_dotenv(r"c:\Code\Microscope\tools\onshape-mcp\.env")

from loguru import logger

logger.remove()

from onshape_mcp.api.client import OnshapeClient, OnshapeCredentials
from onshape_mcp.builders.sketch import serialize_entity_spec

import scripts.cad_helpers as H
from scripts.build_knobs_v2 import compute_body_bbox_mm


def _flute_arc_radius(r_outer: float, r_slot: float, num_ribs: int, rib_fraction: float) -> float:
    step = 2.0 * math.pi / num_ribs
    flute_half = 0.5 * step * (1.0 - rib_fraction)
    h = r_outer * math.sin(flute_half)
    s = r_outer * math.cos(flute_half) - r_slot
    return (h * h + s * s) / (2.0 * s)


def _strip_added_refs(entities: List[Dict[str, Any]], ids_to_replace: set[str]) -> List[Dict[str, Any]]:
    return [e for e in entities if e.get("entityId") not in ids_to_replace]


def build_constraints_for_sketch(
    sk: Dict[str, Any],
    spec: Dict[str, Any],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (new_entities, new_constraints) for each of the 11 Focus Knobs v2 sketches."""
    name = sk["name"]
    ents = list(sk.get("entities") or [])

    r_coarse = float(spec["coarse_knob"]["inner_base_dia_mm"]) / 2.0        # 23.15
    flute_len = float(spec["coarse_knob"]["drum_length_mm"]) - 2.0          # 15.0
    coarse_draft = float(spec["coarse_knob"]["taper_half_angle_deg"])       # 2.3
    r_drum_end = r_coarse - flute_len * math.tan(math.radians(coarse_draft))# 22.547539
    r_fine = float(spec["fine_knob"]["base_dia_mm"]) / 2.0                  # 12.25
    fine_rib_len = float(spec["fine_knob"]["length_mm"]) - float(spec["fine_knob"]["tip_chamfer_mm"])  # 14.0
    fine_draft = float(spec["fine_knob"]["taper_half_angle_deg"])           # 3.7
    r_fine_end = r_fine - fine_rib_len * math.tan(math.radians(fine_draft)) # 11.3447

    # 1. Through-Shaft Sketch
    if name == "Through-Shaft Sketch":
        cons = H.constrain_circle("circle.1", "14 mm", pin_to_origin=True, prefix="shaft")
        return ents, cons

    # 2 & 3. Right / Left Coarse Base Rim Sketch
    if name in ("Right Coarse Base Rim Sketch", "Left Coarse Base Rim Sketch"):
        cons = [
            H.make_origin_coincident("orig", constraint_id="orig_pin"),
            H.make_constraint("COINCIDENT", entities=["rim.center", "orig"], constraint_id="rim_c"),
            H.make_constraint("DIAMETER", entity="rim", value="#coarse_knob_dia", constraint_id="rim_d"),
        ]
        return ents, cons

    # 4 & 5. Right / Left Coarse 12-Flute Drum Sketch
    if name in ("Right Coarse 12-Flute Drum Sketch", "Left Coarse 12-Flute Drum Sketch"):
        p = "rc" if name.startswith("Right") else "lc"
        num_ribs = int(spec["coarse_knob"]["flute_count"])
        r_slot = r_coarse - 1.30
        r_flute = _flute_arc_radius(r_coarse, r_slot, num_ribs, 0.54)
        base_ents = _strip_added_refs(ents, {"ref_od", "ref_root"})
        base_ents.extend([
            serialize_entity_spec({"type": "circle", "id": "ref_od", "center": [0.0, 0.0], "radius": r_coarse, "construction": True}),
            serialize_entity_spec({"type": "circle", "id": "ref_root", "center": [0.0, 0.0], "radius": r_slot, "construction": True}),
        ])
        cons: List[Dict[str, Any]] = [
            H.make_origin_coincident("ref_od.center", constraint_id="od_pin"),
            H.make_constraint("DIAMETER", entity="ref_od", value="#coarse_knob_dia", constraint_id="od_dia"),
            H.make_constraint("COINCIDENT", entities=["ref_root.center", "ref_od.center"], constraint_id="root_c"),
            H.make_constraint("DIAMETER", entity="ref_root", value=f"{2.0 * r_slot:.2f} mm", constraint_id="root_dia"),
        ]
        for k in range(num_ribs):
            nxt = (k + 1) % num_ribs
            cons.append(H.make_constraint("FIX", entity=f"{p}_r{k}", constraint_id=f"fix_r{k}"))
            cons.append(H.make_constraint("COINCIDENT", entities=[f"{p}_r{k}.end", f"{p}_f{k}.end"], constraint_id=f"j1_{k}"))
            cons.append(H.make_constraint("COINCIDENT", entities=[f"{p}_f{k}.start", f"{p}_r{nxt}.start"], constraint_id=f"j2_{k}"))
        cons.append(H.make_constraint("RADIUS", entity=f"{p}_f0", value=f"{r_flute:.6f} mm", constraint_id="flute_r0"))
        for k in range(1, num_ribs):
            cons.append(H.make_constraint("EQUAL", entities=[f"{p}_f{k}", f"{p}_f0"], constraint_id=f"flute_eq{k}"))
        return base_ents, cons

    # 6. Coarse Shoulder Dome & Inner Stem Sketch
    if name == "Coarse Shoulder Dome & Inner Stem Sketch":
        base_ents = _strip_added_refs(ents, {"_orig"})
        orig_pt, orig_pin = H.make_origin_anchor_point("_orig")
        base_ents.append(orig_pt)
        cons = [
            orig_pin,
            H.make_constraint("FIX", entity="axis_x", constraint_id="ax_fix"),
        ]
        # Right (+X) chain closures
        pos_chain = ["pr_bot", "pr_stem_end", "pr_stem_top", "pr_seat", "pr_bevel", "pr_arc", "pr_step", "pr_ov_in", "pr_ov_side"]
        for i in range(len(pos_chain)):
            a, b = pos_chain[i], pos_chain[(i + 1) % len(pos_chain)]
            cons.append(H.make_constraint("COINCIDENT", entities=[f"{a}.end", f"{b}.start"], constraint_id=f"pc{i}"))
        # Right (+X) orientations, tangency & clickable dimensions
        cons.extend([
            H.make_constraint("HORIZONTAL", entity="pr_bot", constraint_id="ph0"),
            H.make_constraint("HORIZONTAL", entity="pr_stem_top", constraint_id="ph1"),
            H.make_constraint("HORIZONTAL", entity="pr_ov_in", constraint_id="ph2"),
            H.make_constraint("VERTICAL", entity="pr_stem_end", constraint_id="pv0"),
            H.make_constraint("VERTICAL", entity="pr_seat", constraint_id="pv1"),
            H.make_constraint("VERTICAL", entity="pr_step", constraint_id="pv2"),
            H.make_constraint("VERTICAL", entity="pr_ov_side", constraint_id="pv3"),
            H.make_constraint("COINCIDENT", entities=["pr_bot.start", "axis_x"], constraint_id="p_on_ax"),
            H.make_constraint("COINCIDENT", entities=["pr_arc.center", "pr_step"], constraint_id="p_ac"),
            H.make_constraint("TANGENT", entities=["pr_arc", "pr_bevel"], constraint_id="p_tan"),
            H.make_constraint("RADIUS", entity="pr_arc", value="1.5 mm", constraint_id="p_rad"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["_orig", "pr_step.start"], value="#neck_width / 2 + #coarse_knob_width", constraint_id="px1"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["pr_ov_in.start", "pr_ov_in.end"], value="0.3 mm", constraint_id="px0"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["pr_step.start", "pr_seat.start"], value="3.5 mm", constraint_id="px2"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["pr_seat.start", "pr_stem_end.start"], value="3.5 mm", constraint_id="px3"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "pr_stem_top.start"], value="7 mm", constraint_id="py0"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "pr_seat.end"], value="18 mm", constraint_id="py1"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "pr_ov_in.start"], value="20.5 mm", constraint_id="py2"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "pr_step.start"], value=f"{r_drum_end:.6f} mm", constraint_id="py3"),
        ])
        # Left (-X) chain closures
        neg_chain = ["nl_bot", "nl_ov_side", "nl_ov_out", "nl_step", "nl_arc", "nl_bevel", "nl_seat", "nl_stem_top", "nl_stem_end"]
        for i in range(len(neg_chain)):
            a, b = neg_chain[i], neg_chain[(i + 1) % len(neg_chain)]
            cons.append(H.make_constraint("COINCIDENT", entities=[f"{a}.end", f"{b}.start"], constraint_id=f"nc{i}"))
        # Left (-X) orientations, tangency & symmetric span dimensions (cannot fold onto +X!)
        cons.extend([
            H.make_constraint("HORIZONTAL", entity="nl_bot", constraint_id="nh0"),
            H.make_constraint("HORIZONTAL", entity="nl_ov_out", constraint_id="nh1"),
            H.make_constraint("HORIZONTAL", entity="nl_stem_top", constraint_id="nh2"),
            H.make_constraint("VERTICAL", entity="nl_ov_side", constraint_id="nv0"),
            H.make_constraint("VERTICAL", entity="nl_step", constraint_id="nv1"),
            H.make_constraint("VERTICAL", entity="nl_seat", constraint_id="nv2"),
            H.make_constraint("VERTICAL", entity="nl_stem_end", constraint_id="nv3"),
            H.make_constraint("COINCIDENT", entities=["nl_bot.start", "axis_x"], constraint_id="n_on_ax"),
            H.make_constraint("COINCIDENT", entities=["nl_arc.center", "nl_step"], constraint_id="n_ac"),
            H.make_constraint("TANGENT", entities=["nl_arc", "nl_bevel"], constraint_id="n_tan"),
            H.make_constraint("RADIUS", entity="nl_arc", value="1.5 mm", constraint_id="n_rad"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["nl_step.end", "pr_step.start"], value="#neck_width + 2 * #coarse_knob_width", constraint_id="nx1"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["nl_ov_out.start", "nl_ov_out.end"], value="0.3 mm", constraint_id="nx0"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["nl_seat.start", "nl_step.end"], value="3.5 mm", constraint_id="nx2"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["nl_stem_end.start", "nl_seat.start"], value="3.5 mm", constraint_id="nx3"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "nl_stem_top.start"], value="7 mm", constraint_id="ny0"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "nl_seat.start"], value="18 mm", constraint_id="ny1"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "nl_ov_out.start"], value="20.5 mm", constraint_id="ny2"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "nl_step.end"], value=f"{r_drum_end:.6f} mm", constraint_id="ny3"),
        ])
        return base_ents, cons

    # 7. Graduated Fine-Focus Collars Sketch
    if name == "Graduated Fine-Focus Collars Sketch":
        base_ents = _strip_added_refs(ents, {"_orig"})
        orig_pt, orig_pin = H.make_origin_anchor_point("_orig")
        base_ents.append(orig_pt)
        cons = [
            orig_pin,
            H.make_constraint("FIX", entity="axis_x", constraint_id="ax_fix"),
        ]
        # Right collar cp_0..5 (dimension absolute stations from _orig so chamfers NEVER flip outward!)
        for i in range(6):
            cons.append(H.make_constraint("COINCIDENT", entities=[f"cp_{i}.end", f"cp_{(i+1)%6}.start"], constraint_id=f"rpc{i}"))
        cons.extend([
            H.make_constraint("HORIZONTAL", entity="cp_0", constraint_id="rph0"),
            H.make_constraint("HORIZONTAL", entity="cp_3", constraint_id="rph1"),
            H.make_constraint("VERTICAL", entity="cp_1", constraint_id="rpv0"),
            H.make_constraint("VERTICAL", entity="cp_5", constraint_id="rpv1"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["_orig", "cp_5.end"], value="50 mm", constraint_id="rpx0"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["_orig", "cp_3.end"], value="50.3 mm", constraint_id="rpx1"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["_orig", "cp_3.start"], value="52.5 mm", constraint_id="rpx2"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["_orig", "cp_1.start"], value="53.5 mm", constraint_id="rpx3"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "cp_0.start"], value="7 mm", constraint_id="rpr_in"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "cp_1.end"], value="16.25 mm", constraint_id="rpr_oc"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "cp_5.start"], value="16.95 mm", constraint_id="rpr_ic"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "cp_3.start"], value="17.25 mm", constraint_id="rpr_out"),
        ])
        # Left collar cn_0..5 (anchored by full symmetric spans from Right so chamfers NEVER flip!)
        for i in range(6):
            cons.append(H.make_constraint("COINCIDENT", entities=[f"cn_{i}.end", f"cn_{(i+1)%6}.start"], constraint_id=f"lpc{i}"))
        cons.extend([
            H.make_constraint("HORIZONTAL", entity="cn_1", constraint_id="lph0"),
            H.make_constraint("HORIZONTAL", entity="cn_4", constraint_id="lph1"),
            H.make_constraint("VERTICAL", entity="cn_3", constraint_id="lpv0"),
            H.make_constraint("VERTICAL", entity="cn_5", constraint_id="lpv1"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["cn_5.start", "cp_5.end"], value="100 mm", constraint_id="lpx0"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["cn_1.start", "cp_3.end"], value="100.6 mm", constraint_id="lpx1"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["cn_1.end", "cp_3.start"], value="105 mm", constraint_id="lpx2"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["cn_3.start", "cp_1.start"], value="107 mm", constraint_id="lpx3"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "cn_4.start"], value="7 mm", constraint_id="lpr_in"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "cn_2.end"], value="16.25 mm", constraint_id="lpr_oc"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "cn_0.start"], value="16.95 mm", constraint_id="lpr_ic"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "cn_1.start"], value="17.25 mm", constraint_id="lpr_out"),
        ])
        return base_ents, cons

    # 8 & 9. Right / Left Fine 18-Rib Knob Sketch
    if name in ("Right Fine 18-Rib Knob Sketch", "Left Fine 18-Rib Knob Sketch"):
        p = "rf" if name.startswith("Right") else "lf"
        num_ribs = int(spec["fine_knob"]["axial_rib_count"])
        r_slot = r_fine - 0.65
        r_flute = _flute_arc_radius(r_fine, r_slot, num_ribs, 0.48)
        base_ents = _strip_added_refs(ents, {"ref_od", "ref_root"})
        base_ents.extend([
            serialize_entity_spec({"type": "circle", "id": "ref_od", "center": [0.0, 0.0], "radius": r_fine, "construction": True}),
            serialize_entity_spec({"type": "circle", "id": "ref_root", "center": [0.0, 0.0], "radius": r_slot, "construction": True}),
        ])
        cons = [
            H.make_origin_coincident("ref_od.center", constraint_id="od_pin"),
            H.make_constraint("DIAMETER", entity="ref_od", value="#fine_knob_dia", constraint_id="od_dia"),
            H.make_constraint("COINCIDENT", entities=["ref_root.center", "ref_od.center"], constraint_id="root_c"),
            H.make_constraint("DIAMETER", entity="ref_root", value=f"{2.0 * r_slot:.2f} mm", constraint_id="root_dia"),
        ]
        for k in range(num_ribs):
            nxt = (k + 1) % num_ribs
            cons.append(H.make_constraint("FIX", entity=f"{p}_r{k}", constraint_id=f"fix_r{k}"))
            cons.append(H.make_constraint("COINCIDENT", entities=[f"{p}_r{k}.end", f"{p}_f{k}.end"], constraint_id=f"j1_{k}"))
            cons.append(H.make_constraint("COINCIDENT", entities=[f"{p}_f{k}.start", f"{p}_r{nxt}.start"], constraint_id=f"j2_{k}"))
        cons.append(H.make_constraint("RADIUS", entity=f"{p}_f0", value=f"{r_flute:.6f} mm", constraint_id="flute_r0"))
        for k in range(1, num_ribs):
            cons.append(H.make_constraint("EQUAL", entities=[f"{p}_f{k}", f"{p}_f0"], constraint_id=f"flute_eq{k}"))
        return base_ents, cons

    # 10 & 11. Right / Left Fine Beveled End Cap Sketch
    if name in ("Right Fine Beveled End Cap Sketch", "Left Fine Beveled End Cap Sketch"):
        cons = H.constrain_circle("circle.1", f"{2.0 * round(r_fine_end, 4):.4f} mm", pin_to_origin=True, prefix="cap")
        return ents, cons

    raise ValueError(f"Unhandled sketch name: {name!r}")


async def main() -> None:
    spec = H.load_spec()["focus_knobs"]
    ps_knobs = H.load_v2_tabs()["ps_knobs"]
    creds = OnshapeCredentials(
        access_key=os.environ["ONSHAPE_ACCESS_KEY"],
        secret_key=os.environ["ONSHAPE_SECRET_KEY"],
    )
    async with OnshapeClient(creds) as client:
        resp = await client.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{ps_knobs}/features")
        sketches = [f for f in resp.get("features", []) if f.get("featureType") == "newSketch"]
        print(f"Constraining {len(sketches)} sketches in Focus Knobs v2 ({ps_knobs}) in-place...")

        total_constraints = 0
        total_dims = 0
        dim_types = {"DIAMETER", "RADIUS", "DISTANCE", "ANGLE"}
        for sk in sketches:
            new_ents, new_cons = build_constraints_for_sketch(sk, spec)
            await H.update_sketch_in_place(client, ps_knobs, sk, new_entities=new_ents, new_constraints=new_cons)
            total_constraints += len(new_cons)
            total_dims += sum(1 for c in new_cons if c.get("constraintType") in dim_types)

        # Final full feature-state + geometry verification (2 lean GETs)
        feats_after = await client.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{ps_knobs}/features")
        states = feats_after.get("featureStates") or {}
        bad = []
        if isinstance(states, dict):
            for fid, val in states.items():
                st = (val or {}).get("featureStatus")
                if st != "OK":
                    bad.append((fid, st))
        else:
            for entry in states:
                fid = entry.get("key")
                st = (entry.get("value") or {}).get("featureStatus")
                if st != "OK":
                    bad.append((fid, st))

        bd = await H.get_bodydetails_raw(client, ps_knobs)
        bodies = bd.get("bodies", [])
        ob = compute_body_bbox_mm(bd)
        ox = ob["X"][1] - ob["X"][0]
        oy = ob["Y"][1] - ob["Y"][0]
        oz = ob["Z"][1] - ob["Z"][0]
        mf = H.find_planar_face_in_bd(
            bd, normal_approx=(-1, 0, 0), body_id="JHD",
            origin_pred=lambda o, _: abs(o[0] - 29.5) < 0.25,
        )

        print("\n=== FOCUS KNOBS V2 CONSTRAINT AUDIT ===")
        print(f"Sketches updated: {len(sketches)}/11 | Total constraints: {total_constraints} | Dimensional constraints: {total_dims}")
        print(f"Features checked: {len(states)} | Non-OK features: {len(bad)} {bad}")
        print(f"Bodies ({len(bodies)}): {[b['id'] for b in bodies]}")
        print(f"Overall BBox (mm): {ox:.2f} x {oy:.2f} x {oz:.2f} (X=[{ob['X'][0]:.2f}, {ob['X'][1]:.2f}], Y=[{ob['Y'][0]:.2f}, {ob['Y'][1]:.2f}], Z=[{ob['Z'][0]:.2f}, {ob['Z'][1]:.2f}])")
        print(f"Mate face at X=+29.5 (-X normal): id={mf['id']} body={mf['body_id']}")
        if bad:
            raise RuntimeError(f"Non-OK features detected: {bad}")


if __name__ == "__main__":
    asyncio.run(main())
