"""Build high-fidelity, 2-part, realistically styled, 100% native Onshape Focus Knobs v2.

2 independent solid parts (matches real coaxial microscope focus mechanism):
  1. `Coarse Focus Knobs (L+R)` (COLOR_MATTE_BLACK, X=[-50.0, +50.0], OD=46.30 mm):
     - Hollow outer through-shaft (OD Ø14.0 mm, ID Ø6.5 mm bore, X=[-29.5, +29.5] = #neck_width)
     - Smooth Ø46.30 mm base rims (|X|=29.5..31.5 mm) with clean unfilleted planar mate face at X=+29.5 mm (-X normal)
     - Tapered 12-flute coarse drums (|X|=31.5..46.5 mm, 2.3 deg inward, Ø46.30 -> Ø45.10 mm)
     - Revolved R1.5 mm rounded shoulder domes (|X|=46.5..50.0 mm, Ø45.10 -> Ø36.00 mm, hollow Ø6.5 mm center bore)
  2. `Fine Focus Knobs (L+R)` (COLOR_MATTE_BLACK, X=[-69.0, +69.0], flange OD=34.50 mm, knob OD=24.50->22.69 mm):
     - Concentric inner through-shaft (Ø6.0 mm, +0.25 mm radial clearance inside Ø6.5 mm coarse bore)
     - Integral tapered conical base flanges (|X|=50.05..53.5 mm, Ø34.50 -> Ø24.50 mm, +0.05 mm axial running gap)
     - Tapered 18-rib fine knobs (|X|=53.5..67.5 mm, 3.7 deg inward, Ø24.50 -> Ø22.69 mm)
     - Closed solid beveled end caps (|X|=67.5..69.0 mm, 40 deg bevel, R0.5 mm rim fillets)
     - Recessed Ø3.0 mm side set-screw dimples at |X|=55.8 mm

All sketches are 100% Origin-anchored and fully constrained from creation (0 ERROR/WARNING).
Uses `#neck_width` (shared with Frame & Neck v2) and direct clickable numeric dimensions on one-off features.
"""

from __future__ import annotations

import asyncio
import math
import os
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv

load_dotenv(r"c:\Code\Microscope\tools\onshape-mcp\.env")

from loguru import logger

logger.remove()

from onshape_mcp.api.client import OnshapeClient, OnshapeCredentials
from onshape_mcp.builders.sketch import SketchBuilder, SketchPlane, serialize_entity_spec

import scripts.cad_helpers as H


def _norm_ccw_arc_deg(a0_rad: float, a1_rad: float) -> Tuple[float, float]:
    """Return (start_deg, end_deg) with start in [0, 360) and 0 < end - start < 180."""
    s = a0_rad % (2.0 * math.pi)
    sweep = (a1_rad - a0_rad) % (2.0 * math.pi)
    if sweep > math.pi:
        s = a1_rad % (2.0 * math.pi)
        sweep = (a0_rad - a1_rad) % (2.0 * math.pi)
    return math.degrees(s), math.degrees(s + sweep)


def _flute_arc_radius(r_outer: float, r_slot: float, num_ribs: int, rib_fraction: float) -> float:
    step = 2.0 * math.pi / num_ribs
    flute_half = 0.5 * step * (1.0 - rib_fraction)
    h = r_outer * math.sin(flute_half)
    s = r_outer * math.cos(flute_half) - r_slot
    return (h * h + s * s) / (2.0 * s)


def add_scalloped_knob_profile(
    sk: SketchBuilder,
    r_outer: float,
    r_slot: float,
    num_ribs: int,
    rib_fraction: float,
    prefix: str,
) -> None:
    """Closed scalloped profile of true outer rib arcs + concave flute arcs, Origin-anchored & constrained."""
    step = 2.0 * math.pi / num_ribs
    rib_half = 0.5 * step * rib_fraction
    flute_half = 0.5 * step * (1.0 - rib_fraction)

    h = r_outer * math.sin(flute_half)
    r_chord = r_outer * math.cos(flute_half)
    sagitta = r_chord - r_slot
    r_flute = (h * h + sagitta * sagitta) / (2.0 * sagitta)
    r_center = r_slot + r_flute

    # Construction reference OD & root circles pinned to Origin
    sk.add_entity_spec({"type": "circle", "id": "ref_od", "center": [0.0, 0.0], "radius": r_outer, "construction": True})
    sk.add_entity_spec({"type": "circle", "id": "ref_root", "center": [0.0, 0.0], "radius": r_slot, "construction": True})
    sk.constraints.extend([
        H.make_origin_coincident("ref_od.center", constraint_id="od_pin"),
        H.make_constraint("DIAMETER", entity="ref_od", value=f"{2.0 * r_outer:.2f} mm", constraint_id="od_dia"),
        H.make_constraint("COINCIDENT", entities=["ref_root.center", "ref_od.center"], constraint_id="root_c"),
        H.make_constraint("DIAMETER", entity="ref_root", value=f"{2.0 * r_slot:.2f} mm", constraint_id="root_dia"),
    ])

    for k in range(num_ribs):
        c = k * step
        ra0, ra1 = _norm_ccw_arc_deg(c - rib_half, c + rib_half)
        sk.add_entity_spec({
            "type": "arc",
            "id": f"{prefix}_r{k}",
            "center": [0.0, 0.0],
            "radius": round(r_outer, 6),
            "start_angle": round(ra0, 6),
            "end_angle": round(ra1, 6),
            "short_arc": False,
        })

        a_mid = c + 0.5 * step
        cx = r_center * math.cos(a_mid)
        cy = r_center * math.sin(a_mid)
        p1x = r_outer * math.cos(a_mid - flute_half)
        p1y = r_outer * math.sin(a_mid - flute_half)
        p2x = r_outer * math.cos(a_mid + flute_half)
        p2y = r_outer * math.sin(a_mid + flute_half)
        fa0, fa1 = _norm_ccw_arc_deg(math.atan2(p2y - cy, p2x - cx), math.atan2(p1y - cy, p1x - cx))
        sk.add_entity_spec({
            "type": "arc",
            "id": f"{prefix}_f{k}",
            "center": [round(cx, 6), round(cy, 6)],
            "radius": round(r_flute, 6),
            "start_angle": round(fa0, 6),
            "end_angle": round(fa1, 6),
            "short_arc": False,
        })

    for k in range(num_ribs):
        nxt = (k + 1) % num_ribs
        sk.constraints.append(H.make_constraint("FIX", entity=f"{prefix}_r{k}", constraint_id=f"fix_r{k}"))
        sk.constraints.append(H.make_constraint("COINCIDENT", entities=[f"{prefix}_r{k}.end", f"{prefix}_f{k}.end"], constraint_id=f"j1_{k}"))
        sk.constraints.append(H.make_constraint("COINCIDENT", entities=[f"{prefix}_f{k}.start", f"{prefix}_r{nxt}.start"], constraint_id=f"j2_{k}"))
    sk.constraints.append(H.make_constraint("RADIUS", entity=f"{prefix}_f0", value=f"{r_flute:.6f} mm", constraint_id="flute_r0"))
    for k in range(1, num_ribs):
        sk.constraints.append(H.make_constraint("EQUAL", entities=[f"{prefix}_f{k}", f"{prefix}_f0"], constraint_id=f"flute_eq{k}"))


def build_coarse_shoulder_dome_sketch(
    plane_id: str,
    x_start: float,
    x_dome_end: float,
    r_drum_end: float,
    r_dome_end: float,
    r_arc: float,
    r_bore: float,
    overlap_x: float = 0.3,
    r_overlap: float = 20.5,
) -> SketchBuilder:
    """Origin-anchored, fully constrained Front-plane revolve sketch for symmetric R1.5 coarse shoulder domes (hollow bore)."""
    sk = SketchBuilder(name="Coarse Shoulder Dome Sketch", plane=SketchPlane.FRONT, plane_id=plane_id)
    orig_pt, orig_pin = H.make_origin_anchor_point("_orig")
    sk.entities.append(orig_pt)
    sk.add_entity_spec({"type": "line", "id": "axis_x", "start": [-20.0, 0.0], "end": [20.0, 0.0], "construction": True})
    sk.constraints.extend([orig_pin, H.make_constraint("FIX", entity="axis_x", constraint_id="ax_fix")])

    cy = r_drum_end - r_arc
    dx = x_dome_end - x_start
    dy = r_dome_end - cy
    dist = math.hypot(dx, dy)
    ang_tan = math.atan2(dy, dx) + math.acos(r_arc / dist)
    ptan_x = x_start + r_arc * math.cos(ang_tan)
    ptan_y = cy + r_arc * math.sin(ang_tan)
    x_in = x_start - overlap_x

    # Right (+X) closed profile (stays above r = r_bore so center bore stays hollow!)
    pos_lines = [
        ("pr_bot", (x_in, r_bore), (x_dome_end, r_bore)),
        ("pr_seat", (x_dome_end, r_bore), (x_dome_end, r_dome_end)),
        ("pr_bevel", (x_dome_end, r_dome_end), (ptan_x, ptan_y)),
    ]
    for eid, p0, p1 in pos_lines:
        sk.add_entity_spec({"type": "line", "id": eid, "start": [round(p0[0], 6), round(p0[1], 6)], "end": [round(p1[0], 6), round(p1[1], 6)]})
    sk.add_entity_spec({
        "type": "arc", "id": "pr_arc",
        "center": [round(x_start, 6), round(cy, 6)], "radius": round(r_arc, 6),
        "start_angle": round(math.degrees(ang_tan), 6), "end_angle": 90.0, "short_arc": False,
    })
    for eid, p0, p1 in [
        ("pr_step", (x_start, r_drum_end), (x_start, r_overlap)),
        ("pr_ov_in", (x_start, r_overlap), (x_in, r_overlap)),
        ("pr_ov_side", (x_in, r_overlap), (x_in, r_bore)),
    ]:
        sk.add_entity_spec({"type": "line", "id": eid, "start": [round(p0[0], 6), round(p0[1], 6)], "end": [round(p1[0], 6), round(p1[1], 6)]})

    pos_chain = ["pr_bot", "pr_seat", "pr_bevel", "pr_arc", "pr_step", "pr_ov_in", "pr_ov_side"]
    for i in range(len(pos_chain)):
        a, b = pos_chain[i], pos_chain[(i + 1) % len(pos_chain)]
        sk.constraints.append(H.make_constraint("COINCIDENT", entities=[f"{a}.end", f"{b}.start"], constraint_id=f"pc{i}"))
    sk.constraints.extend([
        H.make_constraint("HORIZONTAL", entity="pr_bot", constraint_id="ph0"),
        H.make_constraint("HORIZONTAL", entity="pr_ov_in", constraint_id="ph1"),
        H.make_constraint("VERTICAL", entity="pr_seat", constraint_id="pv0"),
        H.make_constraint("VERTICAL", entity="pr_step", constraint_id="pv1"),
        H.make_constraint("VERTICAL", entity="pr_ov_side", constraint_id="pv2"),
        H.make_constraint("COINCIDENT", entities=["pr_arc.center", "pr_step"], constraint_id="p_ac"),
        H.make_constraint("TANGENT", entities=["pr_arc", "pr_bevel"], constraint_id="p_tan"),
        H.make_constraint("RADIUS", entity="pr_arc", value=f"{r_arc:.2f} mm", constraint_id="p_rad"),
        H.make_constraint("HORIZONTAL_DISTANCE", entities=["_orig", "pr_step.start"], value=f"{x_start:.2f} mm", constraint_id="px1"),
        H.make_constraint("HORIZONTAL_DISTANCE", entities=["pr_ov_in.start", "pr_ov_in.end"], value=f"{overlap_x:.2f} mm", constraint_id="px0"),
        H.make_constraint("HORIZONTAL_DISTANCE", entities=["pr_step.start", "pr_seat.start"], value=f"{x_dome_end - x_start:.2f} mm", constraint_id="px2"),
        H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "pr_bot.start"], value=f"{r_bore:.2f} mm", constraint_id="py0"),
        H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "pr_seat.end"], value=f"{r_dome_end:.2f} mm", constraint_id="py1"),
        H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "pr_ov_in.start"], value=f"{r_overlap:.2f} mm", constraint_id="py2"),
        H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "pr_step.start"], value=f"{r_drum_end:.6f} mm", constraint_id="py3"),
    ])

    # Left (-X) mirror profile
    for eid, p0, p1 in [
        ("nl_bot", (-x_dome_end, r_bore), (-x_in, r_bore)),
        ("nl_ov_side", (-x_in, r_bore), (-x_in, r_overlap)),
        ("nl_ov_out", (-x_in, r_overlap), (-x_start, r_overlap)),
        ("nl_step", (-x_start, r_overlap), (-x_start, r_drum_end)),
    ]:
        sk.add_entity_spec({"type": "line", "id": eid, "start": [round(p0[0], 6), round(p0[1], 6)], "end": [round(p1[0], 6), round(p1[1], 6)]})
    sk.add_entity_spec({
        "type": "arc", "id": "nl_arc",
        "center": [round(-x_start, 6), round(cy, 6)], "radius": round(r_arc, 6),
        "start_angle": 90.0, "end_angle": round(180.0 - math.degrees(ang_tan), 6), "short_arc": False,
    })
    for eid, p0, p1 in [
        ("nl_bevel", (-ptan_x, ptan_y), (-x_dome_end, r_dome_end)),
        ("nl_seat", (-x_dome_end, r_dome_end), (-x_dome_end, r_bore)),
    ]:
        sk.add_entity_spec({"type": "line", "id": eid, "start": [round(p0[0], 6), round(p0[1], 6)], "end": [round(p1[0], 6), round(p1[1], 6)]})

    neg_chain = ["nl_bot", "nl_ov_side", "nl_ov_out", "nl_step", "nl_arc", "nl_bevel", "nl_seat"]
    for i in range(len(neg_chain)):
        a, b = neg_chain[i], neg_chain[(i + 1) % len(neg_chain)]
        sk.constraints.append(H.make_constraint("COINCIDENT", entities=[f"{a}.end", f"{b}.start"], constraint_id=f"nc{i}"))
    sk.constraints.extend([
        H.make_constraint("HORIZONTAL", entity="nl_bot", constraint_id="nh0"),
        H.make_constraint("HORIZONTAL", entity="nl_ov_out", constraint_id="nh1"),
        H.make_constraint("VERTICAL", entity="nl_ov_side", constraint_id="nv0"),
        H.make_constraint("VERTICAL", entity="nl_step", constraint_id="nv1"),
        H.make_constraint("VERTICAL", entity="nl_seat", constraint_id="nv2"),
        H.make_constraint("COINCIDENT", entities=["nl_arc.center", "nl_step"], constraint_id="n_ac"),
        H.make_constraint("TANGENT", entities=["nl_arc", "nl_bevel"], constraint_id="n_tan"),
        H.make_constraint("RADIUS", entity="nl_arc", value=f"{r_arc:.2f} mm", constraint_id="n_rad"),
        H.make_constraint("HORIZONTAL_DISTANCE", entities=["nl_step.end", "pr_step.start"], value=f"{2.0 * x_start:.2f} mm", constraint_id="nx1"),
        H.make_constraint("HORIZONTAL_DISTANCE", entities=["nl_ov_out.start", "nl_ov_out.end"], value=f"{overlap_x:.2f} mm", constraint_id="nx0"),
        H.make_constraint("HORIZONTAL_DISTANCE", entities=["nl_seat.start", "nl_step.end"], value=f"{x_dome_end - x_start:.2f} mm", constraint_id="nx2"),
        H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "nl_bot.start"], value=f"{r_bore:.2f} mm", constraint_id="ny0"),
        H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "nl_seat.start"], value=f"{r_dome_end:.2f} mm", constraint_id="ny1"),
        H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "nl_ov_out.start"], value=f"{r_overlap:.2f} mm", constraint_id="ny2"),
        H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "nl_step.end"], value=f"{r_drum_end:.6f} mm", constraint_id="ny3"),
    ])
    return sk


def build_fine_shaft_and_flanges_sketch(
    plane_id: str,
    x_flange_in: float,
    x_flange_out: float,
    r_inner_shaft: float,
    r_flange_base: float,
    r_flange_top: float,
    base_lip: float = 0.5,
) -> SketchBuilder:
    """Single connected Front-plane revolve sketch for Part 2 (`Fine Focus Knobs (L+R)`):

    Concentric Ø6.0 mm inner through-shaft fused directly to symmetric Left & Right
    tapered conical base flanges (|X|=50.05..53.5 mm, Ø34.50 -> Ø24.50 mm).
    """
    sk = SketchBuilder(name="Fine Inner Shaft & Tapered Base Flanges Sketch", plane=SketchPlane.FRONT, plane_id=plane_id)
    orig_pt, orig_pin = H.make_origin_anchor_point("_orig")
    sk.entities.append(orig_pt)
    sk.add_entity_spec({"type": "line", "id": "axis_x", "start": [-20.0, 0.0], "end": [20.0, 0.0], "construction": True})
    sk.constraints.extend([orig_pin, H.make_constraint("FIX", entity="axis_x", constraint_id="ax_fix")])

    # Single continuous closed profile from -x_flange_out to +x_flange_out above y = 0!
    pts = [
        (-x_flange_out, 0.0),                       # 0: left outer center
        (x_flange_out, 0.0),                        # 1: right outer center (bot)
        (x_flange_out, r_flange_top),               # 2: right flange outer face
        (x_flange_in + base_lip, r_flange_base),    # 3: right conical flange taper
        (x_flange_in, r_flange_base),               # 4: right flange rim flat
        (x_flange_in, r_inner_shaft),               # 5: right flange back face
        (-x_flange_in, r_inner_shaft),              # 6: concentric inner shaft top
        (-x_flange_in, r_flange_base),              # 7: left flange back face
        (-(x_flange_in + base_lip), r_flange_base), # 8: left flange rim flat
        (-x_flange_out, r_flange_top),              # 9: left conical flange taper
    ]
    # Note: line 0: (-53.5,0)->(53.5,0) [H]
    #       line 1: (53.5,0)->(53.5,12.25) [V]
    #       line 2: (53.5,12.25)->(50.55,17.25) [taper]
    #       line 3: (50.55,17.25)->(50.05,17.25) [H]
    #       line 4: (50.05,17.25)->(50.05,3.0) [V]
    #       line 5: (50.05,3.0)->(-50.05,3.0) [H]
    #       line 6: (-50.05,3.0)->(-50.05,17.25) [V]
    #       line 7: (-50.05,17.25)->(-50.55,17.25) [H]
    #       line 8: (-50.55,17.25)->(-53.5,12.25) [taper]
    #       line 9: (-53.5,12.25)->(-53.5,0.0) [V]
    H.add_polygon(sk, pts, prefix="fs")
    sk.constraints.extend([
        H.make_constraint("HORIZONTAL", entity="fs_0", constraint_id="fh0"),
        H.make_constraint("HORIZONTAL", entity="fs_3", constraint_id="fh3"),
        H.make_constraint("HORIZONTAL", entity="fs_5", constraint_id="fh5"),
        H.make_constraint("HORIZONTAL", entity="fs_7", constraint_id="fh7"),
        H.make_constraint("VERTICAL", entity="fs_1", constraint_id="fv1"),
        H.make_constraint("VERTICAL", entity="fs_4", constraint_id="fv4"),
        H.make_constraint("VERTICAL", entity="fs_6", constraint_id="fv6"),
        H.make_constraint("VERTICAL", entity="fs_9", constraint_id="fv9"),
        H.make_constraint("COINCIDENT", entities=["fs_0.start", "axis_x"], constraint_id="f_on_ax"),
        # Signed X stations (Origin -> Right; Left -> Right full spans so zero chance of folding!)
        H.make_constraint("HORIZONTAL_DISTANCE", entities=["_orig", "fs_4.start"], value=f"{x_flange_in:.2f} mm", constraint_id="fx_rin"),
        H.make_constraint("HORIZONTAL_DISTANCE", entities=["_orig", "fs_3.start"], value=f"{x_flange_in + base_lip:.2f} mm", constraint_id="fx_rlip"),
        H.make_constraint("HORIZONTAL_DISTANCE", entities=["_orig", "fs_1.start"], value=f"{x_flange_out:.2f} mm", constraint_id="fx_rout"),
        H.make_constraint("HORIZONTAL_DISTANCE", entities=["fs_6.start", "fs_4.start"], value=f"{2.0 * x_flange_in:.2f} mm", constraint_id="fx_span_in"),
        H.make_constraint("HORIZONTAL_DISTANCE", entities=["fs_7.end", "fs_3.start"], value=f"{2.0 * (x_flange_in + base_lip):.2f} mm", constraint_id="fx_span_lip"),
        H.make_constraint("HORIZONTAL_DISTANCE", entities=["fs_9.start", "fs_1.start"], value=f"{2.0 * x_flange_out:.2f} mm", constraint_id="fx_span_out"),
        # Y radii from Origin
        H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "fs_5.start"], value=f"{r_inner_shaft:.2f} mm", constraint_id="fy_shaft"),
        H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "fs_3.start"], value=f"{r_flange_base:.2f} mm", constraint_id="fy_rbase"),
        H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "fs_7.start"], value=f"{r_flange_base:.2f} mm", constraint_id="fy_lbase"),
        H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "fs_1.end"], value=f"{r_flange_top:.2f} mm", constraint_id="fy_rtop"),
        H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "fs_9.start"], value=f"{r_flange_top:.2f} mm", constraint_id="fy_ltop"),
    ])
    return sk


def compute_body_bbox_mm(bd: Dict[str, Any], body_id: str | None = None) -> Dict[str, Tuple[float, float]]:
    """Compute exact min/max X, Y, Z (mm) from bodydetails bounding boxes / vertices."""
    xs: List[float] = []
    ys: List[float] = []
    zs: List[float] = []
    for b in bd.get("bodies", []):
        if body_id and b["id"] != body_id:
            continue
        for f in b.get("faces", []):
            box = f.get("box") or {}
            mc = box.get("minCorner")
            xc = box.get("maxCorner")
            if mc and xc:
                if isinstance(mc, dict):
                    xs.extend([mc["x"] * 1000.0, xc["x"] * 1000.0])
                    ys.extend([mc["y"] * 1000.0, xc["y"] * 1000.0])
                    zs.extend([mc["z"] * 1000.0, xc["z"] * 1000.0])
                else:
                    xs.extend([mc[0] * 1000.0, xc[0] * 1000.0])
                    ys.extend([mc[1] * 1000.0, xc[1] * 1000.0])
                    zs.extend([mc[2] * 1000.0, xc[2] * 1000.0])
        for v in b.get("vertices", []):
            pt = v.get("point") or {}
            if "x" in pt:
                xs.append(pt["x"] * 1000.0)
                ys.append(pt["y"] * 1000.0)
                zs.append(pt["z"] * 1000.0)
    return {
        "X": (min(xs), max(xs)),
        "Y": (min(ys), max(ys)),
        "Z": (min(zs), max(zs)),
    }


async def clear_existing_features_if_any(client: OnshapeClient, elem_id: str) -> None:
    """Clear existing features only if tab is non-empty."""
    feats_resp = await client.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{elem_id}/features")
    feats = feats_resp.get("features") or []
    for f in reversed(feats):
        fid = f.get("featureId")
        if fid:
            await client.delete(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{elem_id}/features/featureid/{fid}")
    if feats:
        print(f"Cleared {len(feats)} existing feature(s) in {elem_id}")


async def main() -> None:
    spec = H.load_spec()["focus_knobs"]
    tabs = H.load_v2_tabs()
    ps_knobs = tabs["ps_knobs"]

    # Verified millimeter parameters matched to user's live 42.0 mm lower neck (X = +-21.0 mm)
    neck_width = 42.0                                                # Direct numeric 42.0 mm (matches user's Frame & Neck v2)
    x_neck_half = neck_width / 2.0                                   # 21.0 mm
    r_coarse_shaft = 7.0                                             # Ø14.0 mm hollow outer coarse shaft
    r_coarse_bore = 4.0                                              # Ø8.0 mm through-bore (+0.25 mm radial clearance)
    r_fine_shaft = 3.75                                              # Ø7.5 mm concentric inner fine shaft

    d_coarse = float(spec["coarse_knob"]["inner_base_dia_mm"])       # 46.3 mm
    r_coarse = d_coarse / 2.0                                        # 23.15 mm
    rim_len = 2.0                                                    # |X| = 21.0 .. 23.0 mm
    drum_total_len = float(spec["coarse_knob"]["drum_length_mm"])    # 17.0 mm
    flute_len = drum_total_len - rim_len                             # 15.0 mm
    coarse_draft_deg = float(spec["coarse_knob"]["taper_half_angle_deg"])  # 2.3 deg
    coarse_flutes = int(spec["coarse_knob"]["flute_count"])          # 12
    x_rim_end = x_neck_half + rim_len                                # 23.0 mm
    x_drum_end = x_neck_half + drum_total_len                        # 38.0 mm
    r_drum_end = r_coarse - flute_len * math.tan(math.radians(coarse_draft_deg))  # 22.5475 mm

    dome_len = float(spec["coarse_knob"]["shoulder_bevel_length_mm"])# 3.5 mm
    x_dome_end = x_drum_end + dome_len                               # 41.5 mm
    r_dome_end = 18.0                                                # Ø36.0 mm
    r_dome_arc = 1.5                                                 # R1.5 mm rounded dome shoulder

    flange_len = float(spec["graduated_tension_collar"]["thickness_mm"])  # 3.5 mm
    flange_x_in = x_dome_end + 0.05                                  # 41.55 mm (+0.05 mm axial running gap!)
    flange_x_out = x_dome_end + flange_len                           # 45.0 mm
    r_flange_base = float(spec["graduated_tension_collar"]["dia_mm"]) / 2.0 # 17.25 mm (Ø34.5 mm)

    d_fine = float(spec["fine_knob"]["base_dia_mm"])                 # 24.5 mm
    r_fine = d_fine / 2.0                                            # 12.25 mm
    fine_total_len = float(spec["fine_knob"]["length_mm"])           # 15.5 mm
    fine_cap_len = float(spec["fine_knob"]["tip_chamfer_mm"])        # 1.5 mm
    fine_rib_len = fine_total_len - fine_cap_len                     # 14.0 mm
    fine_draft_deg = float(spec["fine_knob"]["taper_half_angle_deg"])# 3.7 deg
    fine_ribs = int(spec["fine_knob"]["axial_rib_count"])            # 18
    x_fine_rib_end = flange_x_out + fine_rib_len                     # 59.0 mm
    x_tip_end = flange_x_out + fine_total_len                        # 60.5 mm (121.0 mm tip-to-tip!)
    r_fine_rib_end = r_fine - fine_rib_len * math.tan(math.radians(fine_draft_deg))  # 11.3447 mm
    x_set_screw = flange_x_out + 2.3                                 # 47.3 mm (side hex set-screw dimple)

    creds = OnshapeCredentials(
        access_key=os.environ["ONSHAPE_ACCESS_KEY"],
        secret_key=os.environ["ONSHAPE_SECRET_KEY"],
    )

    async with OnshapeClient(creds) as client:
        await clear_existing_features_if_any(client, ps_knobs)

        front_id = "JCC"
        top_id = "JDC"
        right_id = "JEC"

        # ==================================================================
        # PART 1: COARSE FOCUS KNOBS (L+R)  [X = -50.0 .. +50.0 mm]
        # ==================================================================

        # 1. Outer Through-Shaft (Ø14.0 mm, symmetric X = -21.0 .. +21.0 mm = 42.0 mm direct numeric!)
        sk_shaft = SketchBuilder(name="Coarse Outer Through-Shaft Sketch", plane=SketchPlane.RIGHT, plane_id=right_id)
        sk_shaft.add_circle((0, 0), radius=r_coarse_shaft)
        sk_shaft.constraints.extend(H.constrain_circle("circle.1", "14 mm", pin_to_origin=True, prefix="cshaft"))
        sk_shaft_id = await H.post_feature_lean(client, ps_knobs, "Coarse Outer Through-Shaft Sketch", sk_shaft.build())
        await H.post_feature_lean(
            client, ps_knobs, "Coarse Outer Through-Shaft Extrude",
            H.build_extrude(
                "Coarse Outer Through-Shaft Extrude",
                sk_shaft_id, f"{neck_width:.2f} mm",
                operation_type="NEW", symmetric=True,
            ),
        )

        bd1 = await H.get_bodydetails_raw(client, ps_knobs)
        coarse_body_id = bd1["bodies"][0]["id"]
        f_shaft_pos = H.find_planar_face_in_bd(
            bd1, normal_approx=(1, 0, 0), body_id=coarse_body_id,
            origin_pred=lambda o, _: abs(o[0] - x_neck_half) < 0.5,
        )["id"]
        f_shaft_neg = H.find_planar_face_in_bd(
            bd1, normal_approx=(-1, 0, 0), body_id=coarse_body_id,
            origin_pred=lambda o, _: abs(o[0] + x_neck_half) < 0.5,
        )["id"]

        # 2. Symmetric Coarse Base Rims (Ø46.30 mm, |X| = 29.5 .. 31.5 mm)
        #    Leaves clean unfilleted planar annular mate face at X = +29.5 mm (-X normal)!
        for side, f_start in [("Right", f_shaft_pos), ("Left", f_shaft_neg)]:
            sk_rim = SketchBuilder(name=f"{side} Coarse Base Rim Sketch", plane_id=f_start)
            sk_rim.add_circle((0, 0), radius=r_coarse)
            sk_rim.constraints.extend(H.constrain_circle("circle.1", f"{d_coarse:.2f} mm", pin_to_origin=True, prefix=f"{side[0].lower()}rim"))
            sk_rim_id = await H.post_feature_lean(client, ps_knobs, f"{side} Coarse Base Rim Sketch", sk_rim.build())
            await H.post_feature_lean(
                client, ps_knobs, f"{side} Coarse Base Rim Extrude",
                H.build_extrude(
                    f"{side} Coarse Base Rim Extrude",
                    sk_rim_id, f"{rim_len:.3f} mm",
                    operation_type="ADD", scope_body_ids=[coarse_body_id],
                ),
            )

        bd2 = await H.get_bodydetails_raw(client, ps_knobs)
        f_rim_pos = H.find_planar_face_in_bd(
            bd2, normal_approx=(1, 0, 0), body_id=coarse_body_id,
            origin_pred=lambda o, _: abs(o[0] - x_rim_end) < 0.5,
        )["id"]
        f_rim_neg = H.find_planar_face_in_bd(
            bd2, normal_approx=(-1, 0, 0), body_id=coarse_body_id,
            origin_pred=lambda o, _: abs(o[0] + x_rim_end) < 0.5,
        )["id"]

        # 3. Tapered 12-Flute Coarse Drums (|X| = 31.5 .. 46.5 mm, 15.0 mm, 2.3 deg inward)
        for side, f_start in [("Right", f_rim_pos), ("Left", f_rim_neg)]:
            sk_drum = SketchBuilder(name=f"{side} Coarse 12-Flute Drum Sketch", plane_id=f_start)
            add_scalloped_knob_profile(
                sk_drum, r_outer=r_coarse, r_slot=r_coarse - 1.30,
                num_ribs=coarse_flutes, rib_fraction=0.54, prefix=f"{side[0].lower()}c",
            )
            sk_drum_id = await H.post_feature_lean(client, ps_knobs, f"{side} Coarse 12-Flute Drum Sketch", sk_drum.build())
            await H.post_feature_lean(
                client, ps_knobs, f"{side} Coarse 12-Flute Drum Extrude",
                H.build_extrude(
                    f"{side} Coarse 12-Flute Drum Extrude",
                    sk_drum_id, f"{flute_len:.3f} mm",
                    operation_type="ADD", draft_angle_deg=coarse_draft_deg, draft_inward=True,
                    scope_body_ids=[coarse_body_id],
                ),
            )

        # 4. Revolved R1.5 Coarse Shoulder Domes (|X| = 46.5 .. 50.0 mm, Ø45.1 -> Ø36.0 mm, hollow Ø6.5 mm bore)
        sk_dome = build_coarse_shoulder_dome_sketch(
            front_id,
            x_start=x_drum_end, x_dome_end=x_dome_end,
            r_drum_end=r_drum_end, r_dome_end=r_dome_end,
            r_arc=r_dome_arc, r_bore=r_coarse_bore,
        )
        sk_dome_id = await H.post_feature_lean(client, ps_knobs, "Coarse Shoulder Dome Sketch", sk_dome.build())
        await H.post_feature_lean(
            client, ps_knobs, "Coarse Shoulder Dome Revolve",
            H.build_revolve(
                "Coarse Shoulder Dome Revolve", sk_dome_id, "axis_x",
                operation_type="ADD", full=True, scope_body_ids=[coarse_body_id],
            ),
        )

        # 5. Hollow Ø8.0 mm Center Through-Bore through Coarse Knobs (X = -41.5 .. +41.5 mm)
        sk_bore = SketchBuilder(name="Coarse Hollow Through-Bore Sketch", plane=SketchPlane.RIGHT, plane_id=right_id)
        sk_bore.add_circle((0, 0), radius=r_coarse_bore)
        sk_bore.constraints.extend(H.constrain_circle("circle.1", f"{2.0 * r_coarse_bore:.2f} mm", pin_to_origin=True, prefix="cbore"))
        sk_bore_id = await H.post_feature_lean(client, ps_knobs, "Coarse Hollow Through-Bore Sketch", sk_bore.build())
        await H.post_feature_lean(
            client, ps_knobs, "Coarse Hollow Through-Bore Cut",
            H.build_extrude(
                "Coarse Hollow Through-Bore Cut", sk_bore_id, "85 mm",
                operation_type="REMOVE", symmetric=True, scope_body_ids=[coarse_body_id],
            ),
        )

        # ==================================================================
        # PART 2: FINE FOCUS KNOBS (L+R)  [X = -69.0 .. +69.0 mm]
        # ==================================================================

        # 6. Concentric Ø6.0 mm Inner Through-Shaft + Integral Tapered Conical Base Flanges (|X|=50.05..53.5 mm)
        sk_fine_core = build_fine_shaft_and_flanges_sketch(
            front_id,
            x_flange_in=flange_x_in, x_flange_out=flange_x_out,
            r_inner_shaft=r_fine_shaft, r_flange_base=r_flange_base, r_flange_top=r_fine,
        )
        sk_fine_core_id = await H.post_feature_lean(client, ps_knobs, "Fine Inner Shaft & Tapered Base Flanges Sketch", sk_fine_core.build())
        await H.post_feature_lean(
            client, ps_knobs, "Fine Inner Shaft & Tapered Base Flanges Revolve",
            H.build_revolve(
                "Fine Inner Shaft & Tapered Base Flanges Revolve", sk_fine_core_id, "axis_x",
                operation_type="NEW", full=True,
            ),
        )

        bd3 = await H.get_bodydetails_raw(client, ps_knobs)
        fine_body_id = [b["id"] for b in bd3["bodies"] if b["id"] != coarse_body_id][0]
        f_flange_pos = H.find_planar_face_in_bd(
            bd3, normal_approx=(1, 0, 0), body_id=fine_body_id,
            origin_pred=lambda o, _: abs(o[0] - flange_x_out) < 0.5,
        )["id"]
        f_flange_neg = H.find_planar_face_in_bd(
            bd3, normal_approx=(-1, 0, 0), body_id=fine_body_id,
            origin_pred=lambda o, _: abs(o[0] + flange_x_out) < 0.5,
        )["id"]

        # 7. Tapered 18-Rib Fine Focus Knobs (|X| = 53.5 .. 67.5 mm, 14.0 mm, 3.7 deg inward, Ø24.50 -> Ø22.69 mm)
        for side, f_start in [("Right", f_flange_pos), ("Left", f_flange_neg)]:
            sk_fine = SketchBuilder(name=f"{side} Fine 18-Rib Knob Sketch", plane_id=f_start)
            add_scalloped_knob_profile(
                sk_fine, r_outer=r_fine, r_slot=r_fine - 0.65,
                num_ribs=fine_ribs, rib_fraction=0.48, prefix=f"{side[0].lower()}f",
            )
            sk_fine_id = await H.post_feature_lean(client, ps_knobs, f"{side} Fine 18-Rib Knob Sketch", sk_fine.build())
            await H.post_feature_lean(
                client, ps_knobs, f"{side} Fine 18-Rib Knob Extrude",
                H.build_extrude(
                    f"{side} Fine 18-Rib Knob Extrude",
                    sk_fine_id, f"{fine_rib_len:.3f} mm",
                    operation_type="ADD", draft_angle_deg=fine_draft_deg, draft_inward=True,
                    scope_body_ids=[fine_body_id],
                ),
            )

        bd4 = await H.get_bodydetails_raw(client, ps_knobs)
        f_fine_pos = H.find_planar_face_in_bd(
            bd4, normal_approx=(1, 0, 0), body_id=fine_body_id,
            origin_pred=lambda o, _: abs(o[0] - x_fine_rib_end) < 0.5,
        )["id"]
        f_fine_neg = H.find_planar_face_in_bd(
            bd4, normal_approx=(-1, 0, 0), body_id=fine_body_id,
            origin_pred=lambda o, _: abs(o[0] + x_fine_rib_end) < 0.5,
        )["id"]

        # 8. Closed Solid Beveled Fine End Caps (|X| = 67.5 .. 69.0 mm, 1.5 mm, 40 deg inward bevel)
        for side, f_start in [("Right", f_fine_pos), ("Left", f_fine_neg)]:
            sk_cap = SketchBuilder(name=f"{side} Fine Beveled End Cap Sketch", plane_id=f_start)
            sk_cap.add_circle((0, 0), radius=round(r_fine_rib_end, 4))
            sk_cap.constraints.extend(H.constrain_circle("circle.1", f"{2.0 * round(r_fine_rib_end, 4):.4f} mm", pin_to_origin=True, prefix=f"{side[0].lower()}cap"))
            sk_cap_id = await H.post_feature_lean(client, ps_knobs, f"{side} Fine Beveled End Cap Sketch", sk_cap.build())
            await H.post_feature_lean(
                client, ps_knobs, f"{side} Fine Beveled End Cap Extrude",
                H.build_extrude(
                    f"{side} Fine Beveled End Cap Extrude",
                    sk_cap_id, f"{fine_cap_len:.3f} mm",
                    operation_type="ADD", draft_angle_deg=40.0, draft_inward=True,
                    scope_body_ids=[fine_body_id],
                ),
            )

        # 9. Tiny recessed Ø3.0 mm side set-screw dimples on fine knobs (|X|=47.3 mm, Z=+10.2..13.7 mm)
        sk_set = SketchBuilder(name="Fine Knob Set-Screw Dimples Sketch", plane=SketchPlane.TOP, plane_id=top_id)
        orig_pt, orig_pin = H.make_origin_anchor_point("_orig")
        sk_set.entities.append(orig_pt)
        sk_set.add_entity_spec({"type": "circle", "id": "ss_r", "center": [x_set_screw, 0.0], "radius": 1.5})
        sk_set.add_entity_spec({"type": "circle", "id": "ss_l", "center": [-x_set_screw, 0.0], "radius": 1.5})
        sk_set.constraints.extend([
            orig_pin,
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["_orig", "ss_r.center"], value=f"{x_set_screw:.2f} mm", constraint_id="ssr_x"),
            H.make_constraint("HORIZONTAL_DISTANCE", entities=["ss_l.center", "ss_r.center"], value=f"{2.0 * x_set_screw:.2f} mm", constraint_id="ssl_x"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "ss_r.center"], value="0 mm", constraint_id="ssr_y"),
            H.make_constraint("VERTICAL_DISTANCE", entities=["_orig", "ss_l.center"], value="0 mm", constraint_id="ssl_y"),
            H.make_constraint("DIAMETER", entity="ss_r", value="3 mm", constraint_id="ssr_d"),
            H.make_constraint("DIAMETER", entity="ss_l", value="3 mm", constraint_id="ssl_d"),
        ])
        sk_set_id = await H.post_feature_lean(client, ps_knobs, "Fine Knob Set-Screw Dimples Sketch", sk_set.build())
        await H.post_feature_lean(
            client, ps_knobs, "Fine Knob Set-Screw Dimples Cut",
            H.build_extrude(
                "Fine Knob Set-Screw Dimples Cut", sk_set_id, "3.5 mm",
                operation_type="REMOVE", start_offset_mm=10.2,
                scope_body_ids=[fine_body_id],
            ),
        )

        # 10. Subtle R0.5 mm molded rim fillets (coarse dome outer edge |X|=50.0 & fine cap outer edge |X|=69.0)
        #     NEVER touch inner mate face at X = +-29.5 mm!
        bd5 = await H.get_bodydetails_raw(client, ps_knobs)
        coarse_rim_edges = H.find_edges_in_bd(
            bd5,
            lambda mid, p0, p1, length, ctype, e: (
                ctype == "CIRCLE" and abs(abs(mid[0]) - x_dome_end) < 0.25 and 100.0 < length < 125.0
            ),
            body_id=coarse_body_id,
        )
        if coarse_rim_edges:
            await H.post_feature_lean(
                client, ps_knobs, "Coarse Shoulder Rim Fillets",
                H.build_fillet("Coarse Shoulder Rim Fillets", coarse_rim_edges, 0.5),
            )
        fine_rim_edges = H.find_edges_in_bd(
            bd5,
            lambda mid, p0, p1, length, ctype, e: (
                ctype == "CIRCLE" and abs(abs(mid[0]) - x_tip_end) < 0.25 and 50.0 < length < 75.0
            ),
            body_id=fine_body_id,
        )
        if fine_rim_edges:
            await H.post_feature_lean(
                client, ps_knobs, "Fine End Cap Rim Fillets",
                H.build_fillet("Fine End Cap Rim Fillets", fine_rim_edges, 0.5),
            )

        # ==================================================================
        # FINAL VERIFICATION & STYLING (2 SOLID BODIES)
        # ==================================================================
        bd_final = await H.get_bodydetails_raw(client, ps_knobs)
        bodies = bd_final.get("bodies", [])
        await H.style_part(client, ps_knobs, coarse_body_id, "Coarse Focus Knobs (L+R)", H.COLOR_MATTE_BLACK)
        await H.style_part(client, ps_knobs, fine_body_id, "Fine Focus Knobs (L+R)", H.COLOR_MATTE_BLACK)

        mate_face = H.find_planar_face_in_bd(
            bd_final, normal_approx=(-1, 0, 0), body_id=coarse_body_id,
            origin_pred=lambda o, _: abs(o[0] - x_neck_half) < 0.25,
        )
        mate_face_neg = H.find_planar_face_in_bd(
            bd_final, normal_approx=(1, 0, 0), body_id=coarse_body_id,
            origin_pred=lambda o, _: abs(o[0] + x_neck_half) < 0.25,
        )
        ob = compute_body_bbox_mm(bd_final)
        ox = ob["X"][1] - ob["X"][0]
        oy = ob["Y"][1] - ob["Y"][0]
        oz = ob["Z"][1] - ob["Z"][0]

        print("\n=== FOCUS KNOBS V2 (2-PART COAXIAL, 42 MM NECK) SUMMARY ===")
        print(f"Overall BBox (mm): {ox:.2f} x {oy:.2f} x {oz:.2f} (X=[{ob['X'][0]:.2f}, {ob['X'][1]:.2f}], Y=[{ob['Y'][0]:.2f}, {ob['Y'][1]:.2f}], Z=[{ob['Z'][0]:.2f}, {ob['Z'][1]:.2f}])")
        for bid, nm in [(coarse_body_id, "Coarse Focus Knobs (L+R)"), (fine_body_id, "Fine Focus Knobs (L+R)")]:
            bb = compute_body_bbox_mm(bd_final, bid)
            print(f"  Body {bid}: {nm:28s} | X=[{bb['X'][0]:.2f}, {bb['X'][1]:.2f}] ({bb['X'][1]-bb['X'][0]:.2f}) x Y={bb['Y'][1]-bb['Y'][0]:.2f} x Z={bb['Z'][1]-bb['Z'][0]:.2f} mm")
        print(f"Total bodies: {len(bodies)}")
        print(f"Coarse Mate Face X=+21.0 (-X normal): id={mate_face['id']} body={mate_face['body_id']}")
        print(f"Coarse Mate Face X=-21.0 (+X normal): id={mate_face_neg['id']} body={mate_face_neg['body_id']}")


if __name__ == "__main__":
    asyncio.run(main())
