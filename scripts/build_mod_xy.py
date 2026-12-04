"""Build 3D-printable XY Stage Motorization Mod in Onshape Part Studio `XY Stage Motorization Mod`.

Stage Local Frame: (X=0, Y=0) = optical axis; Z=0 = stage top surface (world Z = +150.0 mm in Motorized Assembly).
Approved 3-gear train (per #38/#39): 16T Pinion -> 20T Idler -> 32T Knob Gear @ m=1.0 mm (2:1 reduction),
keeping Lower X-Knob gear OD=34 mm clear of Illuminator Bellows (+1.98 mm) across full dY=+-15 mm travel!

All sketches are 100% Origin-anchored, fully constrained (ZERO FIX, ZERO ERROR/WARNING), and driven parametrically
by Microscope Parameters (#stage_width, #stage_rib_pocket_width, #xy_gear_module, #xy_motor_teeth, #xy_idler_teeth,
#xy_knob_teeth, #xy_knob_idler_dist, #xy_center_dist, #gear_face_width, #gear_pressure_angle, #gear_backlash,
#print_clearance, #m3_hole_dia, #m3_nut_af, #xy_knob_upper_dia, #xy_knob_lower_dia).

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.build_mod_xy
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv(r"c:\Code\Microscope\tools\onshape-mcp\.env")

from loguru import logger

logger.remove()

from onshape_mcp.api.client import OnshapeClient, OnshapeCredentials
from onshape_mcp.builders.offset_plane import OffsetPlaneBuilder
from onshape_mcp.builders.sketch import SketchBuilder, serialize_entity_spec

import scripts.cad_helpers as H

TOP = "JDC"    # Top plane:   sketch x=+X, y=+Y, normal +Z
FRONT = "JCC"  # Front plane: sketch x=+X, y=+Z, normal -Y
RIGHT = "JEC"  # Right plane: sketch x=+Y, y=+Z, normal +X

KX, KY = 45.5, 24.5
C_DEF = 44.0       # default #xy_center_dist (16T->20T->32T @ m=1.0)
DKI_DEF = 26.0     # default #xy_knob_idler_dist (20T->32T @ m=1.0)

# Crisp 3D-print color palette (matching Focus mod)
COLOR_SLATE_BLUE = {"red": 68, "green": 102, "blue": 138}
COLOR_AMBER_ORANGE = {"red": 230, "green": 145, "blue": 35}
COLOR_TEAL_CYAN = {"red": 32, "green": 168, "blue": 178}
COLOR_MINT_GREEN = {"red": 58, "green": 178, "blue": 128}

META_PATH = Path(r"c:\Code\Microscope\scans\analysis\mod_xy_meta.json")
MC = H.make_constraint


# ==============================================================================
# Fully-Constrained, Zero-FIX Sketch Primitive Helpers (signed [smaller, larger]!)
# ==============================================================================

def _line(eid: str, p0: Tuple[float, float], p1: Tuple[float, float], construction: bool = False) -> Dict[str, Any]:
    return serialize_entity_spec({"type": "line", "id": eid, "start": [round(p0[0], 5), round(p0[1], 5)],
                                  "end": [round(p1[0], 5), round(p1[1], 5)], "construction": construction})


def _circle(eid: str, center: Tuple[float, float], radius: float, construction: bool = False) -> Dict[str, Any]:
    return serialize_entity_spec({"type": "circle", "id": eid, "center": [round(center[0], 5), round(center[1], 5)],
                                  "radius": round(radius, 5), "construction": construction})


def _arc(eid: str, center: Tuple[float, float], radius: float, start_deg: float, end_deg: float, construction: bool = False) -> Dict[str, Any]:
    return serialize_entity_spec({
        "type": "arc", "id": eid,
        "center": [round(center[0], 5), round(center[1], 5)],
        "radius": round(radius, 5),
        "start_angle": f"{start_deg} deg",
        "end_angle": f"{end_deg} deg",
        "short_arc": False,
        "construction": construction,
    })


def _hdist_signed(p_ref: str, x_val: float, x_expr: str, cid: str, orig: str = "_orig") -> Dict[str, Any]:
    """Signed HORIZONTAL_DISTANCE between _orig (0) and p_ref at x_val (always [smaller, larger])."""
    if x_val >= 0:
        return MC("HORIZONTAL_DISTANCE", entities=[orig, p_ref], value=x_expr, constraint_id=cid)
    return MC("HORIZONTAL_DISTANCE", entities=[p_ref, orig], value=x_expr, constraint_id=cid)


def _vdist_signed(p_ref: str, y_val: float, y_expr: str, cid: str, orig: str = "_orig") -> Dict[str, Any]:
    """Signed VERTICAL_DISTANCE between _orig (0) and p_ref at y_val (always [smaller, larger])."""
    if y_val >= 0:
        return MC("VERTICAL_DISTANCE", entities=[orig, p_ref], value=y_expr, constraint_id=cid)
    return MC("VERTICAL_DISTANCE", entities=[p_ref, orig], value=y_expr, constraint_id=cid)


def add_rect_constrained(
    ents: List[Dict[str, Any]],
    cons: List[Dict[str, Any]],
    prefix: str,
    x0: float, y0: float, x1: float, y1: float,
    *,
    w_expr: str,
    h_expr: str,
    x0_expr: Optional[str] = None,
    x1_expr: Optional[str] = None,
    y0_expr: Optional[str] = None,
    y1_expr: Optional[str] = None,
    construction: bool = False,
) -> None:
    """Append an axis-aligned rectangle (x0<x1, y0<y1) with exact 12/12 DOFs constrained to _orig."""
    b, r, t, l = f"{prefix}_b", f"{prefix}_r", f"{prefix}_t", f"{prefix}_l"
    ents.extend([
        _line(b, (x0, y0), (x1, y0), construction=construction),
        _line(r, (x1, y0), (x1, y1), construction=construction),
        _line(t, (x1, y1), (x0, y1), construction=construction),
        _line(l, (x0, y1), (x0, y0), construction=construction),
    ])
    cons.extend([
        MC("HORIZONTAL", entity=b, constraint_id=f"{prefix}_hb"),
        MC("HORIZONTAL", entity=t, constraint_id=f"{prefix}_ht"),
        MC("VERTICAL", entity=r, constraint_id=f"{prefix}_vr"),
        MC("VERTICAL", entity=l, constraint_id=f"{prefix}_vl"),
        MC("COINCIDENT", entities=[f"{b}.end", f"{r}.start"], constraint_id=f"{prefix}_c0"),
        MC("COINCIDENT", entities=[f"{r}.end", f"{t}.start"], constraint_id=f"{prefix}_c1"),
        MC("COINCIDENT", entities=[f"{t}.end", f"{l}.start"], constraint_id=f"{prefix}_c2"),
        MC("COINCIDENT", entities=[f"{l}.end", f"{b}.start"], constraint_id=f"{prefix}_c3"),
        MC("HORIZONTAL_DISTANCE", entities=[f"{b}.start", f"{b}.end"], value=w_expr, constraint_id=f"{prefix}_w"),
        MC("VERTICAL_DISTANCE", entities=[f"{r}.start", f"{r}.end"], value=h_expr, constraint_id=f"{prefix}_h"),
    ])
    # Anchor X (either x0 or x1)
    if x0_expr is not None:
        cons.append(_hdist_signed(f"{b}.start", x0, x0_expr, f"{prefix}_ax"))
    elif x1_expr is not None:
        cons.append(_hdist_signed(f"{b}.end", x1, x1_expr, f"{prefix}_ax"))
    else:
        raise ValueError(f"{prefix}: specify x0_expr or x1_expr")
    # Anchor Y (either y0 or y1)
    if y0_expr is not None:
        cons.append(_vdist_signed(f"{b}.start", y0, y0_expr, f"{prefix}_ay"))
    elif y1_expr is not None:
        cons.append(_vdist_signed(f"{r}.end", y1, y1_expr, f"{prefix}_ay"))
    else:
        raise ValueError(f"{prefix}: specify y0_expr or y1_expr")


def add_circle_constrained(
    ents: List[Dict[str, Any]],
    cons: List[Dict[str, Any]],
    cid: str,
    cx: float, cy: float, r_seed: float,
    *,
    dia_expr: str,
    cx_expr: Optional[str] = None,
    cy_expr: Optional[str] = None,
    construction: bool = False,
) -> None:
    """Append a circle with exact 3/3 DOFs constrained to _orig (supports cx==0 or cy==0 cleanly!)."""
    ents.append(_circle(cid, (cx, cy), r_seed, construction=construction))
    if abs(cx) < 1e-9 and abs(cy) < 1e-9 and cx_expr is None and cy_expr is None:
        cons.append(MC("COINCIDENT", entities=[f"{cid}.center", "_orig"], constraint_id=f"{cid}_orig"))
    else:
        assert cx_expr is not None and cy_expr is not None
        cons.append(_hdist_signed(f"{cid}.center", cx, cx_expr, f"{cid}_dx"))
        cons.append(_vdist_signed(f"{cid}.center", cy, cy_expr, f"{cid}_dy"))
    cons.append(MC("DIAMETER", entity=cid, value=dia_expr, constraint_id=f"{cid}_dia"))


def add_stadium_slot_constrained(
    ents: List[Dict[str, Any]],
    cons: List[Dict[str, Any]],
    prefix: str,
    cx: float, cy: float,
    radius: float, half_len: float,
    *,
    axis: str,  # "Y" (elongated along Y) or "X" (elongated along X)
    r_expr: str,
    len_expr: str,
    c1_x_expr: str,
    c1_y_expr: str,
) -> None:
    """Append a fully-constrained stadium slot (2 lines + 2 semicircles + construction centerline, 0 FIX, 0 redundancy)."""
    if axis == "Y":
        # Centerline vertical from (cx, cy - half_len) to (cx, cy + half_len)
        p1 = (cx, cy - half_len)
        p2 = (cx, cy + half_len)
        cl = f"_{prefix}_cl"
        a1, a2 = f"{prefix}_a1", f"{prefix}_a2"  # a1=bottom (-180..0), a2=top (0..180)
        lr, ll = f"{prefix}_lr", f"{prefix}_ll"  # right & left vertical sides
        ents.extend([
            _line(cl, p1, p2, construction=True),
            _arc(a1, p1, radius, 180.0, 360.0),
            _arc(a2, p2, radius, 0.0, 180.0),
            _line(lr, (cx + radius, p1[1]), (cx + radius, p2[1])),
            _line(ll, (cx - radius, p2[1]), (cx - radius, p1[1])),
        ])
        cons.extend([
            MC("VERTICAL", entity=cl, constraint_id=f"{prefix}_clv"),
            _hdist_signed(f"{cl}.start", p1[0], c1_x_expr, f"{prefix}_cx"),
            _vdist_signed(f"{cl}.start", p1[1], c1_y_expr, f"{prefix}_cy"),
            MC("VERTICAL_DISTANCE", entities=[f"{cl}.start", f"{cl}.end"], value=len_expr, constraint_id=f"{prefix}_len"),
            MC("COINCIDENT", entities=[f"{a1}.center", f"{cl}.start"], constraint_id=f"{prefix}_ac1"),
            MC("COINCIDENT", entities=[f"{a2}.center", f"{cl}.end"], constraint_id=f"{prefix}_ac2"),
            MC("RADIUS", entity=a1, value=r_expr, constraint_id=f"{prefix}_r1"),
            MC("EQUAL", entities=[a1, a2], constraint_id=f"{prefix}_req"),
            # Exact-DOF closure: 4 COINCIDENT + 2 VERTICAL + 2 TANGENT = 12 constraints for 12 DOFs!
            MC("COINCIDENT", entities=[f"{a1}.end", f"{lr}.start"], constraint_id=f"{prefix}_j0"),
            MC("COINCIDENT", entities=[f"{lr}.end", f"{a2}.start"], constraint_id=f"{prefix}_j1"),
            MC("COINCIDENT", entities=[f"{a2}.end", f"{ll}.start"], constraint_id=f"{prefix}_j2"),
            MC("COINCIDENT", entities=[f"{ll}.end", f"{a1}.start"], constraint_id=f"{prefix}_j3"),
            MC("VERTICAL", entity=lr, constraint_id=f"{prefix}_v1"),
            MC("VERTICAL", entity=ll, constraint_id=f"{prefix}_v2"),
            MC("TANGENT", entities=[lr, a1], constraint_id=f"{prefix}_t1"),
            MC("TANGENT", entities=[ll, a1], constraint_id=f"{prefix}_t2"),
        ])
    else:
        # Centerline horizontal from (cx - half_len, cy) to (cx + half_len, cy)
        p1 = (cx - half_len, cy)
        p2 = (cx + half_len, cy)
        cl = f"_{prefix}_cl"
        a1, a2 = f"{prefix}_a1", f"{prefix}_a2"  # a1=left (90..270), a2=right (-90..90)
        lt, lb = f"{prefix}_lt", f"{prefix}_lb"
        ents.extend([
            _line(cl, p1, p2, construction=True),
            _arc(a1, p1, radius, 90.0, 270.0),
            _arc(a2, p2, radius, 270.0, 450.0),
            _line(lb, (p1[0], cy - radius), (p2[0], cy - radius)),
            _line(lt, (p2[0], cy + radius), (p1[0], cy + radius)),
        ])
        cons.extend([
            MC("HORIZONTAL", entity=cl, constraint_id=f"{prefix}_clh"),
            _hdist_signed(f"{cl}.start", p1[0], c1_x_expr, f"{prefix}_cx"),
            _vdist_signed(f"{cl}.start", p1[1], c1_y_expr, f"{prefix}_cy"),
            MC("HORIZONTAL_DISTANCE", entities=[f"{cl}.start", f"{cl}.end"], value=len_expr, constraint_id=f"{prefix}_len"),
            MC("COINCIDENT", entities=[f"{a1}.center", f"{cl}.start"], constraint_id=f"{prefix}_ac1"),
            MC("COINCIDENT", entities=[f"{a2}.center", f"{cl}.end"], constraint_id=f"{prefix}_ac2"),
            MC("RADIUS", entity=a1, value=r_expr, constraint_id=f"{prefix}_r1"),
            MC("EQUAL", entities=[a1, a2], constraint_id=f"{prefix}_req"),
            MC("COINCIDENT", entities=[f"{a1}.end", f"{lb}.start"], constraint_id=f"{prefix}_j0"),
            MC("COINCIDENT", entities=[f"{lb}.end", f"{a2}.start"], constraint_id=f"{prefix}_j1"),
            MC("COINCIDENT", entities=[f"{a2}.end", f"{lt}.start"], constraint_id=f"{prefix}_j2"),
            MC("COINCIDENT", entities=[f"{lt}.end", f"{a1}.start"], constraint_id=f"{prefix}_j3"),
            MC("HORIZONTAL", entity=lb, constraint_id=f"{prefix}_h1"),
            MC("HORIZONTAL", entity=lt, constraint_id=f"{prefix}_h2"),
            MC("TANGENT", entities=[lb, a1], constraint_id=f"{prefix}_t1"),
            MC("TANGENT", entities=[lt, a1], constraint_id=f"{prefix}_t2"),
        ])


def add_hex_nut_constrained(
    ents: List[Dict[str, Any]],
    cons: List[Dict[str, Any]],
    prefix: str,
    cx: float, cy: float,
    af_seed: float = 5.7,
    *,
    af_expr: str = "#m3_nut_af",
    cx_expr: str,
    cy_expr: str,
) -> None:
    """Append a regular hexagon (flat-top) circumscribed on construction circle DIAMETER=af_expr (0 FIX, exact DOFs!)."""
    cc = f"_{prefix}_cc"
    add_circle_constrained(ents, cons, cc, cx, cy, af_seed / 2.0, dia_expr=af_expr, cx_expr=cx_expr, cy_expr=cy_expr, construction=True)
    # Regular hexagon with flat bottom/top: vertices at angles 30, 90, 150, 210, 270, 330?
    # Wait: flat bottom/top means edges horizontal at y = cy +- af/2 -> vertices at 0, 60, 120, 180, 240, 300 deg!
    r_v = (af_seed / 2.0) / math.cos(math.radians(30.0))
    pts = [(cx + r_v * math.cos(math.radians(60 * i)), cy + r_v * math.sin(math.radians(60 * i))) for i in range(6)]
    for i in range(6):
        ents.append(_line(f"{prefix}_{i}", pts[i], pts[(i + 1) % 6]))
    for i in range(6):
        cons.append(MC("COINCIDENT", entities=[f"{prefix}_{i}.end", f"{prefix}_{(i + 1) % 6}.start"], constraint_id=f"{prefix}_c{i}"))
        cons.append(MC("TANGENT", entities=[f"{prefix}_{i}", cc], constraint_id=f"{prefix}_t{i}"))
    # Edge 1 (60->120) is top horizontal, Edge 4 (240->300) is bottom horizontal
    cons.extend([
        MC("HORIZONTAL", entity=f"{prefix}_1", constraint_id=f"{prefix}_h1"),
        MC("PARALLEL", entities=[f"{prefix}_1", f"{prefix}_4"], constraint_id=f"{prefix}_p0"),
        MC("PARALLEL", entities=[f"{prefix}_0", f"{prefix}_3"], constraint_id=f"{prefix}_p1"),
        MC("PARALLEL", entities=[f"{prefix}_2", f"{prefix}_5"], constraint_id=f"{prefix}_p2"),
        MC("EQUAL", entities=[f"{prefix}_1", f"{prefix}_0"], constraint_id=f"{prefix}_e0"),
        MC("EQUAL", entities=[f"{prefix}_1", f"{prefix}_2"], constraint_id=f"{prefix}_e1"),
    ])


# ==============================================================================
# Lean Onshape Builder Wrapper
# ==============================================================================

class ModBuilder:
    def __init__(self, client: OnshapeClient, elem_id: str):
        self.c = client
        self.e = elem_id
        self.planes: Dict[str, str] = {}
        self.known_bodies: set = set()

    async def feat(self, name: str, payload: dict) -> str:
        if "btType" not in payload:
            payload = {"btType": "BTFeatureDefinitionCall-1406", **payload}
        return await H.post_feature_lean(self.c, self.e, name, payload)

    async def plane_z(self, z: float) -> str:
        """Native cPlane parallel to Top at local Z=z (normal +Z)."""
        key = f"Z:{z:.2f}"
        if key not in self.planes:
            name = f"Plane Z={z:+.1f}"
            pl = OffsetPlaneBuilder(name, TOP, abs(z), flip=(z < 0)).build()
            self.planes[key] = await self.feat(name, pl)
        return self.planes[key]

    async def plane_x(self, x: float) -> str:
        """Native cPlane parallel to Right at local X=x (normal +X; sketch x=+Y, y=+Z!)."""
        key = f"X:{x:.2f}"
        if key not in self.planes:
            name = f"Plane X={x:+.1f}"
            pl = OffsetPlaneBuilder(name, RIGHT, abs(x), flip=(x < 0)).build()
            self.planes[key] = await self.feat(name, pl)
        return self.planes[key]

    async def sketch(
        self,
        name: str,
        ents: List[Dict[str, Any]],
        cons: List[Dict[str, Any]],
        *,
        plane_fid: Optional[str] = None,
        base_plane: str = TOP,
    ) -> str:
        q = (
            {"btType": "BTMIndividualQuery-138", "deterministicIds": [], "queryString": f'query = qCreatedBy(makeId("{plane_fid}"), EntityType.FACE);'}
            if plane_fid
            else {"btType": "BTMIndividualQuery-138", "deterministicIds": [base_plane]}
        )
        payload = {
            "btType": "BTFeatureDefinitionCall-1406",
            "feature": {
                "btType": "BTMSketch-151",
                "featureType": "newSketch",
                "name": name,
                "suppressed": False,
                "parameters": [{"btType": "BTMParameterQueryList-148", "queries": [q], "parameterId": "sketchPlane"}],
                "entities": ents,
                "constraints": cons,
            },
        }
        return await self.feat(name, payload)

    async def gear(self, name: str, z_plane: float, **kwargs) -> str:
        pfid = await self.plane_z(z_plane)
        payload = H.build_spur_gear_feature(name, TOP, **kwargs)
        payload["feature"]["parameters"][0]["queries"][0] = {
            "btType": "BTMIndividualQuery-138",
            "deterministicIds": [],
            "queryString": f'query = qCreatedBy(makeId("{pfid}"), EntityType.FACE);',
        }
        return await self.feat(name, payload)

    async def new_body(self) -> str:
        bd = await H.get_bodydetails_raw(self.c, self.e)
        ids = [b["id"] for b in bd["bodies"]]
        new = [i for i in ids if i not in self.known_bodies]
        if len(new) != 1:
            raise RuntimeError(f"Expected 1 new body, got {new} (all={ids})")
        self.known_bodies.update(ids)
        return new[0]


def _bbox(b: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    pts = [(v["point"]["x"] * 1000, v["point"]["y"] * 1000, v["point"]["z"] * 1000) for v in b.get("vertices", [])]
    for e in b.get("edges", []):
        g = e.get("geometry") or {}
        for k in ("startPoint", "endPoint", "midPoint"):
            if k in g:
                pts.append((g[k]["x"] * 1000, g[k]["y"] * 1000, g[k]["z"] * 1000))
    xs, ys, zs = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


async def clear_studio(c: OnshapeClient, elem_id: str) -> None:
    feats = await c.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{elem_id}/features")
    for f in reversed(feats.get("features", [])):
        await c.delete(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{elem_id}/features/featureid/{f['featureId']}")
    if feats.get("features"):
        print(f"Cleared {len(feats['features'])} existing features")


# ==============================================================================
# Build All 6 Print-Ready Parts in `XY Stage Motorization Mod`
# ==============================================================================

async def main(resume_from: str = "") -> None:
    tabs = H.load_mod_tabs()
    E = tabs["ps_mod_xy"]
    creds = OnshapeCredentials(access_key=os.environ["ONSHAPE_ACCESS_KEY"], secret_key=os.environ["ONSHAPE_SECRET_KEY"])

    async with OnshapeClient(creds) as c:
        B = ModBuilder(c, E)
        X = H.build_extrude
        sy_y = KY - C_DEF  # -19.5
        VISE_YS = (-51.0, -29.0, -11.5)

        def orig():
            p, co = H.make_origin_anchor_point("_orig")
            return [p], [co]

        if resume_from in ("vise", "gears"):
            feats_resp = await c.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{E}/features")
            for f in feats_resp.get("features", []):
                if f.get("featureType") == "cPlane":
                    nm = f.get("name", "")
                    if nm.startswith("Plane Z="):
                        B.planes[f"Z:{float(nm.split('=')[1]):.2f}"] = f["featureId"]
                    elif nm.startswith("Plane X="):
                        B.planes[f"X:{float(nm.split('=')[1]):.2f}"] = f["featureId"]
                if resume_from == "vise" and f.get("name") == "Servo Y Mount Plate Sketch":
                    ents, cons = orig()
                    add_rect_constrained(
                        ents, cons, "syp", 31.0, sy_y - 38.0, 60.0, sy_y + 16.0,
                        w_expr="29 mm", h_expr="54 mm",
                        x0_expr="31 mm", y1_expr="#xy_center_dist - 40.5 mm",
                    )
                    await H.update_sketch_in_place(c, E, f, new_entities=ents, new_constraints=cons)
            bd0 = await H.get_bodydetails_raw(c, E)
            B.known_bodies = {b["id"] for b in bd0["bodies"]}
            assert len(bd0["bodies"]) == 2, f"Expected exactly 2 bodies (BRK+VISE), got {[b['id'] for b in bd0['bodies']]}"
            BRK = VISE = ""
            for b in bd0["bodies"]:
                bb = _bbox(b)
                if bb[0] > 60.0:
                    VISE = b["id"]
                else:
                    BRK = b["id"]
            assert BRK and VISE
            print(f"Resumed ({resume_from}) cleanly: BRK={BRK}, VISE={VISE}, cached planes={len(B.planes)}")
        else:
            await clear_studio(c, E)

        if not resume_from:
            # ======================================================================
            # PART 1: XY Stage Main Carrier Bracket (Slate Blue)
            # ======================================================================
            ents, cons = orig()
            add_rect_constrained(
                ents, cons, "sp", 31.0, -60.5, 61.0, 7.0,
                w_expr="30 mm", h_expr="67.5 mm", x1_expr="#stage_width / 2", y1_expr="7 mm",
            )
            p_m24 = await B.plane_z(-24.0)
            s = await B.sketch("Carrier Spine Sketch", ents, cons, plane_fid=p_m24)
            await B.feat("Carrier Spine Extrude", X("Carrier Spine Extrude", s, 7.0, operation_type="NEW"))
            BRK = await B.new_body()

            # 1b. Twin Bay 1 & Bay 2 Underside Pocket Registration Lugs: Z=[-17.0, -7.0] (10 mm into 12 mm pockets)
            # Width = #stage_rib_pocket_width - 2*#print_clearance = 22.41 mm, outer right wall 5.3 mm from #stage_width/2!
            ents, cons = orig()
            add_rect_constrained(
                ents, cons, "lg1", 33.04, -52.95, 55.45, -26.95,
                w_expr="#stage_rib_pocket_width - 2 * #print_clearance",
                h_expr="26.5 mm - 2 * #print_clearance",
                x1_expr="#stage_width / 2 - 5.3 mm - #print_clearance",
                y1_expr="26.7 mm + #print_clearance",
            )
            add_rect_constrained(
                ents, cons, "lg2", 33.04, -21.45, 55.45, 7.55,
                w_expr="#stage_rib_pocket_width - 2 * #print_clearance",
                h_expr="29.5 mm - 2 * #print_clearance",
                x1_expr="#stage_width / 2 - 5.3 mm - #print_clearance",
                y1_expr="7.8 mm - #print_clearance",
            )
            p_m17 = await B.plane_z(-17.0)
            s = await B.sketch("Bay 1 & Bay 2 Registration Lugs Sketch", ents, cons, plane_fid=p_m17)
            await B.feat("Bay 1 & Bay 2 Registration Lugs Extrude",
                         X("Bay 1 & Bay 2 Registration Lugs Extrude", s, 10.0, operation_type="ADD", scope_body_ids=[BRK]))

            # 1c. Idler Y (20T) Thrust Boss at (45.5, 24.5 - #xy_knob_idler_dist): Z=[-25.8, -24.0] (0.2 mm clear of gear -26)
            iy_y = KY - DKI_DEF  # -1.5
            ents, cons = orig()
            add_circle_constrained(
                ents, cons, "iy_boss", KX, iy_y, 5.0,
                dia_expr="10 mm", cx_expr="45.5 mm", cy_expr="#xy_knob_idler_dist - 24.5 mm",
            )
            s = await B.sketch("Idler Y Boss Sketch", ents, cons, plane_fid=p_m24)
            await B.feat("Idler Y Boss Extrude",
                         X("Idler Y Boss Extrude", s, 1.8, operation_type="ADD", opposite_direction=True, scope_body_ids=[BRK]))

            # 1d. Idler Y M3 Bolt Through-Hole (Z=[-25.8, -17.0]) + Top Captive M3 Hex Nut Pocket (Z=[-20.0, -17.0])
            ents, cons = orig()
            add_circle_constrained(
                ents, cons, "iy_m3", KX, iy_y, 1.65,
                dia_expr="#m3_hole_dia", cx_expr="45.5 mm", cy_expr="#xy_knob_idler_dist - 24.5 mm",
            )
            p_m258 = await B.plane_z(-25.8)
            s = await B.sketch("Idler Y M3 Bolt Hole Sketch", ents, cons, plane_fid=p_m258)
            await B.feat("Idler Y M3 Bolt Hole Cut",
                         X("Idler Y M3 Bolt Hole Cut", s, 10.0, operation_type="REMOVE", scope_body_ids=[BRK]))

            ents, cons = orig()
            add_hex_nut_constrained(
                ents, cons, "iyn", KX, iy_y, 5.7,
                af_expr="#m3_nut_af", cx_expr="45.5 mm", cy_expr="#xy_knob_idler_dist - 24.5 mm",
            )
            s = await B.sketch("Idler Y Captive M3 Nut Pocket Sketch", ents, cons, plane_fid=p_m17)
            await B.feat("Idler Y Captive M3 Nut Pocket Cut",
                         X("Idler Y Captive M3 Nut Pocket Cut", s, 3.0, operation_type="REMOVE", opposite_direction=True, scope_body_ids=[BRK]))

            # 1e. Servo Y Structural Columns connecting Spine (-24.0) straight DOWN to Plate (-38.4) FIRST so Plate merges cleanly!
            sy_y = KY - C_DEF  # -19.5
            ents, cons = orig()
            # Beam 1: full-width cross web Y=[sy_y - 25.5, sy_y - 16.5] (between horn slot -14.5 and bottom M2.5 heads -26.5)
            add_rect_constrained(
                ents, cons, "syc1", 31.0, sy_y - 25.5, 60.0, sy_y - 16.5,
                w_expr="29 mm", h_expr="9 mm",
                x0_expr="31 mm", y1_expr="#xy_center_dist - 8 mm",  # -(sy_y - 16.5) = C - 8 = 36 mm
            )
            # Beam 2: center spine between left/right bottom M2.5 screws (X=[39, 52], Y=[sy_y - 37.5, sy_y - 25.5])
            add_rect_constrained(
                ents, cons, "syc2", 39.0, sy_y - 37.5, 52.0, sy_y - 25.5,
                w_expr="13 mm", h_expr="12 mm",
                x0_expr="39 mm", y1_expr="#xy_center_dist + 1 mm",  # -(sy_y - 25.5) = C + 1 = 45 mm
            )
            p_m384 = await B.plane_z(-38.4)
            s = await B.sketch("Servo Y Support Truss Sketch", ents, cons, plane_fid=p_m384)
            await B.feat("Servo Y Support Truss Extrude",
                         X("Servo Y Support Truss Extrude", s, 14.4, operation_type="ADD", scope_body_ids=[BRK]))

            # 1f. Servo Y Horizontal Mount Plate: Z=[-41.9, -38.4] (3.5 mm thick, 0.4 mm clear below horn -38.0)
            # Y=[sy_y - 38.0, sy_y + 16.0] (54 mm long -> +1.5 mm closed rim past Ø23±3 horn slot & +3.6 mm past top M2.5 slots!)
            ents, cons = orig()
            add_rect_constrained(
                ents, cons, "syp", 31.0, sy_y - 38.0, 60.0, sy_y + 16.0,
                w_expr="29 mm", h_expr="54 mm",
                x0_expr="31 mm", y1_expr="#xy_center_dist - 40.5 mm",  # -(sy_y + 16) = C - 40.5 = 3.5 mm!
            )
            p_m419 = await B.plane_z(-41.9)
            s = await B.sketch("Servo Y Mount Plate Sketch", ents, cons, plane_fid=p_m419)
            await B.feat("Servo Y Mount Plate Extrude",
                         X("Servo Y Mount Plate Extrude", s, 3.5, operation_type="ADD", scope_body_ids=[BRK]))

            # 1g. Servo Y Cutouts: Ø23 mm Horn Stadium Slot (+-3 mm along Y) + 4x M2.5 Backlash Slots (2.8 x 6 mm along Y)
            ents, cons = orig()
            add_stadium_slot_constrained(
                ents, cons, "syh", KX, sy_y, 11.5, 3.0, axis="Y",
                r_expr="11.5 mm", len_expr="6 mm",
                c1_x_expr="45.5 mm", c1_y_expr="#xy_center_dist - 21.5 mm",  # -(sy_y - 3) = C - 21.5 = 22.5 mm
            )
            for tag, bx, bx_e, by, by_e in [
                ("m1", KX - 11.0, "34.5 mm", sy_y + 8.0, "#xy_center_dist - 29.5 mm"),   # -(sy_y+8-3) = C - 29.5 = 14.5
                ("m2", KX + 11.0, "56.5 mm", sy_y + 8.0, "#xy_center_dist - 29.5 mm"),
                ("m3", KX - 11.0, "34.5 mm", sy_y - 32.0, "#xy_center_dist + 10.5 mm"),  # -(sy_y-32-3) = C + 10.5 = 54.5
                ("m4", KX + 11.0, "56.5 mm", sy_y - 32.0, "#xy_center_dist + 10.5 mm"),
            ]:
                add_stadium_slot_constrained(
                    ents, cons, f"sy_{tag}", bx, by, 1.4, 3.0, axis="Y",
                    r_expr="1.4 mm", len_expr="6 mm", c1_x_expr=bx_e, c1_y_expr=by_e,
                )
            s = await B.sketch("Servo Y Horn & M2.5 Backlash Slots Sketch", ents, cons, plane_fid=p_m419)
            await B.feat("Servo Y Slots Cut",
                         X("Servo Y Slots Cut", s, 5.0, operation_type="REMOVE", scope_body_ids=[BRK]))

            # 1h. Outboard Cantilever Arm (Z=[-31.0, -24.0], below Vise Bar -24 & forward of Upper Y Gear Y=7.5!)
            ents, cons = orig()
            add_rect_constrained(
                ents, cons, "arm", 50.0, -8.0, 75.0, 5.0,
                w_expr="25 mm", h_expr="13 mm", x0_expr="50 mm", y1_expr="5 mm",
            )
            p_m31 = await B.plane_z(-31.0)
            s = await B.sketch("Outboard X-Arm Sketch", ents, cons, plane_fid=p_m31)
            await B.feat("Outboard X-Arm Extrude",
                         X("Outboard X-Arm Extrude", s, 7.0, operation_type="ADD", scope_body_ids=[BRK]))

            # 1i. Outboard Vertical Structural Pylon: X=[67, 75], Y=[-2, +8], Z=[-72.6, -24.0]
            ents, cons = orig()
            add_rect_constrained(
                ents, cons, "pyl", 67.0, -2.0, 75.0, 8.0,
                w_expr="8 mm", h_expr="10 mm", x0_expr="67 mm", y1_expr="8 mm",
            )
            p_m726 = await B.plane_z(-72.6)
            s = await B.sketch("Outboard Vertical Pylon Sketch", ents, cons, plane_fid=p_m726)
            await B.feat("Outboard Vertical Pylon Extrude",
                         X("Outboard Vertical Pylon Extrude", s, 48.6, operation_type="ADD", scope_body_ids=[BRK]))

            # 1j. Servo X Horizontal Front-Mount Plate: Z=[-72.6, -69.1] (3.5 mm thick, carrying Idler X + Servo X!)
            sx_x = KX + C_DEF  # 89.5
            ents, cons = orig()
            # Main Servo X + Idler X plate: X=[66.5, 45.5 + #xy_center_dist + 36.0], Y=[10.0, 39.0]
            add_rect_constrained(
                ents, cons, "sxp", 66.5, 10.0, sx_x + 36.0, 39.0,
                w_expr="#xy_center_dist + 15 mm", h_expr="29 mm", x0_expr="66.5 mm", y0_expr="10 mm",
            )
            # Neck connecting pylon Y=[-2, +8] into plate Y=[10, 39]
            add_rect_constrained(
                ents, cons, "sxn", 67.0, -2.0, 75.0, 10.0,
                w_expr="8 mm", h_expr="12 mm", x0_expr="67 mm", y1_expr="10 mm",
            )
            s = await B.sketch("Servo X Mount Plate Sketch", ents, cons, plane_fid=p_m726)
            await B.feat("Servo X Mount Plate Extrude",
                         X("Servo X Mount Plate Extrude", s, 3.5, operation_type="ADD", scope_body_ids=[BRK]))

            # 1k. Servo X Front Stiffening Gusset Rib: Y=[6.0, 10.0], X=[67.0, 45.5 + #xy_center_dist + 18.0], Z=[-72.6, -62.5]
            # (Clear of Servo X Y=10.25 AND +11 mm below JST ports Z=[-51.5,-42.3]!)
            ents, cons = orig()
            add_rect_constrained(
                ents, cons, "sxg", 67.0, 6.0, sx_x + 18.0, 10.0,
                w_expr="#xy_center_dist - 3.5 mm", h_expr="4 mm", x0_expr="67 mm", y0_expr="6 mm",
            )
            s = await B.sketch("Servo X Stiffening Rib Sketch", ents, cons, plane_fid=p_m726)
            await B.feat("Servo X Stiffening Rib Extrude",
                         X("Servo X Stiffening Rib Extrude", s, 10.1, operation_type="ADD", scope_body_ids=[BRK]))

            # 1l. Idler X (20T) Lower Thrust Boss (Z=[-76.8, -72.6]) + Upper Captive Nut Boss (Z=[-69.1, -66.1]) + M3 Hole + Hex Pocket
            ix_x = KX + DKI_DEF  # 71.5
            ents, cons = orig()
            add_circle_constrained(
                ents, cons, "ix_lo", ix_x, KY, 4.5,
                dia_expr="9 mm", cx_expr="45.5 mm + #xy_knob_idler_dist", cy_expr="24.5 mm",
            )
            s = await B.sketch("Idler X Lower Boss Sketch", ents, cons, plane_fid=p_m726)
            await B.feat("Idler X Lower Boss Extrude",
                         X("Idler X Lower Boss Extrude", s, 4.2, operation_type="ADD", opposite_direction=True, scope_body_ids=[BRK]))

            p_m691 = await B.plane_z(-69.1)
            ents, cons = orig()
            add_circle_constrained(
                ents, cons, "ix_hi", ix_x, KY, 5.25,
                dia_expr="10.5 mm", cx_expr="45.5 mm + #xy_knob_idler_dist", cy_expr="24.5 mm",
            )
            s = await B.sketch("Idler X Upper Nut Boss Sketch", ents, cons, plane_fid=p_m691)
            await B.feat("Idler X Upper Nut Boss Extrude",
                         X("Idler X Upper Nut Boss Extrude", s, 3.0, operation_type="ADD", scope_body_ids=[BRK]))

            p_m768 = await B.plane_z(-76.8)
            ents, cons = orig()
            add_circle_constrained(
                ents, cons, "ix_m3", ix_x, KY, 1.65,
                dia_expr="#m3_hole_dia", cx_expr="45.5 mm + #xy_knob_idler_dist", cy_expr="24.5 mm",
            )
            s = await B.sketch("Idler X M3 Bolt Hole Sketch", ents, cons, plane_fid=p_m768)
            await B.feat("Idler X M3 Bolt Hole Cut",
                         X("Idler X M3 Bolt Hole Cut", s, 12.0, operation_type="REMOVE", scope_body_ids=[BRK]))

            p_m661 = await B.plane_z(-66.1)
            ents, cons = orig()
            add_hex_nut_constrained(
                ents, cons, "ixn", ix_x, KY, 5.7,
                af_expr="#m3_nut_af", cx_expr="45.5 mm + #xy_knob_idler_dist", cy_expr="24.5 mm",
            )
            s = await B.sketch("Idler X Captive M3 Nut Pocket Sketch", ents, cons, plane_fid=p_m661)
            await B.feat("Idler X Captive M3 Nut Pocket Cut",
                         X("Idler X Captive M3 Nut Pocket Cut", s, 3.0, operation_type="REMOVE", opposite_direction=True, scope_body_ids=[BRK]))

            # 1m. Servo X Cutouts: Ø23 mm Horn Stadium Slot (+-3 mm along X) + 4x M2.5 Backlash Slots (2.8 x 6 mm along X)
            ents, cons = orig()
            add_stadium_slot_constrained(
                ents, cons, "sxh", sx_x, KY, 11.5, 3.0, axis="X",
                r_expr="11.5 mm", len_expr="6 mm",
                c1_x_expr="42.5 mm + #xy_center_dist", c1_y_expr="24.5 mm",
            )
            for tag, bx, bx_e, by, by_e in [
                ("m1", sx_x - 8.0, "34.5 mm + #xy_center_dist", KY - 11.0, "13.5 mm"),
                ("m2", sx_x - 8.0, "34.5 mm + #xy_center_dist", KY + 11.0, "35.5 mm"),
                ("m3", sx_x + 32.0, "74.5 mm + #xy_center_dist", KY - 11.0, "13.5 mm"),
                ("m4", sx_x + 32.0, "74.5 mm + #xy_center_dist", KY + 11.0, "35.5 mm"),
            ]:
                add_stadium_slot_constrained(
                    ents, cons, f"sx_{tag}", bx, by, 1.4, 3.0, axis="X",
                    r_expr="1.4 mm", len_expr="6 mm", c1_x_expr=bx_e, c1_y_expr=by_e,
                )
            s = await B.sketch("Servo X Horn & M2.5 Backlash Slots Sketch", ents, cons, plane_fid=p_m726)
            await B.feat("Servo X Slots Cut",
                         X("Servo X Slots Cut", s, 5.0, operation_type="REMOVE", scope_body_ids=[BRK]))

            # 1n. 3x Horizontal M3 Vise Clamp Bolt Holes (X=[50, 61], Y=-51,-29,-11.5, Z=-20.5) + Drop-In Captive M3 Nut Slots!
            # All 3 sit at X=[54, 57] cleanly clear of syc1, syc2 (X<=52), Outboard X-Arm (Y>=-8), and Idler Y boss!
            # On Plane X=+61 (parallel to Right): sketch x = +Y, sketch y = +Z!
            VISE_YS = (-51.0, -29.0, -11.5)
            p_x61 = await B.plane_x(61.0)
            ents, cons = orig()
            for idx, vy in enumerate(VISE_YS, 1):
                add_circle_constrained(
                    ents, cons, f"vb{idx}", vy, -20.5, 1.65,
                    dia_expr="#m3_hole_dia", cx_expr=f"{abs(vy):.1f} mm", cy_expr="20.5 mm",
                )
            s = await B.sketch("Carrier Vise M3 Bolt Holes Sketch", ents, cons, plane_fid=p_x61)
            await B.feat("Carrier Vise M3 Bolt Holes Cut",
                         X("Carrier Vise M3 Bolt Holes Cut", s, 11.0, operation_type="REMOVE", opposite_direction=True, scope_body_ids=[BRK]))

            # Vertical drop-in captive M3 hex nut slots from bottom of spine (Z=-24..-17.5) at X=[54, 57], width=#m3_nut_af!
            ents, cons = orig()
            for idx, vy in enumerate(VISE_YS, 1):
                add_rect_constrained(
                    ents, cons, f"vn{idx}", 54.0, vy - 2.85, 57.0, vy + 2.85,
                    w_expr="3 mm", h_expr="#m3_nut_af",
                    x0_expr="54 mm", y1_expr=f"{abs(vy):.1f} mm - #m3_nut_af / 2",
                )
            s = await B.sketch("Carrier Captive M3 Vise Nut Slots Sketch", ents, cons, plane_fid=p_m24)
            await B.feat("Carrier Captive M3 Vise Nut Slots Cut",
                         X("Carrier Captive M3 Vise Nut Slots Cut", s, 6.5, operation_type="REMOVE", scope_body_ids=[BRK]))

            # ======================================================================
            # PART 2: XY Stage Outer Vise Clamp Bar (Slate Blue)
            # X=[61, 66], Y=[-56, +8], Z=[-24, -2] (0 overhang above Z=-2, +33 mm clear of X-rack!)
            # ======================================================================
            ents, cons = orig()
            add_rect_constrained(
                ents, cons, "vb", 61.0, -56.0, 66.0, 8.0,
                w_expr="5 mm", h_expr="64 mm", x0_expr="#stage_width / 2", y1_expr="8 mm",
            )
            s = await B.sketch("Outer Vise Clamp Bar Sketch", ents, cons, plane_fid=p_m24)
            await B.feat("Outer Vise Clamp Bar Extrude", X("Outer Vise Clamp Bar Extrude", s, 22.0, operation_type="NEW"))
            VISE = await B.new_body()

        if resume_from != "gears":
            # 3x M3 through-bolt holes + Ø6x2 mm socket counterbores at Y=-51, -29, -11.5, Z=-20.5
            p_x66 = await B.plane_x(66.0)
            ents, cons = orig()
            for idx, vy in enumerate(VISE_YS, 1):
                add_circle_constrained(
                    ents, cons, f"vh{idx}", vy, -20.5, 1.65,
                    dia_expr="#m3_hole_dia", cx_expr=f"{abs(vy):.1f} mm", cy_expr="20.5 mm",
                )
            s = await B.sketch("Vise Bar M3 Bolt Holes Sketch", ents, cons, plane_fid=p_x66)
            await B.feat("Vise Bar M3 Bolt Holes Cut",
                         X("Vise Bar M3 Bolt Holes Cut", s, 6.0, operation_type="REMOVE", opposite_direction=True, scope_body_ids=[VISE]))

            ents, cons = orig()
            for idx, vy in enumerate(VISE_YS, 1):
                add_circle_constrained(
                    ents, cons, f"vcb{idx}", vy, -20.5, 3.0,
                    dia_expr="6 mm", cx_expr=f"{abs(vy):.1f} mm", cy_expr="20.5 mm",
                )
            s = await B.sketch("Vise Bar M3 Counterbores Sketch", ents, cons, plane_fid=p_x66)
            await B.feat("Vise Bar M3 Counterbores Cut",
                         X("Vise Bar M3 Counterbores Cut", s, 2.0, operation_type="REMOVE", opposite_direction=True, scope_body_ids=[VISE]))

        # ======================================================================
        # PART 3: Upper Y-Knob Split-Collar Clamp Gear (Amber-Orange)
        # Unbroken 360° Gear Z=[-34, -26] (rot=90 deg -> crest at -90 deg!) + 7 mm Split Collar BELOW Z=[-41, -34]
        # ======================================================================
        await B.gear(
            "Upper Y-Knob Involute Gear", -34.0,
            module="#xy_gear_module", num_teeth="#xy_knob_teeth",
            face_width="#gear_face_width", pressure_angle="#gear_pressure_angle", backlash="#gear_backlash",
            bore_dia="10 mm", center_x="45.5 mm", center_y="24.5 mm", rotation_angle="90 deg",
            operation_type="NEW",
        )
        UGEAR = await B.new_body()

        # 7 mm Split Pinch-Collar Cylinder (Ø29.5) + Tangential M3 Pinch Ear on +Y: Z=[-41.0, -34.0]
        p_m41 = await B.plane_z(-41.0)
        ents, cons = orig()
        add_circle_constrained(ents, cons, "uyc", KX, KY, 14.75, dia_expr="29.5 mm", cx_expr="45.5 mm", cy_expr="24.5 mm")
        s = await B.sketch("Upper Y-Knob Split Collar Ring Sketch", ents, cons, plane_fid=p_m41)
        await B.feat("Upper Y-Knob Split Collar Ring Extrude",
                     X("Upper Y-Knob Split Collar Ring Extrude", s, 7.0, operation_type="ADD", scope_body_ids=[UGEAR]))

        ents, cons = orig()
        add_rect_constrained(
            ents, cons, "uye", KX - 6.0, KY + 12.0, KX + 6.0, KY + 20.0,
            w_expr="12 mm", h_expr="8 mm", x0_expr="39.5 mm", y0_expr="36.5 mm",
        )
        s = await B.sketch("Upper Y-Knob M3 Pinch Ear Sketch", ents, cons, plane_fid=p_m41)
        await B.feat("Upper Y-Knob M3 Pinch Ear Extrude",
                     X("Upper Y-Knob M3 Pinch Ear Extrude", s, 7.0, operation_type="ADD", scope_body_ids=[UGEAR]))

        # Full-depth 3.5° tapered conical bore matching Upper Y-Knob (Z=-26 down to -41, + #print_clearance!)
        p_m26 = await B.plane_z(-26.0)
        ents, cons = orig()
        add_circle_constrained(
            ents, cons, "uyb", KX, KY, 12.375,
            dia_expr="#xy_knob_upper_dia + #print_clearance", cx_expr="45.5 mm", cy_expr="24.5 mm",
        )
        s = await B.sketch("Upper Y-Knob Tapered Bore Sketch", ents, cons, plane_fid=p_m26)
        await B.feat("Upper Y-Knob 3.5deg Tapered Bore Cut",
                     X("Upper Y-Knob 3.5deg Tapered Bore Cut", s, 15.0, operation_type="REMOVE",
                       opposite_direction=True, draft_angle_deg=3.5, draft_inward=True, scope_body_ids=[UGEAR]))

        # 2.0 mm axial pinch relief slot cutting ONLY the 7 mm collar Z=[-41, -34] (keeps 360° gear pitch circle unbroken!)
        ents, cons = orig()
        add_rect_constrained(
            ents, cons, "uys", KX - 1.0, KY + 10.0, KX + 1.0, KY + 21.0,
            w_expr="2 mm", h_expr="11 mm", x0_expr="44.5 mm", y0_expr="34.5 mm",
        )
        s = await B.sketch("Upper Y-Knob Pinch Relief Slot Sketch", ents, cons, plane_fid=p_m41)
        await B.feat("Upper Y-Knob Pinch Relief Slot Cut",
                     X("Upper Y-Knob Pinch Relief Slot Cut", s, 7.0, operation_type="REMOVE", scope_body_ids=[UGEAR]))

        # Tangential M3 pinch bolt hole + captive M3 hex nut pocket on Upper Y ear (Y=40.5, Z=-37.5, X=[39.5, 51.5])
        p_x515 = await B.plane_x(51.5)
        ents, cons = orig()
        add_circle_constrained(ents, cons, "uy_m3", 40.5, -37.5, 1.65, dia_expr="#m3_hole_dia", cx_expr="40.5 mm", cy_expr="37.5 mm")
        s = await B.sketch("Upper Y-Knob M3 Pinch Bolt Sketch", ents, cons, plane_fid=p_x515)
        await B.feat("Upper Y-Knob M3 Pinch Bolt Cut",
                     X("Upper Y-Knob M3 Pinch Bolt Cut", s, 13.0, operation_type="REMOVE", opposite_direction=True, scope_body_ids=[UGEAR]))

        p_x395 = await B.plane_x(39.5)
        ents, cons = orig()
        add_hex_nut_constrained(ents, cons, "uyn", 40.5, -37.5, 5.7, af_expr="#m3_nut_af", cx_expr="40.5 mm", cy_expr="37.5 mm")
        s = await B.sketch("Upper Y-Knob Captive M3 Nut Pocket Sketch", ents, cons, plane_fid=p_x395)
        await B.feat("Upper Y-Knob Captive M3 Nut Pocket Cut",
                     X("Upper Y-Knob Captive M3 Nut Pocket Cut", s, 2.6, operation_type="REMOVE", scope_body_ids=[UGEAR]))

        # ======================================================================
        # PART 4: Lower X-Knob Split-Collar Clamp Gear (Amber-Orange)
        # Unbroken 360° Gear Z=[-85, -77] (rot=0 deg -> crest at +X!) + 7 mm Split Collar ABOVE Z=[-77, -70]
        # ======================================================================
        await B.gear(
            "Lower X-Knob Involute Gear", -85.0,
            module="#xy_gear_module", num_teeth="#xy_knob_teeth",
            face_width="#gear_face_width", pressure_angle="#gear_pressure_angle", backlash="#gear_backlash",
            bore_dia="8 mm", center_x="45.5 mm", center_y="24.5 mm", rotation_angle="0 deg",
            operation_type="NEW",
        )
        LGEAR = await B.new_body()

        # 7 mm Split Pinch-Collar Cylinder (Ø21.5) + Tangential M3 Pinch Ear on +Y: Z=[-77.0, -70.0]
        p_m77 = await B.plane_z(-77.0)
        ents, cons = orig()
        add_circle_constrained(ents, cons, "lxc", KX, KY, 10.75, dia_expr="21.5 mm", cx_expr="45.5 mm", cy_expr="24.5 mm")
        s = await B.sketch("Lower X-Knob Split Collar Ring Sketch", ents, cons, plane_fid=p_m77)
        await B.feat("Lower X-Knob Split Collar Ring Extrude",
                     X("Lower X-Knob Split Collar Ring Extrude", s, 7.0, operation_type="ADD", scope_body_ids=[LGEAR]))

        ents, cons = orig()
        add_rect_constrained(
            ents, cons, "lxe", KX - 5.5, KY + 8.0, KX + 5.5, KY + 16.0,
            w_expr="11 mm", h_expr="8 mm", x0_expr="40 mm", y0_expr="32.5 mm",
        )
        s = await B.sketch("Lower X-Knob M3 Pinch Ear Sketch", ents, cons, plane_fid=p_m77)
        await B.feat("Lower X-Knob M3 Pinch Ear Extrude",
                     X("Lower X-Knob M3 Pinch Ear Extrude", s, 7.0, operation_type="ADD", scope_body_ids=[LGEAR]))

        # Full-depth 2.9° tapered conical bore matching Lower X-Knob (Z=-70 down to -85, + #print_clearance!)
        p_m70 = await B.plane_z(-70.0)
        r_lx70 = (16.5 - 2.0 * 9.0 * math.tan(math.radians(2.9)) + 0.25) / 2.0
        ents, cons = orig()
        add_circle_constrained(
            ents, cons, "lxb", KX, KY, r_lx70,
            dia_expr="#xy_knob_lower_dia - 2 * 9 mm * tan(2.9 deg) + #print_clearance",
            cx_expr="45.5 mm", cy_expr="24.5 mm",
        )
        s = await B.sketch("Lower X-Knob Tapered Bore Sketch", ents, cons, plane_fid=p_m70)
        await B.feat("Lower X-Knob 2.9deg Tapered Bore Cut",
                     X("Lower X-Knob 2.9deg Tapered Bore Cut", s, 15.0, operation_type="REMOVE",
                       opposite_direction=True, draft_angle_deg=2.9, draft_inward=True, scope_body_ids=[LGEAR]))

        # 1.8 mm axial pinch relief slot cutting ONLY the 7 mm collar Z=[-77, -70] (keeps 360° gear unbroken!)
        ents, cons = orig()
        add_rect_constrained(
            ents, cons, "lxs", KX - 0.9, KY + 6.5, KX + 0.9, KY + 17.0,
            w_expr="1.8 mm", h_expr="10.5 mm", x0_expr="44.6 mm", y0_expr="31 mm",
        )
        s = await B.sketch("Lower X-Knob Pinch Relief Slot Sketch", ents, cons, plane_fid=p_m77)
        await B.feat("Lower X-Knob Pinch Relief Slot Cut",
                     X("Lower X-Knob Pinch Relief Slot Cut", s, 7.0, operation_type="REMOVE", scope_body_ids=[LGEAR]))

        # Tangential M3 pinch bolt hole + captive M3 hex nut pocket on Lower X ear (Y=36.5, Z=-73.5, X=[40.0, 51.0])
        p_x51 = await B.plane_x(51.0)
        ents, cons = orig()
        add_circle_constrained(ents, cons, "lx_m3", 36.5, -73.5, 1.65, dia_expr="#m3_hole_dia", cx_expr="36.5 mm", cy_expr="73.5 mm")
        s = await B.sketch("Lower X-Knob M3 Pinch Bolt Sketch", ents, cons, plane_fid=p_x51)
        await B.feat("Lower X-Knob M3 Pinch Bolt Cut",
                     X("Lower X-Knob M3 Pinch Bolt Cut", s, 12.0, operation_type="REMOVE", opposite_direction=True, scope_body_ids=[LGEAR]))

        p_x40 = await B.plane_x(40.0)
        ents, cons = orig()
        add_hex_nut_constrained(ents, cons, "lxn", 36.5, -73.5, 5.7, af_expr="#m3_nut_af", cx_expr="36.5 mm", cy_expr="73.5 mm")
        s = await B.sketch("Lower X-Knob Captive M3 Nut Pocket Sketch", ents, cons, plane_fid=p_x40)
        await B.feat("Lower X-Knob Captive M3 Nut Pocket Cut",
                     X("Lower X-Knob Captive M3 Nut Pocket Cut", s, 2.6, operation_type="REMOVE", scope_body_ids=[LGEAR]))

        # ======================================================================
        # PART 5: XY Motor Pinion Gear (Teal-Cyan) -- 1 clean part, instanced TWICE in Assembly!
        # Built at Pinion Y pose: (45.5, 24.5 - #xy_center_dist), flange Z=[-38, -34], gear Z=[-34, -26]
        # ======================================================================
        p_m38 = await B.plane_z(-38.0)
        ents, cons = orig()
        add_circle_constrained(
            ents, cons, "pf", KX, sy_y, 11.0,
            dia_expr="22 mm", cx_expr="45.5 mm", cy_expr="#xy_center_dist - 24.5 mm",
        )
        s = await B.sketch("XY Pinion Horn Flange Sketch", ents, cons, plane_fid=p_m38)
        await B.feat("XY Pinion Horn Flange Extrude", X("XY Pinion Horn Flange Extrude", s, 4.0, operation_type="NEW"))
        PINION = await B.new_body()

        await B.gear(
            "XY Motor Pinion Involute Gear", -34.0,
            module="#xy_gear_module", num_teeth="#xy_motor_teeth",
            face_width="#gear_face_width", pressure_angle="#gear_pressure_angle", backlash="#gear_backlash",
            bore_dia="6 mm", center_x="45.5 mm", center_y="24.5 mm - #xy_center_dist",
            rotation_angle="90 deg", operation_type="ADD", merge_scope_body_ids=[PINION],
        )

        # Center Ø8.5 mm boss bore (through entire flange + gear so M2.6 horn screw is accessible!)
        ents, cons = orig()
        add_circle_constrained(
            ents, cons, "pb", KX, sy_y, 4.25,
            dia_expr="8.5 mm", cx_expr="45.5 mm", cy_expr="#xy_center_dist - 24.5 mm",
        )
        s = await B.sketch("XY Pinion Center Boss Bore Sketch", ents, cons, plane_fid=p_m38)
        await B.feat("XY Pinion Center Boss Bore Cut",
                     X("XY Pinion Center Boss Bore Cut", s, 14.0, operation_type="REMOVE", scope_body_ids=[PINION]))

        # 4x M2 horn bolt holes (Ø2.3 mm on Ø16.0 mm PCD: at 0°, 90°, 180°, 270° -> pure axis-aligned!)
        # Cut through the 4.0 mm flange Z=[-38, -34] (leaving gear teeth 100% clean!)
        ents, cons = orig()
        for tag, hx, hx_e, hy, hy_e in [
            ("h1", KX + 8.0, "53.5 mm", sy_y, "#xy_center_dist - 24.5 mm"),
            ("h2", KX - 8.0, "37.5 mm", sy_y, "#xy_center_dist - 24.5 mm"),
            ("h3", KX, "45.5 mm", sy_y + 8.0, "#xy_center_dist - 32.5 mm"),
            ("h4", KX, "45.5 mm", sy_y - 8.0, "#xy_center_dist - 16.5 mm"),
        ]:
            add_circle_constrained(ents, cons, f"p{tag}", hx, hy, 1.15, dia_expr="2.3 mm", cx_expr=hx_e, cy_expr=hy_e)
        s = await B.sketch("XY Pinion 4x M2 Horn Holes Sketch", ents, cons, plane_fid=p_m38)
        await B.feat("XY Pinion 4x M2 Horn Holes Cut",
                     X("XY Pinion 4x M2 Horn Holes Cut", s, 4.0, operation_type="REMOVE", scope_body_ids=[PINION]))

        # ======================================================================
        # PART 6: XY Idler Gear (20T, Mint-Green) -- 1 clean part, instanced TWICE in Assembly!
        # Built at Idler Y pose: (45.5, 24.5 - #xy_knob_idler_dist), Z=[-34, -26], rot=90+180/#xy_idler_teeth
        # ======================================================================
        await B.gear(
            "XY Idler Involute Gear (20T)", -34.0,
            module="#xy_gear_module", num_teeth="#xy_idler_teeth",
            face_width="#gear_face_width", pressure_angle="#gear_pressure_angle", backlash="#gear_backlash",
            bore_dia="#m3_hole_dia + #print_clearance",
            center_x="45.5 mm", center_y="24.5 mm - #xy_knob_idler_dist",
            rotation_angle="90 deg + 180 deg / #xy_idler_teeth",
            operation_type="NEW",
        )
        IDLER = await B.new_body()

        # ======================================================================
        # STYLE ALL 6 PARTS + AUDIT + EXPORT ASSEMBLY METADATA
        # ======================================================================
        parts_info = [
            (BRK, "XY Stage Main Carrier Bracket", COLOR_SLATE_BLUE),
            (VISE, "XY Stage Outer Vise Clamp Bar", COLOR_SLATE_BLUE),
            (UGEAR, "Upper Y-Knob Split-Collar Clamp Gear", COLOR_AMBER_ORANGE),
            (LGEAR, "Lower X-Knob Split-Collar Clamp Gear", COLOR_AMBER_ORANGE),
            (PINION, "XY Motor Pinion Gear", COLOR_TEAL_CYAN),
            (IDLER, "XY Idler Gear (20T)", COLOR_MINT_GREEN),
        ]
        for pid, pname, rgb in parts_info:
            await H.style_part(c, E, pid, pname, rgb)
            print(f"styled {pid:6s} {pname}")

        # Full Studio Audit (1 GET /features + 1 GET /bodydetails)
        feats_resp = await c.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{E}/features")
        states_raw = feats_resp.get("featureStates", [])
        state_items = list(states_raw.items()) if isinstance(states_raw, dict) else [(s.get("key", ""), s.get("value", {})) for s in states_raw]
        bad = [(k, v) for k, v in state_items if (v or {}).get("featureStatus") not in ("OK", "INFO")]
        print(f"\n=== AUDIT: total_features={len(feats_resp.get('features', []))}, non-OK={len(bad)} ===")
        if bad:
            raise RuntimeError(f"Non-OK features: {bad}")

        sk_n = tot_c = tot_d = tot_v = tot_fix = 0
        dim_types = {"DISTANCE", "DIAMETER", "RADIUS", "ANGLE", "LENGTH"}
        for f in feats_resp.get("features", []):
            if f.get("featureType") != "newSketch":
                continue
            sk_n += 1
            cs = f.get("constraints", [])
            dims = [x for x in cs if x.get("constraintType") in dim_types]
            vdims = [x for x in dims if any("#" in str(p.get("expression", "")) for p in x.get("parameters", []))]
            fixes = [x for x in cs if x.get("constraintType") == "FIX"]
            tot_c += len(cs); tot_d += len(dims); tot_v += len(vdims); tot_fix += len(fixes)
            print(f"  {sk_n:2d}. {f['name']:46s} | cons={len(cs):3d} dims={len(dims):2d} vars={len(vdims):2d} fix={len(fixes)}")

        bd = await H.get_bodydetails_raw(c, E)
        bboxes = {}
        for b in bd["bodies"]:
            bb = _bbox(b)
            bboxes[b["id"]] = [round(v, 3) for v in bb]
            print(f"  body {b['id']:6s} X=[{bb[0]:7.2f},{bb[1]:7.2f}] Y=[{bb[2]:7.2f},{bb[3]:7.2f}] Z=[{bb[4]:7.2f},{bb[5]:7.2f}]")

        assert len(bd["bodies"]) == 6, f"Expected 6 bodies, got {len(bd['bodies'])}"
        assert tot_fix == 0, f"Expected 0 FIX constraints, got {tot_fix}"

        # Compute exact 4x4 row-major Assembly transforms (meters for translation!) for World Frame (Z_w = Z_s + 150 mm)
        def m4(R: List[List[float]], t_mm: Tuple[float, float, float]) -> List[float]:
            tx, ty, tz = t_mm[0] / 1000.0, t_mm[1] / 1000.0, t_mm[2] / 1000.0
            return [
                R[0][0], R[0][1], R[0][2], tx,
                R[1][0], R[1][1], R[1][2], ty,
                R[2][0], R[2][1], R[2][2], tz,
                0.0, 0.0, 0.0, 1.0,
            ]

        I3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        # Pinion X: R_px = Rz(+90) @ Rx(180) = [[0,1,0],[1,0,0],[0,0,-1]]; maps (45.5, 24.5-C, -38) -> (45.5+C, 24.5, 77.0)
        R_px = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
        t_px = (21.0 + 2.0 * C_DEF, -21.0, 39.0)
        # Idler X: R_ix = Rz(-90) = [[0,1,0],[-1,0,0],[0,0,1]]; maps (45.5, 24.5-d_ki, -34) -> (45.5+d_ki, 24.5, 65.0)
        R_ix = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        t_ix = (21.0 + 2.0 * DKI_DEF, 70.0, 99.0)
        # Servo Y (XL430): horn UP (+Z), +Y_local -> +Y (toward knob), origin at (45.5, 24.5-C, 112.0 - 20.9 = 91.1)
        R_sy = I3
        t_sy = (KX, KY - C_DEF, 150.0 - 38.0 - 20.9)
        # Servo X (XL430): horn DOWN (-Z), +Y_local -> -X (toward knob), +X_local -> -Y; origin at (45.5+C, 24.5, 77.0 + 20.9 = 97.9)
        R_sx = [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
        t_sx = (KX + C_DEF, KY, 150.0 - 73.0 + 20.9)

        meta = {
            "part_studio_name": "XY Stage Motorization Mod",
            "element_id": E,
            "stage_world_z_offset_mm": 150.0,
            "gear_train": {
                "module_mm": 1.0,
                "motor_teeth": 16,
                "idler_teeth": 20,
                "knob_teeth": 32,
                "xy_knob_idler_dist_mm": DKI_DEF,
                "xy_motor_idler_dist_mm": C_DEF - DKI_DEF,
                "xy_center_dist_mm": C_DEF,
            },
            "parts": {
                "carrier_bracket": {"part_id": BRK, "name": "XY Stage Main Carrier Bracket", "bbox_stage_mm": bboxes[BRK]},
                "vise_clamp_bar": {"part_id": VISE, "name": "XY Stage Outer Vise Clamp Bar", "bbox_stage_mm": bboxes[VISE]},
                "upper_y_gear": {"part_id": UGEAR, "name": "Upper Y-Knob Split-Collar Clamp Gear", "bbox_stage_mm": bboxes[UGEAR]},
                "lower_x_gear": {"part_id": LGEAR, "name": "Lower X-Knob Split-Collar Clamp Gear", "bbox_stage_mm": bboxes[LGEAR]},
                "pinion_gear": {"part_id": PINION, "name": "XY Motor Pinion Gear", "bbox_stage_mm": bboxes[PINION]},
                "idler_gear": {"part_id": IDLER, "name": "XY Idler Gear (20T)", "bbox_stage_mm": bboxes[IDLER]},
            },
            "assembly_instances": {
                "carrier_bracket": {"element_id": E, "part_id": BRK, "group": "Stage", "transform_m": m4(I3, (0.0, 0.0, 150.0))},
                "vise_clamp_bar": {"element_id": E, "part_id": VISE, "group": "Stage", "transform_m": m4(I3, (0.0, 0.0, 150.0))},
                "upper_y_gear": {"element_id": E, "part_id": UGEAR, "group": "Stage", "transform_m": m4(I3, (0.0, 0.0, 150.0))},
                "lower_x_gear": {"element_id": E, "part_id": LGEAR, "group": "Stage", "transform_m": m4(I3, (0.0, 0.0, 150.0))},
                "pinion_y": {"element_id": E, "part_id": PINION, "group": "Stage", "transform_m": m4(I3, (0.0, 0.0, 150.0))},
                "pinion_x": {"element_id": E, "part_id": PINION, "group": "Stage", "transform_m": m4(R_px, t_px)},
                "idler_y": {"element_id": E, "part_id": IDLER, "group": "Stage", "transform_m": m4(I3, (0.0, 0.0, 150.0))},
                "idler_x": {"element_id": E, "part_id": IDLER, "group": "Stage", "transform_m": m4(R_ix, t_ix)},
                "servo_y": {
                    "element_id": tabs["ps_xl430"], "all_bodies": True, "group": "Stage",
                    "transform_m": m4(R_sy, t_sy),
                    "shaft_world_mm": [KX, KY - C_DEF, 150.0 - 38.0],
                    "front_case_z_world_mm": 150.0 - 41.9,
                },
                "servo_x": {
                    "element_id": tabs["ps_xl430"], "all_bodies": True, "group": "Stage",
                    "transform_m": m4(R_sx, t_sx),
                    "shaft_world_mm": [KX + C_DEF, KY, 150.0 - 73.0],
                    "front_case_z_world_mm": 150.0 - 69.1,
                },
            },
            "audit": {
                "total_features": len(feats_resp.get("features", [])),
                "sketches": sk_n,
                "total_constraints": tot_c,
                "dimensional_constraints": tot_d,
                "variable_linked_dims": tot_v,
                "fix_constraints": tot_fix,
                "non_ok_features": len(bad),
            },
        }
        META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"\nSUMMARY: 6/6 parts built & styled, {sk_n} sketches (cons={tot_c}, dims={tot_d}, vars={tot_v}, fix=0), 0 ERROR/WARNING -> saved {META_PATH}")


if __name__ == "__main__":
    import sys
    rf = "gears" if "--finish-from-gears" in sys.argv else ("vise" if "--finish-from-vise" in sys.argv else "")
    asyncio.run(main(resume_from=rf))
