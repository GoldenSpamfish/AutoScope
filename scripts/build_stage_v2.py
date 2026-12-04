"""Stage & Underside v2 -- high-fidelity, multi-part, 100% native Onshape feature tree (no FeatureScript).

Local frame: (X=0, Y=0) = optical axis; Z=0 = stage top surface (world Z = +150 mm in Microscope Assembly v2).
Every Z below = microscope_spec.json world Z - 150.0.

Run:  C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.build_stage_v2
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv

load_dotenv(r"c:\Code\Microscope\tools\onshape-mcp\.env")

from loguru import logger

logger.remove()

from onshape_mcp.api.client import OnshapeClient, OnshapeCredentials
from onshape_mcp.builders.offset_plane import OffsetPlaneBuilder
from onshape_mcp.builders.sketch import SketchBuilder

import scripts.cad_helpers as H

E = "c82d9506009414d4292b5311"  # Stage & Underside v2
TOP = "JDC"    # Top plane:   sketch x=+X, y=+Y, normal +Z
FRONT = "JCC"  # Front plane: sketch x=+X, y=+Z (revolve profiles, x = radius)
OUT_JSON = Path(r"c:\Code\Microscope\scans\analysis\stage_v2_bodies.json")

KX, KY = 45.5, 24.5  # coaxial XY knob axis
T35 = math.tan(math.radians(3.5))
T29 = math.tan(math.radians(2.9))


# ----------------------------------------------------------------------------- helpers
def sk_payload(sk: SketchBuilder, plane_fid: str | None = None) -> dict:
    """Build sketch JSON; if plane_fid given, sketch on that cPlane via a native qCreatedBy query."""
    p = sk.build()
    if plane_fid:
        q = p["feature"]["parameters"][0]["queries"][0]
        q["deterministicIds"] = []
        q["queryString"] = f'query = qCreatedBy(makeId("{plane_fid}"), EntityType.FACE);'
    return p


def poly(sk: SketchBuilder, pts: List[Tuple[float, float]], prefix: str) -> None:
    H.add_polygon(sk, pts, prefix)


def bezier(p0, p1, p2, n):
    out = []
    for i in range(n + 1):
        t = i / n
        a, b, c = (1 - t) ** 2, 2 * (1 - t) * t, t * t
        out.append((a * p0[0] + b * p1[0] + c * p2[0], a * p0[1] + b * p1[1] + c * p2[1], t))
    return out


def tapered_band_rounded(center_pts, w0, w1, tip_arc_steps: int = 6) -> List[Tuple[float, float]]:
    """Closed non-self-intersecting polygon of a tapered band with a semicircular rounded tip."""
    left, right = [], []
    n = len(center_pts)
    for i, (x, y, t) in enumerate(center_pts):
        xa, ya, _ = center_pts[max(i - 1, 0)]
        xb, yb, _ = center_pts[min(i + 1, n - 1)]
        dx, dy = xb - xa, yb - ya
        L = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / L, dx / L
        w = 0.5 * (w0 + (w1 - w0) * t)
        left.append((x + nx * w, y + ny * w))
        right.append((x - nx * w, y - ny * w))
    # Semicircular cap around end point from left[-1] (+pi/2) through forward (0) to right[-1] (-pi/2)
    ex, ey, _ = center_pts[-1]
    px, py, _ = center_pts[-2]
    ang0 = math.atan2(ey - py, ex - px)
    r_tip = 0.5 * w1
    cap = []
    for k in range(1, tip_arc_steps):
        a = ang0 + (math.pi / 2) * (1.0 - 2.0 * k / tip_arc_steps)
        cap.append((ex + r_tip * math.cos(a), ey + r_tip * math.sin(a)))
    return left + cap + right[::-1]


def bar_rounded(p0, p1, w0, w1, tip_arc_steps: int = 6) -> List[Tuple[float, float]]:
    return tapered_band_rounded([(p0[0], p0[1], 0.0), (p1[0], p1[1], 1.0)], w0, w1, tip_arc_steps)


def bar(p0, p1, w0, w1) -> List[Tuple[float, float]]:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    nx, ny = -dy / L, dx / L
    return [
        (p0[0] + nx * w0 / 2, p0[1] + ny * w0 / 2),
        (p1[0] + nx * w1 / 2, p1[1] + ny * w1 / 2),
        (p1[0] - nx * w1 / 2, p1[1] - ny * w1 / 2),
        (p0[0] - nx * w0 / 2, p0[1] - ny * w0 / 2),
    ]


def sawtooth_rack(x0, x1, y_tip, y_root, y_back, pitch=1.0) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    n = int(round((x1 - x0) / pitch))
    for i in range(n):
        xa = x0 + i * pitch
        pts.append((xa, y_root))
        pts.append((xa + pitch / 2, y_tip))
    pts.append((x1, y_root))
    pts.append((x1, y_back))
    pts.append((x0, y_back))
    return pts


class Builder:
    def __init__(self, client: OnshapeClient):
        self.c = client
        self.planes: Dict[str, str] = {}
        self.known_bodies: set = set()

    async def feat(self, name: str, payload: dict) -> str:
        if "btType" not in payload:
            payload = {"btType": "BTFeatureDefinitionCall-1406", **payload}
        return await H.post_feature_lean(self.c, E, name, payload)

    async def plane(self, z: float) -> str:
        """Native offset datum plane parallel to Top at local Z=z (z<0 below stage top)."""
        key = f"{z:.2f}"
        if key not in self.planes:
            name = f"Plane Z={z:+.1f} (world {z + 150.0:.1f})"
            pl = OffsetPlaneBuilder(name, TOP, abs(z), flip=(z < 0)).build()
            self.planes[key] = await self.feat(name, pl)
        return self.planes[key]

    async def sketch(self, name: str, sk_fill, z: float | None = None, on: str = TOP) -> str:
        from scripts.constrain_stage_v2 import build_constraints_for_sketch
        sk = SketchBuilder(name=name, plane_id=on)
        sk_fill(sk)
        pfid = None if z is None or abs(z) < 1e-9 else await self.plane(z)
        payload = sk_payload(sk, pfid)
        feat = payload["feature"]
        new_ents, new_cons = build_constraints_for_sketch(feat)
        feat["entities"] = new_ents
        feat["constraints"] = new_cons
        return await self.feat(name, payload)

    async def new_body(self) -> str:
        bd = await H.get_bodydetails_raw(self.c, E)
        ids = [b["id"] for b in bd["bodies"]]
        new = [i for i in ids if i not in self.known_bodies]
        if len(new) != 1:
            raise RuntimeError(f"Expected exactly 1 new body, got {new} (all={ids})")
        self.known_bodies.update(ids)
        return new[0]


# ----------------------------------------------------------------------------- build
async def clear_studio(c: OnshapeClient) -> None:
    feats = await c.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{E}/features")
    for f in reversed(feats.get("features", [])):
        await c.delete(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{E}/features/featureid/{f['featureId']}")
    if feats.get("features"):
        print(f"Cleared {len(feats['features'])} existing features")


async def main() -> None:
    creds = OnshapeCredentials(access_key=os.environ["ONSHAPE_ACCESS_KEY"], secret_key=os.environ["ONSHAPE_SECRET_KEY"])
    async with OnshapeClient(creds) as c:
        await clear_studio(c)
        B = Builder(c)
        X = H.build_extrude

        # ================= 1. MAIN CAST BLACK MECHANICAL STAGE =================
        def f_plate(sk):
            sk.add_rectangle((-61.0, -61.5), (61.0, 54.5), variable_width="stage_width", variable_height="stage_depth")
        s = await B.sketch("Stage Plate Perimeter Sketch", f_plate)
        await B.feat("Stage Plate Extrude (#stage_skirt_height)",
                     X("Stage Plate Extrude (#stage_skirt_height)", s, 17, variable_depth="stage_skirt_height",
                       operation_type="NEW", opposite_direction=True))
        MAIN = await B.new_body()

        # Underside recessed cavity (left+center) + exact 3-bay right rib box pockets (22.91 mm)
        def f_cav(sk):
            # left/center cavity: X=[-54, 28]; width = #stage_width - 7mm(left wall) - #stage_rib_box_width = 82 mm
            sk.add_rectangle((-54.0, -53.2), (28.0, 47.3), variable_width="stage_width - 7 mm - #stage_rib_box_width")
            # Right rib box internal pockets X=[32.79, 55.70] (#stage_rib_pocket_width = 22.91 mm)
            sk.add_rectangle((32.79, -53.2), (55.70, -26.7), variable_width="stage_rib_pocket_width")  # Bay 1
            sk.add_rectangle((32.79, -21.7), (55.70, 7.8), variable_width="stage_rib_pocket_width")    # Bay 2
            sk.add_rectangle((32.79, 13.3), (55.70, 47.3), variable_width="stage_rib_pocket_width")    # Bay 3
        s = await B.sketch("Underside Cavity + 3-Bay Rib Pocket Sketch", f_cav, z=-17.0)
        await B.feat("Underside Pockets Cut (#stage_underside_pocket_depth)",
                     X("Underside Pockets Cut (#stage_underside_pocket_depth)", s, 12,
                       variable_depth="stage_underside_pocket_depth", operation_type="REMOVE", scope_body_ids=[MAIN]))

        # Stepped inner Y-carriage plate + XY pinion bearing block inside Bay 3
        def f_carr(sk):
            sk.add_rectangle((-54.0, -47.5), (28.0, 40.5))
            sk.add_rectangle((35.0, 15.0), (55.70, 34.0))
        s = await B.sketch("Inner Y-Carriage Plate + XY Bearing Block Sketch", f_carr, z=-13.5)
        await B.feat("Inner Y-Carriage Plate + Bearing Block Extrude",
                     X("Inner Y-Carriage Plate + Bearing Block Extrude", s, 8.5, operation_type="ADD", scope_body_ids=[MAIN]))

        # Central optical aperture d34 through
        s = await B.sketch("Optical Aperture d34 Sketch", lambda sk: sk.add_circle((0.0, 0.0), radius=17.0))
        await B.feat("Optical Aperture d34 Cut",
                     X("Optical Aperture d34 Cut", s, 20, operation_type="REMOVE", opposite_direction=True, scope_body_ids=[MAIN]))

        # Recessed Rear X-Guide Channel on MAIN (X=[-61, 61], Y=[41.0, 52.5], Z=[-9.5, 0.0], leaves 2.0 mm rear lip Y=[52.5, 54.5])
        s = await B.sketch("Stage Rear X-Guide Channel Sketch", lambda sk: sk.add_rectangle((-61.0, 41.0), (61.0, 52.5)))
        await B.feat("Stage Rear X-Guide Channel Cut",
                     X("Stage Rear X-Guide Channel Cut", s, 9.5, operation_type="REMOVE", opposite_direction=True, scope_body_ids=[MAIN]))

        # ================= 2A. SEPARATE ANIMATABLE X-AXIS SLIDING RAIL + END CAP (NEW BODY) =================
        # Upper sliding rail bar: X=[-61.0, 76.5], Y=[41.25, 52.25] (+0.25 mm clear in MAIN channel), Z=[-3.0, +4.5]
        s = await B.sketch("X-Axis Sliding Rail Upper Bar Sketch", lambda sk: sk.add_rectangle((-61.0, 41.25), (76.5, 52.25)), z=-3.0)
        await B.feat("X-Axis Sliding Rail Upper Bar Extrude", X("X-Axis Sliding Rail Upper Bar Extrude", s, 7.5, operation_type="NEW"))
        XRAIL = await B.new_body()

        # Lower rack housing Z=[-9.25, -3.0] (+0.25 mm clear above MAIN channel floor Z=-9.5) + open rack slot leaving rear wall & L/R end caps
        s = await B.sketch("X-Axis Sliding Rail Rack Housing Sketch", lambda sk: sk.add_rectangle((-61.0, 41.25), (76.5, 52.25)), z=-9.25)
        await B.feat("X-Axis Sliding Rail Rack Housing Extrude",
                     X("X-Axis Sliding Rail Rack Housing Extrude", s, 6.25, operation_type="ADD", scope_body_ids=[XRAIL]))
        s = await B.sketch("X-Axis Sliding Rail Rack Slot Sketch", lambda sk: sk.add_rectangle((-58.5, 41.25), (74.0, 50.25)), z=-9.25)
        await B.feat("X-Axis Sliding Rail Rack Slot Cut",
                     X("X-Axis Sliding Rail Rack Slot Cut", s, 6.25, operation_type="REMOVE", scope_body_ids=[XRAIL]))

        # ================= 2B. FULL-LENGTH SILVER TOOTHED X-RACK INSERT =================
        s = await B.sketch("Silver X-Rack Toothed Sketch",
                           lambda sk: poly(sk, sawtooth_rack(-58.0, 74.0, 43.0, 43.7, 50.0, 2.0), "rk"), z=-9.0)
        await B.feat("Silver X-Rack Extrude", X("Silver X-Rack Extrude", s, 6.0, operation_type="NEW"))
        RACK = await B.new_body()

        # ================= 3. ABBE CONDENSER (native 360 revolve) + IRIS LEVER =================
        cond_prof = [(0.0, -45.0), (23.0, -45.0), (23.0, -36.0), (25.5, -36.0), (25.5, -26.0), (19.0, -26.0),
                     (19.0, -14.0), (14.5, -14.0), (14.5, -15.5), (0.0, -15.5)]
        s = await B.sketch("Abbe Condenser Profile Sketch", lambda sk: poly(sk, cond_prof, "cd"), on=FRONT)
        await B.feat("Abbe Condenser Revolve 360", H.build_revolve("Abbe Condenser Revolve 360", s, f"cd_{len(cond_prof) - 1}"))
        COND = await B.new_body()

        lens_prof = [(0.0, -15.5), (14.5, -15.5), (14.5, -14.8), (9.0, -14.1), (0.0, -13.8)]
        s = await B.sketch("Condenser Top Lens Profile Sketch", lambda sk: poly(sk, lens_prof, "ln"), on=FRONT)
        await B.feat("Condenser Top Lens Revolve 360", H.build_revolve("Condenser Top Lens Revolve 360", s, f"ln_{len(lens_prof) - 1}"))
        LENS = await B.new_body()

        th = math.atan2(-24.0, -28.0)
        r_tip = math.hypot(28.0, 24.0)
        p_a = (20.0 * math.cos(th), 20.0 * math.sin(th))
        p_b = (r_tip * math.cos(th), r_tip * math.sin(th))
        s = await B.sketch("Iris Lever Arm Sketch", lambda sk: poly(sk, bar(p_a, p_b, 4.0, 3.0), "iv"), z=-40.0)
        await B.feat("Iris Lever Arm Extrude", X("Iris Lever Arm Extrude", s, 3.0, operation_type="ADD", symmetric=True, scope_body_ids=[COND]))
        s = await B.sketch("Iris Lever Knob Tip Sketch", lambda sk: sk.add_circle((-28.0, -24.0), radius=3.0), z=-40.0)
        await B.feat("Iris Lever Knob Tip Extrude", X("Iris Lever Knob Tip Extrude", s, 8.0, operation_type="ADD", symmetric=True, scope_body_ids=[COND]))

        # ================= 4. COAXIAL TAPERED DROP-DOWN XY KNOBS =================
        s = await B.sketch("XY Bearing Bushing Sketch", lambda sk: sk.add_circle((KX, KY), radius=8.75), z=-13.5)
        await B.feat("XY Bearing Bushing Extrude", X("XY Bearing Bushing Extrude", s, 10.0, operation_type="NEW", opposite_direction=True))
        BUSH = await B.new_body()
        gear = [(KX + x, KY + y) for x, y in H.make_slotted_knob_polygon(6.75, 6.1, 20, rib_fraction=0.5)]
        s = await B.sketch("XY Pinion Shaft Neck Sketch", lambda sk: poly(sk, gear, "pn"), z=-23.5)
        await B.feat("XY Pinion Shaft Neck Extrude", X("XY Pinion Shaft Neck Extrude", s, 2.5, operation_type="ADD",
                                                       opposite_direction=True, scope_body_ids=[BUSH]))

        # Upper Y-knob: Z=[-61, -26], d24.5 -> d20.2 (3.5 deg), top collar (#xy_knob_upper_dia) + 14-flute barrel + bottom collar
        s = await B.sketch("Upper Y-Knob Top Collar Sketch",
                           lambda sk: sk.add_circle((KX, KY), radius=12.25, variable_radius="xy_knob_upper_dia / 2"), z=-26.0)
        await B.feat("Upper Y-Knob Top Collar Extrude", X("Upper Y-Knob Top Collar Extrude", s, 2.5, operation_type="NEW",
                                                          opposite_direction=True, draft_angle_deg=3.5, draft_inward=True))
        UKNOB = await B.new_body()
        r_u1 = 12.25 - 2.5 * T35
        flutes_u = [(KX + x, KY + y) for x, y in H.make_slotted_knob_polygon(r_u1, r_u1 - 0.7, 14, rib_fraction=0.56)]
        s = await B.sketch("Upper Y-Knob 14-Flute Barrel Sketch", lambda sk: poly(sk, flutes_u, "uf"), z=-28.5)
        await B.feat("Upper Y-Knob 14-Flute Tapered Barrel", X("Upper Y-Knob 14-Flute Tapered Barrel", s, 30.0, operation_type="ADD",
                                                                opposite_direction=True, draft_angle_deg=3.5, draft_inward=True,
                                                                scope_body_ids=[UKNOB]))
        r_u2 = 12.25 - 32.5 * T35
        s = await B.sketch("Upper Y-Knob Bottom Collar Sketch", lambda sk: sk.add_circle((KX, KY), radius=r_u2), z=-58.5)
        await B.feat("Upper Y-Knob Bottom Collar Extrude", X("Upper Y-Knob Bottom Collar Extrude", s, 2.5, operation_type="ADD",
                                                             opposite_direction=True, draft_angle_deg=3.5, draft_inward=True,
                                                             scope_body_ids=[UKNOB]))

        # Lower X-knob: Z=[-88, -61], d16.5 -> d13.8 (2.9 deg), top collar (#xy_knob_lower_dia) + 14-flute barrel + smooth bottom collar + R2 fillet
        s = await B.sketch("Lower X-Knob Top Collar Sketch",
                           lambda sk: sk.add_circle((KX, KY), radius=8.25, variable_radius="xy_knob_lower_dia / 2"), z=-61.0)
        await B.feat("Lower X-Knob Top Collar Extrude", X("Lower X-Knob Top Collar Extrude", s, 1.5, operation_type="NEW",
                                                          opposite_direction=True, draft_angle_deg=2.9, draft_inward=True))
        LKNOB = await B.new_body()
        r_l0 = 8.25 - 1.5 * T29
        flutes_l = [(KX + x, KY + y) for x, y in H.make_slotted_knob_polygon(r_l0, r_l0 - 0.6, 14, rib_fraction=0.56)]
        s = await B.sketch("Lower X-Knob 14-Flute Barrel Sketch", lambda sk: poly(sk, flutes_l, "lf"), z=-62.5)
        await B.feat("Lower X-Knob 14-Flute Tapered Barrel", X("Lower X-Knob 14-Flute Tapered Barrel", s, 22.5, operation_type="ADD",
                                                                opposite_direction=True, draft_angle_deg=2.9, draft_inward=True,
                                                                scope_body_ids=[LKNOB]))
        r_l1 = 8.25 - 24.0 * T29
        s = await B.sketch("Lower X-Knob Bottom Collar Sketch", lambda sk: sk.add_circle((KX, KY), radius=r_l1), z=-85.0)
        await B.feat("Lower X-Knob Bottom Collar Extrude", X("Lower X-Knob Bottom Collar Extrude", s, 3.0, operation_type="ADD",
                                                             opposite_direction=True, draft_angle_deg=2.9, draft_inward=True,
                                                             scope_body_ids=[LKNOB]))

        # ================= 5. SILVER SLIDE HOLDER (Z = 0 .. 2.8) =================
        PIV = (-47.0, -18.0)
        # Single clean L-shaped base polygon: rear bar X=[-56..35], Y=[22..41.25] (flush to XRAIL front face) + left arm X=[-56..-38] down to Y=-18
        l_plate = [
            (-56.0, -18.0), (-38.0, -18.0), (-38.0, 22.0),
            (35.0, 22.0), (35.0, 41.25), (-56.0, 41.25),
        ]
        s = await B.sketch("Silver Slide Holder Plate Sketch", lambda sk: poly(sk, l_plate, "hp"))
        await B.feat("Silver Slide Holder Plate Extrude", X("Silver Slide Holder Plate Extrude", s, 2.8, operation_type="NEW"))
        HOLD = await B.new_body()

        # Left pivot boss (d18 x 7 mm at (-47, -18)) fused into HOLD
        s = await B.sketch("Slide Holder Pivot Boss Sketch", lambda sk: sk.add_circle(PIV, radius=9.0))
        await B.feat("Slide Holder Pivot Boss Extrude", X("Slide Holder Pivot Boss Extrude", s, 7.0, operation_type="ADD", scope_body_ids=[HOLD]))

        # Straight-tapering flat spring blade (9 -> 4 mm, R2 tip, gently convex toward -Y) from (-47, -18) to (+6, -34)
        finger = tapered_band_rounded(bezier(PIV, (-22.0, -29.5), (6.0, -34.0), 16), 9.0, 4.0)
        s = await B.sketch("Slide Holder Spring Finger Sketch", lambda sk: poly(sk, finger, "sf"))
        await B.feat("Slide Holder Spring Finger Extrude", X("Slide Holder Spring Finger Extrude", s, 2.8, operation_type="ADD", scope_body_ids=[HOLD]))

        # Left release lever tab protruding out-left from (-47, -18) to (-66, -24) (6 -> 4 mm tapered, R2 tip)
        lever = bar_rounded(PIV, (-66.0, -24.0), 6.0, 4.0)
        s = await B.sketch("Slide Holder Release Lever Sketch", lambda sk: poly(sk, lever, "rl"))
        await B.feat("Slide Holder Release Lever Extrude", X("Slide Holder Release Lever Extrude", s, 2.8, operation_type="ADD", scope_body_ids=[HOLD]))

        # 2 knurled cylindrical thumbscrews (d9 x 9.5 mm above plate => Z=0..12.3 mm) at (-34, 32) and (24, 32)
        knurl_a = [(-34.0 + x, 32.0 + y) for x, y in H.make_slotted_knob_polygon(4.5, 4.05, 18, rib_fraction=0.5)]
        knurl_b = [(24.0 + x, 32.0 + y) for x, y in H.make_slotted_knob_polygon(4.5, 4.05, 18, rib_fraction=0.5)]

        def f_screws(sk):
            poly(sk, knurl_a, "ta")
            poly(sk, knurl_b, "tb")
        s = await B.sketch("Slide Holder Knurled Thumbscrews Sketch", f_screws)
        await B.feat("Slide Holder Knurled Thumbscrews Extrude", X("Slide Holder Knurled Thumbscrews Extrude", s, 12.3,
                                                                   operation_type="ADD", scope_body_ids=[HOLD]))

        # ================= 6. FILLETS & CHAMFERS (single bodydetails read) =================
        bd = await H.get_bodydetails_raw(c, E)

        def circ(bid, r, z, tol=0.15):
            def pred(mid, p0, p1, L, ctype, e):
                cv = e.get("curve") or {}
                if ctype != "CIRCLE":
                    return False
                o = cv.get("origin") or {}
                return abs(cv.get("radius", 0) * 1000 - r) < tol and abs(o.get("z", 0) * 1000 - z) < 0.05
            return H.find_edges_in_bd(bd, pred, body_id=bid)

        def corner_pred(mid, p0, p1, L, ctype, e):
            if ctype != "LINE":
                return False
            vert = abs(p0[0] - p1[0]) < 1e-3 and abs(p0[1] - p1[1]) < 1e-3 and abs(p0[2] - p1[2]) > 10
            return vert and abs(abs(p0[0]) - 61.0) < 0.01 and (abs(p0[1] + 61.5) < 0.01 or abs(p0[1] - 54.5) < 0.01)

        corners = H.find_edges_in_bd(bd, corner_pred, body_id=MAIN)
        print("stage corner edges:", corners)
        if corners:
            await B.feat("Stage Outer Corner Fillets R1.5", H.build_fillet("Stage Outer Corner Fillets R1.5", corners, 1.5))
        ap = circ(MAIN, 17.0, 0.0)
        if ap:
            await B.feat("Aperture Top Chamfer 1.0", H.build_chamfer("Aperture Top Chamfer 1.0", ap, 1.0))
        ce = circ(COND, 25.5, -36.0) + circ(COND, 25.5, -26.0) + circ(COND, 23.0, -45.0) + circ(COND, 19.0, -14.0)
        if ce:
            await B.feat("Condenser Edge Chamfers 0.8", H.build_chamfer("Condenser Edge Chamfers 0.8", ce, 0.8))
        r_lbot = r_l1 - 3.0 * T29
        lbot_e = circ(LKNOB, r_lbot, -88.0)
        assert lbot_e, f"Lower X-Knob bottom circle edge not found (r={r_lbot:.3f}, z=-88.0)"
        await B.feat("Lower X-Knob Bottom Fillet R2", H.build_fillet("Lower X-Knob Bottom Fillet R2", lbot_e, 2.0))
        ue = circ(UKNOB, 12.25, -26.0) + circ(UKNOB, r_u2 - 2.5 * T35, -61.0)
        if ue:
            await B.feat("Upper Y-Knob Rim Fillets R0.6", H.build_fillet("Upper Y-Knob Rim Fillets R0.6", ue, 0.6))
        be = circ(BUSH, 8.75, -23.5)
        if be:
            await B.feat("Bushing Rim Fillet R0.8", H.build_fillet("Bushing Rim Fillet R0.8", be, 0.8))
        pe = circ(HOLD, 9.0, 7.0)
        if pe:
            await B.feat("Pivot Boss Top Fillet R1.2", H.build_fillet("Pivot Boss Top Fillet R1.2", pe, 1.2))

        # ================= 7. STYLE + REPORT =================
        parts = [
            (MAIN, "XY Mechanical Stage + Underside (Cast Black)", H.COLOR_MATTE_BLACK),
            (XRAIL, "Black X-Axis Sliding Rail + End Cap", H.COLOR_MATTE_BLACK),
            (COND, "Abbe Condenser + Iris Lever", H.COLOR_MATTE_BLACK),
            (LENS, "Condenser Top Lens", H.COLOR_GLASS_FROSTED),
            (BUSH, "XY Knob Bearing Bushing + Pinion", H.COLOR_MATTE_BLACK),
            (UKNOB, "XY Upper Y-Knob (14-Flute)", H.COLOR_MATTE_BLACK),
            (LKNOB, "XY Lower X-Knob (14-Flute)", H.COLOR_MATTE_BLACK),
            (RACK, "Silver Toothed X-Rack", H.COLOR_CHROME_SILVER),
            (HOLD, "Silver Slide Holder + Spring Finger", H.COLOR_CHROME_SILVER),
        ]
        for pid, name, rgb in parts:
            await H.style_part(c, E, pid, name, rgb)
            print(f"styled {pid:6s} {name}")

        bd = await H.get_bodydetails_raw(c, E)
        mate_z = H.find_planar_face_in_bd(bd, normal_approx=(0, 0, -1), body_id=COND,
                                          origin_pred=lambda om, f: abs(om[2] + 45.0) < 0.01)
        mate_main_y525 = H.find_planar_face_in_bd(bd, normal_approx=(0, -1, 0), body_id=MAIN,
                                                  origin_pred=lambda om, f: abs(om[1] - 52.5) < 0.05)
        mate_xrail_y5225 = H.find_planar_face_in_bd(bd, normal_approx=(0, 1, 0), body_id=XRAIL,
                                                    origin_pred=lambda om, f: abs(om[1] - 52.25) < 0.05)
        mate_main_z95 = H.find_planar_face_in_bd(bd, normal_approx=(0, 0, 1), body_id=MAIN,
                                                 origin_pred=lambda om, f: abs(om[2] + 9.5) < 0.05)
        mate_xrail_z925 = H.find_planar_face_in_bd(bd, normal_approx=(0, 0, -1), body_id=XRAIL,
                                                   origin_pred=lambda om, f: abs(om[2] + 9.25) < 0.05)
        report = {
            "element_id": E,
            "frame": "local Z=0 stage top (world Z=+150); X=Y=0 optical axis",
            "bodies": {pid: name for pid, name, _ in parts},
            "rigid_groups": {
                "stage_y_table": [MAIN, COND, LENS, BUSH, UKNOB, LKNOB],
                "stage_x_carriage": [XRAIL, RACK, HOLD],
            },
            "condenser_bottom_face_Zlocal_-45": {"face_id": mate_z["id"], "body_id": COND, "origin_mm": mate_z["origin_mm"]},
            "x_slider_mate_faces": {
                "main_rear_guide_wall_Y52_5": {"face_id": mate_main_y525["id"], "body_id": MAIN, "origin_mm": mate_main_y525["origin_mm"]},
                "xrail_rear_slide_wall_Y52_25": {"face_id": mate_xrail_y5225["id"], "body_id": XRAIL, "origin_mm": mate_xrail_y5225["origin_mm"]},
                "main_channel_floor_Z-9_5": {"face_id": mate_main_z95["id"], "body_id": MAIN, "origin_mm": mate_main_z95["origin_mm"]},
                "xrail_bottom_Z-9_25": {"face_id": mate_xrail_z925["id"], "body_id": XRAIL, "origin_mm": mate_xrail_z925["origin_mm"]},
            },
            "planes": B.planes,
        }
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


async def resume_from_holder() -> None:
    """Lean targeted completion: deletes only the split Slide Holder features and runs Sections 5-7 without rebuilding 1-4."""
    creds = OnshapeCredentials(access_key=os.environ["ONSHAPE_ACCESS_KEY"], secret_key=os.environ["ONSHAPE_SECRET_KEY"])
    async with OnshapeClient(creds) as c:
        feats = await c.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{E}/features")
        drop_prefixes = (
            "Silver Slide Holder", "Slide Holder", "Stage Outer Corner", "Aperture Top",
            "Condenser Edge", "Lower X-Knob Bottom Fillet", "Upper Y-Knob Rim",
            "Bushing Rim", "Pivot Boss Top",
        )
        for f in reversed(feats.get("features", [])):
            if any(f.get("name", "").startswith(p) for p in drop_prefixes):
                await c.delete(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{E}/features/featureid/{f['featureId']}")
                print("Deleted tail feature:", f["name"], f["featureId"])

        B = Builder(c)
        X = H.build_extrude
        bd0 = await H.get_bodydetails_raw(c, E)
        B.known_bodies = {b["id"] for b in bd0["bodies"]}

        # Identify existing 7 bodies cleanly by bounding boxes
        def bbox(b):
            pts = [(v["point"]["x"] * 1000, v["point"]["y"] * 1000, v["point"]["z"] * 1000) for v in b.get("vertices", [])]
            for e in b.get("edges", []):
                g = e.get("geometry") or {}
                for k in ("startPoint", "endPoint", "midPoint"):
                    if k in g:
                        pts.append((g[k]["x"] * 1000, g[k]["y"] * 1000, g[k]["z"] * 1000))
            xs, ys, zs = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
            return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))

        MAIN = RACK = COND = LENS = BUSH = UKNOB = LKNOB = ""
        for b in bd0["bodies"]:
            x0, x1, y0, y1, z0, z1 = bbox(b)
            print(f"Existing {b['id']:6s}: X=[{x0:7.2f}, {x1:7.2f}] Y=[{y0:7.2f}, {y1:7.2f}] Z=[{z0:7.2f}, {z1:7.2f}]")
            if x0 < -50 and x1 > 60:
                MAIN = b["id"]
            elif x0 > 60 and x1 < 76:
                RACK = b["id"]
            elif z0 < -80:
                LKNOB = b["id"]
            elif z0 < -55:
                UKNOB = b["id"]
            elif z0 < -40:
                COND = b["id"]
            elif x0 > 30 and z0 > -30:
                BUSH = b["id"]
            elif abs(x0) < 16 and abs(z0 + 15.5) < 1.0:
                LENS = b["id"]
        assert all([MAIN, RACK, COND, LENS, BUSH, UKNOB, LKNOB]), f"Missing body ID: {dict(MAIN=MAIN, RACK=RACK, COND=COND, LENS=LENS, BUSH=BUSH, UKNOB=UKNOB, LKNOB=LKNOB)}"

        # ================= 5. SILVER SLIDE HOLDER (Z = 0 .. 2.8) =================
        PIV = (-48.0, -4.0)
        l_plate = [
            (-52.0, -4.0), (-44.0, -4.0), (-44.0, 22.0),
            (35.0, 22.0), (35.0, 43.5), (-52.0, 43.5),
        ]
        s = await B.sketch("Silver Slide Holder Plate Sketch", lambda sk: poly(sk, l_plate, "hp"))
        await B.feat("Silver Slide Holder Plate Extrude", X("Silver Slide Holder Plate Extrude", s, 2.8, operation_type="NEW"))
        HOLD = await B.new_body()

        s = await B.sketch("Slide Holder Pivot Boss Sketch", lambda sk: sk.add_circle(PIV, radius=9.0))
        await B.feat("Slide Holder Pivot Boss Extrude", X("Slide Holder Pivot Boss Extrude", s, 7.0, operation_type="ADD", scope_body_ids=[HOLD]))

        finger = tapered_band_rounded(bezier(PIV, (-36.0, -32.0), (6.0, -38.0), 18), 7.0, 3.5)
        s = await B.sketch("Slide Holder Spring Finger Sketch", lambda sk: poly(sk, finger, "sf"))
        await B.feat("Slide Holder Spring Finger Extrude", X("Slide Holder Spring Finger Extrude", s, 2.8, operation_type="ADD", scope_body_ids=[HOLD]))

        lever = bar_rounded(PIV, (-67.0, -14.0), 8.0, 5.0)
        s = await B.sketch("Slide Holder Release Lever Sketch", lambda sk: poly(sk, lever, "rl"))
        await B.feat("Slide Holder Release Lever Extrude", X("Slide Holder Release Lever Extrude", s, 2.8, operation_type="ADD", scope_body_ids=[HOLD]))

        knurl_a = [(-34.0 + x, 33.0 + y) for x, y in H.make_slotted_knob_polygon(4.5, 4.05, 18, rib_fraction=0.5)]
        knurl_b = [(24.0 + x, 33.0 + y) for x, y in H.make_slotted_knob_polygon(4.5, 4.05, 18, rib_fraction=0.5)]

        def f_screws(sk):
            poly(sk, knurl_a, "ta")
            poly(sk, knurl_b, "tb")
        s = await B.sketch("Slide Holder Knurled Thumbscrews Sketch", f_screws)
        await B.feat("Slide Holder Knurled Thumbscrews Extrude", X("Slide Holder Knurled Thumbscrews Extrude", s, 12.3,
                                                                   operation_type="ADD", scope_body_ids=[HOLD]))

        # ================= 6. FILLETS & CHAMFERS =================
        r_u2 = 12.25 - 32.5 * T35
        r_l1 = 8.25 - 24.0 * T29
        bd = await H.get_bodydetails_raw(c, E)

        def circ(bid, r, z, tol=0.20):
            def pred(mid, p0, p1, L, ctype, e):
                cv = e.get("curve") or {}
                if ctype != "CIRCLE":
                    return False
                o = cv.get("origin") or {}
                return abs(cv.get("radius", 0) * 1000 - r) < tol and abs(o.get("z", 0) * 1000 - z) < 0.08
            return H.find_edges_in_bd(bd, pred, body_id=bid)

        def corner_pred(mid, p0, p1, L, ctype, e):
            if ctype != "LINE":
                return False
            vert = abs(p0[0] - p1[0]) < 1e-3 and abs(p0[1] - p1[1]) < 1e-3 and abs(p0[2] - p1[2]) > 10
            return vert and abs(abs(p0[0]) - 61.0) < 0.01 and (abs(p0[1] + 61.5) < 0.01 or abs(p0[1] - 54.5) < 0.01)

        corners = H.find_edges_in_bd(bd, corner_pred, body_id=MAIN)
        print("stage corner edges:", corners)
        if corners:
            await B.feat("Stage Outer Corner Fillets R2.0", H.build_fillet("Stage Outer Corner Fillets R2.0", corners, 2.0))
        ap = circ(MAIN, 17.0, 0.0)
        if ap:
            await B.feat("Aperture Top Chamfer 1.0", H.build_chamfer("Aperture Top Chamfer 1.0", ap, 1.0))
        ce = circ(COND, 25.5, -36.0) + circ(COND, 25.5, -26.0) + circ(COND, 23.0, -45.0) + circ(COND, 19.0, -14.0)
        if ce:
            await B.feat("Condenser Edge Chamfers 0.8", H.build_chamfer("Condenser Edge Chamfers 0.8", ce, 0.8))
        r_lbot = r_l1 - 3.0 * T29
        lbot_e = circ(LKNOB, r_lbot, -88.0)
        assert lbot_e, f"Lower X-Knob bottom circle edge not found (r={r_lbot:.3f}, z=-88.0)"
        await B.feat("Lower X-Knob Bottom Fillet R2", H.build_fillet("Lower X-Knob Bottom Fillet R2", lbot_e, 2.0))
        ue = circ(UKNOB, 12.25, -26.0) + circ(UKNOB, r_u2 - 2.5 * T35, -61.0)
        if ue:
            await B.feat("Upper Y-Knob Rim Fillets R0.6", H.build_fillet("Upper Y-Knob Rim Fillets R0.6", ue, 0.6))
        be = circ(BUSH, 8.75, -23.5)
        if be:
            await B.feat("Bushing Rim Fillet R0.8", H.build_fillet("Bushing Rim Fillet R0.8", be, 0.8))
        pe = circ(HOLD, 9.0, 7.0)
        if pe:
            await B.feat("Pivot Boss Top Fillet R1.2", H.build_fillet("Pivot Boss Top Fillet R1.2", pe, 1.2))

        # ================= 7. STYLE + REPORT =================
        parts = [
            (MAIN, "XY Mechanical Stage + Underside (Cast Black)", H.COLOR_MATTE_BLACK),
            (COND, "Abbe Condenser + Iris Lever", H.COLOR_MATTE_BLACK),
            (LENS, "Condenser Top Lens", H.COLOR_GLASS_FROSTED),
            (BUSH, "XY Knob Bearing Bushing + Pinion", H.COLOR_MATTE_BLACK),
            (UKNOB, "XY Upper Y-Knob (14-Flute)", H.COLOR_MATTE_BLACK),
            (LKNOB, "XY Lower X-Knob (14-Flute)", H.COLOR_MATTE_BLACK),
            (RACK, "Silver Toothed X-Rack", H.COLOR_CHROME_SILVER),
            (HOLD, "Silver Slide Holder + Spring Finger", H.COLOR_CHROME_SILVER),
        ]
        for pid, name, rgb in parts:
            await H.style_part(c, E, pid, name, rgb)
            print(f"styled {pid:6s} {name}")

        bd = await H.get_bodydetails_raw(c, E)
        for b in bd["bodies"]:
            x0, x1, y0, y1, z0, z1 = bbox(b)
            print(f"Final    {b['id']:6s}: X=[{x0:7.2f}, {x1:7.2f}] Y=[{y0:7.2f}, {y1:7.2f}] Z=[{z0:7.2f}, {z1:7.2f}]")
        mate = H.find_planar_face_in_bd(bd, normal_approx=(0, 0, -1), body_id=COND,
                                        origin_pred=lambda om, f: abs(om[2] + 45.0) < 0.01)
        report = {
            "element_id": E,
            "frame": "local Z=0 stage top (world Z=+150); X=Y=0 optical axis",
            "bodies": {pid: name for pid, name, _ in parts},
            "condenser_bottom_face_Zlocal_-45": {"face_id": mate["id"], "body_id": COND, "origin_mm": mate["origin_mm"]},
        }
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


async def update_holder_only() -> None:
    """Surgical Pass 3 update: replaces ONLY Silver Slide Holder + Pivot Boss Top Fillet, keeping all 7 other bodies & mate faces intact."""
    creds = OnshapeCredentials(access_key=os.environ["ONSHAPE_ACCESS_KEY"], secret_key=os.environ["ONSHAPE_SECRET_KEY"])
    async with OnshapeClient(creds) as c:
        feats = await c.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{E}/features")
        drop_prefixes = ("Silver Slide Holder", "Slide Holder", "Pivot Boss Top")
        for f in reversed(feats.get("features", [])):
            if any(f.get("name", "").startswith(p) for p in drop_prefixes):
                await c.delete(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{E}/features/featureid/{f['featureId']}")
                print("Deleted holder feature:", f["name"], f["featureId"])

        B = Builder(c)
        X = H.build_extrude
        bd0 = await H.get_bodydetails_raw(c, E)
        B.known_bodies = {b["id"] for b in bd0["bodies"]}
        print("Preserved bodies:", sorted(B.known_bodies))

        def bbox(b):
            pts = [(v["point"]["x"] * 1000, v["point"]["y"] * 1000, v["point"]["z"] * 1000) for v in b.get("vertices", [])]
            for e in b.get("edges", []):
                g = e.get("geometry") or {}
                for k in ("startPoint", "endPoint", "midPoint"):
                    if k in g:
                        pts.append((g[k]["x"] * 1000, g[k]["y"] * 1000, g[k]["z"] * 1000))
            xs, ys, zs = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
            return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))

        # Rebuild Silver Slide Holder cleanly per Pass 3 critique
        PIV = (-47.0, -18.0)
        l_plate = [
            (-56.0, -18.0), (-38.0, -18.0), (-38.0, 22.0),
            (35.0, 22.0), (35.0, 43.5), (-56.0, 43.5),
        ]
        s = await B.sketch("Silver Slide Holder Plate Sketch", lambda sk: poly(sk, l_plate, "hp"))
        await B.feat("Silver Slide Holder Plate Extrude", X("Silver Slide Holder Plate Extrude", s, 2.8, operation_type="NEW"))
        HOLD = await B.new_body()

        s = await B.sketch("Slide Holder Pivot Boss Sketch", lambda sk: sk.add_circle(PIV, radius=9.0))
        await B.feat("Slide Holder Pivot Boss Extrude", X("Slide Holder Pivot Boss Extrude", s, 7.0, operation_type="ADD", scope_body_ids=[HOLD]))

        finger = tapered_band_rounded(bezier(PIV, (-22.0, -29.5), (6.0, -34.0), 16), 9.0, 4.0)
        s = await B.sketch("Slide Holder Spring Finger Sketch", lambda sk: poly(sk, finger, "sf"))
        await B.feat("Slide Holder Spring Finger Extrude", X("Slide Holder Spring Finger Extrude", s, 2.8, operation_type="ADD", scope_body_ids=[HOLD]))

        lever = bar_rounded(PIV, (-66.0, -24.0), 6.0, 4.0)
        s = await B.sketch("Slide Holder Release Lever Sketch", lambda sk: poly(sk, lever, "rl"))
        await B.feat("Slide Holder Release Lever Extrude", X("Slide Holder Release Lever Extrude", s, 2.8, operation_type="ADD", scope_body_ids=[HOLD]))

        knurl_a = [(-34.0 + x, 33.0 + y) for x, y in H.make_slotted_knob_polygon(4.5, 4.05, 18, rib_fraction=0.5)]
        knurl_b = [(24.0 + x, 33.0 + y) for x, y in H.make_slotted_knob_polygon(4.5, 4.05, 18, rib_fraction=0.5)]

        def f_screws(sk):
            poly(sk, knurl_a, "ta")
            poly(sk, knurl_b, "tb")
        s = await B.sketch("Slide Holder Knurled Thumbscrews Sketch", f_screws)
        await B.feat("Slide Holder Knurled Thumbscrews Extrude", X("Slide Holder Knurled Thumbscrews Extrude", s, 12.3,
                                                                   operation_type="ADD", scope_body_ids=[HOLD]))

        bd = await H.get_bodydetails_raw(c, E)

        def circ_hold(r, z, tol=0.20):
            def pred(mid, p0, p1, L, ctype, e):
                cv = e.get("curve") or {}
                if ctype != "CIRCLE":
                    return False
                o = cv.get("origin") or {}
                return abs(cv.get("radius", 0) * 1000 - r) < tol and abs(o.get("z", 0) * 1000 - z) < 0.08
            return H.find_edges_in_bd(bd, pred, body_id=HOLD)

        pe = circ_hold(9.0, 7.0)
        if pe:
            await B.feat("Pivot Boss Top Fillet R1.2", H.build_fillet("Pivot Boss Top Fillet R1.2", pe, 1.2))

        await H.style_part(c, E, HOLD, "Silver Slide Holder + Spring Finger", H.COLOR_CHROME_SILVER)
        print(f"styled {HOLD:6s} Silver Slide Holder + Spring Finger")

        bd = await H.get_bodydetails_raw(c, E)
        COND = ""
        for b in bd["bodies"]:
            x0, x1, y0, y1, z0, z1 = bbox(b)
            print(f"Final    {b['id']:6s}: X=[{x0:7.2f}, {x1:7.2f}] Y=[{y0:7.2f}, {y1:7.2f}] Z=[{z0:7.2f}, {z1:7.2f}]")
            if -50 < z0 < -40:
                COND = b["id"]
        mate = H.find_planar_face_in_bd(bd, normal_approx=(0, 0, -1), body_id=COND,
                                        origin_pred=lambda om, f: abs(om[2] + 45.0) < 0.01)
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
        bodies_map = {k: v for k, v in (prev.get("bodies") or {}).items() if k in {b["id"] for b in bd["bodies"]}}
        bodies_map[HOLD] = "Silver Slide Holder + Spring Finger"
        report = {
            "element_id": E,
            "frame": "local Z=0 stage top (world Z=+150); X=Y=0 optical axis",
            "bodies": bodies_map,
            "condenser_bottom_face_Zlocal_-45": {"face_id": mate["id"], "body_id": COND, "origin_mm": mate["origin_mm"]},
        }
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys
    if "--update-holder" in sys.argv:
        asyncio.run(update_holder_only())
    elif "--resume" in sys.argv:
        asyncio.run(resume_from_holder())
    else:
        asyncio.run(main())
