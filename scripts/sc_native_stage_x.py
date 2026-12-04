"""Phase 1 (Native Base Microscope): 100% Native Editable Face-Chained SolidCraft
`cad/parts/00_stage_x_carriage.sc` & `cad/parts/00_slide_holder_clip.sc`.

World Coordinates (`Z_stage_top = +150.0 mm`, optical axis `X = Y = 0`):
- Sliding Black X-Rail (`X=[-61, 76.5], Y=[33.5, 45.5], Z=[143.0, 150.0]`) + underside rack slot
  (`X=[0, 74], Y=[33.5, 43.5], Z=[143.0, 147.5]`) — clears `Stage_Y_Table` guide channel
  (`Y=[33.25, 45.75], Z=[142.75, 150.0]`) by +0.25 mm across full X = 0..60 mm travel!
- Toothed Silver X-Rack (`X=[1, 73], Y=[35.5, 43.6], Z=[143.25, 147.5]`) chained directly onto the
  rack slot ceiling face!
- Removable L-shaped Slide Holder Plate (`Z=[150.0, 152.8]`), Pivot Boss (`d18 x 7 mm` w/ R1.2 top
  fillet), Curved Sweeping Spring Finger, Left Release Lever, 2x M3 Clearance Holes, and 2x Knurled
  Thumbscrews (`d9 x 9.5 mm` above plate -> `Z=162.3`).

Face-Chained Architecture (ZERO `type: "custom"` floating inline planes!):
  - In master (`in_master=True`): `Stage_X_Carriage` starts directly on `Stage_Y_Table`'s real top face
    (`Z=150.0`), and `Slide_Holder_Clip` starts directly on `Stage_X_Carriage`'s real top face (`Z=150.0`),
    with matching clearance holes projected live from `Stage_X_Carriage`'s 2x M3 bores!
  - Standalone (`in_master=False`): uses a single named `construct.plane.offset("XY", "150 mm")` root
    plane per part, then chains every subsequent sketch onto real preceding faces!

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_native_stage_x
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import scripts.sc_helpers as SC

OUT_SC = SC.CAD_DIR / "parts" / "00_stage_x_carriage.sc"
CLIP_SC = SC.CAD_DIR / "parts" / "00_slide_holder_clip.sc"
BODY = "Stage_X_Carriage"
CLIP_BODY = "Slide_Holder_Clip"
THUMBSCREWS_BODY = "Slide_Thumbscrews"

# 2x M3 mounting screw hole locations on Stage_X_Carriage flat top (Z=150.0, 58.0 mm spacing)
CLIP_MOUNT_HOLES = [(-34.0, 38.5), (24.0, 38.5)]


def _fin(cmds: List[SC.Cmd], auto: bool = True) -> None:
    cmds.append(SC.cmd("sketch.finish_auto_constrain" if auto else "sketch.finish"))


def _sawtooth_rack_pts(x0: float, x1: float, y_tip: float, y_root: float, y_back: float, pitch: float = 2.0) -> List[List[float]]:
    pts: List[List[float]] = []
    n = int(round((x1 - x0) / pitch))
    for i in range(n):
        xa = x0 + i * pitch
        pts.append([round(xa, 4), round(y_root, 4)])
        pts.append([round(xa + pitch * 0.5, 4), round(y_tip, 4)])
    pts.append([round(x1, 4), round(y_root, 4)])
    pts.append([round(x1, 4), round(y_back, 4)])
    pts.append([round(x0, 4), round(y_back, 4)])
    return pts


def _bezier(p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float], n: int = 14) -> List[Tuple[float, float]]:
    out = []
    for i in range(n + 1):
        t = i / n
        u = 1.0 - t
        out.append((u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0],
                    u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]))
    return out


def _tapered_band_rounded(pts: List[Tuple[float, float]], w0: float, w1: float, tip_segs: int = 6) -> List[List[float]]:
    left: List[Tuple[float, float]] = []
    right: List[Tuple[float, float]] = []
    n = len(pts) - 1
    for i, p in enumerate(pts):
        t = i / n
        hw = 0.5 * (w0 * (1.0 - t) + w1 * t)
        p_prev = pts[max(0, i - 1)]
        p_next = pts[min(n, i + 1)]
        tx, ty = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
        L = math.hypot(tx, ty)
        nx, ny = -ty / L, tx / L
        left.append((p[0] + hw * nx, p[1] + hw * ny))
        right.append((p[0] - hw * nx, p[1] - hw * ny))
    # Rounded semicircle tip at pts[-1]
    end = pts[-1]
    tx, ty = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
    base_ang = math.atan2(ty, tx)
    r_tip = 0.5 * w1
    tip: List[Tuple[float, float]] = []
    for k in range(1, tip_segs):
        a = base_ang + math.pi * 0.5 - math.pi * (k / tip_segs)
        tip.append((end[0] + r_tip * math.cos(a), end[1] + r_tip * math.sin(a)))
    loop = left + tip + list(reversed(right))
    return [[round(x, 4), round(y, 4)] for x, y in loop]


def _bar_rounded(p0: Tuple[float, float], p1: Tuple[float, float], w0: float, w1: float) -> List[List[float]]:
    return _tapered_band_rounded([p0, ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5), p1], w0, w1, tip_segs=6)


def _knurled_circle_pts(cx: float, cy: float, r_out: float, r_in: float, n_ribs: int = 16) -> List[List[float]]:
    pts: List[List[float]] = []
    step = 2.0 * math.pi / n_ribs
    for i in range(n_ribs):
        a0 = i * step
        for frac, r in ((0.0, r_in), (0.25, r_out), (0.65, r_out), (0.90, r_in)):
            a = a0 + frac * step
            pts.append([round(cx + r * math.cos(a), 4), round(cy + r * math.sin(a), 4)])
    return pts


def build_stage_x_commands(*, in_master: bool = False) -> List[SC.Cmd]:
    """Build `Stage_X_Carriage` with ZERO `type: "custom"` floating inline planes."""
    cmds: List[SC.Cmd] = [SC.cmd("file.new", name="Stage_X_Carriage")]

    # ------------------------------------------------------------------
    # Folder 1: Black Sliding X-Rail & End Cap (X=[-61, 76.5], Y=[33.5, 45.5], Z=[143, 150])
    # ------------------------------------------------------------------
    f_rail: List[str] = []

    def _r(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("construct.plane.offset", "sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                f_rail.append(nm)

    if in_master:
        # Attach directly to Stage_Y_Table's real +Z top face at Z=150.0 (unambiguous point pick)!
        _r(SC.cmd(
            "sketch.create",
            plane={"face": [0.0, -30.0, 150.0]},
            activate_part=False,
            project_edges=False,
            name="X_Rail_Profile_Sk",
        ))
    else:
        _r(SC.cmd("construct.plane.offset", base="XY", offset="150 mm", name="StageX_Top_Plane"))
        _r(SC.cmd("sketch.create", plane="StageX_Top_Plane", name="X_Rail_Profile_Sk"))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[-61.0, 33.5], p1=[76.5, 45.5]))
    _fin(cmds)
    _r(SC.cmd(
        "solid.extrude",
        distance="7 mm",
        direction="negative",
        operation="new",
        body_name=BODY,
        name="X_Rail_Ext",
    ))

    # Underside rack recess slot (X=[0, 74], Y=[33.5, 43.5], Z=[143.0, 147.5])
    # Sketched DIRECTLY on X_Rail_Ext's real -Z bottom face (normal [0,0,-1] -> local u=+X, v=-Y)!
    _r(SC.cmd(
        "sketch.create",
        plane={"face": [10.0, 39.5, 143.0]},
        project_edges=False,
        name="X_Rack_Slot_Sk",
    ))
    cmds.append(SC.cmd("sketch.rectangle.two_point", p0=[0.0, -43.5], p1=[74.0, -33.5]))
    _fin(cmds)
    _r(SC.cmd(
        "solid.extrude",
        distance="4.5 mm",
        direction="negative",  # -normal = +Z upward (Z=[143.0, 147.5])
        operation="cut",
        targets=[BODY],
        name="X_Rack_Slot_Cut",
    ))

    cmds.append(SC.group_timeline("Black Sliding X-Rail & End Cap", features=f_rail))

    # ------------------------------------------------------------------
    # Folder 2: Toothed X-Rack (chained directly onto rack slot ceiling face Z=147.5!)
    # ------------------------------------------------------------------
    f_rack: List[str] = []

    def _rk(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                f_rack.append(nm)

    # Sketched DIRECTLY on rack slot ceiling face Z=147.5 (normal [0,0,-1] -> local u=+X, v=-Y)!
    # Extrudes 4.25 mm along +normal (-Z) down to Z=143.25 and overlaps rear wall Y=43.5 by 0.1 mm!
    _rk(SC.cmd(
        "sketch.create",
        plane={"face": [37.0, 39.5, 147.5]},
        project_edges=False,
        name="Toothed_X_Rack_Sk",
    ))
    rack_pts_world = _sawtooth_rack_pts(1.0, 73.0, 35.5, 36.2, 43.6, pitch=2.0)
    cmds.append(SC.cmd("sketch.line", points=[[x, -y] for x, y in rack_pts_world], closed=True))
    _fin(cmds, auto=False)
    _rk(SC.cmd(
        "solid.extrude",
        distance="4.25 mm",
        direction="positive",  # +normal = -Z downward from Z=147.5 -> 143.25
        operation="join",
        targets=[BODY],
        name="Toothed_X_Rack_Ext",
    ))

    cmds.append(SC.group_timeline("Toothed X-Rack", features=f_rack))

    # ------------------------------------------------------------------
    # Folder 3: 2x M3 Clip / Module Mounting Holes on X-Rail Top (real top face Z=150.0!)
    # ------------------------------------------------------------------
    f_mnt: List[str] = []
    cmds.append(SC.cmd(
        "sketch.create",
        plane={"face": [70.0, 39.5, 150.0]},
        project_edges=False,
        name="X_Carriage_Mount_Holes_Sk",
    ))
    for hx, hy in CLIP_MOUNT_HOLES:
        cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="3.0 mm"))
    _fin(cmds)
    cmds.append(SC.cmd(
        "solid.extrude",
        distance="2.5 mm",
        direction="negative",
        operation="cut",
        targets=[BODY],
        name="X_Carriage_Mount_Holes_Cut",
    ))
    f_mnt.extend(["X_Carriage_Mount_Holes_Sk", "X_Carriage_Mount_Holes_Cut"])
    cmds.append(SC.group_timeline("Clip / Module Mounting Holes (2x M3)", features=f_mnt))

    cmds.append(SC.assign_appearance(bodies=[BODY], color=SC.COLOR_DARK_CHARCOAL))
    return cmds


def build_slide_clip_commands(*, in_master: bool = False) -> List[SC.Cmd]:
    """Build removable silver `Slide_Holder_Clip` + `Slide_Thumbscrews` with ZERO `type: "custom"` planes."""
    cmds: List[SC.Cmd] = [SC.cmd("file.new", name="Slide_Holder_Clip")]

    # ------------------------------------------------------------------
    # Folder 1: Silver Slide Holder Plate, Pivot Boss & Spring Finger (Z=[150.0, 157.0])
    # ------------------------------------------------------------------
    f_hold: List[str] = []

    def _h(c: SC.Cmd) -> None:
        cmds.append(c)
        if c["command"] in ("construct.plane.offset", "sketch.create", "solid.extrude", "solid.fillet", "solid.chamfer"):
            nm = c["params"].get("name")
            if nm:
                f_hold.append(nm)

    # 1a. L-shaped Slide Holder Plate resting at Z=[150.0, 152.8]
    if in_master:
        # Attach directly to Stage_X_Carriage's real +Z top face at [70.0, 39.5, 150.0] (outside Stage_Y -> 100% unambiguous!)
        _h(SC.cmd(
            "sketch.create",
            plane={"face": [70.0, 39.5, 150.0]},
            activate_part=False,
            project_edges=False,
            name="Slide_Holder_Plate_Sk",
        ))
    else:
        _h(SC.cmd("construct.plane.offset", base="XY", offset="150 mm", name="Clip_Base_Plane"))
        _h(SC.cmd("sketch.create", plane="Clip_Base_Plane", name="Slide_Holder_Plate_Sk"))
    cmds.append(SC.cmd("sketch.line", points=[
        [-56.0, -18.0],
        [-38.0, -18.0],
        [-38.0, 22.0],
        [35.0, 22.0],
        [35.0, 43.5],
        [-56.0, 43.5],
    ], closed=True))
    _fin(cmds)
    _h(SC.cmd(
        "solid.extrude",
        distance="2.8 mm",
        direction="positive",
        operation="new",
        body_name=CLIP_BODY,
        name="Slide_Holder_Plate_Ext",
    ))

    # 1b. Left Pivot Boss (d18 x 7 mm at (-47, -18), Z=[150, 157]) chained onto Plate top face Z=152.8 (-2.8 mm offset -> Z=150.0)!
    PIV = (-47.0, -18.0)
    _h(SC.cmd(
        "sketch.create",
        plane={"face": [-47.0, 0.0, 152.8]},
        offset="-2.8 mm",
        project_edges=False,
        name="Slide_Pivot_Boss_Sk",
    ))
    cmds.append(SC.cmd("sketch.circle.center", center=[PIV[0], PIV[1]], diameter="18.0 mm"))
    _fin(cmds)
    _h(SC.cmd(
        "solid.extrude",
        distance="7.0 mm",
        direction="positive",  # +Z upward (Z=[150.0, 157.0])
        operation="join",
        targets=[CLIP_BODY],
        name="Slide_Pivot_Boss_Ext",
    ))

    # 1c. Sweeping Curved Spring Slide Finger from (-47, -18) to (+6, -34) (Z=[150.0, 152.8]) directly on Plate top face Z=152.8!
    finger_pts = _tapered_band_rounded(_bezier(PIV, (-22.0, -29.5), (6.0, -34.0), 14), 9.0, 4.0)
    _h(SC.cmd(
        "sketch.create",
        plane={"face": [-47.0, 0.0, 152.8]},
        project_edges=False,
        name="Slide_Spring_Finger_Sk",
    ))
    cmds.append(SC.cmd("sketch.line", points=finger_pts, closed=True))
    _fin(cmds, auto=False)
    _h(SC.cmd(
        "solid.extrude",
        distance="2.8 mm",
        direction="negative",  # -Z downward (Z=[150.0, 152.8])
        operation="join",
        targets=[CLIP_BODY],
        name="Slide_Spring_Finger_Ext",
    ))

    # 1d. Left Release Lever Tab from (-47, -18) to (-66, -24) (Z=[150.0, 152.8]) directly on Plate top face Z=152.8!
    lever_pts = _bar_rounded(PIV, (-66.0, -24.0), 6.0, 4.0)
    _h(SC.cmd(
        "sketch.create",
        plane={"face": [-47.0, 0.0, 152.8]},
        project_edges=False,
        name="Slide_Release_Lever_Sk",
    ))
    cmds.append(SC.cmd("sketch.line", points=lever_pts, closed=True))
    _fin(cmds, auto=False)
    _h(SC.cmd(
        "solid.extrude",
        distance="2.8 mm",
        direction="negative",  # -Z downward (Z=[150.0, 152.8])
        operation="join",
        targets=[CLIP_BODY],
        name="Slide_Release_Lever_Ext",
    ))

    # 1e. 2x Matching M3 Clearance Holes through Slide Holder Plate (on real top face Z=152.8!)
    _h(SC.cmd(
        "sketch.create",
        plane={"face": [0.0, 35.0, 152.8]},
        project_edges=False,
        name="Slide_Clip_Clearance_Holes_Sk",
    ))
    if in_master:
        # Project the 2 live M3 hole circular rims directly from Stage_X_Carriage!
        cmds.append(SC.cmd(
            "sketch.project",
            refs=[
                {"edge": [CLIP_MOUNT_HOLES[0][0] + 1.5, CLIP_MOUNT_HOLES[0][1], 150.0], "body": BODY},
                {"edge": [CLIP_MOUNT_HOLES[1][0] + 1.5, CLIP_MOUNT_HOLES[1][1], 150.0], "body": BODY},
            ],
            construction=True,
            projection_link=True,
        ))
        cmds.append(SC.cmd("sketch.circle.center", center="p1", diameter=3.2))
        cmds.append(SC.cmd("sketch.circle.center", center="p2", diameter=3.2))
        cmds.append(SC.cmd("sketch.dimension", entities=["c3"], type="diameter", value="3.2 mm"))
        cmds.append(SC.cmd("sketch.constraint.equal", curves=["c3", "c4"]))
        _fin(cmds, auto=False)
    else:
        for hx, hy in CLIP_MOUNT_HOLES:
            cmds.append(SC.cmd("sketch.circle.center", center=[hx, hy], diameter="3.2 mm"))
        _fin(cmds)
    _h(SC.cmd(
        "solid.extrude",
        distance="3.0 mm",
        direction="negative",  # -Z downward through Z=[152.8, 149.8]
        operation="cut",
        targets=[CLIP_BODY],
        name="Slide_Clip_Clearance_Holes_Cut",
    ))

    # 1f. Pivot Boss Top Fillet R1.2 mm
    _h(SC.cmd(
        "solid.fillet",
        body=CLIP_BODY,
        radius="1.2 mm",
        fit="reduce",
        tangent_chain=False,
        edges=[[PIV[0] + 9.0, PIV[1], 157.0]],
        name="Pivot_Boss_Fillet_R1_2",
    ))
    cmds.append(SC.group_timeline("Slide Holder Clip & Spring Finger", features=f_hold))

    # ------------------------------------------------------------------
    # Folder 2: 2x Knurled Thumbscrews (Z=[152.8, 162.3], directly on Slide_Holder_Clip top face Z=152.8!)
    # ------------------------------------------------------------------
    f_ts: List[str] = []
    cmds.append(SC.cmd(
        "sketch.create",
        plane={"face": [0.0, 35.0, 152.8]},
        project_edges=False,
        name="Slide_Thumbscrews_Sk",
    ))
    # Project the 2 real clearance-hole rims on Slide_Holder_Clip top face for visual & associative reference!
    cmds.append(SC.cmd(
        "sketch.project",
        refs=[
            {"edge": [CLIP_MOUNT_HOLES[0][0] + 1.6, CLIP_MOUNT_HOLES[0][1], 152.8], "body": CLIP_BODY},
            {"edge": [CLIP_MOUNT_HOLES[1][0] + 1.6, CLIP_MOUNT_HOLES[1][1], 152.8], "body": CLIP_BODY},
        ],
        construction=True,
        projection_link=True,
    ))
    for hx, hy in CLIP_MOUNT_HOLES:
        cmds.append(SC.cmd("sketch.line", points=_knurled_circle_pts(hx, hy, 4.5, 4.05, 16), closed=True))
    _fin(cmds, auto=False)
    cmds.append(SC.cmd(
        "solid.extrude",
        distance="9.5 mm",
        direction="positive",
        operation="new",
        body_name=THUMBSCREWS_BODY,
        name="Slide_Thumbscrews_Ext",
    ))
    f_ts.extend(["Slide_Thumbscrews_Sk", "Slide_Thumbscrews_Ext"])
    cmds.append(SC.group_timeline("Slide Holder Thumbscrews (2x)", features=f_ts))

    cmds.append(SC.assign_appearance(bodies=[CLIP_BODY, THUMBSCREWS_BODY], color=SC.COLOR_CHROME_SILVER))
    return cmds


def _count_custom_planes(sc_path: Path) -> List[str]:
    with zipfile.ZipFile(sc_path) as zf:
        doc = json.loads(zf.read("document.json"))
    return [
        f.get("name", str(f.get("id")))
        for f in doc.get("features", [])
        if f.get("type") == "sketch" and (f.get("plane") or {}).get("type") == "custom"
    ]


def main() -> None:
    print(f"=== Building Native Tier-0 `{OUT_SC}` (Face-Chained, ZERO custom planes) ===")
    res = SC.run_script(build_stage_x_commands(in_master=False), save_file=OUT_SC, param_check="strict")
    bodies = res.get("bodies", [])
    cp_x = _count_custom_planes(OUT_SC)
    print(f"Saved {OUT_SC} OK! Bodies: {len(bodies)} | custom_planes={cp_x}")
    for b in bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        vol = b.get("volume_mm3") or b.get("volume") or 0.0
        print(f"  {b['name']:24s} closed={b['closed']} vol={vol:9.2f} X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")
    assert len(bodies) == 1 and bodies[0]["name"] == BODY and bodies[0]["closed"], f"Unexpected bodies: {bodies}"
    assert not cp_x, f"Found forbidden custom planes in Stage_X_Carriage: {cp_x}"
    ev_x = SC.eval_design(OUT_SC)
    errs_x = [t for t in ev_x.get("timeline", []) if t.get("error")]
    assert not errs_x, f"Timeline errors in Stage_X_Carriage: {errs_x}"

    print(f"=== Building Native Tier-0 `{CLIP_SC}` (Face-Chained, ZERO custom planes) ===")
    res_c = SC.run_script(build_slide_clip_commands(in_master=False), save_file=CLIP_SC, param_check="strict")
    cbodies = res_c.get("bodies", [])
    cp_c = _count_custom_planes(CLIP_SC)
    print(f"Saved {CLIP_SC} OK! Bodies: {len(cbodies)} | custom_planes={cp_c}")
    for b in cbodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        vol = b.get("volume_mm3") or b.get("volume") or 0.0
        print(f"  {b['name']:24s} closed={b['closed']} vol={vol:9.2f} X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")
    assert all(b["closed"] for b in cbodies), f"Unclosed clip body: {cbodies}"
    assert not cp_c, f"Found forbidden custom planes in Slide_Holder_Clip: {cp_c}"
    ev_c = SC.eval_design(CLIP_SC)
    errs_c = [t for t in ev_c.get("timeline", []) if t.get("error")]
    assert not errs_c, f"Timeline errors in Slide_Holder_Clip: {errs_c}"
    print("Stage_X_Carriage & Slide_Holder_Clip standalone builds: 0 errors, 0 custom planes — PASS!")


if __name__ == "__main__":
    main()
