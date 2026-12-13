"""Incremental SolidCraft update for ultra-simple, 100% straight-cut `1.50 mm` Shore 20A `Top_Gasket`.

Removes all 14 outer bolt tabs/slots by sizing `Top_Gasket` cleanly INSIDE the M3 bolt
fence (still fully covering `Top_SealRidge` with margin all around!) so:
  - ZERO bolt holes, ZERO U-slots, ZERO hole punch needed!
  - `Pumped Slide.sc` (1x3): plain 107.9 x 29.6 mm outer rectangle (`X = -15.6..+92.3`,
    `Y = -1.8..+27.8`), chamfered window, and two 4.5 x 4.5 mm square ports. All 14 M3
    screw shanks sit ~0.4 mm outside the gasket edges as a built-in self-alignment fence!
  - `Pumped Slide 2x2.sc` (2x2): simple clean cross silhouette (`±30.6 x ±27.9` center,
    `±56.0 x ±9.6` nozzle wings), chamfered window, and two 4.5 x 4.5 mm square ports.
    All 14 M3 screw shanks sit ~0.4 mm outside the gasket edges!
  - 100% of M3 bolt preload concentrates onto `Top_SealRidge` and the glass ends with zero
    inter-bolt silicone buckling and ZERO reprinting of `Bottom Half` or `Top Half`.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, List, Sequence

from antigravity_cad import sc_client as SC

REPO_ROOT = Path(__file__).resolve().parent.parent
SLIDE_1X3 = REPO_ROOT / "cad" / "Pumped Slide.sc"
SLIDE_2X2 = REPO_ROOT / "cad" / "Pumped Slide 2x2.sc"

COLOR_TOP_GASKET = [42, 188, 134]
TOP_GASKET_THICK = 1.50
PORT_SQ_SIZE = 4.50
WIN_CHAMFER = 2.25


def _hv(line_id: str, mode: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.horizontal_vertical", line=line_id, mode=mode)


def _hv_pts(p1: str, p2: str, mode: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.horizontal_vertical", points=[p1, p2], mode=mode)


def _equal(curves: Sequence[str]) -> SC.Cmd:
    return SC.cmd("sketch.constraint.equal", curves=list(curves))


def _dim(entities: Sequence[Any], value: str, dim_type: str = "distance") -> SC.Cmd:
    return SC.cmd("sketch.dimension", entities=list(entities), type=dim_type, value=value)


def _anchor_pt(pt_ref: str, x: float, y: float) -> List[SC.Cmd]:
    cmds: List[SC.Cmd] = []
    if abs(x) < 1e-6:
        cmds.append(_hv_pts(pt_ref, "origin", "vertical"))
    else:
        ent = [pt_ref, "origin"] if x < 0 else ["origin", pt_ref]
        cmds.append(_dim(ent, f"{abs(x):.4f} mm", "horizontal"))
    if abs(y) < 1e-6:
        cmds.append(_hv_pts(pt_ref, "origin", "horizontal"))
    else:
        ent = [pt_ref, "origin"] if y < 0 else ["origin", pt_ref]
        cmds.append(_dim(ent, f"{abs(y):.4f} mm", "vertical"))
    return cmds


def _rect_cmds(prefix: str, x0: float, y0: float, x1: float, y1: float) -> List[SC.Cmd]:
    ids = [f"{prefix}_b", f"{prefix}_r", f"{prefix}_t", f"{prefix}_l"]
    return [
        SC.cmd("sketch.line", points=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], closed=True, infer=False, ids=ids),
        _hv(ids[0], "horizontal"),
        _hv(ids[2], "horizontal"),
        _hv(ids[1], "vertical"),
        _hv(ids[3], "vertical"),
        _dim([ids[0]], f"{x1 - x0:.4f} mm", "distance"),
        _dim([ids[1]], f"{y1 - y0:.4f} mm", "distance"),
        *_anchor_pt(f"{ids[0]}.start", x0, y0),
    ]


def _chamfered_rect_cmds(prefix: str, x0: float, y0: float, x1: float, y1: float, c: float) -> List[SC.Cmd]:
    pts = [
        [x0 + c, y0], [x1 - c, y0], [x1, y0 + c], [x1, y1 - c],
        [x1 - c, y1], [x0 + c, y1], [x0, y1 - c], [x0, y0 + c],
    ]
    ids = [f"{prefix}_{i}" for i in range(8)]
    return [
        SC.cmd("sketch.line", points=pts, closed=True, infer=False, ids=ids),
        _hv(ids[0], "horizontal"),
        _hv(ids[4], "horizontal"),
        _hv(ids[2], "vertical"),
        _hv(ids[6], "vertical"),
        _equal([ids[0], ids[4]]),
        _equal([ids[2], ids[6]]),
        _equal([ids[1], ids[3], ids[5], ids[7]]),
        SC.cmd("sketch.constraint.parallel", a=ids[1], b=ids[5]),
        SC.cmd("sketch.constraint.parallel", a=ids[3], b=ids[7]),
        _dim([ids[0]], f"{(x1 - x0) - 2.0 * c:.4f} mm", "distance"),
        _dim([ids[2]], f"{(y1 - y0) - 2.0 * c:.4f} mm", "distance"),
        _dim([f"{ids[1]}.start", f"{ids[1]}.end"], f"{c:.4f} mm", "horizontal"),
        _dim([f"{ids[1]}.start", f"{ids[1]}.end"], f"{c:.4f} mm", "vertical"),
        *_anchor_pt(f"{ids[0]}.start", x0 + c, y0),
    ]


def _square_hole_cmds(prefix: str, cx: float, cy: float, size: float) -> List[SC.Cmd]:
    h = size / 2.0
    return _rect_cmds(prefix, cx - h, cy - h, cx + h, cy + h)


def _has_feature(sc_path: Path, name: str) -> bool:
    with zipfile.ZipFile(sc_path) as z:
        doc = json.loads(z.read("document.json"))
    return any(f.get("name") == name for f in doc.get("features", []))


def patch_1x3() -> None:
    print(f"Simplifying {SLIDE_1X3.name} Top_Gasket to clean inside-bolt-fence rectangle...")
    cmds: List[SC.Cmd] = []
    if _has_feature(SLIDE_1X3, "TopHalf_1p5mmGasket_Shift"):
        cmds.append(SC.cmd("timeline.delete", features=["TopHalf_1p5mmGasket_Shift"]))
    if _has_feature(SLIDE_1X3, "Top_Gasket_BoltSlots_Sk"):
        cmds.append(SC.cmd("timeline.delete", features=["Top_Gasket_BoltSlots_Sk"]))

    cmds.extend([
        SC.cmd("timeline.roll_to", feature="Top_Gasket_Ext"),
        SC.cmd("timeline.delete", features=["Top_Gasket_Sk"]),
        # Plain 107.9 x 29.6 mm rectangle fitting cleanly inside all 14 M3 screws!
        # Covers Top_SealRidge (-12.0..88.7 x -1.45..27.45) with solid margin all around.
        SC.cmd("sketch.create", plane="Top_Gasket_Plane", name="Top_Gasket_Sk"),
        *_rect_cmds("tg_out", -15.60, -1.80, 92.30, 27.80),
        *_chamfered_rect_cmds("tg_win", 8.00, 3.00, 68.70, 23.00, WIN_CHAMFER),
        *_square_hole_cmds("sq_noz_l", -6.00, 15.00, PORT_SQ_SIZE),
        *_square_hole_cmds("sq_noz_r", 82.70, 15.00, PORT_SQ_SIZE),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{TOP_GASKET_THICK:.2f} mm",
            direction="positive",
            operation="new",
            profiles=[{"point": [-13.5, 13.0]}],
            body_name="Top_Gasket",
            name="Top_Gasket_Ext",
        ),
        SC.cmd("timeline.roll_to", position="end"),
        SC.cmd(
            "solid.move",
            bodies=["Top Half"],
            translate=[0.0, 0.0, 1.0],
            name="TopHalf_1p5mmGasket_Shift",
        ),
        SC.assign_appearance(bodies=["Top_Gasket"], color=COLOR_TOP_GASKET),
    ])
    SC.run_script(cmds, in_file=SLIDE_1X3, save_file=SLIDE_1X3)
    ev = SC.eval_design(SLIDE_1X3)
    errs = ev.get("errors", [])
    print(f"  -> {SLIDE_1X3.name} saved! errors={len(errs)}")
    if errs:
        raise RuntimeError(f"Errors in {SLIDE_1X3.name}: {errs}")


def patch_2x2() -> None:
    print(f"Simplifying {SLIDE_2X2.name} Top_Gasket to clean inside-bolt-fence cross...")
    cmds: List[SC.Cmd] = []
    if _has_feature(SLIDE_2X2, "TopHalf_1p5mmGasket_Shift"):
        cmds.append(SC.cmd("timeline.delete", features=["TopHalf_1p5mmGasket_Shift"]))
    if _has_feature(SLIDE_2X2, "Top_Gasket_BoltSlots_Sk"):
        cmds.append(SC.cmd("timeline.delete", features=["Top_Gasket_BoltSlots_Sk"]))

    # Simple symmetric cross fitting cleanly inside all 14 M3 screws:
    # Center: X = ±30.60, Y = ±27.90 (clears ±32.50/±29.80 bolts, covers ±28.50/±27.40 ridge!)
    # Wings:  X = ±56.00, Y = ±9.60  (clears ±11.50 bolts, covers ±54.80/±5.90 ridge!)
    cmds.extend([
        SC.cmd("timeline.roll_to", feature="Top_Gasket_Ext"),
        SC.cmd("timeline.delete", features=["Top_Gasket_Sk"]),
        SC.cmd("sketch.create", plane="Mating_Top_Pln", name="Top_Gasket_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                [-30.60, -27.90], [30.60, -27.90], [30.60, -9.60], [56.00, -9.60],
                [56.00, 9.60], [30.60, 9.60], [30.60, 27.90], [-30.60, 27.90],
                [-30.60, 9.60], [-56.00, 9.60], [-56.00, -9.60], [-30.60, -9.60],
            ],
            closed=True,
            infer=False,
            ids=[f"tg2o_{i}" for i in range(12)],
        ),
        *[_hv(f"tg2o_{i}", "horizontal") for i in (0, 2, 4, 6, 8, 10)],
        *[_hv(f"tg2o_{i}", "vertical") for i in (1, 3, 5, 7, 9, 11)],
        _equal(["tg2o_0", "tg2o_6"]),
        _equal(["tg2o_3", "tg2o_9"]),
        _equal(["tg2o_1", "tg2o_5", "tg2o_7", "tg2o_11"]),
        _equal(["tg2o_2", "tg2o_4", "tg2o_8", "tg2o_10"]),
        _dim(["tg2o_0"], "61.2000 mm", "distance"),
        _dim(["tg2o_3"], "19.2000 mm", "distance"),
        _dim(["tg2o_1"], "18.3000 mm", "distance"),
        _dim(["tg2o_2"], "25.4000 mm", "distance"),
        _dim(["tg2o_0.start", "origin"], "30.6000 mm", "horizontal"),
        _dim(["tg2o_0.start", "origin"], "27.9000 mm", "vertical"),
        *_chamfered_rect_cmds("tg2_win", -21.40, -21.40, 21.40, 21.40, WIN_CHAMFER),
        *_square_hole_cmds("sq2_nl", -50.00, 0.00, PORT_SQ_SIZE),
        *_square_hole_cmds("sq2_nr", 50.00, 0.00, PORT_SQ_SIZE),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance=f"{TOP_GASKET_THICK:.4f} mm",
            direction="positive",
            operation="new",
            profiles=[{"point": [-40.0, 0.0]}],
            body_name="Top_Gasket",
            name="Top_Gasket_Ext",
        ),
        SC.cmd("timeline.roll_to", position="end"),
        SC.cmd(
            "solid.move",
            bodies=["Top Half"],
            translate=[0.0, 0.0, 1.0],
            name="TopHalf_1p5mmGasket_Shift",
        ),
        SC.assign_appearance(bodies=["Top_Gasket"], color=COLOR_TOP_GASKET),
    ])
    SC.run_script(cmds, in_file=SLIDE_2X2, save_file=SLIDE_2X2)
    ev = SC.eval_design(SLIDE_2X2)
    errs = ev.get("errors", [])
    print(f"  -> {SLIDE_2X2.name} saved! errors={len(errs)}")
    if errs:
        raise RuntimeError(f"Errors in {SLIDE_2X2.name}: {errs}")


if __name__ == "__main__":
    patch_1x3()
    patch_2x2()
