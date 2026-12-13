"""Incremental SolidCraft stiffening-rib upgrade for `Top Half` in `Pumped Slide.sc` and `Pumped Slide 2x2.sc`.

Adds integral zero-overhang transverse stiffening ribs (+Z on Top Half's flat top deck,
preserving 100% flat-bed printability on Top Half's underside and 100% 40x objective clearance):
  - `Pumped Slide.sc`: two 3.0 mm wide x 4.5 mm tall transverse beams (`Z = 4.0 -> 8.5 mm`,
    7.0 mm total depth -> 22x stiffer in cross-slide bending!) at `X = -0.60..+2.40` and
    `X = 74.30..77.30`, spanning `Y = -2.40..+28.40` with R1.0 mm rounded corners,
    R0.75 mm continuous 360-deg rolling root fillets, and 0.50 mm top chamfers.
  - `Pumped Slide 2x2.sc`: two 4.0 mm wide x 4.0 mm tall transverse beams (`Z = 9.29 -> 13.29 mm`,
    7.5 mm total depth) on the outer wing decks at `X = -44.5..-40.5` and `X = +40.5..+44.5`,
    spanning `Y = -13.5..+13.5` with R1.2 mm rounded corners, R0.80 mm continuous 360-deg
    rolling root fillets, and 0.50 mm top chamfers.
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


def _hv(line_id: str, mode: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.horizontal_vertical", line=line_id, mode=mode)


def _hv_pts(p1: str, p2: str, mode: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.horizontal_vertical", points=[p1, p2], mode=mode)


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


def _rounded_rect_cmds(
    prefix: str, x0: float, y0: float, x1: float, y1: float, fillet_r: float
) -> List[SC.Cmd]:
    ids = [f"{prefix}_b", f"{prefix}_r", f"{prefix}_t", f"{prefix}_l"]
    return [
        SC.cmd(
            "sketch.line",
            points=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            closed=True,
            infer=False,
            ids=ids,
        ),
        _hv(ids[0], "horizontal"),
        _hv(ids[2], "horizontal"),
        _hv(ids[1], "vertical"),
        _hv(ids[3], "vertical"),
        _dim([ids[0]], f"{x1 - x0:.4f} mm", "distance"),
        _dim([ids[1]], f"{y1 - y0:.4f} mm", "distance"),
        *_anchor_pt(f"{ids[0]}.start", x0, y0),
        SC.cmd(
            "sketch.fillet",
            points=[f"{ids[0]}.end", f"{ids[1]}.end", f"{ids[2]}.end", f"{ids[3]}.end"],
            radius=f"{fillet_r:.4f} mm",
        ),
    ]


def _has_feature(sc_path: Path, name: str) -> bool:
    with zipfile.ZipFile(sc_path) as z:
        doc = json.loads(z.read("document.json"))
    return any(f.get("name") == name for f in doc.get("features", []))


def patch_1x3_ribs() -> None:
    print(f"Adding Top Half stiffening ribs to {SLIDE_1X3.name}...")
    cmds: List[SC.Cmd] = []
    if _has_feature(SLIDE_1X3, "TopHalf_StiffRibs_Sk"):
        cmds.append(SC.cmd("timeline.delete", features=["TopHalf_StiffRibs_Chamfer", "TopHalf_StiffRibs_RootFillet", "TopHalf_StiffRibs_Sk"]))

    # Left rib: X = -0.60 .. +2.40 (w=3.0), Y = -2.40 .. +28.40 (L=30.8)
    # Right rib: X = 74.30 .. 77.30 (w=3.0), Y = -2.40 .. +28.40 (L=30.8)
    # Extruded +4.50 mm from Z = 4.00 -> Z = 8.50 mm (total beam depth 7.00 mm!)
    cmds.extend([
        SC.cmd("sketch.create", plane="TopHalf_LowDeck_Pln", name="TopHalf_StiffRibs_Sk"),
        *_rounded_rect_cmds("rib_l", -0.60, -2.40, 2.40, 28.40, 1.00),
        *_rounded_rect_cmds("rib_r", 74.30, -2.40, 77.30, 28.40, 1.00),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="4.50 mm",
            direction="positive",
            operation="join",
            targets=["Top Half"],
            name="TopHalf_StiffRibs_Ext",
        ),
        SC.fillet_edges(
            edges=[[2.40, 13.0, 4.00], [74.30, 13.0, 4.00]],
            radius=0.75,
            body="Top Half",
            tangent_chain=True,
            corner="rolling",
            name="TopHalf_StiffRibs_RootFillet",
        ),
        SC.chamfer_edges(
            edges=[[2.40, 13.0, 8.50], [74.30, 13.0, 8.50]],
            distance=0.50,
            body="Top Half",
            tangent_chain=True,
            name="TopHalf_StiffRibs_Chamfer",
        ),
    ])
    SC.run_script(cmds, in_file=SLIDE_1X3, save_file=SLIDE_1X3)
    ev = SC.eval_design(SLIDE_1X3)
    errs = ev.get("errors", [])
    print(f"  -> {SLIDE_1X3.name} saved! errors={len(errs)}")
    if errs:
        raise RuntimeError(f"Errors in {SLIDE_1X3.name}: {errs}")


def patch_2x2_ribs() -> None:
    print(f"Adding Top Half stiffening ribs to {SLIDE_2X2.name}...")
    cmds: List[SC.Cmd] = []
    if _has_feature(SLIDE_2X2, "TopHalf_StiffRibs_Sk"):
        cmds.append(SC.cmd("timeline.delete", features=["TopHalf_StiffRibs_Chamfer", "TopHalf_StiffRibs_RootFillet", "TopHalf_StiffRibs_Sk", "TopHalf_WingDeck_Pln"]))

    # Outer wing decks sit at Z = 9.2907 mm (TopHalf_Underside 5.7907 + 3.50)
    # Left rib: X = -44.50 .. -40.50 (w=4.0), Y = -13.50 .. +13.50 (L=27.0)
    # Right rib: X = +40.50 .. +44.50 (w=4.0), Y = -13.50 .. +13.50 (L=27.0)
    # Extruded +4.00 mm from Z = 9.2907 -> Z = 13.2907 mm (total beam depth 7.50 mm!)
    cmds.extend([
        SC.offset_plane("XY", "9.2907 mm", name="TopHalf_WingDeck_Pln"),
        SC.cmd("sketch.create", plane="TopHalf_WingDeck_Pln", name="TopHalf_StiffRibs_Sk"),
        *_rounded_rect_cmds("rib2_l", -44.50, -13.50, -40.50, 13.50, 1.20),
        *_rounded_rect_cmds("rib2_r", 40.50, -13.50, 44.50, 13.50, 1.20),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="4.00 mm",
            direction="positive",
            operation="join",
            targets=["Top Half"],
            name="TopHalf_StiffRibs_Ext",
        ),
        SC.fillet_edges(
            edges=[[-40.50, 0.0, 9.2907], [40.50, 0.0, 9.2907]],
            radius=0.80,
            body="Top Half",
            tangent_chain=True,
            corner="rolling",
            name="TopHalf_StiffRibs_RootFillet",
        ),
        SC.chamfer_edges(
            edges=[[-40.50, 0.0, 13.2907], [40.50, 0.0, 13.2907]],
            distance=0.50,
            body="Top Half",
            tangent_chain=True,
            name="TopHalf_StiffRibs_Chamfer",
        ),
    ])
    SC.run_script(cmds, in_file=SLIDE_2X2, save_file=SLIDE_2X2)
    ev = SC.eval_design(SLIDE_2X2)
    errs = ev.get("errors", [])
    print(f"  -> {SLIDE_2X2.name} saved! errors={len(errs)}")
    if errs:
        raise RuntimeError(f"Errors in {SLIDE_2X2.name}: {errs}")


if __name__ == "__main__":
    patch_1x3_ribs()
    patch_2x2_ribs()
