"""Upgrade Pumped Slide 2x2.sc to V3 Monolithic 5.5 mm Billet Top Half:
- Uniform 5.50 mm thick monolithic Top Half (11.4x stiffer, zero protruding ribs!)
- Sculpted lofted deep funnel (±21.4 R4 -> ±29.0 x ±25.8 R6, 32° L/R / 48° F/R) hugging the 22.5° turret cone
- 14 flush Ø6.20 x 3.20 mm M3 SHCS counterbores (leaves 2.30 mm ASA under heads -> reuses M3x8 screws)
- Keeps Bottom Half V2 upgrades: +1.05 mm compression-limiter bolt standoffs, 2.00 mm deep diffusers,
  widened 7.0 mm Middle_Gasket mouth, and aggressive 3.55 / 4.50 mm barbed nozzles (fully constrained sketches).
"""
from __future__ import annotations

import json
import pathlib
import zipfile
from typing import List

import antigravity_cad.sc_client as SC
from patch_2x2_v2_rigid_flow import _circle_cmds, _collinear, _dim, _equal, _hv, _rect_cmds

ROOT = pathlib.Path(r"C:\Users\RYAN-PERSONAL\Engineering\AutoScope")
SLIDE_2X2 = ROOT / "cad" / "Pumped Slide 2x2.sc"


def _has_feature(sc_path: pathlib.Path, name: str) -> bool:
    with zipfile.ZipFile(sc_path) as z:
        doc = json.loads(z.read("document.json"))
    return any(f.get("name") == name for f in doc.get("features", []))


def _upright_aggressive_nozzle_cmds(sk_name: str, ax_x: float) -> List[SC.Cmd]:
    """Fully constrained upright aggressive 3.55/4.50 mm nozzle on XZ plane (v = -Z!), shifted +2.0 mm for 5.5 mm slab."""
    r_bore = 0.90
    r_base = 2.70
    r_shank = 1.775
    r_barb = 2.25
    r_tip = 1.50

    z0 = 9.7907       # embeds 1.50 mm inside 5.50 mm slab (top at 11.2907)
    z1 = 13.0907      # 1.80 mm base collar above 11.2907 for crisp R1.5 base fillet
    z2 = z1 + 0.925
    z3 = z2 + 0.575
    z4 = z3 + 0.60
    z5 = z4 + 0.30
    z6 = z5 + 2.00
    z7 = z6 + 0.40
    z8 = z7 + 0.60
    z9 = z8 + 0.30
    z10 = z9 + 2.00
    z11 = z10 + 0.40
    z12 = z11 + 0.60
    z13 = z12 + 0.30
    z14 = z13 + 2.40

    def pt(r: float, zv: float) -> List[float]:
        return [round(ax_x + r, 4), round(-zv, 4)]

    pts = [
        pt(r_bore, z0), pt(r_base, z0), pt(r_base, z1), pt(r_shank, z2), pt(r_shank, z3),
        pt(r_barb, z4), pt(r_barb, z5), pt(r_shank, z6), pt(r_shank, z7),
        pt(r_barb, z8), pt(r_barb, z9), pt(r_shank, z10), pt(r_shank, z11),
        pt(r_barb, z12), pt(r_barb, z13), pt(r_tip, z14), pt(r_bore, z14),
    ]
    ids = [f"l{i}" for i in range(1, 18)]
    v_ids = ["l2", "l4", "l6", "l8", "l10", "l12", "l14", "l17"]
    h_ids = ["l1", "l16"]
    bore_x = ax_x + r_bore
    x_ent = ["l17", "origin"] if bore_x < 0 else ["origin", "l17"]

    return [
        SC.cmd("sketch.edit", sketch=sk_name),
        SC.cmd("sketch.delete", entities=ids),
        SC.cmd("sketch.line", points=pts, closed=True, infer=False, ids=ids),
        *[_hv(lid, "vertical") for lid in v_ids],
        *[_hv(lid, "horizontal") for lid in h_ids],
        _dim(x_ent, f"{abs(bore_x):.4f} mm", "horizontal"),
        _dim(["l1", "origin"], f"{z0:.4f} mm", "vertical"),
        _dim(["l1"], f"{r_base - r_bore:.4f} mm", "distance"),
        _dim(["l16"], f"{r_tip - r_bore:.4f} mm", "distance"),
        _collinear("l4", "l8"),
        _collinear("l4", "l12"),
        _collinear("l6", "l10"),
        _collinear("l6", "l14"),
        _dim(["l17", "l4"], f"{r_shank - r_bore:.4f} mm", "horizontal"),
        _dim(["l17", "l6"], f"{r_barb - r_bore:.4f} mm", "horizontal"),
        _equal(["l6", "l10", "l14"]),
        _equal(["l8", "l12"]),
        _equal(["l5", "l9", "l13"]),
        _equal(["l7", "l11"]),
        _dim(["l2"], "3.3000 mm", "distance"),
        _dim(["l3.start", "l3.end"], "0.9250 mm", "vertical"),
        _dim(["l4"], "0.5750 mm", "distance"),
        _dim(["l5.start", "l5.end"], "0.6000 mm", "vertical"),
        _dim(["l6"], "0.3000 mm", "distance"),
        _dim(["l7.start", "l7.end"], "2.0000 mm", "vertical"),
        _dim(["l8"], "0.4000 mm", "distance"),
        _dim(["l15.start", "l15.end"], "2.4000 mm", "vertical"),
        SC.cmd("sketch.finish"),
    ]


def main() -> None:
    print(f"Upgrading {SLIDE_2X2.name} to V3 5.5 mm monolithic deep-funnel + 14 flush M3 counterbores...")
    to_delete = [
        "TopHalf_1p5mmGasket_Shift",
        "TopHalf_TopPerim_Chf",
        "TopHalf_M3CBores_Cut", "TopHalf_M3CBores_Sk", "TopHalf_CBoreFloor_Pln",
        "TopHalf_DeepFunnel_Loft", "TopHalf_FunnelTop_Sk", "TopHalf_FunnelTop_Pln",
        "TopHalf_FunnelBot_Sk", "TopHalf_FunnelBot_Pln",
        "TopHalf_BoxFrame_Chamfer", "TopHalf_BoxFrame_RootFillet", "TopHalf_BoxFrame_Ext", "TopHalf_BoxFrame_Sk",
        "TopHalf_StiffRibs_Chamfer", "TopHalf_StiffRibs_RootFillet", "TopHalf_StiffRibs_Ext", "TopHalf_StiffRibs_Sk", "TopHalf_WingDeck_Pln",
        "Chamfer1", "Fillet2", "Fillet1",
        "Nozzle_BaseFillets_R15",
        "TopHalf_40xWindowFunnel_Chf",
        "TopHalf_40xDeck_Cut", "TopHalf_40xDeck_Sk", "TopHalf_LowDeck_Pln",
    ]
    existing_del = [fn for fn in to_delete if _has_feature(SLIDE_2X2, fn)]

    bolts14 = [
        (-26.0, -29.8), (0.0, -29.8), (26.0, -29.8),
        (-26.0,  29.8), (0.0,  29.8), (26.0,  29.8),
        (-32.5, -21.5), (-32.5, 21.5), (32.5, -21.5), (32.5, 21.5),
        (-51.5, -11.5), (-51.5, 11.5), (51.5, -11.5), (51.5, 11.5),
    ]

    cmds: List[SC.Cmd] = []
    if existing_del:
        cmds.append(SC.cmd("timeline.delete", features=existing_del))

    cmds.extend([
        SC.cmd("timeline.edit", feature="TopHalf_Body_Ext", set={"extent.distance": "5.5000 mm"}),
        SC.cmd("timeline.edit", feature="TopHalf_Window_Cut", set={"extent.distance": "7.0000 mm"}),
        SC.cmd("timeline.edit", feature="TopHalf_Holes_Cut", set={"extent.distance": "7.0000 mm"}),
        *_upright_aggressive_nozzle_cmds("Nozzle_Left_Sk", -50.0),
        *_upright_aggressive_nozzle_cmds("Nozzle_Right_Sk", 50.0),
        SC.fillet_edges(
            edges=[[-50.0, 2.7, 11.2907], [50.0, 2.7, 11.2907]],
            radius=1.50,
            body="Top Half",
            name="Nozzle_BaseFillets_R15",
        ),
        # Sculpted deep lofted funnel: 0.60 mm straight lip -> 32° L/R & 48° F/R slope to Z=11.2907
        SC.offset_plane("XY", "6.3907 mm", name="TopHalf_FunnelBot_Pln"),
        SC.cmd("sketch.create", plane="TopHalf_FunnelBot_Pln", name="TopHalf_FunnelBot_Sk"),
        *_rect_cmds("fb", -21.40, -21.40, 21.40, 21.40, fillet_r=4.0),
        SC.cmd("sketch.finish"),
        SC.offset_plane("XY", "11.3500 mm", name="TopHalf_FunnelTop_Pln"),
        SC.cmd("sketch.create", plane="TopHalf_FunnelTop_Pln", name="TopHalf_FunnelTop_Sk"),
        *_rect_cmds("ft", -29.00, -25.80, 29.00, 25.80, fillet_r=6.0),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.loft",
            sections=[{"sketch": "TopHalf_FunnelBot_Sk"}, {"sketch": "TopHalf_FunnelTop_Sk"}],
            operation="cut",
            targets=["Top Half"],
            name="TopHalf_DeepFunnel_Loft",
        ),
        # 14 Flush M3 SHCS counterbores (Ø6.20 mm, floor at Z=8.0907 -> 3.20 mm deep, 2.30 mm solid ASA floor)
        SC.offset_plane("XY", "8.0907 mm", name="TopHalf_CBoreFloor_Pln"),
        SC.cmd("sketch.create", plane="TopHalf_CBoreFloor_Pln", name="TopHalf_M3CBores_Sk"),
        *[c for i, (bx, by) in enumerate(bolts14) for c in _circle_cmds(f"cb_{i+1}", bx, by, 3.10)],
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="4.0000 mm",
            direction="positive",
            operation="cut",
            targets=["Top Half"],
            name="TopHalf_M3CBores_Cut",
        ),
        SC.chamfer_edges(
            edges=[[0.0, 33.8, 11.2907]],
            distance=0.50,
            body="Top Half",
            tangent_chain=True,
            name="TopHalf_TopPerim_Chf",
        ),
        SC.cmd(
            "solid.move",
            bodies=["Top Half"],
            translate=[0.0, 0.0, 0.55],
            name="TopHalf_1p5mmGasket_Shift",
        ),
    ])

    SC.run_script(cmds, in_file=SLIDE_2X2, save_file=SLIDE_2X2)
    ev = SC.eval_design(SLIDE_2X2)
    errs = ev.get("errors", [])
    print(f"Saved {SLIDE_2X2.name}! errors={len(errs)}, bodies={[b['name'] for b in ev.get('bodies', [])]}")
    if errs:
        raise RuntimeError(f"Errors: {errs}")


if __name__ == "__main__":
    main()
