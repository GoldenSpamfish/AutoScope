"""Incremental SolidCraft upgrade for tighter, drip-free barbed nozzles in `Pumped Slide 2x2.sc`.

Bumps the 3.0 mm ID silicone hose barb profile by +0.30 mm OD (from 3.2/4.0 mm -> 3.5/4.3 mm)
and refines the barb underside ramp to 31.6 deg for crisper watertight FDM concentric rings,
while keeping the Ø5.40 mm base collar identical so `Nozzle_BaseFillets_R15` and stiffening
rib clearances stay 100% intact:
  - Bore ID:       1.80 mm (r = 0.90 mm -> 0.85 mm solid 2-perimeter min wall at valleys!)
  - Tip nose OD:   3.05 mm (r = 1.525 mm)
  - Shank/valley:  3.50 mm (r = 1.75 mm, +0.50 mm interference seal in 3.0 mm ID hose)
  - Barb peak OD:  4.30 mm (r = 2.15 mm, +1.30 mm positive retention)
  - Base collar:   5.40 mm (r = 2.70 mm, exact 45-deg bevel to shank)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Sequence

from antigravity_cad import sc_client as SC

REPO_ROOT = Path(__file__).resolve().parent.parent
SLIDE_2X2 = REPO_ROOT / "cad" / "Pumped Slide 2x2.sc"


def _hv(line_id: str, mode: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.horizontal_vertical", line=line_id, mode=mode)


def _collinear(a: str, b: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.collinear", a=a, b=b)


def _equal(curves: Sequence[str]) -> SC.Cmd:
    return SC.cmd("sketch.constraint.equal", curves=list(curves))


def _dim(entities: Sequence[Any], value: str, dim_type: str = "distance") -> SC.Cmd:
    return SC.cmd("sketch.dimension", entities=list(entities), type=dim_type, value=value)


def _nozzle_sketch_cmds(sk_name: str, ax_x: float, prefix: str) -> List[SC.Cmd]:
    """Build a 0-DOF, 0-Fix revolved half-section on XZ plane (u = +X, v = -Z).
    Revolves on the +X side of `ax_x` (`u = ax_x + r`)."""
    r_bore = 0.90
    r_base = 2.70
    r_shank = 1.75
    r_barb = 2.15
    r_tip = 1.525

    z0 = 7.7907
    z1 = 11.0907         # base collar top (+3.30 mm from z0, 1.80 mm above Z=9.2907 deck)
    z2 = z1 + 0.95       # 45° bevel to shank (dr=0.95)
    z3 = z2 + 0.55       # root shank flat
    # 3 barbs: ramp 0.65 (31.6°), crest 0.30, taper 2.00 (11.3°), valley 0.40
    z4 = z3 + 0.65
    z5 = z4 + 0.30
    z6 = z5 + 2.00
    z7 = z6 + 0.40

    z8 = z7 + 0.65
    z9 = z8 + 0.30
    z10 = z9 + 2.00
    z11 = z10 + 0.40

    z12 = z11 + 0.65
    z13 = z12 + 0.30
    z14 = z13 + 2.35     # nose cone taper (dr=0.625 -> 14.9°), total top Z = 22.6407

    def pt(r: float, zv: float) -> List[float]:
        return [round(ax_x + r, 4), round(-zv, 4)]

    pts = [
        pt(r_bore, z0),    # 0: bottom flat (H) -> (r_base, z0)
        pt(r_base, z0),    # 1: base collar vert (V) -> (r_base, z1)
        pt(r_base, z1),    # 2: base 45° bevel -> (r_shank, z2)
        pt(r_shank, z2),   # 3: root shank (V) -> (r_shank, z3)
        pt(r_shank, z3),   # 4: barb1 ramp -> (r_barb, z4)
        pt(r_barb, z4),    # 5: barb1 crest (V) -> (r_barb, z5)
        pt(r_barb, z5),    # 6: barb1 taper -> (r_shank, z6)
        pt(r_shank, z6),   # 7: valley1 (V) -> (r_shank, z7)
        pt(r_shank, z7),   # 8: barb2 ramp -> (r_barb, z8)
        pt(r_barb, z8),    # 9: barb2 crest (V) -> (r_barb, z9)
        pt(r_barb, z9),    # 10: barb2 taper -> (r_shank, z10)
        pt(r_shank, z10),  # 11: valley2 (V) -> (r_shank, z11)
        pt(r_shank, z11),  # 12: barb3 ramp -> (r_barb, z12)
        pt(r_barb, z12),   # 13: barb3 crest (V) -> (r_barb, z13)
        pt(r_barb, z13),   # 14: nose cone -> (r_tip, z14)
        pt(r_tip, z14),    # 15: top tip flat (H) -> (r_bore, z14)
        pt(r_bore, z14),   # 16: inner bore wall (V) -> back to 0
    ]
    ids = [f"l{i}" for i in range(1, 18)]
    # l1=bot, l2=col(base collar!), l3=bev, l4=root, l5=r1, l6=c1, l7=t1, l8=v1,
    # l9=r2, l10=c2, l11=t2, l12=v2, l13=r3, l14=c3, l15=nose, l16=top, l17=bore
    v_ids = ["l2", "l4", "l6", "l8", "l10", "l12", "l14", "l17"]
    h_ids = ["l1", "l16"]

    bore_x = ax_x + r_bore
    x_ent = ["l17", "origin"] if bore_x < 0 else ["origin", "l17"]

    return [
        SC.cmd("sketch.edit", sketch=sk_name),
        SC.cmd("sketch.delete", entities=[f"l{i}" for i in range(1, 18)]),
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
        _dim(["l3.start", "l3.end"], "0.9500 mm", "vertical"),
        _dim(["l4"], "0.5500 mm", "distance"),
        _dim(["l5.start", "l5.end"], "0.6500 mm", "vertical"),
        _dim(["l6"], "0.3000 mm", "distance"),
        _dim(["l7.start", "l7.end"], "2.0000 mm", "vertical"),
        _dim(["l8"], "0.4000 mm", "distance"),
        _dim(["l15.start", "l15.end"], "2.3500 mm", "vertical"),
        SC.cmd("sketch.finish"),
    ]


def main() -> None:
    print(f"Tightening barbed nozzles in {SLIDE_2X2.name} in-place via sketch.edit (+0.30 mm OD -> 3.5/4.3 mm)...")
    cmds: List[SC.Cmd] = [
        *_nozzle_sketch_cmds("Nozzle_Left_Sk", -50.0, "nl"),
        *_nozzle_sketch_cmds("Nozzle_Right_Sk", 50.0, "nr"),
    ]
    SC.run_script(cmds, in_file=SLIDE_2X2, save_file=SLIDE_2X2)
    ev = SC.eval_design(SLIDE_2X2)
    errs = ev.get("errors", [])
    print(f"Saved {SLIDE_2X2.name}! errors={len(errs)}, bodies={[b['name'] for b in ev.get('bodies', [])]}")
    if errs:
        raise RuntimeError(f"Errors in {SLIDE_2X2.name}: {errs}")


if __name__ == "__main__":
    main()
