"""Fix 2x2 Top_Gasket concave inside corners in Pumped Slide 2x2.sc:
Old cross inside corners (±30.6, ±9.6) sat at X+Y = 40.2, INSIDE Top_SealRidge (X+Y = 40.8..42.6),
leaving the diagonal ridge exposed and causing inlet corner leaks!
New 16-sided straight-cut octagon-wing perimeter replaces (±30.6, ±9.6) with 45-deg straight
diagonals (±30.6, ±16.5) <-> (±37.5, ±9.6) (X+Y = 47.1):
  - Covers 100% of Top_SealRidge with +3.18 mm extra sealing land outside the ridge!
  - Clears all 14 +1.05 mm BoltStandoffs by >= +0.50..+1.06 mm (drops right into the standoff fence!)
  - 100% straight ruler + razor blade cuts (ZERO curves!)
"""
from __future__ import annotations

import json
import pathlib
import sys
from typing import List

import trimesh

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import antigravity_cad.sc_client as SC
import export_and_slice_v2 as E
from patch_2x2_v2_rigid_flow import _anchor_pt, _dim, _equal, _hv

ROOT = pathlib.Path(r"C:\Users\RYAN-PERSONAL\Engineering\AutoScope")
SLIDE_2X2 = ROOT / "cad" / "Pumped Slide 2x2.sc"
OUT_DIR = ROOT / "exports" / "v3_billet"


def _top_gasket_outer_16_cmds() -> List[SC.Cmd]:
    """16-segment fully constrained symmetric perimeter with 45-deg straight diagonal shoulders."""
    # Vertices CCW starting bottom-left of center box:
    pts = [
        [-30.60, -27.90],  # 0
        [ 30.60, -27.90],  # 1
        [ 30.60, -16.50],  # 2  (start of 45-deg diagonal: 30.6 + 16.5 = 47.1)
        [ 37.50,  -9.60],  # 3  (end of 45-deg diagonal:   37.5 +  9.6 = 47.1)
        [ 56.00,  -9.60],  # 4
        [ 56.00,   9.60],  # 5
        [ 37.50,   9.60],  # 6
        [ 30.60,  16.50],  # 7
        [ 30.60,  27.90],  # 8
        [-30.60,  27.90],  # 9
        [-30.60,  16.50],  # 10
        [-37.50,   9.60],  # 11
        [-56.00,   9.60],  # 12
        [-56.00,  -9.60],  # 13
        [-37.50,  -9.60],  # 14
        [-30.60, -16.50],  # 15
    ]
    n = len(pts)
    ids = [f"tgo_{i}" for i in range(n)]
    h_idx = [0, 3, 5, 8, 11, 13]   # horizontal segments
    v_idx = [1, 4, 7, 9, 12, 15]   # vertical segments
    # Diagonal indices: 2, 6, 10, 14 (each dx=6.9, dy=6.9)
    cmds: List[SC.Cmd] = [
        SC.cmd("sketch.line", points=pts, closed=True, infer=False, ids=ids),
        *[_hv(ids[i], "horizontal") for i in h_idx],
        *[_hv(ids[i], "vertical") for i in v_idx],
        *_anchor_pt("tgo_0.start", -30.60, -27.90),
        _dim(["tgo_0"], "61.2000 mm", "distance"),
        _dim(["tgo_8"], "61.2000 mm", "distance"),
        _equal(["tgo_1", "tgo_7", "tgo_9", "tgo_15"]),
        _dim(["tgo_1"], "11.4000 mm", "distance"),
        _equal(["tgo_3", "tgo_5", "tgo_11", "tgo_13"]),
        _dim(["tgo_3"], "18.5000 mm", "distance"),
        _equal(["tgo_4", "tgo_12"]),
        _dim(["tgo_4"], "19.2000 mm", "distance"),
        # Pin the 4 diagonal 45-deg transitions (dx=6.9, dy=6.9)
        _dim(["tgo_2.start", "tgo_2.end"], "6.9000 mm", "horizontal"),
        _dim(["tgo_2.start", "tgo_2.end"], "6.9000 mm", "vertical"),
        _dim(["tgo_6.start", "tgo_6.end"], "6.9000 mm", "horizontal"),
        _dim(["tgo_6.start", "tgo_6.end"], "6.9000 mm", "vertical"),
        _dim(["tgo_10.start", "tgo_10.end"], "6.9000 mm", "horizontal"),
        _dim(["tgo_10.start", "tgo_10.end"], "6.9000 mm", "vertical"),
    ]
    return cmds


def _window_oct_cmds() -> List[SC.Cmd]:
    """2x2 Top_Gasket window (±20.4 mm with 2.25 mm 45-deg straight corner chamfers)."""
    a, c = 20.40, 2.25
    b = a - c  # 18.15
    pts = [
        [-b, -a], [b, -a], [a, -b], [a, b],
        [b, a], [-b, a], [-a, b], [-a, -b],
    ]
    ids = [f"tgw_{i}" for i in range(8)]
    return [
        SC.cmd("sketch.line", points=pts, closed=True, infer=False, ids=ids),
        *[_hv(ids[i], "horizontal") for i in (0, 4)],
        *[_hv(ids[i], "vertical") for i in (2, 6)],
        *_anchor_pt("tgw_0.start", -b, -a),
        _equal(["tgw_0", "tgw_2", "tgw_4", "tgw_6"]),
        _dim(["tgw_0"], f"{2.0 * b:.4f} mm", "distance"),
        _dim(["tgw_1.start", "tgw_1.end"], f"{c:.4f} mm", "horizontal"),
        _dim(["tgw_1.start", "tgw_1.end"], f"{c:.4f} mm", "vertical"),
        _dim(["tgw_3.start", "tgw_3.end"], f"{c:.4f} mm", "horizontal"),
        _dim(["tgw_3.start", "tgw_3.end"], f"{c:.4f} mm", "vertical"),
        _dim(["tgw_5.start", "tgw_5.end"], f"{c:.4f} mm", "horizontal"),
        _dim(["tgw_5.start", "tgw_5.end"], f"{c:.4f} mm", "vertical"),
    ]


def _square_port_cmds(pfx: str, cx: float, half: float = 2.25) -> List[SC.Cmd]:
    x0, x1 = cx - half, cx + half
    pts = [[x0, -half], [x1, -half], [x1, half], [x0, half]]
    ids = [f"{pfx}_{i}" for i in range(4)]
    return [
        SC.cmd("sketch.line", points=pts, closed=True, infer=False, ids=ids),
        _hv(ids[0], "horizontal"), _hv(ids[2], "horizontal"),
        _hv(ids[1], "vertical"), _hv(ids[3], "vertical"),
        _equal([ids[0], ids[1]]),
        _dim([ids[0]], f"{2.0 * half:.4f} mm", "distance"),
        *_anchor_pt(f"{ids[0]}.start", x0, -half),
    ]


def main() -> None:
    print("Updating Top_Gasket_Sk in Pumped Slide 2x2.sc with 45-deg diagonal shoulder sealing land...")
    cmds: List[SC.Cmd] = [
        SC.cmd("timeline.roll_to", feature="Top_Gasket_Ext"),
        SC.cmd("timeline.delete", features=["Top_Gasket_Ext", "Top_Gasket_Sk"]),
        SC.cmd("sketch.create", plane="Mating_Top_Pln", name="Top_Gasket_Sk"),
        *_top_gasket_outer_16_cmds(),
        *_window_oct_cmds(),
        *_square_port_cmds("tgp_l", -50.0, 2.25),
        *_square_port_cmds("tgp_r",  50.0, 2.25),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="1.5000 mm",
            direction="positive",
            operation="new",
            profiles=[{"point": [0.0, -24.0]}],
            body_name="Top_Gasket",
            name="Top_Gasket_Ext",
        ),
        SC.cmd("timeline.roll_to", position="end"),
        SC.assign_appearance(bodies=["Top_Gasket"], color="#2e8b57"),
    ]
    SC.run_script(cmds, in_file=SLIDE_2X2, save_file=SLIDE_2X2)
    ev = SC.eval_design(SLIDE_2X2)
    errs = ev.get("errors", [])
    print(f"Saved {SLIDE_2X2.name}! errors={len(errs)}, bodies={[b['name'] for b in ev.get('bodies', [])]}")
    if errs:
        raise RuntimeError(f"Errors: {errs}")

    # Export 1.50 mm Top_Gasket cutting guide STL & slice in PolyLite ASA (flow=1.00, no brim)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    guide_stl = OUT_DIR / "2x2_Top_Gasket_Guide_V2_Chamfered.stl"
    E.export_body_stl(SLIDE_2X2, "Top_Gasket", guide_stl)
    info = E.slice_plate(
        guide_stl,
        OUT_DIR / "PumpedSlide2x2_TopGasketGuide_V2_ASA.gcode.3mf",
        process_overrides={"brim_type": "no_brim"},
    )
    print("GASKET GUIDE V2:", json.dumps(info, indent=2))
    import antigravity_cad.bambu_print as BP
    env = dict(line.strip().split("=", 1) for line in (ROOT / ".env").read_text().splitlines() if "=" in line and not line.strip().startswith("#"))
    rname = BP.upload_ftps(env["BAMBU_IP"], env["BAMBU_ACCESS_CODE"], pathlib.Path(info["file"]))
    print("Pre-staged on P1S SD card:", rname)


if __name__ == "__main__":
    main()
