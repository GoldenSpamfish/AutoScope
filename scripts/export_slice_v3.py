"""Export, verify, and slice Pumped Slide 2x2 V3 Billet Plate A (Bottom Half + 5.5mm Monolithic Top Half + Widened 7mm Middle Gasket Guide) in PolyLite ASA (flow_ratio=1.00, 0.20mm Actual, Textured PEI Plate, no brim)."""
from __future__ import annotations

import json
import pathlib
import sys

import trimesh

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import export_and_slice_v2 as E

OUT_DIR = E.ROOT / "exports" / "v3_billet"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Exporting V3 STLs...")
    bot = E.export_body_stl(E.SLIDE_2X2, "Bottom Half", OUT_DIR / "2x2_Bottom_Half_V3.stl")
    top = E.export_body_stl(E.SLIDE_2X2, "Top Half", OUT_DIR / "2x2_Top_Half_V3_Billet.stl")
    mg = E.export_body_stl(E.SLIDE_2X2, "Middle_Gasket_Front", OUT_DIR / "2x2_Middle_Gasket_Guide_V3.stl", scale_z=2.4)

    def place(m: trimesh.Trimesh, cx: float, cy: float) -> trimesh.Trimesh:
        c = m.copy()
        b = c.bounds
        c.apply_translation([cx - 0.5 * (b[0][0] + b[1][0]), cy - 0.5 * (b[0][1] + b[1][1]), -b[0][2]])
        return c

    plate_mesh = trimesh.util.concatenate([
        place(bot, 0.0, -48.0),
        place(top, 0.0, 40.0),
        place(mg, 0.0, 98.0),
    ])
    plate_stl = OUT_DIR / "PlateA_PumpedSlide2x2_V3_Billet.stl"
    plate_mesh.export(plate_stl)

    print("2. Slicing Plate A V3 (PolyLite ASA, flow=1.00, 0.20mm Actual, Textured PEI Plate, no brim)...")
    info = E.slice_plate(
        plate_stl,
        OUT_DIR / "PumpedSlide2x2_V3_Billet_ASA.gcode.3mf",
        process_overrides={"brim_type": "no_brim"},
    )
    print("PLATE A V3:", json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
