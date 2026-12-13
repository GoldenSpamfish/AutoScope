"""Export and slice Pumped Slide 2x2 V4 Leak-Proof Billet Plate:
- Bottom Half V4 (0.75mm bolt standoffs, 0.40mm Top_SealRidge, 2.35mm glass pocket, 18 M3 taps, 2.0mm deep diffusers)
- Top Half V4 (5.5mm monolithic billet, 32°/48° carousel funnel, 18 flush Ø6.0mm counterbores, 3.55/4.50mm barbs)
- Top_Gasket V4 Cutting Guide (1.5mm sturdy guide w/ smooth R8.0mm curved shoulders & Ø6.0mm ports)
- Middle_Gasket V4 Cutting Guide (1.2mm sturdy guide w/ glass-safe 4.5mm mouth)
Settings: PolyLite ASA (flow_ratio=1.00), 0.20mm Actual (4 walls), Top-Surface Ironing ON, Textured PEI Plate, no brim.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import trimesh

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import export_and_slice_v2 as E

OUT_DIR = E.ROOT / "exports" / "v4_leakproof"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Exporting V4 STLs...")
    bot = E.export_body_stl(E.SLIDE_2X2, "Bottom Half", OUT_DIR / "2x2_Bottom_Half_V4.stl")
    top = E.export_body_stl(E.SLIDE_2X2, "Top Half", OUT_DIR / "2x2_Top_Half_V4.stl")
    tg = E.export_body_stl(E.SLIDE_2X2, "Top_Gasket", OUT_DIR / "2x2_Top_Gasket_Guide_V4.stl")
    mg = E.export_body_stl(E.SLIDE_2X2, "Middle_Gasket_Front", OUT_DIR / "2x2_Middle_Gasket_Guide_V4.stl", scale_z=2.4)

    # Rotate Middle_Gasket guide 90 deg so it tucks cleanly beside Top Half with >= 14 mm gap
    mg.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 0, 1]))

    def place(m: trimesh.Trimesh, cx: float, cy: float) -> trimesh.Trimesh:
        c = m.copy()
        b = c.bounds
        c.apply_translation([cx - 0.5 * (b[0][0] + b[1][0]), cy - 0.5 * (b[0][1] + b[1][1]), -b[0][2]])
        return c

    plate_mesh = trimesh.util.concatenate([
        place(bot,  0.0, -68.0),
        place(top,  0.0,  18.0),
        place(tg,   0.0,  94.0),
        place(mg,  82.0,  18.0),
    ])
    plate_stl = OUT_DIR / "Plate_PumpedSlide2x2_V4_Complete.stl"
    plate_mesh.export(plate_stl)

    print("2. Slicing V4 Complete Plate (PolyLite ASA, flow=1.00, 0.20mm Actual, Top Ironing ON, Textured PEI, no brim)...")
    info = E.slice_plate(
        plate_stl,
        OUT_DIR / "PumpedSlide2x2_V4_LeakProof_ASA.gcode.3mf",
        process_overrides={
            "brim_type": "no_brim",
            "ironing_type": "top",
            "ironing_flow": "15%",
            "ironing_speed": "30",
        },
    )
    print("V4 COMPLETE PLATE:", json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
