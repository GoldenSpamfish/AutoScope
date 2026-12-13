"""Export V2 Pumped Slide 2x2 reprint parts + Aggressive Silicone Tube Joiners,
slice both PolyLite ASA plates (flow_ratio=1.00, 0.20mm Actual, Textured PEI Plate),
extract Bambu 3D plate previews, and pre-stage both .gcode.3mf files onto the P1S via FTPS.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import tempfile
import zipfile
from typing import Any, Dict, Optional

import numpy as np
import trimesh

import antigravity_cad.bambu_print as BP
import antigravity_cad.sc_client as SC

ROOT = pathlib.Path(r"C:\Users\RYAN-PERSONAL\Engineering\AutoScope")
SLIDE_2X2 = ROOT / "cad" / "Pumped Slide 2x2.sc"
JOINER_SC = ROOT / "cad" / "Silicone Tube Joiner.sc"
OUT_DIR = ROOT / "exports" / "v2_reprint"
RENDERS_DIR = ROOT / "renders"

BS_EXE = pathlib.Path(r"C:\Program Files\Bambu Studio\bambu-studio.exe")
BS_ROOT = pathlib.Path.home() / "AppData/Roaming/BambuStudio"


def _resolve_preset(name: str, kind: str) -> Dict[str, Any]:
    idx: Dict[str, Dict[str, Any]] = {}
    bases = [BS_ROOT / "system/BBL" / kind]
    user_root = BS_ROOT / "user"
    if user_root.exists():
        for udir in user_root.iterdir():
            if udir.is_dir() and (udir / kind).exists():
                bases.append(udir / kind)
    for base in bases:
        if base.exists():
            for p in base.glob("*.json"):
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    idx[d.get("name") or p.stem] = d
                except Exception:
                    pass
    seen, chain, cur = set(), [], name
    while cur and cur not in seen and cur in idx:
        seen.add(cur)
        d = idx[cur]
        chain.append(d)
        cur = d.get("inherits")
    merged: Dict[str, Any] = {}
    for d in reversed(chain):
        merged.update(d)
    merged["type"] = kind
    merged["from"] = "system"
    merged.pop("inherits", None)
    return merged


def export_body_stl(sc_path: pathlib.Path, body: str, out_stl: pathlib.Path, *, scale_z: float = 1.0) -> trimesh.Trimesh:
    ev = SC.eval_design(sc_path)
    others = [b["name"] for b in ev["bodies"] if b["name"] != body]
    target_b = [b for b in ev["bodies"] if b["name"] == body]
    if not target_b:
        raise RuntimeError(f"Body {body!r} not found in {sc_path}")
    z_min = target_b[0]["bbox"]["min"][2]
    cmds = []
    if others:
        cmds.append(SC.remove_bodies(others))
    if abs(z_min) > 1e-4:
        cmds.append(SC.cmd("solid.move", bodies=[body], translate=[0.0, 0.0, -z_min]))
    out_stl.parent.mkdir(parents=True, exist_ok=True)
    SC.run_script(cmds, in_file=sc_path, save_file=None, out_files=[out_stl])
    mesh = trimesh.load_mesh(out_stl)
    if abs(scale_z - 1.0) > 1e-6:
        mesh.apply_scale([1.0, 1.0, scale_z])
        mesh.apply_translation([0.0, 0.0, -mesh.bounds[0][2]])
        mesh.export(out_stl)
    return mesh


def slice_plate(
    stl_path: pathlib.Path,
    out_3mf: pathlib.Path,
    *,
    process_overrides: Optional[Dict[str, Any]] = None,
    filament_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    m_cfg = _resolve_preset("Bambu Lab P1S 0.4 nozzle", "machine")
    p_cfg = _resolve_preset("0.20mm  Actual", "process")
    f_cfg = _resolve_preset("PolyLite ASA @BBL X1C", "filament")

    m_cfg["curr_bed_type"] = "Textured PEI Plate"
    p_cfg["curr_bed_type"] = "Textured PEI Plate"
    # Match exact length of filament_flow_ratio array to prevent Bambu CLI crash!
    n_flow = len(f_cfg.get("filament_flow_ratio", ["0.95", "0.95"]))
    f_cfg["filament_flow_ratio"] = ["1.00"] * n_flow

    if process_overrides:
        p_cfg.update(process_overrides)
    if filament_overrides:
        f_cfg.update(filament_overrides)

    with tempfile.TemporaryDirectory(prefix="v2_slice_") as td:
        tdp = pathlib.Path(td)
        mp, pp, fp = tdp / "machine.json", tdp / "process.json", tdp / "filament.json"
        mp.write_text(json.dumps(m_cfg, indent=2), encoding="utf-8")
        pp.write_text(json.dumps(p_cfg, indent=2), encoding="utf-8")
        fp.write_text(json.dumps(f_cfg, indent=2), encoding="utf-8")

        out_3mf.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(BS_EXE),
            "--arrange", "1",
            "--ensure-on-bed",
            "--load-settings", f"{mp};{pp}",
            "--load-filaments", str(fp),
            "--slice", "0",
            "--outputdir", str(out_3mf.parent),
            "--export-3mf", out_3mf.name,
            str(stl_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Bambu slice failed (rc={res.returncode}):\n{res.stderr[-800:]}")

    info: Dict[str, Any] = {"file": str(out_3mf)}
    with zipfile.ZipFile(out_3mf) as z:
        if "Metadata/plate_1.png" in z.namelist():
            preview_png = RENDERS_DIR / f"{out_3mf.stem}_plate1.png"
            preview_png.write_bytes(z.read("Metadata/plate_1.png"))
            info["preview_png"] = str(preview_png)
        if "Metadata/plate_1.gcode" in z.namelist():
            head = z.read("Metadata/plate_1.gcode")[:8000].decode("utf-8", errors="ignore")
            m_time = re.search(r"total estimated time:\s*([^\r\n;]+)", head)
            m_wt = re.search(r"total filament weight \[g\]\s*:\s*([^\r\n;]+)", head)
            m_len = re.search(r"total filament length \[mm\]\s*:\s*([^\r\n;]+)", head)
            info["estimated_time"] = m_time.group(1).strip() if m_time else "?"
            info["filament_g"] = m_wt.group(1).strip() if m_wt else "?"
            info["filament_mm"] = m_len.group(1).strip() if m_len else "?"
    return info


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Exporting V2 STLs...")
    bot = export_body_stl(SLIDE_2X2, "Bottom Half", OUT_DIR / "2x2_Bottom_Half_V2.stl")
    top = export_body_stl(SLIDE_2X2, "Top Half", OUT_DIR / "2x2_Top_Half_V2.stl")
    # 1.20 mm sturdy cutting guide for the widened 7.0 mm mouth Middle_Gasket (0.50 -> 1.20 mm = 2.4x Z)
    mg = export_body_stl(SLIDE_2X2, "Middle_Gasket_Front", OUT_DIR / "2x2_Middle_Gasket_Guide_V2.stl", scale_z=2.4)
    jnr = export_body_stl(JOINER_SC, "Silicone_Tube_Joiner", OUT_DIR / "Silicone_Tube_Joiner_V2.stl")

    # Helper to center XY at (cx, cy) and rest Z_min at 0
    def place(m: trimesh.Trimesh, cx: float, cy: float) -> trimesh.Trimesh:
        c = m.copy()
        b = c.bounds
        c.apply_translation([cx - 0.5 * (b[0][0] + b[1][0]), cy - 0.5 * (b[0][1] + b[1][1]), -b[0][2]])
        return c

    # Plate A: 2x2 V2 Reprint Kit (Bottom Half + Top Half + widened Middle Gasket Guide)
    # Bottom Half Y span = 79.3 mm (place at Y=-48 -> -87.65 .. -8.35)
    # Top Half Y span = 67.6 mm (place at Y=+40 -> +6.2 .. +73.8, gap = 14.55 mm)
    # Middle Gasket Guide Y span = 21.9 mm (place at Y=+98 -> +87.05 .. +108.95, gap = 13.25 mm)
    plate_a_mesh = trimesh.util.concatenate([
        place(bot, 0.0, -48.0),
        place(top, 0.0, 40.0),
        place(mg, 0.0, 98.0),
    ])
    plate_a_stl = OUT_DIR / "PlateA_PumpedSlide2x2_V2_Reprint.stl"
    plate_a_mesh.export(plate_a_stl)

    # Plate B: 4x Aggressive Silicone Tube Joiners upright in 2x2 grid (26 mm pitch -> 18.3 mm gap, 5 mm outer brim)
    plate_b_mesh = trimesh.util.concatenate([
        place(jnr, -13.0, -13.0),
        place(jnr, 13.0, -13.0),
        place(jnr, -13.0, 13.0),
        place(jnr, 13.0, 13.0),
    ])
    plate_b_stl = OUT_DIR / "PlateB_SiliconeTubeJoiner_V2_4x.stl"
    plate_b_mesh.export(plate_b_stl)

    print("2. Slicing Plate A (2x2 V2 Slide Reprint, PolyLite ASA, flow=1.00, no brim)...")
    info_a = slice_plate(
        plate_a_stl,
        OUT_DIR / "PumpedSlide2x2_V2_Reprint_ASA.gcode.3mf",
        process_overrides={"brim_type": "no_brim"},
    )
    print("   Plate A:", json.dumps(info_a))

    print("3. Slicing Plate B (4x Aggressive Joiners, PolyLite ASA, flow=1.00, 100% infill, 5mm brim)...")
    info_b = slice_plate(
        plate_b_stl,
        OUT_DIR / "SiliconeTubeJoiner_V2_4x_Brim_ASA.gcode.3mf",
        process_overrides={
            "brim_type": "outer_only",
            "brim_width": "5",
            "brim_object_gap": "0.1",
            "wall_loops": "10",
        },
    )
    print("   Plate B:", json.dumps(info_b))

    print("4. Pre-staging both .gcode.3mf files on P1S SD card via FTPS (NOT starting print)...")
    cfg = BP.load_env(ROOT / ".env")
    BP.upload_file_ftps(cfg["BAMBU_IP"], cfg["BAMBU_ACCESS_CODE"], pathlib.Path(info_a["file"]))
    BP.upload_file_ftps(cfg["BAMBU_IP"], cfg["BAMBU_ACCESS_CODE"], pathlib.Path(info_b["file"]))
    print("ALL DONE! Both plates sliced & staged on P1S SD card.")


if __name__ == "__main__":
    main()
