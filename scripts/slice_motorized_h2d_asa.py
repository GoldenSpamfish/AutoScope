"""Export-ready H2D ASA single-plate packer and slicer for all 16 non-carousel motorized parts.

Excludes P2_Turret_ObjGear_HalfA and P2_Turret_ObjGear_HalfB (carousel gears).
Honors Gate-1 CONDITIONAL-GO conditions:
- 6 small gears: 100% infill + Arachne wall generator + no brim
- P2_XY_LowerX_Gear rotated -90 deg about Z so ear faces -Y (180 deg away from back Z-seam)
- 9 structural brackets/clamps: Medium strength (4 walls, 5 top / 4 bottom, 25% gyroid, 5 mm easy-peel outer brim)
- P2_Focus_KnobGear: Medium-high strength (4 walls, 35% gyroid, no brim for clean involute teeth)
- Single-nozzle AMS PolyLite ASA @BBL H2D (Right nozzle T0, 60C heated chamber, 100C Textured PEI)
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import tempfile
import zipfile
from typing import Dict, List, Tuple
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

ROOT = pathlib.Path(r"c:\Engineering\AutoScope")
OUT_DIR = ROOT / "exports" / "motorized_first_print"
ORI_DIR = OUT_DIR / "oriented"
BS_EXE = pathlib.Path(r"C:\Program Files\Bambu Studio\bambu-studio.exe")
BS_SYS = pathlib.Path(os.environ["APPDATA"]) / "BambuStudio" / "system" / "BBL"

GEARS_100 = {
    "P2_Focus_Pinion",
    "P2_XY_PinionY",
    "P2_XY_PinionX",
    "P2_Turret_ObjPinion_10T",
    "P2_XY_UpperY_Gear",
    "P2_XY_LowerX_Gear",
}
NO_BRIM_PARTS = GEARS_100 | {"P2_Focus_KnobGear"}

# Explicit clean 2D placement (cx, cy, rot_z_deg) inside H2D right-nozzle safe zone:
# Full H2D bed = [0..350] x [0..320]; Right nozzle (T0) safe zone = X in [35..340], Y in [20..300].
# Keep everything comfortably inside X in [50..315], Y in [30..290] with >= 14 mm gaps.
# Verified footprints (W x H after optional rot_z_deg):
LAYOUT: List[Tuple[str, float, float, float]] = [
    # Row 1 (Back, high Y ~ 225..280): large brackets
    ("P2_XY_OpenDeck_Carrier",       102.0, 245.0,  90.0),  # 121.7 x 65.5 -> X[41..163], Y[212..278] -> shift X+18 => cx=116
    ("P2_Focus_OpenLPlate_Left",     214.0, 245.0,   0.0),  # 65.4 x 57.5  -> X[181..247], Y[216..274]
    ("P2_Turret_Servo_Deck",         292.0, 242.0,   0.0),  # 66.3 x 74.2  -> X[259..325], Y[205..279]
    # Row 2 (Mid-back, Y ~ 145..200)
    ("P2_XY_ServoX_Wing",             96.0, 162.0,  90.0),  # 79.5 x 57.7  -> X[56..136], Y[133..191]
    ("P2_XY_ServoY_Mount",           192.0, 162.0,  90.0),  # 76.2 x 44.4  -> X[154..230], Y[140..184]
    ("P2_Focus_KnobGear",            272.0, 162.0,   0.0),  # 47.4 x 47.4  -> X[248..296], Y[138..186]
    # Row 3 (Mid-front, Y ~ 90..125)
    ("P2_XY_FrontRight_Saddle",       96.0, 106.0,  90.0),  # 79.2 x 23.5  -> X[56..136], Y[94..118]
    ("P2_Turret_CArm_Clamp_Right",   192.0, 106.0,   0.0),  # 77.8 x 22.0  -> X[153..231], Y[95..117]
    ("P2_Focus_Collar_Right",        274.0, 106.0,  90.0),  # 57.5 x 28.0  -> X[245..303], Y[92..120]
    # Row 4 (Front, Y ~ 48..76): 6 small 100%-infill gears + Turret Clamp Left
    ("P2_Turret_CArm_Clamp_Left",     85.0,  58.0,   0.0),  # 58.5 x 22.0  -> X[56..114], Y[47..69]
    ("P2_Focus_Pinion",              146.0,  58.0,   0.0),  # 32.4 x 32.4  -> X[130..162], Y[42..74]
    ("P2_XY_PinionY",                194.0,  58.0,   0.0),  # 33.9 x 33.9  -> X[177..211], Y[41..75]
    ("P2_XY_PinionX",                242.0,  58.0,   0.0),  # 33.9 x 33.9  -> X[225..259], Y[41..75]
    ("P2_XY_UpperY_Gear",            290.0,  58.0,   0.0),  # 36.1 x 33.9  -> X[272..308], Y[41..75]
    # Row 5 (Right-mid/front extra space? Wait: 2 more small gears! Put below Row 4 or shift rows nicely)
    ("P2_XY_LowerX_Gear",            314.0, 152.0, -90.0),  # wait: check gap to KnobGear!
    ("P2_Turret_ObjPinion_10T",      320.0, 106.0,   0.0),  # wait: check gap to Collar_Right!
]

# Cleaner evenly-spaced 4-row grid (all X in [50..325], Y in [35..288], min gap >= 14 mm):
LAYOUT = [
    # Row 1 (Back): Y_center = 248
    ("P2_XY_OpenDeck_Carrier",       112.0, 248.0,  90.0),  # 121.7 x 65.5 -> X[51.1..172.9], Y[215.2..280.8]
    ("P2_Focus_OpenLPlate_Left",     220.0, 248.0,   0.0),  # 65.4  x 57.5 -> X[187.3..252.7], Y[219.2..276.8]
    ("P2_Turret_Servo_Deck",         298.0, 246.0,   0.0),  # 66.3  x 74.2 -> X[264.8..331.2], Y[208.9..283.1]
    # Row 2 (Mid-Back): Y_center = 166
    ("P2_XY_ServoX_Wing",             92.0, 166.0,  90.0),  # 79.5  x 57.7 -> X[52.2..131.8],  Y[137.1..194.9]
    ("P2_XY_ServoY_Mount",           184.0, 166.0,  90.0),  # 76.2  x 44.4 -> X[145.9..222.1], Y[143.8..188.2]
    ("P2_Focus_KnobGear",            262.0, 166.0,   0.0),  # 47.4  x 47.4 -> X[238.3..285.7], Y[142.3..189.7]
    ("P2_XY_LowerX_Gear",            315.0, 166.0, -90.0),  # 33.9  x 33.9 -> X[298.0..332.0], Y[149.0..183.0] (ear at -Y!)
    # Row 3 (Mid-Front): Y_center = 104
    ("P2_XY_FrontRight_Saddle",       92.0, 104.0,  90.0),  # 79.2  x 23.5 -> X[52.4..131.6],  Y[92.2..115.8]
    ("P2_Turret_CArm_Clamp_Right",   185.0, 104.0,   0.0),  # 77.8  x 22.0 -> X[146.1..223.9], Y[93.0..115.0]
    ("P2_Focus_Collar_Right",        268.0, 104.0,  90.0),  # 57.5  x 28.0 -> X[239.2..296.8], Y[90.0..118.0]
    ("P2_Turret_ObjPinion_10T",      320.0, 104.0,   0.0),  # 35.1  x 34.7 -> X[302.4..337.6] -> shift slightly!
    # Row 4 (Front): Y_center = 50
    ("P2_Turret_CArm_Clamp_Left",     82.0,  50.0,   0.0),  # 58.5  x 22.0 -> X[52.7..111.3],  Y[39.0..61.0]
    ("P2_Focus_Pinion",              146.0,  50.0,   0.0),  # 32.4  x 32.4 -> X[129.8..162.2], Y[33.8..66.2]
    ("P2_XY_PinionY",                196.0,  50.0,   0.0),  # 33.9  x 33.9 -> X[179.0..213.0], Y[33.0..67.0]
    ("P2_XY_PinionX",                246.0,  50.0,   0.0),  # 33.9  x 33.9 -> X[229.0..263.0], Y[33.0..67.0]
    ("P2_XY_UpperY_Gear",            298.0,  50.0,   0.0),  # 36.1  x 33.9 -> X[280.0..316.1], Y[33.0..67.0]
]

# Shift Row 3 left by 8 mm so max X <= 332 and gap Collar_Right <-> ObjPinion >= 12 mm:
LAYOUT = [
    # Row 1 (Back): Y = 248
    ("P2_XY_OpenDeck_Carrier",       108.0, 248.0,  90.0),
    ("P2_Focus_OpenLPlate_Left",     218.0, 248.0,   0.0),
    ("P2_Turret_Servo_Deck",         298.0, 246.0,   0.0),
    # Row 2 (Mid-Back): Y = 166
    ("P2_XY_ServoX_Wing",             88.0, 166.0,  90.0),
    ("P2_XY_ServoY_Mount",           180.0, 166.0,  90.0),
    ("P2_Focus_KnobGear",            258.0, 166.0,   0.0),
    ("P2_XY_LowerX_Gear",            314.0, 166.0, -90.0),
    # Row 3 (Mid-Front): Y = 104
    ("P2_XY_FrontRight_Saddle",       84.0, 104.0,  90.0),
    ("P2_Turret_CArm_Clamp_Right",   176.0, 104.0,   0.0),
    ("P2_Focus_Collar_Right",        258.0, 104.0,  90.0),
    ("P2_Turret_ObjPinion_10T",      316.0, 104.0,   0.0),
    # Row 4 (Front): Y = 48
    ("P2_Turret_CArm_Clamp_Left",     78.0,  48.0,   0.0),
    ("P2_Focus_Pinion",              142.0,  48.0,   0.0),
    ("P2_XY_PinionY",                194.0,  48.0,   0.0),
    ("P2_XY_PinionX",                246.0,  48.0,   0.0),
    ("P2_XY_UpperY_Gear",            298.0,  48.0,   0.0),
]


def resolve_preset(name: str, kind: str) -> Dict:
    idx: Dict[str, Dict] = {}
    for p in (BS_SYS / kind).rglob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            idx[d.get("name") or p.stem] = d
        except Exception:
            pass
    if name not in idx:
        raise RuntimeError(f"Preset {name!r} not found in {BS_SYS / kind}")
    chain, seen, cur = [], set(), name
    while cur and cur not in seen and cur in idx:
        seen.add(cur)
        d = idx[cur]
        chain.append(d)
        cur = d.get("inherits")
    merged: Dict = {}
    for d in reversed(chain):
        merged.update(d)
    # Bambu Studio stores H2D/H2DP G-code blocks in sibling `<name> template <key>.json` files!
    if kind == "machine":
        for tpl in sorted((BS_SYS / "machine").glob(f"{name} template *.json")):
            try:
                td = json.loads(tpl.read_text(encoding="utf-8"))
                for tk, tv in td.items():
                    if tk not in ("name", "instantiation", "type", "from", "inherits"):
                        merged[tk] = tv
            except Exception:
                pass
        # Also attach model_id from `<printer_model>.json` if present
        pm = merged.get("printer_model")
        if pm:
            pm_file = BS_SYS / "machine" / f"{pm}.json"
            if pm_file.exists():
                try:
                    pmd = json.loads(pm_file.read_text(encoding="utf-8"))
                    if pmd.get("model_id"):
                        merged.setdefault("printer_model_id", pmd["model_id"])
                except Exception:
                    pass
    merged["type"] = kind
    merged["from"] = "system"
    merged.pop("inherits", None)
    return merged


def build_multi_object_3mf(out_3mf: pathlib.Path) -> None:
    """Create a valid Bambu Studio multi-object 3MF with exact XY placement & per-object overrides."""
    placed: List[Tuple[str, trimesh.Trimesh, np.ndarray]] = []
    for name, cx, cy, rot_deg in LAYOUT:
        m = trimesh.load(str(ORI_DIR / f"{name}.stl"), force="mesh")
        if abs(rot_deg) > 1e-6:
            m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(rot_deg), [0, 0, 1]))
        b = m.bounds
        # Place mesh centered at local (0,0) with min_z = 0, then translate via 3MF build transform
        m.apply_translation([-0.5 * (b[0][0] + b[1][0]), -0.5 * (b[0][1] + b[1][1]), -b[0][2]])
        world_bounds = m.bounds + np.array([[cx, cy, 0.0], [cx, cy, 0.0]])
        placed.append((name, m, world_bounds))

    # Strict collision & bed-bounds check (H2D right-nozzle safe zone: X in [35..342], Y in [20..300])
    min_gap = 1e9
    min_pair = None
    for i, (n1, _, b1) in enumerate(placed):
        assert b1[0][0] >= 35.0 and b1[1][0] <= 342.0, f"{n1} X out of right-nozzle safe zone: {b1[:,0]}"
        assert b1[0][1] >= 20.0 and b1[1][1] <= 300.0, f"{n1} Y out of safe zone: {b1[:,1]}"
        assert abs(b1[0][2]) < 1e-4, f"{n1} not on Z=0: {b1[0][2]}"
        for j in range(i + 1, len(placed)):
            n2, _, b2 = placed[j]
            dx = max(0.0, max(b1[0][0] - b2[1][0], b2[0][0] - b1[1][0]))
            dy = max(0.0, max(b1[0][1] - b2[1][1], b2[0][1] - b1[1][1]))
            gap = math.hypot(dx, dy)
            if gap < min_gap:
                min_gap = gap
                min_pair = (n1, n2)
            assert gap >= 10.0, f"Gap too small ({gap:.1f} mm) between {n1} and {n2}"
    print(f"Placement verified: all 16 parts inside H2D right-nozzle zone; min gap = {min_gap:.1f} mm ({min_pair[0]} <-> {min_pair[1]})")

    # Build 3D/3dmodel.model (XML) with 16 separate objects & Metadata/model_settings.config
    NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    model_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<model unit="millimeter" xml:lang="en-US" xmlns="{NS}">',
        " <resources>",
    ]
    build_lines = [" <build>"]
    settings_lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<config>"]

    for idx, ((name, m, wb), (_, cx, cy, _)) in enumerate(zip(placed, LAYOUT), start=1):
        model_lines.append(f'  <object id="{idx}" name="{name}" type="model">')
        model_lines.append("   <mesh>")
        model_lines.append("    <vertices>")
        for v in m.vertices:
            model_lines.append(f'     <vertex x="{v[0]:.5f}" y="{v[1]:.5f}" z="{v[2]:.5f}"/>')
        model_lines.append("    </vertices>")
        model_lines.append("    <triangles>")
        for f in m.faces:
            model_lines.append(f'     <triangle v1="{int(f[0])}" v2="{int(f[1])}" v3="{int(f[2])}"/>')
        model_lines.append("    </triangles>")
        model_lines.append("   </mesh>")
        model_lines.append("  </object>")
        # Identity 3x3 + translation (cx, cy, 0)
        build_lines.append(
            f'  <item objectid="{idx}" transform="1 0 0 0 1 0 0 0 1 {cx:.4f} {cy:.4f} 0.0000" printable="1"/>'
        )

        # Per-object Bambu Studio settings
        settings_lines.append(f' <object id="{idx}">')
        settings_lines.append(f'  <metadata key="name" value="{name}"/>')
        settings_lines.append('  <metadata key="extruder" value="1"/>')  # 1-based filament index -> filament 1 (ASA)
        if name in GEARS_100:
            settings_lines.append('  <metadata key="sparse_infill_density" value="100%"/>')
            settings_lines.append('  <metadata key="sparse_infill_pattern" value="monotonic"/>')
            settings_lines.append('  <metadata key="wall_generator" value="arachne"/>')
        elif name == "P2_Focus_KnobGear":
            settings_lines.append('  <metadata key="sparse_infill_density" value="35%"/>')
            settings_lines.append('  <metadata key="wall_generator" value="arachne"/>')
        if name in NO_BRIM_PARTS:
            settings_lines.append('  <metadata key="brim_type" value="no_brim"/>')
        else:
            settings_lines.append('  <metadata key="brim_type" value="outer_only"/>')
            settings_lines.append('  <metadata key="brim_width" value="5"/>')
            settings_lines.append('  <metadata key="brim_object_gap" value="0.15"/>')
        settings_lines.append(" </object>")

    model_lines.append(" </resources>")
    build_lines.append(" </build>")
    model_lines.extend(build_lines)
    model_lines.append("</model>")
    settings_lines.append("</config>")

    content_types = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
 <Default Extension="config" ContentType="text/xml"/>
</Types>"""
    rels = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"""

    out_3mf.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_3mf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", "\n".join(model_lines))
        zf.writestr("Metadata/model_settings.config", "\n".join(settings_lines))
    print(f"Wrote multi-object input 3MF -> {out_3mf} ({out_3mf.stat().st_size // 1024} KB)")


def slice_h2d_asa(in_3mf: pathlib.Path, out_3mf: pathlib.Path) -> None:
    m_cfg = resolve_preset("Bambu Lab H2D 0.4 nozzle", "machine")
    p_cfg = resolve_preset("0.20mm Balanced Strength @BBL H2D", "process")
    f_cfg = resolve_preset("PolyLite ASA @BBL H2D", "filament")

    # Apply bed type & Medium Strength defaults (overridden per-object in model_settings.config)
    bed_type = "Textured PEI Plate"
    m_cfg["curr_bed_type"] = bed_type
    p_cfg["curr_bed_type"] = bed_type
    p_cfg.update({
        "layer_height": "0.2",
        "initial_layer_print_height": "0.2",
        "wall_loops": "4",
        "top_shell_layers": "5",
        "bottom_shell_layers": "4",
        "sparse_infill_density": "25%",
        "sparse_infill_pattern": "gyroid",
        "wall_generator": "arachne",
        "seam_position": "back",
        "enable_support": "0",
        "enable_prime_tower": "0",
        "brim_type": "outer_only",
        "brim_width": "5",
        "brim_object_gap": "0.15",
    })

    # Verify filament color matches loaded orange ASA for clear preview & active chamber heating is enabled
    f_cfg["default_filament_colour"] = ["#F98C36"]
    f_cfg["activate_chamber_temp_control"] = ["1"]
    m_cfg["support_chamber_temp_control"] = "1"

    with tempfile.TemporaryDirectory(prefix="h2d_asa_") as td:
        tdp = pathlib.Path(td)
        mp, pp, fp = tdp / "machine.json", tdp / "process.json", tdp / "filament.json"
        mp.write_text(json.dumps(m_cfg, indent=2), encoding="utf-8")
        pp.write_text(json.dumps(p_cfg, indent=2), encoding="utf-8")
        fp.write_text(json.dumps(f_cfg, indent=2), encoding="utf-8")

        cmd = [
            str(BS_EXE),
            "--arrange", "0",
            "--ensure-on-bed",
            "--load-settings", f"{mp};{pp}",
            "--load-filaments", str(fp),
            "--slice", "0",
            "--outputdir", str(out_3mf.parent),
            "--export-3mf", out_3mf.name,
            str(in_3mf),
        ]
        print("Running Bambu Studio CLI...")
        res = subprocess.run(cmd, capture_output=True, text=True)
        print("CLI returncode:", res.returncode)
        if res.stdout:
            print("STDOUT tail:\n", res.stdout[-1200:])
        if res.stderr:
            print("STDERR tail:\n", res.stderr[-1200:])
        if res.returncode != 0:
            raise RuntimeError(f"Bambu Studio CLI failed with rc={res.returncode}")

    # Inspect sliced 3MF metadata, gcode header, and extract thumbnail
    with zipfile.ZipFile(out_3mf, "r") as zf:
        names = zf.namelist()
        print("3MF contents:", [n for n in names if "Metadata/" in n])
        if "Metadata/slice_info.config" in names:
            sinfo = zf.read("Metadata/slice_info.config").decode("utf-8", errors="replace")
            print("=== slice_info.config ===\n", sinfo[:2500])
        if "Metadata/model_settings.config" in names:
            mset = zf.read("Metadata/model_settings.config").decode("utf-8", errors="replace")
            print("=== persisted model_settings.config (first 1800) ===\n", mset[:1800])
        for img_name in ("Metadata/plate_1.png", "Metadata/top_1.png"):
            if img_name in names:
                dst = OUT_DIR / pathlib.Path(img_name).name
                dst.write_bytes(zf.read(img_name))
                print("Extracted preview ->", dst)
        if "Metadata/plate_1.gcode" in names:
            gcode = zf.read("Metadata/plate_1.gcode").decode("utf-8", errors="replace")
            head = "\n".join(gcode.splitlines()[:120])
            print("=== GCODE HEADER (first 60 lines) ===")
            for ln in head.splitlines()[:60]:
                if any(k in ln for k in ("HEADER", "estimated", "filament", "total", "M141", "M140", "M104", "T0", "T1", "extruder", "curr_bed_type", "layer_height", "max_z")):
                    print(" ", ln)
            # Check tool changes and chamber/bed temps in gcode
            t0_cnt = gcode.count("\nT0\n") + gcode.count("\nT0 ")
            t1_cnt = gcode.count("\nT1\n") + gcode.count("\nT1 ")
            m141 = [ln for ln in gcode.splitlines() if ln.startswith("M141 ") or ln.startswith("M191 ")][:5]
            m140 = [ln for ln in gcode.splitlines() if ln.startswith("M140 ") or ln.startswith("M190 ")][:5]
            print(f"GCODE CHECK: T0_refs={t0_cnt}, T1_refs={t1_cnt}, chamber_cmds={m141}, bed_cmds={m140}")
            # Check if 100% infill / arachne made it into gcode config block
            tail = gcode[-12000:]
            for k in ("sparse_infill_density", "wall_loops", "wall_generator", "seam_position", "enable_support", "brim_type", "filament_type", "nozzle_temperature", "chamber_temperatures"):
                hits = [ln for ln in tail.splitlines() if f"; {k} =" in ln]
                if hits:
                    print("  CFG:", hits[-1])


if __name__ == "__main__":
    in_3mf = OUT_DIR / "AutoScope_Motorized_16Parts_Input.3mf"
    out_3mf = OUT_DIR / "AutoScope_Motorized_16Parts_H2D_ASA.gcode.3mf"
    build_multi_object_3mf(in_3mf)
    slice_h2d_asa(in_3mf, out_3mf)
