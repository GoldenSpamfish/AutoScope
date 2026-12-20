"""Fit-check H2D ASA single-plate packer and slicer for the 12 Base-XY + Focus parts only.

Excludes all Turret / Carousel parts:
  P2_Turret_CArm_Clamp_Right, P2_Turret_CArm_Clamp_Left, P2_Turret_Servo_Deck,
  P2_Turret_ObjPinion_10T, P2_Turret_ObjGear_HalfA, P2_Turret_ObjGear_HalfB.

Fit-check strength settings (fast, accurate dimensional fit):
- 6 structural brackets: 2 walls, 4 top / 3 bottom, 15% gyroid, 0.20 mm layers, Arachne, 5 mm outer brim
- P2_Focus_KnobGear: 2 walls, 15% gyroid, Arachne, no brim (clean teeth)
- 5 small gears/pinions: 3 walls, 50% infill, Arachne, no brim (solid thin screw lugs for fit check)
- P2_XY_LowerX_Gear rotated -90 deg about Z so ear faces -Y (180 deg away from back Z-seam)
- Single-nozzle AMS PolyLite ASA @BBL H2D (Right nozzle T0, 60C chamber, 100C Textured PEI)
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

import numpy as np
import trimesh

ROOT = pathlib.Path(r"c:\Engineering\AutoScope")
OUT_DIR = ROOT / "exports" / "fitcheck_xy_focus"
ORI_DIR = ROOT / "exports" / "motorized_first_print" / "oriented"
BS_EXE = pathlib.Path(r"C:\Program Files\Bambu Studio\bambu-studio.exe")
BS_SYS = pathlib.Path(os.environ["APPDATA"]) / "BambuStudio" / "system" / "BBL"

SMALL_GEARS = {
    "P2_Focus_Pinion",
    "P2_XY_PinionY",
    "P2_XY_PinionX",
    "P2_XY_UpperY_Gear",
    "P2_XY_LowerX_Gear",
}
NO_BRIM_PARTS = SMALL_GEARS | {"P2_Focus_KnobGear"}

# 12 parts (4 Focus + 8 Base XY) neatly centered on H2D Right-nozzle safe zone (X in [55..325], Y in [25..275])
LAYOUT: List[Tuple[str, float, float, float]] = [
    # Row 1 (Back, Y = 240)
    ("P2_XY_OpenDeck_Carrier",   126.0, 240.0,  90.0),
    ("P2_Focus_OpenLPlate_Left", 242.0, 240.0,   0.0),
    # Row 2 (Middle, Y = 156)
    ("P2_XY_ServoX_Wing",        106.0, 156.0,  90.0),
    ("P2_XY_ServoY_Mount",       202.0, 156.0,  90.0),
    ("P2_Focus_KnobGear",        282.0, 156.0,   0.0),
    # Row 3 (Mid-front, Y = 94)
    ("P2_XY_FrontRight_Saddle",  106.0,  94.0,  90.0),
    ("P2_Focus_Collar_Right",    194.0,  94.0,  90.0),
    ("P2_XY_LowerX_Gear",        256.0,  94.0, -90.0),
    ("P2_XY_UpperY_Gear",        306.0,  94.0,   0.0),
    # Row 4 (Front, Y = 42)
    ("P2_Focus_Pinion",          126.0,  42.0,   0.0),
    ("P2_XY_PinionY",            180.0,  42.0,   0.0),
    ("P2_XY_PinionX",            234.0,  42.0,   0.0),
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
    if kind == "machine":
        for tpl in sorted((BS_SYS / "machine").glob(f"{name} template *.json")):
            try:
                td = json.loads(tpl.read_text(encoding="utf-8"))
                for tk, tv in td.items():
                    if tk not in ("name", "instantiation", "type", "from", "inherits"):
                        merged[tk] = tv
            except Exception:
                pass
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


def build_3mf(out_3mf: pathlib.Path) -> None:
    placed = []
    for name, cx, cy, rot_deg in LAYOUT:
        m = trimesh.load(str(ORI_DIR / f"{name}.stl"), force="mesh")
        if abs(rot_deg) > 1e-6:
            m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(rot_deg), [0, 0, 1]))
        b = m.bounds
        m.apply_translation([-0.5 * (b[0][0] + b[1][0]), -0.5 * (b[0][1] + b[1][1]), -b[0][2]])
        wb = m.bounds + np.array([[cx, cy, 0.0], [cx, cy, 0.0]])
        placed.append((name, m, wb))

    min_gap = 1e9
    min_pair = None
    for i, (n1, _, b1) in enumerate(placed):
        assert b1[0][0] >= 40.0 and b1[1][0] <= 340.0, f"{n1} X out of safe zone: {b1[:,0]}"
        assert b1[0][1] >= 20.0 and b1[1][1] <= 300.0, f"{n1} Y out of safe zone: {b1[:,1]}"
        assert abs(b1[0][2]) < 1e-4
        for j in range(i + 1, len(placed)):
            n2, _, b2 = placed[j]
            dx = max(0.0, max(b1[0][0] - b2[1][0], b2[0][0] - b1[1][0]))
            dy = max(0.0, max(b1[0][1] - b2[1][1], b2[0][1] - b1[1][1]))
            gap = math.hypot(dx, dy)
            if gap < min_gap:
                min_gap = gap
                min_pair = (n1, n2)
            assert gap >= 10.0, f"Gap too small ({gap:.1f} mm) between {n1} and {n2}"
    print(f"Placement OK: 12 XY+Focus parts inside H2D right-nozzle zone; min gap = {min_gap:.1f} mm ({min_pair[0]} <-> {min_pair[1]})")

    NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    model_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<model unit="millimeter" xml:lang="en-US" xmlns="{NS}">',
        " <resources>",
    ]
    build_lines = [" <build>"]
    settings_lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<config>"]

    for idx, ((name, m, _), (_, cx, cy, _)) in enumerate(zip(placed, LAYOUT), start=1):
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
        build_lines.append(
            f'  <item objectid="{idx}" transform="1 0 0 0 1 0 0 0 1 {cx:.4f} {cy:.4f} 0.0000" printable="1"/>'
        )
        settings_lines.append(f' <object id="{idx}">')
        settings_lines.append(f'  <metadata key="name" value="{name}"/>')
        settings_lines.append('  <metadata key="extruder" value="1"/>')
        if name in SMALL_GEARS:
            settings_lines.append('  <metadata key="wall_loops" value="3"/>')
            settings_lines.append('  <metadata key="sparse_infill_density" value="50%"/>')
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


def slice_fitcheck(in_3mf: pathlib.Path, out_3mf: pathlib.Path) -> pathlib.Path:
    m_cfg = resolve_preset("Bambu Lab H2D 0.4 nozzle", "machine")
    p_cfg = resolve_preset("0.20mm Standard @BBL H2D", "process")
    f_cfg = resolve_preset("PolyLite ASA @BBL H2D", "filament")

    bed_type = "Textured PEI Plate"
    m_cfg["curr_bed_type"] = bed_type
    m_cfg["support_chamber_temp_control"] = "1"
    p_cfg["curr_bed_type"] = bed_type
    p_cfg.update({
        "layer_height": "0.2",
        "initial_layer_print_height": "0.2",
        "wall_loops": "2",
        "top_shell_layers": "4",
        "bottom_shell_layers": "3",
        "sparse_infill_density": "15%",
        "sparse_infill_pattern": "gyroid",
        "wall_generator": "arachne",
        "seam_position": "back",
        "enable_support": "0",
        "enable_prime_tower": "0",
        "brim_type": "outer_only",
        "brim_width": "5",
        "brim_object_gap": "0.15",
    })
    f_cfg["default_filament_colour"] = ["#F98C36"]
    f_cfg["activate_chamber_temp_control"] = ["1"]

    raw_out = out_3mf.with_name(out_3mf.stem + "_raw.3mf")
    with tempfile.TemporaryDirectory(prefix="h2d_fitcheck_") as td:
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
            "--outputdir", str(raw_out.parent),
            "--export-3mf", raw_out.name,
            str(in_3mf),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Bambu Studio CLI failed rc={res.returncode}: {res.stderr[-600:]}")

    # Patch printer_model_id="O1D" cleanly into slice_info.config & extract previews
    with zipfile.ZipFile(raw_out, "r") as zin, zipfile.ZipFile(out_3mf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "Metadata/slice_info.config":
                txt = data.decode("utf-8").replace('key="printer_model_id" value=""', 'key="printer_model_id" value="O1D"')
                data = txt.encode("utf-8")
            elif item.filename in ("Metadata/plate_1.png", "Metadata/top_1.png"):
                (OUT_DIR / pathlib.Path(item.filename).name).write_bytes(data)
            zout.writestr(item, data)
    raw_out.unlink(missing_ok=True)

    with zipfile.ZipFile(out_3mf, "r") as zf:
        gcode = zf.read("Metadata/plate_1.gcode").decode("utf-8", errors="replace")
        for ln in gcode.splitlines()[:25]:
            if any(k in ln for k in ("estimated", "weight", "layer number", "max_z")):
                print(" ", ln)
        m141 = [ln.strip() for ln in gcode.splitlines() if ln.strip().startswith(("M141 ", "M191 "))][:4]
        print("  Chamber cmds:", m141)
    return out_3mf


if __name__ == "__main__":
    in_3mf = OUT_DIR / "AutoScope_FitCheck_XY_Focus_Input.3mf"
    out_3mf = OUT_DIR / "AutoScope_FitCheck_XY_Focus_H2D_ASA.gcode.3mf"
    build_3mf(in_3mf)
    slice_fitcheck(in_3mf, out_3mf)
    print("Sliced ->", out_3mf)
