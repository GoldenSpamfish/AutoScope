"""Export and slice Pumped Slide 2x2 (V4.1: Rear 60mm mounting holes enlarged to 3.6 mm M3 clearance)
for Bambu Lab H2D in PolyLite ASA (AMS Slot 0 / Right Nozzle T0).

Preserves all V4 leak-proof slicer parameters:
- PolyLite ASA @BBL H2D, flow_ratio=1.00, 60C active chamber, 100C Textured PEI, 260C nozzle
- 0.20 mm layers, 4 walls, 5 top / 4 bottom shells, 25% gyroid infill, Arachne walls
- Top-Surface Ironing ON (15% flow, 30 mm/s) for sealing ridges and gasket lands
- No brim, zero supports, native H2D G-code templates + printer_model_id=O1D
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import tempfile
import zipfile
from typing import Dict, List, Tuple

import numpy as np
import trimesh

from antigravity_cad import sc_client as SC

ROOT = pathlib.Path(r"c:\Engineering\AutoScope")
SLIDE_SC = ROOT / "cad" / "Pumped Slide 2x2.sc"
OUT_DIR = ROOT / "exports" / "v4_1_pumped_slide_2x2_h2d"
BS_EXE = pathlib.Path(r"C:\Program Files\Bambu Studio\bambu-studio.exe")
BS_SYS = pathlib.Path(os.environ["APPDATA"]) / "BambuStudio" / "system" / "BBL"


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


def export_body(body_name: str, out_stl: pathlib.Path) -> trimesh.Trimesh:
    ev = SC.eval_design(SLIDE_SC)
    others = [b["name"] for b in ev["bodies"] if b["name"] != body_name]
    tgt = [b for b in ev["bodies"] if b["name"] == body_name]
    assert tgt, f"Body {body_name!r} not found"
    z_min = tgt[0]["bbox"]["min"][2]
    cmds = []
    if others:
        cmds.append(SC.remove_bodies(others))
    if abs(z_min) > 1e-4:
        cmds.append(SC.cmd("solid.move", bodies=[body_name], translate=[0.0, 0.0, -z_min]))
    out_stl.parent.mkdir(parents=True, exist_ok=True)
    SC.run_script(cmds, in_file=SLIDE_SC, save_file=None, out_files=[out_stl])
    m = trimesh.load(str(out_stl), force="mesh")
    b = m.bounds
    m.apply_translation([-0.5 * (b[0][0] + b[1][0]), -0.5 * (b[0][1] + b[1][1]), -b[0][2]])
    m.export(str(out_stl))
    print(f"Exported {body_name:14s}: WT={m.is_watertight} size={m.extents.round(2).tolist()} vol={m.volume/1000:.2f}cm3")
    return m


def build_3mf(parts: List[Tuple[str, trimesh.Trimesh, float, float]], out_3mf: pathlib.Path) -> None:
    NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    model_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<model unit="millimeter" xml:lang="en-US" xmlns="{NS}">',
        " <resources>",
    ]
    build_lines = [" <build>"]
    settings_lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<config>"]

    for idx, (name, m, cx, cy) in enumerate(parts, start=1):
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


def slice_h2d(in_3mf: pathlib.Path, out_3mf: pathlib.Path) -> None:
    m_cfg = resolve_preset("Bambu Lab H2D 0.4 nozzle", "machine")
    p_cfg = resolve_preset("0.20mm Balanced Strength @BBL H2D", "process")
    f_cfg = resolve_preset("PolyLite ASA @BBL H2D", "filament")

    bed_type = "Textured PEI Plate"
    m_cfg["curr_bed_type"] = bed_type
    m_cfg["support_chamber_temp_control"] = "1"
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
        "brim_type": "no_brim",
        "ironing_type": "top",
        "ironing_flow": "15%",
        "ironing_speed": "30",
    })

    # Preserve exact array length on filament_flow_ratio -> 1.00 for leak-proof ASA sealing!
    n_flow = len(f_cfg.get("filament_flow_ratio", ["0.95"]))
    f_cfg["filament_flow_ratio"] = ["1.00"] * n_flow
    f_cfg["default_filament_colour"] = ["#F98C36"]
    f_cfg["activate_chamber_temp_control"] = ["1"]

    raw_out = out_3mf.with_name(out_3mf.stem + "_raw.3mf")
    with tempfile.TemporaryDirectory(prefix="h2d_slide2x2_") as td:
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bot = export_body("Bottom Half", OUT_DIR / "2x2_Bottom_Half_V4p1.stl")
    top = export_body("Top Half", OUT_DIR / "2x2_Top_Half_V4p1.stl")
    # Center both comfortably inside H2D right-nozzle zone (X=185, Y=115 & Y=215 -> ~26 mm gap)
    in_3mf = OUT_DIR / "PumpedSlide2x2_V4p1_Input.3mf"
    out_3mf = OUT_DIR / "PumpedSlide2x2_V4p1_H2D_ASA.gcode.3mf"
    build_3mf([
        ("Bottom_Half_V4p1", bot, 185.0, 115.0),
        ("Top_Half_V4p1",    top, 185.0, 215.0),
    ], in_3mf)
    slice_h2d(in_3mf, out_3mf)
    print("Sliced ->", out_3mf)


if __name__ == "__main__":
    main()
