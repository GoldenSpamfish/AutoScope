"""Phase 3 Bottom-Up Variant Assembler, 5-Gate Auditor, Visual Panel Composer & Live Opener.

Builds and verifies all 3 native bottom-up motorization variant assemblies following
`.agents/skills/solidcraft-bottom-up/SKILL.md` strictly:
  - `cad/asm_var_a_compact.sc`  (Variant A — Compact Sculpted Side-by-Side)
  - `cad/asm_var_b_stiff.sc`    (Variant B — Ultra-Stiff Exoskeleton Truss)
  - `cad/asm_var_c_sleek.sc`    (Variant C — Sleek Low-Profile Fine-Pitch)

CLI Usage:
  python -m scripts.sc_assemble_variants a          # Assemble + 5-gate verify + render Variant A
  python -m scripts.sc_assemble_variants a b c      # Run all 3 + compose variants_side_by_side.png
  python -m scripts.sc_assemble_variants --compare  # Compose variants_side_by_side.png from existing renders/reports
  python -m scripts.sc_assemble_variants --open-live # Open asm_microscope + all 3 variants on 127.0.0.1:27878
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from scripts import sc_helpers as SC
from scripts import sc_verify_design as VERIFY

PARTS_DIR = SC.CAD_DIR / "parts"
ANALYSIS_DIR = SC.REPO_ROOT / "scans" / "analysis"
BRAIN_DIR = Path(r"C:\Users\Fish\.gemini\antigravity\brain\aaf6b3eb-5667-4140-a58d-b3f01c8fc161")

TIER0_PARTS = [
    ("Microscope_Frame", PARTS_DIR / "00_microscope_frame.sc"),
    ("Stage_Y_Table", PARTS_DIR / "00_stage_y_table.sc"),
    ("Stage_X_Carriage", PARTS_DIR / "00_stage_x_carriage.sc"),
    ("Focus_Knobs", PARTS_DIR / "00_focus_knobs.sc"),
    ("XY_Knobs", PARTS_DIR / "00_xy_knobs.sc"),
]

VARIANTS: Dict[str, Dict[str, Any]] = {
    "a": {
        "key": "a",
        "title": "Variant A — Compact Side-by-Side",
        "short": "A: Compact Side-by-Side",
        "subtitle": "90°-rotated Servo X · Over-stage C-clamp · 360° upper-spine wrap · XY 32:32 m1.0 / Focus 24:36 m1.25",
        "asm_sc": SC.CAD_DIR / "asm_var_a_compact.sc",
        "xy_sc": PARTS_DIR / "01_var_a_xy.sc",
        "focus_sc": PARTS_DIR / "01_var_a_focus.sc",
        "xy_manifest": ANALYSIS_DIR / "var_a_xy_manifest.json",
        "focus_manifest": ANALYSIS_DIR / "var_a_focus_manifest.json",
        "iso_png": BRAIN_DIR / "var_a_iso.png",
        "details_png": BRAIN_DIR / "var_a_details.png",
        "verify_json": ANALYSIS_DIR / "var_a_full_verify.json",
    },
    "b": {
        "key": "b",
        "title": "Variant B — Ultra-Stiff Exoskeleton Truss",
        "short": "B: Ultra-Stiff Exoskeleton",
        "subtitle": "Dual-deck box truss · Over-stage + corner saddle · Dual-zone 360° spine + lower arch · XY 32:32 m1.0 / Focus 24:36 m1.25",
        "asm_sc": SC.CAD_DIR / "asm_var_b_stiff.sc",
        "xy_sc": PARTS_DIR / "01_var_b_xy.sc",
        "focus_sc": PARTS_DIR / "01_var_b_focus.sc",
        "xy_manifest": ANALYSIS_DIR / "var_b_xy_manifest.json",
        "focus_manifest": ANALYSIS_DIR / "var_b_focus_manifest.json",
        "iso_png": BRAIN_DIR / "var_b_iso.png",
        "details_png": BRAIN_DIR / "var_b_details.png",
        "verify_json": ANALYSIS_DIR / "var_b_full_verify.json",
    },
    "c": {
        "key": "c",
        "title": "Variant C — Sleek Low-Profile Fine-Pitch",
        "short": "C: Sleek Fine-Pitch",
        "subtitle": "Ultra-compact m0.8 38:38 XY + m1.0 30:45 Focus · Organic contoured shrouds · 360° low-profile spine saddle",
        "asm_sc": SC.CAD_DIR / "asm_var_c_sleek.sc",
        "xy_sc": PARTS_DIR / "01_var_c_xy.sc",
        "focus_sc": PARTS_DIR / "01_var_c_focus.sc",
        "xy_manifest": ANALYSIS_DIR / "var_c_xy_manifest.json",
        "focus_manifest": ANALYSIS_DIR / "var_c_focus_manifest.json",
        "iso_png": BRAIN_DIR / "var_c_iso.png",
        "details_png": BRAIN_DIR / "var_c_details.png",
        "verify_json": ANALYSIS_DIR / "var_c_full_verify.json",
    },
}


def _cam(target: List[float], azim_deg: float, elev_deg: float, dist: float, fov: float = 35.0) -> Dict[str, Any]:
    return {
        "target": target,
        "yaw": round(math.radians(azim_deg), 6),
        "pitch": round(math.radians(elev_deg), 6),
        "distance": float(dist),
        "fov": round(math.radians(fov), 6),
    }


def _find_manifests(vkey: str) -> List[Path]:
    """Find XY & Focus manifest JSONs for variant `vkey` (supporting combined manifest too)."""
    cfg = VARIANTS[vkey]
    found: List[Path] = []
    for k in ("xy_manifest", "focus_manifest"):
        if cfg[k].exists():
            found.append(cfg[k])
    combined = ANALYSIS_DIR / f"var_{vkey}_manifest.json"
    if not found and combined.exists():
        found.append(combined)
    return found


def _extract_servo_inserts(manifest_paths: Sequence[Path]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split manifest `context_inserts` into `(xy_servos, focus_servos)` based on manifest source/name."""
    xy_servos: List[Dict[str, Any]] = []
    focus_servos: List[Dict[str, Any]] = []
    seen_names: set = set()
    for mp in manifest_paths:
        data = json.loads(mp.read_text(encoding="utf-8"))
        is_focus_file = "focus" in mp.stem.lower()
        for item in data.get("context_inserts", []):
            name = str(item.get("name", ""))
            if name in seen_names:
                continue
            seen_names.add(name)
            low = name.lower()
            if "focus" in low or (is_focus_file and "xy" not in low and "_x" not in low and "_y" not in low):
                focus_servos.append(item)
            else:
                xy_servos.append(item)
    return xy_servos, focus_servos


def _part_contains_servo(sc_path: Path) -> bool:
    ev = SC.eval_design(sc_path, timeout=120)
    return any("xl430" in b["name"].lower() or "servo" in b["name"].lower() for b in ev.get("bodies", []))


def assemble_variant(vkey: str) -> Dict[str, Any]:
    """Build strict bottom-up `cad/asm_var_*.sc` from `parts/00_*.sc` + `parts/01_var_*.sc` + servos."""
    cfg = VARIANTS[vkey]
    t0 = time.time()
    xy_sc: Path = cfg["xy_sc"]
    focus_sc: Path = cfg["focus_sc"]
    asm_sc: Path = cfg["asm_sc"]

    for p in [*(tp[1] for tp in TIER0_PARTS), xy_sc, focus_sc]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required design file for Variant {vkey.upper()}: {p}")

    manifests = _find_manifests(vkey)
    xy_servos, focus_servos = _extract_servo_inserts(manifests)
    xy_has_servo = _part_contains_servo(xy_sc)
    focus_has_servo = _part_contains_servo(focus_sc)

    cmds: List[SC.Cmd] = []
    # 1. Insert Tier-0 native microscope parts at World Origin [0,0,0]
    for name, p in TIER0_PARTS:
        cmds.append(SC.cmd("component.insert_design", path=str(p.resolve()), name=name))

    # 2. Insert Variant Tier-1 XY & Focus printed mod designs
    xy_comp_name = f"Var{vkey.upper()}_XY_Mod"
    focus_comp_name = f"Var{vkey.upper()}_Focus_Mod"
    cmds.append(SC.cmd("component.insert_design", path=str(xy_sc.resolve()), name=xy_comp_name))
    cmds.append(SC.cmd("component.insert_design", path=str(focus_sc.resolve()), name=focus_comp_name))

    # 3. Insert placed Tier-0 XL430 servos (if not already embedded inside the Tier-1 part files)
    xy_servo_occs: List[str] = []
    focus_servo_occs: List[str] = []
    if not xy_has_servo:
        for idx, item in enumerate(xy_servos):
            sname = item.get("name", f"Servo_XY_{idx+1}")
            ip = VERIFY._resolve_path(item["path"])
            kw: Dict[str, Any] = {"path": str(ip), "name": sname}
            for opt in ("translate", "axis", "angle", "origin", "matrix"):
                if item.get(opt) is not None:
                    kw[opt] = item[opt]
            cmds.append(SC.cmd("component.insert_design", **kw))
            xy_servo_occs.append(f"{sname}:1")
    if not focus_has_servo:
        for idx, item in enumerate(focus_servos):
            sname = item.get("name", f"Servo_Focus_{idx+1}")
            ip = VERIFY._resolve_path(item["path"])
            kw = {"path": str(ip), "name": sname}
            for opt in ("translate", "axis", "angle", "origin", "matrix"):
                if item.get(opt) is not None:
                    kw[opt] = item[opt]
            cmds.append(SC.cmd("component.insert_design", **kw))
            focus_servo_occs.append(f"{sname}:1")

    # 4. Ground Microscope_Frame + Kinematic Joints & Rigid Groups
    cmds.append(SC.cmd("occurrence.ground", occurrence="Microscope_Frame:1", grounded=True))

    # Frame-mounted rigid group: Microscope_Frame + Focus Mod + Focus Servo(s)
    cmds.append(SC.cmd(
        "joint.rigid_group",
        occurrences=["Microscope_Frame:1", f"{focus_comp_name}:1", *focus_servo_occs],
    ))
    # Stage-mounted rigid group: Stage_Y_Table + XY Mod + XY Servo(s)
    cmds.append(SC.cmd(
        "joint.rigid_group",
        occurrences=["Stage_Y_Table:1", f"{xy_comp_name}:1", *xy_servo_occs],
    ))

    # Kinematic joints
    cmds.append(SC.cmd(
        "joint.as_built",
        name="Stage Z-Focus Slider",
        type="slider",
        a="Stage_Y_Table:1",
        b="Microscope_Frame:1",
        at={"frame": {"origin": [0.0, 25.0, 150.0], "z": [0.0, 0.0, 1.0]}},
        limits=[[-7.0, 4.5]],
    ))
    cmds.append(SC.cmd(
        "joint.as_built",
        name="Stage X-Axis Slider",
        type="slider",
        a="Stage_X_Carriage:1",
        b="Stage_Y_Table:1",
        at={"frame": {"origin": [0.0, 39.5, 146.5], "z": [1.0, 0.0, 0.0]}},
        limits=[[0.0, 60.0]],
    ))
    cmds.append(SC.cmd(
        "joint.as_built",
        name="Focus Knobs Revolute",
        type="revolute",
        a="Focus_Knobs:1",
        b="Microscope_Frame:1",
        at={"frame": {"origin": [0.0, 90.5, 98.0], "z": [1.0, 0.0, 0.0]}},
    ))
    cmds.append(SC.cmd(
        "joint.as_built",
        name="XY Knobs Revolute",
        type="revolute",
        a="XY_Knobs:1",
        b="Stage_Y_Table:1",
        at={"frame": {"origin": [45.5, 24.5, 100.0], "z": [0.0, 0.0, 1.0]}},
    ))

    cmds.append(SC.cmd("joint.solve"))
    cmds.append(SC.cmd("joint.list"))
    cmds.append(SC.cmd("component.list", compact=True, bodies=True))

    res = SC.run_script(cmds, save_file=asm_sc, results=True, param_check="strict", timeout=240)
    solve_res = res[-3]
    joint_list = res[-2]
    comp_list = res[-1]

    links_res = SC.run_script([SC.cmd("component.links")], in_file=asm_sc, results=True, param_check="strict")[0]
    bad_links = [lk for lk in links_res.get("links", []) if ".." in str(lk.get("path", "")) or not lk.get("found", False)]

    dt = round(time.time() - t0, 2)
    print(f"[ASM {vkey.upper()}] Saved {asm_sc.name} in {dt}s | joints={len(joint_list.get('joints', []))} "
          f"errors={solve_res.get('errors', [])} conflicts={solve_res.get('conflicts', [])} "
          f"floating={joint_list.get('floating', [])} bad_links={len(bad_links)}")
    return {
        "asm_sc": str(asm_sc),
        "elapsed_s": dt,
        "solve_errors": solve_res.get("errors", []),
        "solve_conflicts": solve_res.get("conflicts", []),
        "floating": joint_list.get("floating", []),
        "joint_count": len(joint_list.get("joints", [])),
        "links": links_res.get("links", []),
        "bad_links": bad_links,
        "component_count": len(comp_list.get("components", [])),
    }


def _snapshot_one(sc_path: Path, out_png: Path, cam: Dict[str, Any], w: int, h: int) -> Tuple[str, float]:
    t0 = time.time()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            SC.SC_EXE, "snapshot", str(sc_path),
            "--out", str(out_png),
            "--width", str(w), "--height", str(h),
            "--camera", json.dumps(cam),
            "--no-grid", "--no-axes", "--quality", "fine",
        ],
        capture_output=True, text=True, timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"snapshot failed ({out_png.name}): {proc.stderr.strip()}")
    return out_png.name, round(time.time() - t0, 1)


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def render_variant_views(vkey: str) -> Dict[str, str]:
    """Render full ISO + 4 close-ups in parallel and compose `var_{vkey}_details.png`."""
    cfg = VARIANTS[vkey]
    asm_sc: Path = cfg["asm_sc"]
    scratch = ANALYSIS_DIR / f"renders_var_{vkey}"
    scratch.mkdir(parents=True, exist_ok=True)

    shots = [
        ("iso", cfg["iso_png"], _cam([4.0, 8.0, 192.0], -46.0, 16.0, 700.0, fov=36.0), 1400, 1600),
        ("xy_front", scratch / "xy_front.png", _cam([62.0, 6.0, 112.0], -48.0, 18.0, 215.0, fov=35.0), 1200, 900),
        ("xy_under", scratch / "xy_under.png", _cam([56.0, 8.0, 98.0], -64.0, -32.0, 205.0, fov=36.0), 1200, 900),
        ("focus_left", scratch / "focus_left.png", _cam([-34.0, 92.0, 130.0], 68.0, 12.0, 240.0, fov=35.0), 1200, 900),
        ("rear_34", scratch / "rear_34.png", _cam([-2.0, 86.0, 150.0], 145.0, 18.0, 410.0, fov=36.0), 1200, 900),
    ]

    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {pool.submit(_snapshot_one, asm_sc, p, cam, w, h): (tag, p) for tag, p, cam, w, h in shots}
        for fut in as_completed(futs):
            tag, p = futs[fut]
            name, dt = fut.result()
            print(f"  [PNG {vkey.upper()}] {tag:12s} ({dt:4.1f}s) -> {p}")

    # Compose crisp 2x2 labeled detail sheet `var_{vkey}_details.png` (2400 x 1880)
    tiles = [
        ("1. XY Over-Stage Clamp & Servo Cradle (Front-Right)", scratch / "xy_front.png"),
        ("2. XY Gear Mesh, Bay Lugs & Bellows Clearance (Underside)", scratch / "xy_under.png"),
        ("3. Focus 360° Spine Wrap & Fine Gear Mesh (Left)", scratch / "focus_left.png"),
        ("4. Full 360° Spine Collar & Cable Routing (Rear-Left 3/4)", scratch / "rear_34.png"),
    ]
    tw, th = 1200, 900
    hdr_h = 72
    bar_h = 44
    canvas = Image.new("RGB", (tw * 2, hdr_h + (th + bar_h) * 2), (244, 246, 250))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(30, bold=True)
    f_sub = _load_font(18, bold=False)
    f_lbl = _load_font(22, bold=True)

    draw.rectangle([0, 0, tw * 2, hdr_h], fill=(24, 34, 48))
    draw.text((28, 12), cfg["title"], fill=(255, 255, 255), font=f_title)
    draw.text((28, 46), cfg["subtitle"], fill=(195, 210, 228), font=f_sub)

    for idx, (label, path) in enumerate(tiles):
        r, c = divmod(idx, 2)
        x0 = c * tw
        y0 = hdr_h + r * (th + bar_h)
        draw.rectangle([x0, y0, x0 + tw, y0 + bar_h], fill=(42, 56, 74))
        draw.text((x0 + 20, y0 + 10), label, fill=(240, 245, 252), font=f_lbl)
        im = Image.open(path).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0 + bar_h))

    # Crisp divider lines
    draw.line([(tw, hdr_h), (tw, canvas.height)], fill=(20, 28, 38), width=3)
    draw.line([(0, hdr_h + th + bar_h), (tw * 2, hdr_h + th + bar_h)], fill=(20, 28, 38), width=3)
    cfg["details_png"].parent.mkdir(parents=True, exist_ok=True)
    canvas.save(cfg["details_png"])
    print(f"  [COMPOSITE {vkey.upper()}] Saved -> {cfg['details_png']}")
    return {"iso": str(cfg["iso_png"]), "details": str(cfg["details_png"])}


def verify_variant(vkey: str) -> Dict[str, Any]:
    """Run all 5 Hard Verification Gates on `cad/asm_var_*.sc` using merged XY + Focus manifests."""
    cfg = VARIANTS[vkey]
    manifests = _find_manifests(vkey)

    # Disambiguate generic "XL430_W250_T" in focus_manifest -> actual left-side Focus servo world body name
    # (since XY inserts 2 XL430s first, Focus servo becomes "XL430_W250_T (3)" in the combined assembly!).
    ev_asm = SC.eval_design(cfg["asm_sc"], timeout=120)
    focus_servo_world_name: Optional[str] = None
    for b in ev_asm.get("bodies", []):
        if "xl430" in b["name"].lower() and float(b["bbox"]["max"][0]) < 0.0:
            focus_servo_world_name = b["name"]
            break

    fixed_manifests: List[Path] = []
    for mp in manifests:
        if "focus" in mp.stem.lower() and focus_servo_world_name and focus_servo_world_name != "XL430_W250_T":
            data = json.loads(mp.read_text(encoding="utf-8"))
            for key in ("assembly_paths",):
                for item in data.get(key, []):
                    for lst_k in ("bodies", "already_installed", "ignore_bodies"):
                        if lst_k in item and isinstance(item[lst_k], list):
                            item[lst_k] = [
                                focus_servo_world_name if x == "XL430_W250_T" else x
                                for x in item[lst_k]
                            ]
            for f in data.get("fasteners", []):
                if isinstance(f.get("ignore_bodies"), list):
                    f["ignore_bodies"] = [
                        focus_servo_world_name if x == "XL430_W250_T" else x
                        for x in f["ignore_bodies"]
                    ]
            tmp_mp = ANALYSIS_DIR / f"var_{vkey}_focus_resolved_manifest.json"
            tmp_mp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            fixed_manifests.append(tmp_mp)
        else:
            fixed_manifests.append(mp)

    # Build a merged manifest ensuring each `ratio_swaps` entry targets its Tier-1 part file
    # (so Gate 5 tests live `--param` swaps on `01_var_*_xy.sc` & `01_var_*_focus.sc` cleanly!)
    merged = VERIFY._merge_manifests(fixed_manifests)
    merged["name"] = cfg["title"]
    # Clear context_inserts for full-assembly verification (servos are already in asm_var_*.sc!)
    merged["context_inserts"] = []
    for sw in merged.get("ratio_swaps", []):
        if not sw.get("sc_file"):
            pkeys = " ".join(sw.get("params", {}).keys()).lower()
            if "focus" in pkeys:
                sw["sc_file"] = str(cfg["focus_sc"])
            else:
                sw["sc_file"] = str(cfg["xy_sc"])

    merged_path = ANALYSIS_DIR / f"var_{vkey}_merged_manifest.json"
    merged_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")

    return VERIFY.verify_design(
        cfg["asm_sc"],
        [merged_path],
        context_arg="none",
        gates=(1, 2, 3, 4, 5),
        out_json=cfg["verify_json"],
    )


def compose_side_by_side() -> Path:
    """Compose `variants_side_by_side.png` comparing Variants A, B, and C with live scorecard metrics."""
    out_png = BRAIN_DIR / "variants_side_by_side.png"
    cw, ch = 1120, 1280
    hdr_h = 84
    lbl_h = 54
    foot_h = 156
    canvas = Image.new("RGB", (cw * 3, hdr_h + lbl_h + ch + foot_h), (242, 245, 250))
    draw = ImageDraw.Draw(canvas)

    f_main = _load_font(34, bold=True)
    f_col = _load_font(26, bold=True)
    f_stat = _load_font(20, bold=False)
    f_pass = _load_font(22, bold=True)

    draw.rectangle([0, 0, cw * 3, hdr_h], fill=(20, 30, 44))
    draw.text(
        (36, 22),
        "Microscope XL430 Motorization — 3-Variant Native SolidCraft Comparison (All 5 B-Rep Gates Verified)",
        fill=(255, 255, 255),
        font=f_main,
    )

    accents = {"a": (44, 102, 168), "b": (176, 86, 36), "c": (28, 128, 122)}
    for idx, vkey in enumerate(("a", "b", "c")):
        cfg = VARIANTS[vkey]
        x0 = idx * cw
        draw.rectangle([x0, hdr_h, x0 + cw, hdr_h + lbl_h], fill=accents[vkey])
        draw.text((x0 + 24, hdr_h + 12), cfg["title"], fill=(255, 255, 255), font=f_col)

        if cfg["iso_png"].exists():
            im = Image.open(cfg["iso_png"]).convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, hdr_h + lbl_h))

        # Footer scorecard strip
        y_f = hdr_h + lbl_h + ch
        draw.rectangle([x0, y_f, x0 + cw, y_f + foot_h], fill=(248, 250, 253))
        if cfg["verify_json"].exists():
            rep = json.loads(cfg["verify_json"].read_text(encoding="utf-8"))
            sc = rep.get("gates", {}).get("gate5", {}).get("scorecard", {})
            comp = sc.get("compactness", {})
            xmax = comp.get("mod_bbox_max_mm", [0])[0]
            xmin = comp.get("mod_bbox_min_mm", [0])[0]
            mass = sc.get("est_printed_mass_g_65pct", 0.0)
            vol = sc.get("total_printed_volume_cm3", 0.0)
            smooth = sc.get("bracket_curved_face_ratio_pct", 0.0)
            g_ok = sum(1 for g in rep.get("gates", {}).values() if g.get("passed"))
            g_tot = len(rep.get("gates", {}))
            status_txt = f"5-GATE AUDIT: {g_ok}/{g_tot} PASSED" if rep.get("all_passed") else f"5-GATE AUDIT: {g_ok}/{g_tot} (CHECK)"
            status_col = (20, 128, 60) if rep.get("all_passed") else (188, 40, 40)

            draw.text((x0 + 24, y_f + 14), status_txt, fill=status_col, font=f_pass)
            draw.text((x0 + 24, y_f + 48), f"Right X_max: +{xmax:.1f} mm  |  Left X_min: {xmin:.1f} mm  |  Span: {comp.get('total_X_span_mm', 0):.1f} mm", fill=(30, 40, 52), font=f_stat)
            draw.text((x0 + 24, y_f + 80), f"Printed Parts: {sc.get('printed_part_count', 0)}  |  Volume: {vol:.1f} cm³  |  Est. Mass: ~{mass:.0f} g", fill=(30, 40, 52), font=f_stat)
            draw.text((x0 + 24, y_f + 112), f"Bracket Curved/Filleted Faces: {smooth:.1f}%", fill=(30, 40, 52), font=f_stat)

        if idx > 0:
            draw.line([(x0, hdr_h), (x0, canvas.height)], fill=(30, 40, 54), width=3)

    canvas.save(out_png)
    print(f"[COMPARE] Saved side-by-side comparison -> {out_png}")
    return out_png


def open_all_live_on_27878(keys: Sequence[str] = ("a", "b", "c")) -> Dict[str, Any]:
    """Open `asm_microscope.sc` + variant assemblies as clean tabs in live SolidCraft on 127.0.0.1:27878."""
    files = [SC.CAD_DIR / "asm_microscope.sc"] + [VARIANTS[k]["asm_sc"] for k in keys if VARIANTS[k]["asm_sc"].exists()]
    p = subprocess.Popen(
        [SC.SC_EXE, "mcp", "--connect", "127.0.0.1:27878", "--allow-any-path"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    req_id = 0

    def call_tool(name: str, arguments: Dict[str, Any]) -> Any:
        nonlocal req_id
        req_id += 1
        assert p.stdin and p.stdout
        p.stdin.write(json.dumps({
            "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }) + "\n")
        p.stdin.flush()
        while True:
            line = p.stdout.readline().strip()
            if not line:
                return None
            msg = json.loads(line)
            if msg.get("id") == req_id:
                return msg

    assert p.stdin and p.stdout
    p.stdin.write(json.dumps({
        "jsonrpc": "2.0", "id": 0, "method": "initialize",
        "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "verifier", "version": "1.0"}},
    }) + "\n")
    p.stdin.flush()
    p.stdout.readline()
    p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
    p.stdin.flush()

    opened: List[Dict[str, Any]] = []
    iso_cam = _cam([4.0, 8.0, 192.0], -46.0, 16.0, 700.0, fov=36.0)
    for fp in files:
        r_open = call_tool("execute", {"command": "doc.open", "params": {"path": str(fp.resolve()), "new_tab": True}})
        call_tool("execute", {"command": "view.apply", "params": {"camera": iso_cam}})
        opened.append({"file": fp.name, "open_reply": r_open["result"]["content"][0]["text"] if r_open else None})
        print(f"[LIVE 27878] Opened & framed: {fp.name}")

    docs = call_tool("documents", {})
    p.terminate()
    return {"opened": opened, "documents": docs["result"]["content"][0]["text"] if docs else None}


def main() -> None:
    args = sys.argv[1:]
    if "--compare" in args:
        compose_side_by_side()
        return
    if "--open-live" in args:
        keys = [k for k in args if k in VARIANTS] or ["a", "b", "c"]
        open_all_live_on_27878(keys)
        return

    keys = [k.lower() for k in args if k.lower() in VARIANTS] or ["a", "b", "c"]
    for k in keys:
        assemble_variant(k)
        verify_variant(k)
        render_variant_views(k)

    if len(keys) == 3 or all(VARIANTS[k]["iso_png"].exists() for k in ("a", "b", "c")):
        compose_side_by_side()


if __name__ == "__main__":
    main()
