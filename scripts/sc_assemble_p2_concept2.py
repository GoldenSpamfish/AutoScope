"""Pass 2 Concept 2 Bottom-Up Assembly Builder, Manifest Generator & Full 4-Tool Suite Runner.

Builds pure bottom-up `cad/asm_pass2_concept2.sc` (ZERO part-modeling features!) from:
  - Tier 0 (`cad/parts/00_*.sc`): Microscope Frame, Stage Y, Stage X, XY Knobs, Focus Knobs, 3x XL430
  - Tier 1 (`cad/parts/02_*.sc`): XY Open Carrier, XY Saddle Clamp, Focus Open L-Plate, Focus Collar Right,
    XY Herringbone Gears (4 bodies), Focus Herringbone Gears (2 bodies)

Then dynamically generates verification manifests & FEA loadcases from the 3 builders' metadata JSONs
(`p2_xy_plates_meta.json`, `p2_focus_plates_meta.json`, `p2_gears_meta.json`) and runs the FULL
4-Tool Engineering Verification Suite:
  1. Core 5-Gate B-Rep Verifier (`scripts/sc_verify_design.py`, Gates 1-5)
  2. Tool 3 B-Rep DFM & Fillet Linter (`scripts/sc_dfm_lint.py`)
  3. Tool 2 Autonomous Assembleability Planner & GIF Animator (`scripts/sc_assembly_planner.py`)
  4. Tool 1 Contact/Friction 3D Voxel FEA (`scripts/sc_fea_check.py`)

Plus high-res GPU renders (`p2_c2_iso.png`, `p2_c2_details.png`, `p2_c2_herringbone_closeup.png`)
and live SolidCraft tab open on `127.0.0.1:27878`.

CLI Usage:
  python -m scripts.sc_assemble_p2_concept2                 # Full build + 4-tool suite + renders + live open
  python -m scripts.sc_assemble_p2_concept2 --asm-only      # Build assembly + renders only
  python -m scripts.sc_assemble_p2_concept2 --suite-only    # Run 4-tool suite on existing assembly
  python -m scripts.sc_assemble_p2_concept2 --no-live       # Skip live 27878 tab open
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

ASM_SC = SC.CAD_DIR / "asm_pass2_concept2.sc"

# Default Concept 2 XL430 World Matrices (overridden automatically if builder meta supplies exact matrices)
DEFAULT_SERVOS: Dict[str, List[float]] = {
    "XL430_XY_Y": [1.0, 0.0, 0.0, 45.5, 0.0, 1.0, 0.0, -7.5, 0.0, 0.0, 1.0, 89.0],
    "XL430_XY_X": [-1.0, 0.0, 0.0, 77.5, 0.0, 1.0, 0.0, 24.5, 0.0, 0.0, -1.0, 92.5],
    "XL430_Focus": [0.0, 0.0, -1.0, -45.8, 1.0, 0.0, 0.0, 90.5, 0.0, -1.0, 0.0, 135.5],
}

TIER0_PARTS = [
    ("Microscope_Frame", PARTS_DIR / "00_microscope_frame.sc"),
    ("Stage_Y_Table", PARTS_DIR / "00_stage_y_table.sc"),
    ("Stage_X_Carriage", PARTS_DIR / "00_stage_x_carriage.sc"),
    ("XY_Knobs", PARTS_DIR / "00_xy_knobs.sc"),
    ("Focus_Knobs", PARTS_DIR / "00_focus_knobs.sc"),
]

TIER1_P2_PARTS = [
    ("P2_XY_OpenDeck_Carrier", PARTS_DIR / "02_xy_open_carrier.sc"),
    ("P2_XY_FrontRight_Saddle", PARTS_DIR / "02_xy_saddle_clamp.sc"),
    ("P2_XY_ServoX_Wing", PARTS_DIR / "02_xy_servox_wing.sc"),
    ("P2_Focus_OpenLPlate_Left", PARTS_DIR / "02_focus_open_lplate.sc"),
    ("P2_Focus_Collar_Right", PARTS_DIR / "02_focus_collar_right.sc"),
    ("P2_XY_Herringbone_Gears", PARTS_DIR / "02_xy_herringbone_gears.sc"),
    ("P2_Focus_Herringbone_Gears", PARTS_DIR / "02_focus_herringbone_gears.sc"),
]


def _cam(target: List[float], azim_deg: float, elev_deg: float, dist: float, fov: float = 35.0) -> Dict[str, Any]:
    return {
        "target": target,
        "yaw": round(math.radians(azim_deg), 6),
        "pitch": round(math.radians(elev_deg), 6),
        "distance": float(dist),
        "fov": round(math.radians(fov), 6),
    }


def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _load_all_metas() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    return (
        _load_json_if_exists(ANALYSIS_DIR / "p2_xy_plates_meta.json"),
        _load_json_if_exists(ANALYSIS_DIR / "p2_focus_plates_meta.json"),
        _load_json_if_exists(ANALYSIS_DIR / "p2_gears_meta.json"),
    )


def _resolve_servo_matrices(xy_meta: Dict[str, Any], focus_meta: Dict[str, Any]) -> Dict[str, List[float]]:
    mats = dict(DEFAULT_SERVOS)
    for m in (xy_meta, focus_meta):
        for k in ("servos", "servo_matrices", "xl430_matrices"):
            sm = m.get(k)
            if isinstance(sm, dict):
                for sk, sv in sm.items():
                    if isinstance(sv, list) and len(sv) in (12, 16):
                        mats[sk] = [float(x) for x in sv]
                    elif isinstance(sv, dict) and isinstance(sv.get("matrix"), list):
                        mats[sk] = [float(x) for x in sv["matrix"]]
    return mats


def build_p2_assembly() -> Dict[str, Any]:
    """Assemble pure bottom-up `cad/asm_pass2_concept2.sc` with zero modeling features."""
    t0 = time.time()
    xy_meta, focus_meta, gears_meta = _load_all_metas()
    servo_mats = _resolve_servo_matrices(xy_meta, focus_meta)

    for _, p in TIER0_PARTS + TIER1_P2_PARTS + [("XL430", PARTS_DIR / "00_xl430_w250_t.sc")]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required Pass 2 part: {p}")

    cmds: List[SC.Cmd] = [SC.cmd("file.new", name="Pass2_Concept2_Herringbone")]

    # 1. Insert Tier-0 Microscope Parts
    for name, p in TIER0_PARTS:
        cmds.append(SC.insert_design(p, name=name))

    # 2. Insert 3x Tier-0 XL430 Servos at exact Concept 2 world poses
    xl_path = PARTS_DIR / "00_xl430_w250_t.sc"
    for sname in ("XL430_XY_Y", "XL430_XY_X", "XL430_Focus"):
        cmds.append(SC.insert_design(xl_path, name=sname, matrix=servo_mats[sname]))

    # 3. Insert all 6 Tier-1 Pass 2 Concept 2 Parts at World Origin [0, 0, 0]
    for name, p in TIER1_P2_PARTS:
        cmds.append(SC.insert_design(p, name=name))

    # 4. Ground Microscope Frame + Rigid Groups + Kinematic Joints
    cmds.append(SC.cmd("occurrence.ground", occurrence="Microscope_Frame:1", grounded=True))

    cmds.append(SC.cmd(
        "joint.rigid_group",
        occurrences=[
            "Microscope_Frame:1",
            "P2_Focus_OpenLPlate_Left:1",
            "P2_Focus_Collar_Right:1",
            "XL430_Focus:1",
            "P2_Focus_Herringbone_Gears:1",
        ],
    ))
    cmds.append(SC.cmd(
        "joint.rigid_group",
        occurrences=[
            "Stage_Y_Table:1",
            "P2_XY_OpenDeck_Carrier:1",
            "P2_XY_FrontRight_Saddle:1",
            "P2_XY_ServoX_Wing:1",
            "XL430_XY_Y:1",
            "XL430_XY_X:1",
            "P2_XY_Herringbone_Gears:1",
        ],
    ))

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
    cmds.append(SC.cmd("inspect.measure"))

    res = SC.run_script(cmds, save_file=ASM_SC, results=True, param_check="strict", timeout=240)
    solve_res, joint_list, comp_list, meas_res = res[-4], res[-3], res[-2], res[-1]
    links_res = SC.run_script([SC.cmd("component.links")], in_file=ASM_SC, results=True, param_check="strict")[0]
    bad_links = [lk for lk in links_res.get("links", []) if ".." in str(lk.get("path", "")) or not lk.get("found", False)]

    dt = round(time.time() - t0, 2)
    bodies = meas_res.get("bodies", [])
    print(f"[ASM P2] Saved {ASM_SC.name} in {dt}s | bodies={len(bodies)} joints={len(joint_list.get('joints', []))} "
          f"errors={solve_res.get('errors', [])} conflicts={solve_res.get('conflicts', [])} "
          f"floating={joint_list.get('floating', [])} bad_links={len(bad_links)}")

    return {
        "asm_sc": str(ASM_SC),
        "elapsed_s": dt,
        "body_count": len(bodies),
        "body_names": [b["name"] for b in bodies],
        "bodies": bodies,
        "solve_errors": solve_res.get("errors", []),
        "solve_conflicts": solve_res.get("conflicts", []),
        "floating": joint_list.get("floating", []),
        "joint_count": len(joint_list.get("joints", [])),
        "links": links_res.get("links", []),
        "bad_links": bad_links,
    }


def _size_to_dias(size_str: str) -> Tuple[float, float]:
    s = str(size_str).upper().strip()
    if "M2.5" in s or "M2_5" in s:
        return 4.5, 2.5
    if "M2" in s:
        return 3.8, 2.0
    if "M4" in s:
        return 7.0, 4.0
    return 5.5, 3.0


def _normalize_fastener(raw: Dict[str, Any], default_stage: str = "on_microscope") -> Dict[str, Any]:
    """Normalize diverse builder bolt metadata dicts into sc_verify_design / sc_assembly_planner format."""
    origin = raw.get("origin_xyz") or raw.get("head_xyz") or raw.get("entry_xyz")
    # Prefer explicit outward `driver_approach_dir` when provided (frame-builder uses axis_dir as inward!)
    axis = raw.get("driver_approach_dir") or raw.get("driver_dir") or raw.get("axis_dir") or raw.get("axis")
    def_hd, def_sd = _size_to_dias(raw.get("size", "M3"))
    raw_stage = str(raw.get("stage", default_stage)).lower()
    stage = "bench" if "bench" in raw_stage else raw_stage
    out: Dict[str, Any] = {
        "name": str(raw.get("name") or raw.get("id") or "Bolt"),
        "origin_xyz": [float(c) for c in origin],
        "axis_dir": [float(c) for c in axis],
        "head_dia": float(raw.get("head_dia", raw.get("head_dia_mm", def_hd))),
        "shaft_dia": float(raw.get("shaft_dia", raw.get("bolt_dia_mm", def_sd))),
        "shaft_len": float(raw.get("shaft_len", raw.get("shaft_len_mm", raw.get("length_mm", 16.0)))),
        "driver_reach_mm": float(raw.get("driver_reach_mm", 40.0)),
        "stage": stage,
    }
    for opt in ("start_offset_mm", "ignore_bodies", "pins_parts", "bench_subassembly"):
        if raw.get(opt) is not None:
            out[opt] = raw[opt]
    return out


def _remap_servo_refs(lst: List[str], servo_y: str, servo_x: str, servo_f: str, *, is_focus: bool = False) -> List[str]:
    out: List[str] = []
    for x in lst:
        if x in ("XL430_Focus", "Servo_Focus"):
            out.append(servo_f)
        elif x in ("XL430_XY_X", "Servo_X", "XL430_W250_T (2)"):
            out.append(servo_x)
        elif x in ("XL430_XY_Y", "Servo_Y"):
            out.append(servo_y)
        elif x == "XL430_W250_T" and is_focus:
            out.append(servo_f)
        else:
            out.append(x)
    return out


def _collect_fasteners_from_meta(
    meta: Dict[str, Any],
    *,
    keys: Sequence[str] = ("fasteners", "bolts", "clamp_bolts", "servo_bolts", "gear_fasteners"),
    servo_y: str = "XL430_W250_T",
    servo_x: str = "XL430_W250_T (2)",
    servo_f: str = "XL430_W250_T (3)",
    is_focus: bool = False,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for k in keys:
        items = meta.get(k)
        if isinstance(items, list):
            for raw in items:
                if isinstance(raw, dict) and (raw.get("origin_xyz") or raw.get("head_xyz") or raw.get("entry_xyz")):
                    f = _normalize_fastener(raw)
                    for lk in ("pins_parts", "ignore_bodies"):
                        if isinstance(f.get(lk), list):
                            f[lk] = _remap_servo_refs(f[lk], servo_y, servo_x, servo_f, is_focus=is_focus)
                    out.append(f)
        elif isinstance(items, dict):
            for sub_list in items.values():
                if isinstance(sub_list, list):
                    for raw in sub_list:
                        if isinstance(raw, dict) and (raw.get("origin_xyz") or raw.get("head_xyz")):
                            f = _normalize_fastener(raw)
                            for lk in ("pins_parts", "ignore_bodies"):
                                if isinstance(f.get(lk), list):
                                    f[lk] = _remap_servo_refs(f[lk], servo_y, servo_x, servo_f, is_focus=is_focus)
                            out.append(f)
    return out


def _extract_fea_bolts(meta: Dict[str, Any], default_head: str, default_tap: str, default_axis: List[float]) -> List[Dict[str, Any]]:
    """Extract M3 clamp preload bolts (head_xyz + tap_xyz) for sc_fea_check.py."""
    raw_list = meta.get("fea_bolts") or meta.get("clamp_bolts") or []
    if not raw_list:
        raw_list = [
            f for f in meta.get("fasteners", [])
            if isinstance(f, dict)
            and str(f.get("stage", "")).lower() == "on_microscope"
            and f.get("head_xyz") and f.get("tap_xyz")
            and str(f.get("size", "M3")).upper().startswith("M3")
        ]
    out: List[Dict[str, Any]] = []
    for idx, b in enumerate(raw_list):
        if isinstance(b, dict) and b.get("head_xyz") and b.get("tap_xyz"):
            pins = b.get("pins_parts") or []
            bname = str(b.get("name") or b.get("id") or f"Clamp_M3_{idx+1}")
            if "wing" in bname.lower() or any("wing" in str(p).lower() for p in pins):
                wing_p = next((p for p in pins if "wing" in str(p).lower()), "P2_XY_ServoX_Wing")
                car_p = next((p for p in pins if p != wing_p), default_tap)
                head_b = b.get("head_body") or car_p
                tap_b = b.get("tap_body") or b.get("direct_tap_part") or wing_p
            else:
                tap_b = b.get("tap_body") or b.get("direct_tap_part") or default_tap
                head_b = b.get("head_body") or next((p for p in pins if p != tap_b), default_head)
            axis = b.get("driver_approach_dir") or b.get("axis_dir") or default_axis
            out.append({
                "name": bname,
                "head_body": head_b,
                "tap_body": tap_b,
                "head_xyz": [float(c) for c in b["head_xyz"]],
                "tap_xyz": [float(c) for c in b["tap_xyz"]],
                "axis_dir": [float(c) for c in axis],
                "preload_N": float(b.get("preload_N", 150.0)),
                "bolt_dia_mm": 3.0,
                "patch_radius_mm": 4.2,
            })
    return out


def generate_manifests_and_loadcases(asm_info: Dict[str, Any]) -> Dict[str, Path]:
    """Generate `p2_xy_manifest.json`, `p2_focus_manifest.json`, `p2_fea_xy.json`, `p2_fea_focus.json`."""
    xy_meta, focus_meta, gears_meta = _load_all_metas()
    all_names = asm_info["body_names"]
    body_map = {b["name"]: b for b in asm_info["bodies"]}

    # Discover exact world body names for the 3 XL430 servos by X coordinate
    servo_y_body = next((b["name"] for b in asm_info["bodies"] if "xl430" in b["name"].lower() and b["bbox"]["min"][0] > 20 and b["bbox"]["max"][0] < 65), "XL430_W250_T")
    servo_x_body = next((b["name"] for b in asm_info["bodies"] if "xl430" in b["name"].lower() and b["bbox"]["max"][0] > 70), "XL430_W250_T (2)")
    servo_f_body = next((b["name"] for b in asm_info["bodies"] if "xl430" in b["name"].lower() and b["bbox"]["max"][0] < 0), "XL430_W250_T (3)")

    # Collect fasteners from all 3 metadata files
    xy_fasteners = _collect_fasteners_from_meta(xy_meta, servo_y=servo_y_body, servo_x=servo_x_body, servo_f=servo_f_body)
    focus_fasteners = _collect_fasteners_from_meta(focus_meta, servo_y=servo_y_body, servo_x=servo_x_body, servo_f=servo_f_body, is_focus=True)

    # Identify XY and Focus printed body names present in assembly
    xy_carrier = next((n for n in all_names if "xy_opendeck" in n.lower() or "xy_open" in n.lower()), "P2_XY_OpenDeck_Carrier")
    xy_saddle = next((n for n in all_names if "saddle" in n.lower()), "P2_XY_FrontRight_Saddle")
    xy_wing = next((n for n in all_names if "servox_wing" in n.lower() or "wing" in n.lower()), "P2_XY_ServoX_Wing")
    xy_upper_g = next((n for n in all_names if "uppery" in n.lower()), "P2_XY_UpperY_Gear")
    xy_lower_g = next((n for n in all_names if "lowerx" in n.lower()), "P2_XY_LowerX_Gear")
    xy_pin_y = next((n for n in all_names if "piniony" in n.lower() or "pinion_y" in n.lower()), "P2_XY_PinionY")
    xy_pin_x = next((n for n in all_names if "pinionx" in n.lower() or "pinion_x" in n.lower()), "P2_XY_PinionX")

    fc_left = next((n for n in all_names if "openlplate" in n.lower() or "focus_open" in n.lower()), "P2_Focus_OpenLPlate_Left")
    fc_right = next((n for n in all_names if "collar_right" in n.lower() or "focus_collar" in n.lower()), "P2_Focus_Collar_Right")
    fc_knob_g = next((n for n in all_names if "focus_knob" in n.lower()), "P2_Focus_KnobGear")
    fc_pin = next((n for n in all_names if "focus_pinion" in n.lower()), "P2_Focus_Pinion")

    # Mark bench servo M2.5 bolts with `installed_after` (used ONLY by Gate 3 static probe;
    # Tool 2 Assembly Planner ignores `installed_after` and causally proves Servo -> M2.5 -> Pinion -> M2!)
    for f in xy_fasteners:
        nm = f["name"].lower()
        if "servoy" in nm and "m25" in nm:
            f["installed_after"] = [xy_pin_y]
        elif "servox" in nm and "m25" in nm:
            f["installed_after"] = [xy_pin_x]
            if f.get("pins_parts"):
                f["pins_parts"] = [xy_wing if p == xy_carrier else p for p in f["pins_parts"]]
    for f in focus_fasteners:
        nm = f["name"].lower()
        if "focus_servo" in nm:
            f["installed_after"] = [fc_pin]

    # Add XY & Focus gear fasteners with explicit pins_parts & correct bench/on_microscope stages
    for gf in _collect_fasteners_from_meta(gears_meta, keys=("xy_fasteners",), servo_y=servo_y_body, servo_x=servo_x_body, servo_f=servo_f_body):
        nm = gf["name"].lower()
        if "uy_pinch" in nm:
            gf.setdefault("pins_parts", [xy_upper_g])
        elif "lx_pinch" in nm:
            gf.setdefault("pins_parts", [xy_lower_g])
        elif "py_m2" in nm:
            gf["stage"] = "bench"
            gf.setdefault("pins_parts", [xy_pin_y, servo_y_body])
            gf["installed_after"] = [xy_saddle, xy_wing]
        elif "px_m2" in nm:
            # Pinion X faces -Z only ~12 mm above white microscope base -> install on bench!
            gf["stage"] = "bench"
            gf.setdefault("pins_parts", [xy_pin_x, servo_x_body])
            gf["installed_after"] = [xy_carrier, xy_saddle]
        xy_fasteners.append(gf)

    for gf in _collect_fasteners_from_meta(gears_meta, keys=("focus_fasteners",), servo_y=servo_y_body, servo_x=servo_x_body, servo_f=servo_f_body, is_focus=True):
        nm = gf["name"].lower()
        if "fkg_pinch" in nm:
            gf.setdefault("pins_parts", [fc_knob_g])
        elif "fp_m2" in nm:
            gf.setdefault("pins_parts", [fc_pin, servo_f_body])
        focus_fasteners.append(gf)

    p2_xy_manifest = {
        "name": "Pass 2 Concept 2 — XY Open Plate + Portal Wing + Herringbone Gears",
        "mod_bodies": [xy_carrier, xy_saddle, xy_wing, xy_upper_g, xy_lower_g, xy_pin_y, xy_pin_x, servo_y_body, servo_x_body],
        "printed_bodies": [xy_carrier, xy_saddle, xy_wing, xy_upper_g, xy_lower_g, xy_pin_y, xy_pin_x],
        "slew": {
            "stage_x_bodies": ["Stage_X_Carriage"],
            "stage_x_travels": [0.0, 60.0],
            "stage_yz_bodies": [xy_carrier, xy_saddle, xy_wing, xy_upper_g, xy_lower_g, xy_pin_y, xy_pin_x, servo_y_body, servo_x_body],
            "stage_yz_corners": [[-15.0, -7.0], [-15.0, 4.5], [15.0, -7.0], [15.0, 4.5]],
            "rotating_gears": [
                {
                    "name": "XY_UpperY_Herringbone_32T",
                    "body": xy_upper_g,
                    "origin": [45.5, 24.5, 113.2],
                    "axis": [0.0, 0.0, 1.0],
                    "clamped_knob": "Upper_Y_Knob",
                    "coupled_pinion": {"body": xy_pin_y, "origin": [45.5, -7.5, 113.2], "axis": [0.0, 0.0, 1.0], "ratio": -1.0},
                },
                {
                    "name": "XY_LowerX_Herringbone_32T",
                    "body": xy_lower_g,
                    "origin": [45.5, 24.5, 68.3],
                    "axis": [0.0, 0.0, 1.0],
                    "clamped_knob": "Lower_X_Knob",
                    "coupled_pinion": {"body": xy_pin_x, "origin": [77.5, 24.5, 68.3], "axis": [0.0, 0.0, 1.0], "ratio": -1.0},
                },
            ],
        },
        "fasteners": xy_fasteners,
        "assembly_paths": [
            {
                "name": "Install_XY_UpperY_Gear",
                "bodies": [xy_upper_g],
                "waypoints": [[0, 0, -1, 61.9, 10], [1, 0, 0, 55.0, 6]],
                "stage_z_offset_mm": 4.5,
                "ignore_bodies": [xy_carrier, xy_saddle, xy_wing, servo_y_body, servo_x_body, xy_pin_y, xy_pin_x, xy_lower_g],
            },
            {
                "name": "Install_XY_LowerX_Gear",
                "bodies": [xy_lower_g],
                "waypoints": [[0, 0, -1, 17.0, 4], [1, 0, 0, 55.0, 6]],
                "stage_z_offset_mm": 4.5,
                "ignore_bodies": [xy_carrier, xy_saddle, xy_wing, servo_y_body, servo_x_body, xy_pin_y, xy_pin_x],
            },
            {
                "name": "Install_XY_Carrier_SubAsm",
                "bodies": [xy_carrier, servo_y_body, xy_pin_y],
                "vector": [0, -1, 0],
                "distance_mm": 65.0,
                "steps": 7,
                "ignore_bodies": [xy_saddle, xy_wing, servo_x_body, xy_pin_x],
            },
            {
                "name": "Install_XY_ServoX_Wing_SubAsm",
                "bodies": [xy_wing, servo_x_body, xy_pin_x],
                "vector": [1, 0, 0],
                "distance_mm": 55.0,
                "steps": 6,
                "ignore_bodies": [xy_saddle],
            },
            {
                "name": "Install_XY_Saddle_Clamp",
                "bodies": [xy_saddle],
                "vector": [1, -1, 0],
                "distance_mm": 50.0,
                "steps": 6,
            },
        ],
        "ratio_swaps": [
            {"name": "XY_Herringbone_30_34", "sc_file": str(PARTS_DIR / "02_xy_herringbone_gears.sc"), "params": {"xy_motor_teeth": "30", "xy_knob_teeth": "34"}},
        ],
    }

    p2_focus_manifest = {
        "name": "Pass 2 Concept 2 — Focus Open L-Plate + 360° Collar + Herringbone Gears",
        "mod_bodies": [fc_left, fc_right, fc_knob_g, fc_pin, servo_f_body],
        "printed_bodies": [fc_left, fc_right, fc_knob_g, fc_pin],
        "slew": {
            "stage_x_bodies": [],
            "stage_x_travels": [],
            "stage_yz_bodies": [],
            "stage_yz_corners": [[-15.0, -7.0], [-15.0, 4.5], [15.0, -7.0], [15.0, 4.5]],
            "rotating_gears": [
                {
                    "name": "Focus_Herringbone_36T",
                    "body": fc_knob_g,
                    "origin": [-70.8, 90.5, 98.0],
                    "axis": [1.0, 0.0, 0.0],
                    "clamped_knob": "Fine_Focus_Knobs",
                    "coupled_pinion": {"body": fc_pin, "origin": [-70.8, 90.5, 135.5], "axis": [1.0, 0.0, 0.0], "ratio": -1.5},
                },
            ],
        },
        "fasteners": focus_fasteners,
        "assembly_paths": [
            {"name": "Install_Focus_OpenLPlate_SubAsm", "bodies": [fc_left, servo_f_body], "vector": [-1, 0, 0], "distance_mm": 55.0, "steps": 7, "ignore_bodies": [fc_knob_g, fc_pin]},
            {"name": "Install_Focus_Collar_Right", "bodies": [fc_right], "vector": [1, 0, 0], "distance_mm": 50.0, "steps": 6},
            {"name": "Install_Focus_KnobGear", "bodies": [fc_knob_g], "vector": [-1, 0, 0], "distance_mm": 40.0, "steps": 6, "ignore_bodies": [fc_pin]},
            {"name": "Install_Focus_Pinion", "bodies": [fc_pin], "vector": [0, 0, 1], "distance_mm": 55.0, "steps": 6},
        ],
        "ratio_swaps": [
            {"name": "Focus_Herringbone_30_30", "sc_file": str(PARTS_DIR / "02_focus_herringbone_gears.sc"), "params": {"focus_motor_teeth": "30", "focus_knob_teeth": "30"}},
        ],
    }

    # Build FEA loadcases (reading exact clamp + wing bolts & servo mounts from builder metas when present!)
    fea_xy_bolts = _extract_fea_bolts(xy_meta, xy_saddle, xy_carrier, [0.0, 0.0, 1.0])
    fea_fc_bolts = _extract_fea_bolts(focus_meta, fc_right, fc_left, [1.0, 0.0, 0.0])

    p2_fea_xy = {
        "name": "Pass 2 Concept 2 XY (Open Plate + Dual-Lip Saddle + Portal Servo-X Wing)",
        "deformable_bodies": [xy_carrier, xy_saddle, xy_wing],
        "rigid_bodies": ["Stage_Y_Table"],
        "bolts": fea_xy_bolts,
        "servos": xy_meta.get("fea_servos") or [
            {
                "name": "Servo_Y",
                "body": xy_carrier,
                "horn_xyz": [45.5, -7.5, 113.2],
                "knob_xyz": [45.5, 24.5, 113.2],
                "shaft_axis": [0.0, 0.0, 1.0],
                "r_pitch_mm": 16.0,
                "pressure_angle_deg": 20.0,
                "mount_holes_xyz": [
                    [34.5, -39.5, 108.0],
                    [56.5, -39.5, 108.0],
                    [34.5, 0.5, 108.0],
                    [56.5, 0.5, 108.0],
                ],
                "patch_radius_mm": 4.0,
            },
            {
                "name": "Servo_X",
                "body": xy_wing,
                "horn_xyz": [77.5, 24.5, 68.3],
                "knob_xyz": [45.5, 24.5, 68.3],
                "shaft_axis": [0.0, 0.0, -1.0],
                "r_pitch_mm": 16.0,
                "pressure_angle_deg": 20.0,
                "mount_holes_xyz": [
                    [66.5, -7.5, 73.6],
                    [88.5, -7.5, 73.6],
                    [66.5, 32.5, 73.6],
                    [88.5, 32.5, 73.6],
                ],
                "patch_radius_mm": 4.0,
            },
        ],
        "bump_loads": [
            {"name": "Lateral_Bump_10N", "body": xy_wing, "xyz": [92.0, 22.0, 82.0], "force_N": [6.0, 6.0, -5.2915], "patch_radius_mm": 7.0}
        ],
        "views": {
            "iso1": {"azim": -42.0, "elev": 26.0, "label": "Front-Right Iso (Open Plate & Portal Wing)"},
            "iso2": {"azim": 142.0, "elev": 24.0, "label": "Rear-Left Iso (Dual-Lip Saddle & Spine Wall)"},
            "defl": {"azim": -65.0, "elev": 14.0, "label": "Side-Oblique Deformed View"},
            "contact": {"azim": 130.0, "elev": 32.0, "label": "Stage Contact Interface (Stick/Slip/Lift-Off)"},
        },
    }

    p2_fea_focus = {
        "name": "Pass 2 Concept 2 Focus (Open Vertical L-Plate + 360° Spine Collar)",
        "deformable_bodies": [fc_left, fc_right],
        "rigid_bodies": ["Microscope_Frame"],
        "bolts": fea_fc_bolts,
        "servos": focus_meta.get("fea_servos") or [
            {
                "name": "Focus_Servo",
                "body": fc_left,
                "horn_xyz": [-70.8, 90.5, 135.5],
                "knob_xyz": [-70.8, 90.5, 98.0],
                "shaft_axis": [-1.0, 0.0, 0.0],
                "r_pitch_mm": 15.0,
                "pressure_angle_deg": 20.0,
                "mount_holes_xyz": [
                    [-64.7, 79.5, 127.5],
                    [-64.7, 101.5, 127.5],
                    [-64.7, 79.5, 167.5],
                    [-64.7, 101.5, 167.5],
                ],
                "patch_radius_mm": 4.0,
            }
        ],
        "bump_loads": [
            {"name": "Lateral_Bump_10N", "body": fc_left, "xyz": [-64.0, 90.5, 126.0], "force_N": [-5.0, -7.0, -5.0990], "patch_radius_mm": 7.0}
        ],
        "views": {
            "iso1": {"azim": -138.0, "elev": 22.0, "label": "Front-Left Iso (Open L-Plate & Flange)"},
            "iso2": {"azim": 38.0, "elev": 26.0, "label": "Rear-Right Iso (360° Spine Collar)"},
            "defl": {"azim": -170.0, "elev": 12.0, "label": "Front-Oblique Deformed View"},
            "contact": {"azim": 45.0, "elev": 28.0, "label": "Spine Collar Contact (Stick/Slip/Lift-Off)"},
        },
    }

    paths = {
        "xy_manifest": ANALYSIS_DIR / "p2_xy_manifest.json",
        "focus_manifest": ANALYSIS_DIR / "p2_focus_manifest.json",
        "fea_xy": ANALYSIS_DIR / "p2_fea_xy_loadcase.json",
        "fea_focus": ANALYSIS_DIR / "p2_fea_focus_loadcase.json",
    }
    paths["xy_manifest"].write_text(json.dumps(p2_xy_manifest, indent=2), encoding="utf-8")
    paths["focus_manifest"].write_text(json.dumps(p2_focus_manifest, indent=2), encoding="utf-8")
    paths["fea_xy"].write_text(json.dumps(p2_fea_xy, indent=2), encoding="utf-8")
    paths["fea_focus"].write_text(json.dumps(p2_fea_focus, indent=2), encoding="utf-8")
    print(f"[MANIFESTS] Generated XY ({len(xy_fasteners)} bolts), Focus ({len(focus_fasteners)} bolts), "
          f"FEA XY ({len(fea_xy_bolts)} clamp bolts), FEA Focus ({len(fea_fc_bolts)} clamp bolts)")
    return paths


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
    for fp in (["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"] if bold else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]):
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def render_p2_views() -> Dict[str, str]:
    """Render Hero ISO + Herringbone Close-Up + 2x2 Detail Composite Sheet directly into Brain dir."""
    scratch = ANALYSIS_DIR / "renders_p2_concept2"
    scratch.mkdir(parents=True, exist_ok=True)
    BRAIN_DIR.mkdir(parents=True, exist_ok=True)

    iso_png = BRAIN_DIR / "p2_c2_iso.png"
    hb_png = BRAIN_DIR / "p2_c2_herringbone_closeup.png"
    details_png = BRAIN_DIR / "p2_c2_details.png"

    shots = [
        ("iso", iso_png, _cam([4.0, 8.0, 192.0], -46.0, 16.0, 700.0, fov=36.0), 1400, 1600),
        ("xy_front", scratch / "xy_front.png", _cam([60.0, 6.0, 112.0], -46.0, 18.0, 215.0, fov=35.0), 1200, 900),
        ("xy_under", scratch / "xy_under.png", _cam([56.0, 12.0, 90.0], -60.0, -30.0, 195.0, fov=36.0), 1200, 900),
        ("focus_left", scratch / "focus_left.png", _cam([-38.0, 92.0, 128.0], 68.0, 12.0, 235.0, fov=35.0), 1200, 900),
        ("rear_34", scratch / "rear_34.png", _cam([-2.0, 84.0, 148.0], 145.0, 18.0, 400.0, fov=36.0), 1200, 900),
        ("hb_focus", scratch / "hb_focus.png", _cam([-68.0, 90.5, 116.0], 78.0, 6.0, 140.0, fov=34.0), 1200, 900),
        ("hb_xy", scratch / "hb_xy.png", _cam([61.5, 24.5, 68.0], -52.0, -34.0, 120.0, fov=34.0), 1200, 900),
    ]

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_snapshot_one, ASM_SC, p, cam, w, h): tag for tag, p, cam, w, h in shots}
        for fut in as_completed(futs):
            tag = futs[fut]
            name, dt = fut.result()
            print(f"  [PNG P2] {tag:12s} ({dt:4.1f}s) -> {name}")

    # Compose 2x2 Detail Composite Sheet
    tiles = [
        ("1. XY Open Sculpted Plate & 2.2 mm Seam Saddle (Front-Right)", scratch / "xy_front.png"),
        ("2. XY Herringbone Mesh & Open Underside Servo Shelf", scratch / "xy_under.png"),
        ("3. Focus Open Vertical L-Plate & 24T:36T Herringbone Mesh (Left)", scratch / "focus_left.png"),
        ("4. 360° Upper-Spine Collar & Open Rear Profile (Rear-Left 3/4)", scratch / "rear_34.png"),
    ]
    tw, th, hdr_h, bar_h = 1200, 900, 72, 44
    canvas = Image.new("RGB", (tw * 2, hdr_h + (th + bar_h) * 2), (244, 246, 250))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, tw * 2, hdr_h], fill=(20, 48, 46))
    draw.text((28, 12), "Pass 2 — Concept 2 (Open Sculpted Plate + True Herringbone Gears)", fill=(255, 255, 255), font=_load_font(30, True))
    draw.text((28, 46), "Zero Box Cages · Fridge_Bracket Truss Pockets · Interior-First Fillets · 2.2 mm Split Seams · β=25° Herringbone Gears", fill=(200, 232, 226), font=_load_font(18))
    for idx, (lbl, tp) in enumerate(tiles):
        r, c = divmod(idx, 2)
        x0, y0 = c * tw, hdr_h + r * (th + bar_h)
        draw.rectangle([x0, y0, x0 + tw, y0 + bar_h], fill=(38, 68, 64))
        draw.text((x0 + 20, y0 + 10), lbl, fill=(242, 248, 246), font=_load_font(22, True))
        canvas.paste(Image.open(tp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (x0, y0 + bar_h))
    draw.line([(tw, hdr_h), (tw, canvas.height)], fill=(20, 32, 30), width=3)
    draw.line([(0, hdr_h + th + bar_h), (tw * 2, hdr_h + th + bar_h)], fill=(20, 32, 30), width=3)
    canvas.save(details_png)

    # Compose 2-up Herringbone Close-up Sheet
    hb_canvas = Image.new("RGB", (tw * 2, hdr_h + bar_h + th), (244, 246, 250))
    hd = ImageDraw.Draw(hb_canvas)
    hd.rectangle([0, 0, tw * 2, hdr_h], fill=(20, 48, 46))
    hd.text((28, 18), "True Native β=25° Herringbone Gear Meshes (Self-Centering Double-Helical Chevrons)", fill=(255, 255, 255), font=_load_font(30, True))
    for idx, (lbl, tp) in enumerate([
        ("Left Focus: 24T:36T @ m=1.25 mm (β=±25°, W=8.0 mm)", scratch / "hb_focus.png"),
        ("Underside Lower X: 32T:32T @ m=1.0 mm (β=±25°, W=6.2 mm)", scratch / "hb_xy.png"),
    ]):
        x0 = idx * tw
        hd.rectangle([x0, hdr_h, x0 + tw, hdr_h + bar_h], fill=(38, 68, 64))
        hd.text((x0 + 20, hdr_h + 10), lbl, fill=(242, 248, 246), font=_load_font(22, True))
        hb_canvas.paste(Image.open(tp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (x0, hdr_h + bar_h))
    hd.line([(tw, hdr_h), (tw, hb_canvas.height)], fill=(20, 32, 30), width=3)
    hb_canvas.save(hb_png)

    print(f"  [COMPOSITE P2] Saved -> {details_png} & {hb_png}")
    return {"iso": str(iso_png), "details": str(details_png), "herringbone": str(hb_png)}


def run_full_4tool_suite(paths: Dict[str, Path]) -> Dict[str, Any]:
    """Run Gates 1-5 + Tool 3 DFM + Tool 2 Planner + Tool 1 FEA (XY & Focus) via unified CLI!"""
    py = sys.executable
    out_report = ANALYSIS_DIR / "p2_c2_full_suite_report.json"

    # 1. Core 5-Gate Verification + DFM + Planner + FEA via unified sc_verify_design.py --full-suite!
    cmd = [
        py, "-u", "-m", "scripts.sc_verify_design",
        str(ASM_SC),
        "--manifest", str(paths["xy_manifest"]), str(paths["focus_manifest"]),
        "--context", "none",
        "--full-suite",
        "--fea-loadcases", str(paths["fea_xy"]), str(paths["fea_focus"]),
        "--artifact-dir", str(BRAIN_DIR),
        "--out", str(out_report),
    ]
    print("\n=== RUNNING UNIFIED 4-TOOL FULL SUITE ON asm_pass2_concept2.sc ===")
    proc = subprocess.run(cmd, text=True)
    print(f"Full suite exited rc={proc.returncode}")

    # Copy audit artifacts to clean short p2_c2_* filenames in Brain dir alongside renders
    import shutil
    aliases = {
        "asm_pass2_concept2_dfm_audit.png": "p2_c2_dfm_audit.png",
        "asm_pass2_concept2_assembly_storyboard.png": "p2_c2_assembly_storyboard.png",
        "asm_pass2_concept2_assembly.gif": "p2_c2_assembly.gif",
        "asm_pass2_concept2_fea_p2_fea_xy_loadcase.png": "p2_c2_fea_xy.png",
        "asm_pass2_concept2_fea_p2_fea_focus_loadcase.png": "p2_c2_fea_focus.png",
    }
    for src_n, dst_n in aliases.items():
        sp, dp = BRAIN_DIR / src_n, BRAIN_DIR / dst_n
        if sp.exists():
            shutil.copy2(sp, dp)
    return json.loads(out_report.read_text(encoding="utf-8")) if out_report.exists() else {"rc": proc.returncode}


def open_p2_live() -> None:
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

    iso_cam = _cam([4.0, 8.0, 192.0], -46.0, 16.0, 700.0, fov=36.0)
    call_tool("execute", {"command": "doc.open", "params": {"path": str(ASM_SC.resolve()), "new_tab": True}})
    call_tool("execute", {"command": "view.apply", "params": {"camera": iso_cam}})
    print(f"[LIVE 27878] Opened & framed: {ASM_SC.name}")
    p.terminate()


def main() -> None:
    args = sys.argv[1:]
    asm_only = "--asm-only" in args
    suite_only = "--suite-only" in args
    no_live = "--no-live" in args

    if not suite_only:
        asm_info = build_p2_assembly()
        render_p2_views()
    else:
        ev = SC.eval_design(ASM_SC, timeout=180)
        asm_info = {"body_names": [b["name"] for b in ev["bodies"]], "bodies": ev["bodies"]}

    paths = generate_manifests_and_loadcases(asm_info)
    if not asm_only:
        run_full_4tool_suite(paths)
    if not no_live:
        open_p2_live()


if __name__ == "__main__":
    main()
