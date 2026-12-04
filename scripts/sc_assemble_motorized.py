"""Phase 3: Assemble Unified SolidCraft `cad/microscope_motorized.sc` with Kinematic Joints,
Rigid Groups, Gear Couplings, Timeline Folders, Exact B-Rep Interference Audit,
Parametric Ratio Stress Tests, High-Res GPU Renders, and .3mf/.stl/.step Print Exports.

Run:
  python -m scripts.sc_assemble_motorized                 # full build + audit + stress + exports + renders
  python -m scripts.sc_assemble_motorized --build-only    # build cad/microscope_motorized.sc + interference + inspect
  python -m scripts.sc_assemble_motorized --verify-only   # stress test + exports + 6 parallel renders on existing .sc
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import scripts.sc_helpers as SC
from scripts.sc_build_mod_focus import build_focus_commands
from scripts.sc_build_mod_xy import build_xy_commands

MOTORIZED_SC = SC.CAD_DIR / "microscope_motorized.sc"
EXPORTS_DIR = SC.REPO_ROOT / "exports" / "motorization_mod"
BRAIN_DIR = Path(r"C:\Users\Fish\.gemini\antigravity\brain\aaf6b3eb-5667-4140-a58d-b3f01c8fc161")
AUDIT_JSON = SC.REPO_ROOT / "scans" / "analysis" / "sc_motorized_audit.json"


def build_motorized_commands() -> List[SC.Cmd]:
    """Combine Focus Mod + XY Mod + Kinematic Component Splits + Rigid Groups + Kinematic Joints + Gear Links."""
    cmds: List[SC.Cmd] = []

    # 1. Focus Mod FIRST (as_components=True -> pattern_start_idx=1 guarantees CircularPattern1 & CircularPattern2!)
    cmds.extend(
        build_focus_commands(
            include_servo=True,
            as_components=True,
            group_folders=True,
            pattern_start_idx=1,
        )
    )

    # 2. XY Mod SECOND (all circular patterns explicitly named -> 100% order-independent!)
    cmds.extend(
        build_xy_commands(
            as_components=True,
            include_fillets=True,
            group_folders=True,
            include_servos=True,
        )
    )

    # 3. Split independently-moving reference bodies into dedicated kinematic components
    #    (done AFTER XY Mod so Stage_Y_Table stays intact for XY sketch.project!)
    cmds.append(SC.activate_component("root"))
    cmds.extend([
        SC.new_component("Microscope_Stage_XCarriage", activate=False),
        SC.cmd("component.move_bodies", bodies=["Stage_X_Carriage"], component="Microscope_Stage_XCarriage"),
        SC.new_component("Microscope_UpperY_Knob", activate=False),
        SC.cmd("component.move_bodies", bodies=["Upper_Y_Knob"], component="Microscope_UpperY_Knob"),
        SC.new_component("Microscope_LowerX_Knob", activate=False),
        SC.cmd("component.move_bodies", bodies=["Lower_X_Knob"], component="Microscope_LowerX_Knob"),
        SC.new_component("Microscope_FineFocusKnobs", activate=False),
        SC.cmd("component.move_bodies", bodies=["Fine_Focus_Knobs"], component="Microscope_FineFocusKnobs"),
    ])

    # 4. Ground stationary Microscope_Frame + Rigid Groups + Kinematic Joints + Gear Couplings
    joint_names: List[str] = []

    # Ground Frame
    cmds.append(SC.cmd("occurrence.ground", occurrence="Microscope_Frame", grounded=True))

    # Rigid Groups (each rigid_group creates as-built rigid joints between first occurrence and the rest)
    cmds.append(
        SC.cmd(
            "joint.rigid_group",
            occurrences=[
                "Microscope_Frame",
                "Mod_Focus_NeckClamp_Left",
                "Mod_Focus_NeckClamp_Right",
                "XL430_Focus_Servo",
            ],
        )
    )
    cmds.append(
        SC.cmd(
            "joint.rigid_group",
            occurrences=[
                "Microscope_Stage",
                "Mod_XY_Carrier_Bracket",
                "Mod_XY_Vise_Clamp_Bar",
                "Servo_Y_XL430",
                "Servo_X_XL430",
            ],
        )
    )
    cmds.append(
        SC.cmd(
            "joint.rigid_group",
            occurrences=["Microscope_UpperY_Knob", "Mod_XY_UpperY_Clamp_Gear"],
        )
    )
    cmds.append(
        SC.cmd(
            "joint.rigid_group",
            occurrences=["Microscope_LowerX_Knob", "Mod_XY_LowerX_Clamp_Gear"],
        )
    )
    # Fine Focus Knobs + Fine Focus Clamp Gear rigid group (100% independent of Coarse Focus Knobs!)
    cmds.append(
        SC.cmd(
            "joint.rigid_group",
            occurrences=["Microscope_FineFocusKnobs", "Mod_Focus_FineKnob_Clamp_Gear"],
        )
    )

    # Kinematic Joints (as-built at exact world axes, zero shift!)
    def _add_joint(name: str, **kwargs: Any) -> None:
        cmds.append(SC.cmd("joint.as_built", name=name, **kwargs))
        joint_names.append(name)

    # 4a. Stage Z-Focus Slider (-7.0 mm down to +4.5 mm up along world +Z)
    _add_joint(
        "Stage Z-Focus Slider",
        type="slider",
        a="Microscope_Stage",
        b="Microscope_Frame",
        at={"frame": {"origin": [0.0, 0.0, 105.0], "z": [0.0, 0.0, 1.0]}},
        limits=[["-7 mm", "4.5 mm"]],
    )
    # 4b. Stage X-Axis Slider (0 to 60 mm along world +X, riding on Microscope_Stage!)
    _add_joint(
        "Stage X-Axis Slider",
        type="slider",
        a="Microscope_Stage_XCarriage",
        b="Microscope_Stage",
        at={"frame": {"origin": [0.0, 39.5, 146.5], "z": [1.0, 0.0, 0.0]}},
        limits=[["0 mm", "60 mm"]],
    )
    # 4c. Coarse Focus Revolute (independent of Fine Focus, coaxial on X = +21 mm, Y = 90.5, Z = 98.0)
    _add_joint(
        "Coarse Focus Revolute",
        type="revolute",
        a="Microscope_FocusKnobs",
        b="Microscope_Frame",
        at={"frame": {"origin": [21.0, 90.5, 98.0], "z": [1.0, 0.0, 0.0]}},
    )
    # 4d. Fine Focus Revolute (independent of Coarse Focus, coaxial on same focus shaft axis!)
    _add_joint(
        "Fine Focus Revolute",
        type="revolute",
        a="Microscope_FineFocusKnobs",
        b="Microscope_Frame",
        at={"frame": {"origin": [-45.5, 90.5, 98.0], "z": [1.0, 0.0, 0.0]}},
    )
    # 4e. Focus Motor Pinion Revolute (defaults `at` to XL430_Focus_Servo's parametric shaft frame!)
    _add_joint(
        "Focus Pinion Revolute",
        type="revolute",
        a="Mod_Focus_Motor_Pinion",
        b="XL430_Focus_Servo",
    )
    # 4f. Upper Y-Knob Revolute & Pinion Y Revolute (defaults `at` to Servo_Y_XL430's parametric shaft!)
    _add_joint(
        "Upper Y-Knob Revolute",
        type="revolute",
        a="Microscope_UpperY_Knob",
        b="Microscope_Stage",
        at={"frame": {"origin": [45.5, 24.5, 116.0], "z": [0.0, 0.0, 1.0]}},
    )
    _add_joint(
        "Pinion Y Revolute",
        type="revolute",
        a="Mod_XY_Motor_Pinion:1",
        b="Servo_Y_XL430",
    )
    # 4g. Lower X-Knob Revolute & Pinion X Revolute (defaults `at` to Servo_X_XL430's parametric shaft!)
    _add_joint(
        "Lower X-Knob Revolute",
        type="revolute",
        a="Microscope_LowerX_Knob",
        b="Microscope_Stage",
        at={"frame": {"origin": [45.5, 24.5, 69.0], "z": [0.0, 0.0, 1.0]}},
    )
    _add_joint(
        "Pinion X Revolute",
        type="revolute",
        a="Mod_XY_Motor_Pinion:2",
        b="Servo_X_XL430",
    )

    # 4h. Live Parametric Gear Couplings (follow tooth-count parameter expressions!)
    cmds.extend([
        SC.cmd("joint.gear", a="Focus Pinion Revolute", b="Fine Focus Revolute", ra="focus_motor_teeth", rb="focus_knob_teeth"),
        SC.cmd("joint.gear", a="Pinion Y Revolute", b="Upper Y-Knob Revolute", ra="xy_motor_teeth", rb="xy_knob_teeth"),
        SC.cmd("joint.gear", a="Pinion X Revolute", b="Lower X-Knob Revolute", ra="xy_motor_teeth", rb="xy_knob_teeth"),
    ])

    # Group kinematic joints into clean named timeline folder (#68)
    cmds.append(SC.group_timeline("Kinematic Joints & Mates", joints=joint_names))

    # Solve & verify assembly joints
    cmds.append(SC.cmd("joint.solve"))
    return cmds


def _run_build_and_audit() -> Dict[str, Any]:
    t0 = time.time()
    print("[1/4] Building cad/microscope_motorized.sc (Focus + XY + Joints + Gear Links + Interference)...")
    cmds = build_motorized_commands()
    cmds.extend([
        SC.cmd("joint.list"),
        SC.cmd("component.list", compact=True),
        SC.cmd("inspect.interference", budget_s=180),
    ])
    res = SC.run_script(
        cmds,
        in_file=SC.BASE_SC,
        save_file=MOTORIZED_SC,
        param_check="strict",
        results=True,
        timeout=420,
    )
    elapsed = time.time() - t0
    step_results = res if isinstance(res, list) else (res.get("results") or [])
    j_list = step_results[-3] if len(step_results) >= 3 else {}
    c_list = step_results[-2] if len(step_results) >= 2 else {}
    interf = step_results[-1] if len(step_results) >= 1 else {}

    # Also check joint.solve result (4th from end)
    j_solve = step_results[-4] if len(step_results) >= 4 else {}

    raw_overlaps = interf.get("interferences") or []
    mod_overlaps = [
        p for p in raw_overlaps
        if any(
            tok in (p.get("a", "") + " " + p.get("b", ""))
            for tok in ("Mod_", "XY_", "XL430", "Servo_", "Focus_")
        )
    ]

    print(f"  Built & saved {MOTORIZED_SC} in {elapsed:.1f}s")
    print(f"  Joints: {len(j_list.get('joints') or [])} | Links: {len(j_list.get('links') or [])} | Solve errors={j_solve.get('errors')} conflicts={j_solve.get('conflicts')}")
    print(f"  Interference (exact B-Rep): checked={interf.get('checked')} unchecked={len(interf.get('unchecked') or [])} total_overlaps={len(raw_overlaps)} mod_overlaps={len(mod_overlaps)}")
    for p in raw_overlaps:
        print(f"    OVERLAP: {p.get('a')} <-> {p.get('b')} | vol={p.get('volume_mm3', p.get('volume'))} mm3 | box={p.get('box')}")
    return {
        "build_time_s": round(elapsed, 2),
        "joint_solve": j_solve,
        "joint_list": j_list,
        "component_list": c_list,
        "interference_default": {
            "checked": interf.get("checked"),
            "unchecked": interf.get("unchecked"),
            "total_count": len(raw_overlaps),
            "mod_count": len(mod_overlaps),
            "all_overlaps": raw_overlaps,
            "mod_overlaps": mod_overlaps,
        },
    }


def _run_ratio_stress_test() -> Dict[str, Any]:
    """Run live CLI --param gear-ratio stress test on cad/microscope_motorized.sc (xy 28:34 & focus 30:30)."""
    print("\n[2/4] Running Parametric Ratio Stress Test (--param xy_motor_teeth=28 xy_knob_teeth=34 focus_motor_teeth=30 focus_knob_teeth=30)...")
    t0 = time.time()
    stress_params = {
        "xy_motor_teeth": "28",
        "xy_knob_teeth": "34",
        "focus_motor_teeth": "30",
        "focus_knob_teeth": "30",
    }
    res = SC.run_script(
        [
            SC.cmd("joint.solve"),
            SC.cmd("inspect.interference", budget_s=180),
        ],
        in_file=MOTORIZED_SC,
        params=stress_params,
        param_check="strict",
        results=True,
        timeout=360,
    )
    step_results = res if isinstance(res, list) else (res.get("results") or [])
    j_solve = step_results[0] if len(step_results) >= 1 else {}
    interf = step_results[1] if len(step_results) >= 2 else {}
    raw_overlaps = interf.get("interferences") or []
    mod_overlaps = [
        p for p in raw_overlaps
        if any(
            tok in (p.get("a", "") + " " + p.get("b", ""))
            for tok in ("Mod_", "XY_", "XL430", "Servo_", "Focus_")
        )
    ]

    # Also eval design at stress ratios & default ratios to capture exact parametric body bbox deltas
    ev_def = SC.eval_design(MOTORIZED_SC)
    ev_str = SC.eval_design(MOTORIZED_SC, params=stress_params)
    elapsed = time.time() - t0

    print(f"  Stress test finished in {elapsed:.1f}s | solve_errors={j_solve.get('errors')} conflicts={j_solve.get('conflicts')}")
    print(f"  Stress interference: checked={interf.get('checked')} mod_overlaps={len(mod_overlaps)} total_overlaps={len(raw_overlaps)}")
    for p in mod_overlaps:
        print(f"    STRESS OVERLAP: {p.get('a')} <-> {p.get('b')} | vol={p.get('volume_mm3', p.get('volume'))}")
    return {
        "stress_params": stress_params,
        "elapsed_s": round(elapsed, 2),
        "solve_errors": j_solve.get("errors"),
        "solve_conflicts": j_solve.get("conflicts"),
        "checked": interf.get("checked"),
        "mod_overlaps": mod_overlaps,
        "total_overlaps": raw_overlaps,
        "eval_default_bodies": ev_def.get("bodies"),
        "eval_stress_bodies": ev_str.get("bodies"),
    }


def _export_printable_parts() -> Dict[str, Any]:
    """Export all 9 unique print-ready parts in .3mf, .stl (fine), and .step from standalone mod files (exact clean single-part exports!)."""
    print("\n[3/4] Exporting all 9 printable mod parts (.3mf, .stl [fine], .step) to exports/motorization_mod/...")
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Export XY 5 unique parts from cad/xy_stage_mod.sc (1 CLI call!) and Focus 4 parts from cad/focus_mod.sc (1 CLI call!)
    xy_parts = [
        ("Mod_XY_Carrier_Bracket", "Mod_XY_Carrier_Bracket"),
        ("Mod_XY_Vise_Clamp_Bar", "Mod_XY_Vise_Clamp_Bar"),
        ("Mod_XY_UpperY_Clamp_Gear", "Mod_XY_UpperY_Clamp_Gear"),
        ("Mod_XY_LowerX_Clamp_Gear", "Mod_XY_LowerX_Clamp_Gear"),
        ("Mod_XY_Motor_Pinion_Y", "Mod_XY_Motor_Pinion"),
    ]
    focus_parts = [
        ("Mod_Focus_NeckClamp_Left", "Mod_Focus_NeckClamp_Left"),
        ("Mod_Focus_NeckClamp_Right", "Mod_Focus_NeckClamp_Right"),
        ("Mod_Focus_FineKnob_Clamp_Gear", "Mod_Focus_FineKnob_Clamp_Gear"),
        ("Mod_Focus_Motor_Pinion", "Mod_Focus_Motor_Pinion"),
    ]

    exported: List[Dict[str, Any]] = []
    for src_sc, part_list in [
        (SC.CAD_DIR / "xy_stage_mod.sc", xy_parts),
        (SC.CAD_DIR / "focus_mod.sc", focus_parts),
    ]:
        ecmds: List[SC.Cmd] = []
        for body_name, file_stem in part_list:
            for ext, fmt_cmd, extra in [
                ("3mf", "file.export_3mf", {"quality": "fine"}),
                ("stl", "file.export_stl", {"quality": "fine"}),
                ("step", "file.export_step", {}),
            ]:
                out_p = EXPORTS_DIR / f"{file_stem}.{ext}"
                ecmds.append(SC.cmd(fmt_cmd, path=str(out_p), bodies=[body_name], **extra))
                exported.append({"part": file_stem, "body": body_name, "format": ext, "path": str(out_p)})
        SC.run_script(ecmds, in_file=src_sc, param_check="strict", timeout=300)

    # Verify every exported file is non-empty
    for item in exported:
        p = Path(item["path"])
        item["bytes"] = p.stat().st_size if p.exists() else 0
        if item["bytes"] == 0:
            raise RuntimeError(f"Export missing or empty: {p}")

    elapsed = time.time() - t0
    print(f"  Exported {len(exported)} files (9 parts x 3 formats) in {elapsed:.1f}s -> {EXPORTS_DIR}")
    return {"elapsed_s": round(elapsed, 2), "count": len(exported), "files": exported}


def _cam(target: List[float], azim_deg: float, elev_deg: float, dist: float, fov: float = 32.0) -> Dict[str, Any]:
    """Build SolidCraft camera dict from (target, azimuth_deg, elevation_deg, distance).
    SolidCraft camera uses yaw/pitch in radians (yaw=0 looks from +Y or +X; verify convention:
    in sc_build_mod_xy.py, yaw/pitch are radians!). Let's use explicit eye-derived yaw/pitch:
      eye_dir from target = (cos(pitch)*sin(yaw), -cos(pitch)*cos(yaw), sin(pitch)) -> match sc_build_mod_xy!
    """
    return {
        "target": target,
        "yaw": round(math.radians(azim_deg), 6),
        "pitch": round(math.radians(elev_deg), 6),
        "distance": float(dist),
        "fov": round(math.radians(fov), 6),
    }


def _snapshot_one(sc_path: Path, out_png: Path, camera: Dict[str, Any], width: int = 1600, height: int = 1200) -> Tuple[str, float]:
    t0 = time.time()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    args = [
        SC.SC_EXE, "snapshot", str(sc_path),
        "--out", str(out_png),
        "--width", str(width), "--height", str(height),
        "--camera", json.dumps(camera),
        "--no-grid", "--no-axes", "--quality", "fine",
    ]
    proc = subprocess.run(args, capture_output=True, text=True, timeout=240)
    if proc.returncode != 0:
        raise RuntimeError(f"snapshot failed ({out_png.name}): {proc.stderr.strip()} | {proc.stdout.strip()}")
    return out_png.name, round(time.time() - t0, 1)


def _render_all_6_views() -> Dict[str, str]:
    """Render 6 high-res PNGs in parallel straight into Coordinator Brain artifact folder."""
    print("\n[4/4] Rendering 6 high-res GPU snapshots in parallel...")
    BRAIN_DIR.mkdir(parents=True, exist_ok=True)

    # Verified SolidCraft yaw convention (radians):
    #   yaw =  0    -> Front (-Y)       yaw = -pi/2 (-90 deg) -> Right (+X)
    #   yaw = +pi/2 -> Left  (-X)       yaw = +-pi  (+-180)   -> Rear  (+Y)
    shots: List[Tuple[str, Dict[str, Any], int, int]] = [
        # 1. Full 3/4 front-right isometric of complete motorized microscope (generous margins top & bottom)
        ("sc_mod_iso.png", _cam([6.0, 10.0, 186.0], -46.0, 16.0, 670.0, fov=36.0), 1400, 1600),
        # 2. Front-right close-up of XY bracket, Bay 1/2 clamp, both XL430s & meshed 32T:32T spur gears
        ("sc_mod_xy_closeup.png", _cam([68.0, 8.0, 106.0], -50.0, 16.0, 215.0, fov=35.0), 1600, 1200),
        # 3. Underside view showing Bay 1/2 pocket lugs, vise clamp, lower X-knob gear & bellows clearance
        ("sc_mod_xy_underside.png", _cam([60.0, 8.0, 98.0], -64.0, -32.0, 200.0, fov=36.0), 1600, 1200),
        # 4. Left-side close-up showing neck clamp, tucked Focus XL430, coarse knob clearance & 24T:36T fine focus gears
        ("sc_mod_focus_left.png", _cam([-38.0, 92.0, 123.0], 68.0, 12.0, 235.0, fov=35.0), 1600, 1200),
        # 5. Rear-left 3/4 view showing 2-piece neck clamp behind spine, TTL cable clip & full focus mod
        ("sc_mod_rear_clamps.png", _cam([-4.0, 88.0, 148.0], 145.0, 18.0, 420.0, fov=36.0), 1500, 1300),
        # 6. Rear-right detailed close-up looking into BOTH meshed XY 32T:32T involute spur gear trains & bellows clearance
        ("sc_mod_gears_detail.png", _cam([54.0, 14.0, 98.0], -152.0, 10.0, 175.0, fov=34.0), 1600, 1200),
    ]

    rendered: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(_snapshot_one, MOTORIZED_SC, BRAIN_DIR / fname, cam, w, h): fname
            for fname, cam, w, h in shots
        }
        for fut in as_completed(futs):
            fname, dt = fut.result()
            rendered[fname] = str(BRAIN_DIR / fname)
            print(f"  [PNG] {fname:26s} ({dt:4.1f}s) -> {BRAIN_DIR / fname}")
    return rendered


def main() -> None:
    build_only = "--build-only" in sys.argv
    verify_only = "--verify-only" in sys.argv
    renders_only = "--renders-only" in sys.argv
    skip_exports = "--skip-exports" in sys.argv

    report: Dict[str, Any] = {}
    if AUDIT_JSON.exists() and (verify_only or renders_only):
        report = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))

    if renders_only:
        report["renders"] = _render_all_6_views()
        AUDIT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved Phase 3 Renders -> {AUDIT_JSON}")
        return

    if not verify_only:
        report["build"] = _run_build_and_audit()
        AUDIT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not build_only:
        report["stress_test"] = _run_ratio_stress_test()
        AUDIT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not skip_exports:
            report["exports"] = _export_printable_parts()
            AUDIT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["renders"] = _render_all_6_views()
        AUDIT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nSaved Phase 3 Audit Report -> {AUDIT_JSON}")


if __name__ == "__main__":
    main()
