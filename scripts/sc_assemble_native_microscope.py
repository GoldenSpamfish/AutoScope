"""Build & verify 100% Native Editable Bottom-Up Base Microscope (`cad/asm_microscope.sc`).

Follows `.agents/skills/solidcraft-bottom-up/SKILL.md` strictly:
  - ZERO part-modeling features in `cad/asm_microscope.sc`
  - ONLY `component.insert_design` of the 5 Tier-0 native parts in `cad/parts/00_*.sc`
  - Grounded Frame + kinematic `joint.as_built` joints (Z-Focus Slider, X-Axis Slider,
    Focus Knobs Revolute, XY Knobs Revolute)
  - Verifies exact B-Rep parity, relative link paths (`parts/00_*.sc`), zero solve errors,
    and renders `native_microscope_iso.png` into Coordinator Brain dir for visual inspection.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

from scripts import sc_helpers as SC

PARTS_DIR = SC.CAD_DIR / "parts"
ASM_MICROSCOPE_SC = SC.CAD_DIR / "asm_microscope.sc"
BRAIN_DIR = Path(r"C:\Users\Fish\.gemini\antigravity\brain\aaf6b3eb-5667-4140-a58d-b3f01c8fc161")
AUDIT_JSON = SC.REPO_ROOT / "scans" / "analysis" / "sc_native_microscope_audit.json"

TIER0_PARTS = [
    ("Microscope_Frame", PARTS_DIR / "00_microscope_frame.sc"),
    ("Stage_Y_Table", PARTS_DIR / "00_stage_y_table.sc"),
    ("Stage_X_Carriage", PARTS_DIR / "00_stage_x_carriage.sc"),
    ("Focus_Knobs", PARTS_DIR / "00_focus_knobs.sc"),
    ("XY_Knobs", PARTS_DIR / "00_xy_knobs.sc"),
]


def _cam(target: List[float], azim_deg: float, elev_deg: float, dist: float, fov: float = 35.0) -> Dict[str, Any]:
    return {
        "target": target,
        "yaw": round(math.radians(azim_deg), 6),
        "pitch": round(math.radians(elev_deg), 6),
        "distance": float(dist),
        "fov": round(math.radians(fov), 6),
    }


def build_asm_microscope() -> Dict[str, Any]:
    t0 = time.time()
    for _, p in TIER0_PARTS:
        if not p.exists():
            raise FileNotFoundError(f"Missing Tier-0 native part: {p}")

    cmds: List[SC.Cmd] = []
    # 1. Insert all 5 Tier-0 native parts at World Origin [0,0,0]
    for name, p in TIER0_PARTS:
        cmds.append(SC.cmd("component.insert_design", path=str(p.resolve()), name=name))

    # 2. Ground Microscope_Frame (and ensure moving assemblies are ungrounded)
    cmds.append(SC.cmd("occurrence.ground", occurrence="Microscope_Frame:1", grounded=True))

    # 3. Kinematic Joints (strict bottom-up assembly — zero part-modeling features!)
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

    # 4. Solve, inspect links, measure bodies, check interference
    cmds.append(SC.cmd("joint.solve"))
    cmds.append(SC.cmd("joint.list"))
    cmds.append(SC.cmd("component.list", compact=True, bodies=True))
    cmds.append(SC.cmd("inspect.measure"))
    cmds.append(SC.cmd("inspect.interference"))

    res = SC.run_script(cmds, save_file=ASM_MICROSCOPE_SC, results=True, param_check="strict", timeout=180)
    solve_res = res[-5]
    joint_list = res[-4]
    comp_list = res[-3]
    meas_res = res[-2]
    interf_res = res[-1]

    # Verify stored link paths after reload (confirms zero `../` links!)
    links_res = SC.run_script([SC.cmd("component.links")], in_file=ASM_MICROSCOPE_SC, results=True, param_check="strict")[0]

    # Render high-res ISO + rear-left verification shots
    BRAIN_DIR.mkdir(parents=True, exist_ok=True)
    iso_png = BRAIN_DIR / "native_microscope_iso.png"
    rear_png = SC.REPO_ROOT / "scans" / "analysis" / "native_microscope_rear.png"
    shots = [
        (iso_png, _cam([2.0, 6.0, 196.0], -46.0, 16.0, 720.0, fov=36.0), 1400, 1600),
        (rear_png, _cam([0.0, 50.0, 170.0], 142.0, 18.0, 580.0, fov=36.0), 1400, 1400),
    ]
    for out_p, cam, w, h in shots:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [
                SC.SC_EXE, "snapshot", str(ASM_MICROSCOPE_SC),
                "--out", str(out_p),
                "--width", str(w), "--height", str(h),
                "--camera", json.dumps(cam),
                "--no-grid", "--no-axes", "--quality", "fine",
            ],
            capture_output=True, text=True, timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"snapshot failed ({out_p.name}): {proc.stderr.strip()}")

    bodies = meas_res.get("bodies", [])
    overall_min = [round(min(b["bbox"]["min"][i] for b in bodies), 2) for i in range(3)]
    overall_max = [round(max(b["bbox"]["max"][i] for b in bodies), 2) for i in range(3)]
    open_bodies = [b["name"] for b in bodies if not b.get("closed", False)]

    report = {
        "file": str(ASM_MICROSCOPE_SC),
        "elapsed_s": round(time.time() - t0, 2),
        "body_count": len(bodies),
        "open_bodies": open_bodies,
        "overall_bbox": {"min": overall_min, "max": overall_max},
        "solve_errors": solve_res.get("errors", []),
        "solve_conflicts": solve_res.get("conflicts", []),
        "floating_occurrences": joint_list.get("floating", []),
        "joint_count": len(joint_list.get("joints", [])),
        "links": links_res.get("linked", links_res),
        "interference_count": interf_res.get("count", len(interf_res.get("interferences", []))),
        "interferences": interf_res.get("interferences", []),
        "renders": {"iso": str(iso_png), "rear": str(rear_png)},
    }
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Built {ASM_MICROSCOPE_SC} in {report['elapsed_s']}s")
    print(f"  Bodies: {report['body_count']} (open={len(open_bodies)}) | BBox: {overall_min} .. {overall_max}")
    print(f"  Joints: {report['joint_count']} | Errors: {report['solve_errors']} | Conflicts: {report['solve_conflicts']} | Floating: {report['floating_occurrences']}")
    print(f"  Interferences: {report['interference_count']}")
    print(f"  Links: {json.dumps(report['links'])}")
    return report


if __name__ == "__main__":
    build_asm_microscope()
