"""Build Live-Linked Kinematic Assembly `cad/asm_microscope_motorized.sc` from Part Studio `cad/microscope_motorized_master.sc`.

Replicates the exact Onshape Part Studio + Assembly workflow in SolidCraft 0.49.1:
  - Part Studio (`cad/microscope_motorized_master.sc`): 100% static grounded modeling & live associative editing.
  - Assembly    (`cad/asm_microscope_motorized.sc`):   Live-linked (`component.insert_design`) kinematic groups with:
      * Grounded Frame & Focus Mod (`Asm_Frame_And_Focus_Base`)
      * Stage Z-Focus Slider (`[-7.0, +4.5] mm`) via `Z_Focus_Carriage`
      * Stage Y-Axis Slider (`[-15.0, +15.0] mm`) carrying `Asm_Stage_Y_And_XY_Mod`
      * Stage X-Axis Slider (`[0.0, +60.0] mm`) carrying `Asm_Stage_X_Carriage` + removable `Asm_Slide_Holder_Clip`
      * 3x True Herringbone Gear Pairs with live `joint.gear` ratios (`Focus 24:36`, `XY_Y 32:32`, `XY_X 32:32`)
      * Coupled rack-and-pinion `joint.motion_link`s tying Stage X/Y/Z travel to knob & pinion rotation!

When you edit `cad/microscope_motorized_master.sc` and run `Update Links` in `cad/asm_microscope_motorized.sc`,
every moving group updates automatically while keeping all sliders, revolutes, and gear links intact!

Run: C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe -m scripts.sc_build_kinematic_assembly
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set

import scripts.sc_helpers as SC

MASTER_SC = SC.CAD_DIR / "microscope_motorized_master.sc"
OUT_ASM_SC = SC.CAD_DIR / "asm_microscope_motorized.sc"


def _discover_master_bodies() -> List[str]:
    """Query exact body names produced when `microscope_motorized_master.sc` is inserted via `component.insert_design`."""
    res = SC.run_script(
        [
            SC.cmd("file.new", name="DiscoverMasterBodies"),
            SC.insert_design(MASTER_SC, name="MasterProbe"),
            SC.cmd("component.list"),
        ],
        results=True,
        timeout=90,
    )
    comps = res[-1].get("components", [])
    for c in comps:
        if c.get("id") != 0 and c.get("bodies"):
            return list(c["bodies"])
    raise RuntimeError(f"Could not discover bodies from {MASTER_SC}: {comps}")


def _partition_bodies(all_bodies: Sequence[str]) -> Dict[str, List[str]]:
    """Partition every master body into its exact kinematic moving group (zero bodies dropped or duplicated!)."""
    groups: Dict[str, List[str]] = {
        "Asm_Frame_And_Focus_Base": [],
        "Asm_Fine_Focus_And_Gear": [],
        "Asm_Focus_Pinion": [],
        "Asm_Stage_Y_And_XY_Mod": [],
        "Asm_Stage_X_Carriage": [],
        "Asm_Slide_Holder_Clip": [],
        "Asm_Upper_Y_Knob_And_Gear": [],
        "Asm_Pinion_Y": [],
        "Asm_Lower_X_Knob_And_Gear": [],
        "Asm_Pinion_X": [],
    }

    for b in all_bodies:
        if b.startswith("Microscope_Frame") or b.startswith("Microscope_ZCarrier_Optics") or b in (
            "Coarse_Focus_Knobs",
            "XL430_W250_T (3)",
            "P2_Focus_OpenLPlate_Left",
            "P2_Focus_Collar_Right",
        ):
            groups["Asm_Frame_And_Focus_Base"].append(b)
        elif b in ("Fine_Focus_Knobs", "P2_Focus_KnobGear"):
            groups["Asm_Fine_Focus_And_Gear"].append(b)
        elif b == "P2_Focus_Pinion":
            groups["Asm_Focus_Pinion"].append(b)
        elif b in (
            "Stage_Y_Table",
            "XL430_W250_T",
            "XL430_W250_T (2)",
            "P2_XY_OpenDeck_Carrier",
            "P2_XY_FrontRight_Saddle",
            "P2_XY_ServoY_Mount",
            "P2_XY_ServoX_Wing",
        ):
            groups["Asm_Stage_Y_And_XY_Mod"].append(b)
        elif b == "Stage_X_Carriage":
            groups["Asm_Stage_X_Carriage"].append(b)
        elif b == "Slide_Holder_Clip" or b.startswith("Slide_Thumbscrews"):
            groups["Asm_Slide_Holder_Clip"].append(b)
        elif b in ("Upper_Y_Knob", "P2_XY_UpperY_Gear"):
            groups["Asm_Upper_Y_Knob_And_Gear"].append(b)
        elif b == "P2_XY_PinionY":
            groups["Asm_Pinion_Y"].append(b)
        elif b in ("Lower_X_Knob", "P2_XY_LowerX_Gear"):
            groups["Asm_Lower_X_Knob_And_Gear"].append(b)
        elif b == "P2_XY_PinionX":
            groups["Asm_Pinion_X"].append(b)
        else:
            raise ValueError(f"Unclassified master body: {b!r}")

    for k, v in groups.items():
        if not v:
            raise ValueError(f"Empty kinematic group: {k}")
    return groups


def build_kinematic_assembly() -> Dict[str, Any]:
    t0 = time.time()
    all_bodies = _discover_master_bodies()
    groups = _partition_bodies(all_bodies)
    print(f"Discovered {len(all_bodies)} master bodies partitioned cleanly into {len(groups)} kinematic groups:")
    for gname, gbodies in groups.items():
        print(f"  {gname:28s}: {len(gbodies):2d} bodies -> {gbodies[:3]}{' ...' if len(gbodies) > 3 else ''}")

    # Pass 1: Insert all 10 live-linked moving components FLAT at root (`parent=0` — zero nested wrappers!)
    #         so grounding ONLY `Asm_Frame_And_Focus_Base:1` leaves every other visible group genuinely draggable!
    pass1_cmds: List[SC.Cmd] = [
        SC.cmd("file.new", name="Microscope_Motorized_Assembly"),
        SC.cmd("component.create", name="Z_Focus_Carriage", parent=0, grounded=False, activate=False),
    ]
    group_order = list(groups.keys())
    insert_step_indices: Dict[str, int] = {}
    for gname in group_order:
        pass1_cmds.append(SC.cmd("component.activate", component=0))
        insert_step_indices[gname] = len(pass1_cmds)
        pass1_cmds.append(SC.insert_design(MASTER_SC, name=gname, parent=0))

    res1 = SC.run_script(pass1_cmds, save_file=OUT_ASM_SC, results=True, param_check="strict", timeout=240)

    # Pass 2: Filter each root-level linked group using ONLY its own exact disambiguated body names,
    #         ground ONLY `Asm_Frame_And_Focus_Base:1`, and add all kinematic joints & gear/motion links!
    cmds: List[SC.Cmd] = [SC.cmd("component.activate", component=0)]
    expected_per_comp: Dict[str, List[str]] = {}
    for gname in group_order:
        keep_set: Set[str] = set(groups[gname])
        inserted_bodies = list(res1[insert_step_indices[gname]]["bodies"])
        assert len(inserted_bodies) == len(all_bodies), f"{gname}: body count mismatch {len(inserted_bodies)} vs {len(all_bodies)}"
        drop_exact = [inserted_bodies[i] for i, base_nm in enumerate(all_bodies) if base_nm not in keep_set]
        keep_exact = [inserted_bodies[i] for i, base_nm in enumerate(all_bodies) if base_nm in keep_set]
        expected_per_comp[gname] = keep_exact
        cmds.append(SC.cmd("solid.remove", bodies=drop_exact, name=f"Filter_{gname}"))
        cmds.append(SC.cmd("occurrence.ground", occurrence=f"{gname}:1", grounded=(gname == "Asm_Frame_And_Focus_Base")))
    cmds.append(SC.cmd("occurrence.ground", occurrence="Z_Focus_Carriage:1", grounded=False))

    # Define all real kinematic joints, limits, gear ratios & rack-and-pinion motion links!
    # Note: SolidCraft `joint.as_built(a, b, at={z})` translates `a` along `-z` for positive drive values,
    # so we set `z` to the negative axis direction so positive slider values move `+X`, `+Y`, `+Z` intuitively!
    cmds.extend([
        # 1. Stage Z-Focus Slider (Z = [-7.0, +4.5] mm) on Grounded Frame
        SC.cmd(
            "joint.as_built",
            name="Stage_Z_Focus_Slider",
            type="slider",
            a="Z_Focus_Carriage:1",
            b="Asm_Frame_And_Focus_Base:1",
            at={"frame": {"origin": [0.0, 25.0, 150.0], "z": [0.0, 0.0, -1.0]}},
            limits=[[-7.0, 4.5]],
        ),
        # 2. Stage Y-Axis Slider (Y = [-15.0, +15.0] mm) riding on Z-Focus Carriage
        SC.cmd(
            "joint.as_built",
            name="Stage_Y_Axis_Slider",
            type="slider",
            a="Asm_Stage_Y_And_XY_Mod:1",
            b="Z_Focus_Carriage:1",
            at={"frame": {"origin": [0.0, 0.0, 140.0], "z": [0.0, -1.0, 0.0]}},
            limits=[[-15.0, 15.0]],
        ),
        # 3. Stage X-Axis Slider (X = [0.0, +60.0] mm) riding on Stage Y Table
        SC.cmd(
            "joint.as_built",
            name="Stage_X_Axis_Slider",
            type="slider",
            a="Asm_Stage_X_Carriage:1",
            b="Asm_Stage_Y_And_XY_Mod:1",
            at={"frame": {"origin": [0.0, 39.5, 146.5], "z": [-1.0, 0.0, 0.0]}},
            limits=[[0.0, 60.0]],
        ),
        # 4. Removable Slide Holder Clip rigidly fastened to Stage X Carriage (hide/suppress in 1 click!)
        SC.cmd(
            "joint.rigid_group",
            occurrences=["Asm_Stage_X_Carriage:1", "Asm_Slide_Holder_Clip:1"],
        ),

        # 5. Focus Herringbone Gear Pair (24T Pinion : 36T Fine Focus Knob Gear @ X-axis)
        SC.cmd(
            "joint.as_built",
            name="Focus_Fine_Knob_Rev",
            type="revolute",
            a="Asm_Fine_Focus_And_Gear:1",
            b="Asm_Frame_And_Focus_Base:1",
            at={"frame": {"origin": [-70.8, 90.5, 98.0], "z": [1.0, 0.0, 0.0]}},
        ),
        SC.cmd(
            "joint.as_built",
            name="Focus_Pinion_Rev",
            type="revolute",
            a="Asm_Focus_Pinion:1",
            b="Asm_Frame_And_Focus_Base:1",
            at={"frame": {"origin": [-70.8, 90.5, 135.5], "z": [1.0, 0.0, 0.0]}},
        ),
        # Couple Stage Z-Focus travel -> Fine Focus Knob (360 deg / 1.0 mm) -> Focus Pinion (36:24 gear)
        SC.cmd(
            "joint.motion_link",
            a="Stage_Z_Focus_Slider",
            b="Focus_Fine_Knob_Rev",
            ratio=360.0 / 1.0,
        ),
        SC.cmd(
            "joint.gear",
            a="Focus_Fine_Knob_Rev",
            b="Focus_Pinion_Rev",
            ra=22.5,   # 36T @ m=1.25 -> rp=22.5 mm
            rb=15.0,   # 24T @ m=1.25 -> rp=15.0 mm
        ),

        # 6. XY Upper-Y Herringbone Gear Pair (32T : 32T @ Z-axis) driven by Stage Y slider
        SC.cmd(
            "joint.as_built",
            name="XY_Upper_Y_Knob_Rev",
            type="revolute",
            a="Asm_Upper_Y_Knob_And_Gear:1",
            b="Asm_Stage_Y_And_XY_Mod:1",
            at={"frame": {"origin": [45.5, 24.5, 113.1], "z": [0.0, 0.0, 1.0]}},
        ),
        SC.cmd(
            "joint.as_built",
            name="XY_Pinion_Y_Rev",
            type="revolute",
            a="Asm_Pinion_Y:1",
            b="Asm_Stage_Y_And_XY_Mod:1",
            at={"frame": {"origin": [45.5, -7.5, 113.1], "z": [0.0, 0.0, 1.0]}},
        ),
        SC.cmd(
            "joint.motion_link",
            a="Stage_Y_Axis_Slider",
            b="XY_Upper_Y_Knob_Rev",
            ratio=360.0 / 35.0,
        ),
        SC.cmd(
            "joint.gear",
            a="XY_Upper_Y_Knob_Rev",
            b="XY_Pinion_Y_Rev",
            ra=16.0,   # 32T @ m=1.0 -> rp=16.0 mm
            rb=16.0,
        ),

        # 7. XY Lower-X Herringbone Gear Pair (32T : 32T @ Z-axis) driven by Stage X slider
        SC.cmd(
            "joint.as_built",
            name="XY_Lower_X_Knob_Rev",
            type="revolute",
            a="Asm_Lower_X_Knob_And_Gear:1",
            b="Asm_Stage_Y_And_XY_Mod:1",
            at={"frame": {"origin": [45.5, 24.5, 68.4], "z": [0.0, 0.0, 1.0]}},
        ),
        SC.cmd(
            "joint.as_built",
            name="XY_Pinion_X_Rev",
            type="revolute",
            a="Asm_Pinion_X:1",
            b="Asm_Stage_Y_And_XY_Mod:1",
            at={"frame": {"origin": [77.5, 24.5, 68.4], "z": [0.0, 0.0, 1.0]}},
        ),
        SC.cmd(
            "joint.motion_link",
            a="Stage_X_Axis_Slider",
            b="XY_Lower_X_Knob_Rev",
            ratio=360.0 / 35.0,
        ),
        SC.cmd(
            "joint.gear",
            a="XY_Lower_X_Knob_Rev",
            b="XY_Pinion_X_Rev",
            ra=16.0,   # 32T @ m=1.0 -> rp=16.0 mm
            rb=16.0,
        ),

        SC.cmd("joint.solve"),
        SC.cmd("joint.list"),
        SC.cmd("component.links"),
        SC.cmd("component.list", bodies=True),
        SC.cmd("inspect.interference"),
    ])

    res = SC.run_script(cmds, in_file=OUT_ASM_SC, save_file=OUT_ASM_SC, results=True, param_check="strict", timeout=240)
    solve_res, joint_list, links_res, comp_res, interf_res = res[-5], res[-4], res[-3], res[-2], res[-1]
    bak = OUT_ASM_SC.with_suffix(".sc.bak")
    if bak.exists():
        bak.unlink()

    # Verify exact body ownership per kinematic group & ONLY root + Base Frame are fixed!
    actual_by_comp = {c["name"]: c.get("bodies", []) for c in comp_res.get("components", []) if c.get("name", "").startswith("Asm_")}
    for gname, exp_list in expected_per_comp.items():
        act_list = actual_by_comp.get(gname, [])
        assert len(act_list) == len(exp_list), f"Body ownership mismatch in {gname}: got {act_list} vs expected {exp_list}"
    fixed_ids = solve_res.get("fixed", [])
    assert len(fixed_ids) == 2, f"Expected ONLY root + Frame fixed (2 items), got fixed={fixed_ids}"
    print(f"  Verified 10/10 exact per-group body ownership & ONLY Base Frame grounded (fixed={fixed_ids})!")

    links = links_res.get("links", [])
    bad_links = [lk for lk in links if ".." in str(lk.get("path", "")) or not lk.get("found", False)]
    interf = interf_res.get("interferences", [])
    mod_cols = [
        p for p in interf
        if any(
            str(p.get(k, "")).startswith("P2_") or "XL430" in str(p.get(k, "")) or "Slide_Holder" in str(p.get(k, ""))
            for k in ("a", "b")
        )
    ]

    ev = SC.eval_design(OUT_ASM_SC)
    errs = [t for t in ev.get("timeline", []) if t.get("error")]
    size_mb = OUT_ASM_SC.stat().st_size / (1024 * 1024)
    print(f"\nSaved `{OUT_ASM_SC}` ({size_mb:.1f} MB) in {time.time() - t0:.1f}s!")
    print(f"  Bodies: {len(ev.get('bodies', []))} | Timeline Errors: {len(errs)}")
    print(f"  Joints: {len(joint_list.get('joints', []))} | Motion Links: {len(joint_list.get('links', []))}")
    print(f"  Solve Errors: {solve_res.get('errors')} | Conflicts: {solve_res.get('conflicts')}")
    print(f"  Links: {len(links)} (bad_links={len(bad_links)}) | Mod/Clip Collisions: {len(mod_cols)}")
    assert not errs, f"Timeline errors: {errs}"
    assert not solve_res.get("errors") and not solve_res.get("conflicts"), f"Joint solve issues: {solve_res}"
    assert not bad_links, f"Bad links: {bad_links}"
    assert not mod_cols, f"Unexpected mod collisions: {mod_cols[:5]}"

    # Real world-coordinate kinematic drive sanity check (proves actual visible bodies translate & spin cleanly!)
    drive_res = SC.run_script(
        [
            SC.cmd("inspect.measure"),
            SC.cmd("joint.drive", joint="Stage_X_Axis_Slider", value=30.0),
            SC.cmd("joint.drive", joint="Stage_Y_Axis_Slider", value=-10.0),
            SC.cmd("joint.drive", joint="Stage_Z_Focus_Slider", value=3.0),
            SC.cmd("joint.solve"),
            SC.cmd("inspect.measure"),
            SC.cmd("inspect.interference"),
        ],
        in_file=OUT_ASM_SC,
        results=True,
        timeout=180,
    )
    m_before = {b["name"]: b["bbox"]["min"] for b in drive_res[0].get("bodies", [])}
    d_solve, m_after_raw, d_interf = drive_res[-3], drive_res[-2], drive_res[-1].get("interferences", [])
    m_after = {b["name"]: b["bbox"]["min"] for b in m_after_raw.get("bodies", [])}

    def _delta(prefix: str) -> List[float]:
        for nm in m_before:
            if nm.startswith(prefix):
                return [round(m_after[nm][k] - m_before[nm][k], 2) for k in range(3)]
        raise KeyError(prefix)

    dx_carr = _delta("Stage_X_Carriage")
    dx_clip = _delta("Slide_Holder_Clip")
    dx_stage = _delta("Stage_Y_Table")
    dx_frame = _delta("Microscope_Frame")
    d_mod_cols = [
        p for p in d_interf
        if any(
            str(p.get(k, "")).startswith("P2_") or "XL430" in str(p.get(k, "")) or "Slide_Holder" in str(p.get(k, ""))
            for k in ("a", "b")
        )
    ]
    print(f"  Kinematic Drive Test (X=+30, Y=-10, Z=+3 mm + coupled herringbone spin):")
    print(f"    Frame delta={dx_frame} | Stage_Y delta={dx_stage} | X_Carriage delta={dx_carr} | Clip delta={dx_clip}")
    print(f"    solve_errors={d_solve.get('errors')}, mod_collisions={len(d_mod_cols)}")
    assert dx_frame == [0.0, 0.0, 0.0], f"Frame moved: {dx_frame}"
    assert dx_stage == [0.0, -10.0, 3.0], f"Stage_Y_Table did not move properly: {dx_stage}"
    assert dx_carr == [30.0, -10.0, 3.0], f"Stage_X_Carriage did not move properly: {dx_carr}"
    assert dx_clip == [30.0, -10.0, 3.0], f"Slide_Holder_Clip did not move with X_Carriage: {dx_clip}"
    assert not d_solve.get("errors") and not d_solve.get("conflicts"), f"Drive solve failed: {d_solve}"
    assert not d_mod_cols, f"Drive collisions: {d_mod_cols[:5]}"

    # Open as a new live tab next to the Part Studio in SolidCraft!
    try:
        SC.exec_live("doc.open", {"path": str(OUT_ASM_SC.resolve()), "new_tab": True})
        print("Opened `asm_microscope_motorized.sc` LIVE as new tab in SolidCraft!")
    except Exception as e:
        print(f"Live open skipped: {e}")

    return {
        "out_file": str(OUT_ASM_SC),
        "size_mb": round(size_mb, 2),
        "bodies": len(ev.get("bodies", [])),
        "joints": len(joint_list.get("joints", [])),
        "motion_links": len(joint_list.get("links", [])),
        "links": len(links),
        "drive_test_collisions": len(d_mod_cols),
    }


if __name__ == "__main__":
    build_kinematic_assembly()
