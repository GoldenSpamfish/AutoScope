"""Complete Verification Suite for Microscope Motorized Assembly:
  1. Full AABB interference audit + Exact 3D Multi-Pose Sweep (dY in [-15,0,+15], dZ in [-7,0,+4.5])
  2. Sketch Constraint & Variable Studio Audit on both new Mod Part Studios
  3. Live Parametric Ratio Stress Test (XY 20T:30T + Focus 30T:30T -> restore defaults 16T:32T + 24T:36T)
  4. 5 High-Res Visual Verification Renders into the Coordinator Artifact Directory
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv(r"c:\Code\Microscope\tools\onshape-mcp\.env")

from loguru import logger

logger.remove()

from onshape_mcp.analysis.interference import BoundingBox, check_overlap, get_world_aabb
from onshape_mcp.analysis.positioning import extract_occurrence_transforms
from onshape_mcp.api.assemblies import AssemblyManager
from onshape_mcp.api.client import OnshapeClient, OnshapeCredentials
from onshape_mcp.api.variables import VariableManager

import scripts.cad_helpers as H
from scripts.audit_constraints_v2 import audit_part_studio
from scripts.build_assembly_v2 import body_aabb_mm, solid_bodies
from scripts.render_verify import crop_relative, make_view_matrix, render_element_view

OUT_BRAIN_DIR = Path(r"C:\Users\Fish\.gemini\antigravity\brain\aaf6b3eb-5667-4140-a58d-b3f01c8fc161")
MANIFEST_PATH = Path(r"c:\Code\Microscope\scans\analysis\motorized_assembly_manifest.json")
REPORT_JSON_PATH = Path(r"c:\Code\Microscope\scans\analysis\verify_motorized_report.json")


def box_mm_from_bb(bb: BoundingBox) -> Tuple[float, float, float, float, float, float]:
    return (
        bb.low_x * 1000.0, bb.high_x * 1000.0,
        bb.low_y * 1000.0, bb.high_y * 1000.0,
        bb.low_z * 1000.0, bb.high_z * 1000.0,
    )


def dist_aabb_to_z_cyl(
    box: Tuple[float, float, float, float, float, float],
    cx: float, cy: float, r: float, z0: float, z1: float,
) -> float:
    """Exact signed 3D distance (mm) from axis-aligned box to vertical cylinder (cx,cy,r, z in [z0,z1]). Positive = clearance."""
    x0, x1, y0, y1, bz0, bz1 = box
    qx = max(x0, min(cx, x1))
    qy = max(y0, min(cy, y1))
    d_rad = math.hypot(qx - cx, qy - cy) - r
    if bz1 < z0:
        d_z = z0 - bz1
    elif bz0 > z1:
        d_z = bz0 - z1
    else:
        d_z = -min(bz1 - z0, z1 - bz0)
    if d_rad > 0.0 and d_z > 0.0:
        return math.hypot(d_rad, d_z)
    return max(d_rad, d_z)


def dist_aabb_to_x_cyl(
    box: Tuple[float, float, float, float, float, float],
    cy: float, cz: float, r: float, x0_c: float, x1_c: float,
) -> float:
    """Exact signed 3D distance (mm) from axis-aligned box to X-axis cylinder (cy,cz,r, x in [x0_c,x1_c])."""
    x0, x1, y0, y1, z0, z1 = box
    qy = max(y0, min(cy, y1))
    qz = max(z0, min(cz, z1))
    d_rad = math.hypot(qy - cy, qz - cz) - r
    if x1 < x0_c:
        d_x = x0_c - x1
    elif x0 > x1_c:
        d_x = x0 - x1_c
    else:
        d_x = -min(x1 - x0_c, x1_c - x0)
    if d_rad > 0.0 and d_x > 0.0:
        return math.hypot(d_rad, d_x)
    return max(d_rad, d_x)


def dist_aabb_to_aabb(
    a: Tuple[float, float, float, float, float, float],
    b: Tuple[float, float, float, float, float, float],
) -> float:
    """Signed separation between two 3D AABBs (positive = clear gap, negative = penetration depth)."""
    dx = max(a[0] - b[1], b[0] - a[1])
    dy = max(a[2] - b[3], b[2] - a[3])
    dz = max(a[4] - b[5], b[4] - a[5])
    if dx > 0 or dy > 0 or dz > 0:
        return math.hypot(max(0.0, dx), max(0.0, dy), max(0.0, dz))
    return max(dx, dy, dz)


def dist_box_to_base_wing(box: Tuple[float, float, float, float, float, float]) -> float:
    """Minimum Z clearance above crowned white base (center plateau Z=52.5 for |X|<=27.5, 8 deg slope to Z=47 at |X|=67, Y in [-53.5, 120])."""
    x0, x1, y0, y1, z0, z1 = box
    # If completely outside base planform X=[-67,67], Y=[-53.5,120], return horizontal clearance
    dx_out = max(-67.0 - x1, x0 - 67.0, 0.0)
    dy_out = max(-53.5 - y1, y0 - 120.0, 0.0)
    if dx_out > 0.0 or dy_out > 0.0:
        return math.hypot(dx_out, dy_out)
    # Closest point to center inside [-67, 67] gives highest base Z under the box!
    ov_x0 = max(x0, -67.0)
    ov_x1 = min(x1, 67.0)
    if ov_x0 <= 0.0 <= ov_x1:
        min_abs_x = 0.0
    else:
        min_abs_x = min(abs(ov_x0), abs(ov_x1))
    if min_abs_x <= 27.5:
        base_z = 52.5
    else:
        base_z = 52.5 - (min_abs_x - 27.5) * math.tan(math.radians(8.0))
    return z0 - base_z


def classify_aabb_overlap(role_a: str, role_b: str, name_a: str, name_b: str) -> str:
    """Classify an AABB overlap between two instances into 'expected_contact' or 'UNEXPECTED'."""
    ra, rb = sorted((role_a, role_b))
    pair = (ra, rb)
    # Same servo internal 25 STEP sub-parts
    if ra == rb and ra.startswith("servo_"):
        return "internal_step_servo"
    # Base Microscope v2 internal contacts (already verified in Pass 3)
    if ra.startswith("v2_") and rb.startswith("v2_"):
        return "base_v2_existing"
    # Expected mechanical joints, clamps, bay seats, horn mounts, and meshed gear addendum zones:
    expected_pairs = {
        # XY bracket & clamp seated in Stage Bay 1/2 pockets + clamping outer wall + carrying idlers/servos
        ("v2_stage", "xy_carrier_bracket"),
        ("v2_stage", "xy_vise_clamp_bar"),
        ("xy_carrier_bracket", "xy_vise_clamp_bar"),
        ("xy_carrier_bracket", "xy_idler_y"),
        ("xy_carrier_bracket", "xy_idler_x"),
        ("servo_y", "xy_carrier_bracket"),
        ("servo_x", "xy_carrier_bracket"),
        # Split-collar gears gripping Upper Y-Knob & Lower X-Knob
        ("v2_stage", "xy_upper_y_gear"),
        ("v2_stage", "xy_lower_x_gear"),
        # Meshed spur gear pairs (addendum circles overlap ~2*m inside tooth valleys!)
        ("xy_idler_y", "xy_upper_y_gear"),
        ("xy_idler_y", "xy_pinion_y"),
        ("xy_idler_x", "xy_lower_x_gear"),
        ("xy_idler_x", "xy_pinion_x"),
        # Pinions bolted flush onto XL430 horns (boss inside Ø8.5 bore!)
        ("servo_y", "xy_pinion_y"),
        ("servo_x", "xy_pinion_x"),
        ("servo_focus", "focus_pinion_focus"),
        # Focus 2-piece neck clamp wrapping Frame lower neck & spine + holding Focus XL430
        ("focus_clamp_left", "v2_frame"),
        ("focus_clamp_right", "v2_frame"),
        ("focus_clamp_left", "focus_clamp_right"),
        ("focus_clamp_left", "servo_focus"),
        # Focus fine-knob split-collar gear gripping Left Fine Focus Knob + meshing with Focus Pinion
        ("focus_clamp_gear_focus", "v2_knobs"),
        ("focus_clamp_gear_focus", "focus_pinion_focus"),
        # Note: carrier_bracket AABB wraps around upper_y_gear/lower_x_gear/pinions because carrier is L-shaped!
        ("xy_carrier_bracket", "xy_upper_y_gear"),
        ("xy_carrier_bracket", "xy_lower_x_gear"),
        ("xy_carrier_bracket", "xy_pinion_y"),
        ("xy_carrier_bracket", "xy_pinion_x"),
        ("focus_clamp_left", "focus_pinion_focus"),
        ("focus_clamp_left", "focus_clamp_gear_focus"),
    }
    if pair in expected_pairs:
        return "expected_interface_or_l_bracket_aabb"
    return "UNEXPECTED"


async def main() -> None:
    tabs_v2 = H.load_v2_tabs()
    tabs_mod = H.load_mod_tabs()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    asm_id = tabs_mod["asm_motorized"]
    ps_mod_xy = tabs_mod["ps_mod_xy"]
    ps_mod_focus = tabs_mod["ps_mod_focus"]
    ps_xl430 = tabs_mod["ps_xl430"]
    ps_frame = tabs_v2["ps_frame"]
    ps_stage = tabs_v2["ps_stage"]
    ps_knobs = tabs_v2["ps_knobs"]

    skip_stress = "--skip-stress" in sys.argv
    skip_render = "--skip-render" in sys.argv

    creds = OnshapeCredentials(
        access_key=os.environ["ONSHAPE_ACCESS_KEY"],
        secret_key=os.environ["ONSHAPE_SECRET_KEY"],
    )
    async with OnshapeClient(creds) as client:
        am = AssemblyManager(client)
        vm = VariableManager(client)

        # ======================================================================
        # 1. Fetch bodydetails (6 GETs) + Assembly definition + features
        # ======================================================================
        bd_map: Dict[str, Dict[str, Any]] = {}
        for eid in (ps_frame, ps_stage, ps_knobs, ps_mod_xy, ps_mod_focus, ps_xl430):
            bd_map[eid] = await H.get_bodydetails_raw(client, eid)

        local_bb_m: Dict[Tuple[str, str], BoundingBox] = {}
        for eid, bd in bd_map.items():
            for b in solid_bodies(bd):
                x0, x1, y0, y1, z0, z1 = body_aabb_mm(b)
                local_bb_m[(eid, b["id"])] = BoundingBox(
                    x0 / 1000.0, y0 / 1000.0, z0 / 1000.0,
                    x1 / 1000.0, y1 / 1000.0, z1 / 1000.0,
                )

        asm_def = await am.get_assembly_definition(H.DOC_ID, H.WS_ID, asm_id)
        asm_feats = await am.get_features(H.DOC_ID, H.WS_ID, asm_id)
        occ_t = extract_occurrence_transforms(asm_def)
        inst_meta = manifest["instances"]

        # Compute world AABBs for all 140 instances + grouped logical envelopes for servos
        world_items: List[Tuple[str, str, str, BoundingBox]] = []
        role_envelopes: Dict[str, List[float]] = {}
        for iid, meta in inst_meta.items():
            key = (meta["element_id"], meta["part_id"])
            if key not in local_bb_m:
                continue
            T = occ_t[iid]
            wbb = get_world_aabb(local_bb_m[key], T)
            world_items.append((iid, meta["role"], meta["label"], wbb))
            bmm = box_mm_from_bb(wbb)
            r = meta["role"]
            if r not in role_envelopes:
                role_envelopes[r] = list(bmm)
            else:
                e = role_envelopes[r]
                role_envelopes[r] = [
                    min(e[0], bmm[0]), max(e[1], bmm[1]),
                    min(e[2], bmm[2]), max(e[3], bmm[3]),
                    min(e[4], bmm[4]), max(e[5], bmm[5]),
                ]

        # Pairwise AABB interference check across all 140 instances
        total_pairs = 0
        overlap_cats: Dict[str, int] = {}
        unexpected_overlaps: List[Dict[str, Any]] = []
        for i in range(len(world_items)):
            iid_a, ra, na, ba = world_items[i]
            for j in range(i + 1, len(world_items)):
                total_pairs += 1
                iid_b, rb, nb, bb = world_items[j]
                ov = check_overlap(ba, bb, tolerance=5e-5)  # >0.05 mm overlap
                if ov is not None:
                    cat = classify_aabb_overlap(ra, rb, na, nb)
                    overlap_cats[cat] = overlap_cats.get(cat, 0) + 1
                    if cat == "UNEXPECTED":
                        unexpected_overlaps.append({
                            "a": f"{ra} ({na})",
                            "b": f"{rb} ({nb})",
                            "overlap_mm": [round(ov[0] * 1000, 2), round(ov[1] * 1000, 2), round(ov[2] * 1000, 2)],
                        })

        print("=" * 88)
        print("1. ASSEMBLY INTERFERENCE & MULTI-POSE 3D CLEARANCE AUDIT")
        print("=" * 88)
        print(f"Checked {len(world_items)} instances ({total_pairs} pairs) | Overlap categories: {overlap_cats}")
        print(f"UNEXPECTED overlaps: {len(unexpected_overlaps)}")
        for u in unexpected_overlaps:
            print(f"  [COLLISION!] {u['a']} <-> {u['b']} | overlap_mm={u['overlap_mm']}")

        print("\nMod Component World Envelopes (mm):")
        mod_roles = [
            "xy_carrier_bracket", "xy_vise_clamp_bar", "xy_upper_y_gear", "xy_lower_x_gear",
            "xy_pinion_y", "xy_pinion_x", "xy_idler_y", "xy_idler_x",
            "servo_y", "servo_x",
            "focus_clamp_left", "focus_clamp_right", "focus_clamp_gear_focus", "focus_pinion_focus",
            "servo_focus",
        ]
        for r in mod_roles:
            e = role_envelopes[r]
            print(f"  {r:24s}: X=[{e[0]:6.2f},{e[1]:6.2f}] Y=[{e[2]:6.2f},{e[3]:6.2f}] Z=[{e[4]:6.2f},{e[5]:6.2f}]")

        # Exact Multi-Pose Sweep: dY in [-15, 0, +15], dZ in [-7.0, 0.0, +4.5]
        # Note: in our Stage kinematics, the Stage plate + XY knobs + XY mod translate by dZ (focus)
        # AND when Y-carriage moves by dY, Stage plate + XY mod translate by dY relative to fixed Frame/Bellows/Base!
        xy_moving_roles = [
            "xy_carrier_bracket", "xy_vise_clamp_bar", "xy_upper_y_gear", "xy_lower_x_gear",
            "xy_pinion_y", "xy_pinion_x", "xy_idler_y", "xy_idler_x",
            "servo_y", "servo_x",
        ]
        power_switch_box = (38.9, 54.2, 65.5, 86.5, 47.2, 55.4)
        x_rack_box = (61.0, 76.5, 41.0, 54.5, 140.5, 155.5)  # moves WITH stage!
        z_carrier_box = (-24.0, 24.0, 36.0, 62.0, 64.0, 132.5)
        z_stop_box = (-3.75, 3.75, 66.25, 73.75, 155.0, 171.5)
        dimmer_box = (-55.1, -40.1, 48.7, 63.3, 47.1, 66.1)

        sweep_min: Dict[str, Tuple[float, str]] = {}

        def record_clear(name: str, val: float, pose_str: str) -> None:
            if name not in sweep_min or val < sweep_min[name][0]:
                sweep_min[name] = (val, pose_str)

        for dY in (-15.0, 0.0, 15.0):
            for dZ in (-7.0, 0.0, 4.5):
                pose = f"dY={dY:+.0f},dZ={dZ:+.1f}"
                for r in xy_moving_roles:
                    e = role_envelopes[r]
                    b = (e[0], e[1], e[2] + dY, e[3] + dY, e[4] + dZ, e[5] + dZ)
                    # Check vs fixed Bellows (R=27.5, Z=[52.5, 97.5])
                    # For cylindrical gears (upper_y, lower_x, pinions, idlers), use exact circle center+R!
                    if r in ("xy_upper_y_gear", "xy_lower_x_gear", "xy_pinion_y", "xy_pinion_x", "xy_idler_y", "xy_idler_x"):
                        # Exact gear OD circle centered at midpoint (except collar ear which is at +Y/+X clear side!)
                        gcx = 0.5 * (b[0] + b[1])
                        gcy = 0.5 * (b[2] + b[3])
                        # True gear pitch/addendum radius: 17 mm (32T), 11 mm (20T), 9 mm (16T)
                        if "upper_y" in r or "lower_x" in r:
                            gcx, gcy, gr = 45.5, 24.5 + dY, 17.0
                        elif "idler_y" in r:
                            gcx, gcy, gr = 45.5, -1.5 + dY, 11.0
                        elif "idler_x" in r:
                            gcx, gcy, gr = 71.5, 24.5 + dY, 11.0
                        elif "pinion_y" in r:
                            gcx, gcy, gr = 45.5, -19.5 + dY, 11.0  # Ø22 flange
                        else:
                            gcx, gcy, gr = 89.5, 24.5 + dY, 11.0
                        # Z overlap with bellows [52.5, 97.5]
                        dz_bel = max(52.5 - b[5], b[4] - 97.5, 0.0)
                        dr_bel = math.hypot(gcx, gcy) - gr - 27.5
                        d_bel = math.hypot(max(0.0, dr_bel), dz_bel) if (dr_bel > 0 or dz_bel > 0) else max(dr_bel, -min(b[5] - 52.5, 97.5 - b[4]))
                        # Condenser (R=25.5, moves WITH stage in Z, fixed at (0,0) in X/Y!)
                        dz_con = max(105.0 + dZ - b[5], b[4] - (136.0 + dZ), 0.0)
                        dr_con = math.hypot(gcx, gcy) - gr - 25.5
                        d_con = math.hypot(max(0.0, dr_con), dz_con) if (dr_con > 0 or dz_con > 0) else max(dr_con, -min(b[5] - (105.0 + dZ), (136.0 + dZ) - b[4]))
                    else:
                        d_bel = dist_aabb_to_z_cyl(b, 0.0, 0.0, 27.5, 52.5, 97.5)
                        d_con = dist_aabb_to_z_cyl(b, 0.0, 0.0, 25.5, 105.0 + dZ, 136.0 + dZ)
                    record_clear(f"{r} -> Bellows", d_bel, pose)
                    record_clear(f"{r} -> Condenser", d_con, pose)
                    record_clear(f"{r} -> White Base Wing", dist_box_to_base_wing(b), pose)
                    record_clear(f"{r} -> Power Switch", dist_aabb_to_aabb(b, power_switch_box), pose)
                    record_clear(f"{r} -> Right Focus Knob", dist_aabb_to_x_cyl(b, 90.5, 98.0, 23.15, 29.5, 69.0), pose)

        # Static XY checks: Servo Y <-> Servo X, Vise Clamp -> X-Rack
        record_clear("servo_y <-> servo_x", dist_aabb_to_aabb(tuple(role_envelopes["servo_y"]), tuple(role_envelopes["servo_x"])), "nominal")
        record_clear("xy_vise_clamp_bar -> X-Rack", dist_aabb_to_aabb(tuple(role_envelopes["xy_vise_clamp_bar"]), x_rack_box), "nominal")

        # Focus Mod checks across Z-focus travel dZ in [-7.0, +4.5]
        for r in ("focus_clamp_left", "focus_clamp_right", "servo_focus"):
            b = tuple(role_envelopes[r])
            record_clear(f"{r} -> Left Coarse Knob", dist_aabb_to_x_cyl(b, 90.5, 98.0, 23.15, -50.0, -29.5), "static")
            record_clear(f"{r} -> Left Grad Collar", dist_aabb_to_x_cyl(b, 90.5, 98.0, 17.25, -53.5, -50.0), "static")
            record_clear(f"{r} -> Z-Carrier", dist_aabb_to_aabb(b, z_carrier_box), "static")
            record_clear(f"{r} -> Z-Stop Thumbscrew", dist_aabb_to_aabb(b, z_stop_box), "static")
            record_clear(f"{r} -> Red Dimmer", dist_aabb_to_aabb(b, dimmer_box), "static")
            for dZ in (-7.0, 0.0, 4.5):
                stage_plate = (-61.0, 61.0, -61.5, 54.5, 133.0 + dZ, 155.5 + dZ)
                record_clear(f"{r} -> Stage Plate", dist_aabb_to_aabb(b, stage_plate), f"dZ={dZ:+.1f}")

        # Focus gears clearance vs coarse knob / graduated collar / mounting plate
        fg_box = tuple(role_envelopes["focus_clamp_gear_focus"])
        fp_box = tuple(role_envelopes["focus_pinion_focus"])
        # Clamp gear collar ends at X=-54.0 vs graduated collar at X=-53.5 -> +0.50 mm!
        record_clear("focus_clamp_gear -> Left Grad Collar (axial X)", (-53.5) - fg_box[1], "static")
        # Pinion gear right face X=-72.4 vs mounting plate front X=-71.8 -> +0.60 mm!
        record_clear("focus_pinion -> Mount Plate (axial X)", (-71.8) - fp_box[1], "static")

        print("\nKey Worst-Case 3D Clearances Across Full Travel (dY in [-15,+15], dZ in [-7,+4.5]):")
        sweep_failures = []
        highlight_keys = [
            "xy_lower_x_gear -> Bellows",
            "xy_lower_x_gear -> White Base Wing",
            "xy_upper_y_gear -> Condenser",
            "servo_y -> Bellows",
            "servo_y -> White Base Wing",
            "servo_y -> Power Switch",
            "servo_x -> White Base Wing",
            "servo_x -> Right Focus Knob",
            "servo_y <-> servo_x",
            "xy_vise_clamp_bar -> X-Rack",
            "servo_focus -> Left Coarse Knob",
            "focus_clamp_left -> Left Coarse Knob",
            "focus_clamp_left -> Z-Carrier",
            "focus_clamp_left -> Z-Stop Thumbscrew",
            "focus_clamp_left -> Stage Plate",
            "servo_focus -> Red Dimmer",
            "focus_clamp_gear -> Left Grad Collar (axial X)",
            "focus_pinion -> Mount Plate (axial X)",
        ]
        for k in highlight_keys:
            if k in sweep_min:
                val, pose = sweep_min[k]
                tag = "OK" if val >= 0.4 else "FAIL!"
                print(f"  [{tag:5s}] {k:46s}: {val:+7.2f} mm  (worst at {pose})")
        for k, (val, pose) in sorted(sweep_min.items()):
            if val < 0.0:
                sweep_failures.append({"check": k, "clearance_mm": round(val, 3), "pose": pose})
                print(f"  [NEGATIVE CLEARANCE!] {k}: {val:+.3f} mm at {pose}")

        # ======================================================================
        # 2. Sketch Constraint & Regeneration Audit on BOTH New Mod Part Studios
        # ======================================================================
        print("\n" + "=" * 88)
        print("2. MOD PART STUDIOS CONSTRAINT & PARAMETRIC AUDIT")
        print("=" * 88)
        vs_vars_list = await vm.get_variables(H.DOC_ID, H.WS_ID, H.VS_ID)
        vs_var_names = {v.name for v in vs_vars_list}

        mod_audits = []
        for lbl, eid, exp_b in [
            ("XY Stage Motorization Mod", ps_mod_xy, 6),
            ("Focus Motorization Mod", ps_mod_focus, 4),
        ]:
            fdoc = await client.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{eid}/features")
            rep = audit_part_studio(lbl, eid, fdoc, bd_map[eid], exp_b, [])
            undef = sorted(k for k in rep["all_var_refs"] if k not in vs_var_names)
            rep["undefined_vars"] = undef
            mod_audits.append(rep)
            print(
                f"  {lbl:26s} | feats={rep['feature_count']:3d} (bad={len(rep['bad_features'])}) | "
                f"sk={rep['sketch_count']:2d} (flag={len(rep['flagged_sketches'])}) | "
                f"C={rep['total_constraints']:4d} (dim={rep['total_dim_constraints']:3d}, "
                f"geom={rep['total_geom_constraints']:3d}, fix={rep['total_fix_constraints']:2d}, "
                f"ext={rep['total_external_anchors']:2d}) | #vars={sum(rep['sketch_var_refs'].values()):2d} | "
                f"undef={undef} | bodies={rep['body_count']}/{exp_b}"
            )
            for fs in rep["flagged_sketches"]:
                print(f"    [FLAGGED SKETCH] {fs['name']} issues={fs['issues']}")

        # ======================================================================
        # 3. Live Parametric Ratio Stress Test (preserving exact VS variable order!)
        # ======================================================================
        stress_report: Dict[str, Any] = {"skipped": skip_stress}
        if not skip_stress:
            print("\n" + "=" * 88)
            print("3. LIVE PARAMETRIC RATIO STRESS TEST (XY 20:30, Focus 30:30 -> Restore 16:32, 24:36)")
            print("=" * 88)
            orig_entries = [
                {
                    "name": v.name,
                    "type": v.type or "LENGTH",
                    "expression": v.expression,
                    **({"description": v.description} if v.description else {}),
                }
                for v in vs_vars_list
            ]
            stress_overrides = {
                "xy_motor_teeth": "20",
                "xy_knob_teeth": "30",
                "focus_motor_teeth": "30",
                "focus_knob_teeth": "30",
            }
            stress_entries = [
                {**e, "expression": stress_overrides.get(e["name"], e["expression"])}
                for e in orig_entries
            ]

            def summarize_gear_bboxes(bd: Dict[str, Any]) -> Dict[str, List[float]]:
                out = {}
                for b in solid_bodies(bd):
                    nm = (b.get("properties") or {}).get("name") or b["id"]
                    bb = body_aabb_mm(b)
                    out[nm] = [round(bb[1] - bb[0], 2), round(bb[3] - bb[2], 2), round(bb[5] - bb[4], 2)]
                return out

            default_xy_sizes = summarize_gear_bboxes(bd_map[ps_mod_xy])
            default_focus_sizes = summarize_gear_bboxes(bd_map[ps_mod_focus])

            try:
                await vm.set_variables(H.DOC_ID, H.WS_ID, H.VS_ID, stress_entries, replace_all=True)
                xy_f_s = await client.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{ps_mod_xy}/features")
                fo_f_s = await client.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{ps_mod_focus}/features")
                xy_bd_s = await H.get_bodydetails_raw(client, ps_mod_xy)
                fo_bd_s = await H.get_bodydetails_raw(client, ps_mod_focus)

                xy_bad_s = [
                    (f.get("name"), (xy_f_s.get("featureStates") or {}).get(f["featureId"], {}).get("featureStatus"))
                    for f in (xy_f_s.get("features") or [])
                    if (xy_f_s.get("featureStates") or {}).get(f["featureId"], {}).get("featureStatus") not in ("OK", "INFO")
                ]
                fo_bad_s = [
                    (f.get("name"), (fo_f_s.get("featureStates") or {}).get(f["featureId"], {}).get("featureStatus"))
                    for f in (fo_f_s.get("features") or [])
                    if (fo_f_s.get("featureStates") or {}).get(f["featureId"], {}).get("featureStatus") not in ("OK", "INFO")
                ]
                stress_xy_sizes = summarize_gear_bboxes(xy_bd_s)
                stress_focus_sizes = summarize_gear_bboxes(fo_bd_s)

                print(f"  [STRESS XY 20T:30T]    bad_features={len(xy_bad_s)} {xy_bad_s}")
                for k in sorted(stress_xy_sizes):
                    print(f"    {k:38s}: default={default_xy_sizes.get(k)} -> stress={stress_xy_sizes[k]}")
                print(f"  [STRESS Focus 30T:30T] bad_features={len(fo_bad_s)} {fo_bad_s}")
                for k in sorted(stress_focus_sizes):
                    print(f"    {k:38s}: default={default_focus_sizes.get(k)} -> stress={stress_focus_sizes[k]}")
            finally:
                # ALWAYS restore default Variable Studio values cleanly!
                await vm.set_variables(H.DOC_ID, H.WS_ID, H.VS_ID, orig_entries, replace_all=True)

            # Verify restored defaults regenerate cleanly OK
            xy_f_r = await client.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{ps_mod_xy}/features")
            fo_f_r = await client.get(f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{ps_mod_focus}/features")
            asm_f_r = await am.get_features(H.DOC_ID, H.WS_ID, asm_id)
            xy_bad_r = [f.get("name") for f in (xy_f_r.get("features") or []) if (xy_f_r.get("featureStates") or {}).get(f["featureId"], {}).get("featureStatus") not in ("OK", "INFO")]
            fo_bad_r = [f.get("name") for f in (fo_f_r.get("features") or []) if (fo_f_r.get("featureStates") or {}).get(f["featureId"], {}).get("featureStatus") not in ("OK", "INFO")]
            asm_bad_r = [f.get("name") for f in (asm_f_r.get("features") or []) if (asm_f_r.get("featureStates") or {}).get(f["featureId"], {}).get("featureStatus") not in ("OK", "INFO")]
            print(f"  [RESTORED DEFAULTS]    xy_bad={len(xy_bad_r)}, focus_bad={len(fo_bad_r)}, asm_bad={len(asm_bad_r)}")
            stress_report = {
                "stress_xy_bad": xy_bad_s,
                "stress_focus_bad": fo_bad_s,
                "default_xy_sizes_mm": default_xy_sizes,
                "stress_xy_sizes_mm": stress_xy_sizes,
                "default_focus_sizes_mm": default_focus_sizes,
                "stress_focus_sizes_mm": stress_focus_sizes,
                "restored_bad": {"xy": xy_bad_r, "focus": fo_bad_r, "asm": asm_bad_r},
            }

        # ======================================================================
        # 4. 5 High-Res Visual Verification Renders
        # ======================================================================
        rendered: Dict[str, str] = {}
        if not skip_render:
            print("\n" + "=" * 88)
            print("4. HIGH-RES VISUAL VERIFICATION RENDERS (5 shadedviews)")
            print("=" * 88)
            OUT_BRAIN_DIR.mkdir(parents=True, exist_ok=True)

            # 1) Full 3/4 Isometric of Microscope Motorized Assembly
            img_iso = await render_element_view(client, "assembly", asm_id, make_view_matrix(45.0, 18.0), width=1400, height=1600)
            p_iso = OUT_BRAIN_DIR / "mod_iso.png"
            img_iso.save(p_iso)
            rendered["mod_iso.png"] = str(p_iso)
            print(f"  Saved {p_iso}")

            # 2) Front-Right XY Close-Up (tight crop of high-res Az=52, El=14 render!)
            img_xy_full = await render_element_view(client, "assembly", asm_id, make_view_matrix(52.0, 14.0), width=1800, height=2000)
            img_xy_crop = crop_relative(img_xy_full, (0.28, 0.50, 1.00, 0.94))
            p_xy = OUT_BRAIN_DIR / "mod_xy_closeup.png"
            img_xy_crop.save(p_xy)
            rendered["mod_xy_closeup.png"] = str(p_xy)
            print(f"  Saved {p_xy}")

            # 3) XY Underside View (looking up from Front-Right below: Bay 1/2 lugs, vise clamp, lower X gear, Servo Y & X, bellows clearance!)
            img_under_full = await render_element_view(client, "assembly", asm_id, make_view_matrix(36.0, -40.0), width=1800, height=1800)
            img_under_crop = crop_relative(img_under_full, (0.30, 0.36, 1.00, 0.92))
            p_under = OUT_BRAIN_DIR / "mod_xy_underside.png"
            img_under_crop.save(p_under)
            rendered["mod_xy_underside.png"] = str(p_under)
            print(f"  Saved {p_under}")

            # 4) Left-Side Focus Close-Up (Az=-66, El=14 — neck clamp, tucked Focus XL430, coarse knob clearance, meshed 24T->36T gears!)
            img_foc_full = await render_element_view(client, "assembly", asm_id, make_view_matrix(-66.0, 14.0), width=1800, height=2000)
            img_foc_crop = crop_relative(img_foc_full, (0.00, 0.44, 0.62, 0.90))
            p_foc = OUT_BRAIN_DIR / "mod_focus_left.png"
            img_foc_crop.save(p_foc)
            rendered["mod_focus_left.png"] = str(p_foc)
            print(f"  Saved {p_foc}")

            # 5) Rear 3/4 Clamps View (Az=-148, El=20 — 2-piece neck clamp behind spine, TTL cable clip & all 3 XL430 servos!)
            img_rear = await render_element_view(client, "assembly", asm_id, make_view_matrix(-148.0, 20.0), width=1400, height=1600)
            p_rear = OUT_BRAIN_DIR / "mod_rear_clamps.png"
            img_rear.save(p_rear)
            rendered["mod_rear_clamps.png"] = str(p_rear)
            print(f"  Saved {p_rear}")

        report = {
            "interference": {
                "instances_checked": len(world_items),
                "pairs_checked": total_pairs,
                "overlap_categories": overlap_cats,
                "unexpected_overlaps": unexpected_overlaps,
            },
            "sweep_clearances_mm": {k: {"min_mm": round(v[0], 3), "pose": v[1]} for k, v in sweep_min.items()},
            "sweep_failures": sweep_failures,
            "mod_studio_audits": [
                {k: v for k, v in r.items() if k != "sketches"}
                for r in mod_audits
            ],
            "stress_test": stress_report,
            "rendered_files": rendered,
        }
        REPORT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved full verification report -> {REPORT_JSON_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
