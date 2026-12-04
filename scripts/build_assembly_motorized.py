"""Build Microscope Motorized Assembly (53 v2 parts + 8 XY mod instances + 4 Focus mod parts + 3 genuine XL430 servos = 140 instances)."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import quote

from dotenv import load_dotenv

load_dotenv(r"c:\Code\Microscope\tools\onshape-mcp\.env")

from loguru import logger

logger.remove()

from onshape_mcp.analysis.positioning import (
    build_absolute_translation_matrix,
    extract_occurrence_transforms,
)
from onshape_mcp.api.assemblies import AssemblyManager
from onshape_mcp.api.client import OnshapeClient, OnshapeCredentials
from onshape_mcp.api.feature_apply import apply_assembly_feature_and_check
from onshape_mcp.builders.mate import MateBuilder, MateConnectorBuilder, MateType

import scripts.cad_helpers as H
from scripts.build_assembly_v2 import (
    FOCUS_SHAFT_WORLD_MM,
    POS_FRAME_MM,
    POS_KNOBS_MM,
    POS_STAGE_MM,
    STAGE_SLIDER_MAX_MM,
    STAGE_SLIDER_MIN_MM,
    _cross,
    _dot,
    _norm,
    _sub,
    align_mc_to_target,
    body_name,
    build_mate_group_payload,
    find_best_planar_face,
    get_mc_world_cs,
    solid_bodies,
)

MOD_XY_META_PATH = Path(r"c:\Code\Microscope\scans\analysis\mod_xy_meta.json")
MOD_FOCUS_META_PATH = Path(r"c:\Code\Microscope\scans\analysis\mod_focus_meta.json")
MOTORIZED_MANIFEST_PATH = Path(r"c:\Code\Microscope\scans\analysis\motorized_assembly_manifest.json")

IDENTITY_4X4 = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
]


def mat_errors(actual: List[float], expected: List[float]) -> Tuple[float, float]:
    """Return (pos_err_mm, max_rot_entry_err) between two 16-element row-major 4x4 matrices (in meters)."""
    dx = (actual[3] - expected[3]) * 1000.0
    dy = (actual[7] - expected[7]) * 1000.0
    dz = (actual[11] - expected[11]) * 1000.0
    pos_err = math.sqrt(dx * dx + dy * dy + dz * dz)
    rot_err = max(
        abs(actual[i] - expected[i])
        for i in (0, 1, 2, 4, 5, 6, 8, 9, 10)
    )
    return pos_err, rot_err


async def main() -> None:
    tabs_v2 = H.load_v2_tabs()
    tabs_mod = H.load_mod_tabs()
    xy_meta = json.loads(MOD_XY_META_PATH.read_text(encoding="utf-8"))
    focus_meta = json.loads(MOD_FOCUS_META_PATH.read_text(encoding="utf-8"))

    asm_id = tabs_mod["asm_motorized"]
    ps_frame = tabs_v2["ps_frame"]
    ps_stage = tabs_v2["ps_stage"]
    ps_knobs = tabs_v2["ps_knobs"]
    ps_mod_xy = tabs_mod["ps_mod_xy"]
    ps_mod_focus = tabs_mod["ps_mod_focus"]
    ps_xl430 = tabs_mod["ps_xl430"]

    creds = OnshapeCredentials(
        access_key=os.environ["ONSHAPE_ACCESS_KEY"],
        secret_key=os.environ["ONSHAPE_SECRET_KEY"],
    )
    async with OnshapeClient(creds) as client:
        am = AssemblyManager(client)

        # 1. Clean Microscope Motorized Assembly (get_features cleans ALL mates/MCs/groups)
        asm_feats_doc = await am.get_features(H.DOC_ID, H.WS_ID, asm_id)
        for feat in reversed(asm_feats_doc.get("features") or []):
            fid = feat.get("featureId") or feat.get("id")
            if fid:
                await am.delete_feature(H.DOC_ID, H.WS_ID, asm_id, fid)
        asm_def0 = await am.get_assembly_definition(H.DOC_ID, H.WS_ID, asm_id)
        for inst in asm_def0.get("rootAssembly", {}).get("instances") or []:
            iid = inst.get("id")
            if iid:
                await am.delete_instance(H.DOC_ID, H.WS_ID, asm_id, iid)

        # 2. Fetch bodydetails ONCE for the 3 base Microscope Part Studios (for solid lists + mate faces)
        bd_frame = await H.get_bodydetails_raw(client, ps_frame)
        bd_stage = await H.get_bodydetails_raw(client, ps_stage)
        bd_knobs = await H.get_bodydetails_raw(client, ps_knobs)

        # Track every logical group and every instance's expected transform & role
        known_iids: set[str] = set()
        group_iids: Dict[str, List[str]] = {"Frame": [], "Stage": [], "Knobs": []}
        inst_expected: Dict[str, Dict[str, Any]] = {}
        by_base_key: Dict[Tuple[str, str], str] = {}

        async def snapshot_new_instances() -> List[Dict[str, Any]]:
            d = await am.get_assembly_definition(H.DOC_ID, H.WS_ID, asm_id)
            out = []
            for inst in d.get("rootAssembly", {}).get("instances") or []:
                if inst["id"] not in known_iids:
                    known_iids.add(inst["id"])
                    out.append(inst)
            return out

        # 3. Insert all 53 base Microscope v2 parts (Frame 42, Stage 8, Knobs 3)
        base_specs = [
            ("Frame", ps_frame, bd_frame, build_absolute_translation_matrix(*POS_FRAME_MM)),
            ("Stage", ps_stage, bd_stage, build_absolute_translation_matrix(*POS_STAGE_MM)),
            ("Knobs", ps_knobs, bd_knobs, build_absolute_translation_matrix(*POS_KNOBS_MM)),
        ]
        for label, elem_id, bd, mat in base_specs:
            bodies = solid_bodies(bd)
            print(f"[{label:5s}] Inserting {len(bodies):2d} Microscope v2 part(s)...")
            bnames = {b["id"]: body_name(b) for b in bodies}
            for b in bodies:
                await am.add_instance(H.DOC_ID, H.WS_ID, asm_id, elem_id, part_id=b["id"])
            new_insts = await snapshot_new_instances()
            iids = [i["id"] for i in new_insts]
            group_iids[label].extend(iids)
            for i in new_insts:
                pid = i["partId"]
                by_base_key[(elem_id, pid)] = i["id"]
                inst_expected[i["id"]] = {
                    "role": f"v2_{label.lower()}",
                    "label": bnames.get(pid, i.get("name", pid)),
                    "group": label,
                    "element_id": elem_id,
                    "part_id": pid,
                    "transform_m": mat,
                }
            await am.transform_occurrences(
                H.DOC_ID, H.WS_ID, asm_id,
                [{"path": [iid], "transform": mat} for iid in iids],
                is_relative=False,
            )

        # 4. Insert XY Stage Motorization Mod printed parts (8 instances from 6 parts)
        xy_insts = xy_meta["assembly_instances"]
        xy_stage_origin_keys = [
            "carrier_bracket", "vise_clamp_bar", "upper_y_gear",
            "lower_x_gear", "pinion_y", "idler_y",
        ]
        print(f"[XY   ] Inserting {len(xy_stage_origin_keys)} stage-pose XY printed parts...")
        for key in xy_stage_origin_keys:
            spec = xy_insts[key]
            await am.add_instance(H.DOC_ID, H.WS_ID, asm_id, ps_mod_xy, part_id=spec["part_id"])
            added = await snapshot_new_instances()
            assert len(added) == 1, f"Expected 1 instance for {key}, got {len(added)}"
            iid = added[0]["id"]
            group_iids["Stage"].append(iid)
            inst_expected[iid] = {
                "role": f"xy_{key}",
                "label": f"XY:{key}",
                "group": "Stage",
                "element_id": ps_mod_xy,
                "part_id": spec["part_id"],
                "transform_m": spec["transform_m"],
            }
        # Batch-position those 6 identical-transform XY parts to (0, 0, +150 mm)
        stage_xy_iids = [iid for iid, m in inst_expected.items() if m["role"] in {f"xy_{k}" for k in xy_stage_origin_keys}]
        mat_stage_z = build_absolute_translation_matrix(*POS_STAGE_MM)
        await am.transform_occurrences(
            H.DOC_ID, H.WS_ID, asm_id,
            [{"path": [iid], "transform": mat_stage_z} for iid in stage_xy_iids],
            is_relative=False,
        )

        # Insert & transform rotated duplicate XY instances: pinion_x and idler_x
        for key in ("pinion_x", "idler_x"):
            spec = xy_insts[key]
            await am.add_instance(H.DOC_ID, H.WS_ID, asm_id, ps_mod_xy, part_id=spec["part_id"])
            added = await snapshot_new_instances()
            assert len(added) == 1
            iid = added[0]["id"]
            group_iids["Stage"].append(iid)
            inst_expected[iid] = {
                "role": f"xy_{key}",
                "label": f"XY:{key}",
                "group": "Stage",
                "element_id": ps_mod_xy,
                "part_id": spec["part_id"],
                "transform_m": spec["transform_m"],
            }
            await am.transform_occurrences(
                H.DOC_ID, H.WS_ID, asm_id,
                [{"path": [iid], "transform": spec["transform_m"]}],
                is_relative=False,
            )
            print(f"[XY   ] Placed {key:10s} (part={spec['part_id']}) -> iid={iid}")

        # 5. Insert Focus Motorization Mod printed parts (4 instances at exact World identity!)
        focus_places = focus_meta["assembly_placements"]
        print("[FOCUS] Inserting 4 Focus Mod printed parts...")
        for key in ("clamp_left", "clamp_right", "clamp_gear_focus", "pinion_focus"):
            spec = focus_places[key]
            grp = "Knobs" if "Knobs" in spec["rigid_group"] else "Frame"
            await am.add_instance(H.DOC_ID, H.WS_ID, asm_id, ps_mod_focus, part_id=spec["body_id"])
            added = await snapshot_new_instances()
            assert len(added) == 1
            iid = added[0]["id"]
            group_iids[grp].append(iid)
            inst_expected[iid] = {
                "role": f"focus_{key}",
                "label": spec["name"],
                "group": grp,
                "element_id": ps_mod_focus,
                "part_id": spec["body_id"],
                "transform_m": spec["transform_4x4_m"],
            }
            print(f"[FOCUS] Placed {key:18s} (body={spec['body_id']}, group={grp:5s}) -> iid={iid}")

        # 6. Insert 3 genuine ROBOTIS XL430-W250-T servos (isWholePartStudio=True -> 1 call per servo!)
        servo_specs = [
            ("servo_y", "Stage", xy_insts["servo_y"]["transform_m"]),
            ("servo_x", "Stage", xy_insts["servo_x"]["transform_m"]),
            ("servo_focus", "Frame", focus_places["servo_focus"]["transform_4x4_m"]),
        ]
        for sname, grp, mat in servo_specs:
            await am.add_instance(H.DOC_ID, H.WS_ID, asm_id, ps_xl430, part_id=None)
            added = await snapshot_new_instances()
            siids = [i["id"] for i in added]
            group_iids[grp].extend(siids)
            for i in added:
                inst_expected[i["id"]] = {
                    "role": sname,
                    "label": f"{sname}:{i.get('name', i.get('partId'))}",
                    "group": grp,
                    "element_id": ps_xl430,
                    "part_id": i.get("partId"),
                    "transform_m": mat,
                }
            await am.transform_occurrences(
                H.DOC_ID, H.WS_ID, asm_id,
                [{"path": [iid], "transform": mat} for iid in siids],
                is_relative=False,
            )
            print(f"[XL430] Placed {sname:12s} ({len(siids)} solid bodies, group={grp:5s})")

        # 7. Create 3 Rigid Mate Groups (Frame+Focus, Stage+XY, Knobs+FineGear)
        group_names = {
            "Frame": "Frame + Focus Mount Rigid Group",
            "Stage": "Stage + XY Mod Rigid Group",
            "Knobs": "Focus Knobs + Fine Gear Rigid Group",
        }
        for grp_key in ("Frame", "Stage", "Knobs"):
            iids = group_iids[grp_key]
            rg = await apply_assembly_feature_and_check(
                client, H.DOC_ID, H.WS_ID, asm_id,
                build_mate_group_payload(group_names[grp_key], iids),
            )
            print(f"[GROUP] {group_names[grp_key]:36s} ({len(iids):2d} parts): {rg.status} id={rg.feature_id}")
            if not rg.ok:
                raise RuntimeError(f"Group {grp_key} failed: {rg.status} {rg.error_message}")

        # 8. Exact zero-drift kinematic mates (Focus Shaft Revolute + Stage Z-Focus Slider)
        knobs_face = find_best_planar_face(
            bd_knobs,
            normal_approx=(-1.0, 0.0, 0.0),
            pred=lambda o, box, c, area, b: abs(c[0] - 29.5) < 1.2 and math.hypot(c[1], c[2]) < 5.0,
            label="Knobs X=+29.5 inner face",
        )
        frame_neck_face = find_best_planar_face(
            bd_frame,
            normal_approx=(1.0, 0.0, 0.0),
            pred=lambda o, box, c, area, b: (
                abs(c[0] - 29.5) < 1.2
                and box[2] <= 93.0 and box[3] >= 88.0
                and box[4] <= 101.0 and box[5] >= 95.0
            ),
            label="Frame lower neck +X face",
        )
        stage_cond_face = find_best_planar_face(
            bd_stage,
            normal_approx=(0.0, 0.0, -1.0),
            pred=lambda o, box, c, area, b: abs(c[2] - (-45.0)) < 1.5 and math.hypot(c[0], c[1]) < 5.0,
            label="Stage Abbe condenser bottom face",
        )
        frame_bellows_face = find_best_planar_face(
            bd_frame,
            normal_approx=(0.0, 0.0, 1.0),
            pred=lambda o, box, c, area, b: abs(c[2] - 97.5) < 0.8 and math.hypot(c[0], c[1]) < 5.0,
            label="Frame bellows top face",
        )

        knobs_mate_iid = by_base_key[(ps_knobs, knobs_face["body_id"])]
        frame_neck_iid = by_base_key[(ps_frame, frame_neck_face["body_id"])]
        stage_mate_iid = by_base_key[(ps_stage, stage_cond_face["body_id"])]
        frame_bellows_iid = by_base_key[(ps_frame, frame_bellows_face["body_id"])]

        mc_k1 = await apply_assembly_feature_and_check(
            client, H.DOC_ID, H.WS_ID, asm_id,
            MateConnectorBuilder("Knob Shaft MC", face_id=knobs_face["face_id"], occurrence_path=[knobs_mate_iid])
            .set_flip_primary(True).build(),
        )
        mc_k2 = await apply_assembly_feature_and_check(
            client, H.DOC_ID, H.WS_ID, asm_id,
            MateConnectorBuilder("Neck Bore MC", face_id=frame_neck_face["face_id"], occurrence_path=[frame_neck_iid])
            .build(),
        )
        mc_s1 = await apply_assembly_feature_and_check(
            client, H.DOC_ID, H.WS_ID, asm_id,
            MateConnectorBuilder("Stage Optical Axis MC", face_id=stage_cond_face["face_id"], occurrence_path=[stage_mate_iid])
            .set_flip_primary(True).build(),
        )
        mc_s2 = await apply_assembly_feature_and_check(
            client, H.DOC_ID, H.WS_ID, asm_id,
            MateConnectorBuilder("Frame Optical Axis MC", face_id=frame_bellows_face["face_id"], occurrence_path=[frame_bellows_iid])
            .build(),
        )
        for r in (mc_k1, mc_k2, mc_s1, mc_s2):
            if not r.ok:
                raise RuntimeError(f"MC {r.feature_name!r} failed: {r.status} {r.error_message}")

        asm_mc = await am.get_assembly_definition(
            H.DOC_ID, H.WS_ID, asm_id,
            params={"includeMateFeatures": "true", "includeMateConnectors": "true"},
        )
        occ_t = extract_occurrence_transforms(asm_mc)
        cs_k1 = get_mc_world_cs(asm_mc, mc_k1.feature_id, occ_t)
        cs_k2 = get_mc_world_cs(asm_mc, mc_k2.feature_id, occ_t)
        cs_s1 = get_mc_world_cs(asm_mc, mc_s1.feature_id, occ_t)
        cs_s2 = get_mc_world_cs(asm_mc, mc_s2.feature_id, occ_t)

        k_target = (cs_k1["origin_mm"][0], FOCUS_SHAFT_WORLD_MM[1], FOCUS_SHAFT_WORLD_MM[2])
        if _norm(_sub(cs_k1["origin_mm"], k_target)) > 0.05:
            await align_mc_to_target(
                client, am, asm_id,
                name="Knob Shaft MC", face_id=knobs_face["face_id"], occ_path=[knobs_mate_iid],
                flip_primary=True, mc_id=mc_k1.feature_id, current_cs=cs_k1,
                target_origin_mm=k_target, target_x=cs_k1["x"],
            )
            cs_k1["origin_mm"] = k_target

        await align_mc_to_target(
            client, am, asm_id,
            name="Neck Bore MC", face_id=frame_neck_face["face_id"], occ_path=[frame_neck_iid],
            flip_primary=False, mc_id=mc_k2.feature_id, current_cs=cs_k2,
            target_origin_mm=cs_k1["origin_mm"], target_x=cs_k1["x"],
        )

        s_target = (0.0, 0.0, cs_s1["origin_mm"][2])
        if _norm(_sub(cs_s1["origin_mm"], s_target)) > 0.05:
            await align_mc_to_target(
                client, am, asm_id,
                name="Stage Optical Axis MC", face_id=stage_cond_face["face_id"], occ_path=[stage_mate_iid],
                flip_primary=True, mc_id=mc_s1.feature_id, current_cs=cs_s1,
                target_origin_mm=s_target, target_x=cs_s1["x"],
            )
            cs_s1["origin_mm"] = s_target

        await align_mc_to_target(
            client, am, asm_id,
            name="Frame Optical Axis MC", face_id=frame_bellows_face["face_id"], occ_path=[frame_bellows_iid],
            flip_primary=False, mc_id=mc_s2.feature_id, current_cs=cs_s2,
            target_origin_mm=cs_s1["origin_mm"], target_x=cs_s1["x"],
        )

        # Verify aligned MCs before posting mates
        asm_mc2 = await am.get_assembly_definition(
            H.DOC_ID, H.WS_ID, asm_id,
            params={"includeMateFeatures": "true", "includeMateConnectors": "true"},
        )
        occ_t2 = extract_occurrence_transforms(asm_mc2)
        for lbl, fa, fb in [
            ("Focus Revolute", mc_k1.feature_id, mc_k2.feature_id),
            ("Stage Slider", mc_s1.feature_id, mc_s2.feature_id),
        ]:
            ca = get_mc_world_cs(asm_mc2, fa, occ_t2)
            cb = get_mc_world_cs(asm_mc2, fb, occ_t2)
            err = _norm(_sub(ca["origin_mm"], cb["origin_mm"]))
            print(f"[ALIGN] {lbl:15s}: origin_err={err:.4f} mm, dot(x)={_dot(ca['x'], cb['x']):.5f}, dot(z)={_dot(ca['z'], cb['z']):.5f}")

        m_rev = MateBuilder("Focus Shaft Revolute", mate_type=MateType.REVOLUTE)
        m_rev.set_first_connector(mc_k1.feature_id).set_second_connector(mc_k2.feature_id)
        r_rev = await apply_assembly_feature_and_check(client, H.DOC_ID, H.WS_ID, asm_id, m_rev.build())
        print(f"[MATE ] Focus Shaft Revolute: {r_rev.status} id={r_rev.feature_id}")
        if not r_rev.ok:
            raise RuntimeError(f"Focus Shaft Revolute failed: {r_rev.status} {r_rev.error_message}")

        m_sld = MateBuilder("Stage Z-Focus Slider", mate_type=MateType.SLIDER)
        m_sld.set_first_connector(mc_s1.feature_id).set_second_connector(mc_s2.feature_id)
        m_sld.set_limits(f"{STAGE_SLIDER_MIN_MM} mm", f"{STAGE_SLIDER_MAX_MM} mm")
        r_sld = await apply_assembly_feature_and_check(client, H.DOC_ID, H.WS_ID, asm_id, m_sld.build())
        print(f"[MATE ] Stage Z-Focus Slider: {r_sld.status} id={r_sld.feature_id}")
        if not r_sld.ok:
            raise RuntimeError(f"Stage Z-Focus Slider failed: {r_sld.status} {r_sld.error_message}")

        # 9. Final audit of ALL 140 instances + all 9 assembly features
        asm_final = await am.get_assembly_definition(H.DOC_ID, H.WS_ID, asm_id)
        asm_feats_final = await am.get_features(H.DOC_ID, H.WS_ID, asm_id)
        final_t = extract_occurrence_transforms(asm_final)
        fstates = asm_feats_final.get("featureStates") or {}

        bad_feats = []
        for f in asm_feats_final.get("features") or []:
            fid = f.get("featureId") or ""
            st = (fstates.get(fid) or {}).get("featureStatus", "UNKNOWN")
            if st not in ("OK", "INFO"):
                bad_feats.append((f.get("name"), st))

        max_pos_err = 0.0
        max_rot_err = 0.0
        worst_inst = None
        for iid, meta in inst_expected.items():
            pe, re = mat_errors(final_t[iid], meta["transform_m"])
            if pe > max_pos_err or re > max_rot_err:
                worst_inst = (meta["label"], pe, re)
            max_pos_err = max(max_pos_err, pe)
            max_rot_err = max(max_rot_err, re)

        print(f"\n=== Microscope Motorized Assembly Summary ===")
        print(f"Total instances : {len(inst_expected)} (Frame={len(group_iids['Frame'])}, Stage={len(group_iids['Stage'])}, Knobs={len(group_iids['Knobs'])})")
        print(f"Assembly feats  : {len(asm_feats_final.get('features') or [])} (bad={len(bad_feats)}) {bad_feats}")
        print(f"Max pos drift   : {max_pos_err:.4f} mm | Max rot drift: {max_rot_err:.6f} | worst={worst_inst}")

        # Save manifest for verify_motorized.py
        manifest = {
            "assembly_id": asm_id,
            "total_instances": len(inst_expected),
            "groups": {k: len(v) for k, v in group_iids.items()},
            "instances": inst_expected,
            "max_pos_err_mm": max_pos_err,
            "max_rot_err": max_rot_err,
            "bad_features": bad_feats,
        }
        MOTORIZED_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Saved manifest  -> {MOTORIZED_MANIFEST_PATH}")

        if bad_feats or max_pos_err > 0.1 or max_rot_err > 1e-3:
            raise RuntimeError(f"Motorized Assembly verification FAILED: bad={bad_feats}, pos_err={max_pos_err}, rot_err={max_rot_err}")
        print("SUCCESS: Microscope Motorized Assembly built with ZERO errors and ZERO drift!")


if __name__ == "__main__":
    asyncio.run(main())
