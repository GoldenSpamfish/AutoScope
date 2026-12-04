"""Assemble multi-part styled Microscope v2 (Frame & Neck, Stage & Underside, Focus Knobs) in Microscope Assembly v2."""

from __future__ import annotations

import asyncio
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple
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

# Exact world placement targets (mm)
POS_FRAME_MM = (0.0, 0.0, 0.0)
POS_STAGE_MM = (0.0, 0.0, 150.0)
POS_KNOBS_MM = (0.0, 90.5, 98.0)

# Nominal kinematic targets (mm)
FOCUS_SHAFT_WORLD_MM = (29.5, 90.5, 98.0)
STAGE_SLIDER_MIN_MM = -7.0
STAGE_SLIDER_MAX_MM = 4.5


def solid_bodies(bd: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        b
        for b in bd.get("bodies", [])
        if b.get("type") == "SOLID" and not b.get("consumedByComposite", False)
    ]


def body_name(body: Dict[str, Any]) -> str:
    return (body.get("properties") or {}).get("name") or body.get("id", "unknown")


def body_aabb_mm(body: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    xs, ys, zs = [], [], []
    for f in body.get("faces", []):
        box = f.get("box") or {}
        for k in ("minCorner", "maxCorner"):
            pt = box.get(k)
            if pt:
                xs.append(pt["x"] * 1000.0)
                ys.append(pt["y"] * 1000.0)
                zs.append(pt["z"] * 1000.0)
    if not xs:
        for v in body.get("vertices", []):
            pt = v.get("point") or {}
            xs.append(pt["x"] * 1000.0)
            ys.append(pt["y"] * 1000.0)
            zs.append(pt["z"] * 1000.0)
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


def face_box_mm(face: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    box = face.get("box") or {}
    mn = box.get("minCorner") or {"x": 0.0, "y": 0.0, "z": 0.0}
    mx = box.get("maxCorner") or mn
    return (
        mn["x"] * 1000.0,
        mx["x"] * 1000.0,
        mn["y"] * 1000.0,
        mx["y"] * 1000.0,
        mn["z"] * 1000.0,
        mx["z"] * 1000.0,
    )


def find_best_planar_face(
    bd: Dict[str, Any],
    *,
    normal_approx: Tuple[float, float, float],
    pred,
    dot_min: float = 0.98,
    label: str = "face",
) -> Dict[str, Any]:
    """Find the largest-area planar face matching outward normal and predicate(origin_mm, box_mm, center_mm, area_mm2, body)."""
    nx, ny, nz = normal_approx
    nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen

    matches: List[Dict[str, Any]] = []
    for b in solid_bodies(bd):
        for f in b.get("faces", []):
            surf = f.get("surface") or {}
            if surf.get("type") != "PLANE":
                continue
            n = surf.get("normal") or {}
            ori = surf.get("origin") or {}
            sign = 1.0 if f.get("orientation", True) else -1.0
            fnx, fny, fnz = sign * n.get("x", 0.0), sign * n.get("y", 0.0), sign * n.get("z", 0.0)
            if fnx * nx + fny * ny + fnz * nz < dot_min:
                continue
            origin_mm = (ori.get("x", 0.0) * 1000.0, ori.get("y", 0.0) * 1000.0, ori.get("z", 0.0) * 1000.0)
            box_mm = face_box_mm(f)
            center_mm = (
                0.5 * (box_mm[0] + box_mm[1]),
                0.5 * (box_mm[2] + box_mm[3]),
                0.5 * (box_mm[4] + box_mm[5]),
            )
            area_mm2 = (f.get("area") or 0.0) * 1e6
            if pred(origin_mm, box_mm, center_mm, area_mm2, b):
                matches.append(
                    {
                        "body_id": b["id"],
                        "body_name": body_name(b),
                        "face_id": f["id"],
                        "origin_mm": origin_mm,
                        "box_mm": box_mm,
                        "center_mm": center_mm,
                        "area_mm2": area_mm2,
                        "normal": (fnx, fny, fnz),
                    }
                )
    if not matches:
        raise RuntimeError(f"Could not find planar face for {label!r} (normal={normal_approx})")
    matches.sort(key=lambda m: m["area_mm2"], reverse=True)
    return matches[0]


def build_mate_group_payload(name: str, instance_ids: List[str]) -> Dict[str, Any]:
    return {
        "feature": {
            "btType": "BTMMateGroup-65",
            "featureType": "mateGroup",
            "name": name,
            "suppressed": False,
            "parameters": [
                {
                    "btType": "BTMParameterQueryWithOccurrenceList-67",
                    "parameterId": "occurrencesQuery",
                    "queries": [
                        {"btType": "BTMIndividualOccurrenceQuery-626", "path": [iid]}
                        for iid in instance_ids
                    ],
                }
            ],
        }
    }


def _dot(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _sub(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _norm(a: Tuple[float, float, float]) -> float:
    return math.sqrt(_dot(a, a))


def get_mc_world_cs(
    asm_def: Dict[str, Any],
    mc_feature_id: str,
    occ_transforms: Dict[str, List[float]],
) -> Dict[str, Tuple[float, float, float]]:
    """Extract a mate connector's world-space origin (mm) and orthonormal (x, y, z) axes."""
    feats = asm_def.get("rootAssembly", {}).get("features") or []
    for f in feats:
        fid = f.get("id") or f.get("featureId")
        if fid == mc_feature_id:
            fd = f.get("featureData") or {}
            cs = fd.get("mateConnectorCS") or {}
            occ_path = fd.get("occurrence") or []
            inst_id = occ_path[0] if occ_path else None
            T = occ_transforms.get(inst_id, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])

            # mateConnectorCS in Onshape assembly definition is in the owning instance's local coordinates!
            ox, oy, oz = cs["origin"]
            wx = (T[0] * ox + T[1] * oy + T[2] * oz + T[3]) * 1000.0
            wy = (T[4] * ox + T[5] * oy + T[6] * oz + T[7]) * 1000.0
            wz = (T[8] * ox + T[9] * oy + T[10] * oz + T[11]) * 1000.0

            def xform_vec(v: List[float]) -> Tuple[float, float, float]:
                vx = T[0] * v[0] + T[1] * v[1] + T[2] * v[2]
                vy = T[4] * v[0] + T[5] * v[1] + T[6] * v[2]
                vz = T[8] * v[0] + T[9] * v[1] + T[10] * v[2]
                ln = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
                return (vx / ln, vy / ln, vz / ln)

            return {
                "origin_mm": (wx, wy, wz),
                "x": xform_vec(cs["xAxis"]),
                "y": xform_vec(cs["yAxis"]),
                "z": xform_vec(cs["zAxis"]),
            }
    raise RuntimeError(f"Mate connector {mc_feature_id!r} not found in assembly definition")


async def align_mc_to_target(
    client: OnshapeClient,
    am: AssemblyManager,
    asm_id: str,
    *,
    name: str,
    face_id: str,
    occ_path: List[str],
    flip_primary: bool,
    mc_id: str,
    current_cs: Dict[str, Tuple[float, float, float]],
    target_origin_mm: Tuple[float, float, float],
    target_x: Tuple[float, float, float],
) -> str:
    """Update a mate connector in-place so its world origin & xAxis match target exactly."""
    d_w = _sub(target_origin_mm, current_cs["origin_mm"])
    tx = _dot(d_w, current_cs["x"])
    ty = _dot(d_w, current_cs["y"])
    tz = _dot(d_w, current_cs["z"])

    cos_t = max(-1.0, min(1.0, _dot(current_cs["x"], target_x)))
    sin_t = _dot(current_cs["z"], _cross(current_cs["x"], target_x))
    rot_deg = math.degrees(math.atan2(sin_t, cos_t))

    if abs(tx) < 0.01 and abs(ty) < 0.01 and abs(tz) < 0.01 and abs(rot_deg) < 0.05:
        return mc_id

    builder = MateConnectorBuilder(name, face_id=face_id, occurrence_path=occ_path)
    if flip_primary:
        builder.set_flip_primary(True)
    builder.set_translation(tx, ty, tz)
    if abs(rot_deg) >= 0.05:
        builder.set_rotation("ABOUT_Z", rot_deg)

    res = await apply_assembly_feature_and_check(
        client,
        H.DOC_ID,
        H.WS_ID,
        asm_id,
        builder.build(),
        operation="update",
        feature_id=quote(mc_id, safe=""),
    )
    if not res.ok:
        raise RuntimeError(f"Updating MC {name!r} failed: {res.status} {res.error_message}")
    return res.feature_id


async def main(mates_only: bool = False) -> None:
    tabs = H.load_v2_tabs()
    asm_id = tabs["asm_v2"]
    ps_frame = tabs["ps_frame"]
    ps_stage = tabs["ps_stage"]
    ps_knobs = tabs["ps_knobs"]

    creds = OnshapeCredentials(
        access_key=os.environ["ONSHAPE_ACCESS_KEY"],
        secret_key=os.environ["ONSHAPE_SECRET_KEY"],
    )
    async with OnshapeClient(creds) as client:
        am = AssemblyManager(client)

        # 1. Clean Microscope Assembly v2 (use get_features() so ALL mates & MCs, including errored ones, are cleaned!)
        asm_feats_doc = await am.get_features(H.DOC_ID, H.WS_ID, asm_id)
        for feat in reversed(asm_feats_doc.get("features") or []):
            fid = feat.get("featureId") or feat.get("id")
            ftype = feat.get("featureType") or ""
            if fid and (not mates_only or ftype != "mateGroup"):
                await am.delete_feature(H.DOC_ID, H.WS_ID, asm_id, fid)
        if not mates_only:
            asm_def = await am.get_assembly_definition(H.DOC_ID, H.WS_ID, asm_id)
            root = asm_def.get("rootAssembly", {})
            for inst in root.get("instances") or []:
                iid = inst.get("id")
                if iid:
                    await am.delete_instance(H.DOC_ID, H.WS_ID, asm_id, iid)

        # 2. Fetch bodydetails ONCE per Part Studio (3 lean GET calls)
        bd_frame = await H.get_bodydetails_raw(client, ps_frame)
        bd_stage = await H.get_bodydetails_raw(client, ps_stage)
        bd_knobs = await H.get_bodydetails_raw(client, ps_knobs)

        sub_specs = [
            ("Frame", ps_frame, bd_frame, POS_FRAME_MM),
            ("Stage", ps_stage, bd_stage, POS_STAGE_MM),
            ("Knobs", ps_knobs, bd_knobs, POS_KNOBS_MM),
        ]

        local_bboxes: Dict[Tuple[str, str], Tuple[float, float, float, float, float, float]] = {}
        body_names: Dict[Tuple[str, str], str] = {}

        # 3. Record bboxes/names and insert ALL styled solid parts explicitly by part_id (unless mates_only)
        for label, elem_id, bd, _pos in sub_specs:
            bodies = solid_bodies(bd)
            if not mates_only:
                print(f"\n[{label}] Inserting {len(bodies)} solid part(s) from {elem_id}:")
            for b in bodies:
                pid = b["id"]
                bname = body_name(b)
                local_bboxes[(elem_id, pid)] = body_aabb_mm(b)
                body_names[(elem_id, pid)] = bname
                if not mates_only:
                    print(f"  + {pid:6s} | {bname}")
                    await am.add_instance(H.DOC_ID, H.WS_ID, asm_id, elem_id, part_id=pid)

        # 4. Read assembly definition once to collect instance IDs
        asm_def2 = await am.get_assembly_definition(H.DOC_ID, H.WS_ID, asm_id)
        instances = asm_def2.get("rootAssembly", {}).get("instances", [])
        by_key: Dict[Tuple[str, str], str] = {}
        group_iids: Dict[str, List[str]] = {"Frame": [], "Stage": [], "Knobs": []}
        elem_to_label = {ps_frame: "Frame", ps_stage: "Stage", ps_knobs: "Knobs"}
        inst_meta: Dict[str, Dict[str, Any]] = {}

        for inst in instances:
            elem_id = inst["elementId"]
            pid = inst["partId"]
            iid = inst["id"]
            lbl = elem_to_label[elem_id]
            by_key[(elem_id, pid)] = iid
            group_iids[lbl].append(iid)
            inst_meta[iid] = {
                "label": lbl,
                "elem_id": elem_id,
                "part_id": pid,
                "name": body_names.get((elem_id, pid), inst.get("name", pid)),
            }

        # 5. Batch-position each sub-assembly in 1 API call per sub-assembly
        for label, _elem_id, _bd, (tx, ty, tz) in sub_specs:
            iids = group_iids[label]
            if not iids:
                raise RuntimeError(f"No instances found for {label}")
            mat = build_absolute_translation_matrix(tx, ty, tz)
            await am.transform_occurrences(
                H.DOC_ID,
                H.WS_ID,
                asm_id,
                [{"path": [iid], "transform": mat} for iid in iids],
                is_relative=False,
            )
            print(f"[POS]   {label:6s} ({len(iids):2d} parts) -> ({tx:.2f}, {ty:.2f}, {tz:.2f}) mm")

        # 6. Rigidly group multi-part sub-assemblies via BTMMateGroup-65 (skip if already kept via mates_only)
        if not mates_only:
            for label in ("Frame", "Stage", "Knobs"):
                iids = group_iids[label]
                if len(iids) > 1:
                    rg = await apply_assembly_feature_and_check(
                        client,
                        H.DOC_ID,
                        H.WS_ID,
                        asm_id,
                        build_mate_group_payload(f"{label} Rigid Group", iids),
                    )
                    print(f"[GROUP] {label:6s} ({len(iids):2d} parts): {rg.status} id={rg.feature_id} {rg.error_message or ''}")
                    if not rg.ok:
                        raise RuntimeError(f"Group {label} failed: {rg.status} {rg.error_message}")

        # 7. Select exact mate faces from cached bodydetails (0 extra API calls!)
        # 7a. Focus Shaft Revolute faces:
        #     Knobs inner -X face at X=+29.5, centered near (Y=0, Z=0)
        knobs_face = find_best_planar_face(
            bd_knobs,
            normal_approx=(-1.0, 0.0, 0.0),
            pred=lambda o, box, c, area, b: abs(c[0] - 29.5) < 1.2 and math.hypot(c[1], c[2]) < 5.0,
            label="Knobs X=+29.5 inner face",
        )
        #     Frame lower neck housing +X side face at X=+29.5 covering Y=90.5, Z=98.0
        frame_neck_face = find_best_planar_face(
            bd_frame,
            normal_approx=(1.0, 0.0, 0.0),
            pred=lambda o, box, c, area, b: (
                abs(c[0] - 29.5) < 1.2
                and box[2] <= 93.0
                and box[3] >= 88.0
                and box[4] <= 101.0
                and box[5] >= 95.0
            ),
            label="Frame lower neck +X face",
        )

        # 7b. Stage Z-Focus Slider faces:
        #     Stage Abbe condenser -Z bottom face at Z_local=-45.0, centered at (X=0, Y=0)
        stage_cond_face = find_best_planar_face(
            bd_stage,
            normal_approx=(0.0, 0.0, -1.0),
            pred=lambda o, box, c, area, b: abs(c[2] - (-45.0)) < 1.5 and math.hypot(c[0], c[1]) < 5.0,
            label="Stage Abbe condenser bottom face (Z_local=-45)",
        )
        #     Frame illuminator bellows +Z top face at Z=97.5 (fallback 95.5..99.0), centered at (X=0, Y=0)
        try:
            frame_bellows_face = find_best_planar_face(
                bd_frame,
                normal_approx=(0.0, 0.0, 1.0),
                pred=lambda o, box, c, area, b: abs(c[2] - 97.5) < 0.8 and math.hypot(c[0], c[1]) < 5.0,
                label="Frame bellows top face (Z=97.5)",
            )
        except RuntimeError:
            frame_bellows_face = find_best_planar_face(
                bd_frame,
                normal_approx=(0.0, 0.0, 1.0),
                pred=lambda o, box, c, area, b: 95.0 <= c[2] <= 99.5 and math.hypot(c[0], c[1]) < 5.0,
                label="Frame bellows/lens top face (Z~97)",
            )

        print("\nSelected mate faces:")
        print(f"  Knobs inner face  : body={knobs_face['body_id']} ({knobs_face['body_name']}) face={knobs_face['face_id']} center={knobs_face['center_mm']}")
        print(f"  Frame neck +X face: body={frame_neck_face['body_id']} ({frame_neck_face['body_name']}) face={frame_neck_face['face_id']} center={frame_neck_face['center_mm']}")
        print(f"  Stage cond -Z face: body={stage_cond_face['body_id']} ({stage_cond_face['body_name']}) face={stage_cond_face['face_id']} center={stage_cond_face['center_mm']}")
        print(f"  Frame bellows +Z  : body={frame_bellows_face['body_id']} ({frame_bellows_face['body_name']}) face={frame_bellows_face['face_id']} center={frame_bellows_face['center_mm']}")

        knobs_mate_iid = by_key[(ps_knobs, knobs_face["body_id"])]
        frame_neck_iid = by_key[(ps_frame, frame_neck_face["body_id"])]
        stage_mate_iid = by_key[(ps_stage, stage_cond_face["body_id"])]
        frame_bellows_iid = by_key[(ps_frame, frame_bellows_face["body_id"])]

        # 8. Create the 4 Mate Connectors
        mc_k1 = await apply_assembly_feature_and_check(
            client, H.DOC_ID, H.WS_ID, asm_id,
            MateConnectorBuilder("Knob Shaft MC", face_id=knobs_face["face_id"], occurrence_path=[knobs_mate_iid])
            .set_flip_primary(True)
            .build(),
        )
        mc_k2 = await apply_assembly_feature_and_check(
            client, H.DOC_ID, H.WS_ID, asm_id,
            MateConnectorBuilder("Neck Bore MC", face_id=frame_neck_face["face_id"], occurrence_path=[frame_neck_iid])
            .build(),
        )
        mc_s1 = await apply_assembly_feature_and_check(
            client, H.DOC_ID, H.WS_ID, asm_id,
            MateConnectorBuilder("Stage Optical Axis MC", face_id=stage_cond_face["face_id"], occurrence_path=[stage_mate_iid])
            .set_flip_primary(True)
            .build(),
        )
        mc_s2 = await apply_assembly_feature_and_check(
            client, H.DOC_ID, H.WS_ID, asm_id,
            MateConnectorBuilder("Frame Optical Axis MC", face_id=frame_bellows_face["face_id"], occurrence_path=[frame_bellows_iid])
            .build(),
        )
        for r in (mc_k1, mc_k2, mc_s1, mc_s2):
            if not r.ok:
                raise RuntimeError(f"MC {r.feature_name!r} failed: {r.status} {r.error_message}")

        # 9. Inspect evaluated mateConnectorCS in ONE call and align both Frame MCs exactly to Knobs/Stage MCs
        asm_mc = await am.get_assembly_definition(
            H.DOC_ID, H.WS_ID, asm_id,
            params={"includeMateFeatures": "true", "includeMateConnectors": "true"},
        )
        occ_t = extract_occurrence_transforms(asm_mc)
        cs_k1 = get_mc_world_cs(asm_mc, mc_k1.feature_id, occ_t)
        cs_k2 = get_mc_world_cs(asm_mc, mc_k2.feature_id, occ_t)
        cs_s1 = get_mc_world_cs(asm_mc, mc_s1.feature_id, occ_t)
        cs_s2 = get_mc_world_cs(asm_mc, mc_s2.feature_id, occ_t)

        print("\nInitial MC world origins (mm):")
        print(f"  Knob Shaft MC         : {tuple(round(v, 3) for v in cs_k1['origin_mm'])} z={tuple(round(v, 2) for v in cs_k1['z'])}")
        print(f"  Neck Bore MC          : {tuple(round(v, 3) for v in cs_k2['origin_mm'])} z={tuple(round(v, 2) for v in cs_k2['z'])}")
        print(f"  Stage Optical Axis MC : {tuple(round(v, 3) for v in cs_s1['origin_mm'])} z={tuple(round(v, 2) for v in cs_s1['z'])}")
        print(f"  Frame Optical Axis MC : {tuple(round(v, 3) for v in cs_s2['origin_mm'])} z={tuple(round(v, 2) for v in cs_s2['z'])}")

        # Ensure Knob Shaft MC is centered on the true focus axis (Y=90.5, Z=98.0) if face centroid is off
        k_target = (cs_k1["origin_mm"][0], FOCUS_SHAFT_WORLD_MM[1], FOCUS_SHAFT_WORLD_MM[2])
        if _norm(_sub(cs_k1["origin_mm"], k_target)) > 0.05:
            await align_mc_to_target(
                client, am, asm_id,
                name="Knob Shaft MC",
                face_id=knobs_face["face_id"],
                occ_path=[knobs_mate_iid],
                flip_primary=True,
                mc_id=mc_k1.feature_id,
                current_cs=cs_k1,
                target_origin_mm=k_target,
                target_x=cs_k1["x"],
            )
            cs_k1["origin_mm"] = k_target

        # Align Neck Bore MC to match Knob Shaft MC exact world origin and axes!
        await align_mc_to_target(
            client, am, asm_id,
            name="Neck Bore MC",
            face_id=frame_neck_face["face_id"],
            occ_path=[frame_neck_iid],
            flip_primary=False,
            mc_id=mc_k2.feature_id,
            current_cs=cs_k2,
            target_origin_mm=cs_k1["origin_mm"],
            target_x=cs_k1["x"],
        )

        # Ensure Stage Optical Axis MC is on optical axis (X=0, Y=0)
        s_target = (0.0, 0.0, cs_s1["origin_mm"][2])
        if _norm(_sub(cs_s1["origin_mm"], s_target)) > 0.05:
            await align_mc_to_target(
                client, am, asm_id,
                name="Stage Optical Axis MC",
                face_id=stage_cond_face["face_id"],
                occ_path=[stage_mate_iid],
                flip_primary=True,
                mc_id=mc_s1.feature_id,
                current_cs=cs_s1,
                target_origin_mm=s_target,
                target_x=cs_s1["x"],
            )
            cs_s1["origin_mm"] = s_target

        # Align Frame Optical Axis MC to Stage Optical Axis MC (+7.5 mm nominal Z above bellows!)
        z_gap_mm = cs_s1["origin_mm"][2] - cs_s2["origin_mm"][2]
        print(f"  Computed optical Z offset (Condenser bot - Bellows top): {z_gap_mm:+.3f} mm")
        await align_mc_to_target(
            client, am, asm_id,
            name="Frame Optical Axis MC",
            face_id=frame_bellows_face["face_id"],
            occ_path=[frame_bellows_iid],
            flip_primary=False,
            mc_id=mc_s2.feature_id,
            current_cs=cs_s2,
            target_origin_mm=cs_s1["origin_mm"],
            target_x=cs_s1["x"],
        )

        # Verify aligned MCs before creating mates (auto-compensate if Onshape rotates before translating)
        asm_mc2 = await am.get_assembly_definition(
            H.DOC_ID, H.WS_ID, asm_id,
            params={"includeMateFeatures": "true", "includeMateConnectors": "true"},
        )
        occ_t2 = extract_occurrence_transforms(asm_mc2)
        for label, fid_a, fid_b, name_b, face_b, iid_b, flip_b in [
            ("Focus Revolute", mc_k1.feature_id, mc_k2.feature_id, "Neck Bore MC", frame_neck_face["face_id"], frame_neck_iid, False),
            ("Stage Slider", mc_s1.feature_id, mc_s2.feature_id, "Frame Optical Axis MC", frame_bellows_face["face_id"], frame_bellows_iid, False),
        ]:
            ca = get_mc_world_cs(asm_mc2, fid_a, occ_t2)
            cb = get_mc_world_cs(asm_mc2, fid_b, occ_t2)
            err = _norm(_sub(ca["origin_mm"], cb["origin_mm"]))
            xdot = _dot(ca["x"], cb["x"])
            zdot = _dot(ca["z"], cb["z"])
            print(f"  [ALIGN CHECK] {label:15s}: origin_err={err:.4f} mm, dot(x)={xdot:.5f}, dot(z)={zdot:.5f}")
            if err > 0.05:
                # Re-project residual in current rotated basis and adjust
                d_w = _sub(ca["origin_mm"], cb["origin_mm"])
                # Recompute total translation from original unaligned CS? Simply add delta in rotated frame
                cos_t = max(-1.0, min(1.0, _dot(cs_k2["x"] if label == "Focus Revolute" else cs_s2["x"], ca["x"])))
                base_cs = cs_k2 if label == "Focus Revolute" else cs_s2
                sin_t = _dot(base_cs["z"], _cross(base_cs["x"], ca["x"]))
                rot_deg = math.degrees(math.atan2(sin_t, cos_t))
                # Translate in rotated basis directly
                d_tot = _sub(ca["origin_mm"], base_cs["origin_mm"])
                tx2 = _dot(d_tot, ca["x"])
                ty2 = _dot(d_tot, ca["y"])
                tz2 = _dot(d_tot, ca["z"])
                b_fix = MateConnectorBuilder(name_b, face_id=face_b, occurrence_path=[iid_b])
                if flip_b:
                    b_fix.set_flip_primary(True)
                b_fix.set_translation(tx2, ty2, tz2)
                if abs(rot_deg) >= 0.05:
                    b_fix.set_rotation("ABOUT_Z", rot_deg)
                await apply_assembly_feature_and_check(
                    client, H.DOC_ID, H.WS_ID, asm_id, b_fix.build(), operation="update", feature_id=quote(fid_b, safe="")
                )

        # 10. Create the two kinematic mates
        m_rev = MateBuilder("Focus Shaft Revolute", mate_type=MateType.REVOLUTE)
        m_rev.set_first_connector(mc_k1.feature_id).set_second_connector(mc_k2.feature_id)
        r_rev = await apply_assembly_feature_and_check(client, H.DOC_ID, H.WS_ID, asm_id, m_rev.build())
        print(f"\n[MATE] Focus Shaft Revolute: {r_rev.status} id={r_rev.feature_id} {r_rev.error_message or ''}")
        if not r_rev.ok:
            raise RuntimeError(f"Focus Shaft Revolute failed: {r_rev.status} {r_rev.error_message}")

        m_sld = MateBuilder("Stage Z-Focus Slider", mate_type=MateType.SLIDER)
        m_sld.set_first_connector(mc_s1.feature_id).set_second_connector(mc_s2.feature_id)
        m_sld.set_limits(f"{STAGE_SLIDER_MIN_MM} mm", f"{STAGE_SLIDER_MAX_MM} mm")
        r_sld = await apply_assembly_feature_and_check(client, H.DOC_ID, H.WS_ID, asm_id, m_sld.build())
        print(f"[MATE] Stage Z-Focus Slider: {r_sld.status} id={r_sld.feature_id} {r_sld.error_message or ''}")
        if not r_sld.ok:
            raise RuntimeError(f"Stage Z-Focus Slider failed: {r_sld.status} {r_sld.error_message}")

        # 11. Final world-position & clearance verification
        asm_final = await am.get_assembly_definition(H.DOC_ID, H.WS_ID, asm_id)
        final_t = extract_occurrence_transforms(asm_final)

        expected_pos = {"Frame": POS_FRAME_MM, "Stage": POS_STAGE_MM, "Knobs": POS_KNOBS_MM}
        max_pos_err = 0.0
        max_rot_err = 0.0
        sub_world_bounds: Dict[str, List[float]] = {}

        print("\n=== Final Assembly World Positions & Bounds (mm) ===")
        for iid, meta in inst_meta.items():
            T = final_t[iid]
            tx, ty, tz = T[3] * 1000.0, T[7] * 1000.0, T[11] * 1000.0
            ex, ey, ez = expected_pos[meta["label"]]
            pos_err = math.sqrt((tx - ex) ** 2 + (ty - ey) ** 2 + (tz - ez) ** 2)
            # Deviation of 3x3 rotation block from identity
            rot_err = max(
                abs(T[0] - 1.0), abs(T[1]), abs(T[2]),
                abs(T[4]), abs(T[5] - 1.0), abs(T[6]),
                abs(T[8]), abs(T[9]), abs(T[10] - 1.0),
            )
            max_pos_err = max(max_pos_err, pos_err)
            max_rot_err = max(max_rot_err, rot_err)

            x0, x1, y0, y1, z0, z1 = local_bboxes[(meta["elem_id"], meta["part_id"])]
            wx0, wx1 = x0 + tx, x1 + tx
            wy0, wy1 = y0 + ty, y1 + ty
            wz0, wz1 = z0 + tz, z1 + tz
            lbl = meta["label"]
            if lbl not in sub_world_bounds:
                sub_world_bounds[lbl] = [wx0, wx1, wy0, wy1, wz0, wz1]
            else:
                b = sub_world_bounds[lbl]
                sub_world_bounds[lbl] = [
                    min(b[0], wx0), max(b[1], wx1),
                    min(b[2], wy0), max(b[3], wy1),
                    min(b[4], wz0), max(b[5], wz1),
                ]
            flag = "OK" if (pos_err < 0.1 and rot_err < 1e-3) else "SHIFTED!"
            print(
                f"  [{lbl:5s}] {meta['name'][:30]:30s} | pos=({tx:6.2f},{ty:6.2f},{tz:6.2f}) err={pos_err:.3f} "
                f"| X=[{wx0:6.1f},{wx1:6.1f}] Y=[{wy0:6.1f},{wy1:6.1f}] Z=[{wz0:6.1f},{wz1:6.1f}] [{flag}]"
            )

        print("\n=== Sub-Assembly World Envelopes (mm) ===")
        for lbl, b in sub_world_bounds.items():
            print(
                f"  {lbl:6s}: X=[{b[0]:6.2f}, {b[1]:6.2f}] (W={b[1]-b[0]:6.2f}) "
                f"Y=[{b[2]:6.2f}, {b[3]:6.2f}] (D={b[3]-b[2]:6.2f}) "
                f"Z=[{b[4]:6.2f}, {b[5]:6.2f}] (H={b[5]-b[4]:6.2f})"
            )

        print(f"\nMax position drift: {max_pos_err:.4f} mm | Max rotation drift: {max_rot_err:.6f}")
        if max_pos_err > 0.25 or max_rot_err > 0.01:
            raise RuntimeError(
                f"UNINTENDED SHIFT DETECTED! max_pos_err={max_pos_err:.3f} mm, max_rot_err={max_rot_err:.5f}"
            )
        print("SUCCESS: Microscope Assembly v2 built with ZERO unintended shifts!")


if __name__ == "__main__":
    asyncio.run(main(mates_only="--mates-only" in sys.argv))
