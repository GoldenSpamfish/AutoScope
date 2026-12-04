"""Thorough Sketch Constraint, Parametric Variable, Feature Status & Assembly Zero-Drift Auditor for Microscope v2."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv(r"c:\Code\Microscope\tools\onshape-mcp\.env")

from loguru import logger

logger.remove()

from onshape_mcp.analysis.positioning import extract_occurrence_transforms
from onshape_mcp.api.assemblies import AssemblyManager
from onshape_mcp.api.client import OnshapeClient, OnshapeCredentials
from onshape_mcp.api.sketch_inspect import inspect_sketch
from onshape_mcp.api.sketch_render import render_sketch_png

import scripts.cad_helpers as H
from scripts.build_assembly_v2 import (
    POS_FRAME_MM,
    POS_KNOBS_MM,
    POS_STAGE_MM,
    body_aabb_mm,
    body_name,
    solid_bodies,
)
from scripts.render_verify import make_view_matrix, render_element_view

DIM_TYPES = {"DISTANCE", "HORIZONTAL_DISTANCE", "VERTICAL_DISTANCE", "LENGTH", "DIAMETER", "RADIUS", "ANGLE"}
GEOM_TYPES = {
    "HORIZONTAL",
    "VERTICAL",
    "PARALLEL",
    "PERPENDICULAR",
    "TANGENT",
    "CONCENTRIC",
    "EQUAL",
    "MIDPOINT",
    "MIRROR",
    "NORMAL",
    "OFFSET",
    "PIERCE",
    "QUADRANT",
    "SILHOUETTE",
    "SYMMETRIC",
    "PROJECTED",
    "INTERSECTED",
}
VAR_RE = re.compile(r"#([A-Za-z_][A-Za-z0-9_]*)")


def extract_var_refs(obj: Any) -> List[str]:
    refs: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "expression" and isinstance(v, str):
                refs.extend(VAR_RE.findall(v))
            else:
                refs.extend(extract_var_refs(v))
    elif isinstance(obj, list):
        for item in obj:
            refs.extend(extract_var_refs(item))
    return refs


def _has_external_ref(constraint: Dict[str, Any]) -> bool:
    for p in constraint.get("parameters") or []:
        if p.get("parameterId") in ("externalFirst", "externalSecond"):
            for q in p.get("queries") or []:
                if q.get("deterministicIds") or q.get("queryString"):
                    return True
    return False


def audit_part_studio(
    label: str,
    elem_id: str,
    features_doc: Dict[str, Any],
    bd: Dict[str, Any],
    expected_bodies: int,
    expected_mate_faces: List[Tuple[str, str]],
) -> Dict[str, Any]:
    features = features_doc.get("features") or []
    states = features_doc.get("featureStates") or {}

    status_counts: Counter[str] = Counter()
    bad_features: List[Dict[str, Any]] = []
    sketches_report: List[Dict[str, Any]] = []
    flagged_sketches: List[Dict[str, Any]] = []

    total_constraints = 0
    total_dim_constraints = 0
    total_geom_constraints = 0
    total_fix_constraints = 0
    total_coincident_internal = 0
    total_external_anchors = 0
    sketch_var_refs: Counter[str] = Counter()
    all_var_refs: Counter[str] = Counter()
    constraint_type_counts: Counter[str] = Counter()

    for feat in features:
        fid = feat.get("featureId") or ""
        fname = feat.get("name") or ""
        btt = feat.get("btType") or ""
        ftype = feat.get("featureType") or btt
        st_blob = states.get(fid) or {}
        st = st_blob.get("featureStatus", "UNKNOWN")
        status_counts[st] += 1

        if st not in ("OK", "INFO"):
            bad_features.append(
                {"featureId": fid, "name": fname, "type": ftype, "status": st, "state": st_blob}
            )

        f_vars = extract_var_refs(feat)
        for v in f_vars:
            all_var_refs[v] += 1

        if btt != "BTMSketch-151":
            continue

        entities = feat.get("entities") or []
        constraints = feat.get("constraints") or []
        c_types: Counter[str] = Counter()
        n_dim = 0
        n_geom = 0
        n_fix = 0
        n_ext_anchor = 0
        n_coinc_int = 0
        s_vars: List[str] = []

        for c in constraints:
            ct = c.get("constraintType", "UNKNOWN")
            c_types[ct] += 1
            constraint_type_counts[ct] += 1
            is_ext = _has_external_ref(c)
            if is_ext:
                n_ext_anchor += 1
            if ct in DIM_TYPES:
                n_dim += 1
            elif ct in GEOM_TYPES:
                n_geom += 1
            elif ct == "FIX":
                n_fix += 1
            elif ct == "COINCIDENT" and not is_ext:
                n_coinc_int += 1
            cv = extract_var_refs(c)
            s_vars.extend(cv)
            for v in cv:
                sketch_var_refs[v] += 1

        total_constraints += len(constraints)
        total_dim_constraints += n_dim
        total_geom_constraints += n_geom
        total_fix_constraints += n_fix
        total_coincident_internal += n_coinc_int
        total_external_anchors += n_ext_anchor

        issues: List[str] = []
        if st not in ("OK", "INFO"):
            issues.append(f"status={st}")
        if len(constraints) == 0:
            issues.append("zero_constraints")
        elif n_dim == 0 and n_geom == 0 and n_fix == 0 and n_ext_anchor == 0:
            issues.append("only_internal_coincident")
        if n_fix == 0 and n_ext_anchor == 0:
            issues.append("no_origin_or_fix_anchor")
        if n_dim == 0:
            issues.append("no_dimensional_constraints")

        s_entry = {
            "featureId": fid,
            "name": fname,
            "status": st,
            "entities": len(entities),
            "constraints": len(constraints),
            "dim": n_dim,
            "geom": n_geom,
            "fix": n_fix,
            "ext_anchor": n_ext_anchor,
            "coinc_int": n_coinc_int,
            "var_refs": sorted(set(s_vars)),
            "types": dict(c_types),
            "issues": issues,
        }
        sketches_report.append(s_entry)
        if issues:
            flagged_sketches.append(s_entry)

    # Check bodies, bbox, and mate faces
    bodies = solid_bodies(bd)
    body_map = {b["id"]: b for b in bodies}
    all_boxes = [body_aabb_mm(b) for b in bodies]
    if all_boxes:
        overall_bbox = (
            min(b[0] for b in all_boxes),
            max(b[1] for b in all_boxes),
            min(b[2] for b in all_boxes),
            max(b[3] for b in all_boxes),
            min(b[4] for b in all_boxes),
            max(b[5] for b in all_boxes),
        )
    else:
        overall_bbox = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    mate_face_checks: List[Dict[str, Any]] = []
    for req_body_id, req_face_id in expected_mate_faces:
        found = False
        b = body_map.get(req_body_id)
        if b:
            for f in b.get("faces", []):
                if f.get("id") == req_face_id:
                    found = True
                    break
        mate_face_checks.append(
            {"body_id": req_body_id, "face_id": req_face_id, "present": found}
        )

    return {
        "label": label,
        "element_id": elem_id,
        "feature_count": len(features),
        "status_counts": dict(status_counts),
        "bad_features": bad_features,
        "sketch_count": len(sketches_report),
        "total_constraints": total_constraints,
        "total_dim_constraints": total_dim_constraints,
        "total_geom_constraints": total_geom_constraints,
        "total_fix_constraints": total_fix_constraints,
        "total_coincident_internal": total_coincident_internal,
        "total_external_anchors": total_external_anchors,
        "constraint_type_counts": dict(constraint_type_counts),
        "sketch_var_refs": dict(sketch_var_refs),
        "all_var_refs": dict(all_var_refs),
        "flagged_sketches": flagged_sketches,
        "sketches": sketches_report,
        "body_count": len(bodies),
        "expected_bodies": expected_bodies,
        "body_ids": [b["id"] for b in bodies],
        "overall_bbox_mm": [round(x, 3) for x in overall_bbox],
        "mate_face_checks": mate_face_checks,
    }


async def run_audit(
    *,
    do_render: bool = False,
    save_json: Optional[Path] = None,
    render_dir: Path = Path(r"c:\Code\Microscope\scans\analysis\verify\sketches"),
) -> Dict[str, Any]:
    tabs = H.load_v2_tabs()
    ps_knobs = tabs["ps_knobs"]
    ps_stage = tabs["ps_stage"]
    ps_frame = tabs["ps_frame"]
    asm_id = tabs["asm_v2"]

    creds = OnshapeCredentials(
        access_key=os.environ["ONSHAPE_ACCESS_KEY"],
        secret_key=os.environ["ONSHAPE_SECRET_KEY"],
    )
    async with OnshapeClient(creds) as client:
        am = AssemblyManager(client)

        # 1. Fetch Variable Studio definitions
        vs_vars: Dict[str, Any] = {}
        try:
            vs_resp = await client.get(
                f"/api/v9/variables/d/{H.DOC_ID}/w/{H.WS_ID}/e/{H.VS_ID}/variables"
            )
            if isinstance(vs_resp, list):
                for tbl in vs_resp:
                    for v in tbl.get("variables") or []:
                        vs_vars[v["name"]] = v.get("expression") or v.get("value")
        except Exception as e:
            print(f"[WARN] Variable Studio GET failed: {e}")

        # 2. Fetch /features & /bodydetails ONCE per Part Studio (6 lean GET calls)
        studio_configs = [
            ("Focus Knobs v2", ps_knobs, 3, [("JHD", "JLC")]),
            ("Stage & Underside v2", ps_stage, 8, [("JpD", "RuBS")]),
            ("Frame & Neck v2", ps_frame, 42, [("JcD", "K3uB"), ("RgBD", "SgBWB")]),
        ]

        features_docs: Dict[str, Dict[str, Any]] = {}
        bodydetails_map: Dict[str, Dict[str, Any]] = {}
        studio_reports: List[Dict[str, Any]] = []

        for label, elem_id, exp_bodies, exp_faces in studio_configs:
            fdoc = await client.get(
                f"/api/v9/partstudios/d/{H.DOC_ID}/w/{H.WS_ID}/e/{elem_id}/features"
            )
            bd = await H.get_bodydetails_raw(client, elem_id)
            features_docs[label] = fdoc
            bodydetails_map[elem_id] = bd
            rep = audit_part_studio(label, elem_id, fdoc, bd, exp_bodies, exp_faces)
            studio_reports.append(rep)

        # 3. Check Variable Studio references
        all_referenced_vars: Counter[str] = Counter()
        for r in studio_reports:
            for k, v in r["all_var_refs"].items():
                all_referenced_vars[k] += v
        undefined_vars = sorted(k for k in all_referenced_vars if vs_vars and k not in vs_vars)

        # 4. Audit Assembly v2 (features + occurrence world transforms)
        asm_def = await am.get_assembly_definition(H.DOC_ID, H.WS_ID, asm_id)
        asm_feats_doc = await am.get_features(H.DOC_ID, H.WS_ID, asm_id)
        asm_states = asm_feats_doc.get("featureStates") or {}
        asm_bad_feats: List[Dict[str, Any]] = []
        asm_feat_summary: List[Dict[str, Any]] = []
        for f in asm_feats_doc.get("features") or []:
            fid = f.get("featureId") or ""
            st = (asm_states.get(fid) or {}).get("featureStatus", "UNKNOWN")
            entry = {
                "featureId": fid,
                "name": f.get("name") or "",
                "type": f.get("featureType") or f.get("btType") or "",
                "status": st,
            }
            asm_feat_summary.append(entry)
            if st not in ("OK", "INFO"):
                asm_bad_feats.append(entry)

        occ_t = extract_occurrence_transforms(asm_def)
        instances = asm_def.get("rootAssembly", {}).get("instances") or []
        elem_expected_pos = {
            ps_frame: ("Frame", POS_FRAME_MM),
            ps_stage: ("Stage", POS_STAGE_MM),
            ps_knobs: ("Knobs", POS_KNOBS_MM),
        }
        max_pos_err = 0.0
        max_rot_err = 0.0
        shifted_instances: List[Dict[str, Any]] = []
        sub_world_bounds: Dict[str, List[float]] = {}

        local_bboxes: Dict[Tuple[str, str], Tuple[float, float, float, float, float, float]] = {}
        for elem_id, bd in bodydetails_map.items():
            for b in solid_bodies(bd):
                local_bboxes[(elem_id, b["id"])] = body_aabb_mm(b)

        for inst in instances:
            iid = inst["id"]
            elem_id = inst["elementId"]
            pid = inst["partId"]
            lbl, (ex, ey, ez) = elem_expected_pos[elem_id]
            T = occ_t.get(iid, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
            tx, ty, tz = T[3] * 1000.0, T[7] * 1000.0, T[11] * 1000.0
            pos_err = math.sqrt((tx - ex) ** 2 + (ty - ey) ** 2 + (tz - ez) ** 2)
            rot_err = max(
                abs(T[0] - 1.0), abs(T[1]), abs(T[2]),
                abs(T[4]), abs(T[5] - 1.0), abs(T[6]),
                abs(T[8]), abs(T[9]), abs(T[10] - 1.0),
            )
            max_pos_err = max(max_pos_err, pos_err)
            max_rot_err = max(max_rot_err, rot_err)
            if pos_err > 0.05 or rot_err > 1e-4:
                shifted_instances.append(
                    {"name": inst.get("name"), "partId": pid, "pos_err_mm": pos_err, "rot_err": rot_err}
                )
            if (elem_id, pid) in local_bboxes:
                x0, x1, y0, y1, z0, z1 = local_bboxes[(elem_id, pid)]
                wx0, wx1, wy0, wy1, wz0, wz1 = x0 + tx, x1 + tx, y0 + ty, y1 + ty, z0 + tz, z1 + tz
                if lbl not in sub_world_bounds:
                    sub_world_bounds[lbl] = [wx0, wx1, wy0, wy1, wz0, wz1]
                else:
                    b = sub_world_bounds[lbl]
                    sub_world_bounds[lbl] = [
                        min(b[0], wx0), max(b[1], wx1),
                        min(b[2], wy0), max(b[3], wy1),
                        min(b[4], wz0), max(b[5], wz1),
                    ]

        # 5. Optional: Render key sketch diagrams (0 API calls!) + 1 single colored iso check
        rendered_files: Dict[str, str] = {}
        if do_render:
            render_dir.mkdir(parents=True, exist_ok=True)
            targets = [
                ("Stage & Underside v2", ["Underside Cavity", "3-Bay"], "sketch_stage_underside.png"),
                ("Stage & Underside v2", ["Stage Plate Perimeter"], "sketch_stage_plate.png"),
                ("Frame & Neck v2", ["Narrow Spine", "C-Arm"], "sketch_spine_carm.png"),
                ("Frame & Neck v2", ["White Base Octagon"], "sketch_white_base.png"),
            ]
            for studio_lbl, keywords, out_name in targets:
                fdoc = features_docs[studio_lbl]
                matched = None
                for f in fdoc.get("features") or []:
                    if f.get("btType") != "BTMSketch-151":
                        continue
                    nm = f.get("name") or ""
                    if any(kw.lower() in nm.lower() for kw in keywords):
                        matched = f
                        break
                if matched:
                    info = inspect_sketch(fdoc, sketch_feature_id=matched["featureId"])
                    # Patch BTMSketchPoint-158 (origin anchor points) + H/V distance types so sketch_render draws ALL dims!
                    raw_ent_map = {e.get("entityId"): e for e in (matched.get("entities") or [])}
                    for ent in info["entities"]:
                        if ent.get("kind") == "other" and ent.get("btType") == "BTMSketchPoint-158":
                            re_raw = raw_ent_map.get(ent["id"]) or {}
                            ent["kind"] = "point"
                            ent["point_mm"] = (
                                float(re_raw.get("x", 0.0)) * 1000.0,
                                float(re_raw.get("y", 0.0)) * 1000.0,
                            )
                    for con in info["constraints"]:
                        if con.get("constraintType") == "HORIZONTAL_DISTANCE":
                            con["constraintType"] = "DISTANCE"
                            con["direction"] = "HORIZONTAL"
                        elif con.get("constraintType") == "VERTICAL_DISTANCE":
                            con["constraintType"] = "DISTANCE"
                            con["direction"] = "VERTICAL"
                    png_bytes = render_sketch_png(
                        info["entities"],
                        info["constraints"],
                        width=1300,
                        height=1000,
                        title=f"{studio_lbl} — {info['name']} [{info['status']}]",
                        show_labels=False,
                        show_constraints=True,
                    )
                    out_p = render_dir / out_name
                    out_p.write_bytes(png_bytes)
                    rendered_files[out_name] = str(out_p)
                    print(f"[SKETCH PNG] {studio_lbl} | {info['name']} -> {out_p}")

            if "--sketches-only" not in sys.argv:
                # 1 single colored Iso check of Microscope Assembly v2
                iso_img = await render_element_view(
                    client, "assembly", asm_id, make_view_matrix(48.0, 14.0), width=1200, height=1400
                )
                iso_p = render_dir / "v2_constrained_iso.png"
                iso_img.save(iso_p)
                rendered_files["v2_constrained_iso.png"] = str(iso_p)
                print(f"[ISO CHECK]  Microscope Assembly v2 -> {iso_p}")

    summary = {
        "variable_studio": {
            "defined_count": len(vs_vars),
            "defined_vars": vs_vars,
            "referenced_counts": dict(all_referenced_vars),
            "undefined_vars": undefined_vars,
        },
        "studios": studio_reports,
        "totals": {
            "features": sum(r["feature_count"] for r in studio_reports),
            "bad_features": sum(len(r["bad_features"]) for r in studio_reports),
            "sketches": sum(r["sketch_count"] for r in studio_reports),
            "constraints": sum(r["total_constraints"] for r in studio_reports),
            "dim_constraints": sum(r["total_dim_constraints"] for r in studio_reports),
            "geom_constraints": sum(r["total_geom_constraints"] for r in studio_reports),
            "fix_constraints": sum(r["total_fix_constraints"] for r in studio_reports),
            "ext_anchors": sum(r["total_external_anchors"] for r in studio_reports),
            "coinc_internal": sum(r["total_coincident_internal"] for r in studio_reports),
            "sketch_var_refs": sum(sum(r["sketch_var_refs"].values()) for r in studio_reports),
            "flagged_sketches": sum(len(r["flagged_sketches"]) for r in studio_reports),
            "bodies": sum(r["body_count"] for r in studio_reports),
        },
        "assembly": {
            "instance_count": len(instances),
            "feature_count": len(asm_feat_summary),
            "features": asm_feat_summary,
            "bad_features": asm_bad_feats,
            "max_pos_err_mm": round(max_pos_err, 6),
            "max_rot_err": round(max_rot_err, 8),
            "shifted_instances": shifted_instances,
            "sub_world_bounds_mm": {
                k: [round(v, 2) for v in b] for k, b in sub_world_bounds.items()
            },
        },
        "rendered_files": rendered_files,
    }

    # Print crisp audit table
    print("\n" + "=" * 92)
    print("MICROSCOPE v2 — SKETCH CONSTRAINT, PARAMETRIC & ASSEMBLY AUDIT")
    print("=" * 92)
    print(
        f"{'Part Studio':22s} | {'Feats':5s} | {'Bad':3s} | {'Sk':3s} | {'TotalC':6s} | "
        f"{'Dim':4s} | {'Geom':4s} | {'Fix':4s} | {'Ext':3s} | {'#Var':4s} | {'Flag':4s} | {'Bodies':6s}"
    )
    print("-" * 92)
    for r in studio_reports:
        n_sv = sum(r["sketch_var_refs"].values())
        print(
            f"{r['label']:22s} | {r['feature_count']:5d} | {len(r['bad_features']):3d} | "
            f"{r['sketch_count']:3d} | {r['total_constraints']:6d} | "
            f"{r['total_dim_constraints']:4d} | {r['total_geom_constraints']:4d} | "
            f"{r['total_fix_constraints']:4d} | {r['total_external_anchors']:3d} | "
            f"{n_sv:4d} | {len(r['flagged_sketches']):4d} | {r['body_count']:2d}/{r['expected_bodies']:<3d}"
        )
    t = summary["totals"]
    print("-" * 92)
    print(
        f"{'TOTAL':22s} | {t['features']:5d} | {t['bad_features']:3d} | "
        f"{t['sketches']:3d} | {t['constraints']:6d} | "
        f"{t['dim_constraints']:4d} | {t['geom_constraints']:4d} | "
        f"{t['fix_constraints']:4d} | {t['ext_anchors']:3d} | "
        f"{t['sketch_var_refs']:4d} | {t['flagged_sketches']:4d} | {t['bodies']:2d}/53 "
    )
    print("=" * 92)

    print(
        f"\nVariable Studio: {len(vs_vars)} defined | "
        f"{sum(all_referenced_vars.values())} total #var refs ({len(all_referenced_vars)} unique) | "
        f"undefined={undefined_vars}"
    )
    for r in studio_reports:
        mf_str = ", ".join(
            f"{m['body_id']}.{m['face_id']}={'OK' if m['present'] else 'MISSING!'}"
            for m in r["mate_face_checks"]
        )
        print(f"  {r['label']:22s}: bbox={r['overall_bbox_mm']} | mate_faces=[{mf_str}]")
        if r["bad_features"]:
            for bf in r["bad_features"]:
                print(f"    [BAD FEATURE] {bf['name']} ({bf['featureId']}): {bf['status']} {bf['state']}")
        if r["flagged_sketches"]:
            print(f"    Flagged sketches ({len(r['flagged_sketches'])}):")
            for fs in r["flagged_sketches"]:
                print(
                    f"      - {fs['name']:44s} (id={fs['featureId']}) "
                    f"C={fs['constraints']} (dim={fs['dim']},geom={fs['geom']},fix={fs['fix']},ext={fs['ext_anchor']}) "
                    f"issues={fs['issues']}"
                )

    asm = summary["assembly"]
    print(
        f"\nAssembly v2: {asm['instance_count']} instances | {asm['feature_count']} features "
        f"(bad={len(asm['bad_features'])}) | max_pos_err={asm['max_pos_err_mm']:.4f} mm | "
        f"max_rot_err={asm['max_rot_err']:.6f}"
    )
    for af in asm["features"]:
        if af["type"] in ("mate", "mateGroup"):
            print(f"  [{af['status']:7s}] {af['type']:10s} | {af['name']}")
    for k, b in asm["sub_world_bounds_mm"].items():
        print(f"  {k:6s} world bbox: X=[{b[0]}, {b[1]}] Y=[{b[2]}, {b[3]}] Z=[{b[4]}, {b[5]}]")

    if save_json:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {save_json}")

    return summary


if __name__ == "__main__":
    do_render = "--render" in sys.argv
    save_path: Optional[Path] = None
    if "--save-json" in sys.argv:
        idx = sys.argv.index("--save-json")
        if idx + 1 < len(sys.argv):
            save_path = Path(sys.argv[idx + 1])
    asyncio.run(run_audit(do_render=do_render, save_json=save_path))
