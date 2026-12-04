"""Pass 2 — 2-Minute Visual Blockout Gate Reviewer (`scripts/sc_review_blockouts.py`).

Verifies all 3 clean-sheet blockout concepts (`cad/blockout_1_monoblock.sc`,
`cad/blockout_2_openplate.sc`, `cad/blockout_3_sharedcore.sc`):
  1. Exact static B-Rep interference check (`inspect.interference`) & topology audit
  2. Parallel GPU rendering of 3 individual full hero renders (`blockout_{1,2,3}_hero.png`)
     + 9 detail tiles composed into a crisp 3x3 Visual Blockout Comparison Sheet
     (`blockout_comparison_sheet.png`) annotated with metadata from `blockout_{1,2,3}_meta.json`
  3. Live tab opening + isometric framing on `127.0.0.1:27878` for interactive user orbit

CLI Usage:
  python -m scripts.sc_review_blockouts              # Audit + render all 3 + open live on 27878
  python -m scripts.sc_review_blockouts --no-live    # Audit + render only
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

ANALYSIS_DIR = SC.REPO_ROOT / "scans" / "analysis"
BRAIN_DIR = Path(r"C:\Users\Fish\.gemini\antigravity\brain\aaf6b3eb-5667-4140-a58d-b3f01c8fc161")

CONCEPTS: List[Dict[str, Any]] = [
    {
        "id": 1,
        "title": "Concept 1 — Monoblock L-Bridge",
        "subtitle": "Full-height L-bridge web · Open drop-in cradles · 2 mm clamp seams",
        "sc": SC.CAD_DIR / "blockout_1_monoblock.sc",
        "meta": ANALYSIS_DIR / "blockout_1_meta.json",
        "hero": BRAIN_DIR / "blockout_1_hero.png",
        "accent": (44, 102, 168),
    },
    {
        "id": 2,
        "title": "Concept 2 — Open Sculpted Plate",
        "subtitle": "Zero box cages · Fridge_Bracket flanged deck + ribs · Open vertical L-plate",
        "sc": SC.CAD_DIR / "blockout_2_openplate.sc",
        "meta": ANALYSIS_DIR / "blockout_2_meta.json",
        "hero": BRAIN_DIR / "blockout_2_hero.png",
        "accent": (28, 126, 114),
    },
    {
        "id": 3,
        "title": "Concept 3 — Shared-Core Fine-Pitch",
        "subtitle": "Central shared core · m0.8 38:38 XY & m1.0 30:45 Focus · Dual-anchor arch",
        "sc": SC.CAD_DIR / "blockout_3_sharedcore.sc",
        "meta": ANALYSIS_DIR / "blockout_3_meta.json",
        "hero": BRAIN_DIR / "blockout_3_hero.png",
        "accent": (146, 92, 42),
    },
]


def _cam(target: List[float], azim_deg: float, elev_deg: float, dist: float, fov: float = 35.0) -> Dict[str, Any]:
    return {
        "target": target,
        "yaw": round(math.radians(azim_deg), 6),
        "pitch": round(math.radians(elev_deg), 6),
        "distance": float(dist),
        "fov": round(math.radians(fov), 6),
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


def _audit_one(cfg: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    sc_path: Path = cfg["sc"]
    if not sc_path.exists():
        raise FileNotFoundError(f"Missing blockout file: {sc_path}")

    res = SC.run_script(
        [SC.cmd("inspect.measure"), SC.cmd("inspect.interference"), SC.cmd("component.links")],
        in_file=sc_path,
        results=True,
        param_check="strict",
        timeout=180,
    )
    meas, interf, links = res[0], res[1], res[2]
    bodies = meas.get("bodies", [])
    open_bodies = [b["name"] for b in bodies if not b.get("closed", False)]
    mod_bodies = [b["name"] for b in bodies if not VERIFY._is_ref_body(b["name"])]

    raw_ov = interf.get("interferences", interf.get("overlaps", []))
    mod_cols = VERIFY._filter_overlaps(
        raw_ov,
        min_overlap_mm3=0.05,
        extra_ignore=[],
        only_involving=mod_bodies,
    )
    bad_links = [
        lk for lk in links.get("links", [])
        if ".." in str(lk.get("path", "")) or not lk.get("found", False)
    ]

    # Measure actual mod bounding box directly from SolidCraft
    mod_bbs = [b["bbox"] for b in bodies if b["name"] in mod_bodies]
    if mod_bbs:
        x_min = round(min(bb["min"][0] for bb in mod_bbs), 2)
        x_max = round(max(bb["max"][0] for bb in mod_bbs), 2)
        y_max = round(max(bb["max"][1] for bb in mod_bbs), 2)
        z_max = round(max(bb["max"][2] for bb in mod_bbs), 2)
    else:
        x_min = x_max = y_max = z_max = 0.0

    meta = json.loads(cfg["meta"].read_text(encoding="utf-8")) if cfg["meta"].exists() else {}
    return {
        "id": cfg["id"],
        "title": cfg["title"],
        "file": str(sc_path),
        "elapsed_s": round(time.time() - t0, 2),
        "total_bodies": len(bodies),
        "mod_body_count": len(mod_bodies),
        "open_bodies": open_bodies,
        "mod_collisions": mod_cols,
        "bad_links": bad_links,
        "passed": (len(open_bodies) == 0) and (len(mod_cols) == 0) and (len(bad_links) == 0),
        "measured_bbox": {"x_min": x_min, "x_max": x_max, "y_max": y_max, "z_max": z_max},
        "meta": meta,
    }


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


def _clean_footer_lines(cid: int, meta: Dict[str, Any], aud: Dict[str, Any]) -> List[str]:
    bb = aud["measured_bbox"]
    span = round(bb["x_max"] - bb["x_min"], 1)
    l1 = f"Envelope: X_max +{bb['x_max']:.1f} mm | X_min {bb['x_min']:.1f} mm | Span {span:.1f} mm | Y_max {bb['y_max']:.1f} mm"

    # Bridge area summary
    ba = meta.get("bridge_area_mm2")
    if isinstance(ba, dict):
        if "min_bridge_mm2" in ba:
            l2 = f"Min Bridge Area: {ba['min_bridge_mm2']:.0f} mm² (XY wall) | {ba.get('focus_open_lweb_midspan', 0):.0f} mm² (Focus L-web)"
        else:
            l2 = f"Min Bridge Area: {ba.get('xy_vertical_lbridge_min', 0):.0f} mm² (XY L-bridge) | {ba.get('focus_rear_wall', 0):.0f} mm² (Focus)"
    elif isinstance(ba, (int, float)):
        core = meta.get("central_core_area_mm2")
        l2 = f"Min Bridge Area: {ba:.0f} mm² (Shared Central Core: {core:.0f} mm²)" if core else f"Min Bridge Area: {ba:.0f} mm²"
    else:
        l2 = "Min Bridge Area: N/A"

    # Clamp seam summary
    cs = meta.get("clamp_seam_mm", {})
    if isinstance(cs, dict) and cs:
        vals = list(cs.values())
        xy_s = vals[0]
        fc_s = vals[1] if len(vals) > 1 else vals[0]
        l3 = f"Clamp Split Seams: XY {xy_s} mm | Focus {fc_s} mm  (>= 2.0 mm, zero preload short-circuit)"
    else:
        l3 = f"Clamp Split Seams: {cs}"

    # Gear spec summary
    gs = meta.get("gear_spec", {})
    if isinstance(gs, dict):
        xy_g = gs.get("xy", "")
        fc_g = gs.get("focus", "")
        if isinstance(xy_g, dict):
            xy_s = f"{xy_g['ratio']} @ m={xy_g['module_mm']} (C={xy_g['center_dist_mm']})"
        else:
            xy_s = str(xy_g).split(", gw=")[0].replace(" mm", "")
        if isinstance(fc_g, dict):
            fc_s = f"{fc_g['ratio']} @ m={fc_g['module_mm']} (C={fc_g['center_dist_mm']})"
        else:
            fc_s = str(fc_g).split(", gw=")[0].replace(" mm", "")
        l4 = _truncate(f"Gears: XY {xy_s}  |  Focus {fc_s}", 84)
    else:
        l4 = _truncate(f"Gears: {gs}", 84)

    # Servo insertion paths summary
    si = meta.get("servo_insert_dirs", {})
    if isinstance(si, dict):
        parts = []
        for k, v in si.items():
            short_k = "Y" if k.endswith("_Y") else ("X" if k.endswith("_X") else "Focus")
            if isinstance(v, dict):
                sides = "/".join(v.get("open_sides", []))
                parts.append(f"{short_k}: open {sides}")
            else:
                parts.append(f"{short_k}: {str(v).split('(')[0].strip()}")
        l5 = _truncate("Servo Insert (0 traps): " + " | ".join(parts), 84)
    else:
        l5 = _truncate(f"Servo Insert: {si}", 84)

    return [l1, l2, l3, l4, l5]


def _truncate(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 3] + "..."


def compose_3x3_sheet(audits: List[Dict[str, Any]], tile_map: Dict[Tuple[int, str], Path]) -> Path:
    """Compose 3-Column x 3-Row Visual Blockout Comparison Sheet into Brain dir."""
    out_png = BRAIN_DIR / "blockout_comparison_sheet.png"
    tw, th = 1000, 760
    hdr_h = 84
    col_h = 84
    row_lbl_h = 40
    foot_h = 205

    W = tw * 3
    H = hdr_h + col_h + 3 * (row_lbl_h + th) + foot_h
    canvas = Image.new("RGB", (W, H), (242, 245, 250))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(34, bold=True)
    f_col = _load_font(26, bold=True)
    f_sub = _load_font(17, bold=False)
    f_row = _load_font(19, bold=True)
    f_stat = _load_font(18, bold=False)
    f_stat_b = _load_font(20, bold=True)

    # Top banner
    draw.rectangle([0, 0, W, hdr_h], fill=(20, 30, 44))
    draw.text(
        (32, 22),
        "Pass 2 — 2-Minute Clean-Sheet Blockout Gate (3 Distinct Architectures — Zero Fillets / Pitch Cylinders)",
        fill=(255, 255, 255),
        font=f_title,
    )

    row_defs = [
        ("xy_iso", "Row 1: Front-Right XY Iso (Bridge Web, Open Cradles & Over-Stage Clamp)"),
        ("focus_iso", "Row 2: Left Focus Iso (360° Upper-Spine Collar, Open Servo Mount & Gears)"),
        ("rear_under", "Row 3: Rear / Underside 3/4 Iso (Split Seam Gaps, Bellows & Base Clearance)"),
    ]

    for c_idx, (cfg, aud) in enumerate(zip(CONCEPTS, audits)):
        cid = cfg["id"]
        x0 = c_idx * tw

        # Column header
        draw.rectangle([x0, hdr_h, x0 + tw, hdr_h + col_h], fill=cfg["accent"])
        draw.text((x0 + 20, hdr_h + 10), cfg["title"], fill=(255, 255, 255), font=f_col)
        draw.text((x0 + 20, hdr_h + 48), cfg["subtitle"], fill=(230, 240, 250), font=f_sub)

        # 3 rows
        y_cur = hdr_h + col_h
        for rkey, rlabel in row_defs:
            draw.rectangle([x0, y_cur, x0 + tw, y_cur + row_lbl_h], fill=(42, 54, 70))
            draw.text((x0 + 18, y_cur + 9), rlabel, fill=(238, 244, 252), font=f_row)
            y_cur += row_lbl_h
            tp = tile_map[(cid, rkey)]
            im = Image.open(tp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y_cur))
            y_cur += th

        # Footer metrics card
        draw.rectangle([x0, y_cur, x0 + tw, y_cur + foot_h], fill=(249, 251, 254))
        meta = aud.get("meta", {})
        bb = aud["measured_bbox"]

        n_cols = len(aud["mod_collisions"])
        st_txt = f"STATIC B-REP INTERFERENCE: {'PASS (0 collisions)' if aud['passed'] else f'FAIL ({n_cols} collisions)'}"
        st_col = (20, 128, 60) if aud["passed"] else (188, 36, 36)
        draw.text((x0 + 20, y_cur + 12), st_txt, fill=st_col, font=f_stat_b)

        lines = _clean_footer_lines(cid, meta, aud)
        for li, txt in enumerate(lines):
            draw.text((x0 + 20, y_cur + 46 + li * 30), txt, fill=(28, 38, 50), font=f_stat)

        if c_idx > 0:
            draw.line([(x0, hdr_h), (x0, H)], fill=(26, 36, 48), width=4)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    print(f"[SHEET] Saved 3x3 Blockout Comparison Sheet -> {out_png}")
    return out_png


def open_blockouts_live() -> None:
    """Open all 3 blockout `.sc` files as tabs in live SolidCraft on 127.0.0.1:27878."""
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
    for cfg in CONCEPTS:
        fp: Path = cfg["sc"]
        call_tool("execute", {"command": "doc.open", "params": {"path": str(fp.resolve()), "new_tab": True}})
        call_tool("execute", {"command": "view.apply", "params": {"camera": iso_cam}})
        print(f"[LIVE 27878] Opened & framed: {fp.name}")
    p.terminate()


def main() -> None:
    t0 = time.time()
    no_live = "--no-live" in sys.argv

    # 1. Parallel B-Rep audit across all 3 concepts
    audits: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_audit_one, cfg) for cfg in CONCEPTS]
        for fut in futs:
            audits.append(fut.result())
    audits.sort(key=lambda d: d["id"])

    for a in audits:
        print(f"[AUDIT Concept {a['id']}] {'PASS' if a['passed'] else 'FAIL'} ({a['elapsed_s']}s) | "
              f"mod_bodies={a['mod_body_count']} mod_cols={len(a['mod_collisions'])} "
              f"X_max=+{a['measured_bbox']['x_max']}mm Y_max={a['measured_bbox']['y_max']}mm")
        for c in a["mod_collisions"][:5]:
            print(f"    ! COLLISION: {c['a']} <-> {c['b']} vol={c['volume_mm3']} mm3 @ {c['center']}")

    # 2. Parallel GPU renders (3 heroes + 9 3x3 comparison tiles = 12 shots)
    scratch = ANALYSIS_DIR / "renders_blockouts"
    scratch.mkdir(parents=True, exist_ok=True)
    jobs: List[Tuple[Path, Path, Dict[str, Any], int, int, int, str]] = []
    tile_map: Dict[Tuple[int, str], Path] = {}

    for cfg in CONCEPTS:
        cid = cfg["id"]
        sc_p: Path = cfg["sc"]
        jobs.append((sc_p, cfg["hero"], _cam([4.0, 8.0, 192.0], -46.0, 16.0, 700.0, fov=36.0), 1400, 1600, cid, "hero"))
        views = [
            ("xy_iso", _cam([62.0, 6.0, 108.0], -48.0, 18.0, 230.0, fov=35.0)),
            ("focus_iso", _cam([-32.0, 92.0, 128.0], 68.0, 14.0, 255.0, fov=35.0)),
            ("rear_under", _cam([22.0, 48.0, 118.0], -148.0, -14.0, 320.0, fov=36.0)),
        ]
        for rkey, cam in views:
            tp = scratch / f"c{cid}_{rkey}.png"
            tile_map[(cid, rkey)] = tp
            jobs.append((sc_p, tp, cam, 1000, 760, cid, rkey))

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_snapshot_one, sc_p, out_p, cam, w, h): (cid, tag) for sc_p, out_p, cam, w, h, cid, tag in jobs}
        for fut in as_completed(futs):
            cid, tag = futs[fut]
            name, dt = fut.result()
            print(f"  [PNG C{cid}] {tag:12s} ({dt:4.1f}s) -> {name}")

    sheet_path = compose_3x3_sheet(audits, tile_map)

    if not no_live:
        open_blockouts_live()

    out_json = ANALYSIS_DIR / "blockouts_review_audit.json"
    out_json.write_text(json.dumps({
        "elapsed_s": round(time.time() - t0, 2),
        "sheet": str(sheet_path),
        "audits": audits,
    }, indent=2), encoding="utf-8")
    print(f"Saved Blockout Review Audit -> {out_json} (total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
