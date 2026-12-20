"""AutoScope AI Microscope Director CLI & regression-gated safe deployment tool.

Provides single-session locking, live status telemetry, live snapshot & 960p H.264
video capture, encounter clip visual QA storyboard + MP4 review rendering, annotation,
regrading, git/pytest/rollback-protected deployment, and autonomous 10x restoration.
"""

from __future__ import annotations

import argparse
import compileall
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Optional
import urllib.error
import urllib.request

import cv2
import numpy as np

cv2.setNumThreads(1)

OBSERVER_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = OBSERVER_DIR.parent
if str(OBSERVER_DIR) not in sys.path:
    sys.path.insert(0, str(OBSERVER_DIR))

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_PUBLIC_URL = "http://127.0.0.1:8001"
DEFAULT_LOCK_PATH = OBSERVER_DIR / "data" / "ai_director.lock"
DEFAULT_QA_DIR = OBSERVER_DIR / "data" / "director_qa"

FAST_TEST_MODULES = [
    "tests.test_darkfield_enhance",
    "tests.test_longrun_safety",
    "tests.test_stitcher_math",
    "tests.test_quality_ranker",
    "tests.test_public_showcase_filters",
    "tests.test_camera_watchdog",
    "tests.test_rare_creature_follow",
    "tests.test_mcp_server",
    "tests.test_ai_director_cli",
]

ALLOWED_DEPLOY_EXACT = {"observer/watchdog.py", "observer/run.py"}
ALLOWED_DEPLOY_PREFIXES = ("observer/app/", "observer/tests/", "observer/scripts/")
EXCLUDED_DEPLOY_PARTS = ("__pycache__", "observer/data/", "observer/logs/")


def _venv_python() -> str:
    py_venv = OBSERVER_DIR / ".venv" / "Scripts" / "python.exe"
    return str(py_venv if py_venv.exists() else Path(sys.executable))


def _get_ffmpeg_exe() -> Optional[str]:
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def _http_json(
    url: str,
    *,
    method: str = "GET",
    body: Optional[dict] = None,
    timeout_s: float = 8.0,
) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def _http_bytes(url: str, *, timeout_s: float = 8.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return resp.read()


def acquire_lock(lock_path: Path = DEFAULT_LOCK_PATH, *, ttl_min: float = 22.0) -> tuple[bool, dict]:
    """Acquire a TTL-guarded session lock; auto-reclaims stale locks older than `ttl_min`."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    ttl_s = max(60.0, float(ttl_min) * 60.0)
    if lock_path.exists():
        try:
            existing = json.loads(lock_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
        age_s = now - float(existing.get("ts") or 0.0)
        if age_s < ttl_s:
            return (
                False,
                {
                    "locked": True,
                    "held": existing,
                    "age_s": round(age_s, 1),
                    "remaining_s": round(ttl_s - age_s, 1),
                },
            )
    payload = {
        "pid": os.getpid(),
        "ts": now,
        "iso": datetime.now().isoformat(timespec="seconds"),
    }
    tmp_path = lock_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, lock_path)
    return (True, {"acquired": True, **payload})


def release_lock(lock_path: Path = DEFAULT_LOCK_PATH) -> dict:
    """Release the AI Director session lock cleanly."""
    lock_path = Path(lock_path)
    existed = lock_path.exists()
    if existed:
        lock_path.unlink(missing_ok=True)
    return {"released": existed, "path": str(lock_path)}


def compute_frame_metrics(bgr: np.ndarray) -> dict[str, Any]:
    """Compute vignette, brightness histogram, saturation, and Laplacian sharpness metrics."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    cols8 = [round(float(np.median(g[:, i * w // 8 : (i + 1) * w // 8])), 1) for i in range(8)]
    cmax8 = [int(g[:, i * w // 8 : (i + 1) * w // 8].max()) for i in range(8)]
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    sat_pct = float(np.mean(np.max(bgr, axis=2) >= 250) * 100.0)
    return {
        "width": int(w),
        "height": int(h),
        "mean": round(float(g.mean()), 2),
        "p50": round(float(np.median(g)), 1),
        "p95": round(float(np.percentile(g, 95)), 1),
        "p99": round(float(np.percentile(g, 99)), 1),
        "max": int(g.max()),
        "sharpness": round(sharp, 1),
        "sat250_pct": round(sat_pct, 3),
        "cols8_p50": cols8,
        "cols8_max": cmax8,
    }


def _git_output(args: list[str], cwd: Path = REPO_DIR, *, strip: bool = True) -> str:
    out = subprocess.check_output(["git", *args], cwd=str(cwd), text=True, stderr=subprocess.STDOUT)
    return out.strip() if strip else out


def _list_deployable_observer_files(repo_dir: Path = REPO_DIR) -> tuple[list[str], list[str]]:
    """Return `(deployable_paths, ignored_observer_paths)` under `observer/` without touching external dirs."""
    raw = _git_output(["status", "--porcelain", "-uall", "--", "observer/"], cwd=repo_dir, strip=False)
    deployable: list[str] = []
    ignored: list[str] = []
    for line in raw.splitlines():
        if len(line) < 4:
            continue
        rel = line[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        rel_posix = rel.strip('"').replace("\\", "/")
        if any(part in rel_posix for part in EXCLUDED_DEPLOY_PARTS) or rel_posix.endswith(".pyc"):
            ignored.append(rel_posix)
            continue
        if rel_posix in ALLOWED_DEPLOY_EXACT or rel_posix.startswith(ALLOWED_DEPLOY_PREFIXES):
            deployable.append(rel_posix)
        else:
            ignored.append(rel_posix)
    return (deployable, ignored)


def get_status_payload(base_url: str = DEFAULT_BASE_URL, repo_dir: Path = REPO_DIR) -> dict:
    """Gather consolidated vision, camera, longrun, stage, scanner, and git status."""
    vis = _http_json(f"{base_url}/api/vision/status")
    cam = _http_json(f"{base_url}/api/camera/status")
    lr = _http_json(f"{base_url}/api/system/longrun")
    st = _http_json(f"{base_url}/api/stage/status")
    sc = _http_json(f"{base_url}/api/scans/status")
    deployable, ignored = _list_deployable_observer_files(repo_dir)
    axes_compact = [
        {
            "name": ax.get("name"),
            "online": ax.get("online"),
            "position_deg": ax.get("position_deg"),
            "temp_c": ax.get("temp_c"),
            "hw_error": ax.get("hw_error"),
        }
        for ax in (st.get("axes") or [])
    ]
    return {
        "vision": {
            "mode": vis.get("mode"),
            "look_mode": vis.get("look_mode"),
            "active_objective": vis.get("active_objective"),
            "auto_record": vis.get("auto_record"),
            "z_chase_enabled": vis.get("z_chase_enabled"),
            "recording": vis.get("recording"),
            "auto_state": vis.get("auto_state"),
            "mission": vis.get("mission"),
        },
        "camera": {
            "streaming": cam.get("streaming"),
            "fps": cam.get("fps"),
            "frame_seq": cam.get("frame_seq"),
            "width": cam.get("width"),
            "height": cam.get("height"),
        },
        "longrun": {
            "config_enabled": (lr.get("config") or {}).get("enabled"),
            "auto_map_enabled": (lr.get("config") or {}).get("auto_map_enabled"),
            "auto_prune_enabled": (lr.get("config") or {}).get("auto_prune_enabled"),
            "thermal_guard": lr.get("thermal_guard"),
            "disk_health": lr.get("disk_health"),
            "pump_daily": lr.get("pump_daily"),
            "bus_recovery": lr.get("bus_recovery"),
        },
        "stage": {
            "connected": st.get("connected"),
            "online_count": st.get("online_count"),
            "total_axes": st.get("total_axes"),
            "max_temp_c": st.get("max_temp_c"),
            "axes": axes_compact,
        },
        "scan": {
            "running": sc.get("running"),
            "state": sc.get("state"),
            "active_scan_id": sc.get("active_scan_id"),
            "progress_pct": sc.get("progress_pct"),
            "tile_idx": sc.get("tile_idx"),
            "total_tiles": sc.get("total_tiles"),
        },
        "git": {
            "head": _git_output(["rev-parse", "--short", "HEAD"], cwd=repo_dir),
            "branch": _git_output(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_dir),
            "observer_modified": deployable,
            "observer_ignored": ignored,
        },
    }


def _cleanup_old_qa_files(qa_dir: Path, max_age_hours: float = 24.0) -> None:
    if not qa_dir.exists():
        return
    cutoff = time.time() - max_age_hours * 3600.0
    for p in qa_dir.iterdir():
        if p.is_file() and (p.name.endswith("_qa.jpg") or p.name.endswith("_review.mp4")):
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink(missing_ok=True)
            except OSError:
                pass


def _extract_native_crop(frame: np.ndarray, cx: int, cy: int, crop_w: int = 640, crop_h: int = 360) -> np.ndarray:
    """Return a strict 1:1 native-pixel crop centered near `(cx, cy)`, letterboxed only if frame is smaller."""
    fh, fw = frame.shape[:2]
    if fw < crop_w or fh < crop_h:
        canvas = np.zeros((crop_h, crop_w, 3), dtype=np.uint8)
        rw = min(fw, crop_w)
        rh = min(fh, crop_h)
        sx0 = max(0, min(fw - rw, cx - rw // 2))
        sy0 = max(0, min(fh - rh, cy - rh // 2))
        dx0 = (crop_w - rw) // 2
        dy0 = (crop_h - rh) // 2
        canvas[dy0 : dy0 + rh, dx0 : dx0 + rw] = frame[sy0 : sy0 + rh, sx0 : sx0 + rw]
        return canvas
    x0 = max(0, min(fw - crop_w, int(cx) - crop_w // 2))
    y0 = max(0, min(fh - crop_h, int(cy) - crop_h // 2))
    return frame[y0 : y0 + crop_h, x0 : x0 + crop_w].copy()


def _find_peak_activity_point(diff_map: np.ndarray, gray_ref: np.ndarray) -> tuple[int, int]:
    """Locate peak motion coordinate `(cx, cy)` or fallback to strongest organism signal."""
    h, w = diff_map.shape[:2]
    blur_d = cv2.GaussianBlur(diff_map.astype(np.float32), (31, 31), 0)
    if float(blur_d.max()) >= 2.5:
        iy, ix = np.unravel_index(int(np.argmax(blur_d)), blur_d.shape)
        return (int(ix), int(iy))
    blur_g = cv2.GaussianBlur(gray_ref.astype(np.float32), (25, 25), 0)
    if float(blur_g.max()) > float(np.median(blur_g)) + 3.0:
        iy, ix = np.unravel_index(int(np.argmax(blur_g)), blur_g.shape)
        return (int(ix), int(iy))
    return (w // 2, h // 2)


def build_clip_qa_sheet(
    video_path: Path,
    out_path: Path,
    enc_meta: Optional[dict] = None,
    *,
    max_decode_frames: int = 1200,
) -> dict:
    """Decode `video_path` sequentially and render a 6-frame storyboard + 2x 1:1 native crops + motion delta map."""
    video_path = Path(video_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    enc_meta = enc_meta or {}

    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    fps_cap = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    try:
        while len(frames) < max_decode_frames:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            frames.append(frm)
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"Decoded 0 frames from {video_path}")

    n = len(frames)
    dur_s = float(enc_meta.get("duration_s") or 0.0)
    if dur_s <= 0.0:
        fps_eff = fps_cap if (1.0 <= fps_cap <= 90.0) else 20.0
        dur_s = max(0.0, (n - 1) / fps_eff)

    idxs = [int(round(i * (n - 1) / 5.0)) for i in range(6)] if n > 1 else [0] * 6
    f_first = frames[idxs[0]]
    f_mid = frames[idxs[2]]
    f_late = frames[idxs[4]]
    f_last = frames[idxs[5]]

    g0 = cv2.cvtColor(f_first, cv2.COLOR_BGR2GRAY)
    gm = cv2.cvtColor(f_mid, cv2.COLOR_BGR2GRAY)
    gl = cv2.cvtColor(f_last, cv2.COLOR_BGR2GRAY)
    d_early = cv2.absdiff(gm, g0)
    d_late = cv2.absdiff(gl, gm)
    diff_comb = cv2.addWeighted(d_early, 0.5, d_late, 0.5, 0)
    mean_diff = float(np.mean(diff_comb))
    peak99_diff = float(np.percentile(diff_comb, 99))

    cx_m, cy_m = _find_peak_activity_point(d_early if float(d_early.max()) >= 2.0 else diff_comb, gm)
    cx_l, cy_l = _find_peak_activity_point(d_late if float(d_late.max()) >= 2.0 else diff_comb, cv2.cvtColor(f_late, cv2.COLOR_BGR2GRAY))

    canvas_w = 1920
    header_h = 52
    top_h = 180
    bot_h = 360
    canvas = np.full((header_h + top_h + bot_h, canvas_w, 3), (20, 20, 23), dtype=np.uint8)

    eid = str(enc_meta.get("id") or video_path.parent.name)
    q_s = enc_meta.get("quality_score")
    u_s = enc_meta.get("uniqueness_score")
    taxon = str(enc_meta.get("taxon_label") or "Unlabeled")
    tags = ",".join(str(t) for t in (enc_meta.get("behavior_tags") or [])[:5])
    header_txt = f"{eid} | {dur_s:.1f}s ({n}f) | Q:{q_s} U:{u_s} | {taxon} | {tags}"
    cv2.putText(canvas, header_txt[:150], (16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 244), 1, cv2.LINE_AA)

    for slot, idx in enumerate(idxs):
        tile = cv2.resize(frames[idx], (320, top_h), interpolation=cv2.INTER_AREA)
        t_sec = (idx / max(1, n - 1)) * dur_s if n > 1 else 0.0
        cv2.rectangle(tile, (4, 4), (74, 26), (12, 12, 14), -1)
        cv2.putText(tile, f"{t_sec:.1f}s", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 245, 210), 1, cv2.LINE_AA)
        canvas[header_h : header_h + top_h, slot * 320 : (slot + 1) * 320] = tile

    y_bot = header_h + top_h
    crop1 = _extract_native_crop(f_mid, cx_m, cy_m, 640, bot_h)
    t_mid_s = (idxs[2] / max(1, n - 1)) * dur_s if n > 1 else 0.0
    cv2.rectangle(crop1, (6, 6), (290, 30), (12, 12, 14), -1)
    cv2.putText(crop1, f"1:1 Peak Crop Mid ({t_mid_s:.1f}s)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    canvas[y_bot:, 0:640] = crop1

    crop2 = _extract_native_crop(f_late, cx_l, cy_l, 640, bot_h)
    t_late_s = (idxs[4] / max(1, n - 1)) * dur_s if n > 1 else 0.0
    cv2.rectangle(crop2, (6, 6), (295, 30), (12, 12, 14), -1)
    cv2.putText(crop2, f"1:1 Peak Crop Late ({t_late_s:.1f}s)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    canvas[y_bot:, 640:1280] = crop2

    heat_u8 = np.clip(diff_comb.astype(np.float32) * 4.5, 0.0, 255.0).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
    heat_panel = cv2.resize(heat_bgr, (640, bot_h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(heat_panel, (6, 6), (430, 30), (12, 12, 14), -1)
    cv2.putText(
        heat_panel,
        f"Motion Delta mean={mean_diff:.2f} p99={peak99_diff:.1f}",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 220, 140),
        1,
        cv2.LINE_AA,
    )
    canvas[y_bot:, 1280:1920] = heat_panel

    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return {
        "qa_image_path": str(out_path),
        "decoded_frames": n,
        "mean_frame_diff": round(mean_diff, 3),
        "peak99_frame_diff": round(peak99_diff, 2),
        "qa_width": canvas_w,
        "qa_height": header_h + top_h + bot_h,
    }


def transcode_review_mp4(video_path: Path, out_mp4: Path, *, max_size_mb: float = 2.5) -> dict:
    """Transcode clip to lightweight 960p H.264 MP4 (< max_size_mb) for native read_file video review."""
    ff = _get_ffmpeg_exe()
    if not ff:
        raise RuntimeError("No ffmpeg binary available (expected bundled imageio_ffmpeg).")
    video_path = Path(video_path)
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    for width_cap, crf in ((960, 25), (720, 29)):
        cmd = [
            ff,
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"scale=min({width_cap}\\,iw):-2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        size_mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
        if size_mb <= max_size_mb:
            return {"review_mp4_path": str(out_mp4), "size_mb": round(size_mb, 3)}
    return {"review_mp4_path": str(out_mp4), "size_mb": round(out_mp4.stat().st_size / (1024.0 * 1024.0), 3)}


def capture_live_video(
    *,
    base_url: str = DEFAULT_BASE_URL,
    duration_s: float = 4.0,
    fps: float = 10.0,
    out_dir: Path = DEFAULT_QA_DIR,
) -> dict:
    """Capture a short live clip from enhanced stream snapshots and encode to 960p H.264 MP4."""
    ff = _get_ffmpeg_exe()
    if not ff:
        raise RuntimeError("No ffmpeg binary available (expected bundled imageio_ffmpeg).")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / "live_review.mp4"
    fps_eff = max(2.0, min(20.0, float(fps)))
    n_target = max(8, int(round(max(1.0, float(duration_s)) * fps_eff)))
    interval = 1.0 / fps_eff
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        t_start = time.perf_counter()
        captured = 0
        for i in range(n_target):
            t0 = time.perf_counter()
            jpg = _http_bytes(f"{base_url}/api/camera/snapshot?overlay=0&public_view=1", timeout_s=5.0)
            (td_p / f"f_{i:04d}.jpg").write_bytes(jpg)
            captured += 1
            dt = time.perf_counter() - t0
            if dt < interval:
                time.sleep(interval - dt)
        elapsed_s = max(0.2, time.perf_counter() - t_start)
        actual_fps = round(captured / elapsed_s, 2)
        cmd = [
            ff,
            "-y",
            "-framerate",
            f"{fps_eff:.2f}",
            "-i",
            str(td_p / "f_%04d.jpg"),
            "-vf",
            "scale=min(960\\,iw):-2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "25",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {
        "mp4_path": str(out_mp4),
        "frames_captured": captured,
        "duration_s": round(elapsed_s, 2),
        "fps": actual_fps,
        "size_mb": round(out_mp4.stat().st_size / (1024.0 * 1024.0), 3),
    }


def _parse_iso_local(ts_str: str) -> Optional[datetime]:
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(str(ts_str).strip())
        if dt.tzinfo is not None:
            dt = dt.astimezone().replace(tzinfo=None)
        return dt
    except Exception:
        return None


def cmd_recent_clips(
    *,
    base_url: str = DEFAULT_BASE_URL,
    since_hours: float = 2.0,
    limit: int = 6,
    unaudited_only: bool = False,
    qa_dir: Path = DEFAULT_QA_DIR,
) -> list[dict]:
    """Fetch recent encounters, generate visual QA sheets + MP4 reviews, and return structured metadata."""
    qa_dir = Path(qa_dir)
    qa_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_old_qa_files(qa_dir, max_age_hours=24.0)

    data = _http_json(f"{base_url}/api/encounters?limit=150", timeout_s=10.0)
    items = data if isinstance(data, list) else data.get("encounters", [])
    now_dt = datetime.now()
    cutoff_dt = now_dt - timedelta(hours=max(0.05, float(since_hours)))

    filtered: list[dict] = []
    for it in items:
        vid = it.get("video_path")
        if not vid or not Path(str(vid)).exists():
            continue
        dt = _parse_iso_local(it.get("started_at", ""))
        if dt is not None and dt < cutoff_dt:
            continue
        tags = [str(t) for t in (it.get("behavior_tags") or [])]
        notes = str(it.get("agent_notes") or "")
        if unaudited_only and ("[AI-DIR]" in notes or any(t.startswith("audit_flagged_") for t in tags)):
            continue
        age_min = max(0.0, (now_dt - dt).total_seconds() / 60.0) if dt else 60.0
        q_val = float(it.get("quality_score") or 0.0)
        u_val = float(it.get("uniqueness_score") or 0.0)
        d_val = float(it.get("duration_s") or 0.0)
        priority = q_val + 0.4 * u_val + 0.8 * min(d_val, 20.0) - 0.15 * age_min
        it_copy = dict(it)
        it_copy["_priority"] = priority
        filtered.append(it_copy)

    filtered.sort(key=lambda x: x["_priority"], reverse=True)
    selected = filtered[: max(1, int(limit))]

    out: list[dict] = []
    for it in selected:
        eid = str(it["id"])
        vid_p = Path(str(it["video_path"]))
        qa_p = qa_dir / f"{eid}_qa.jpg"
        mp4_p = qa_dir / f"{eid}_review.mp4"
        qa_info = build_clip_qa_sheet(vid_p, qa_p, it)
        mp4_info = transcode_review_mp4(vid_p, mp4_p)
        out.append(
            {
                "id": eid,
                "started_at": it.get("started_at"),
                "objective": it.get("objective"),
                "duration_s": it.get("duration_s"),
                "quality_score": it.get("quality_score"),
                "uniqueness_score": it.get("uniqueness_score"),
                "taxon_label": it.get("taxon_label"),
                "behavior_tags": it.get("behavior_tags") or [],
                "agent_notes": it.get("agent_notes") or "",
                "starred": bool(it.get("starred")),
                **qa_info,
                **mp4_info,
            }
        )
    return out


def cmd_annotate(
    enc_id: str,
    *,
    base_url: str = DEFAULT_BASE_URL,
    taxon: Optional[str] = None,
    confidence: Optional[float] = None,
    add_tags: Optional[str] = None,
    remove_tags: Optional[str] = None,
    notes: Optional[str] = None,
    star: Optional[str] = None,
    quarantine_reason: Optional[str] = None,
) -> dict:
    """Merge tags/annotations on an encounter and optionally quarantine or star it."""
    encs = _http_json(f"{base_url}/api/encounters?limit=500", timeout_s=10.0).get("encounters", [])
    cur = next((e for e in encs if str(e.get("id")) == str(enc_id)), None)
    if cur is None:
        raise RuntimeError(f"Encounter not found: {enc_id}")

    rm_set = {t.strip() for t in (remove_tags or "").split(",") if t.strip()}
    merged_tags = [str(t) for t in (cur.get("behavior_tags") or []) if str(t) not in rm_set]
    for raw_t in (add_tags or "").split(","):
        tag = raw_t.strip()
        if tag and tag not in merged_tags:
            merged_tags.append(tag)
    if quarantine_reason:
        clean_r = re.sub(r"[^a-z0-9_]+", "_", quarantine_reason.strip().lower()).strip("_") or "artifact"
        q_tag = clean_r if clean_r.startswith("audit_flagged_") else f"audit_flagged_{clean_r}"
        if q_tag not in merged_tags:
            merged_tags.append(q_tag)

    cur_notes = str(cur.get("agent_notes") or "").strip()
    if notes is not None:
        new_notes = notes.strip()
        if "[AI-DIR]" not in new_notes:
            new_notes = f"[AI-DIR] {new_notes}".strip()
    elif quarantine_reason and "[AI-DIR]" not in cur_notes:
        new_notes = f"[AI-DIR] quarantined: {quarantine_reason.strip()}"
    elif "[AI-DIR]" not in cur_notes:
        new_notes = f"{cur_notes} [AI-DIR]".strip() if cur_notes else "[AI-DIR] reviewed"
    else:
        new_notes = cur_notes

    payload: dict[str, Any] = {"behavior_tags": merged_tags, "agent_notes": new_notes}
    if taxon is not None:
        payload["taxon_label"] = taxon
    if confidence is not None:
        payload["taxon_confidence"] = float(confidence)
    updated = _http_json(f"{base_url}/api/encounters/{enc_id}/annotate", method="POST", body=payload, timeout_s=12.0)

    if star is not None:
        star_bool = str(star).strip().lower() in ("1", "true", "yes", "on")
        updated = _http_json(
            f"{base_url}/api/encounters/{enc_id}/star",
            method="POST",
            body={"starred": star_bool},
            timeout_s=10.0,
        )
    return {
        "id": updated.get("id"),
        "quality_score": updated.get("quality_score"),
        "uniqueness_score": updated.get("uniqueness_score"),
        "taxon_label": updated.get("taxon_label"),
        "behavior_tags": updated.get("behavior_tags"),
        "agent_notes": updated.get("agent_notes"),
        "starred": updated.get("starred"),
    }


def cmd_ensure_autonomous(*, base_url: str = DEFAULT_BASE_URL) -> dict:
    """Restore 10x Darkfield autonomous mode unless a mosaic scan is actively running."""
    sc = _http_json(f"{base_url}/api/scans/status", timeout_s=5.0)
    if sc.get("running"):
        return {"skipped": "scan_running", "active_scan_id": sc.get("active_scan_id")}
    vis_now = _http_json(f"{base_url}/api/vision/status", timeout_s=5.0)
    if vis_now.get("look_mode") != "darkfield":
        _http_json(
            f"{base_url}/api/vision/optics",
            method="POST",
            body={"look_mode": "darkfield", "digital_zoom": "1.0"},
            timeout_s=8.0,
        )
    res = _http_json(
        f"{base_url}/api/vision/mode",
        method="POST",
        body={"mode": "autonomous", "auto_record": True, "z_chase_enabled": True, "overlay_enabled": True},
        timeout_s=8.0,
    )
    return {
        "mode": res.get("mode"),
        "look_mode": res.get("look_mode"),
        "active_objective": res.get("active_objective"),
        "auto_record": res.get("auto_record"),
        "z_chase_enabled": res.get("z_chase_enabled"),
    }


def run_test_suite(*, full: bool = False) -> tuple[bool, dict]:
    """Compile all observer/app & script sources and run the deterministic unittest regression suite."""
    app_ok = compileall.compile_dir(str(OBSERVER_DIR / "app"), quiet=1)
    cli_ok = compileall.compile_file(str(OBSERVER_DIR / "scripts" / "ai_director_cli.py"), quiet=1)
    if not (app_ok and cli_ok):
        return (False, {"ok": False, "stage": "py_compile", "app_ok": app_ok, "cli_ok": cli_ok})
    modules = list(FAST_TEST_MODULES)
    if full:
        modules.append("tests.test_vision_pipeline")
    cmd = [_venv_python(), "-m", "unittest", *modules, "-q"]
    proc = subprocess.run(cmd, cwd=str(OBSERVER_DIR), capture_output=True, text=True)
    ok = proc.returncode == 0
    return (
        ok,
        {
            "ok": ok,
            "returncode": proc.returncode,
            "modules": modules,
            "tail": (proc.stdout + "\n" + proc.stderr)[-1200:].strip(),
        },
    )


def _restart_run_py_under_watchdog() -> dict:
    """Stop only `run.py` so `watchdog.py` respawns cleanly; start detached `watchdog.py` if absent."""
    ps_kill = (
        "$procs = Get-CimInstance Win32_Process -Filter \"Name='python.exe'\"; "
        "$killed = @(); "
        "foreach ($p in $procs) { "
        "  if ($p.CommandLine -like '*run.py*' -and $p.CommandLine -notlike '*watchdog.py*') { "
        "    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue; "
        "    $killed += $p.ProcessId "
        "  } "
        "}; "
        "$wd = ($procs | Where-Object { $_.CommandLine -like '*watchdog.py*' }).Count; "
        "Write-Output (\"KILLED=\" + ($killed -join ',') + \";WD=\" + $wd)"
    )
    res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_kill], capture_output=True, text=True)
    out = res.stdout.strip()
    wd_count = 0
    m = re.search(r"WD=(\d+)", out)
    if m:
        wd_count = int(m.group(1))
    spawned_watchdog = False
    if wd_count == 0:
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
        subprocess.Popen(
            [_venv_python(), str(OBSERVER_DIR / "watchdog.py")],
            cwd=str(OBSERVER_DIR),
            creationflags=flags,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        spawned_watchdog = True
    return {"ps_out": out, "spawned_watchdog": spawned_watchdog}


def _poll_and_verify_live(
    *,
    base_url: str = DEFAULT_BASE_URL,
    public_url: str = DEFAULT_PUBLIC_URL,
    qa_dir: Path = DEFAULT_QA_DIR,
    timeout_s: float = 95.0,
) -> tuple[bool, dict]:
    """Wait for `:8000` & `:8001` health, verify darkfield image & hardware axes, and restore autonomous."""
    deadline = time.monotonic() + float(timeout_s)
    last_err = ""
    while time.monotonic() < deadline:
        try:
            cam = _http_json(f"{base_url}/api/camera/status", timeout_s=4.0)
            st = _http_json(f"{base_url}/api/stage/status", timeout_s=4.0)
            vis = _http_json(f"{base_url}/api/vision/status", timeout_s=4.0)
            pub = _http_json(f"{public_url}/api/public/status", timeout_s=4.0)
            axes = st.get("axes") or []
            axes_ok = len(axes) >= 3 and all(bool(ax.get("online")) and int(ax.get("hw_error") or 0) == 0 for ax in axes)
            if cam.get("streaming") and float(cam.get("fps") or 0.0) >= 8.0 and st.get("connected") and int(st.get("online_count") or 0) == 3 and axes_ok and isinstance(pub, dict):
                # Restore 10x Darkfield autonomous first, then verify visual frame
                ens = cmd_ensure_autonomous(base_url=base_url)
                time.sleep(0.8)
                qa_dir.mkdir(parents=True, exist_ok=True)
                snap_bytes = _http_bytes(f"{base_url}/api/camera/snapshot?overlay=0&public_view=1", timeout_s=6.0)
                snap_path = qa_dir / "post_deploy_enh.jpg"
                snap_path.write_bytes(snap_bytes)
                img = cv2.imdecode(np.frombuffer(snap_bytes, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    last_err = "Failed to decode post_deploy_enh.jpg"
                    time.sleep(2.0)
                    continue
                metrics = compute_frame_metrics(img)
                if metrics["max"] < 20:
                    return (False, {"reason": "camera_image_too_dark", "metrics": metrics})
                if str(ens.get("look_mode") or vis.get("look_mode")) == "darkfield" and (metrics["mean"] > 140.0 or metrics["p50"] > 12.0):
                    return (False, {"reason": "darkfield_floor_blowout", "metrics": metrics})
                lr = _http_json(f"{base_url}/api/system/longrun", timeout_s=4.0)
                return (
                    True,
                    {
                        "fps": cam.get("fps"),
                        "online_count": st.get("online_count"),
                        "max_temp_c": st.get("max_temp_c"),
                        "vision": ens,
                        "longrun_enabled": (lr.get("config") or {}).get("enabled"),
                        "post_deploy_path": str(snap_path),
                        "metrics": metrics,
                    },
                )
            last_err = f"Not ready yet: streaming={cam.get('streaming')} fps={cam.get('fps')} online={st.get('online_count')}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(2.5)
    return (False, {"reason": "health_poll_timeout", "last_error": last_err})


def run_safe_deploy(
    message: str,
    *,
    base_url: str = DEFAULT_BASE_URL,
    public_url: str = DEFAULT_PUBLIC_URL,
    repo_dir: Path = REPO_DIR,
    qa_dir: Path = DEFAULT_QA_DIR,
    api_get: Optional[Callable[[str], dict]] = None,
    test_runner: Optional[Callable[[], tuple[bool, dict]]] = None,
    restart_fn: Optional[Callable[[], dict]] = None,
    verify_fn: Optional[Callable[[], tuple[bool, dict]]] = None,
) -> tuple[int, dict]:
    """Commit observer-only code changes after test-suite, restart server, verify live, or auto-revert."""
    get_fn = api_get or (lambda p: _http_json(f"{base_url}{p}", timeout_s=6.0))
    sc = get_fn("/api/scans/status")
    if sc.get("running"):
        return (3, {"deployed": False, "deferred": "scan_running", "active_scan_id": sc.get("active_scan_id")})

    deployable, ignored = _list_deployable_observer_files(repo_dir)
    if not deployable:
        return (0, {"deployed": False, "reason": "no_observer_code_changes", "ignored": ignored})

    run_tests = test_runner or (lambda: run_test_suite(full=False))
    ok_test, test_info = run_tests()
    if not ok_test:
        return (1, {"deployed": False, "reason": "test_suite_failed", "test_info": test_info})

    prev_head = _git_output(["rev-parse", "HEAD"], cwd=repo_dir)
    subprocess.run(["git", "add", "--", *deployable], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", message], cwd=str(repo_dir), check=True)
    new_head = _git_output(["rev-parse", "--short", "HEAD"], cwd=repo_dir)

    restarted = (restart_fn or _restart_run_py_under_watchdog)()
    # Give OS a moment to drop old :8000 socket before polling
    time.sleep(2.5)
    ok_live, live_info = (verify_fn or (lambda: _poll_and_verify_live(base_url=base_url, public_url=public_url, qa_dir=qa_dir)))()
    if ok_live:
        return (
            0,
            {
                "deployed": True,
                "commit": new_head,
                "prev_head": prev_head[:7],
                "files": deployable,
                "restart": restarted,
                "live": live_info,
            },
        )

    # Automatic rollback on failed post-deploy health/visual check
    subprocess.run(["git", "revert", "--no-edit", "HEAD"], cwd=str(repo_dir), check=True)
    (restart_fn or _restart_run_py_under_watchdog)()
    time.sleep(2.5)
    ok_rb, rb_info = (verify_fn or (lambda: _poll_and_verify_live(base_url=base_url, public_url=public_url, qa_dir=qa_dir)))()
    return (
        1,
        {
            "deployed": False,
            "rolled_back": True,
            "failed_commit": new_head,
            "failure": live_info,
            "recovery_ok": ok_rb,
            "recovery_info": rb_info,
        },
    )


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="AutoScope AI Microscope Director CLI")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_la = sub.add_parser("lock-acquire")
    p_la.add_argument("--ttl-min", type=float, default=22.0)

    p_lr = sub.add_parser("lock-release")
    p_lr.add_argument("--force", action="store_true")

    sub.add_parser("status")

    p_ls = sub.add_parser("live-snap")
    p_ls.add_argument("--out-dir", default=str(DEFAULT_QA_DIR))

    p_lv = sub.add_parser("live-video")
    p_lv.add_argument("--duration", type=float, default=4.0)
    p_lv.add_argument("--fps", type=float, default=10.0)
    p_lv.add_argument("--out-dir", default=str(DEFAULT_QA_DIR))

    p_rc = sub.add_parser("recent-clips")
    p_rc.add_argument("--since-hours", type=float, default=2.0)
    p_rc.add_argument("--limit", type=int, default=6)
    p_rc.add_argument("--unaudited-only", action="store_true")
    p_rc.add_argument("--out-dir", default=str(DEFAULT_QA_DIR))

    p_ann = sub.add_parser("annotate")
    p_ann.add_argument("enc_id")
    p_ann.add_argument("--taxon", default=None)
    p_ann.add_argument("--confidence", type=float, default=None)
    p_ann.add_argument("--add-tags", default=None)
    p_ann.add_argument("--remove-tags", default=None)
    p_ann.add_argument("--notes", default=None)
    p_ann.add_argument("--star", default=None)
    p_ann.add_argument("--quarantine-reason", default=None)

    p_reg = sub.add_parser("regrade")
    p_reg.add_argument("--enc-id", default=None)

    sub.add_parser("recalibrate")
    sub.add_parser("ensure-autonomous")

    p_ts = sub.add_parser("test-suite")
    p_ts.add_argument("--full", action="store_true")

    p_sd = sub.add_parser("safe-deploy")
    p_sd.add_argument("--message", required=True)

    args = ap.parse_args(argv)
    base = str(args.base_url).rstrip("/")

    if args.cmd == "lock-acquire":
        ok, info = acquire_lock(ttl_min=args.ttl_min)
        print(json.dumps(info, indent=2))
        return 0 if ok else 2

    if args.cmd == "lock-release":
        print(json.dumps(release_lock(), indent=2))
        return 0

    if args.cmd == "status":
        print(json.dumps(get_status_payload(base_url=base), indent=2))
        return 0

    if args.cmd == "live-snap":
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_b = _http_bytes(f"{base}/api/camera/snapshot?overlay=0&public_view=0", timeout_s=8.0)
        enh_b = _http_bytes(f"{base}/api/camera/snapshot?overlay=0&public_view=1", timeout_s=8.0)
        raw_p = out_dir / "live_raw.jpg"
        enh_p = out_dir / "live_enh.jpg"
        raw_p.write_bytes(raw_b)
        enh_p.write_bytes(enh_b)
        raw_img = cv2.imdecode(np.frombuffer(raw_b, np.uint8), cv2.IMREAD_COLOR)
        enh_img = cv2.imdecode(np.frombuffer(enh_b, np.uint8), cv2.IMREAD_COLOR)
        cam = _http_json(f"{base}/api/camera/status", timeout_s=5.0)
        raw_m = compute_frame_metrics(raw_img)
        enh_m = compute_frame_metrics(enh_img)
        print(
            json.dumps(
                {
                    **enh_m,
                    "raw_mean": raw_m["mean"],
                    "raw_max": raw_m["max"],
                    "fps": cam.get("fps"),
                    "raw_path": str(raw_p),
                    "enh_path": str(enh_p),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "live-video":
        print(json.dumps(capture_live_video(base_url=base, duration_s=args.duration, fps=args.fps, out_dir=Path(args.out_dir)), indent=2))
        return 0

    if args.cmd == "recent-clips":
        print(
            json.dumps(
                cmd_recent_clips(
                    base_url=base,
                    since_hours=args.since_hours,
                    limit=args.limit,
                    unaudited_only=bool(args.unaudited_only),
                    qa_dir=Path(args.out_dir),
                ),
                indent=2,
            )
        )
        return 0

    if args.cmd == "annotate":
        print(
            json.dumps(
                cmd_annotate(
                    args.enc_id,
                    base_url=base,
                    taxon=args.taxon,
                    confidence=args.confidence,
                    add_tags=args.add_tags,
                    remove_tags=args.remove_tags,
                    notes=args.notes,
                    star=args.star,
                    quarantine_reason=args.quarantine_reason,
                ),
                indent=2,
            )
        )
        return 0

    if args.cmd in ("regrade", "recalibrate"):
        if args.cmd == "regrade":
            body = {"enc_id": args.enc_id} if args.enc_id else {}
            res = _http_json(f"{base}/api/encounters/regrade", method="POST", body=body, timeout_s=60.0)
        else:
            res = _http_json(f"{base}/api/encounters/recalibrate", method="POST", body={}, timeout_s=15.0)
        encs = _http_json(f"{base}/api/encounters?limit=250", timeout_s=10.0).get("encounters", [])
        encs.sort(key=lambda e: float(e.get("quality_score") or 0.0), reverse=True)
        top10 = [
            {
                "id": e.get("id"),
                "Q": e.get("quality_score"),
                "U": e.get("uniqueness_score"),
                "duration_s": e.get("duration_s"),
                "taxon": e.get("taxon_label"),
                "tags": e.get("behavior_tags") or [],
            }
            for e in encs[:10]
        ]
        print(json.dumps({"result": res, "top10": top10}, indent=2))
        return 0

    if args.cmd == "ensure-autonomous":
        print(json.dumps(cmd_ensure_autonomous(base_url=base), indent=2))
        return 0

    if args.cmd == "test-suite":
        ok, info = run_test_suite(full=bool(args.full))
        print(json.dumps(info, indent=2))
        return 0 if ok else 1

    if args.cmd == "safe-deploy":
        code, info = run_safe_deploy(args.message, base_url=base)
        print(json.dumps(info, indent=2))
        return code

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
