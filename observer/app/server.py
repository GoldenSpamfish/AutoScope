"""FastAPI server for the Microscope Continuous Observer dashboard & Autonomous Tracker."""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import socket
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.hardware.camera import CameraController, list_cameras
from app.hardware.dynamixel import (
    DynamixelStageController,
    StageConfigError,
    StageConnectionError,
    StageLimitError,
)
from app.hardware.relay import (
    MAX_DURATION_S,
    MIN_DURATION_S,
    RelayBusyError,
    RelayConnectionError,
    RelayRateLimitError,
    SHUR01AController,
    list_serial_ports,
)
from app.vision.autonomy import AutonomyController, VisionMode
from app.vision.photo_capture import PhotoCapturer
from app.vision.stitcher import SlideMosaicScanner

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

relay = SHUR01AController()
stage = DynamixelStageController()
camera = CameraController()
autonomy = AutonomyController(camera=camera, stage=stage, relay=relay)
scanner = SlideMosaicScanner(camera=camera, stage=stage, autonomy=autonomy)
autonomy.attach_scanner(scanner)
photo_capturer = PhotoCapturer(camera=camera, stage=stage, autonomy=autonomy)

# Seed live mobile tracker with latest completed full-slide 3D tilt-plane gradient (if available)
try:
    for _sc_m in scanner.list_scans(limit=6):
        _pl = (_sc_m.get("focus_surface") or {}).get("plane")
        if _sc_m.get("status") == "DONE" and isinstance(_pl, list) and len(_pl) >= 2:
            autonomy.set_slide_tilt_plane(float(_pl[0]), float(_pl[1]))
            break
except Exception:
    pass


def _shutdown_all() -> None:
    scanner.abort()
    autonomy.shutdown()
    relay.shutdown()
    stage.shutdown()
    camera.shutdown()


atexit.register(_shutdown_all)


# ------------------------------------------------------------------
# Request Models
# ------------------------------------------------------------------
class ClearRequest(BaseModel):
    seconds: float = Field(
        ...,
        ge=MIN_DURATION_S,
        le=MAX_DURATION_S,
        description="Duration in seconds to run the peristaltic pump relay.",
    )


class ConnectRequest(BaseModel):
    port: Optional[str] = Field(
        default=None,
        description="COM port (e.g. COM6). Omit to auto-detect.",
    )


class StageConnectRequest(BaseModel):
    port: Optional[str] = Field(default=None, description="U2D2 COM port. Omit to auto-detect FTDI.")
    baudrate: Optional[int] = Field(default=None, description="Optional baud override. Omit for auto 1 Mbps + 57600 upgrade.")


class StageMoveRequest(BaseModel):
    axis: str = Field(..., description="Axis name: X, Y, or Z.")
    target_deg: float = Field(..., description="Absolute target position in degrees.")


class StageJogRequest(BaseModel):
    axis: str = Field(..., description="Axis name: X, Y, or Z.")
    delta_deg: float = Field(..., description="Relative jog delta in degrees.")


class StageHoldJogRequest(BaseModel):
    axis: str = Field(..., description="Axis name: X, Y, or Z.")
    direction: Literal[-1, 1] = Field(..., description="-1 or +1.")
    speed: Literal["fine", "normal", "fast"] = Field(default="normal")
    ttl_s: float = Field(default=0.45, ge=0.2, le=1.5)


class StageCrashGuardRequest(BaseModel):
    enabled: Optional[bool] = None
    load_threshold_pct: Optional[float] = Field(default=None, ge=15.0, le=85.0)
    pwm_cap: Optional[int] = Field(default=None, ge=180, le=885)


class StageSeekStopRequest(BaseModel):
    axis: str = Field(..., description="Axis name: X, Y, or Z.")
    direction: Literal[-1, 1] = Field(..., description="-1 for MIN stop, +1 for MAX stop.")
    auto_set_limit: bool = True
    timeout_s: float = Field(default=25.0, ge=3.0, le=60.0)


class StageAxisOptionalRequest(BaseModel):
    axis: Optional[str] = Field(default=None, description="Axis name (X, Y, Z) or omit for all axes.")


class StageAxisRequest(BaseModel):
    axis: str = Field(..., description="Axis name: X, Y, or Z.")


class StageStopRequest(BaseModel):
    release_torque: bool = Field(default=False, description="If true, also disable torque (E-Stop).")


class StageTorqueRequest(BaseModel):
    axis: Optional[str] = Field(default=None, description="Axis name (X, Y, Z) or omit for all axes.")
    enable: bool = Field(..., description="True to enable torque, False to freewheel.")


class StageLimitRequest(BaseModel):
    axis: str = Field(..., description="Axis name: X, Y, or Z.")
    bound: Literal["min", "max", "clear", "clear_min", "clear_max"] = Field(..., description="Soft limit action.")


class StageConfigRequest(BaseModel):
    axis: str = Field(..., description="Axis name: X, Y, or Z.")
    servo_id: Optional[int] = Field(default=None, ge=0, le=252)
    gear_ratio: Optional[float] = Field(default=None, gt=0, le=100)
    invert: Optional[bool] = Field(default=None)
    profile_velocity: Optional[int] = Field(default=None, ge=1, le=32767)
    profile_acceleration: Optional[int] = Field(default=None, ge=1, le=32767)
    backlash_ticks: Optional[int] = Field(default=None, ge=0, le=4096)


class StageOptimizeBusRequest(BaseModel):
    baudrate: int = Field(default=1000000, description="Target Dynamixel baud rate (e.g. 1000000).")


class StageZBoundRequest(BaseModel):
    bound: Literal["floor", "ceiling", "clear"] = Field(..., description="Z fluid-channel bound.")


class StageCalibrationRequest(BaseModel):
    active_objective: Optional[Literal["4x", "10x", "40x", "100x"]] = None
    um_per_px: Optional[float] = Field(default=None, gt=0.01, le=50.0)
    deg_per_px_matrix: Optional[list[list[float]]] = None
    z_floor_deg: Optional[float] = None
    z_ceiling_deg: Optional[float] = None
    calibrated: Optional[bool] = None


class ObjectiveSwitchRequest(BaseModel):
    objective: Literal["4x", "10x", "40x", "100x"]
    approach_focus: bool = False
    apply_parcentric: bool = False


class ObjectiveMemorizeFocusRequest(BaseModel):
    include_parcentric_xy: bool = False


class ObjectiveXYBoundRequest(BaseModel):
    bound: Literal["x_min", "x_max", "y_min", "y_max", "clear"]


class ObjectiveZSignRequest(BaseModel):
    sign: Literal[-1, 1]


class StageScanRequest(BaseModel):
    max_id: int = Field(default=20, ge=1, le=252)
    scan_all_bauds: bool = Field(default=False)


class StageBlinkRequest(BaseModel):
    servo_id: int = Field(..., ge=0, le=252)
    flashes: int = Field(default=3, ge=1, le=5)


class StageAssignIdRequest(BaseModel):
    current_id: int = Field(..., ge=0, le=252)
    new_id: int = Field(..., ge=1, le=252)
    target_axis: Optional[str] = Field(default=None, description="Optional axis (X, Y, Z) to bind new_id.")


class CameraStartRequest(BaseModel):
    index: Optional[int] = Field(
        default=None,
        description="Camera index. Omit to auto-select external USB microscope camera.",
    )
    width: Optional[int] = Field(default=1920, ge=160, le=3840)
    height: Optional[int] = Field(default=1080, ge=120, le=2160)


class VisionModeRequest(BaseModel):
    mode: VisionMode = Field(..., description="off | observe | track_dry_run | track_live | autonomous")
    auto_record: Optional[bool] = None
    z_chase_enabled: Optional[bool] = None
    overlay_enabled: Optional[bool] = None


class VisionLockRequest(BaseModel):
    track_id: Optional[int] = Field(default=None, description="Track ID to lock, or null to unlock.")


class VisionCalibrateXYRequest(BaseModel):
    test_step_deg: float = Field(default=4.0, gt=0.2, le=45.0)


class VisionDiscoverObjectiveRequest(BaseModel):
    ref_objective: Literal["4x", "10x", "40x", "100x"] = Field(
        default="10x",
        description="Reference objective whose memorized parfocal_z_deg anchors the hard geometric ceiling.",
    )
    hard_ceiling_offset_deg: float = Field(
        default=350.0,
        ge=0.0,
        le=3000.0,
        description="Maximum safe travel past ref_objective parfocal Z in the z_up_sign (toward-lens) direction.",
    )
    hard_ceiling_z_deg: Optional[float] = Field(
        default=None,
        ge=-100000.0,
        le=100000.0,
        description="Optional explicit absolute hard ceiling Z (deg); overrides ref_objective + offset when provided.",
    )
    check_below_deg: float = Field(
        default=0.0,
        ge=0.0,
        le=2000.0,
        description="Optional zero-risk away-from-lens check distance (deg) before crawling toward the lens.",
    )
    coarse_step_deg: Optional[float] = Field(default=None, ge=10.0, le=500.0)
    fine_step_deg: Optional[float] = Field(default=None, ge=4.0, le=150.0)
    ultra_fine: bool = Field(
        default=True,
        description="Run ultra-fine wall peak extraction inside the discovered bright/structured band.",
    )
    ultra_fine_step_deg: Optional[float] = Field(default=None, ge=2.0, le=50.0)
    min_wall_sep_deg: Optional[float] = Field(default=None, ge=10.0, le=300.0)
    max_fine_span_deg: Optional[float] = Field(default=None, ge=40.0, le=2000.0)
    max_load_pct: float = Field(
        default=14.0,
        ge=5.0,
        le=25.0,
        description="Real-time servo load abort threshold (%). Exceeding triggers immediate safety retract.",
    )
    goal_pwm: int = Field(
        default=190,
        ge=120,
        le=200,
        description="Low-torque XL430 Goal PWM cap during discovery crawl (strictly <= 200).",
    )
    safety_retract_deg: float = Field(
        default=220.0,
        ge=40.0,
        le=2000.0,
        description="Distance (deg) to retract away from lens (-z_up_sign) on load spike or crash guard trip.",
    )
    apply_limits: bool = Field(
        default=True,
        description="Atomically persist conservative z_min_deg, z_max_deg, z_ceiling_deg, and parfocal_z_deg.",
    )
    seed_xy_matrix: bool = Field(
        default=True,
        description="Seed initial deg_per_px_matrix scaled from calibrated reference objective if target is uncalibrated.",
    )
    force_seed_xy_matrix: bool = Field(
        default=False,
        description="Overwrite an already calibrated=True deg_per_px_matrix when seeding from reference magnification ratio.",
    )


class VisionHoldFocusRequest(BaseModel):
    enabled: bool


class VisionEnhanceRequest(BaseModel):
    enabled: bool


class VisionOpticsRequest(BaseModel):
    look_mode: Optional[Literal["raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg"]] = None
    digital_zoom: Optional[Literal["1.0", "1.5", "2.0", "2.5", "auto"]] = None


class ObjectiveClearanceRequest(BaseModel):
    z_swap_retract_deg: Optional[float] = Field(default=None, ge=-100000.0, le=100000.0)
    swap_drop_delta_deg: Optional[float] = Field(default=None, gt=0.0, le=30000.0)
    clear_absolute: bool = False
    x_swap_min_deg: Optional[float] = Field(default=None, ge=-100000.0, le=100000.0)
    clear_x_min: bool = False
    use_current_x: bool = False


class SlideScanStartRequest(BaseModel):
    cols: int = Field(default=4, ge=1, le=60)
    rows: int = Field(default=3, ge=1, le=60)
    overlap: float = Field(default=0.22, ge=0.10, le=0.40)
    autofocus_mode: Literal["off", "tilt3", "fly", "fly_fast", "fast", "edf3"] = "fast"
    scope: Literal["local", "full_slide"] = "local"
    look_mode: Optional[Literal["raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg"]] = None


class SlideScanGotoRequest(BaseModel):
    norm_x: float = Field(..., ge=0.0, le=1.0)
    norm_y: float = Field(..., ge=0.0, le=1.0)
    move_z: bool = True


class SlideScanSpecimenRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=64)
    norm_x: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    norm_y: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    x_deg: Optional[float] = None
    y_deg: Optional[float] = None
    z_deg: Optional[float] = None
    group: str = Field(default="confirmed_id", max_length=32)
    size_um: float = Field(default=0.0, ge=0.0, le=2000.0)
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    verified: bool = True
    notes: str = Field(default="", max_length=180)


class VisionUserRoiRequest(BaseModel):
    x: int = Field(..., ge=0)
    y: int = Field(..., ge=0)
    w: int = Field(..., ge=8)
    h: int = Field(..., ge=8)
    label: str = Field(default="", max_length=48)
    auto_focus: bool = True
    norm_x: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    norm_y: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    norm_w: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    norm_h: Optional[float] = Field(default=None, gt=0.0, le=1.0)


class VisionUserRoiLabelRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=48)


class VisionMissionRequest(BaseModel):
    preset: Optional[Literal["habitat", "balanced", "macro_hunter", "group_action", "species_hunter", "z_layer_patrol", "cinema_follow", "macro_40x"]] = None
    target_pref: Optional[Literal["balanced", "big_fast", "groups", "diversity"]] = None
    z_strategy: Optional[Literal["hold_plane", "dive_oof", "cycle_planes", "full_band", "habitat_planes"]] = None
    search_pace: Optional[Literal["linger", "balanced", "rapid"]] = None
    min_size_um: Optional[float] = Field(default=None, ge=4.0, le=150.0)
    max_chase_s: Optional[float] = Field(default=None, ge=15.0, le=240.0)
    camp_xy: Optional[bool] = None
    mode: Optional[VisionMode] = None
    auto_record: Optional[bool] = None
    z_chase_enabled: Optional[bool] = None


class VisionDiveRequest(BaseModel):
    track_id: Optional[int] = None


class VisionZJumpRequest(BaseModel):
    target_z: float
    polish: bool = False


class VisionClickFocusRequest(BaseModel):
    norm_x: float = Field(..., ge=0.0, le=1.0)
    norm_y: float = Field(..., ge=0.0, le=1.0)
    auto_focus: bool = True
    track_xy: bool = True


class VisionPanRequest(BaseModel):
    dx_norm: float = Field(..., ge=-1.5, le=1.5)
    dy_norm: float = Field(..., ge=-1.5, le=1.5)
    backlash_comp: bool = True
    stream: bool = False


class CaptureTripodRequest(BaseModel):
    duration_s: float = Field(default=6.5, ge=2.8, le=16.0)
    preroll_s: float = Field(default=1.2, ge=0.0, le=2.5)
    look_mode: Optional[str] = Field(default="darkfield")


class VisionMacroRevealRequest(BaseModel):
    pan_dx_deg: float = Field(default=0.0, ge=-120.0, le=120.0)
    pan_dy_deg: float = Field(default=0.0, ge=-120.0, le=120.0)
    z_sweep_deg: float = Field(default=0.0, ge=-240.0, le=240.0)
    centered: bool = Field(default=True)
    duration_s: float = Field(default=8.0, ge=3.0, le=25.0)
    settle_s: float = Field(default=0.8, ge=0.0, le=5.0)
    pan_vel: int = Field(default=8, ge=4, le=24)
    look_mode: Optional[Literal["raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg"]] = None
    label: Optional[str] = Field(default=None, max_length=80)
    return_to_start: bool = Field(default=True)


class VisionSpiralAcquireRequest(BaseModel):
    target_x_deg: Optional[float] = None
    target_y_deg: Optional[float] = None
    target_z_deg: Optional[float] = None
    rings: int = Field(default=2, ge=1, le=4)
    step_x_deg: Optional[float] = Field(default=None, gt=0.05, le=45.0)
    step_y_deg: Optional[float] = Field(default=None, gt=0.05, le=45.0)
    z_search_half_span_deg: float = Field(default=24.0, ge=0.0, le=180.0)
    min_dark_px: int = Field(default=8000, ge=0, le=2_000_000)
    min_area_px: int = Field(default=16000, ge=0, le=4_000_000)
    min_sharp_norm: float = Field(default=35.0, ge=0.0, le=5000.0)
    center_target: bool = Field(default=True)


class EncounterAnnotateRequest(BaseModel):
    taxon_label: Optional[str] = None
    taxon_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    behavior_tags: Optional[list[str]] = None
    agent_notes: Optional[str] = None


class EncounterStarRequest(BaseModel):
    starred: bool


class EncounterPruneRequest(BaseModel):
    min_duration_s: float = Field(default=2.5, ge=0.0, le=60.0)
    min_peak_focus: float = Field(default=140.0, ge=0.0, le=5000.0)


class EncounterRegradeRequest(BaseModel):
    enc_id: Optional[str] = Field(default=None, description="Optional encounter ID to re-grade; omit to re-grade all.")
    enc_ids: Optional[list[str]] = Field(
        default=None,
        description="Optional list of encounter IDs to re-grade incrementally (avoids re-decoding old clips).",
    )


class AgentControlRequest(BaseModel):
    active: bool
    task: str = Field(default="", max_length=80)


class AgentDirectiveRequest(BaseModel):
    hold_current_target: Optional[bool] = None
    skip_current: bool = False
    note: Optional[str] = None
    taxon_label: Optional[str] = None
    behavior_tags: Optional[list[str]] = None


class ZDivePhotoRequest(BaseModel):
    span_deg: float = Field(default=18.0, ge=4.0, le=48.0)
    look_mode: Optional[Literal["raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg"]] = None
    roi_norm: Optional[list[float]] = None
    note: str = Field(default="", max_length=200)
    return_to_best: bool = True


class LongRunConfigRequest(BaseModel):
    enabled: Optional[bool] = None
    pump_pulse_s: Optional[float] = Field(default=None, ge=0.5, le=9.5)
    pump_idle_min: Optional[float] = Field(default=None, ge=15.0, le=360.0)
    pump_max_per_day: Optional[int] = Field(default=None, ge=0, le=24)
    thermal_pause_c: Optional[float] = Field(default=None, ge=45.0, le=68.0)
    thermal_resume_c: Optional[float] = Field(default=None, ge=35.0, le=58.0)
    auto_map_enabled: Optional[bool] = None
    auto_map_interval_h: Optional[float] = Field(default=None, ge=4.0, le=168.0)
    auto_prune_enabled: Optional[bool] = None
    auto_prune_max_q: Optional[float] = Field(default=None, ge=10.0, le=70.0)
    auto_prune_interval_h: Optional[float] = Field(default=None, ge=2.0, le=72.0)
    min_free_disk_gb: Optional[float] = Field(default=None, ge=2.0, le=200.0)
    self_tune_enabled: Optional[bool] = None
    self_tune_interval_h: Optional[float] = Field(default=None, ge=1.0, le=48.0)
    target_objective: Optional[Literal["4x", "10x", "40x", "100x"]] = None
    target_look_mode: Optional[Literal["raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg"]] = None
    target_preset: Optional[str] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        relay.connect()
    except RelayConnectionError:
        pass
    try:
        relay_port = relay.get_status().get("port")
        stage.connect(exclude_port=relay_port)
    except StageConnectionError:
        pass
    try:
        camera.start()
    except Exception:
        pass
    prewarm_task: Optional[asyncio.Task] = None
    autoresume_task: Optional[asyncio.Task] = None

    async def _delayed_prewarm() -> None:
        try:
            await asyncio.sleep(12.0)
            await asyncio.to_thread(autonomy.catalog.prewarm_web_videos, 500)
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def _delayed_longrun_autoresume() -> None:
        try:
            await asyncio.sleep(10.0)
            lr = autonomy.get_longrun_status()
            cfg = lr.get("config") or {}
            if not cfg.get("enabled"):
                return
            st_cur = stage.get_status()
            cam_cur = camera.get_status()
            if (not st_cur.get("connected")) or int(st_cur.get("online_count", 0)) != 3 or (not cam_cur.get("streaming")):
                autonomy._log("warn", "Long-run auto-resume deferred: hardware/camera not ready")
                return
            cal = stage.get_calibration()
            retract_z = cal.get("z_swap_retract_deg")
            z_up_sign = int(cal.get("z_up_sign") or 1)
            z_ax = next((a for a in (st_cur.get("axes") or []) if a.get("name") == "Z"), None)
            if retract_z is not None and z_ax is not None and z_ax.get("position_deg") is not None:
                if (float(z_ax["position_deg"]) - float(retract_z)) * z_up_sign <= 250.0:
                    autonomy._log("warn", "Long-run auto-resume blocked: stage Z is still retracted for lens swap")
                    return
            obj_now = str(cal.get("active_objective") or "").strip().lower()
            tgt_obj = str(cfg.get("target_objective") or "").strip().lower()
            if tgt_obj and obj_now != tgt_obj:
                autonomy._log("warn", f"Long-run auto-resume deferred: active_objective={obj_now} != target={tgt_obj}")
                return
            await asyncio.to_thread(
                autonomy.set_optics_display,
                look_mode=str(cfg.get("target_look_mode") or "darkfield"),
                digital_zoom="1.0",
            )
            await asyncio.to_thread(
                autonomy.set_mission,
                preset=str(cfg.get("target_preset") or "habitat"),
                mode="autonomous",
                auto_record=True,
                z_chase_enabled=True,
            )
            autonomy._log("ok", f"Long-run auto-resumed {obj_now} ({cfg.get('target_look_mode')}) autonomous hunting")
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            autonomy._log("warn", f"Long-run auto-resume error: {exc}")

    prewarm_task = asyncio.create_task(_delayed_prewarm())
    autoresume_task = asyncio.create_task(_delayed_longrun_autoresume())
    try:
        yield
    finally:
        if prewarm_task is not None:
            prewarm_task.cancel()
        if autoresume_task is not None:
            autoresume_task.cancel()
        _shutdown_all()


app = FastAPI(
    title="Microscope Continuous Observer",
    version="0.4.0",
    lifespan=lifespan,
)

LOCAL_CLIENT_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}
PROXY_FORWARD_HEADERS = (
    "x-forwarded-for",
    "x-forwarded-host",
    "cf-connecting-ip",
    "cf-ray",
    "forwarded",
    "true-client-ip",
    "x-real-ip",
)
PUBLIC_SAFE_GET_PREFIXES = (
    "/static/",
    "/api/viewer/mode",
    "/api/public/",
    "/api/events",
    "/api/camera/stream",
    "/api/camera/status",
    "/api/camera/snapshot",
    "/api/encounters",
    "/api/photos",
    "/api/scans/status",
    "/api/scans/",
)
_public_stream_viewers = 0


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def _host_header_is_local(host_hdr: str) -> bool:
    if not host_hdr:
        return True
    h = host_hdr.strip().lower()
    if h.startswith("[::1]"):
        return True
    hostname = h.split(":", 1)[0]
    return hostname in LOCAL_CLIENT_HOSTS


def _is_local_client(request: Request) -> bool:
    if os.environ.get("AUTOSCOPE_PUBLIC_ONLY", "").strip().lower() in ("1", "true", "yes"):
        return False
    headers = getattr(request, "headers", None)
    if headers is not None:
        for hdr in PROXY_FORWARD_HEADERS:
            if headers.get(hdr):
                return False
        host_hdr = headers.get("host", "")
        if host_hdr and not _host_header_is_local(host_hdr):
            return False
    host = request.client.host if request.client else ""
    if host in LOCAL_CLIENT_HOSTS:
        return True
    if host.startswith("::ffff:127."):
        return True
    return False


def _is_public_safe_path(path: str) -> bool:
    if path in ("/", "/live", "/public", "/favicon.ico"):
        return True
    if path.startswith("/api/scans/") and not (
        path == "/api/scans/status"
        or path.endswith("/image")
        or path.endswith("/specimens")
        or path.endswith("/specimen-crop")
    ):
        return False
    return any(path == p or path.startswith(p) for p in PUBLIC_SAFE_GET_PREFIXES)


def _sanitize_encounter_public(enc: dict) -> dict:
    clean = dict(enc)
    for k in ("video_path", "best_frame_path", "best_crop_path", "telemetry_path"):
        clean.pop(k, None)
    return clean


def _public_state_snapshot() -> dict:
    cam_st = camera.get_status()
    v_st = autonomy.get_status()
    st_cal = stage.get_calibration()
    raw_tracks = v_st.get("tracks") or []
    safe_tracks = [
        {
            "taxon_label": t.get("taxon_label", "Micro-Organism"),
            "equiv_diam_um": round(float(t.get("equiv_diam_um") or 0.0), 1),
            "speed_um_s": round(float(t.get("speed_um_s") or 0.0), 1),
            "confidence": round(float(t.get("confidence") or 0.0), 2),
        }
        for t in raw_tracks[:12]
        if not t.get("is_static_bg")
    ]
    return {
        "camera": {
            "streaming": bool(cam_st.get("streaming")),
            "width": int(cam_st.get("width") or 0),
            "height": int(cam_st.get("height") or 0),
            "fps": round(float(cam_st.get("fps") or 0.0), 1),
        },
        "vision": {
            "mode": v_st.get("mode", "off"),
            "auto_state": v_st.get("auto_state", ""),
            "active_objective": v_st.get("active_objective") or st_cal.get("active_objective", "10x"),
            "look_mode": v_st.get("look_mode", "darkfield"),
            "recording": bool(v_st.get("recording")),
            "track_count": len(safe_tracks),
            "tracks": safe_tracks,
            "vision_fps": round(float(v_st.get("vision_fps") or 0.0), 1),
            "ai_active": bool((v_st.get("ai_control") or {}).get("active")),
        },
        "stage": {
            "calibration": {"active_objective": st_cal.get("active_objective", "10x")},
        },
        "scan_running": scanner.is_running,
        "viewers": max(1, _public_stream_viewers),
    }


@app.middleware("http")
async def enforce_lan_readonly_middleware(request: Request, call_next):
    """Allow full microscope control only from direct localhost; enforce strict read-only sandbox for LAN & internet."""
    if not _is_local_client(request):
        if request.method.upper() not in ("GET", "HEAD", "OPTIONS"):
            return JSONResponse(
                status_code=403,
                content={"detail": "Read-only public viewer mode: hardware & editing commands are restricted to localhost."},
            )
        if not _is_public_safe_path(request.url.path):
            return JSONResponse(
                status_code=403,
                content={"detail": "Endpoint restricted to local operator workstation."},
            )
    return await call_next(request)


@app.get("/api/viewer/mode")
async def get_viewer_mode(request: Request) -> dict:
    is_local = _is_local_client(request)
    lan_ip = _detect_lan_ip()
    port = request.url.port or 8000
    return {
        "read_only": not is_local,
        "is_local": is_local,
        "client_host": request.client.host if (is_local and request.client) else "",
        "lan_ip": lan_ip if is_local else "",
        "lan_url": f"http://{lan_ip}:{port}/" if is_local else "",
        "public_preview_url": f"http://127.0.0.1:{port}/live" if is_local else "",
    }


@app.get("/api/public/status")
async def get_public_status() -> dict:
    """Lightweight, sanitized public microscope status for internet/mobile viewers."""
    return _public_state_snapshot()


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index(request: Request) -> FileResponse:
    public_page = STATIC_DIR / "public.html"
    hdrs = {"Cache-Control": "no-cache, must-revalidate"}
    if (not _is_local_client(request)) and public_page.exists():
        return FileResponse(public_page, headers=hdrs)
    return FileResponse(STATIC_DIR / "index.html", headers=hdrs)


@app.get("/live", include_in_schema=False)
@app.get("/public", include_in_schema=False)
async def public_showcase() -> FileResponse:
    """Clean mobile-first pale-green & obsidian public live viewer (previewable locally at /live)."""
    public_page = STATIC_DIR / "public.html"
    hdrs = {"Cache-Control": "no-cache, must-revalidate"}
    if public_page.exists():
        return FileResponse(public_page, headers=hdrs)
    return FileResponse(STATIC_DIR / "index.html", headers=hdrs)


# ------------------------------------------------------------------
# Fluidics / Relay Endpoints
# ------------------------------------------------------------------
@app.get("/api/ports")
async def get_ports() -> dict:
    return {"ports": list_serial_ports()}


@app.get("/api/pump/status")
async def get_pump_status() -> dict:
    return relay.get_status()


@app.post("/api/pump/connect")
async def connect_pump(body: ConnectRequest) -> dict:
    try:
        return await asyncio.to_thread(relay.connect, body.port)
    except RelayConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/pump/disconnect")
async def disconnect_pump() -> dict:
    return await asyncio.to_thread(relay.disconnect)


@app.post("/api/pump/clear")
async def start_slide_clear(body: ClearRequest) -> dict:
    try:
        return await asyncio.to_thread(relay.start_slide_clear, body.seconds)
    except RelayBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RelayRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RelayConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/pump/stop")
async def stop_pump() -> dict:
    return await asyncio.to_thread(relay.stop)


# ------------------------------------------------------------------
# Dynamixel XL430 Stage & Focus Endpoints
# ------------------------------------------------------------------
@app.get("/api/stage/status")
async def get_stage_status() -> dict:
    return stage.get_status()


@app.post("/api/stage/connect")
async def connect_stage(body: StageConnectRequest) -> dict:
    try:
        relay_port = relay.get_status().get("port") if relay.get_status().get("connected") else None
        return await asyncio.to_thread(stage.connect, body.port, body.baudrate, relay_port)
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/disconnect")
async def disconnect_stage() -> dict:
    if autonomy.get_status()["mode"] in ("track_live", "autonomous"):
        autonomy.set_mode("observe")
    return await asyncio.to_thread(stage.disconnect)


@app.post("/api/stage/move")
async def move_stage(body: StageMoveRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.move_abs, body.axis, body.target_deg)
    except (StageLimitError, StageConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/jog")
async def jog_stage(body: StageJogRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.jog, body.axis, body.delta_deg)
    except (StageLimitError, StageConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/jog-hold")
async def hold_jog_stage(body: StageHoldJogRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.hold_jog, body.axis, body.direction, body.speed, body.ttl_s)
    except (StageLimitError, StageConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/jog-stop")
async def stop_hold_jog_stage(body: StageAxisOptionalRequest) -> dict:
    return await asyncio.to_thread(stage.stop_hold_jog, body.axis)


@app.post("/api/stage/crash-guard")
async def update_stage_crash_guard(body: StageCrashGuardRequest) -> dict:
    return await asyncio.to_thread(
        stage.set_crash_guard,
        body.enabled,
        body.load_threshold_pct,
        body.pwm_cap,
    )


@app.post("/api/stage/seek-stop")
async def seek_stage_stop(body: StageSeekStopRequest) -> dict:
    try:
        return await asyncio.to_thread(
            stage.seek_stop,
            body.axis,
            body.direction,
            body.auto_set_limit,
            body.timeout_s,
        )
    except (StageLimitError, StageConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/auto-range")
async def auto_range_stage_axis(body: StageAxisRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.auto_home_axis_range, body.axis)
    except (StageLimitError, StageConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/home")
async def home_stage(body: StageAxisOptionalRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.go_home, body.axis)
    except (StageLimitError, StageConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/stop")
async def stop_stage(body: StageStopRequest) -> dict:
    # Safety interlock: E-Stop immediately disengages AI control, scans, live servoing & hold-focus
    scanner.abort()
    autonomy.set_ai_control(False)
    if autonomy.get_status()["mode"] in ("track_live", "autonomous"):
        autonomy.set_mode("observe")
    if autonomy.get_status().get("focus", {}).get("hold_enabled"):
        autonomy.set_hold_focus(False)
    return await asyncio.to_thread(stage.stop_all, body.release_torque)


@app.post("/api/stage/torque")
async def torque_stage(body: StageTorqueRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.set_torque, body.axis, body.enable)
    except StageConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/zero")
async def zero_stage(body: StageAxisRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.set_zero, body.axis)
    except StageConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/limit")
async def limit_stage(body: StageLimitRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.set_limit, body.axis, body.bound)
    except (StageLimitError, StageConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/config")
async def config_stage(body: StageConfigRequest) -> dict:
    try:
        return await asyncio.to_thread(
            stage.update_axis_config,
            body.axis,
            body.servo_id,
            body.gear_ratio,
            body.invert,
            body.profile_velocity,
            body.profile_acceleration,
            body.backlash_ticks,
        )
    except StageConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/optimize-bus")
async def optimize_stage_bus(body: StageOptimizeBusRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.optimize_bus_speed, body.baudrate)
    except StageConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/z-bound")
async def set_stage_z_bound(body: StageZBoundRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.set_z_channel_bound, body.bound)
    except StageConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/calibration")
async def update_stage_calibration(body: StageCalibrationRequest) -> dict:
    try:
        cal = await asyncio.to_thread(
            stage.update_calibration,
            body.active_objective,
            body.um_per_px,
            body.deg_per_px_matrix,
            body.z_floor_deg,
            body.z_ceiling_deg,
            body.calibrated,
        )
        return {"calibration": cal, "status": stage.get_status()}
    except StageConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/stage/objective/switch")
async def switch_stage_objective(body: ObjectiveSwitchRequest) -> dict:
    try:
        return await asyncio.to_thread(
            stage.switch_objective,
            body.objective,
            body.approach_focus,
            body.apply_parcentric,
        )
    except (StageLimitError, StageConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/objective/memorize-focus")
async def memorize_stage_objective_focus(body: ObjectiveMemorizeFocusRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.memorize_objective_focus, body.include_parcentric_xy)
    except StageConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/objective/xy-bound")
async def set_stage_objective_xy_bound(body: ObjectiveXYBoundRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.set_objective_xy_bound, body.bound)
    except StageConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/objective/retract-swap")
async def retract_stage_for_swap() -> dict:
    try:
        if autonomy.get_status()["mode"] in ("track_live", "autonomous"):
            autonomy.set_mode("observe")
        return await asyncio.to_thread(stage.retract_for_lens_swap)
    except (StageLimitError, StageConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/objective/set-swap-height")
async def set_stage_swap_height() -> dict:
    try:
        return await asyncio.to_thread(stage.set_swap_retract_here)
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/objective/clearance")
async def set_stage_swap_clearance(body: ObjectiveClearanceRequest) -> dict:
    try:
        return await asyncio.to_thread(
            stage.set_swap_clearance,
            body.z_swap_retract_deg,
            body.swap_drop_delta_deg,
            body.clear_absolute,
            body.x_swap_min_deg,
            body.clear_x_min,
            body.use_current_x,
        )
    except StageConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/objective/z-sign")
async def set_stage_z_sign(body: ObjectiveZSignRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.set_z_up_sign, body.sign)
    except StageConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/stage/reboot")
async def reboot_stage_axis(body: StageAxisRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.reboot_axis, body.axis)
    except StageConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/scan")
async def scan_stage_bus(body: StageScanRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.scan_bus, body.max_id, body.scan_all_bauds)
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/blink")
async def blink_stage_servo(body: StageBlinkRequest) -> dict:
    try:
        return await asyncio.to_thread(stage.blink_led, body.servo_id, body.flashes)
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/stage/assign-id")
async def assign_stage_id(body: StageAssignIdRequest) -> dict:
    try:
        return await asyncio.to_thread(
            stage.assign_servo_id,
            body.current_id,
            body.new_id,
            body.target_axis,
        )
    except StageConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ------------------------------------------------------------------
# Autonomous Vision, Tracking, Calibration & Encounter Endpoints
# ------------------------------------------------------------------
@app.get("/api/vision/status")
async def get_vision_status() -> dict:
    return autonomy.get_status()


@app.post("/api/vision/mode")
async def set_vision_mode(body: VisionModeRequest) -> dict:
    return await asyncio.to_thread(
        autonomy.set_mode,
        body.mode,
        body.auto_record,
        body.z_chase_enabled,
        body.overlay_enabled,
    )


@app.post("/api/vision/lock")
async def lock_vision_target(body: VisionLockRequest) -> dict:
    return await asyncio.to_thread(autonomy.lock_target, body.track_id)


@app.post("/api/vision/calibrate-xy")
async def calibrate_vision_xy(body: VisionCalibrateXYRequest) -> dict:
    try:
        return await asyncio.to_thread(autonomy.run_xy_calibration, body.test_step_deg)
    except (RuntimeError, StageConnectionError, StageLimitError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vision/quick-focus")
async def run_quick_focus(
    span_deg: Optional[float] = Query(default=None, ge=20.0, le=5000.0),
    full_range: bool = Query(default=False),
) -> dict:
    try:
        return await asyncio.to_thread(autonomy.quick_focus, 36, span_deg, full_range)
    except (RuntimeError, StageConnectionError, StageLimitError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vision/bio-plane")
async def run_find_bio_plane() -> dict:
    try:
        return await asyncio.to_thread(autonomy.find_bio_plane, 38)
    except (RuntimeError, StageConnectionError, StageLimitError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vision/discover-objective")
async def discover_objective_planes(
    body: VisionDiscoverObjectiveRequest = VisionDiscoverObjectiveRequest(),
) -> dict:
    try:
        return await asyncio.to_thread(
            autonomy.discover_objective_planes,
            body.ref_objective,
            body.hard_ceiling_offset_deg,
            body.hard_ceiling_z_deg,
            body.check_below_deg,
            body.coarse_step_deg,
            body.fine_step_deg,
            body.ultra_fine,
            body.ultra_fine_step_deg,
            body.min_wall_sep_deg,
            body.max_fine_span_deg,
            body.max_load_pct,
            body.goal_pwm,
            body.safety_retract_deg,
            body.apply_limits,
            body.seed_xy_matrix,
            body.force_seed_xy_matrix,
        )
    except (StageLimitError, StageConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (RuntimeError, StageConnectionError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vision/mission")
async def update_vision_mission(body: VisionMissionRequest) -> dict:
    return await asyncio.to_thread(
        autonomy.set_mission,
        body.preset,
        body.target_pref,
        body.z_strategy,
        body.search_pace,
        body.min_size_um,
        body.max_chase_s,
        body.mode,
        body.auto_record,
        body.z_chase_enabled,
        body.camp_xy,
    )


@app.post("/api/vision/dive")
async def dive_to_organism(body: VisionDiveRequest) -> dict:
    try:
        return await asyncio.to_thread(autonomy.dive_to_track, body.track_id)
    except (RuntimeError, StageConnectionError, StageLimitError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vision/z-jump")
async def jump_z_plane(body: VisionZJumpRequest) -> dict:
    try:
        return await asyncio.to_thread(autonomy.jump_to_z_plane, body.target_z, body.polish)
    except (RuntimeError, StageConnectionError, StageLimitError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vision/click-focus")
async def click_focus_on_detection(body: VisionClickFocusRequest) -> dict:
    try:
        return await asyncio.to_thread(
            autonomy.click_focus_detection,
            body.norm_x,
            body.norm_y,
            body.auto_focus,
            body.track_xy,
        )
    except (RuntimeError, StageConnectionError, StageLimitError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vision/pan-px")
async def pan_stage_by_screen_delta(body: VisionPanRequest) -> dict:
    try:
        return await asyncio.to_thread(
            autonomy.pan_by_screen_delta,
            body.dx_norm,
            body.dy_norm,
            body.backlash_comp,
            body.stream,
        )
    except (RuntimeError, StageConnectionError, StageLimitError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vision/macro-reveal")
async def record_macro_reveal(
    body: VisionMacroRevealRequest = VisionMacroRevealRequest(),
) -> dict:
    try:
        return await asyncio.to_thread(
            autonomy.record_macro_reveal,
            body.pan_dx_deg,
            body.pan_dy_deg,
            body.z_sweep_deg,
            body.centered,
            body.duration_s,
            body.settle_s,
            body.pan_vel,
            body.look_mode,
            body.label,
            body.return_to_start,
        )
    except (StageLimitError, StageConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (RuntimeError, StageConnectionError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vision/spiral-acquire")
async def spiral_acquire_macro_target(
    body: VisionSpiralAcquireRequest = VisionSpiralAcquireRequest(),
) -> dict:
    try:
        return await asyncio.to_thread(
            autonomy.spiral_acquire_macro_target,
            body.target_x_deg,
            body.target_y_deg,
            body.target_z_deg,
            body.rings,
            body.step_x_deg,
            body.step_y_deg,
            body.z_search_half_span_deg,
            body.min_dark_px,
            body.min_area_px,
            body.min_sharp_norm,
            body.center_target,
        )
    except (StageLimitError, StageConfigError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (RuntimeError, StageConnectionError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vision/fine-focus")
async def run_fine_focus() -> dict:
    try:
        return await asyncio.to_thread(autonomy.fine_focus_polish)
    except (RuntimeError, StageConnectionError, StageLimitError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vision/next-focus")
async def run_next_focus() -> dict:
    try:
        return await asyncio.to_thread(autonomy.next_focus_plane)
    except (RuntimeError, StageConnectionError, StageLimitError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vision/hold-focus")
async def toggle_hold_focus(body: VisionHoldFocusRequest) -> dict:
    return await asyncio.to_thread(autonomy.set_hold_focus, body.enabled)


@app.post("/api/vision/enhance")
async def toggle_contrast_enhance(body: VisionEnhanceRequest) -> dict:
    return await asyncio.to_thread(autonomy.set_contrast_enhance, body.enabled)


@app.post("/api/vision/overlay")
async def toggle_overlay_hud(body: VisionEnhanceRequest) -> dict:
    return await asyncio.to_thread(autonomy.set_overlay_enabled, body.enabled)


@app.post("/api/vision/optics")
async def update_vision_optics(body: VisionOpticsRequest) -> dict:
    return await asyncio.to_thread(autonomy.set_optics_display, body.look_mode, body.digital_zoom)


@app.post("/api/vision/roi")
async def set_user_roi(body: VisionUserRoiRequest) -> dict:
    try:
        return await asyncio.to_thread(
            autonomy.set_user_roi,
            body.x,
            body.y,
            body.w,
            body.h,
            body.label,
            body.auto_focus,
            body.norm_x,
            body.norm_y,
            body.norm_w,
            body.norm_h,
        )
    except (RuntimeError, StageConnectionError, StageLimitError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vision/roi/focus")
async def focus_user_roi() -> dict:
    try:
        return await asyncio.to_thread(autonomy.quick_focus_on_roi)
    except (RuntimeError, StageConnectionError, StageLimitError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/vision/roi/label")
async def label_user_roi(body: VisionUserRoiLabelRequest) -> dict:
    try:
        return await asyncio.to_thread(autonomy.label_user_roi, body.label)
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.delete("/api/vision/roi")
async def delete_user_roi() -> dict:
    return await asyncio.to_thread(autonomy.clear_user_roi)


@app.get("/api/encounters")
async def list_encounters(request: Request, limit: int = Query(default=100, ge=1, le=500)) -> dict:
    encs = autonomy.catalog.list_encounters(limit=limit)
    if not _is_local_client(request):
        encs = [_sanitize_encounter_public(e) for e in encs]
    return {"encounters": encs}


@app.get("/api/encounters/audit-log")
async def get_encounter_audit_log(limit: int = Query(default=40, ge=1, le=400)) -> dict:
    return {"records": autonomy.recorder.read_clip_audit(limit=limit)}


@app.post("/api/encounters/regrade")
async def regrade_encounters(body: EncounterRegradeRequest = EncounterRegradeRequest()) -> dict:
    """Re-grade one or all encounter clips using unified pixel-space documentary quality scoring."""
    active_id = autonomy.recorder.active_encounter_id
    if body.enc_id:
        if active_id == body.enc_id:
            raise HTTPException(status_code=409, detail="Cannot re-grade an encounter while it is actively recording.")
        res = await asyncio.to_thread(autonomy.catalog.regrade_encounter, body.enc_id)
        if not res:
            raise HTTPException(status_code=404, detail="Encounter video not found.")
        return res
    if body.enc_ids is not None:
        return await asyncio.to_thread(autonomy.catalog.regrade_all_encounters, active_id, body.enc_ids)
    return await asyncio.to_thread(autonomy.catalog.regrade_all_encounters, active_id)


@app.post("/api/encounters/recalibrate")
async def recalibrate_encounters() -> dict:
    """Fast (<30 ms) live corpus recalibration of uniqueness & non-saturating quality scores."""
    active_id = autonomy.recorder.active_encounter_id
    return await asyncio.to_thread(autonomy.catalog.recalibrate_quality_scores, active_id)


@app.post("/api/encounters/prune")
async def prune_encounters(body: EncounterPruneRequest) -> dict:
    return await asyncio.to_thread(
        autonomy.catalog.prune_low_quality,
        body.min_duration_s,
        body.min_peak_focus,
    )


@app.get("/api/system/longrun")
async def get_system_longrun() -> dict:
    return await asyncio.to_thread(autonomy.get_longrun_status)


@app.post("/api/system/longrun")
async def configure_system_longrun(body: LongRunConfigRequest) -> dict:
    return await asyncio.to_thread(autonomy.configure_longrun, **body.model_dump())


@app.get("/api/system/longrun/history")
async def get_system_longrun_history(limit: int = Query(default=48, ge=1, le=200)) -> dict:
    return {"records": await asyncio.to_thread(autonomy.read_longrun_history, limit)}


@app.post("/api/system/longrun/prune-now")
async def prune_system_longrun_now(
    max_quality: float = Query(default=40.0, ge=5.0, le=80.0),
    min_age_hours: float = Query(default=6.0, ge=0.0, le=168.0),
) -> dict:
    return await asyncio.to_thread(
        autonomy.catalog.prune_unattended_low_quality,
        max_quality,
        min_age_hours,
    )


async def _build_encounter_video_response(enc_id: str, download: bool) -> FileResponse:
    res = await asyncio.to_thread(autonomy.catalog.ensure_browser_video, enc_id)
    if res is None:
        raise HTTPException(status_code=404, detail="Encounter video not available.")
    video_path, media_type = res
    if download:
        out_name = f"{enc_id}{video_path.suffix}"
        return FileResponse(
            video_path,
            media_type=media_type,
            filename=out_name,
            content_disposition_type="attachment",
        )
    # Never pass filename= for inline playback (Starlette defaults to Content-Disposition: attachment).
    # If serving temporary un-transcoded WebM while clip_web.mp4 builds in background, avoid pinning stale WebM in cache.
    is_final_web = video_path.name == "clip_web.mp4" or media_type == "video/mp4"
    cache_ctrl = "public, max-age=86400" if is_final_web else "no-cache"
    return FileResponse(
        video_path,
        media_type=media_type,
        content_disposition_type="inline",
        headers={"Cache-Control": cache_ctrl},
    )


@app.get("/api/encounters/{enc_id}/video")
async def get_encounter_video(enc_id: str, download: bool = Query(default=False)) -> FileResponse:
    return await _build_encounter_video_response(enc_id, download=download)


@app.post("/api/encounters/{enc_id}/reveal")
async def reveal_encounter_file(enc_id: str) -> dict:
    """Open the local OS file manager highlighting this encounter's video clip (localhost only)."""
    enc = autonomy.catalog.get_encounter(enc_id)
    if not enc or not enc.get("video_path"):
        raise HTTPException(status_code=404, detail="Encounter not found.")
    vp = Path(enc["video_path"])
    if not vp.exists():
        alt = vp.with_suffix(".webm")
        if alt.exists():
            vp = alt
        else:
            raise HTTPException(status_code=404, detail="Clip file not found on disk.")
    resolved = vp.resolve()
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(resolved)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(resolved)])
        else:
            subprocess.Popen(["xdg-open", str(resolved.parent)])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not open folder: {exc}") from exc
    return {"revealed": True, "path": str(resolved), "folder": str(resolved.parent)}


@app.get("/api/encounters/{enc_id}/thumbnail")
async def get_encounter_thumbnail(
    enc_id: str,
    kind: Literal["crop", "frame"] = Query(default="crop"),
) -> FileResponse:
    enc = autonomy.catalog.get_encounter(enc_id)
    if not enc:
        raise HTTPException(status_code=404, detail="Encounter not found.")
    path_str = enc["best_crop_path"] if kind == "crop" else enc["best_frame_path"]
    p = Path(path_str) if path_str else None
    thumb_hdrs = {"Cache-Control": "public, max-age=3600"}
    if p is None or not p.exists():
        # Fall back to full frame if crop wasn't saved
        fallback = Path(enc["best_frame_path"]) if enc.get("best_frame_path") else None
        if fallback and fallback.exists():
            return FileResponse(fallback, media_type="image/jpeg", headers=thumb_hdrs)
        raise HTTPException(status_code=404, detail="Thumbnail not available.")
    return FileResponse(p, media_type="image/jpeg", headers=thumb_hdrs)


@app.post("/api/encounters/capture-tripod")
async def capture_tripod_encounter(body: CaptureTripodRequest) -> dict:
    return await asyncio.to_thread(
        autonomy.capture_cinema_tripod_clip,
        body.duration_s,
        body.preroll_s,
        body.look_mode,
    )


@app.post("/api/encounters/{enc_id}/annotate")
async def annotate_encounter(enc_id: str, body: EncounterAnnotateRequest) -> dict:
    updated = autonomy.catalog.annotate_encounter(
        enc_id=enc_id,
        taxon_label=body.taxon_label,
        taxon_confidence=body.taxon_confidence,
        behavior_tags=body.behavior_tags,
        agent_notes=body.agent_notes,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Encounter not found.")
    return updated


@app.post("/api/encounters/{enc_id}/star")
async def star_encounter(enc_id: str, body: EncounterStarRequest) -> dict:
    updated = autonomy.catalog.star_encounter(enc_id, body.starred)
    if not updated:
        raise HTTPException(status_code=404, detail="Encounter not found.")
    return updated


@app.post("/api/encounters/{enc_id}/stabilize")
async def stabilize_encounter(enc_id: str) -> dict:
    if autonomy.recorder.active_encounter_id == enc_id:
        raise HTTPException(status_code=409, detail="Cannot stabilize an encounter while it is actively recording.")
    res = await asyncio.to_thread(autonomy.catalog.stabilize_encounter, enc_id, True)
    if not res:
        raise HTTPException(status_code=404, detail="Encounter video not found.")
    return res


@app.delete("/api/encounters/{enc_id}")
async def delete_encounter(enc_id: str) -> dict:
    if autonomy.recorder.active_encounter_id == enc_id:
        raise HTTPException(status_code=409, detail="Cannot delete an encounter while it is actively recording.")
    ok = await asyncio.to_thread(autonomy.catalog.delete_encounter, enc_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Encounter not found.")
    return {"deleted": True, "id": enc_id}


# ------------------------------------------------------------------
# Whole-Slide Autofocused Photogrammetry / Mosaic Scanner
# ------------------------------------------------------------------
@app.get("/api/scans/status")
async def get_scans_status() -> dict:
    return scanner.get_status()


@app.post("/api/scans/start")
async def start_slide_scan(body: SlideScanStartRequest) -> dict:
    try:
        return await asyncio.to_thread(
            scanner.start_scan,
            body.cols,
            body.rows,
            body.overlap,
            body.autofocus_mode,
            body.scope,
            body.look_mode,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/scans/abort")
async def abort_slide_scan() -> dict:
    return await asyncio.to_thread(scanner.abort)


@app.get("/api/scans/{scan_id}/image")
async def get_scan_image(
    scan_id: str,
    preview: bool = Query(default=False),
    look: Optional[str] = Query(default=None),
    download: bool = Query(default=False),
) -> FileResponse:
    p = await asyncio.to_thread(scanner.get_scan_image_path, scan_id, preview=preview, look=look)
    if p is None or not p.exists():
        raise HTTPException(status_code=404, detail="Scan image not found.")
    look_tag = f"_{look.lower()}" if look else ""
    out_name = f"{scan_id}{look_tag}{'_preview' if preview else '_full'}.jpg"
    return FileResponse(
        p,
        media_type="image/jpeg",
        filename=out_name if download else None,
        content_disposition_type="attachment" if download else "inline",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.post("/api/scans/{scan_id}/goto")
async def goto_scan_point(scan_id: str, body: SlideScanGotoRequest) -> dict:
    try:
        pt = await asyncio.to_thread(scanner.goto_map_point, scan_id, body.norm_x, body.norm_y, body.move_z)
        return {"target": pt, "stage": stage.get_status()}
    except StageConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (RuntimeError, StageLimitError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/scans/{scan_id}/hotspots")
async def get_scan_hotspots(scan_id: str, top_k: int = Query(default=8, ge=1, le=25)) -> dict:
    try:
        spots = await asyncio.to_thread(scanner.find_scan_hotspots, scan_id, top_k)
        return {"scan_id": scan_id, "hotspots": spots}
    except RuntimeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/scans/{scan_id}/specimens")
async def get_scan_specimens(scan_id: str) -> dict:
    try:
        encs = autonomy.catalog.list_encounters(limit=200)
        specs = await asyncio.to_thread(scanner.list_scan_specimens, scan_id, encs)
        return {"scan_id": scan_id, "specimens": specs}
    except RuntimeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/scans/{scan_id}/specimens")
async def add_scan_specimen(scan_id: str, body: SlideScanSpecimenRequest) -> dict:
    try:
        rec = await asyncio.to_thread(
            scanner.add_scan_specimen,
            scan_id,
            body.label,
            body.norm_x,
            body.norm_y,
            body.x_deg,
            body.y_deg,
            body.z_deg,
            body.group,
            body.size_um,
            body.confidence,
            body.verified,
            body.notes,
        )
        return {"specimen": rec}
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.delete("/api/scans/{scan_id}/specimens/{spec_id}")
async def delete_scan_specimen(scan_id: str, spec_id: str) -> dict:
    ok = await asyncio.to_thread(scanner.delete_scan_specimen, scan_id, spec_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Specimen not found.")
    return {"deleted": True, "id": spec_id}


@app.get("/api/scans/{scan_id}/specimen-crop")
async def get_scan_specimen_crop(
    scan_id: str,
    norm_x: float = Query(..., ge=0.0, le=1.0),
    norm_y: float = Query(..., ge=0.0, le=1.0),
    span_um: float = Query(default=180.0, ge=40.0, le=600.0),
) -> Response:
    jpg = await asyncio.to_thread(scanner.get_specimen_crop_jpeg, scan_id, norm_x, norm_y, span_um)
    if not jpg:
        raise HTTPException(status_code=404, detail="Specimen crop unavailable.")
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})


@app.delete("/api/scans/{scan_id}")
async def delete_slide_scan(scan_id: str) -> dict:
    try:
        ok = await asyncio.to_thread(scanner.delete_scan, scan_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not ok:
        raise HTTPException(status_code=404, detail="Scan not found.")
    return {"deleted": True, "id": scan_id}


# ------------------------------------------------------------------
# Z-Dive Lucky-Focus & Motion-Gated EDF Photo Mode Endpoints
# ------------------------------------------------------------------
@app.get("/api/photos")
async def list_zdive_photos(limit: int = Query(default=60, ge=1, le=200)) -> dict:
    return {"photos": photo_capturer.list_photos(limit=limit)}


@app.post("/api/photos/z-dive")
async def capture_zdive_photo(body: ZDivePhotoRequest) -> dict:
    roi_tuple = None
    if isinstance(body.roi_norm, list) and len(body.roi_norm) == 4:
        roi_tuple = tuple(float(v) for v in body.roi_norm)
    try:
        meta = await asyncio.to_thread(
            photo_capturer.capture_z_dive,
            body.span_deg,
            body.look_mode,
            roi_tuple,
            body.note,
            body.return_to_best,
        )
        return {"photo": meta, "photos": photo_capturer.list_photos(limit=60)}
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (StageConnectionError, StageLimitError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/photos/{photo_id}/image")
async def get_zdive_photo_image(
    photo_id: str,
    variant: Literal["edf", "best"] = Query(default="edf"),
    look: Optional[str] = Query(default=None),
    download: bool = Query(default=False),
) -> FileResponse:
    p = await asyncio.to_thread(photo_capturer.get_photo_image_path, photo_id, variant=variant, look=look)
    if p is None or not p.exists():
        raise HTTPException(status_code=404, detail="Photo not found.")
    look_tag = f"_{look.lower()}" if look else ""
    out_name = f"{photo_id}_{variant}{look_tag}.jpg"
    return FileResponse(
        p,
        media_type="image/jpeg",
        filename=out_name if download else None,
        content_disposition_type="attachment" if download else "inline",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.delete("/api/photos/{photo_id}")
async def delete_zdive_photo(photo_id: str) -> dict:
    ok = await asyncio.to_thread(photo_capturer.delete_photo, photo_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Photo not found.")
    return {"deleted": True, "id": photo_id}


# ------------------------------------------------------------------
# AI Agent Live Observation & Directive Bridge
# ------------------------------------------------------------------
@app.get("/api/agent/observe")
async def agent_observe(include_frame: bool = Query(default=False)) -> dict:
    return await asyncio.to_thread(autonomy.get_agent_observation, include_frame)


@app.post("/api/agent/control")
async def agent_control(body: AgentControlRequest) -> dict:
    return await asyncio.to_thread(autonomy.set_ai_control, body.active, body.task)


@app.post("/api/agent/directive")
async def agent_directive(body: AgentDirectiveRequest) -> dict:
    return await asyncio.to_thread(
        autonomy.set_agent_directive,
        body.hold_current_target,
        body.skip_current,
        body.note,
        body.taxon_label,
        body.behavior_tags,
    )


# ------------------------------------------------------------------
# Camera / Optical Feed Endpoints
# ------------------------------------------------------------------
@app.get("/api/cameras")
async def get_cameras() -> dict:
    return {
        "cameras": list_cameras(),
        "status": camera.get_status(),
    }


@app.get("/api/camera/status")
async def get_camera_status() -> dict:
    return camera.get_status()


@app.post("/api/camera/start")
async def start_camera(body: CameraStartRequest) -> dict:
    try:
        return await asyncio.to_thread(camera.start, body.index, body.width, body.height)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/camera/stop")
async def stop_camera() -> dict:
    return await asyncio.to_thread(camera.stop)


@app.get("/api/camera/snapshot")
async def camera_snapshot(
    request: Request,
    overlay: bool = Query(default=False),
    public_view: bool = Query(default=False),
) -> Response:
    use_public = bool(public_view) or (not _is_local_client(request))
    jpeg = camera.get_latest_jpeg(overlay=overlay, public_view=use_public)
    if not jpeg:
        raise HTTPException(status_code=404, detail="No camera frame available.")
    return Response(content=jpeg, media_type="image/jpeg")


@app.get("/api/camera/stream")
async def camera_stream(
    request: Request,
    overlay: bool = Query(default=True),
    public_view: bool = Query(default=False),
) -> StreamingResponse:
    """Live MJPEG stream of the active OpenCV camera (with optional live tracking HUD)."""
    if not camera.get_status()["streaming"]:
        raise HTTPException(status_code=503, detail="Camera stream is not running.")
    use_public = bool(public_view) or (not _is_local_client(request))

    async def mjpeg_generator():
        global _public_stream_viewers
        _public_stream_viewers += 1
        last_seq = -1
        try:
            while camera.get_status()["streaming"]:
                seq, jpeg = await asyncio.to_thread(camera.wait_for_frame, last_seq, 0.5, overlay, use_public)
                if jpeg is not None and seq != last_seq:
                    last_seq = seq
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n"
                        + jpeg
                        + b"\r\n"
                    )
                else:
                    await asyncio.sleep(0.02)
        finally:
            _public_stream_viewers = max(0, _public_stream_viewers - 1)

    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Connection": "keep-alive",
        },
    )


# ------------------------------------------------------------------
# Live Unified SSE State Stream (Pump + Stage + Vision)
# ------------------------------------------------------------------
def _combined_state() -> dict:
    return {
        "pump": relay.get_status(),
        "stage": stage.get_status(),
        "vision": autonomy.get_status(),
        "scan_running": scanner.is_running,
    }


@app.get("/api/events")
async def stream_events(request: Request) -> StreamingResponse:
    """Server-Sent Events stream pushing real-time pump, stage & vision telemetry (sanitized for public viewers)."""
    is_local = _is_local_client(request)
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[None] = asyncio.Queue(maxsize=4)

    def _on_change() -> None:
        def _put() -> None:
            if not queue.full():
                queue.put_nowait(None)

        loop.call_soon_threadsafe(_put)

    def _state_payload() -> dict:
        return _combined_state() if is_local else _public_state_snapshot()

    relay.subscribe(_on_change)
    stage.subscribe(_on_change)
    autonomy.subscribe(_on_change)

    async def event_generator():
        try:
            yield f"data: {json.dumps(_state_payload())}\n\n"
            while True:
                try:
                    await asyncio.wait_for(queue.get(), timeout=1.0)
                    # Coalesce high-rate stage/vision bursts (~16 Hz max) so SSE never starves video playback!
                    await asyncio.sleep(0.06)
                    while not queue.empty():
                        try:
                            queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                    yield f"data: {json.dumps(_state_payload())}\n\n"
                except asyncio.TimeoutError:
                    # Push periodic lightweight update when vision tracking or Hold Focus is active
                    v_st = autonomy.get_status()
                    if (
                        v_st["mode"] != "off"
                        or v_st.get("focus", {}).get("hold_enabled")
                        or v_st.get("focus", {}).get("busy")
                        or v_st.get("ai_control", {}).get("active")
                        or scanner.is_running
                    ):
                        yield f"data: {json.dumps(_state_payload())}\n\n"
                    else:
                        yield ": keepalive\n\n"
        finally:
            relay.unsubscribe(_on_change)
            stage.unsubscribe(_on_change)
            autonomy.unsubscribe(_on_change)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ------------------------------------------------------------------
# Dedicated Zero-Control Public Read-Only FastAPI App (Port 8001)
# Structurally impossible to trigger hardware, mutations, or admin APIs
# even behind a misconfigured reverse proxy or public internet tunnel!
# ------------------------------------------------------------------
MAX_PUBLIC_STREAM_VIEWERS = 15
MAX_PUBLIC_SSE_CLIENTS = 40
PUBLIC_ALLOWED_STATIC = frozenset({"public.html", "public.css", "public.js"})
_public_mjpeg_lock = threading.Lock()
_public_mjpeg_cache: dict[bool, tuple[int, Optional[bytes]]] = {
    True: (-1, None),
    False: (-1, None),
}
_public_sse_clients = 0


def _encode_public_540p_jpeg(seq: int, overlay: bool, src_jpeg: bytes) -> bytes:
    """Shared single-encode 960x540 (~2 Mbps @ 12.5 FPS) JPEG cache for public internet viewers."""
    with _public_mjpeg_lock:
        c_seq, c_bytes = _public_mjpeg_cache.get(overlay, (-1, None))
        if c_seq == seq and c_bytes is not None:
            return c_bytes
    try:
        arr = np.frombuffer(src_jpeg, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            ih, iw = img.shape[:2]
            if iw > 960:
                nh = max(2, int(round(ih * (960.0 / float(iw)))) & ~1)
                img = cv2.resize(img, (960, nh), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            if ok:
                out = buf.tobytes()
                with _public_mjpeg_lock:
                    _public_mjpeg_cache[overlay] = (seq, out)
                return out
    except Exception:
        pass
    return src_jpeg


def _sanitize_scans_public(st: dict) -> dict:
    clean_scans = []
    for s in st.get("scans") or []:
        clean_scans.append(
            {
                "id": s.get("id"),
                "completed_at": s.get("completed_at") or s.get("created_at"),
                "objective": s.get("objective", "10x"),
                "cols": s.get("cols"),
                "rows": s.get("rows"),
                "tiles_captured": s.get("tiles_captured"),
                "width": s.get("width") or s.get("width_px"),
                "height": s.get("height") or s.get("height_px"),
                "width_px": s.get("width_px") or s.get("width"),
                "height_px": s.get("height_px") or s.get("height"),
                "width_mm": s.get("width_mm"),
                "height_mm": s.get("height_mm"),
                "status": s.get("status", "done"),
                "look_mode": s.get("look_mode", "darkfield"),
                "has_raw": bool(s.get("has_raw", False)),
            }
        )
    return {
        "running": bool(st.get("running", False)),
        "state": "scanning" if st.get("running") else "idle",
        "progress_pct": float(st.get("progress_pct") or 0.0),
        "scans": clean_scans,
        "history": clean_scans,
    }


public_app = FastAPI(
    title="AutoScope Public Showcase",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


@public_app.get("/", include_in_schema=False)
@public_app.get("/live", include_in_schema=False)
@public_app.get("/public", include_in_schema=False)
async def public_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "public.html", headers={"Cache-Control": "no-cache, must-revalidate"})


@public_app.get("/static/{filename}", include_in_schema=False)
async def public_static_asset(filename: str) -> FileResponse:
    if filename not in PUBLIC_ALLOWED_STATIC:
        raise HTTPException(status_code=404, detail="Not found.")
    p = (STATIC_DIR / filename).resolve()
    if p.parent != STATIC_DIR.resolve() or not p.exists():
        raise HTTPException(status_code=404, detail="Not found.")
    return FileResponse(p, headers={"Cache-Control": "public, max-age=86400"})


@public_app.get("/api/viewer/mode")
async def public_viewer_mode() -> dict:
    return {"read_only": True, "is_local": False, "client_host": "", "lan_ip": "", "lan_url": ""}


@public_app.get("/api/public/status")
async def public_status_endpoint() -> dict:
    return _public_state_snapshot()


@public_app.get("/api/camera/status")
async def public_camera_status() -> dict:
    st = camera.get_status()
    return {
        "streaming": bool(st.get("streaming")),
        "width": int(st.get("width") or 0),
        "height": int(st.get("height") or 0),
        "fps": round(float(st.get("fps") or 0.0), 1),
    }


@public_app.get("/api/camera/snapshot")
async def public_camera_snapshot(overlay: bool = Query(default=False)) -> Response:
    jpeg = camera.get_latest_jpeg(overlay=overlay, public_view=True)
    if not jpeg:
        raise HTTPException(status_code=404, detail="No camera frame available.")
    return Response(content=jpeg, media_type="image/jpeg")


@public_app.get("/api/camera/stream")
async def public_camera_stream(overlay: bool = Query(default=True)) -> StreamingResponse:
    """Bandwidth-capped public MJPEG stream (960x540 @ ~12.5 FPS, clean CV boxes with zero orange bar, max 15 viewers)."""
    global _public_stream_viewers
    if not camera.get_status()["streaming"]:
        raise HTTPException(status_code=503, detail="Camera stream is not running.")
    if _public_stream_viewers >= MAX_PUBLIC_STREAM_VIEWERS:
        raise HTTPException(status_code=503, detail="Live observatory stream is at capacity; try again shortly.")

    async def public_mjpeg_gen():
        global _public_stream_viewers
        _public_stream_viewers += 1
        last_seq = -1
        last_sent = 0.0
        min_interval = 0.08  # ~12.5 FPS cap -> ~2 Mbps per internet viewer!
        try:
            while camera.get_status()["streaming"]:
                seq, raw_jpeg = await asyncio.to_thread(camera.wait_for_frame, last_seq, 0.5, overlay, True)
                now = time.monotonic()
                if raw_jpeg is not None and seq != last_seq and (now - last_sent) >= min_interval:
                    last_seq = seq
                    last_sent = now
                    pub_jpeg = await asyncio.to_thread(_encode_public_540p_jpeg, seq, overlay, raw_jpeg)
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(pub_jpeg)).encode("ascii") + b"\r\n\r\n"
                        + pub_jpeg
                        + b"\r\n"
                    )
                else:
                    await asyncio.sleep(0.03)
        finally:
            _public_stream_viewers = max(0, _public_stream_viewers - 1)

    return StreamingResponse(
        public_mjpeg_gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Connection": "keep-alive",
        },
    )


@public_app.get("/api/events")
async def public_stream_events() -> StreamingResponse:
    """Sanitized public SSE stream with connection cap (zero hardware internals)."""
    global _public_sse_clients
    if _public_sse_clients >= MAX_PUBLIC_SSE_CLIENTS:
        raise HTTPException(status_code=503, detail="Too many live telemetry connections.")
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[None] = asyncio.Queue(maxsize=3)

    def _on_change() -> None:
        def _put() -> None:
            if not queue.full():
                queue.put_nowait(None)

        loop.call_soon_threadsafe(_put)

    autonomy.subscribe(_on_change)

    async def pub_sse_gen():
        global _public_sse_clients
        _public_sse_clients += 1
        try:
            yield f"data: {json.dumps(_public_state_snapshot())}\n\n"
            while True:
                try:
                    await asyncio.wait_for(queue.get(), timeout=2.0)
                    yield f"data: {json.dumps(_public_state_snapshot())}\n\n"
                except asyncio.TimeoutError:
                    yield f"data: {json.dumps(_public_state_snapshot())}\n\n"
        finally:
            autonomy.unsubscribe(_on_change)
            _public_sse_clients = max(0, _public_sse_clients - 1)

    return StreamingResponse(
        pub_sse_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@public_app.get("/api/encounters")
async def public_list_encounters(limit: int = Query(default=100, ge=1, le=500)) -> dict:
    encs = [
        e for e in autonomy.catalog.list_encounters(limit=limit)
        if float(e.get("duration_s") or 0.0) > 0.0 or bool(e.get("ended_at"))
    ]
    return {"encounters": [_sanitize_encounter_public(e) for e in encs]}


@public_app.get("/api/encounters/{enc_id}/video")
async def public_encounter_video(enc_id: str, download: bool = Query(default=False)) -> FileResponse:
    return await _build_encounter_video_response(enc_id, download=download)


@public_app.get("/api/encounters/{enc_id}/thumbnail")
async def public_encounter_thumbnail(
    enc_id: str,
    kind: Literal["crop", "frame"] = Query(default="crop"),
) -> FileResponse:
    return await get_encounter_thumbnail(enc_id, kind=kind)


@public_app.get("/api/scans/status")
async def public_scans_status() -> dict:
    return _sanitize_scans_public(scanner.get_status())


_public_scan_render_sem = asyncio.Semaphore(1)


@public_app.get("/api/scans/{scan_id}/image")
async def public_scan_image(
    scan_id: str,
    preview: bool = Query(default=True),
    look: Optional[Literal["raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg"]] = Query(default=None),
    download: bool = Query(default=False),
) -> FileResponse:
    # Fast path: serve exact cached preview or full-res look straight from disk with zero locking.
    p = await asyncio.to_thread(
        scanner.get_scan_image_path, scan_id, preview=preview, look=look, allow_render=False
    )
    req_look = (look or "").strip().lower()
    expected_name = (
        f"{'preview' if preview else 'mosaic'}_{req_look}.jpg"
        if req_look in ("raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg")
        else None
    )
    needs_render = p is None or not p.exists() or (expected_name is not None and p.name != expected_name)
    if needs_render:
        # Serialize on-demand rendering so public traffic can never trigger a concurrent 70 MP CPU stampede.
        async with _public_scan_render_sem:
            p = await asyncio.to_thread(
                scanner.get_scan_image_path, scan_id, preview=preview, look=look, allow_render=True
            )
    if p is None or not p.exists():
        raise HTTPException(status_code=404, detail="Scan image not found.")
    look_tag = f"_{req_look}" if req_look else ""
    out_name = f"{scan_id}{look_tag}{'_preview' if preview else '_full'}.jpg"
    return FileResponse(
        p,
        media_type="image/jpeg",
        filename=out_name if download else None,
        content_disposition_type="attachment" if download else "inline",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@public_app.get("/api/scans/{scan_id}/specimens")
async def public_scan_specimens(scan_id: str) -> dict:
    try:
        encs = autonomy.catalog.list_encounters(limit=200)
        specs = await asyncio.to_thread(scanner.list_scan_specimens, scan_id, encs)
        return {"scan_id": scan_id, "specimens": specs}
    except RuntimeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@public_app.get("/api/scans/{scan_id}/specimen-crop")
async def public_scan_specimen_crop(
    scan_id: str,
    norm_x: float = Query(..., ge=0.0, le=1.0),
    norm_y: float = Query(..., ge=0.0, le=1.0),
    span_um: float = Query(default=180.0, ge=40.0, le=600.0),
) -> Response:
    jpg = await asyncio.to_thread(scanner.get_specimen_crop_jpeg, scan_id, norm_x, norm_y, span_um)
    if not jpg:
        raise HTTPException(status_code=404, detail="Specimen crop unavailable.")
    return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})


@public_app.get("/api/photos")
async def public_list_photos(limit: int = Query(default=60, ge=1, le=120)) -> dict:
    return {"photos": photo_capturer.list_photos(limit=limit)}


@public_app.get("/api/photos/{photo_id}/image")
async def public_photo_image(
    photo_id: str,
    variant: Literal["edf", "best"] = Query(default="edf"),
    look: Optional[Literal["raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg"]] = Query(default=None),
    download: bool = Query(default=False),
) -> FileResponse:
    p = await asyncio.to_thread(photo_capturer.get_photo_image_path, photo_id, variant=variant, look=look)
    if p is None or not p.exists():
        raise HTTPException(status_code=404, detail="Photo not found.")
    look_tag = f"_{look.lower()}" if look else ""
    out_name = f"{photo_id}_{variant}{look_tag}.jpg"
    return FileResponse(
        p,
        media_type="image/jpeg",
        filename=out_name if download else None,
        content_disposition_type="attachment" if download else "inline",
        headers={"Cache-Control": "public, max-age=3600"},
    )
