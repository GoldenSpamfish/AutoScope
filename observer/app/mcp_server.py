"""AutoScope MCP Server (stdio) — bridges Antigravity / AI agents to the live Microscope Continuous Observer.

Communicates over local HTTP with the running FastAPI observer server (default http://127.0.0.1:8000,
override via AUTOSCOPE_URL) so the browser dashboard, real-time 30-60 Hz visual servoing loop,
and AI agent all share the same camera, U2D2 Dynamixel bus, and peristaltic pump with zero port conflicts.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Literal, Optional

# Ensure observer/ is importable regardless of working directory
OBSERVER_DIR = Path(__file__).resolve().parent.parent
if str(OBSERVER_DIR) not in sys.path:
    sys.path.insert(0, str(OBSERVER_DIR))

import httpx
from mcp import types
from mcp.server.mcpserver import Image, MCPServer

BASE_URL = os.environ.get("AUTOSCOPE_URL", "http://127.0.0.1:8000").rstrip("/")
HTTP_TIMEOUT_S = 15.0

mcp = MCPServer(
    "autoscope",
    instructions=(
        "Control and observe the motorized AutoScope microscope (3-axis Dynamixel XL430 X/Y/Z stage, "
        "USB microscope camera, stage-motion-compensated microbe tracker, encounter catalog, and "
        "SH-UR01A peristaltic slide-clear pump). Always inspect observe_microscope() before moving axes; "
        "respect per-objective Z coverslip ceilings and XY funnel bounds; call retract_for_lens_swap() "
        "before rotating objectives; use emergency_stop() immediately if anything looks unsafe."
    ),
)


def _client(timeout_s: float = HTTP_TIMEOUT_S) -> httpx.Client:
    return httpx.Client(base_url=BASE_URL, timeout=timeout_s)


def _request_json(
    method: str,
    path: str,
    payload: Optional[dict[str, Any]] = None,
    params: Optional[dict[str, Any]] = None,
    timeout_s: float = HTTP_TIMEOUT_S,
) -> dict[str, Any]:
    try:
        with _client(timeout_s=timeout_s) as cli:
            resp = cli.request(method, path, json=payload, params=params)
    except httpx.ConnectError as exc:
        raise RuntimeError(
            f"Cannot reach AutoScope observer server at {BASE_URL}. "
            "Start it with observer/start_dashboard.bat or `observer/.venv/Scripts/python.exe observer/run.py`."
        ) from exc
    except httpx.HTTPError as exc:
        raise RuntimeError(f"HTTP error talking to AutoScope observer: {exc}") from exc

    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise RuntimeError(f"AutoScope API {resp.status_code} ({path}): {detail}")
    return resp.json()


def _request_bytes(path: str, params: Optional[dict[str, Any]] = None) -> Optional[bytes]:
    try:
        with _client() as cli:
            resp = cli.get(path, params=params)
            if resp.status_code == 200:
                return resp.content
            return None
    except httpx.HTTPError:
        return None


# ---------------------------------------------------------------------------
# Live Visual Observation & Encounter Inspection (Multimodal Image + JSON)
# ---------------------------------------------------------------------------
@mcp.tool(structured_output=False)
def observe_microscope(include_overlay: bool = True) -> list[types.TextContent | types.ImageContent]:
    """Capture the live microscope camera frame AND full system telemetry (stage X/Y/Z, active objective,
    detected microbe tracks, locked target, focus sharpness, pump state, and recent encounters).

    Use this whenever you want to look through the microscope, describe what microbes are doing,
    check focus quality, or verify stage/tracker state before issuing a command.
    """
    obs = _request_json("GET", "/api/agent/observe", params={"include_frame": "false"})
    jpeg = _request_bytes("/api/camera/snapshot", params={"overlay": str(include_overlay).lower()})

    items: list[types.TextContent | types.ImageContent] = [
        types.TextContent(type="text", text=json.dumps(obs, indent=2))
    ]
    if jpeg:
        items.append(Image(data=jpeg, format="jpeg").to_image_content())
    else:
        items.append(
            types.TextContent(
                type="text",
                text="Note: No live server-side camera frame available yet. Call start_camera() to start OpenCV capture.",
            )
        )
    return items


@mcp.tool(structured_output=False)
def get_encounter_image(
    encounter_id: str,
    kind: Literal["crop", "frame"] = "crop",
) -> list[types.TextContent | types.ImageContent]:
    """Inspect a recorded microbe encounter visually by returning its metadata plus its sharpest
    cropped organism vignette (`kind='crop'`) or full microscope frame (`kind='frame'`).
    """
    encounters = _request_json("GET", "/api/encounters", params={"limit": 100}).get("encounters", [])
    meta = next((e for e in encounters if e.get("id") == encounter_id), None)
    jpeg = _request_bytes(f"/api/encounters/{encounter_id}/thumbnail", params={"kind": kind})

    items: list[types.TextContent | types.ImageContent] = [
        types.TextContent(
            type="text",
            text=json.dumps(meta or {"id": encounter_id, "warning": "Metadata not in latest 100"}, indent=2),
        )
    ]
    if jpeg:
        items.append(Image(data=jpeg, format="jpeg").to_image_content())
    else:
        items.append(
            types.TextContent(type="text", text=f"No {kind} thumbnail available for encounter {encounter_id}.")
        )
    return items


@mcp.tool()
def start_camera(index: Optional[int] = None, width: int = 1280, height: int = 720) -> str:
    """Start the server-side OpenCV USB microscope camera (auto-selects physical USB microscope over virtual cameras)."""
    res = _request_json("POST", "/api/camera/start", {"index": index, "width": width, "height": height})
    return json.dumps(res, indent=2)


# ---------------------------------------------------------------------------
# Autonomous Tracker, Mission Directives & Encounter Catalog
# ---------------------------------------------------------------------------
@mcp.tool()
def set_tracker_mode(
    mode: Literal["off", "observe", "track_dry_run", "track_live", "autonomous"],
    auto_record: bool = True,
    z_chase_enabled: bool = True,
    overlay_enabled: bool = True,
) -> str:
    """Set the real-time vision tracker & autonomy mode.
    - `observe`: detect/track microbes + record encounters with ZERO motor commands (safe read-only).
    - `track_dry_run`: compute XYZ visual servoing deltas without moving motors.
    - `track_live`: active closed-loop XYZ chasing of the locked microbe.
    - `autonomous`: full patrol -> acquire -> chase & record -> replenish loop.
    """
    res = _request_json(
        "POST",
        "/api/vision/mode",
        {
            "mode": mode,
            "auto_record": auto_record,
            "z_chase_enabled": z_chase_enabled,
            "overlay_enabled": overlay_enabled,
        },
    )
    return json.dumps(res, indent=2)


@mcp.tool()
def lock_microbe(track_id: Optional[int] = None) -> str:
    """Lock the tracker onto a specific detected microbe `track_id`, or pass `None` to unlock."""
    res = _request_json("POST", "/api/vision/lock", {"track_id": track_id})
    return json.dumps(res, indent=2)


@mcp.tool()
def set_mission_directive(
    hold_current_target: Optional[bool] = None,
    skip_current: bool = False,
    note: Optional[str] = None,
    taxon_label: Optional[str] = None,
    behavior_tags: Optional[list[str]] = None,
) -> str:
    """Guide the autonomous observer in real time: keep following an interesting microbe
    (`hold_current_target=True`), skip a boring/debris track (`skip_current=True`), or attach live
    taxonomic ID, behavior tags (e.g. ['filter_feeding', 'swimming']), and scientific notes to the
    active encounter recording.
    """
    res = _request_json(
        "POST",
        "/api/agent/directive",
        {
            "hold_current_target": hold_current_target,
            "skip_current": skip_current,
            "note": note,
            "taxon_label": taxon_label,
            "behavior_tags": behavior_tags,
        },
    )
    return json.dumps(res, indent=2)


@mcp.tool()
def list_encounters(limit: int = 15) -> str:
    """List recently recorded microbe encounters from the local SQLite catalog (duration, quality score, taxon, notes)."""
    res = _request_json("GET", "/api/encounters", params={"limit": limit})
    return json.dumps(res, indent=2)


@mcp.tool()
def annotate_encounter(
    encounter_id: str,
    taxon_label: Optional[str] = None,
    taxon_confidence: Optional[float] = None,
    behavior_tags: Optional[list[str]] = None,
    agent_notes: Optional[str] = None,
) -> str:
    """Save taxonomic classification, confidence (0.0-1.0), behavior tags, and field notes onto a recorded encounter."""
    res = _request_json(
        "POST",
        f"/api/encounters/{encounter_id}/annotate",
        {
            "taxon_label": taxon_label,
            "taxon_confidence": taxon_confidence,
            "behavior_tags": behavior_tags,
            "agent_notes": agent_notes,
        },
    )
    return json.dumps(res, indent=2)


# ---------------------------------------------------------------------------
# Precision 3-Axis Stage, Objective Safety Envelopes & Calibration
# ---------------------------------------------------------------------------
@mcp.tool()
def get_stage_status() -> str:
    """Read live Dynamixel XL430 stage telemetry (X/Y/Z deg, baudrate, voltage, temp, homing state, and active objective safety envelope)."""
    res = _request_json("GET", "/api/stage/status")
    return json.dumps(res, indent=2)


@mcp.tool()
def move_stage(axis: Literal["X", "Y", "Z"], target_deg: float) -> str:
    """Move a stage axis (`X`, `Y`, or `Z`) to an absolute position in degrees.
    Strictly enforces both global soft limits and the active objective's coverslip crash ceiling & XY funnel bounds.
    """
    res = _request_json("POST", "/api/stage/move", {"axis": axis, "target_deg": target_deg})
    return json.dumps(res, indent=2)


@mcp.tool()
def jog_stage(axis: Literal["X", "Y", "Z"], delta_deg: float) -> str:
    """Move a stage axis (`X`, `Y`, or `Z`) by a relative delta in degrees (clamps cleanly at active safety limits)."""
    res = _request_json("POST", "/api/stage/jog", {"axis": axis, "delta_deg": delta_deg})
    return json.dumps(res, indent=2)


@mcp.tool()
def set_stage_torque(enable: bool, axis: Optional[Literal["X", "Y", "Z"]] = None) -> str:
    """Enable holding torque (`enable=True`) or freewheel (`enable=False`) on one axis or all 3 axes."""
    res = _request_json("POST", "/api/stage/torque", {"axis": axis, "enable": enable})
    return json.dumps(res, indent=2)


@mcp.tool()
def emergency_stop(release_torque: bool = True) -> str:
    """Immediately halt all stage motion, disengage live autonomous tracking, stop the pump, and optionally release torque."""
    stage_res = _request_json("POST", "/api/stage/stop", {"release_torque": release_torque})
    pump_res = _request_json("POST", "/api/pump/stop", {})
    return json.dumps({"stage": stage_res, "pump": pump_res}, indent=2)


@mcp.tool()
def switch_objective(
    objective: Literal["4x", "10x", "40x", "100x"],
    approach_focus: bool = False,
    apply_parcentric: bool = False,
) -> str:
    """Switch the active objective safety profile (`4x`, `10x`, `40x`, `100x`), immediately applying its
    funnel XY clearance limits and coverslip Z crash ceiling. Optionally approach its memorized parfocal Z
    and parcentric XY center (refuses blind Z approach if uncalibrated).
    """
    res = _request_json(
        "POST",
        "/api/stage/objective/switch",
        {
            "objective": objective,
            "approach_focus": approach_focus,
            "apply_parcentric": apply_parcentric,
        },
    )
    return json.dumps(res, indent=2)


@mcp.tool()
def retract_for_lens_swap() -> str:
    """Safely drop Z away from the objectives (~2.5 mm or memorized Swap Z) and disengage live tracking
    so the 22.5 deg objective turret can rotate clear of the 2x2 microfluidic slide funnel.
    """
    res = _request_json("POST", "/api/stage/objective/retract-swap", {})
    return json.dumps(res, indent=2)


@mcp.tool()
def calibrate_xy_optics(test_step_deg: float = 4.0) -> str:
    """Run automated camera-to-stage XY calibration using cv2.phaseCorrelate (jogs X and Y by test_step_deg,
    measures optical displacement, and persists the exact 2x2 deg_per_px_matrix for the active objective).
    """
    res = _request_json("POST", "/api/vision/calibrate-xy", {"test_step_deg": test_step_deg})
    return json.dumps(res, indent=2)


@mcp.tool()
def quick_focus() -> str:
    """Run a fast continuous 30 fps Z fly-through autofocus sweep across safe Z limits, mapping all distinct
    focal planes (e.g. bottom glass, mid-channel specimens/droplets, top glass) and locking onto Peak #1.
    """
    res = _request_json("POST", "/api/vision/quick-focus", {})
    return json.dumps(res, indent=2)


@mcp.tool()
def discover_objective_planes(
    ref_objective: Literal["4x", "10x", "40x", "100x"] = "10x",
    hard_ceiling_offset_deg: float = 350.0,
    check_below_deg: float = 0.0,
    ultra_fine: bool = True,
    max_load_pct: float = 14.0,
    goal_pwm: int = 190,
    apply_limits: bool = True,
    seed_xy_matrix: bool = True,
) -> str:
    """Run guarded autonomous Z-plane discovery & soft-limit auto-calibration for the active objective.

    Enforces three independent safety layers: (1) hard geometric ceiling anchored to ref_objective's
    parfocal_z_deg + z_up_sign * hard_ceiling_offset_deg, (2) low-torque PWM cap (<=200) + real-time
    servo load monitoring (> max_load_pct -> immediate 220 deg safety retract away from lens), and
    (3) lighting-normalized DoG closed-loop coarse/fine/ultra-fine crawl that auto-persists conservative
    per-objective z_min_deg, z_max_deg, z_ceiling_deg, and parfocal_z_deg without ever exceeding
    verified contact-free Z.
    """
    if goal_pwm < 120 or goal_pwm > 200:
        raise ValueError("MCP objective discovery safety cap: goal_pwm must be between 120 and 200.")
    res = _request_json(
        "POST",
        "/api/vision/discover-objective",
        {
            "ref_objective": ref_objective,
            "hard_ceiling_offset_deg": hard_ceiling_offset_deg,
            "check_below_deg": check_below_deg,
            "ultra_fine": ultra_fine,
            "max_load_pct": max_load_pct,
            "goal_pwm": goal_pwm,
            "apply_limits": apply_limits,
            "seed_xy_matrix": seed_xy_matrix,
        },
        timeout_s=120.0,
    )
    return json.dumps(res, indent=2)


@mcp.tool()
def fine_focus() -> str:
    """Run an ultra-fine unidirectional +Z micro-focus polish (±4.4 deg @ 0.8 deg on 10x) with 3-frame median
    Vollath F4 + parabolic sub-step peak fitting for razor-sharp waiting & documentary filming.
    """
    res = _request_json("POST", "/api/vision/fine-focus", {})
    return json.dumps(res, indent=2)


@mcp.tool()
def set_ai_control(active: bool, task: str = "") -> str:
    """Turn the visible 'AI IN CONTROL' banner & Take-Control safety indicator ON or OFF while operating AutoScope."""
    res = _request_json("POST", "/api/agent/control", {"active": active, "task": task})
    return json.dumps(res, indent=2)


@mcp.tool()
def next_focus_plane() -> str:
    """Hop to the next discovered focal plane from Quick Focus (useful when Quick Focus latches onto top or bottom glass)."""
    res = _request_json("POST", "/api/vision/next-focus", {})
    return json.dumps(res, indent=2)


@mcp.tool()
def set_hold_focus(enabled: bool) -> str:
    """Enable or disable continuous Z Hold Focus lock while panning X and Y manually."""
    res = _request_json("POST", "/api/vision/hold-focus", {"enabled": enabled})
    return json.dumps(res, indent=2)


@mcp.tool()
def record_macro_reveal(
    pan_dx_deg: float = 0.0,
    pan_dy_deg: float = 0.0,
    z_sweep_deg: float = 0.0,
    centered: bool = True,
    duration_s: float = 8.0,
    settle_s: float = 0.8,
    pan_vel: int = 8,
    look_mode: Optional[Literal["raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg"]] = None,
    label: Optional[str] = None,
    return_to_start: bool = True,
) -> str:
    """Film a smooth, intentional cinema macro reveal pan (XY) and/or Z-focus optical sectioning glide
    at native 1920x1080 @ 20 FPS without tripod drift rejection or static-scene discard.

    Ideal for organisms/structures larger than the 40x field of view (307 x 173 um) such as giant
    desmids, algal filaments, colonial algae, or flexing rotifers. Strictly clamps all X, Y, Z endpoints
    inside active soft limits & objective coverslip Z ceiling, pauses Hold Focus & auto-record during
    capture, and saves crisp best_frame.jpg + 16:9 best_crop.jpg thumbnails into catalog.db.
    """
    if duration_s < 3.0 or duration_s > 25.0:
        raise ValueError("MCP macro reveal safety cap: duration_s must be between 3.0 and 25.0 seconds.")
    if pan_vel < 4 or pan_vel > 24:
        raise ValueError("MCP macro reveal safety cap: pan_vel must be between 4 and 24.")
    if abs(pan_dx_deg) > 120.0 or abs(pan_dy_deg) > 120.0:
        raise ValueError("MCP macro reveal safety cap: |pan_dx_deg| and |pan_dy_deg| must be <= 120.0 deg.")
    if abs(z_sweep_deg) > 240.0:
        raise ValueError("MCP macro reveal safety cap: |z_sweep_deg| must be <= 240.0 deg.")
    res = _request_json(
        "POST",
        "/api/vision/macro-reveal",
        {
            "pan_dx_deg": pan_dx_deg,
            "pan_dy_deg": pan_dy_deg,
            "z_sweep_deg": z_sweep_deg,
            "centered": centered,
            "duration_s": duration_s,
            "settle_s": settle_s,
            "pan_vel": pan_vel,
            "look_mode": look_mode,
            "label": label,
            "return_to_start": return_to_start,
        },
        timeout_s=max(45.0, float(duration_s) + float(settle_s) + 35.0),
    )
    return json.dumps(res, indent=2)


@mcp.tool()
def spiral_acquire_macro_target(
    target_x_deg: Optional[float] = None,
    target_y_deg: Optional[float] = None,
    target_z_deg: Optional[float] = None,
    rings: int = 2,
    step_x_deg: Optional[float] = None,
    step_y_deg: Optional[float] = None,
    z_search_half_span_deg: float = 24.0,
    min_dark_px: int = 8000,
    min_area_px: int = 16000,
    min_sharp_norm: float = 35.0,
    center_target: bool = True,
) -> str:
    """Jump to a target (X, Y, Z) map pin (or spiral around current live XYZ if omitted), actively lock
    Z focus across local slide tilt, execute an expanding square spiral search until a giant macro
    organism enters the narrow high-mag (40x/100x) FOV, and automatically dead-center + fine Z-polish it.

    Strictly clamps all X, Y, Z moves inside objective soft limits and coverslip z_ceiling_deg, honors
    the Z torque PWM safety cap, supports immediate stop_all() cancellation, and restores hold_focus /
    auto_record / AI control state cleanly on exit.
    """
    if rings < 1 or rings > 4:
        raise ValueError("MCP spiral acquire safety cap: rings must be between 1 and 4.")
    if z_search_half_span_deg < 0.0 or z_search_half_span_deg > 180.0:
        raise ValueError("MCP spiral acquire safety cap: z_search_half_span_deg must be between 0.0 and 180.0 deg.")
    if step_x_deg is not None and (step_x_deg <= 0.05 or step_x_deg > 45.0):
        raise ValueError("MCP spiral acquire safety cap: step_x_deg must be between 0.05 and 45.0 deg.")
    if step_y_deg is not None and (step_y_deg <= 0.05 or step_y_deg > 45.0):
        raise ValueError("MCP spiral acquire safety cap: step_y_deg must be between 0.05 and 45.0 deg.")
    res = _request_json(
        "POST",
        "/api/vision/spiral-acquire",
        {
            "target_x_deg": target_x_deg,
            "target_y_deg": target_y_deg,
            "target_z_deg": target_z_deg,
            "rings": rings,
            "step_x_deg": step_x_deg,
            "step_y_deg": step_y_deg,
            "z_search_half_span_deg": z_search_half_span_deg,
            "min_dark_px": min_dark_px,
            "min_area_px": min_area_px,
            "min_sharp_norm": min_sharp_norm,
            "center_target": center_target,
        },
        timeout_s=max(60.0, float((2 * rings + 1) ** 2) * 3.5 + 30.0),
    )
    return json.dumps(res, indent=2)


# ---------------------------------------------------------------------------
# Microfluidic Peristaltic Pump (DSD TECH SH-UR01A)
# ---------------------------------------------------------------------------
@mcp.tool()
def clear_slide(seconds: float = 5.0) -> str:
    """Run the peristaltic pump relay for `seconds` (0.1..10.0 s slide-seal safety cap, max 3x/hr)
    to gently draw fresh pond water into the microfluidic flow cell without leaking.
    """
    if seconds < 0.1 or seconds > 10.0:
        raise ValueError("MCP slide-seal safety limit: clear_slide duration must be between 0.1 and 10.0 seconds.")
    res = _request_json("POST", "/api/pump/clear", {"seconds": seconds})
    return json.dumps(res, indent=2)


@mcp.tool()
def stop_pump() -> str:
    """Immediately de-energize the SH-UR01A peristaltic pump relay."""
    res = _request_json("POST", "/api/pump/stop", {})
    return json.dumps(res, indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")
