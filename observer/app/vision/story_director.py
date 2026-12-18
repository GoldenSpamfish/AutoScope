"""Step-and-Camp Documentary Chapter Follower & Multi-Day Unsupervised Observatory Director.

Provides production-ready autonomous orchestration for AutoScope:
  1. `HardwareSafetyWatchdog`: continuous hardware envelope monitor (XL430 temps, 12V bus
     voltage, axis online count, hardware error flags, free disk space, camera streaming)
     with immediate safe halt (`POST /api/stage/stop`, `release_torque=False`, AI release)
     and automatic thermal cooldown resume.
  2. `SpatialCooldownLedger`: tracks recently filmed (X, Y) coordinates (default 14 deg
     radius, 15 min cooldown) so the observatory never gets stuck re-filming one tethered
     specimen unless completing an active multi-chapter story.
  3. `StepAndCampChapterFollower`: wildlife-documentary hero follower that executes crisp
     predictive XY centering hops (`pan-px`) between dead-still `1920x1080` Cinema v6.0
     tripod chapters (`camp_xy=True`), links chapters in `catalog.db` with structured tags
     and notes, and hands off across borders smoothly for up to 5 chapters.
  4. `UnsupervisedObservatoryDirector`: multi-day unattended shift runner combining fresh
     pond-water pump cycles, safe Z biological plane locking, full-slide 10x RAW maps,
     mixed Hero Story Following & Crossroads Camping, automated documentary stitching
     (`story_stitcher.py`), and multi-frame SR 1920x1080 still extraction (`photo_enhance.py`).

Run unattended from `observer/`:
    python -m app.vision.story_director --hours 48
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shutil
import signal
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Protocol

import cv2

from app.vision.recorder import RARE_MAX_RECORD_DURATION_S, is_rare_specimen
from app.vision.story_stitcher import assemble_story_documentary

logger = logging.getLogger("autoscope.story_director")

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"

STORY_TARGET_SPECS: dict[str, dict[str, Any]] = {
    "rare_specimen": {
        "mode": "cinema_follow",
        "target_duration_s": 18.0,
        "min_duration_s": 14.0,
        "max_duration_s": float(RARE_MAX_RECORD_DURATION_S),
        "dwell_s": float(RARE_MAX_RECORD_DURATION_S),
        "grace_s": 14.0,
        "lost_timeout_s": 12.0,
        "priority_bonus": 55.0,
    },
    "standard": {
        "mode": "standard",
        "target_duration_s": 10.0,
        "min_duration_s": 8.0,
        "max_duration_s": 16.0,
        "dwell_s": 16.0,
        "grace_s": 8.0,
        "lost_timeout_s": 9.0,
        "priority_bonus": 0.0,
    },
}


def plan_follow_budget_for_track(
    track: Optional[dict[str, Any]],
    objective: str = "10x",
) -> dict[str, Any]:
    """Return documentary follow duration & grace budget for a candidate track.

    Genuinely rare specimens (rotifers, giant 40x/10x macro-swimmers, colonial algae,
    predators, pulsating anchored feeders, etc.) immediately receive an extended
    documentary follow budget (`target_duration_s >= 14.0`, `max_duration_s = 28.0`).
    """
    is_rare, rare_reason = is_rare_specimen(track or {}, objective=objective)
    if (not is_rare) and isinstance(track, dict):
        if bool(track.get("edge_telescoping")):
            is_rare, rare_reason = True, "edge_telescoping"
        elif bool(track.get("is_rotifer_priority")):
            is_rare, rare_reason = True, "rotifer_priority"
        elif bool(track.get("is_rare_specimen")):
            is_rare, rare_reason = True, str(track.get("rarity_reason") or "rare_specimen")
    spec = dict(STORY_TARGET_SPECS["rare_specimen" if is_rare else "standard"])
    spec["is_rare"] = bool(is_rare)
    spec["rarity_reason"] = str(rare_reason or "")
    return spec

BOLD_HERO_TAXA_KEYWORDS = (
    "rotifer",
    "bdelloid",
    "colony",
    "gonium",
    "volvox",
    "pandorina",
    "stentor",
    "vorticella",
    "paramecium",
    "blepharisma",
    "heterotrich",
    "ciliate",
    "predator",
    "tardigrade",
    "nematode",
    "amoeba",
    "euglena",
    "copepod",
    "daphnia",
    "ostracod",
    "gastrotrich",
)

FEEDING_OR_FLEXING_TAXA = (
    "rotifer",
    "bdelloid",
    "vorticella",
    "stentor",
    "colony",
    "gonium",
    "volvox",
    "amoeba",
    "gastrotrich",
)


# ---------------------------------------------------------------------------
# Pluggable AutoScope HTTP Client Protocol & Default Implementation
# ---------------------------------------------------------------------------
class AutoScopeApiError(RuntimeError):
    """Raised when an AutoScope HTTP API call fails or returns an error status."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class AutoScopeClient(Protocol):
    """Dependency-injected AutoScope REST transport interface (100% mockable offline)."""

    def get_stage_status(self) -> dict: ...
    def stop_stage(self, release_torque: bool = False) -> dict: ...
    def move_stage(self, axis: str, target_deg: float) -> dict: ...
    def get_camera_status(self) -> dict: ...
    def get_pump_status(self) -> dict: ...
    def clear_pump(self, seconds: float) -> dict: ...
    def get_vision_status(self) -> dict: ...
    def set_vision_mode(
        self,
        mode: str,
        auto_record: Optional[bool] = None,
        z_chase_enabled: Optional[bool] = None,
        overlay_enabled: Optional[bool] = None,
    ) -> dict: ...
    def lock_vision_target(self, track_id: Optional[int]) -> dict: ...
    def set_vision_mission(
        self,
        preset: Optional[str] = None,
        target_pref: Optional[str] = None,
        z_strategy: Optional[str] = None,
        search_pace: Optional[str] = None,
        min_size_um: Optional[float] = None,
        max_chase_s: Optional[float] = None,
        camp_xy: Optional[bool] = None,
        mode: Optional[str] = None,
        auto_record: Optional[bool] = None,
        z_chase_enabled: Optional[bool] = None,
    ) -> dict: ...
    def set_vision_optics(
        self,
        look_mode: Optional[str] = None,
        digital_zoom: Optional[str] = None,
    ) -> dict: ...
    def pan_px(
        self,
        dx_norm: float,
        dy_norm: float,
        backlash_comp: bool = True,
        stream: bool = False,
    ) -> dict: ...
    def fine_focus(self) -> dict: ...
    def find_bio_plane(self) -> dict: ...
    def set_agent_control(self, active: bool, task: str = "") -> dict: ...
    def start_scan(
        self,
        cols: int = 24,
        rows: int = 24,
        overlap: float = 0.22,
        autofocus_mode: str = "tilt3",
        scope: str = "full_slide",
        look_mode: Optional[str] = "raw",
    ) -> dict: ...
    def get_scans_status(self) -> dict: ...
    def abort_scan(self) -> dict: ...
    def get_scan_hotspots(self, scan_id: str, top_k: int = 8) -> dict: ...
    def goto_scan_point(self, scan_id: str, norm_x: float, norm_y: float, move_z: bool = True) -> dict: ...
    def list_encounters(self, limit: int = 100) -> dict: ...
    def annotate_encounter(
        self,
        enc_id: str,
        taxon_label: Optional[str] = None,
        taxon_confidence: Optional[float] = None,
        behavior_tags: Optional[list[str]] = None,
        agent_notes: Optional[str] = None,
    ) -> dict: ...
    def regrade_encounters(self, enc_id: Optional[str] = None, enc_ids: Optional[list[str]] = None) -> dict: ...
    def list_photos(self, limit: int = 60) -> dict: ...


class HttpAutoScopeClient:
    """Zero-dependency stdlib HTTP client matching exact `observer/app/server.py` API schemas."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout_s: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)

    def _request(
        self,
        method: str,
        path: str,
        payload: Optional[dict[str, Any]] = None,
        timeout_s: Optional[float] = None,
    ) -> dict:
        url = f"{self.base_url}{path}"
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        eff_timeout = float(timeout_s) if timeout_s is not None else self.timeout_s
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    return json.loads(raw) if raw.strip() else {}
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    body = exc.read().decode("utf-8", errors="replace")
                    detail = body[:300]
                except Exception:
                    pass
                detail_low = detail.lower()
                serial_glitch_tokens = (
                    "incorrect status packet",
                    "no status packet",
                    "txrxresult",
                    "corrupt/truncated",
                    "list index out of range",
                    "comm",
                    "busy",
                    "timeout",
                )
                is_transient_serial = (
                    exc.code in (422, 500, 503)
                    and any(tok in detail_low for tok in serial_glitch_tokens)
                )
                if is_transient_serial and attempt < max_attempts:
                    logger.warning(
                        "Transient HTTP %d serial glitch on %s %s (attempt %d/%d): %s — retrying...",
                        exc.code, method, path, attempt, max_attempts, detail[:140],
                    )
                    time.sleep(0.8 * attempt)
                    continue
                raise AutoScopeApiError(
                    f"{method} {path} failed with HTTP {exc.code}: {detail or exc.reason}",
                    status_code=exc.code,
                ) from exc
            except urllib.error.URLError as exc:
                if attempt < max_attempts:
                    time.sleep(0.8 * attempt)
                    continue
                raise AutoScopeApiError(f"{method} {path} connection error: {exc.reason}") from exc
            except Exception as exc:
                raise AutoScopeApiError(f"{method} {path} unexpected error: {exc}") from exc
        raise AutoScopeApiError(f"{method} {path} exhausted retries")

    def get_stage_status(self) -> dict:
        return self._request("GET", "/api/stage/status")

    def stop_stage(self, release_torque: bool = False) -> dict:
        return self._request("POST", "/api/stage/stop", {"release_torque": bool(release_torque)})

    def move_stage(self, axis: str, target_deg: float) -> dict:
        return self._request("POST", "/api/stage/move", {"axis": str(axis).upper(), "target_deg": float(target_deg)})

    def get_camera_status(self) -> dict:
        return self._request("GET", "/api/camera/status")

    def get_pump_status(self) -> dict:
        return self._request("GET", "/api/pump/status")

    def clear_pump(self, seconds: float) -> dict:
        return self._request("POST", "/api/pump/clear", {"seconds": float(seconds)})

    def get_vision_status(self) -> dict:
        return self._request("GET", "/api/vision/status")

    def set_vision_mode(
        self,
        mode: str,
        auto_record: Optional[bool] = None,
        z_chase_enabled: Optional[bool] = None,
        overlay_enabled: Optional[bool] = None,
    ) -> dict:
        body: dict[str, Any] = {"mode": mode}
        if auto_record is not None:
            body["auto_record"] = bool(auto_record)
        if z_chase_enabled is not None:
            body["z_chase_enabled"] = bool(z_chase_enabled)
        if overlay_enabled is not None:
            body["overlay_enabled"] = bool(overlay_enabled)
        return self._request("POST", "/api/vision/mode", body)

    def lock_vision_target(self, track_id: Optional[int]) -> dict:
        return self._request("POST", "/api/vision/lock", {"track_id": track_id})

    def set_vision_mission(
        self,
        preset: Optional[str] = None,
        target_pref: Optional[str] = None,
        z_strategy: Optional[str] = None,
        search_pace: Optional[str] = None,
        min_size_um: Optional[float] = None,
        max_chase_s: Optional[float] = None,
        camp_xy: Optional[bool] = None,
        mode: Optional[str] = None,
        auto_record: Optional[bool] = None,
        z_chase_enabled: Optional[bool] = None,
    ) -> dict:
        body: dict[str, Any] = {}
        if preset is not None:
            body["preset"] = preset
        if target_pref is not None:
            body["target_pref"] = target_pref
        if z_strategy is not None:
            body["z_strategy"] = z_strategy
        if search_pace is not None:
            body["search_pace"] = search_pace
        if min_size_um is not None:
            body["min_size_um"] = float(min_size_um)
        if max_chase_s is not None:
            body["max_chase_s"] = float(max_chase_s)
        if camp_xy is not None:
            body["camp_xy"] = bool(camp_xy)
        if mode is not None:
            body["mode"] = mode
        if auto_record is not None:
            body["auto_record"] = bool(auto_record)
        if z_chase_enabled is not None:
            body["z_chase_enabled"] = bool(z_chase_enabled)
        return self._request("POST", "/api/vision/mission", body)

    def set_vision_optics(
        self,
        look_mode: Optional[str] = None,
        digital_zoom: Optional[str] = None,
    ) -> dict:
        body: dict[str, Any] = {}
        if look_mode is not None:
            body["look_mode"] = look_mode
        if digital_zoom is not None:
            body["digital_zoom"] = str(digital_zoom)
        return self._request("POST", "/api/vision/optics", body)

    def pan_px(
        self,
        dx_norm: float,
        dy_norm: float,
        backlash_comp: bool = True,
        stream: bool = False,
    ) -> dict:
        return self._request(
            "POST",
            "/api/vision/pan-px",
            {
                "dx_norm": round(float(dx_norm), 5),
                "dy_norm": round(float(dy_norm), 5),
                "backlash_comp": bool(backlash_comp),
                "stream": bool(stream),
            },
        )

    def fine_focus(self) -> dict:
        return self._request("POST", "/api/vision/fine-focus", {}, timeout_s=60.0)

    def quick_focus(self, span_deg: Optional[float] = 65.0, full_range: bool = False) -> dict:
        params: dict[str, Any] = {"full_range": "true" if full_range else "false"}
        if span_deg is not None:
            params["span_deg"] = round(float(span_deg), 1)
        q = urllib.parse.urlencode(params)
        return self._request("POST", f"/api/vision/quick-focus?{q}", {}, timeout_s=75.0)

    def find_bio_plane(self) -> dict:
        return self._request("POST", "/api/vision/bio-plane", {}, timeout_s=90.0)

    def set_agent_control(self, active: bool, task: str = "") -> dict:
        return self._request("POST", "/api/agent/control", {"active": bool(active), "task": str(task or "")[:80]})

    def start_scan(
        self,
        cols: int = 24,
        rows: int = 24,
        overlap: float = 0.22,
        autofocus_mode: str = "tilt3",
        scope: str = "full_slide",
        look_mode: Optional[str] = "raw",
    ) -> dict:
        return self._request(
            "POST",
            "/api/scans/start",
            {
                "cols": int(cols),
                "rows": int(rows),
                "overlap": float(overlap),
                "autofocus_mode": autofocus_mode,
                "scope": scope,
                "look_mode": look_mode,
            },
        )

    def get_scans_status(self) -> dict:
        return self._request("GET", "/api/scans/status")

    def abort_scan(self) -> dict:
        return self._request("POST", "/api/scans/abort", {})

    def get_scan_hotspots(self, scan_id: str, top_k: int = 8) -> dict:
        q = urllib.parse.urlencode({"top_k": max(1, min(25, int(top_k)))})
        return self._request("GET", f"/api/scans/{urllib.parse.quote(scan_id)}/hotspots?{q}", timeout_s=60.0)

    def get_scan_specimens(self, scan_id: str) -> dict:
        return self._request("GET", f"/api/scans/{urllib.parse.quote(scan_id)}/specimens", timeout_s=30.0)

    def goto_scan_point(self, scan_id: str, norm_x: float, norm_y: float, move_z: bool = True) -> dict:
        return self._request(
            "POST",
            f"/api/scans/{urllib.parse.quote(scan_id)}/goto",
            {"norm_x": float(norm_x), "norm_y": float(norm_y), "move_z": bool(move_z)},
            timeout_s=30.0,
        )

    def list_encounters(self, limit: int = 100) -> dict:
        q = urllib.parse.urlencode({"limit": max(1, min(500, int(limit)))})
        return self._request("GET", f"/api/encounters?{q}")

    def annotate_encounter(
        self,
        enc_id: str,
        taxon_label: Optional[str] = None,
        taxon_confidence: Optional[float] = None,
        behavior_tags: Optional[list[str]] = None,
        agent_notes: Optional[str] = None,
    ) -> dict:
        body: dict[str, Any] = {}
        if taxon_label is not None:
            body["taxon_label"] = taxon_label
        if taxon_confidence is not None:
            body["taxon_confidence"] = float(taxon_confidence)
        if behavior_tags is not None:
            body["behavior_tags"] = list(behavior_tags)
        if agent_notes is not None:
            body["agent_notes"] = agent_notes
        return self._request("POST", f"/api/encounters/{urllib.parse.quote(enc_id)}/annotate", body)

    def regrade_encounters(self, enc_id: Optional[str] = None, enc_ids: Optional[list[str]] = None) -> dict:
        body: dict[str, Any] = {}
        if enc_id:
            body["enc_id"] = enc_id
        elif enc_ids is not None:
            body["enc_ids"] = [str(x) for x in enc_ids if x]
        return self._request("POST", "/api/encounters/regrade", body, timeout_s=180.0)

    def list_photos(self, limit: int = 60) -> dict:
        q = urllib.parse.urlencode({"limit": max(1, min(200, int(limit)))})
        return self._request("GET", f"/api/photos?{q}")


# ---------------------------------------------------------------------------
# 1. Hardware Safety Watchdog
# ---------------------------------------------------------------------------
@dataclass
class SafetyConfig:
    max_temp_abort_c: float = 58.0
    temp_cooldown_c: float = 55.0
    temp_resume_c: float = 50.0
    bus_voltage_min_v: float = 10.8
    bus_voltage_max_v: float = 13.4
    required_online_axes: int = 3
    min_free_disk_gb: float = 8.0
    require_camera_streaming: bool = True


@dataclass
class SafetyReport:
    ok: bool
    action: Literal["ok", "cooldown", "abort"]
    reasons: list[str] = field(default_factory=list)
    telemetry: dict[str, Any] = field(default_factory=dict)
    halted: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class HardwareSafetyWatchdog:
    """Enforces thermal, power, bus, storage, and camera envelopes with automatic safe halt."""

    def __init__(
        self,
        client: AutoScopeClient,
        config: Optional[SafetyConfig] = None,
        disk_path: Optional[Path] = None,
        disk_usage_fn: Optional[Callable[[Path], Any]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.client = client
        self.config = config or SafetyConfig()
        self.disk_path = Path(disk_path) if disk_path else DEFAULT_DATA_DIR
        self._disk_usage_fn = disk_usage_fn or shutil.disk_usage
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self.halt_history: list[dict] = []

    def _free_disk_gb(self) -> float:
        target = self.disk_path if self.disk_path.exists() else self.disk_path.parent
        usage = self._disk_usage_fn(target)
        free_bytes = getattr(usage, "free", usage[2] if isinstance(usage, tuple) else 0)
        return round(float(free_bytes) / float(1024 ** 3), 2)

    def safe_halt(self, reasons: list[str]) -> bool:
        """Immediately halt stage/scans without dropping Z torque and release AI control."""
        summary = "; ".join(reasons) or "safety breach"
        logger.warning("HardwareSafetyWatchdog SAFE HALT triggered: %s", summary)
        halted = True
        try:
            scans = self.client.get_scans_status()
            if scans.get("running"):
                self.client.abort_scan()
        except Exception:
            pass
        try:
            self.client.stop_stage(release_torque=False)
        except Exception as exc:
            logger.error("Safe halt stop_stage failed: %s", exc)
            halted = False
        try:
            self.client.set_agent_control(False, "")
        except Exception:
            pass
        self.halt_history.append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "reasons": list(reasons),
                "halted": halted,
            }
        )
        return halted

    def check(self, halt_on_breach: bool = True, during_scan: bool = False) -> SafetyReport:
        """Poll stage, camera, and disk health against all hard safety envelopes."""
        cfg = self.config
        abort_reasons: list[str] = []
        cooldown_reasons: list[str] = []
        telemetry: dict[str, Any] = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "max_temp_c": None,
            "bus_voltage_v": None,
            "online_count": 0,
            "hw_errors": [],
            "free_disk_gb": None,
            "camera_streaming": False,
        }

        try:
            st = self.client.get_stage_status()
        except Exception as exc:
            abort_reasons.append(f"stage status unreachable: {exc}")
            st = {}

        try:
            cam = self.client.get_camera_status()
        except Exception as exc:
            abort_reasons.append(f"camera status unreachable: {exc}")
            cam = {}

        try:
            free_gb = self._free_disk_gb()
            telemetry["free_disk_gb"] = free_gb
            if free_gb < cfg.min_free_disk_gb:
                abort_reasons.append(f"disk free {free_gb:.2f} GB < {cfg.min_free_disk_gb:.1f} GB")
        except Exception as exc:
            abort_reasons.append(f"disk check failed: {exc}")

        if st:
            # Debounce transient USB/RS-485 bus packet drops (e.g. 1-poll online_count=1 with zero hw_errors)
            # up to 3 re-polls before triggering a hard SAFE HALT — real hw_errors still abort instantly!
            def _has_hw_err(stage_st: dict) -> bool:
                for ax in (stage_st.get("axes") or []):
                    if (ax.get("hw_errors") or []) or int(ax.get("hw_error") or 0) != 0:
                        return True
                return False

            connected = bool(st.get("connected", False))
            axes = st.get("axes") or []
            online_count = int(st.get("online_count", sum(1 for a in axes if a.get("online"))))
            if (not connected or online_count != cfg.required_online_axes) and not _has_hw_err(st):
                # During an active full-slide scan, give stitcher's own 20s bus-recovery + X-nudge full room
                # to heal before aborting! Outside a scan, nudge X +4 deg on first retry >= 3 when X is online.
                max_polls = 12 if during_scan else 9
                nudged_x = False
                for retry_i in range(1, max_polls + 1):
                    logger.warning(
                        "Transient stage comm dip (connected=%s, online_count=%d/%d) — re-polling %d/%d...",
                        connected, online_count, cfg.required_online_axes, retry_i, max_polls,
                    )
                    if (not during_scan) and (not nudged_x) and retry_i >= 3 and connected:
                        ax_x = next((a for a in axes if a.get("name") == "X"), None)
                        if ax_x and ax_x.get("online") and ax_x.get("position_deg") is not None:
                            nudged_x = True
                            cur_x = float(ax_x["position_deg"])
                            x_hi = ax_x.get("effective_max_deg") if ax_x.get("effective_max_deg") is not None else ax_x.get("max_deg")
                            x_lo = ax_x.get("effective_min_deg") if ax_x.get("effective_min_deg") is not None else ax_x.get("min_deg")
                            nudge_x = cur_x + 4.0
                            if x_hi is not None and nudge_x > float(x_hi) - 1.0:
                                nudge_x = cur_x - 4.0
                            if x_lo is not None:
                                nudge_x = max(float(x_lo) + 1.0, nudge_x)
                            try:
                                logger.warning("Attempting cable-flex recovery nudge: X %.1f -> %.1f deg...", cur_x, nudge_x)
                                self.client.move_stage("X", nudge_x)
                            except Exception as exc:
                                logger.warning("Cable-flex X nudge failed: %s", exc)
                    self._sleep(2.0 if during_scan else 1.8)
                    try:
                        st_retry = self.client.get_stage_status()
                    except Exception:
                        continue
                    if st_retry:
                        st = st_retry
                        connected = bool(st.get("connected", False))
                        axes = st.get("axes") or []
                        online_count = int(st.get("online_count", sum(1 for a in axes if a.get("online"))))
                        if connected and online_count == cfg.required_online_axes:
                            logger.info("Transient stage comm dip recovered (%d/%d axes online).", online_count, cfg.required_online_axes)
                            break
                        if _has_hw_err(st):
                            break

            telemetry["online_count"] = online_count
            if not connected:
                abort_reasons.append("stage controller disconnected")
            if online_count != cfg.required_online_axes:
                abort_reasons.append(f"online_count={online_count} != {cfg.required_online_axes}")

            # Collect hardware errors across all axes
            hw_errs: list[str] = []
            axis_temps: list[float] = []
            for ax in axes:
                ax_name = ax.get("name", "?")
                errs = ax.get("hw_errors") or []
                if errs:
                    hw_errs.extend(f"{ax_name}:{e}" for e in errs)
                elif int(ax.get("hw_error") or 0) != 0:
                    hw_errs.append(f"{ax_name}:code={ax.get('hw_error')}")
                t_val = ax.get("temp_c")
                if t_val is not None and float(t_val) > 0:
                    axis_temps.append(float(t_val))
            telemetry["hw_errors"] = hw_errs
            if hw_errs:
                abort_reasons.append(f"servo hw_errors non-empty ({', '.join(hw_errs)})")

            # Servo temperature envelope
            top_temp = st.get("max_temp_c")
            if top_temp is not None:
                axis_temps.append(float(top_temp))
            max_temp = max(axis_temps) if axis_temps else None
            telemetry["max_temp_c"] = max_temp
            if max_temp is not None:
                if max_temp >= cfg.max_temp_abort_c:
                    abort_reasons.append(f"servo temp {max_temp:.1f} C >= {cfg.max_temp_abort_c:.1f} C abort limit")
                elif max_temp >= cfg.temp_cooldown_c:
                    cooldown_reasons.append(f"servo temp {max_temp:.1f} C >= {cfg.temp_cooldown_c:.1f} C cooldown threshold")

            # 12V Dynamixel bus voltage envelope
            bus_v = st.get("bus_voltage_v")
            telemetry["bus_voltage_v"] = bus_v
            if bus_v is None:
                if connected and online_count > 0:
                    abort_reasons.append("bus_voltage_v missing")
            else:
                v_f = float(bus_v)
                if v_f < cfg.bus_voltage_min_v or v_f > cfg.bus_voltage_max_v:
                    abort_reasons.append(
                        f"bus_voltage_v {v_f:.2f} V outside [{cfg.bus_voltage_min_v:.1f}, {cfg.bus_voltage_max_v:.1f}] V"
                    )

        streaming = bool(cam.get("streaming", False))
        telemetry["camera_streaming"] = streaming
        if cfg.require_camera_streaming and not streaming:
            abort_reasons.append("camera streaming == False")

        if abort_reasons:
            reasons = abort_reasons + cooldown_reasons
            halted = self.safe_halt(reasons) if halt_on_breach else False
            return SafetyReport(ok=False, action="abort", reasons=reasons, telemetry=telemetry, halted=halted)

        if cooldown_reasons:
            halted = self.safe_halt(cooldown_reasons) if halt_on_breach else False
            return SafetyReport(ok=False, action="cooldown", reasons=cooldown_reasons, telemetry=telemetry, halted=halted)

        return SafetyReport(ok=True, action="ok", reasons=[], telemetry=telemetry, halted=False)

    def wait_for_thermal_cooldown(
        self,
        max_wait_s: float = 600.0,
        poll_interval_s: float = 15.0,
        stop_flag: Optional[Callable[[], bool]] = None,
    ) -> SafetyReport:
        """Pause safely until servo temperatures cool below `temp_resume_c` or a hard fault occurs."""
        deadline = self._monotonic() + max(1.0, float(max_wait_s))
        last_report = self.check(halt_on_breach=False)
        while self._monotonic() < deadline:
            if stop_flag is not None and stop_flag():
                return SafetyReport(
                    ok=False,
                    action="abort",
                    reasons=["shutdown requested during thermal cooldown"],
                    telemetry=last_report.telemetry,
                )
            rep = self.check(halt_on_breach=False)
            last_report = rep
            if rep.action == "abort":
                self.safe_halt(rep.reasons)
                return rep
            cur_temp = rep.telemetry.get("max_temp_c")
            if rep.ok and (cur_temp is None or float(cur_temp) <= self.config.temp_resume_c):
                logger.info("Thermal cooldown complete (max_temp_c=%s C) — resuming safely.", cur_temp)
                return rep
            self._sleep(max(0.05, float(poll_interval_s)))

        timeout_reasons = [f"thermal cooldown exceeded {max_wait_s:.0f} s (last temp={last_report.telemetry.get('max_temp_c')})"]
        self.safe_halt(timeout_reasons)
        return SafetyReport(ok=False, action="abort", reasons=timeout_reasons, telemetry=last_report.telemetry, halted=True)


# ---------------------------------------------------------------------------
# 2. Spatial Diversity Cooldown Ledger
# ---------------------------------------------------------------------------
@dataclass
class CooldownEntry:
    x_deg: float
    y_deg: float
    recorded_mono: float
    recorded_at: str
    story_id: Optional[str] = None
    label: str = ""


class SpatialCooldownLedger:
    """Prevents re-filming the same (X, Y) patch within `radius_deg` for `cooldown_s` seconds,
    while allowing an active story (`active_story_id`) to finish its multi-chapter sequence."""

    def __init__(
        self,
        radius_deg: float = 14.0,
        cooldown_s: float = 900.0,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.radius_deg = max(0.5, float(radius_deg))
        self.cooldown_s = max(1.0, float(cooldown_s))
        self._monotonic = monotonic_fn
        self._entries: list[CooldownEntry] = []

    def _prune(self) -> None:
        cutoff = self._monotonic() - self.cooldown_s
        self._entries = [e for e in self._entries if e.recorded_mono >= cutoff]

    def record_visit(
        self,
        x_deg: float,
        y_deg: float,
        story_id: Optional[str] = None,
        label: str = "",
    ) -> None:
        self._prune()
        self._entries.append(
            CooldownEntry(
                x_deg=float(x_deg),
                y_deg=float(y_deg),
                recorded_mono=self._monotonic(),
                recorded_at=datetime.now().isoformat(timespec="seconds"),
                story_id=story_id,
                label=label,
            )
        )

    def remaining_cooldown_s(
        self,
        x_deg: float,
        y_deg: float,
        active_story_id: Optional[str] = None,
    ) -> float:
        self._prune()
        now = self._monotonic()
        max_rem = 0.0
        for e in self._entries:
            if active_story_id and e.story_id == active_story_id:
                continue
            if math.hypot(float(x_deg) - e.x_deg, float(y_deg) - e.y_deg) <= self.radius_deg:
                rem = max(0.0, self.cooldown_s - (now - e.recorded_mono))
                if rem > max_rem:
                    max_rem = rem
        return round(max_rem, 1)

    def is_on_cooldown(
        self,
        x_deg: float,
        y_deg: float,
        active_story_id: Optional[str] = None,
    ) -> bool:
        return self.remaining_cooldown_s(x_deg, y_deg, active_story_id=active_story_id) > 0.0

    def filter_fresh_points(
        self,
        points: list[dict],
        active_story_id: Optional[str] = None,
    ) -> list[dict]:
        return [
            p
            for p in points
            if not self.is_on_cooldown(float(p.get("x_deg", 0.0)), float(p.get("y_deg", 0.0)), active_story_id=active_story_id)
        ]

    def snapshot(self) -> list[dict]:
        self._prune()
        now = self._monotonic()
        return [
            {
                "x_deg": round(e.x_deg, 2),
                "y_deg": round(e.y_deg, 2),
                "story_id": e.story_id,
                "label": e.label,
                "recorded_at": e.recorded_at,
                "remaining_s": round(max(0.0, self.cooldown_s - (now - e.recorded_mono)), 1),
            }
            for e in self._entries
        ]


# ---------------------------------------------------------------------------
# 3. Step-and-Camp Documentary Chapter Follower
# ---------------------------------------------------------------------------
@dataclass
class ChapterRecord:
    chapter_num: int
    story_id: str
    encounter_id: str
    video_path: str
    chapter_label: str
    taxon_label: str
    stage_xyz: dict[str, float]
    pan_delta: list[float]
    exit_reason: str
    duration_s: float = 0.0
    quality_score: float = 0.0


@dataclass
class StoryResult:
    story_id: str
    title: str
    taxon_label: str
    chapters: list[ChapterRecord] = field(default_factory=list)
    stop_reason: str = "completed"
    skipped_cooldown: bool = False
    stitched_path: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "story_id": self.story_id,
            "title": self.title,
            "taxon_label": self.taxon_label,
            "chapters": [asdict(c) for c in self.chapters],
            "stop_reason": self.stop_reason,
            "skipped_cooldown": self.skipped_cooldown,
            "stitched_path": self.stitched_path,
        }


def _extract_stage_xyz(stage_status: dict) -> dict[str, float]:
    axes = {a.get("name"): a for a in (stage_status.get("axes") or [])}
    return {
        "x_deg": round(float((axes.get("X") or {}).get("position_deg") or 0.0), 2),
        "y_deg": round(float((axes.get("Y") or {}).get("position_deg") or 0.0), 2),
        "z_deg": round(float((axes.get("Z") or {}).get("position_deg") or 0.0), 2),
    }


def _extract_active_objective(
    stage_status: Optional[dict] = None,
    vision_status: Optional[dict] = None,
) -> Optional[str]:
    """Extract normalized active objective name (e.g. '10x', '40x', '100x') from stage or vision status."""
    if isinstance(stage_status, dict):
        raw = stage_status.get("active_objective")
        if not raw:
            cal = stage_status.get("calibration")
            if isinstance(cal, dict):
                raw = cal.get("active_objective")
        if raw:
            norm = str(raw).strip().lower()
            if norm:
                return norm
    if isinstance(vision_status, dict):
        raw = vision_status.get("active_objective")
        if raw:
            norm = str(raw).strip().lower()
            if norm:
                return norm
    return None


def _track_center_px(track: dict, frame_size: tuple[int, int] = (1920, 1080)) -> tuple[float, float]:
    """Return `(cx, cy)` in full-frame pixels, falling back to `bbox` midpoint if `cx`/`cy` are omitted."""
    fw, fh = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
    cx = track.get("cx")
    cy = track.get("cy")
    bbox = track.get("bbox")
    if (cx is None or cy is None) and isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        bx, by, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        if cx is None:
            cx = bx + bw * 0.5
        if cy is None:
            cy = by + bh * 0.5
    return (
        float(fw * 0.5 if cx is None else cx),
        float(fh * 0.5 if cy is None else cy),
    )


def _stage_is_moving(stage_status: dict) -> bool:
    if bool(stage_status.get("any_moving")):
        return True
    return any(bool(a.get("moving")) for a in (stage_status.get("axes") or []))


def _extract_frame_sharpness(vision_status: dict) -> float:
    fm = vision_status.get("frame_metrics") or {}
    if fm.get("frame_sharpness") is not None:
        return float(fm["frame_sharpness"])
    foc = vision_status.get("focus") or {}
    if foc.get("sharpness") is not None:
        return float(foc["sharpness"])
    return 0.0


def _infer_chapter_subtitle(chapter_num: int, track: Optional[dict], exit_reason: str) -> str:
    """Create a concise, documentary-style subtitle pill label for chapter `chapter_num`."""
    speed = float((track or {}).get("speed_um_s") or 0.0)
    taxon = str((track or {}).get("taxon_label") or "").lower()
    if any(k in taxon for k in ("rotifer", "vorticella", "stentor")):
        if chapter_num == 1:
            behavior = "Foraging"
        elif speed >= 35.0:
            behavior = "Repositioning"
        else:
            behavior = "Feeding Strike" if chapter_num % 2 == 0 else "Corona Sweep"
    elif any(k in taxon for k in ("colony", "gonium", "volvox")):
        behavior = "Colony Drift" if chapter_num == 1 else ("Tumbling Arc" if exit_reason == "edge_approach" else "Solar Glide")
    elif speed >= 75.0:
        behavior = "Rapid Pursuit" if chapter_num > 1 else "Cruising"
    elif speed >= 22.0:
        behavior = "Foraging" if chapter_num == 1 else ("Territory Crossing" if exit_reason == "edge_approach" else "Exploring")
    else:
        behavior = "Habitat Grazing" if chapter_num == 1 else "Close Inspection"
    return f"Chapter {chapter_num} \u00b7 {behavior}"


class SpecimenRevisitQueue:
    """Persistent priority queue of cool, rare, or unfamiliar organism habitats for return expeditions."""

    RARE_TAXA_KEYWORDS = (
        "rotifer",
        "gonium",
        "vorticella",
        "stentor",
        "paramecium",
        "amoeba",
        "euglena",
        "diatom",
        "predat",
        "colonial",
        "volvox",
        "unfamiliar",
        "coccoid",
        "desmid",
        "arcella",
    )

    def __init__(
        self,
        store_path: Path,
        monotonic_fn: Callable[[], float] = time.monotonic,
        max_items: int = 24,
        merge_radius_deg: float = 10.0,
    ) -> None:
        self.store_path = Path(store_path)
        self._monotonic = monotonic_fn
        self.max_items = max(4, int(max_items))
        self.merge_radius_deg = float(merge_radius_deg)
        self._entries: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.store_path.exists():
            return
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self._entries = [d for d in data if isinstance(d, dict) and "x_deg" in d and "y_deg" in d]
        except Exception:
            self._entries = []

    def _save(self) -> None:
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.store_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._entries, indent=2), encoding="utf-8")
            os.replace(tmp, self.store_path)
        except Exception:
            pass

    @classmethod
    def compute_novelty_score(
        cls,
        label: str,
        quality_score: float = 0.0,
        source: str = "clip",
        multi_org: int = 1,
        starred: bool = False,
    ) -> float:
        low = str(label or "").lower()
        score = float(quality_score or 0.0)
        if any(k in low for k in cls.RARE_TAXA_KEYWORDS):
            score += 20.0
        if int(multi_org or 0) >= 2:
            score += min(16.0, 6.0 * int(multi_org))
        if starred:
            score += 14.0
        if source == "map":
            score = max(score, 86.0) + 12.0
        return round(score, 1)

    def record_sighting(
        self,
        x_deg: float,
        y_deg: float,
        z_deg: Optional[float],
        label: str,
        quality_score: float = 0.0,
        source: str = "clip",
        multi_org: int = 1,
        starred: bool = False,
        encounter_id: Optional[str] = None,
    ) -> dict[str, Any]:
        novelty = self.compute_novelty_score(
            label=label, quality_score=quality_score, source=source, multi_org=multi_org, starred=starred
        )
        for existing in self._entries:
            if math.hypot(float(existing["x_deg"]) - float(x_deg), float(existing["y_deg"]) - float(y_deg)) <= self.merge_radius_deg:
                if novelty >= float(existing.get("novelty_score") or 0.0):
                    existing["novelty_score"] = novelty
                    existing["label"] = str(label or existing.get("label") or "Specimen")
                    existing["source"] = source
                    if z_deg is not None:
                        existing["z_deg"] = round(float(z_deg), 2)
                    if encounter_id:
                        existing["encounter_id"] = str(encounter_id)
                existing["updated_at"] = datetime.now().isoformat(timespec="seconds")
                self._save()
                return existing

        entry: dict[str, Any] = {
            "x_deg": round(float(x_deg), 2),
            "y_deg": round(float(y_deg), 2),
            "z_deg": round(float(z_deg), 2) if z_deg is not None else None,
            "label": str(label or "Specimen")[:64],
            "source": source,
            "novelty_score": novelty,
            "visits": 0,
            "hits": 0,
            "last_visited_mono": -1e9,
            "encounter_id": str(encounter_id) if encounter_id else None,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        self._entries.append(entry)
        self._entries.sort(key=lambda r: float(r.get("novelty_score") or 0.0), reverse=True)
        self._entries = self._entries[: self.max_items]
        self._save()
        return entry

    def pick_next_target(self, cooldown_s: float = 2400.0) -> Optional[dict[str, Any]]:
        now = self._monotonic()
        best: Optional[dict[str, Any]] = None
        best_rank = -1e9
        for entry in self._entries:
            last_v = float(entry.get("last_visited_mono", -1e9))
            if last_v > -1e8 and (now - last_v) < float(cooldown_s):
                continue
            visits = int(entry.get("visits") or 0)
            hits = int(entry.get("hits") or 0)
            rank = float(entry.get("novelty_score") or 0.0) - (12.0 * visits) + (8.0 * hits)
            if rank > best_rank:
                best_rank = rank
                best = entry
        if best is None:
            return None
        out = dict(best)
        out["is_revisit_specimen"] = True
        out["aoi_score"] = max(60.0, float(best.get("novelty_score") or 60.0))
        return out

    def mark_visit(self, x_deg: float, y_deg: float, produced_activity: bool) -> None:
        now = self._monotonic()
        for entry in self._entries:
            if math.hypot(float(entry["x_deg"]) - float(x_deg), float(entry["y_deg"]) - float(y_deg)) <= self.merge_radius_deg:
                entry["visits"] = int(entry.get("visits") or 0) + 1
                if produced_activity:
                    entry["hits"] = int(entry.get("hits") or 0) + 1
                entry["last_visited_mono"] = now
                entry["updated_at"] = datetime.now().isoformat(timespec="seconds")
                self._save()
                return

    def clear_on_pump(self) -> None:
        """Clear pre-pump specimen locations once fresh pond water flushes the slide."""
        if self._entries:
            self._entries.clear()
            self._save()

    @property
    def count(self) -> int:
        return len(self._entries)


class StepAndCampChapterFollower:
    """Dead-still tripod chapter follower with predictive XY re-centering hops between chapters."""

    def __init__(
        self,
        client: AutoScopeClient,
        watchdog: Optional[HardwareSafetyWatchdog] = None,
        cooldown_ledger: Optional[SpatialCooldownLedger] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
        story_id_fn: Optional[Callable[[], str]] = None,
        filming_look_mode: Optional[str] = None,
    ) -> None:
        self.client = client
        self.watchdog = watchdog
        self.cooldown_ledger = cooldown_ledger or SpatialCooldownLedger(monotonic_fn=monotonic_fn)
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._story_counter = 0
        self._story_id_fn = story_id_fn
        self._tilt_plane_ab: Optional[tuple[float, float]] = None
        self._filming_look_mode: Optional[str] = filming_look_mode
        self._active_objective: Optional[str] = None

    def _resolve_active_objective(
        self,
        stage_status: Optional[dict] = None,
        vision_status: Optional[dict] = None,
    ) -> str:
        """Resolve active objective from provided status, live stage/vision status, or cached `_active_objective`."""
        obj = _extract_active_objective(stage_status=stage_status, vision_status=vision_status)
        if not obj:
            try:
                st = self.client.get_stage_status()
                obj = _extract_active_objective(stage_status=st)
            except Exception:
                obj = None
        if not obj:
            try:
                vis = self.client.get_vision_status()
                obj = _extract_active_objective(vision_status=vis)
            except Exception:
                obj = None
        if obj:
            self._active_objective = obj
            return obj
        return str(self._active_objective or "10x").strip().lower()

    def _preferred_filming_look(
        self,
        stage_status: Optional[dict] = None,
        vision_status: Optional[dict] = None,
    ) -> str:
        """Select objective-appropriate optical look mode ('raw_wb' on 40x/100x oblique, 'darkfield' on 10x/4x)."""
        if self._filming_look_mode:
            ov = str(self._filming_look_mode).strip().lower()
            if ov and ov != "auto":
                return ov
        obj = self._resolve_active_objective(stage_status=stage_status, vision_status=vision_status)
        if obj in ("40x", "100x"):
            return "raw_wb"
        return "darkfield"

    def set_tilt_plane(self, slope_x: float, slope_y: float) -> None:
        """Store physical slide Z(X,Y) tilt slopes (a, b) for zero-delay post-pan Z feed-forward."""
        ax, ay = float(slope_x), float(slope_y)
        if abs(ax) <= 2.2 and abs(ay) <= 1.2:
            self._tilt_plane_ab = (ax, ay)

    @staticmethod
    def compute_tilt_feedforward_dz(
        dx_deg: float,
        dy_deg: float,
        tilt_ab: Optional[tuple[float, float]],
        z_now: float,
        z_min: Optional[float] = None,
        z_max: Optional[float] = None,
        max_step_deg: float = 15.0,
    ) -> float:
        """Compute clamped 3D slide-tilt Z compensation for an XY follow pan."""
        if tilt_ab is None:
            return 0.0
        dz = float(tilt_ab[0]) * float(dx_deg) + float(tilt_ab[1]) * float(dy_deg)
        dz = max(-abs(max_step_deg), min(abs(max_step_deg), dz))
        z_tgt = float(z_now) + dz
        if z_min is not None:
            z_tgt = max(float(z_min) + 5.0, z_tgt)
        if z_max is not None:
            z_tgt = min(float(z_max) - 5.0, z_tgt)
        return float(z_tgt - float(z_now))

    def _next_story_id(self) -> str:
        if self._story_id_fn is not None:
            return str(self._story_id_fn())
        self._story_counter += 1
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"story_{stamp}_{self._story_counter:02d}"

    def _get_frame_size(self) -> tuple[int, int]:
        try:
            cam = self.client.get_camera_status()
            w = int(cam.get("width") or 0)
            h = int(cam.get("height") or 0)
            if w >= 160 and h >= 120:
                return w, h
        except Exception:
            pass
        return 1920, 1080

    @staticmethod
    def select_hero_subject(
        tracks: list[dict],
        frame_size: tuple[int, int] = (1920, 1080),
        exclude_track_ids: Optional[set[int]] = None,
        min_size_um: float = 16.0,
        min_focus_score: float = 450.0,
        min_confidence: float = 0.45,
        objective: str = "10x",
    ) -> Optional[dict]:
        """Score active non-static tracks and pick the boldest wildlife documentary lead."""
        fw, fh = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
        excl = exclude_track_ids or set()
        best_score = -1.0
        best_track: Optional[dict] = None

        for tr in tracks or []:
            if not isinstance(tr, dict):
                continue
            if tr.get("is_static_bg"):
                continue
            tid = tr.get("track_id")
            if tid in excl:
                continue
            if int(tr.get("misses") or 0) > 2:
                continue

            focus = float(tr.get("focus_score") or 0.0)
            if focus < min_focus_score:
                continue
            conf = float(tr.get("confidence") or 0.0)
            if conf < min_confidence:
                continue

            diam = float(tr.get("equiv_diam_um") or 0.0)
            taxon_raw = f"{tr.get('taxon_label') or ''} {tr.get('taxon_group') or ''}".lower()
            is_bold_taxon = any(k in taxon_raw for k in BOLD_HERO_TAXA_KEYWORDS)
            is_rare, rare_reason = is_rare_specimen(tr, objective=objective)
            if diam < min_size_um and not (is_bold_taxon and diam >= max(14.0, min_size_um * 0.72)) and not (is_rare and diam >= 12.0):
                continue

            speed = float(tr.get("speed_um_s") or 0.0)
            net_disp = float(tr.get("net_disp_um") or 0.0)
            travel = float(tr.get("total_travel_um") or 0.0)
            rel_disp = float(tr.get("rel_disp_1s_px") or 0.0)
            area_puls = float(tr.get("area_pulsation_ratio") or 0.0)
            extent_puls = float(tr.get("extent_pulsation_ratio") or 0.0)
            hits = int(tr.get("hits") or 0)
            is_feeding_taxon = any(k in taxon_raw for k in FEEDING_OR_FLEXING_TAXA)
            is_pulsating = (area_puls >= 0.24) or (extent_puls >= 0.24)

            is_active = (
                net_disp >= 12.0
                or (speed >= 12.0 and travel >= 18.0 and net_disp >= 6.0)
                or (rel_disp >= 6.0 and net_disp >= 6.0)
                or (is_feeding_taxon and diam >= 30.0 and hits >= 5 and (rel_disp >= 3.0 or travel >= 10.0 or net_disp >= 5.0))
                or (is_rare and is_pulsating and hits >= 4)
            )
            if not is_active:
                continue

            # Weighted documentary hero score
            size_pts = min(45.0, (min(diam, 160.0) / 36.0) * 28.0)
            focus_pts = min(35.0, ((focus - min_focus_score) / 2800.0) * 20.0 + 15.0)
            if (is_feeding_taxon or is_pulsating) and speed < 15.0:
                motion_pts = 20.0
            else:
                # Peak reward for readable, cinematic locomotion (15..160 um/s)
                motion_pts = min(28.0, (min(speed, 160.0) / 55.0) * 22.0 + min(6.0, net_disp / 20.0))
            taxon_pts = 18.0 if any(k in taxon_raw for k in ("rotifer", "colony", "gonium", "volvox", "stentor", "tardigrade")) else (10.0 if is_bold_taxon else 0.0)
            rare_pts = 35.0 if is_rare else 0.0
            conf_pts = conf * 18.0 + min(6.0, hits * 0.6)

            nx = float(tr.get("cx") or fw * 0.5) / float(fw)
            ny = float(tr.get("cy") or fh * 0.5) / float(fh)
            margin = min(nx, ny, 1.0 - nx, 1.0 - ny)
            frame_w = 1.0 if margin >= 0.12 else (0.78 if margin >= 0.05 else 0.45)

            score = (size_pts + focus_pts + motion_pts + taxon_pts + rare_pts + conf_pts) * frame_w
            if score > best_score:
                best_score = score
                budget = plan_follow_budget_for_track(tr, objective=objective)
                cand = dict(tr)
                cand["hero_score"] = round(score, 2)
                cand["is_rare_specimen"] = bool(is_rare)
                cand["rarity_reason"] = str(rare_reason or "")
                cand["target_duration_s"] = float(budget["target_duration_s"])
                cand["max_duration_s"] = float(budget["max_duration_s"])
                best_track = cand

        return best_track

    @staticmethod
    def is_border_edge_track(
        track: dict,
        frame_size: tuple[int, int] = (1920, 1080),
        edge_margin: float = 0.12,
    ) -> bool:
        """Return True when a track is border-clipped, touches the outer frame rim, or centers within `edge_margin`."""
        if bool(track.get("border_clipped")) or bool(track.get("is_border_clipped")):
            return True
        fw, fh = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
        bbox = track.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            bx, by, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
            if bx <= 24.0 or by <= 20.0 or (bx + bw) >= (fw - 24.0) or (by + bh) >= (fh - 20.0):
                return True
        cx, cy = _track_center_px(track, frame_size=frame_size)
        nx = cx / float(fw)
        ny = cy / float(fh)
        m = float(edge_margin)
        return (nx <= m) or (nx >= 1.0 - m) or (ny <= m) or (ny >= 1.0 - m)

    @staticmethod
    def select_odd_follow_subject(
        tracks: list[dict],
        frame_size: tuple[int, int] = (1920, 1080),
        min_focus_score: float = 750.0,
        objective: str = "10x",
    ) -> Optional[dict]:
        """Identify rotifers, genuinely rare specimens, border-edge telescoping macro-organisms, or bold macro
        creatures worth an extended continuous smooth XY-following shot (`cinema_follow`, 14-28s stabilized pan)."""
        fw, fh = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
        ODD_KEYWORDS = (
            "rotifer", "stentor", "vorticella", "gonium", "volvox", "colonial",
            "amoeba", "euglena", "spirostomum", "paramecium", "tardigrade",
            "nematode", "worm", "predat", "elongate", "spindle", "frontonia",
            "bursaria", "desmid", "arcella",
        )
        best_score = -1.0
        best_tr: Optional[dict] = None
        for tr in tracks or []:
            if not isinstance(tr, dict) or tr.get("is_static_bg"):
                continue
            if int(tr.get("misses") or 0) > 2:
                continue
            focus = float(tr.get("focus_score") or 0.0)
            if focus < min_focus_score:
                continue
            hits = int(tr.get("hits") or 0)
            if hits < 4:
                continue
            diam = float(tr.get("equiv_diam_um") or 0.0)
            speed = float(tr.get("speed_um_s") or 0.0)
            net_disp = float(tr.get("net_disp_um") or 0.0)
            travel = float(tr.get("total_travel_um") or 0.0)
            rel_disp = float(tr.get("rel_disp_1s_px") or 0.0)
            area_puls = float(tr.get("area_pulsation_ratio") or 0.0)
            extent_puls = float(tr.get("extent_pulsation_ratio") or 0.0)
            # Compute aspect ratio & major axis extent from bbox if present
            aspect = 1.0
            major_um = float(tr.get("major_um") or 0.0)
            bbox = tr.get("bbox")
            if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                bw = max(1.0, float(bbox[2]))
                bh = max(1.0, float(bbox[3]))
                aspect = max(bw / bh, bh / bw)
                if major_um <= 0.0:
                    area_px_v = float(tr.get("area_px") or 0.0)
                    if diam > 0.0 and area_px_v > 1.0:
                        eq_diam_px = 2.0 * math.sqrt(area_px_v / math.pi)
                        major_um = max(bw, bh) * (diam / max(1.0, eq_diam_px))
                    elif diam > 0.0:
                        major_um = diam * math.sqrt(max(1.0, aspect))
            taxon_raw = f"{tr.get('taxon_label') or ''} {tr.get('taxon_group') or ''}".lower()
            is_rare, rare_reason = is_rare_specimen(tr, objective=objective)
            is_edge = StepAndCampChapterFollower.is_border_edge_track(tr, frame_size=frame_size, edge_margin=0.12)
            is_pulsating = (area_puls >= 0.22) or (extent_puls >= 0.18)
            is_edge_telescoping = bool(
                is_edge
                and (diam >= 30.0 or major_um >= 60.0)
                and focus >= 900.0
                and hits >= 5
                and (is_pulsating or net_disp >= 12.0 or ("rotifer" in taxon_raw))
            )
            is_rotifer = ("rotifer" in taxon_raw) or (diam >= 34.0 and aspect >= 1.75 and 5.0 <= speed <= 55.0)
            is_odd_taxon = any(k in taxon_raw for k in ODD_KEYWORDS)
            is_bold_macro = diam >= 26.0
            is_odd_shape = (aspect >= 2.15 and diam >= 18.0)
            if not (is_edge_telescoping or is_rotifer or is_rare or is_odd_taxon or is_bold_macro or is_odd_shape):
                continue
            # Must be genuinely alive/moving or actively telescoping/pulsating (never hyper-twitchy >125 um/s darts)
            is_moving = (
                is_edge_telescoping
                or net_disp >= 10.0
                or (speed >= 6.0 and travel >= 14.0)
                or (is_rotifer and (rel_disp >= 3.0 or travel >= 8.0 or net_disp >= 5.0 or is_pulsating))
                or ((is_odd_taxon or is_rare) and is_pulsating and hits >= 4 and focus >= 750.0)
                or (is_rare and speed >= 5.0)
            )
            if (not is_moving) or speed > 135.0:
                continue
            odd_pts = (
                62.0 if is_edge_telescoping
                else (56.0 if (is_rotifer or is_rare) else (40.0 if is_odd_taxon else (28.0 if is_bold_macro else 24.0)))
            )
            eff_size_um = max(diam, major_um * 0.55)
            size_pts = min(30.0, (min(eff_size_um, 140.0) / 40.0) * 20.0)
            focus_pts = min(20.0, math.log1p(max(0.0, focus)) * 2.0)
            # Smooth trackable cruise speeds (6-65 um/s) or rhythmic telescoping pulsation
            cruise_pts = 15.0 if (6.0 <= speed <= 65.0) else 6.0
            puls_pts = min(14.0, max(area_puls, extent_puls) * 20.0) if is_pulsating else 0.0
            score = odd_pts + size_pts + focus_pts + cruise_pts + puls_pts
            if score > best_score:
                best_score = score
                cand = dict(tr)
                cand["odd_follow_score"] = round(score, 1)
                cand["is_rotifer_priority"] = bool(is_rotifer or is_edge_telescoping)
                cand["edge_telescoping"] = bool(is_edge_telescoping)
                cand["border_edge_candidate"] = bool(is_edge)
                budget = plan_follow_budget_for_track(cand, objective=objective)
                cand["is_rare_specimen"] = bool(budget["is_rare"])
                cand["rarity_reason"] = str(budget["rarity_reason"] or rare_reason or "")
                cand["target_duration_s"] = float(budget["target_duration_s"])
                cand["max_duration_s"] = float(budget["max_duration_s"])
                if is_edge_telescoping:
                    cand["odd_follow_reason"] = "edge_telescoping"
                elif budget["is_rare"]:
                    cand["odd_follow_reason"] = str(budget["rarity_reason"] or "rare_specimen")
                best_tr = cand
        return best_tr if (best_tr is not None and best_score >= 45.0) else None

    @staticmethod
    def is_in_safe_box(
        track: dict,
        frame_size: tuple[int, int] = (1920, 1080),
        low: float = 0.35,
        high: float = 0.65,
    ) -> bool:
        fw, fh = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
        cx, cy = _track_center_px(track, frame_size=frame_size)
        nx = cx / float(fw)
        ny = cy / float(fh)
        return (low <= nx <= high) and (low <= ny <= high)

    @staticmethod
    def is_near_edge(
        track: dict,
        frame_size: tuple[int, int] = (1920, 1080),
        margin: float = 0.18,
    ) -> bool:
        fw, fh = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
        cx, cy = _track_center_px(track, frame_size=frame_size)
        nx = cx / float(fw)
        ny = cy / float(fh)
        return (nx <= margin) or (nx >= 1.0 - margin) or (ny <= margin) or (ny >= 1.0 - margin)

    @staticmethod
    def compute_pan_to_center(
        track: dict,
        frame_size: tuple[int, int] = (1920, 1080),
        lead_s: float = 0.45,
        max_pan_norm: float = 0.35,
    ) -> tuple[float, float]:
        """Compute grab-to-pan `(dx_norm, dy_norm)` to pull the predicted organism position to (0.5, 0.5).

        Sign verified against `AutonomyController.pan_by_screen_delta`:
          `dx_norm > 0` drags the specimen RIGHT on screen, so an organism at `norm_x > 0.5`
          needs `dx_norm = 0.5 - pred_x < 0` to pull it LEFT back to screen center.
        Clamped strictly to `<= max_pan_norm` (0.35 frame) so we never overshoot off-screen!
        """
        fw, fh = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
        cx, cy = _track_center_px(track, frame_size=frame_size)
        nx = cx / float(fw)
        ny = cy / float(fh)
        vx_norm = float(track.get("vx_px_s", 0.0)) / float(fw)
        vy_norm = float(track.get("vy_px_s", 0.0)) / float(fh)

        pred_x = nx + vx_norm * float(lead_s)
        pred_y = ny + vy_norm * float(lead_s)

        dx = 0.5 - pred_x
        dy = 0.5 - pred_y

        mag = math.hypot(dx, dy)
        lim = max(0.05, float(max_pan_norm))
        if mag > lim:
            scale = lim / mag
            dx *= scale
            dy *= scale
        return round(dx, 4), round(dy, 4)

    @staticmethod
    def compute_edge_centering_pan(
        track: dict,
        frame_size: tuple[int, int] = (1920, 1080),
        stage_status: Optional[dict] = None,
        max_pan_norm: float = 0.38,
    ) -> tuple[float, float]:
        """Compute one gentle, stage-bounds-clamped `pan_px` nudge to pull a border-edge organism dead-center."""
        if isinstance(stage_status, dict) and stage_status.get("connected") is False:
            return 0.0, 0.0
        dx, dy = StepAndCampChapterFollower.compute_pan_to_center(
            track, frame_size=frame_size, lead_s=0.0, max_pan_norm=max_pan_norm
        )
        if not isinstance(stage_status, dict):
            return dx, dy
        cal = stage_status.get("calibration") or {}
        obj_name = _extract_active_objective(stage_status=stage_status) or "10x"
        obj_cfg = (cal.get("objectives") or {}).get(obj_name) or {}
        mat = obj_cfg.get("deg_per_px_matrix")
        if (
            isinstance(mat, (list, tuple))
            and len(mat) == 2
            and all(isinstance(row, (list, tuple)) and len(row) == 2 for row in mat)
        ):
            fw, fh = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
            res_scale = max(0.25, float(fw) / 1280.0)
            cam_dx_1280 = (dx * float(fw)) / res_scale
            cam_dy_1280 = (dy * float(fh)) / res_scale
            m00, m01 = float(mat[0][0]), float(mat[0][1])
            m10, m11 = float(mat[1][0]), float(mat[1][1])
            d_sx = -(m00 * cam_dx_1280 + m01 * cam_dy_1280)
            d_sy = -(m10 * cam_dx_1280 + m11 * cam_dy_1280)
            ax_map = {a.get("name"): a for a in (stage_status.get("axes") or []) if isinstance(a, dict)}
            scale_lim = 1.0
            for ax_name, d_s in (("X", d_sx), ("Y", d_sy)):
                if abs(d_s) < 1e-6:
                    continue
                ax_d = ax_map.get(ax_name) or {}
                pos = ax_d.get("position_deg")
                if pos is None:
                    continue
                pos_f = float(pos)
                lo = ax_d.get("effective_min_deg") if ax_d.get("effective_min_deg") is not None else ax_d.get("min_deg")
                hi = ax_d.get("effective_max_deg") if ax_d.get("effective_max_deg") is not None else ax_d.get("max_deg")
                if d_s > 0.0 and hi is not None:
                    room = max(0.0, (float(hi) - 0.2) - pos_f)
                    scale_lim = min(scale_lim, room / abs(d_s))
                elif d_s < 0.0 and lo is not None:
                    room = max(0.0, pos_f - (float(lo) + 0.2))
                    scale_lim = min(scale_lim, room / abs(d_s))
            scale_lim = max(0.0, min(1.0, scale_lim))
            dx = round(dx * scale_lim, 4)
            dy = round(dy * scale_lim, 4)
        return dx, dy

    @staticmethod
    def match_hero_track(
        tracks: list[dict],
        prev_hero: dict,
        frame_size: tuple[int, int] = (1920, 1080),
        expected_norm: tuple[float, float] = (0.5, 0.5),
        max_dist_norm: float = 0.42,
    ) -> Optional[dict]:
        """Re-acquire the same organism after a step-pan using proximity, size, taxon & identity."""
        fw, fh = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
        prev_id = prev_hero.get("track_id")
        prev_diam = max(6.0, float(prev_hero.get("equiv_diam_um") or 24.0))
        prev_taxon = str(prev_hero.get("taxon_label") or "").strip().lower()
        prev_group = str(prev_hero.get("taxon_group") or "").strip().lower()
        ex, ey = float(expected_norm[0]), float(expected_norm[1])

        best_score = -1.0
        best_match: Optional[dict] = None
        for tr in tracks or []:
            if not isinstance(tr, dict) or tr.get("is_static_bg"):
                continue
            if int(tr.get("misses") or 0) > 2:
                continue
            cx_tr, cy_tr = _track_center_px(tr, frame_size=frame_size)
            nx = cx_tr / float(fw)
            ny = cy_tr / float(fh)
            dist = math.hypot(nx - ex, ny - ey)
            if dist > max_dist_norm and tr.get("track_id") != prev_id:
                continue

            diam = max(4.0, float(tr.get("equiv_diam_um") or prev_diam))
            ratio = diam / prev_diam
            if (ratio < 0.45 or ratio > 2.2) and tr.get("track_id") != prev_id:
                continue

            prox_score = max(0.0, 1.0 - dist / max(0.1, max_dist_norm)) * 45.0
            size_score = max(0.0, 1.0 - abs(math.log(max(0.1, ratio)))) * 30.0
            t_lbl = str(tr.get("taxon_label") or "").strip().lower()
            t_grp = str(tr.get("taxon_group") or "").strip().lower()
            taxon_bonus = 18.0 if (prev_taxon and t_lbl == prev_taxon) else (10.0 if (prev_group and t_grp == prev_group) else 0.0)
            id_bonus = 22.0 if (prev_id is not None and tr.get("track_id") == prev_id) else 0.0
            focus_bonus = min(15.0, float(tr.get("focus_score") or 0.0) / 300.0)

            total = prox_score + size_score + taxon_bonus + id_bonus + focus_bonus
            if total > best_score:
                best_score = total
                best_match = dict(tr)
        return best_match

    def _wait_stage_settled(self, settle_s: float = 0.75, timeout_s: float = 5.0) -> dict:
        """Wait until stage `moving == False` on all axes, then allow `settle_s` fluid damping."""
        deadline = self._monotonic() + max(0.2, float(timeout_s))
        st = self.client.get_stage_status()
        while _stage_is_moving(st) and self._monotonic() < deadline:
            self._sleep(0.08)
            st = self.client.get_stage_status()
        if settle_s > 0.0:
            self._sleep(float(settle_s))
        return self.client.get_stage_status()

    def _execute_step_pan(
        self,
        dx_norm: float,
        dy_norm: float,
        settle_s: float = 0.75,
        sharpness_drop_trigger: float = 0.25,
        pan_focus_max_sharpness: Optional[float] = None,
    ) -> tuple[dict, bool]:
        """Run one backlash-compensated pan-px hop + 3D slide-tilt Z feed-forward, wait for settle,
        and fine-focus ONLY on genuine blur (skipping false triggers when following off bright debris!)."""
        pre_vis = self.client.get_vision_status()
        pre_sharp = _extract_frame_sharpness(pre_vis)
        pre_st = self.client.get_stage_status()
        pre_ax = {a["name"]: a for a in (pre_st.get("axes") or []) if isinstance(a, dict) and a.get("name")}
        x0 = float((pre_ax.get("X") or {}).get("position_deg") or 0.0)
        y0 = float((pre_ax.get("Y") or {}).get("position_deg") or 0.0)
        z0 = float((pre_ax.get("Z") or {}).get("position_deg") or 0.0)

        pan_res = self.client.pan_px(dx_norm=dx_norm, dy_norm=dy_norm, backlash_comp=True, stream=False)
        post_st = self._wait_stage_settled(settle_s=0.12 if self._tilt_plane_ab else settle_s)

        # 3D Slide-Tilt Feed-Forward Z compensation: keeps focal plane locked across tilted slides in <0.5s!
        if self._tilt_plane_ab is not None:
            post_ax = {a["name"]: a for a in (post_st.get("axes") or []) if isinstance(a, dict) and a.get("name")}
            x1 = float((post_ax.get("X") or {}).get("position_deg") or x0)
            y1 = float((post_ax.get("Y") or {}).get("position_deg") or y0)
            z1 = float((post_ax.get("Z") or {}).get("position_deg") or z0)
            z_ax = post_ax.get("Z") or {}
            z_mn = z_ax.get("effective_min_deg") if z_ax.get("effective_min_deg") is not None else z_ax.get("min_deg")
            z_mx = z_ax.get("effective_max_deg") if z_ax.get("effective_max_deg") is not None else z_ax.get("max_deg")
            dz_ff = self.compute_tilt_feedforward_dz(x1 - x0, y1 - y0, self._tilt_plane_ab, z1, z_mn, z_mx)
            if abs(dz_ff) >= 1.0:
                z_tgt = z1 + dz_ff
                try:
                    if dz_ff < 0.0:
                        # Engage upward Z gear flank after moving down so backlash never offsets focal plane
                        z_pre = z_tgt - 10.5
                        if z_mn is not None:
                            z_pre = max(float(z_mn) + 2.0, z_pre)
                        if z_pre < z_tgt - 0.5:
                            self.client.move_stage("Z", z_pre)
                            self._wait_stage_settled(settle_s=0.06, timeout_s=3.0)
                    self.client.move_stage("Z", z_tgt)
                    self._wait_stage_settled(settle_s=settle_s, timeout_s=3.5)
                    logger.info(
                        "Tilt-plane Z feed-forward: dXY=(%+.2f,%+.2f) -> dZ=%+.2f deg (Z=%.1f).",
                        x1 - x0,
                        y1 - y0,
                        dz_ff,
                        z_tgt,
                    )
                except Exception as exc:
                    logger.debug("Tilt-plane Z feed-forward skipped: %s", exc)
            elif settle_s > 0.12:
                self._sleep(float(settle_s - 0.12))

        post_vis = self.client.get_vision_status()
        post_sharp = _extract_frame_sharpness(post_vis)
        # Foreground-aware focus check: if an active non-static organism is already crisp (>=320 focus),
        # do NOT freeze 15s for fine_focus just because static biofilm debris left the field of view!
        max_fg_focus = max(
            (
                float(tr.get("focus_score") or 0.0)
                for tr in (post_vis.get("tracks") or [])
                if isinstance(tr, dict) and not tr.get("is_static_bg") and int(tr.get("misses") or 0) <= 1
            ),
            default=0.0,
        )
        did_focus = False
        truly_soft = True if pan_focus_max_sharpness is None else (post_sharp < float(pan_focus_max_sharpness))
        # In sparse darkfield (pre_sharp < 250), bright static debris exiting FOV drops global sharpness
        # even while the tracked swimmer stays razor-sharp (max_fg_focus >= 320) — don't freeze 15s!
        fg_sharp_ok = (pre_sharp < 250.0) and (max_fg_focus >= 320.0)
        if (
            not fg_sharp_ok
            and pre_sharp > 10.0
            and truly_soft
            and post_sharp < pre_sharp * (1.0 - float(sharpness_drop_trigger))
        ):
            logger.info(
                "Post-pan sharpness dropped %.1f -> %.1f (>%.0f%%, max_fg=%.0f) — running quick fine-focus.",
                pre_sharp,
                post_sharp,
                sharpness_drop_trigger * 100.0,
                max_fg_focus,
            )
            self.client.fine_focus()
            did_focus = True
        return pan_res, did_focus

    def _reacquire_hero(
        self,
        prev_hero: dict,
        frame_size: tuple[int, int],
        timeout_s: float = 12.0,
        poll_interval_s: float = 0.4,
    ) -> Optional[dict]:
        """Poll tracks for up to `timeout_s` after a pan to re-acquire the hero near center."""
        deadline = self._monotonic() + max(0.1, float(timeout_s))
        while True:
            vis = self.client.get_vision_status()
            tracks = vis.get("tracks") or []
            matched = self.match_hero_track(tracks, prev_hero, frame_size=frame_size, expected_norm=(0.5, 0.5))
            if matched is not None:
                return matched
            if self._monotonic() >= deadline:
                return None
            self._sleep(max(0.02, float(poll_interval_s)))

    def _find_new_encounter(
        self,
        baseline_ids: set[str],
        wait_s: float = 2.0,
        exclude_ids: Optional[set[str]] = None,
    ) -> Optional[dict]:
        """Return the newest encounter strictly absent from the full baseline catalog (never sliding-window ghosts!)."""
        skip = set(baseline_ids)
        if exclude_ids:
            skip.update(exclude_ids)
        deadline = self._monotonic() + max(0.0, float(wait_s))
        while True:
            encs = (self.client.list_encounters(limit=500) or {}).get("encounters") or []
            for enc in encs:
                eid = enc.get("id")
                if eid and str(eid) not in skip:
                    return enc
            if self._monotonic() >= deadline:
                return None
            self._sleep(0.25)

    def follow_organism_story(
        self,
        initial_hero: Optional[dict] = None,
        max_chapters: int = 5,
        chapter_dwell_s: float = 35.0,
        edge_margin_norm: float = 0.18,
        safe_box_low: float = 0.35,
        safe_box_high: float = 0.65,
        lead_s: float = 0.45,
        max_pan_norm: float = 0.35,
        settle_s: float = 1.20,
        reacquire_timeout_s: float = 12.0,
        poll_interval_s: float = 0.4,
        stop_flag: Optional[Callable[[], bool]] = None,
        ignore_cooldown: bool = False,
        pan_focus_max_sharpness: Optional[float] = None,
    ) -> StoryResult:
        """Execute a multi-chapter Step-and-Camp wildlife documentary story follow."""
        frame_size = self._get_frame_size()
        st0 = self.client.get_stage_status()
        st_ref = st0
        xyz0 = _extract_stage_xyz(st0)

        # Enforce spatial diversity cooldown before starting a NEW story on this patch
        # (bypassed ONLY when handing off an active hero spotted during our current Crossroads Camp!).
        if (not ignore_cooldown) and self.cooldown_ledger.is_on_cooldown(xyz0["x_deg"], xyz0["y_deg"], active_story_id=None):
            rem = self.cooldown_ledger.remaining_cooldown_s(xyz0["x_deg"], xyz0["y_deg"])
            logger.info(
                "Skipping new story at (%.1f, %.1f): patch on spatial cooldown (%.0fs remaining).",
                xyz0["x_deg"],
                xyz0["y_deg"],
                rem,
            )
            return StoryResult(
                story_id="",
                title="",
                taxon_label="",
                chapters=[],
                stop_reason="spatial_cooldown",
                skipped_cooldown=True,
            )

        hero = dict(initial_hero) if initial_hero is not None else None
        if hero is None:
            vis0 = self.client.get_vision_status()
            hero = self.select_hero_subject(vis0.get("tracks") or [], frame_size=frame_size)
        if hero is None:
            return StoryResult(
                story_id="",
                title="",
                taxon_label="",
                chapters=[],
                stop_reason="no_hero_subject",
            )

        story_id = self._next_story_id()
        taxon_label = str(hero.get("taxon_label") or "Micro-Organism")
        title = f"{taxon_label} Story"
        story_obj = self._resolve_active_objective(stage_status=st_ref)
        hero_budget = plan_follow_budget_for_track(hero, objective=story_obj)
        hero_is_rare = bool(hero_budget["is_rare"])
        eff_chapter_dwell_s = (
            max(float(chapter_dwell_s), float(hero_budget["max_duration_s"]))
            if (hero_is_rare and float(chapter_dwell_s) >= 22.0)
            else float(chapter_dwell_s)
        )
        self.cooldown_ledger.record_visit(xyz0["x_deg"], xyz0["y_deg"], story_id=story_id, label=taxon_label)

        chapters: list[ChapterRecord] = []
        claimed_enc_ids: set[str] = set()
        stop_reason = "max_chapters_reached"
        last_pan_delta = [0.0, 0.0]

        try:
            self.client.set_agent_control(True, f"Story Follow {story_id}")
        except Exception:
            pass

        try:
            current_hero: Optional[dict] = hero
            for ch_num in range(1, max(1, int(max_chapters)) + 1):
                if stop_flag is not None and stop_flag():
                    stop_reason = "shutdown_requested"
                    break
                if self.watchdog is not None:
                    rep = self.watchdog.check(halt_on_breach=True)
                    if not rep.ok:
                        stop_reason = f"safety_{rep.action}"
                        break
                if current_hero is None:
                    stop_reason = "hero_lost"
                    break

                # ---- Step 1: Pre-Chapter Centering (only if outside 35%-65% safe box) ----
                if not self.is_in_safe_box(current_hero, frame_size=frame_size, low=safe_box_low, high=safe_box_high):
                    dx_n, dy_n = self.compute_pan_to_center(
                        current_hero, frame_size=frame_size, lead_s=lead_s, max_pan_norm=max_pan_norm
                    )
                    if math.hypot(dx_n, dy_n) >= 0.02:
                        self.client.set_vision_mode("observe", auto_record=False)
                        self._execute_step_pan(
                            dx_n, dy_n, settle_s=settle_s, pan_focus_max_sharpness=pan_focus_max_sharpness
                        )
                        last_pan_delta = [dx_n, dy_n]
                        reacq = self._reacquire_hero(
                            current_hero,
                            frame_size=frame_size,
                            timeout_s=reacquire_timeout_s,
                            poll_interval_s=poll_interval_s,
                        )
                        if reacq is None:
                            stop_reason = "hero_lost_after_pre_center"
                            break
                        current_hero = reacq

                # ---- Step 2: Dead-Still Tripod Chapter Filming ----
                baseline_encs = (self.client.list_encounters(limit=500) or {}).get("encounters") or []
                baseline_ids = {str(e.get("id")) for e in baseline_encs if e.get("id")} | claimed_enc_ids

                self.client.set_vision_optics(
                    look_mode=self._preferred_filming_look(stage_status=st_ref),
                    digital_zoom="auto",
                )
                self.client.set_vision_mission(mode="track_live", camp_xy=True, auto_record=True)
                if current_hero.get("track_id") is not None:
                    self.client.lock_vision_target(int(current_hero["track_id"]))

                ch_start = self._monotonic()
                last_seen_mono = ch_start
                last_hero = dict(current_hero)
                was_recording = False
                exit_reason = "dwell_elapsed"
                saved_enc: Optional[dict] = None

                while (self._monotonic() - ch_start) < float(eff_chapter_dwell_s):
                    if stop_flag is not None and stop_flag():
                        exit_reason = "shutdown_requested"
                        break
                    if self.watchdog is not None:
                        rep = self.watchdog.check(halt_on_breach=True)
                        if not rep.ok:
                            exit_reason = f"safety_{rep.action}"
                            break

                    vis = self.client.get_vision_status()
                    tracks = vis.get("tracks") or []
                    is_rec = bool(vis.get("recording"))
                    if is_rec:
                        was_recording = True

                    # Update hero state from current frame
                    matched = self.match_hero_track(
                        tracks,
                        last_hero,
                        frame_size=frame_size,
                        expected_norm=(
                            float(last_hero.get("cx", frame_size[0] * 0.5)) / float(frame_size[0]),
                            float(last_hero.get("cy", frame_size[1] * 0.5)) / float(frame_size[1]),
                        ),
                        max_dist_norm=0.45,
                    )
                    if matched is not None:
                        last_hero = matched
                        last_seen_mono = self._monotonic()
                        if matched.get("taxon_label"):
                            taxon_label = str(matched["taxon_label"])

                    # Trigger A: a new Cinema v6.0 clip just finished saving!
                    if was_recording and not is_rec:
                        cand_enc = self._find_new_encounter(baseline_ids, wait_s=0.0, exclude_ids=claimed_enc_ids)
                        if cand_enc is not None:
                            saved_enc = cand_enc
                            exit_reason = "clip_saved"
                            break
                    else:
                        # Also detect quick synchronous/completed saves without catching recording=True
                        cand_enc = self._find_new_encounter(baseline_ids, wait_s=0.0, exclude_ids=claimed_enc_ids)
                        if cand_enc is not None and cand_enc.get("ended_at") and not is_rec:
                            saved_enc = cand_enc
                            exit_reason = "clip_saved"
                            break

                    # Trigger B: hero approached outer border -> close chapter cleanly and pan ahead!
                    # Active-recording grace: hold until outer 9% early in a clip so we don't slice a short
                    # fragment (extended to up to 7.5s for genuinely rare specimens on full-length chapters!).
                    ch_elapsed_s = self._monotonic() - ch_start
                    edge_grace_s = min(7.5, float(eff_chapter_dwell_s) * 0.35) if hero_is_rare else 3.5
                    eff_edge_margin = (
                        min(float(edge_margin_norm), 0.09)
                        if (is_rec and ch_elapsed_s < edge_grace_s)
                        else float(edge_margin_norm)
                    )
                    if matched is not None and self.is_near_edge(matched, frame_size=frame_size, margin=eff_edge_margin):
                        exit_reason = "edge_approach"
                        break

                    # Trigger C: hero dove out of plane / vanished permanently for > reacquire_timeout_s
                    if (self._monotonic() - last_seen_mono) >= float(reacquire_timeout_s) and not is_rec:
                        exit_reason = "hero_lost_in_chapter"
                        break

                    self._sleep(max(0.02, float(poll_interval_s)))

                # Finalize chapter recording cleanly if we exited on edge approach or dwell elapsed
                if exit_reason != "clip_saved":
                    self.client.set_vision_mode("observe", auto_record=False)
                if saved_enc is None:
                    saved_enc = self._find_new_encounter(
                        baseline_ids, wait_s=(4.5 if was_recording else 1.2), exclude_ids=claimed_enc_ids
                    )

                stage_now = self.client.get_stage_status()
                st_ref = stage_now
                xyz_now = _extract_stage_xyz(stage_now)
                self.cooldown_ledger.record_visit(xyz_now["x_deg"], xyz_now["y_deg"], story_id=story_id, label=taxon_label)

                # ---- Step 3: Link & Annotate Chapter in Encounter Catalog ----
                if saved_enc is not None and saved_enc.get("id") and str(saved_enc["id"]) not in claimed_enc_ids:
                    enc_id = str(saved_enc["id"])
                    claimed_enc_ids.add(enc_id)
                    existing_tags = list(saved_enc.get("behavior_tags") or [])
                    new_tags = list(existing_tags)
                    for tg in (story_id, f"chapter_{ch_num}", "story_follow"):
                        if tg not in new_tags:
                            new_tags.append(tg)
                    if hero_is_rare:
                        if "rare_specimen" not in new_tags:
                            new_tags.append("rare_specimen")
                        if float(saved_enc.get("duration_s") or 0.0) >= 8.0 and "rare_long_follow" not in new_tags:
                            new_tags.append("rare_long_follow")
                    ch_label = _infer_chapter_subtitle(ch_num, last_hero, exit_reason)
                    notes_payload = {
                        "story_id": story_id,
                        "chapter": ch_num,
                        "chapter_label": ch_label,
                        "stage_xyz": xyz_now,
                        "pan_delta_norm": last_pan_delta,
                        "exit_reason": exit_reason,
                    }
                    notes_str = (
                        f"Story {story_id} Chapter {ch_num} ({ch_label}) | "
                        f"XYZ=({xyz_now['x_deg']:+.1f}, {xyz_now['y_deg']:+.1f}, {xyz_now['z_deg']:+.1f}) | "
                        f"pan_delta=({last_pan_delta[0]:+.3f}, {last_pan_delta[1]:+.3f}) | "
                        f"exit={exit_reason} | {json.dumps(notes_payload)}"
                    )
                    try:
                        self.client.annotate_encounter(
                            enc_id=enc_id,
                            taxon_label=taxon_label,
                            behavior_tags=new_tags,
                            agent_notes=notes_str,
                        )
                    except Exception as ann_exc:
                        logger.warning(
                            "Skipped annotating %s (likely asynchronously discarded during polish): %s",
                            enc_id,
                            ann_exc,
                        )
                        continue
                    chapters.append(
                        ChapterRecord(
                            chapter_num=ch_num,
                            story_id=story_id,
                            encounter_id=enc_id,
                            video_path=str(saved_enc.get("video_path") or ""),
                            chapter_label=ch_label,
                            taxon_label=taxon_label,
                            stage_xyz=xyz_now,
                            pan_delta=list(last_pan_delta),
                            exit_reason=exit_reason,
                            duration_s=float(saved_enc.get("duration_s") or 0.0),
                            quality_score=float(saved_enc.get("quality_score") or 0.0),
                        )
                    )

                if exit_reason.startswith("safety_") or exit_reason in ("shutdown_requested", "hero_lost_in_chapter"):
                    stop_reason = exit_reason
                    break

                # ---- Step 4: Predictive Handoff -> Next Chapter ----
                if ch_num < int(max_chapters):
                    dx_h, dy_h = self.compute_pan_to_center(
                        last_hero, frame_size=frame_size, lead_s=lead_s, max_pan_norm=max_pan_norm
                    )
                    self.client.set_vision_mode("observe", auto_record=False)
                    if math.hypot(dx_h, dy_h) >= 0.02:
                        self._execute_step_pan(
                            dx_h, dy_h, settle_s=settle_s, pan_focus_max_sharpness=pan_focus_max_sharpness
                        )
                        last_pan_delta = [dx_h, dy_h]
                    else:
                        last_pan_delta = [0.0, 0.0]

                    reacq = self._reacquire_hero(
                        last_hero,
                        frame_size=frame_size,
                        timeout_s=reacquire_timeout_s,
                        poll_interval_s=poll_interval_s,
                    )
                    if reacq is None:
                        stop_reason = "hero_lost_after_handoff"
                        break
                    current_hero = reacq
        finally:
            try:
                self.client.set_vision_mode("observe", auto_record=False)
            except Exception:
                pass
            try:
                self.client.set_agent_control(False, "")
            except Exception:
                pass

        return StoryResult(
            story_id=story_id,
            title=f"{taxon_label} Story",
            taxon_label=taxon_label,
            chapters=chapters,
            stop_reason=stop_reason,
            skipped_cooldown=False,
        )


# ---------------------------------------------------------------------------
# 4. Multi-Day Unsupervised Observatory Shift Orchestrator
# ---------------------------------------------------------------------------
@dataclass
class ShiftConfig:
    hours: float = 48.0
    max_cycles: Optional[int] = None
    pump_every_n_cycles: int = 4
    pump_on_first_cycle: bool = True
    # Hard big-slide seal leak guard: <= 10.0 s per run (8.0 s gentle default) and <= 2 clears/hr (30 min gap)!
    pump_seconds: float = 8.0
    max_pumps_per_hour: int = 2
    min_pump_interval_s: float = 1800.0
    pump_settle_s: float = 18.0
    map_every_n_cycles: int = 2
    map_on_first_cycle: bool = True
    map_cols: int = 24
    map_rows: int = 24
    map_overlap: float = 0.22
    map_autofocus_mode: str = "tilt3"
    map_look_mode: str = "raw"
    filming_look_mode: Optional[str] = None  # None/'auto': 'raw_wb' on 40x/100x, 'darkfield' on 10x/4x
    scan_poll_interval_s: float = 10.0
    scan_timeout_s: float = 3600.0
    hunters_per_cycle: int = 4
    scout_dwell_s: float = 2.0
    crossroads_dwell_s: float = 45.0
    story_max_chapters: int = 5
    story_chapter_dwell_s: float = 35.0
    story_reacquire_timeout_s: float = 12.0
    story_poll_interval_s: float = 0.5
    sr_min_quality: float = 70.0
    sr_min_duration_s: float = 2.4
    sr_max_per_cycle: int = 1
    live_scout_enabled: bool = True
    data_dir: Path = field(default_factory=lambda: DEFAULT_DATA_DIR)


def _slugify(text: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", str(text or "microbe").lower()).strip("_")
    return clean[:24] or "microbe"


def extract_sr_photo_from_encounter(
    encounter: dict,
    photos_dir: Path,
) -> Optional[dict]:
    """Extract a publication-grade 1920x1080 multi-frame SR still from a top clip into `photos_dir`."""
    from app.vision.photo_enhance import extract_super_resolved_encounter_still, render_photo_look

    vp_str = encounter.get("video_path") or ""
    vp = Path(vp_str)
    if not vp.exists():
        alt = vp.with_suffix(".webm")
        if alt.exists():
            vp = alt
        else:
            return None

    objective = str(encounter.get("objective") or "10x")
    guide_p = Path(encounter["best_crop_path"]) if encounter.get("best_crop_path") else None
    tags_low = {str(t).lower() for t in (encounter.get("behavior_tags") or [])}
    # If the source clip is ALREADY digitally zoomed (`cinema_macro`), cap additional SR upscale tightly
    # so we never magnify 16x16 VP80 macroblocks on small agile flagellates!
    is_macro_src = "cinema_macro" in tags_low
    edf_1080p, best_1080p, sr_metrics = extract_super_resolved_encounter_still(
        video_path=vp,
        out_size=(1920, 1080),
        max_total_upscale_edf=(1.85 if is_macro_src else 2.55),
        max_total_upscale_best=(2.25 if is_macro_src else 3.10),
        objective=objective,
        guide_crop_path=guide_p if (guide_p and guide_p.exists()) else None,
    )

    is_df = bool(sr_metrics.get("is_darkfield", True))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    taxon = str(encounter.get("taxon_label") or "microbe")
    photo_id = f"photo_{stamp}_{_slugify(taxon)}"
    pdir = Path(photos_dir) / photo_id
    pdir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(pdir / "photo_edf_raw.jpg"), edf_1080p, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    cv2.imwrite(str(pdir / "photo_best_raw.jpg"), best_1080p, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    if is_df:
        cv2.imwrite(str(pdir / "photo_edf_darkfield.jpg"), edf_1080p, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
        cv2.imwrite(str(pdir / "photo_best_darkfield.jpg"), best_1080p, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    else:
        for v_key, im in (("edf", edf_1080p), ("best", best_1080p)):
            df_im = render_photo_look(im, look_mode="darkfield", source_is_darkfield=False)
            cv2.imwrite(str(pdir / f"photo_{v_key}_darkfield.jpg"), df_im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    sharp_b = float(sr_metrics.get("subject_sharp_before") or 0.0)
    sharp_a = float(sr_metrics.get("subject_sharp_after") or sharp_b)
    sharp_gain_pct = round(((sharp_a - sharp_b) / max(1e-3, sharp_b)) * 100.0, 1) if sharp_b > 0 else 0.0

    meta = {
        "id": photo_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "objective": objective,
        "default_look": "darkfield",
        "source_mode": "darkfield_rendered" if is_df else "camera_raw",
        "native_darkfield": is_df,
        "width_px": int(edf_1080p.shape[1]),
        "height_px": int(edf_1080p.shape[0]),
        "note": f"{taxon} ({sr_metrics.get('frames_fused', 1)}-Frame {sr_metrics.get('sr_scale', 2.5)}x Auto-SR)",
        "source_encounter_id": str(encounter.get("id") or ""),
        "source_quality_score": round(float(encounter.get("quality_score") or 0.0), 1),
        "peak_focus": sr_metrics.get("peak_focus", 0.0),
        "peak_vollath_f4": sr_metrics.get("peak_vollath_f4", 0.0),
        "n_frames": sr_metrics.get("n_frames", 0),
        "peak_frame_idx": sr_metrics.get("peak_frame_idx", 0),
        "depth_slices_used": sr_metrics.get("frames_fused", 1),
        "sr_frames_fused": sr_metrics.get("frames_fused", 1),
        "sr_scale": sr_metrics.get("sr_scale", 2.5),
        "sr_mean_ncc": sr_metrics.get("mean_ncc", 1.0),
        "sr_snr_gain_x": sr_metrics.get("snr_gain_x", 1.0),
        "sr_sharpness_gain_pct": sharp_gain_pct,
    }
    tmp_meta = pdir / ".meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp_meta, pdir / "meta.json")
    return meta


class UnsupervisedObservatoryDirector:
    """Multi-day unattended AutoScope orchestrator (Safety -> Pump/BioPlane -> 10x Map -> Stories & Crossroads -> Curate)."""

    def __init__(
        self,
        client: AutoScopeClient,
        config: Optional[ShiftConfig] = None,
        watchdog: Optional[HardwareSafetyWatchdog] = None,
        cooldown_ledger: Optional[SpatialCooldownLedger] = None,
        chapter_follower: Optional[StepAndCampChapterFollower] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
        stitch_fn: Callable[..., dict] = assemble_story_documentary,
        sr_extract_fn: Callable[[dict, Path], Optional[dict]] = extract_sr_photo_from_encounter,
    ) -> None:
        self.client = client
        self.config = config or ShiftConfig()
        self.data_dir = Path(self.config.data_dir)
        self.photos_dir = self.data_dir / "photos"
        self.stories_dir = self.data_dir / "stories"
        self.shift_log_path = self.data_dir / "shift_log.json"

        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._stitch_fn = stitch_fn
        self._sr_extract_fn = sr_extract_fn

        self.watchdog = watchdog or HardwareSafetyWatchdog(
            client=client,
            disk_path=self.data_dir,
            sleep_fn=sleep_fn,
            monotonic_fn=monotonic_fn,
        )
        self.cooldown_ledger = cooldown_ledger or SpatialCooldownLedger(monotonic_fn=monotonic_fn)
        self.revisit_queue = SpecimenRevisitQueue(
            store_path=self.data_dir / "specimen_revisit_queue.json",
            monotonic_fn=monotonic_fn,
        )
        self.chapter_follower = chapter_follower or StepAndCampChapterFollower(
            client=client,
            watchdog=self.watchdog,
            cooldown_ledger=self.cooldown_ledger,
            sleep_fn=sleep_fn,
            monotonic_fn=monotonic_fn,
            filming_look_mode=self.config.filming_look_mode,
        )

        self._active_objective: Optional[str] = None
        self._stop_requested: bool = False
        self._consecutive_empty_scouts: int = 0
        self._last_cycle_new_clips: int = 0
        self._cached_hotspots: list[dict] = []
        self._latest_scan_id: Optional[str] = None
        self._map_z_offset_deg: float = 0.0
        self._map_z_offset_samples: int = 0
        self._map_tilt_plane_abc: Optional[tuple[float, float, float]] = None
        self._last_landed_sharpness: Optional[float] = None
        self._best_habitat: Optional[dict] = None
        self._photographed_enc_ids: set[str] = self._load_existing_sr_source_ids()
        self._shift_state: dict[str, Any] = {
            "started_at": None,
            "ended_at": None,
            "status": "IDLE",
            "abort_reason": None,
            "cycles_completed": 0,
            "total_maps": 0,
            "total_stories": 0,
            "total_stitched_stories": 0,
            "total_sr_photos": 0,
            "best_habitat": None,
            "cycles": [],
        }

    def request_stop(self) -> None:
        self._stop_requested = True

    def _resolve_active_objective(
        self,
        stage_status: Optional[dict] = None,
        vision_status: Optional[dict] = None,
    ) -> str:
        """Resolve active objective from provided status, live stage/vision status, or cached `_active_objective`."""
        obj = _extract_active_objective(stage_status=stage_status, vision_status=vision_status)
        if not obj:
            try:
                st = self.client.get_stage_status()
                obj = _extract_active_objective(stage_status=st)
            except Exception:
                obj = None
        if not obj:
            try:
                vis = self.client.get_vision_status()
                obj = _extract_active_objective(vision_status=vis)
            except Exception:
                obj = None
        if obj:
            self._active_objective = obj
            self.chapter_follower._active_objective = obj
            return obj
        return str(self._active_objective or "10x").strip().lower()

    def _preferred_filming_look(
        self,
        stage_status: Optional[dict] = None,
        vision_status: Optional[dict] = None,
    ) -> str:
        """Return objective-aware filming look mode:
        - Explicit `config.filming_look_mode` override when set (and not 'auto'),
        - 'raw_wb' (Natural Raw WB / pearl-gray Nomarski oblique relief) on 40x / 100x,
        - 'darkfield' on 10x / 4x.
        """
        override = getattr(self.config, "filming_look_mode", None)
        if override:
            ov = str(override).strip().lower()
            if ov and ov != "auto":
                return ov
        obj = self._resolve_active_objective(stage_status=stage_status, vision_status=vision_status)
        if obj in ("40x", "100x"):
            return "raw_wb"
        return "darkfield"

    def _load_existing_sr_source_ids(self) -> set[str]:
        seen: set[str] = set()
        if not self.photos_dir.exists():
            return seen
        for d in self.photos_dir.iterdir():
            mp = d / "meta.json"
            if d.is_dir() and mp.exists():
                try:
                    data = json.loads(mp.read_text(encoding="utf-8"))
                    src_id = data.get("source_encounter_id")
                    if src_id:
                        seen.add(str(src_id))
                except Exception:
                    continue
        return seen

    def _save_shift_log(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._shift_state["best_habitat"] = self._best_habitat
        self._shift_state["updated_at"] = datetime.now().isoformat(timespec="seconds")
        tmp = self.shift_log_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._shift_state, indent=2), encoding="utf-8")
        os.replace(tmp, self.shift_log_path)

    def _ensure_safe(self) -> SafetyReport:
        rep = self.watchdog.check(halt_on_breach=True)
        if rep.ok:
            return rep
        if rep.action == "cooldown":
            logger.warning("Thermal cooldown triggered: %s", "; ".join(rep.reasons))
            return self.watchdog.wait_for_thermal_cooldown(stop_flag=lambda: self._stop_requested)
        return rep

    def _load_pump_history(self) -> list[float]:
        p = self.data_dir / "pump_clear_history.json"
        if not p.exists():
            return []
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                now_t = time.time()
                ts_sorted = sorted(float(x) for x in raw if (now_t - float(x)) < 3600.0)
                # Deduplicate timestamps within 30s (relay.py & director both log to pump_clear_history.json!)
                deduped: list[float] = []
                for t in ts_sorted:
                    if not deduped or (t - deduped[-1]) >= 30.0:
                        deduped.append(t)
                return deduped
        except Exception:
            pass
        return []

    def _record_pump_history(self, now_t: float) -> None:
        p = self.data_dir / "pump_clear_history.json"
        try:
            hist = [t for t in self._load_pump_history() if (now_t - t) < 3600.0]
            if not hist or abs(float(now_t) - hist[-1]) >= 30.0:
                hist.append(float(now_t))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(hist, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _run_pump_freshness(self, cycle_idx: int) -> dict:
        cfg = self.config
        need_pump = (
            (cycle_idx == 1 and cfg.pump_on_first_cycle)
            or (cfg.pump_every_n_cycles > 0 and cycle_idx > 1 and ((cycle_idx - 1) % cfg.pump_every_n_cycles == 0))
            or (self._consecutive_empty_scouts >= 2)
        )
        if not need_pump:
            return {"pumped": False, "reason": "interval_not_due"}

        # Hard slide-seal leak protection: strictly <=10.0s/run, <=max_pumps_per_hour (default 2/hr),
        # and >=min_pump_interval_s (default 30 min) spacing even if two empty scouts request a clear!
        safe_pump_s = max(0.5, min(10.0, float(cfg.pump_seconds)))
        now_t = time.time()
        recent_pumps = [t for t in self._load_pump_history() if (now_t - t) < 3600.0]
        max_hr = max(1, min(3, int(cfg.max_pumps_per_hour)))
        min_gap_s = max(600.0, float(cfg.min_pump_interval_s))
        if len(recent_pumps) >= max_hr:
            wait_min = max(0.1, (3600.0 - (now_t - recent_pumps[0])) / 60.0)
            logger.info(
                "Slide-seal leak guard: skipping pump (%d/%d clears already ran this hr; next allowed in %.1f min).",
                len(recent_pumps),
                max_hr,
                wait_min,
            )
            self._consecutive_empty_scouts = 0
            return {"pumped": False, "reason": f"rate_limited_hourly ({len(recent_pumps)}/{max_hr})"}
        if recent_pumps and (now_t - recent_pumps[-1]) < min_gap_s:
            wait_min = max(0.1, (min_gap_s - (now_t - recent_pumps[-1])) / 60.0)
            logger.info(
                "Slide-seal leak guard: skipping pump (last clear %.1f min ago < %.0f min min gap; next in %.1f min).",
                (now_t - recent_pumps[-1]) / 60.0,
                min_gap_s / 60.0,
                wait_min,
            )
            self._consecutive_empty_scouts = 0
            return {"pumped": False, "reason": f"rate_limited_gap (wait {wait_min:.1f}m)"}

        reason = (
            "two_empty_scouts"
            if self._consecutive_empty_scouts >= 2
            else ("first_cycle_refresh" if cycle_idx == 1 else "scheduled_interval")
        )
        try:
            pst = self.client.get_pump_status()
        except Exception as exc:
            return {"pumped": False, "reason": f"pump_status_error: {exc}"}

        if not pst.get("connected"):
            return {"pumped": False, "reason": "pump_disconnected"}
        if int(pst.get("clears_last_hour") or 0) >= max_hr:
            self._consecutive_empty_scouts = 0
            return {"pumped": False, "reason": f"server_rate_limited ({pst.get('clears_last_hour')}/{max_hr})"}

        self.client.set_agent_control(True, f"Gentle Pond Flush ({safe_pump_s:.0f}s)")
        self.client.set_vision_mode("observe", auto_record=False)
        try:
            self.client.clear_pump(safe_pump_s)
        except Exception as exc:
            logger.warning("Pump clear skipped by hardware safety guard: %s", exc)
            self._consecutive_empty_scouts = 0
            return {"pumped": False, "reason": f"pump_guard_blocked: {exc}"}
        self._record_pump_history(now_t)

        # Wait for pump run to finish cleanly, then fluid settle
        deadline = self._monotonic() + safe_pump_s + 15.0
        while self._monotonic() < deadline and not self._stop_requested:
            st_p = self.client.get_pump_status()
            if not st_p.get("running"):
                break
            self._sleep(0.5)

        if not self._stop_requested and cfg.pump_settle_s > 0:
            self._sleep(float(cfg.pump_settle_s))

        self._consecutive_empty_scouts = 0
        self.revisit_queue.clear_on_pump()
        return {"pumped": True, "seconds": safe_pump_s, "settle_s": cfg.pump_settle_s, "reason": reason}

    def _lock_safe_bio_plane(self, cycle_idx: int = 1) -> dict:
        """Verify Z is strictly inside current soft limits, then lock onto the biological focal plane.

        On Cycle >= 2 when we already have a verified learned map Z-offset, uses a gentle local
        quick_focus(span=95 deg) + fine_focus() FIRST (10x less Z travel -> stops full-1000-deg
        gear-slip creep toward z_max and avoids ID 3 RS-485 fatigue!), falling back to full-range
        find_bio_plane() only if local focus stays soft (< 220).
        """
        st = self.client.get_stage_status()
        axes = {a.get("name"): a for a in (st.get("axes") or [])}
        ax_z = axes.get("Z") or {}
        cur_z = ax_z.get("position_deg")
        z_lo = ax_z.get("effective_min_deg") if ax_z.get("effective_min_deg") is not None else ax_z.get("min_deg")
        z_hi = ax_z.get("effective_max_deg") if ax_z.get("effective_max_deg") is not None else ax_z.get("max_deg")

        if cur_z is not None and z_lo is not None and z_hi is not None and float(z_hi) > float(z_lo) + 4.0:
            safe_lo = float(z_lo) + 2.0
            safe_hi = float(z_hi) - 2.0
            if float(cur_z) < safe_lo or float(cur_z) > safe_hi:
                clamped_z = max(safe_lo, min(safe_hi, float(cur_z)))
                self.client.move_stage("Z", clamped_z)
                self._wait_stage_idle(timeout_s=8.0)

        qf_fn = getattr(self.client, "quick_focus", None)
        if (cycle_idx > 1 or bool(self._cached_hotspots)) and callable(qf_fn):
            self.client.set_agent_control(True, "Local Biological Z-Plane Polish")
            try:
                qf_res = qf_fn(span_deg=95.0, full_range=False) or {}
                ff_res = self.client.fine_focus() or {}
                local_sh = max(float(qf_res.get("sharpness") or 0.0), float(ff_res.get("sharpness") or 0.0))
                st_loc = self.client.get_stage_status()
                z_now = _extract_stage_xyz(st_loc).get("z_deg")
                # Seed running map Z-offset immediately on Cycle 1 whenever local bio-plane locks (>=400 sharp)
                # using exact 3D tilt-plane Z at current (X,Y) so live scout & Habitat #1 NEVER overshoot or dive!
                if local_sh >= 400.0 and z_now is not None and self._map_z_offset_samples == 0 and (self._map_tilt_plane_abc or self._cached_hotspots):
                    xyz_loc = _extract_stage_xyz(st_loc)
                    ref_map_z: Optional[float] = None
                    if self._map_tilt_plane_abc is not None and xyz_loc.get("x_deg") is not None and xyz_loc.get("y_deg") is not None:
                        pa, pb, pc = self._map_tilt_plane_abc
                        ref_map_z = pa * float(xyz_loc["x_deg"]) + pb * float(xyz_loc["y_deg"]) + pc
                    elif self._cached_hotspots:
                        map_zs = sorted(float(h["z_deg"]) for h in self._cached_hotspots if "z_deg" in h)
                        if map_zs:
                            ref_map_z = map_zs[len(map_zs) // 2]
                    if ref_map_z is not None:
                        seed_off = max(-180.0, min(260.0, float(z_now) - ref_map_z))
                        self._map_z_offset_deg = seed_off
                        self._map_z_offset_samples = 1
                        logger.info(
                            "Seeded learned map Z-offset from bio-plane lock -> %+.1f deg (Z=%.1f vs map_ref=%.1f, sharp=%.0f).",
                            seed_off, float(z_now), ref_map_z, local_sh,
                        )
                # On Cycle >= 2 when we ALREADY have a verified map Z-offset, NEVER trigger a 1,000-deg
                # full-range find_bio_plane() sweep just because the prior camp ended in the -20 deg swim lane!
                if local_sh >= 220.0 or (cycle_idx > 1 and self._map_z_offset_samples >= 1):
                    logger.info(
                        "Cycle %d local bio-plane lock succeeded (Z=%.1f deg, sharp=%.0f) — skipped 1000-deg full sweep.",
                        cycle_idx, float(z_now or 0.0), local_sh,
                    )
                    return {
                        "z_deg": z_now,
                        "sharpness": local_sh,
                        "confirmed_life": False,
                        "moving_organisms": 0,
                        "method": "local_quick_focus",
                    }
            except Exception as exc:
                logger.warning("Local bio-plane lock failed on Cycle %d (%s) — falling back to full find_bio_plane.", cycle_idx, exc)

        self.client.set_agent_control(True, "Biological Z-Plane Lock")
        res = self.client.find_bio_plane()
        return {
            "z_deg": res.get("z_deg"),
            "sharpness": res.get("sharpness"),
            "confirmed_life": bool(res.get("confirmed_life", False)),
            "moving_organisms": int(res.get("moving_organisms") or 0),
            "method": "full_bio_plane",
        }

    def _wait_stage_idle(self, timeout_s: float = 8.0) -> dict:
        deadline = self._monotonic() + max(0.2, float(timeout_s))
        st = self.client.get_stage_status()
        while _stage_is_moving(st) and self._monotonic() < deadline and not self._stop_requested:
            self._sleep(0.1)
            st = self.client.get_stage_status()
        return st

    def _run_full_slide_map(self, cycle_idx: int) -> dict:
        cfg = self.config
        should_map = (
            (cycle_idx == 1 and cfg.map_on_first_cycle)
            or (cfg.map_every_n_cycles > 0 and cycle_idx > 1 and ((cycle_idx - 1) % cfg.map_every_n_cycles == 0))
        )
        if not should_map:
            return {"mapped": False, "reason": "interval_not_due", "hotspots_found": len(self._cached_hotspots)}

        # Exact proven full-slide 10x RAW map payload
        self.client.set_agent_control(True, f"Cycle {cycle_idx} Full-Slide 10x Map")
        start_st = self.client.start_scan(
            cols=cfg.map_cols,
            rows=cfg.map_rows,
            overlap=cfg.map_overlap,
            autofocus_mode=cfg.map_autofocus_mode,
            scope="full_slide",
            look_mode=cfg.map_look_mode,
        )
        scan_id = start_st.get("active_scan_id") or start_st.get("latest_scan_id")
        deadline = self._monotonic() + max(30.0, float(cfg.scan_timeout_s))
        last_st = start_st
        last_safety_mono = self._monotonic()

        while self._monotonic() < deadline:
            if self._stop_requested:
                try:
                    self.client.abort_scan()
                except Exception:
                    pass
                return {"mapped": False, "scan_id": scan_id, "state": "ABORTED_BY_SHUTDOWN", "hotspots_found": 0}

            # Periodically verify hardware safety while a long full-slide scan runs
            if (self._monotonic() - last_safety_mono) >= max(5.0, float(cfg.scan_poll_interval_s)):
                rep = self.watchdog.check(halt_on_breach=True, during_scan=True)
                last_safety_mono = self._monotonic()
                if not rep.ok:
                    return {
                        "mapped": False,
                        "scan_id": scan_id,
                        "state": f"SAFETY_{rep.action.upper()}",
                        "safety_reasons": rep.reasons,
                        "hotspots_found": 0,
                    }

            last_st = self.client.get_scans_status()
            if last_st.get("active_scan_id"):
                scan_id = last_st["active_scan_id"]
            if not last_st.get("running"):
                if last_st.get("latest_scan_id"):
                    scan_id = last_st["latest_scan_id"]
                break
            self._sleep(max(0.05, float(cfg.scan_poll_interval_s)))

        state = str(last_st.get("state") or "UNKNOWN")
        hotspots: list[dict] = []
        usable_map = (state == "DONE") or (int(last_st.get("tile_idx") or 0) >= 350 and bool(scan_id))
        if usable_map and scan_id:
            hotspots = self.seed_from_scan(str(scan_id), reset_z_offset=True)
            if state == "DONE":
                self._shift_state["total_maps"] += 1

        return {
            "mapped": state == "DONE",
            "scan_id": scan_id,
            "state": state,
            "hotspots_found": len(hotspots),
        }

    def seed_from_scan(self, scan_id: str, reset_z_offset: bool = False) -> list[dict]:
        """Load hotspots, confirmed map specimens (into Revisit Queue), and 3D tilt-plane slopes from a scan."""
        self._latest_scan_id = str(scan_id)
        hotspots: list[dict] = []
        try:
            hs_resp = self.client.get_scan_hotspots(str(scan_id), top_k=20)
            hotspots = list(hs_resp.get("hotspots") or [])
        except Exception as exc:
            logger.warning("Hotspot extraction on %s failed: %s", scan_id, exc)
        if hotspots:
            self._cached_hotspots = hotspots

        # Ingest visually confirmed map specimens into priority Revisit Queue!
        spec_fn = getattr(self.client, "get_scan_specimens", None)
        ingested = 0
        if callable(spec_fn):
            try:
                sp_resp = spec_fn(str(scan_id)) or {}
                for sp in sp_resp.get("specimens") or []:
                    if sp.get("source") == "map" and sp.get("x_deg") is not None and sp.get("y_deg") is not None:
                        self.revisit_queue.record_sighting(
                            x_deg=float(sp["x_deg"]),
                            y_deg=float(sp["y_deg"]),
                            z_deg=float(sp["z_deg"]) if sp.get("z_deg") is not None else None,
                            label=str(sp.get("label") or "Map Specimen"),
                            quality_score=90.0,
                            source="map",
                            starred=True,
                        )
                        ingested += 1
            except Exception:
                pass

        # Load RANSAC 3D focus-surface tilt plane (a, b) for zero-delay post-pan Z feed-forward!
        try:
            st = self.client.get_scans_status() or {}
            for sc in st.get("scans") or []:
                if sc.get("id") == str(scan_id):
                    fs = sc.get("focus_surface") or {}
                    pl = fs.get("plane")
                    if isinstance(pl, list) and len(pl) >= 2:
                        pa, pb = float(pl[0]), float(pl[1])
                        self.chapter_follower.set_tilt_plane(pa, pb)
                        if len(pl) >= 3:
                            self._map_tilt_plane_abc = (pa, pb, float(pl[2]))
                        elif hotspots:
                            cs = sorted(
                                float(h["z_deg"]) - pa * float(h["x_deg"]) - pb * float(h["y_deg"])
                                for h in hotspots
                                if "x_deg" in h and "y_deg" in h and "z_deg" in h
                            )
                            if cs:
                                self._map_tilt_plane_abc = (pa, pb, cs[len(cs) // 2])
                        logger.info(
                            "Synced 3D slide tilt plane from %s -> dZ = %+.4f*dX %+.4f*dY (%d confirmed map IDs queued).",
                            scan_id,
                            pa,
                            pb,
                            ingested,
                        )
                    break
        except Exception:
            pass

        if reset_z_offset:
            self._map_z_offset_deg = 0.0
            self._map_z_offset_samples = 0
        return hotspots

    def _ensure_habitat_razor_focus(self, reason: str = "habitat arrival", span_deg: float = 95.0) -> tuple[dict, float]:
        """Guarantee crisp biological focus before scouting or camping — NEVER film a blurry map Z!

        Checks live `frame_sharpness` & `dog_contrast`; runs a wide local bubble `quick_focus`
        (covering both lower & upper channel walls) whenever soft, climbs +35 deg to rescue weak
        lower-wall locks, then finishes with `fine_focus()` parabolic sub-degree polish.
        Returns `(xyz_dict, landed_sharpness)`.
        """
        self.client.set_vision_mode("observe", auto_record=False)
        vis = self.client.get_vision_status()
        active_obj = str(vis.get("active_objective") or "10x").strip().lower()
        is_high_mag = active_obj in ("40x", "100x")
        eff_span = min(float(span_deg), 32.0 if active_obj == "40x" else 18.0) if is_high_mag else float(span_deg)
        lower_wall_step = 10.0 if is_high_mag else 35.0
        fm = vis.get("frame_metrics") or {}
        f_sharp = float(fm.get("frame_sharpness") or 0.0)
        dog_c = float(fm.get("dog_contrast") or 0.0)
        qf_fn = getattr(self.client, "quick_focus", None)
        did_qf = False
        # Only test dog_contrast < 28.0 when dog_c > 0.0 (right after switching to `observe`, dog_contrast
        # can momentarily read 0.0 before the vision loop updates — skip wasteful 95 deg sweeps when sharp >= 140!)
        if (f_sharp < 140.0 or (dog_c > 0.0 and dog_c < 28.0)) and callable(qf_fn):
            logger.info(
                "Habitat focus soft on %s (frame_sharpness=%.1f, dog=%.1f, obj=%s) — running quick_focus(span=%.0f deg).",
                reason, f_sharp, dog_c, active_obj, eff_span,
            )
            try:
                self.client.set_agent_control(True, f"Habitat Autofocus ({reason})")
            except Exception:
                pass
            try:
                qf_res = qf_fn(span_deg=eff_span, full_range=False) or {}
                did_qf = True
                # If quick_focus landed on a weak lower-wall ghost (<120 sharp), step up toward the
                # upper biological wall (+35 deg on 10x, +10 deg on 40x) and re-sweep once BEFORE fine_focus!
                qf_sh = float(qf_res.get("sharpness") or 0.0)
                if 0.0 < qf_sh < 120.0:
                    st_q = self.client.get_stage_status()
                    z_ax = next((a for a in (st_q.get("axes") or []) if a.get("name") == "Z"), None)
                    if z_ax and z_ax.get("position_deg") is not None:
                        z_hi_lim = z_ax.get("effective_max_deg") if z_ax.get("effective_max_deg") is not None else z_ax.get("max_deg")
                        z_up = float(z_ax["position_deg"]) + lower_wall_step
                        if z_hi_lim is None or z_up <= float(z_hi_lim) - 8.0:
                            logger.info("Weak lower-wall peak (sharp=%.0f) — stepping +%.0f deg to upper biological plane.", qf_sh, lower_wall_step)
                            self.client.move_stage("Z", z_up)
                            self._wait_stage_idle(timeout_s=6.0)
                            qf_fn(span_deg=65.0, full_range=False)
            except Exception as exc:
                logger.warning("quick_focus failed on %s: %s", reason, exc)
        # Always finish with fine_focus() micro-polish on every habitat arrival!
        # Slightly off-plane bright biofilm can read frame_sharpness=500..1200 on the shoulder (below
        # clip_start_solo=850) while the true upper bio-plane summit is 3,500..8,000!
        landed_sh = f_sharp
        try:
            ff_res = self.client.fine_focus() or {}
            landed_sh = float(ff_res.get("sharpness") or landed_sh)
        except Exception as exc:
            logger.warning("fine_focus failed on %s: %s", reason, exc)
        # If fine_focus still sits on a soft tilt shoulder (<1500) and we skipped quick_focus, run a
        # focused +-27.5 deg local sweep + fine_focus to bridge steeper slide-tilt slopes!
        if (not did_qf) and landed_sh < 1500.0 and callable(qf_fn):
            logger.info(
                "Post-fine-focus shoulder still soft on %s (sharp=%.0f < 1500) — running local quick_focus(span=55 deg).",
                reason, landed_sh,
            )
            try:
                qf_fn(span_deg=55.0, full_range=False)
                ff_res2 = self.client.fine_focus() or {}
                landed_sh = float(ff_res2.get("sharpness") or landed_sh)
            except Exception as exc:
                logger.warning("Local tilt rescue focus failed on %s: %s", reason, exc)
        st = self._wait_stage_idle(timeout_s=6.0)
        z_ax_end = next((a for a in (st.get("axes") or []) if a.get("name") == "Z"), None)
        if z_ax_end and z_ax_end.get("position_deg") is not None:
            z_hi_end = (
                z_ax_end.get("effective_max_deg")
                if z_ax_end.get("effective_max_deg") is not None
                else z_ax_end.get("max_deg")
            )
            if z_hi_end is not None:
                z_margin_hi = float(z_hi_end) - float(z_ax_end["position_deg"])
                if z_margin_hi <= 15.0:
                    logger.warning(
                        "Z upper soft-limit margin tight on %s: Z=%.2f deg (only %.1f deg below z_max=%.2f deg).",
                        reason,
                        float(z_ax_end["position_deg"]),
                        z_margin_hi,
                        float(z_hi_end),
                    )
        self._sleep(0.25)
        return _extract_stage_xyz(st), landed_sh

    def _navigate_to_habitat(self, spot: dict) -> dict:
        scan_id = spot.get("scan_id") or self._latest_scan_id
        has_abs_z = spot.get("z_deg_abs") is not None
        use_learned_z = (not has_abs_z) and (self._map_z_offset_samples > 0) and ("z_deg" in spot) and abs(self._map_z_offset_deg) >= 3.0
        if scan_id and ("norm_x" in spot) and ("norm_y" in spot) and not has_abs_z:
            self.client.goto_scan_point(str(scan_id), float(spot["norm_x"]), float(spot["norm_y"]), move_z=(not use_learned_z))
        else:
            if "x_deg" in spot:
                self.client.move_stage("X", float(spot["x_deg"]))
            if "y_deg" in spot:
                self.client.move_stage("Y", float(spot["y_deg"]))
            if (not use_learned_z) and (not has_abs_z) and ("z_deg" in spot):
                self.client.move_stage("Z", float(spot["z_deg"]))
        if has_abs_z or use_learned_z:
            # Either land directly on a live-scout verified absolute Z (zero offset overshoot!) or pre-compensate map Z.
            st_z = self.client.get_stage_status()
            z_ax = next((a for a in (st_z.get("axes") or []) if a.get("name") == "Z"), None)
            target_z = float(spot["z_deg_abs"]) if has_abs_z else (float(spot["z_deg"]) + float(self._map_z_offset_deg))
            if z_ax:
                zlo = z_ax.get("effective_min_deg") if z_ax.get("effective_min_deg") is not None else z_ax.get("min_deg")
                zhi = z_ax.get("effective_max_deg") if z_ax.get("effective_max_deg") is not None else z_ax.get("max_deg")
                if zlo is not None:
                    target_z = max(float(zlo) + 4.0, target_z)
                if zhi is not None:
                    target_z = min(float(zhi) - 4.0, target_z)
                cur_z = z_ax.get("position_deg")
                if cur_z is not None and target_z < float(cur_z) - 0.5:
                    pre_z = target_z - 11.5
                    if zlo is not None:
                        pre_z = max(float(zlo) + 2.0, pre_z)
                    self.client.move_stage("Z", pre_z)
                    self._wait_stage_idle(timeout_s=5.0)
            self.client.move_stage("Z", target_z)
        self._wait_stage_idle(timeout_s=10.0)
        self._sleep(0.4)
        # Lock crisp biological focus at the new habitat (bridges lower-vs-upper wall & tilt drift!)
        xyz, landed_sh = self._ensure_habitat_razor_focus(reason="habitat arrival", span_deg=95.0)
        self._last_landed_sharpness = landed_sh
        # Learn running map Z offset strictly from genuinely crisp upper-wall locks (sharp >= 1,400)
        # and reject >45 deg downward lower-wall outliers so a single weak bottom-glass lock can NEVER poison Z!
        if ("z_deg" in spot) and landed_sh >= 1400.0 and xyz.get("z_deg") is not None:
            dz_obs = max(-180.0, min(220.0, float(xyz["z_deg"]) - float(spot["z_deg"])))
            if self._map_z_offset_samples >= 1 and dz_obs < (self._map_z_offset_deg - 45.0):
                logger.warning(
                    "Ignoring downward lower-wall Z-offset outlier (%+.1f deg vs learned %+.1f deg, sharp=%.0f).",
                    dz_obs, self._map_z_offset_deg, landed_sh,
                )
            else:
                if self._map_z_offset_samples == 0:
                    self._map_z_offset_deg = dz_obs
                else:
                    self._map_z_offset_deg = 0.55 * self._map_z_offset_deg + 0.45 * dz_obs
                self._map_z_offset_samples += 1
                logger.info(
                    "Updated learned map Z-offset -> %+.1f deg (obs=%+.1f deg, sharp=%.0f, n=%d).",
                    self._map_z_offset_deg, dz_obs, landed_sh, self._map_z_offset_samples,
                )
        return xyz

    def _run_crossroads_camp(self, xyz: dict[str, float], dwell_s: float) -> dict:
        """Dual-depth Fast Living-Oasis Scout + Multi-Interaction Camp.

        1) Watches the razor-sharp glass-wall biofilm plane for `24 s` (`quiet_scout_s`).
        2) If ZERO genuinely motile organisms appear on the wall (`dwell_s >= 45 s`), steps cleanly
           `-20 deg` below the wall (monotonic `+Z` approach with `12 deg` preload) into the
           open-water swim lane for `18 s` (pausing the wall defocus watchdog).
        3) If STILL zero living swimmers on BOTH planes by `42 s`, bails immediately to search
           3x-4x more habitats/hour instead of staring at dead silica diatoms!
        4) When living activity IS confirmed, extends dwell up to `1.3x` (max `150 s`) to film
           rich encounters and requires 2 consecutive hero-confirmation polls before interrupting
           camp (eliminating 1-frame static-diatom false Story Follows!).
        """
        self.client.set_agent_control(True, "Crossroads Multi-Interaction Camp")
        self.client.set_vision_optics(look_mode=self._preferred_filming_look(), digital_zoom="auto")
        self.client.set_vision_mission(
            preset="group_action",
            camp_xy=True,
            mode="track_live",
            auto_record=True,
        )
        camp_frame_size = self.chapter_follower._get_frame_size()
        t0 = self._monotonic()
        enable_fast_scout = float(dwell_s) >= 45.0
        eff_dwell_s = min(float(dwell_s), 75.0) if enable_fast_scout else float(dwell_s)
        peak_tracks = 0
        living_seen = False
        living_poll_streak = 0
        in_swim_lane = False
        swim_lane_entered_mono = 0.0
        bail_reason: Optional[str] = None
        spotted_hero: Optional[dict] = None
        hero_streak_id: Optional[int] = None
        hero_streak_count = 0
        odd_follow_target: Optional[dict] = None
        odd_streak_id: Optional[int] = None
        odd_streak_count = 0
        blurry_streak = 0
        refocused_in_camp = False
        wall_z = float(xyz.get("z_deg") or 0.0)
        swim_z = wall_z
        # If the glass wall is clipped right against the z_max soft ceiling (<=5 deg margin & soft <800),
        # drop cleanly -20 deg into the sharp open-water swim lane after 4s instead of wasting 24s on blurred glass!
        wall_quiet_wait_s = 24.0
        if enable_fast_scout and self._last_landed_sharpness is not None and self._last_landed_sharpness < 800.0:
            try:
                st_lim = self.client.get_stage_status()
                z_ax_lim = next((a for a in (st_lim.get("axes") or []) if a.get("name") == "Z"), None)
                if z_ax_lim:
                    zhi_l = z_ax_lim.get("effective_max_deg") if z_ax_lim.get("effective_max_deg") is not None else z_ax_lim.get("max_deg")
                    if zhi_l is not None and (float(zhi_l) - wall_z) <= 5.0:
                        wall_quiet_wait_s = 4.0
                        logger.info(
                            "Habitat wall clipped near z_max (margin=%.1f deg, sharp=%.0f) — fast-peeking swim lane in 4s.",
                            float(zhi_l) - wall_z,
                            float(self._last_landed_sharpness),
                        )
            except Exception:
                pass
        is_rec_now = False
        max_rec_grace_s = min(22.0, max(0.0, float(dwell_s) * 0.5))
        rec_grace_logged = False

        while True:
            elapsed_loop = self._monotonic() - t0
            if elapsed_loop >= eff_dwell_s:
                if not (is_rec_now and elapsed_loop < (eff_dwell_s + max_rec_grace_s)):
                    break
                if not rec_grace_logged:
                    rec_grace_logged = True
                    logger.info(
                        "Camp dwell %.0fs elapsed mid-recording — holding tripod steady up to +%.0fs so clip finishes cleanly.",
                        eff_dwell_s,
                        max_rec_grace_s,
                    )
            if self._stop_requested:
                break
            rep = self.watchdog.check(halt_on_breach=True)
            if not rep.ok:
                return {"ok": False, "peak_tracks": peak_tracks, "safety_action": rep.action, "spotted_hero": None}
            vis = self.client.get_vision_status()
            tracks = vis.get("tracks") or []
            active = [t for t in tracks if not t.get("is_static_bg")]
            genuinely_motile = [
                t for t in active
                if (
                    float(t.get("speed_um_s") or 0.0) >= 10.0
                    or float(t.get("net_disp_um") or 0.0) >= 18.0
                    or (
                        float(t.get("focus_score") or 0.0) >= 900.0
                        and (float(t.get("equiv_diam_um") or 0.0) >= 30.0 or float(t.get("major_um") or 0.0) >= 60.0)
                        and (
                            float(t.get("area_pulsation_ratio") or 0.0) >= 0.22
                            or float(t.get("extent_pulsation_ratio") or 0.0) >= 0.18
                        )
                    )
                )
                and int(t.get("hits") or 0) >= 5
                and (float(t.get("equiv_diam_um") or 0.0) >= 14.0 or float(t.get("equiv_diam_um") or 0.0) == 0.0)
            ]
            peak_tracks = max(peak_tracks, len(active))
            is_rec_now = bool(vis.get("recording"))
            if rec_grace_logged and not is_rec_now:
                logger.info("Active recording completed cleanly during camp grace — wrapping up habitat.")
                break
            has_live_lock = vis.get("locked_track") is not None
            elapsed_c = self._monotonic() - t0
            plane_age_s = (self._monotonic() - swim_lane_entered_mono) if in_swim_lane else elapsed_c
            if is_rec_now:
                living_poll_streak = 2
                if enable_fast_scout and eff_dwell_s < min(150.0, float(dwell_s) * 1.35):
                    eff_dwell_s = min(150.0, float(dwell_s) * 1.35)
                    logger.info(
                        "Recording active at (%.1f, %.1f, %.1f%s) — extending productive oasis dwell to %.0fs.",
                        xyz.get("x_deg", 0.0), xyz.get("y_deg", 0.0),
                        swim_z if in_swim_lane else wall_z,
                        " swim-lane" if in_swim_lane else " wall",
                        eff_dwell_s,
                    )
            elif plane_age_s >= 4.0 and len(genuinely_motile) > 0:
                living_poll_streak += 1
            else:
                living_poll_streak = 0
            if living_poll_streak >= 2:
                if not living_seen:
                    living_seen = True
                    if enable_fast_scout:
                        eff_dwell_s = max(eff_dwell_s, min(80.0, float(dwell_s) * 0.85))
                        logger.info(
                            "Living oasis confirmed at (%.1f, %.1f, %.1f%s) — dwelling %.0fs (extends to %.0fs on clip).",
                            xyz.get("x_deg", 0.0), xyz.get("y_deg", 0.0),
                            swim_z if in_swim_lane else wall_z,
                            " swim-lane" if in_swim_lane else " wall",
                            eff_dwell_s,
                            min(150.0, float(dwell_s) * 1.35),
                        )

            fm = vis.get("frame_metrics") or {}
            f_sharp = float(fm.get("frame_sharpness") or 0.0)

            # Live Defocus Watchdog (wall plane ONLY — swim lane intentionally has soft background!)
            if (not in_swim_lane) and (not is_rec_now) and (not refocused_in_camp) and f_sharp > 0.0 and f_sharp < 55.0:
                blurry_streak += 1
                if blurry_streak >= 3:
                    refocused_in_camp = True
                    blurry_streak = 0
                    xyz, _sh_res = self._ensure_habitat_razor_focus(reason="camp defocus rescue", span_deg=65.0)
                    wall_z = float(xyz.get("z_deg") or wall_z)
                    self.client.set_agent_control(True, "Crossroads Multi-Interaction Camp")
                    self.client.set_vision_mission(
                        preset="group_action",
                        camp_xy=True,
                        mode="track_live",
                        auto_record=True,
                    )
                    continue
            else:
                blurry_streak = 0

            # Fast Living-Oasis Scout: if wall plane has 0 living swimmers after wall_quiet_wait_s (24s, or 4s if ceiling-clipped),
            # peek +22 deg UP into the liquid open-water swim lane (verified empirically: -Z enters solid bottom glass
            # with 0 tracks, while +Z enters the liquid channel!); fall back to -20 deg ONLY when ceiling-clipped near z_max!
            if enable_fast_scout and (not living_seen) and (not is_rec_now):
                if (not in_swim_lane) and elapsed_c >= wall_quiet_wait_s:
                    in_swim_lane = True
                    swim_lane_entered_mono = self._monotonic()
                    st_sw = self.client.get_stage_status()
                    z_ax = next((a for a in (st_sw.get("axes") or []) if a.get("name") == "Z"), None)
                    zlo = (
                        z_ax.get("effective_min_deg")
                        if (z_ax and z_ax.get("effective_min_deg") is not None)
                        else (z_ax.get("min_deg") if z_ax else None)
                    )
                    zhi = (
                        z_ax.get("effective_max_deg")
                        if (z_ax and z_ax.get("effective_max_deg") is not None)
                        else (z_ax.get("max_deg") if z_ax else None)
                    )
                    cur_obj_sw = str(vis.get("active_objective") or "10x").strip().lower()
                    is_hm_sw = cur_obj_sw in ("40x", "100x")
                    peek_up_d = 8.0 if is_hm_sw else 22.0
                    peek_dn_d = 8.0 if is_hm_sw else 20.0
                    pre_d = 4.5 if is_hm_sw else 12.0
                    can_peek_up = (zhi is None) or ((float(zhi) - wall_z) >= (peek_up_d + 10.0))
                    if can_peek_up:
                        z_swim = wall_z + peek_up_d
                        if zhi is not None:
                            z_swim = min(float(zhi) - 6.0, z_swim)
                        peek_lbl = f"+{peek_up_d:.0f} deg"
                    else:
                        z_swim = wall_z - peek_dn_d
                        if zlo is not None:
                            z_swim = max(float(zlo) + 8.0, z_swim)
                        peek_lbl = f"-{peek_dn_d:.0f} deg"
                    swim_z = z_swim
                    z_pre = z_swim - pre_d
                    if zlo is not None:
                        z_pre = max(float(zlo) + 2.0, z_pre)
                    logger.info(
                        "Quiet glass wall (24s, 0 swimmers) — peeking open-water swim lane Z=%.1f deg (%s).",
                        z_swim,
                        peek_lbl,
                    )
                    self.client.set_vision_mode("observe", auto_record=False)
                    self.client.move_stage("Z", z_pre)
                    self._wait_stage_idle(timeout_s=5.0)
                    self.client.move_stage("Z", z_swim)
                    self._wait_stage_idle(timeout_s=5.0)
                    self._sleep(0.35)
                    self.client.set_agent_control(True, f"Open-Water Swim Lane Camp ({peek_lbl})")
                    self.client.set_vision_mission(
                        preset="group_action",
                        camp_xy=True,
                        mode="track_live",
                        auto_record=True,
                    )
                    continue
                elif in_swim_lane and (self._monotonic() - swim_lane_entered_mono) >= 18.0:
                    bail_reason = "quiet_habitat_fast_bail"
                    logger.info(
                        "Quiet habitat on BOTH wall & swim lane (%.0fs, 0 swimmers) — bailing fast to next hotspot!",
                        elapsed_c,
                    )
                    break

            # Immediate Rotifer / Rare-Creature Smooth-Follow Handoff:
            # Whenever a rotifer, genuinely rare specimen, or bold macro swimmer appears (even at the frame
            # edge!) and is confirmed across 2 polls while NOT mid-recording, immediately pivot to smooth XY follow!
            camp_obj = self._resolve_active_objective(vision_status=vis)
            odd_min_elapsed = 2.0 if float(dwell_s) >= 10.0 else 3.0
            if (not is_rec_now) and elapsed_c >= odd_min_elapsed:
                odd_cand = self.chapter_follower.select_odd_follow_subject(
                    tracks, frame_size=camp_frame_size, objective=camp_obj
                )
                if odd_cand is not None:
                    oid = odd_cand.get("track_id")
                    if oid is not None and oid == odd_streak_id:
                        odd_streak_count += 1
                    else:
                        odd_streak_id = oid
                        odd_streak_count = 1
                    if odd_streak_count >= 2:
                        odd_follow_target = odd_cand
                        logger.info(
                            "Spotted %s #%s (D=%.1fum, V=%.1fum/s, odd=%.1f, target=%.0fs) — launching Smooth Cinema Follow!",
                            odd_cand.get("taxon_label") or "Odd Creature",
                            oid,
                            float(odd_cand.get("equiv_diam_um") or 0.0),
                            float(odd_cand.get("speed_um_s") or 0.0),
                            float(odd_cand.get("odd_follow_score") or 0.0),
                            float(odd_cand.get("target_duration_s") or 18.0),
                        )
                        break
                else:
                    odd_streak_id = None
                    odd_streak_count = 0

            # Hand off from dead-still Crossroads Camp to multi-chapter Story Follow ONLY when:
            #  - we are NOT mid-recording, AND
            #  - hero candidate is confirmed on >=2 consecutive polls (kills 1-frame static-diatom glitches!), AND
            #  - either the hero is heading near the outer 26% border, OR >=35s elapsed with no active lock!
            min_handoff_s = min(35.0, float(dwell_s) * 0.30)
            if (not is_rec_now) and elapsed_c >= min(12.0, float(dwell_s) * 0.30):
                cand = self.chapter_follower.select_hero_subject(tracks, objective=camp_obj)
                if cand is not None:
                    cid = cand.get("track_id")
                    if cid is not None and cid == hero_streak_id:
                        hero_streak_count += 1
                    else:
                        hero_streak_id = cid
                        hero_streak_count = 1
                    hero_leaving = self.chapter_follower.is_near_edge(cand, margin=0.26)
                    if hero_streak_count >= 2 and (hero_leaving or (elapsed_c >= min_handoff_s and not has_live_lock)):
                        spotted_hero = cand
                        break
                else:
                    hero_streak_id = None
                    hero_streak_count = 0
            poll_dt = 0.5 if rec_grace_logged else 1.5
            self._sleep(max(0.05, min(poll_dt, float(dwell_s) * 0.25)))

        self.client.set_vision_mode("observe", auto_record=False)
        # Only place the patch on crossroads cooldown if we are NOT immediately handing off to a live follow!
        if spotted_hero is None and odd_follow_target is None:
            self.cooldown_ledger.record_visit(xyz["x_deg"], xyz["y_deg"], story_id=None, label="crossroads_camp")
        return {
            "ok": True,
            "peak_tracks": peak_tracks,
            "living_seen": living_seen,
            "swim_lane_checked": in_swim_lane,
            "bail_reason": bail_reason,
            "stage_xyz": xyz,
            "spotted_hero": spotted_hero,
            "odd_follow_target": odd_follow_target,
        }

    def _run_smooth_creature_follow(self, target: dict, dwell_s: Optional[float] = None) -> dict:
        """Execute a continuous silky-smooth motorized XY follow (`cinema_follow`, 1.0x 1080p,
        steadycam stabilized in post) to capture extended 14-28s documentary shots of rotifers & rare creatures!

        When `target` is a border-edge candidate (`border_clipped` or within 12% of frame edge),
        executes ONE gentle stage-bounds-clamped `pan_px` centering nudge + 1.2s settle BEFORE
        locking & filming so anchored telescoping rotifers are pulled cleanly into center interior.
        """
        lbl = str(target.get("taxon_label") or "Odd Creature")
        tid = target.get("track_id")
        frame_size = self.chapter_follower._get_frame_size()
        st_pre: Optional[dict] = None
        try:
            st_pre = self.client.get_stage_status()
        except Exception:
            st_pre = None
        active_obj = self._resolve_active_objective(stage_status=st_pre)
        budget = plan_follow_budget_for_track(target, objective=active_obj)
        eff_dwell_s = float(dwell_s) if dwell_s is not None else float(budget["dwell_s"])
        look_mode = self._preferred_filming_look(stage_status=st_pre)
        self.client.set_agent_control(True, f"Smooth Cinema Follow: {lbl}")
        self.client.set_vision_optics(look_mode=look_mode, digital_zoom="1.0")

        centered_from_edge = False
        center_nudge_norm = [0.0, 0.0]
        is_border_edge = bool(
            target.get("edge_telescoping")
            or target.get("border_edge_candidate")
            or self.chapter_follower.is_border_edge_track(target, frame_size=frame_size, edge_margin=0.12)
        )
        if is_border_edge:
            dx_n, dy_n = self.chapter_follower.compute_edge_centering_pan(
                target, frame_size=frame_size, stage_status=st_pre, max_pan_norm=0.38
            )
            if math.hypot(dx_n, dy_n) >= 0.02:
                try:
                    self.client.set_vision_mode("observe", auto_record=False)
                    self.client.pan_px(dx_norm=dx_n, dy_norm=dy_n, backlash_comp=True, stream=False)
                    self.chapter_follower._wait_stage_settled(settle_s=1.2)
                    centered_from_edge = True
                    center_nudge_norm = [dx_n, dy_n]
                    logger.info(
                        "Centered border-edge %s #%s via pan_px=(%+.3f, %+.3f) + 1.2s settle before cinema_follow.",
                        lbl,
                        tid,
                        dx_n,
                        dy_n,
                    )
                    post_vis = self.client.get_vision_status()
                    reacq = self.chapter_follower.match_hero_track(
                        post_vis.get("tracks") or [],
                        target,
                        frame_size=frame_size,
                        expected_norm=(0.5, 0.5),
                        max_dist_norm=0.42,
                    )
                    if reacq is not None and reacq.get("track_id") is not None:
                        tid = reacq["track_id"]
                except Exception as exc:
                    logger.warning("Border-edge centering nudge skipped for %s #%s: %s", lbl, tid, exc)

        self.client.set_vision_mission(
            preset="cinema_follow",
            camp_xy=False,
            mode="track_live",
            auto_record=True,
            max_chase_s=max(38.0, float(budget["max_duration_s"]) + 10.0),
        )
        if tid is not None:
            try:
                self.client.lock_vision_target(int(tid))
            except Exception:
                pass
        t0 = self._monotonic()
        last_seen = t0
        saw_recording = False
        grace_s = float(budget["grace_s"])
        lost_timeout_s = float(budget["lost_timeout_s"])
        while True:
            elapsed = self._monotonic() - t0
            if self._stop_requested:
                break
            rep = self.watchdog.check(halt_on_breach=True)
            if not rep.ok:
                break
            vis = self.client.get_vision_status()
            is_rec = bool(vis.get("recording"))
            if is_rec:
                saw_recording = True
                last_seen = self._monotonic()
            else:
                tracks = [t for t in (vis.get("tracks") or []) if not t.get("is_static_bg")]
                if tracks:
                    last_seen = self._monotonic()
            if elapsed >= eff_dwell_s:
                if (not is_rec) or elapsed >= (eff_dwell_s + grace_s):
                    break
            elif (not is_rec) and (self._monotonic() - last_seen) >= lost_timeout_s:
                break
            self._sleep(min(0.6, max(0.05, eff_dwell_s * 0.1)))
        self.client.set_vision_mode("observe", auto_record=False)
        self.client.set_vision_optics(look_mode=look_mode, digital_zoom="auto")
        xyz_end = _extract_stage_xyz(self.client.get_stage_status())
        logger.info(
            "Smooth Cinema Follow finished for %s (%.1fs, target=%.0fs, max=%.0fs, rare=%s, rec=%s, centered=%s) @ (%.1f, %.1f).",
            lbl,
            self._monotonic() - t0,
            float(budget["target_duration_s"]),
            float(budget["max_duration_s"]),
            bool(budget["is_rare"]),
            saw_recording,
            centered_from_edge,
            xyz_end.get("x_deg", 0.0),
            xyz_end.get("y_deg", 0.0),
        )
        return {
            "ok": True,
            "label": lbl,
            "is_rare": bool(budget["is_rare"]),
            "rarity_reason": str(budget["rarity_reason"]),
            "target_duration_s": float(budget["target_duration_s"]),
            "max_duration_s": float(budget["max_duration_s"]),
            "dwell_s": round(eff_dwell_s, 1),
            "saw_recording": saw_recording,
            "centered_from_edge": centered_from_edge,
            "center_nudge_norm": center_nudge_norm,
            "stage_xyz": xyz_end,
        }

    def run_live_activity_scout(self, grid_x: int = 4, grid_y: int = 3) -> dict:
        """Fast (~55s) live whole-slide darkfield optical motion heatmap across the full XY stage bounds.

        Instead of only camping on hours-old static map biofilm clumps (which may sit in depleted middle zones
        after gentle 8s fresh-pond pulls), this sweeps a 4x3 grid using our 3D slide tilt plane + learned Z-offset,
        ranks every region by real live motile organism count, and prepends the hottest active swarms + local
        neighbor patches straight to the front of `self._cached_hotspots`!
        """
        st = self.client.get_stage_status()
        axes = {a.get("name"): a for a in (st.get("axes") or []) if a.get("name")}
        x_ax, y_ax, z_ax = axes.get("X") or {}, axes.get("Y") or {}, axes.get("Z") or {}
        x_lo = x_ax.get("effective_min_deg") if x_ax.get("effective_min_deg") is not None else x_ax.get("min_deg")
        x_hi = x_ax.get("effective_max_deg") if x_ax.get("effective_max_deg") is not None else x_ax.get("max_deg")
        y_lo = y_ax.get("effective_min_deg") if y_ax.get("effective_min_deg") is not None else y_ax.get("min_deg")
        y_hi = y_ax.get("effective_max_deg") if y_ax.get("effective_max_deg") is not None else y_ax.get("max_deg")
        if x_lo is None or x_hi is None or y_lo is None or y_hi is None:
            return {"ran": False, "reason": "missing_xy_limits"}

        x_lo_f, x_hi_f = float(x_lo), float(x_hi)
        y_lo_f, y_hi_f = float(y_lo), float(y_hi)
        if (x_hi_f - x_lo_f) < 10.0 or (y_hi_f - y_lo_f) < 20.0:
            return {"ran": False, "reason": "xy_span_too_small"}

        mx = (x_hi_f - x_lo_f) * 0.12
        my = (y_hi_f - y_lo_f) * 0.12
        xs = [x_lo_f + mx + (x_hi_f - x_lo_f - 2.0 * mx) * (i / max(1, grid_x - 1)) for i in range(grid_x)]
        ys = [y_lo_f + my + (y_hi_f - y_lo_f - 2.0 * my) * (j / max(1, grid_y - 1)) for j in range(grid_y)]

        x_cur = float(x_ax.get("position_deg") or 0.0)
        y_cur = float(y_ax.get("position_deg") or 0.0)
        z_cur = float(z_ax.get("position_deg") or -2600.0)
        z_lo = z_ax.get("effective_min_deg") if z_ax.get("effective_min_deg") is not None else z_ax.get("min_deg")
        z_hi = z_ax.get("effective_max_deg") if z_ax.get("effective_max_deg") is not None else z_ax.get("max_deg")

        def _map_plane_z(xv: float, yv: float) -> Optional[float]:
            if self._map_tilt_plane_abc is not None:
                pa, pb, pc = self._map_tilt_plane_abc
                return pa * xv + pb * yv + pc
            return None

        def _pred_z(xv: float, yv: float) -> float:
            pz = _map_plane_z(xv, yv)
            if pz is not None and self._map_z_offset_samples > 0:
                zp = pz + float(self._map_z_offset_deg)
            elif self._map_tilt_plane_abc is not None:
                pa, pb, _pc = self._map_tilt_plane_abc
                zp = z_cur + pa * (xv - x_cur) + pb * (yv - y_cur)
            else:
                zp = z_cur
            if z_lo is not None:
                zp = max(float(z_lo) + 18.0, zp)
            if z_hi is not None:
                zp = min(float(z_hi) - 18.0, zp)
            return zp

        self.client.set_agent_control(True, "Live Whole-Slide Activity Scout")
        self.client.set_vision_optics(look_mode=self._preferred_filming_look(stage_status=st), digital_zoom="auto")
        self.client.set_vision_mode("observe", auto_record=False)

        scored_stations: list[dict] = []
        calibrated_z_once = False
        for yv in ys:
            for xv in xs:
                if self._stop_requested:
                    break
                rep = self.watchdog.check(halt_on_breach=True)
                if not rep.ok:
                    return {"ran": True, "aborted": True, "stations": len(scored_stations)}
                zv = _pred_z(xv, yv)
                self.client.move_stage("X", round(xv, 2))
                self.client.move_stage("Y", round(yv, 2))
                self.client.move_stage("Z", round(zv - 12.0, 2))
                self._wait_stage_idle(timeout_s=6.0)
                self.client.move_stage("Z", round(zv, 2))
                self._wait_stage_idle(timeout_s=5.0)
                # Let darkfield running-average background model settle cleanly (~2.8s) so static biofilm flocs
                # never trigger false 1-3 frame settling ghost tracks!
                self._sleep(2.8)

                # If first station is soft (drift shifted since last map), run one quick local focus to lock Z-offset!
                vis0 = self.client.get_vision_status()
                sh0 = float((vis0.get("frame_metrics") or {}).get("frame_sharpness") or 0.0)
                if (not calibrated_z_once) and sh0 < 250.0:
                    calibrated_z_once = True
                    try:
                        qf = self.client.quick_focus(span_deg=110.0)
                        best_z = qf.get("best_z_deg") or qf.get("z_deg")
                        best_sh = float(qf.get("best_sharpness") or qf.get("sharpness") or 0.0)
                        plane_z = _map_plane_z(xv, yv)
                        if best_z is not None and best_sh >= 180.0 and plane_z is not None:
                            self._map_z_offset_deg = max(-180.0, min(260.0, float(best_z) - plane_z))
                            self._map_z_offset_samples = max(1, self._map_z_offset_samples + 1)
                            zv = float(best_z)
                            logger.info(
                                "Live scout locked current slide Z-offset -> %+.1f deg (sharp=%.0f).",
                                self._map_z_offset_deg,
                                best_sh,
                            )
                    except Exception:
                        pass

                max_mot = 0
                max_bold = 0
                best_sh = sh0
                for _ in range(4):
                    v = self.client.get_vision_status()
                    tr = v.get("tracks") or []
                    best_sh = max(best_sh, float((v.get("frame_metrics") or {}).get("frame_sharpness") or 0.0))
                    mot = [
                        t for t in tr
                        if not t.get("is_static_bg")
                        and int(t.get("hits", 8) or 0) >= 6
                        and (float(t.get("speed_um_s") or 0.0) >= 7.0 and float(t.get("net_disp_um") or 0.0) >= 12.0)
                    ]
                    bold = [t for t in mot if float(t.get("equiv_diam_um") or 0.0) >= 13.0]
                    max_mot = max(max_mot, len(mot))
                    max_bold = max(max_bold, len(bold))
                    self._sleep(0.50)

                act_score = float(max_bold * 3 + max_mot)
                canon_z = _map_plane_z(xv, yv)
                st_rec = {
                    "x_deg": round(xv, 2),
                    "y_deg": round(yv, 2),
                    "live_motile": max_mot,
                    "live_bold": max_bold,
                    "sharp": round(best_sh, 1),
                    "activity_score": act_score,
                    "aoi_score": 85.0 + min(15.0, act_score * 2.0),
                    "rank_score": 100.0 + act_score * 10.0,
                    "source": "live_activity_scout",
                }
                # Store canonical map-plane Z so _navigate_to_habitat's `_map_z_offset_deg` can NEVER double-add!
                if canon_z is not None:
                    st_rec["z_deg"] = round(canon_z, 2)
                elif best_sh >= 400.0:
                    st_rec["z_deg_abs"] = round(zv, 2)
                if best_sh >= 400.0:
                    st_rec["z_deg_abs"] = round(zv, 2)
                scored_stations.append(st_rec)

        active_hits = [s for s in scored_stations if s["activity_score"] > 0]
        active_hits.sort(key=lambda s: (s["live_bold"], s["live_motile"], s["sharp"]), reverse=True)

        # Build prioritized swarm spots: top live stations + local +-10 deg neighbor explorations around top 2 swarms!
        injected: list[dict] = []
        for idx_h, st_h in enumerate(active_hits[:6]):
            injected.append(st_h)
            if idx_h < 2 and st_h["live_bold"] >= 1:
                for dx, dy in ((10.0, 0.0), (-10.0, 0.0), (0.0, 14.0), (0.0, -14.0)):
                    nx = max(x_lo_f + 4.0, min(x_hi_f - 4.0, st_h["x_deg"] + dx))
                    ny = max(y_lo_f + 6.0, min(y_hi_f - 6.0, st_h["y_deg"] + dy))
                    if math.hypot(nx - st_h["x_deg"], ny - st_h["y_deg"]) < 6.0:
                        continue
                    canon_nz = _map_plane_z(nx, ny)
                    nb_rec: dict[str, Any] = {
                        "x_deg": round(nx, 2),
                        "y_deg": round(ny, 2),
                        "aoi_score": 78.0,
                        "rank_score": 90.0 + st_h["activity_score"] * 5.0,
                        "source": "live_swarm_neighbor",
                    }
                    if canon_nz is not None:
                        nb_rec["z_deg"] = round(canon_nz, 2)
                    injected.append(nb_rec)

        if injected:
            # Clear stale cooldowns on newly confirmed live swarms and prepend them ahead of old map clumps!
            kept_old = [
                sp for sp in self._cached_hotspots
                if all(math.hypot(float(sp.get("x_deg", 0)) - s["x_deg"], float(sp.get("y_deg", 0)) - s["y_deg"]) >= 8.0 for s in injected)
            ]
            self._cached_hotspots = injected + kept_old
            top_s = active_hits[0]
            logger.info(
                "Live whole-slide scout found %d/%d active zones — top swarm @ (%.1f, %.1f) [%d bold / %d motile] -> injected %d fresh targets!",
                len(active_hits),
                len(scored_stations),
                top_s["x_deg"],
                top_s["y_deg"],
                top_s["live_bold"],
                top_s["live_motile"],
                len(injected),
            )
        else:
            logger.info("Live whole-slide scout checked %d zones (0 immediate movers; keeping map hotspots).", len(scored_stations))
        return {
            "ran": True,
            "stations": len(scored_stations),
            "active_zones": len(active_hits),
            "injected_targets": len(injected),
            "top_zone": active_hits[0] if active_hits else None,
        }

    def _run_mixed_hunting_phase(self, cycle_idx: int) -> tuple[list[StoryResult], dict]:
        cfg = self.config
        fresh_spots = self.cooldown_ledger.filter_fresh_points(self._cached_hotspots)
        if not fresh_spots and self._cached_hotspots:
            fresh_spots = list(self._cached_hotspots)
        if not fresh_spots:
            cur_xyz = _extract_stage_xyz(self.client.get_stage_status())
            fresh_spots = [dict(cur_xyz, rank_score=0.0)]
        elif len(fresh_spots) > 1 and self._map_z_offset_samples > 0:
            # Prioritize habitats with >=12 deg Z-ceiling headroom below z_max before ceiling-clipped corners!
            try:
                st_h = self.client.get_stage_status()
                z_ax_h = next((a for a in (st_h.get("axes") or []) if a.get("name") == "Z"), None)
                zhi_h = (
                    z_ax_h.get("effective_max_deg")
                    if (z_ax_h and z_ax_h.get("effective_max_deg") is not None)
                    else (z_ax_h.get("max_deg") if z_ax_h else None)
                )
                if zhi_h is not None:
                    zhi_f = float(zhi_h)
                    off_f = float(self._map_z_offset_deg)

                    def _z_headroom_tier(sp: dict) -> int:
                        if "z_deg" not in sp:
                            return 0
                        margin = zhi_f - (float(sp["z_deg"]) + off_f)
                        return 0 if margin >= 12.0 else (1 if margin >= 5.0 else 2)

                    fresh_spots = sorted(fresh_spots, key=_z_headroom_tier)
            except Exception:
                pass

        stories: list[StoryResult] = []
        crossroads_runs = 0
        revisit_runs = 0
        total_active_seen = 0
        visits = min(max(1, int(cfg.hunters_per_cycle)), max(1, len(fresh_spots)))

        # Build visit itinerary: reserve 1 priority slot (when visits >= 2) for our highest-novelty
        # Cool/Unfamiliar Specimen Revisit Expedition alongside fresh biofilm map hotspots!
        visit_plan: list[dict] = []
        revisit_spot = self.revisit_queue.pick_next_target(cooldown_s=2400.0) if visits >= 2 else None
        if revisit_spot is not None:
            visit_plan.append(revisit_spot)
        for sp in fresh_spots:
            if len(visit_plan) >= visits:
                break
            if revisit_spot is not None and math.hypot(
                float(sp.get("x_deg", 0.0)) - float(revisit_spot["x_deg"]),
                float(sp.get("y_deg", 0.0)) - float(revisit_spot["y_deg"]),
            ) < 8.0:
                continue
            visit_plan.append(sp)
        if not visit_plan:
            visit_plan = [fresh_spots[0]]

        for v_idx, spot in enumerate(visit_plan):
            if self._stop_requested:
                break
            rep = self._ensure_safe()
            if not rep.ok:
                break

            is_revisit = bool(spot.get("is_revisit_specimen"))
            if is_revisit:
                revisit_runs += 1
                logger.info(
                    "Revisit Expedition -> %s @ (%.1f, %.1f, Z=%s) [novelty=%.1f]",
                    spot.get("label", "Specimen"),
                    float(spot.get("x_deg", 0.0)),
                    float(spot.get("y_deg", 0.0)),
                    spot.get("z_deg"),
                    float(spot.get("novelty_score") or 0.0),
                )
            xyz = self._navigate_to_habitat(spot)

            # Quick habitat scout using objective-appropriate optical look ('raw_wb' on 40x/100x, 'darkfield' on 10x)
            self.client.set_vision_optics(look_mode=self._preferred_filming_look(), digital_zoom="auto")
            self.client.set_vision_mode("observe", auto_record=False)
            if cfg.scout_dwell_s > 0:
                self._sleep(float(cfg.scout_dwell_s))

            vis = self.client.get_vision_status()
            tracks = vis.get("tracks") or []
            active_tracks = [t for t in tracks if not t.get("is_static_bg")]
            total_active_seen += len(active_tracks)

            if active_tracks:
                if self._best_habitat is None or len(active_tracks) >= int(self._best_habitat.get("active_count", 0)):
                    self._best_habitat = {
                        **xyz,
                        "active_count": len(active_tracks),
                        "recorded_at": datetime.now().isoformat(timespec="seconds"),
                    }

            cam = self.client.get_camera_status()
            frame_size = (int(cam.get("width") or 1920), int(cam.get("height") or 1080))
            hunt_obj = self._resolve_active_objective(vision_status=vis)
            odd_lead = self.chapter_follower.select_odd_follow_subject(
                tracks, frame_size=frame_size, objective=hunt_obj
            )
            hero = self.chapter_follower.select_hero_subject(
                tracks, frame_size=frame_size, objective=hunt_obj
            )

            # Alternate Multi-Chapter Story Follow (even visits, incl. stitched documentaries) &
            # Crossroads Multi-Interaction Camp (odd visits with >=2 organisms, catching multi-organism
            # interactions first and handing off within 2s to Smooth Cinema Follow for rotifers/rare creatures!).
            # Solo rotifers/rare/odd creatures on odd visits launch Smooth Cinema Follow immediately.
            prefer_story = (v_idx % 2 == 0)
            if odd_lead is not None and (
                (odd_lead.get("edge_telescoping") and hero is None)
                or ((not prefer_story) and len(active_tracks) <= 1)
            ):
                follow_res = self._run_smooth_creature_follow(odd_lead)
                if is_revisit:
                    self.revisit_queue.mark_visit(
                        float(spot["x_deg"]), float(spot["y_deg"]), produced_activity=bool(active_tracks or follow_res.get("saw_recording"))
                    )
            elif hero is not None and (prefer_story or len(active_tracks) <= 1):
                story = self.chapter_follower.follow_organism_story(
                    initial_hero=hero,
                    max_chapters=cfg.story_max_chapters,
                    chapter_dwell_s=cfg.story_chapter_dwell_s,
                    reacquire_timeout_s=cfg.story_reacquire_timeout_s,
                    poll_interval_s=cfg.story_poll_interval_s,
                    stop_flag=lambda: self._stop_requested,
                    pan_focus_max_sharpness=75.0,
                )
                if story.chapters:
                    stories.append(story)
                    self._shift_state["total_stories"] += 1
                if is_revisit:
                    self.revisit_queue.mark_visit(
                        float(spot["x_deg"]), float(spot["y_deg"]), produced_activity=bool(active_tracks or story.chapters)
                    )
            elif active_tracks or float(spot.get("aoi_score") or 0.0) >= 30.0:
                camp_res = self._run_crossroads_camp(xyz, dwell_s=cfg.crossroads_dwell_s)
                crossroads_runs += 1
                total_active_seen += int(camp_res.get("peak_tracks") or 0)
                if is_revisit:
                    self.revisit_queue.mark_visit(
                        float(spot["x_deg"]),
                        float(spot["y_deg"]),
                        produced_activity=bool(camp_res.get("living_seen") or active_tracks),
                    )
                if camp_res.get("odd_follow_target") is not None and not self._stop_requested:
                    self._run_smooth_creature_follow(camp_res["odd_follow_target"])
                elif camp_res.get("spotted_hero") is not None and not self._stop_requested:
                    story = self.chapter_follower.follow_organism_story(
                        initial_hero=camp_res["spotted_hero"],
                        max_chapters=cfg.story_max_chapters,
                        chapter_dwell_s=cfg.story_chapter_dwell_s,
                        reacquire_timeout_s=cfg.story_reacquire_timeout_s,
                        poll_interval_s=cfg.story_poll_interval_s,
                        stop_flag=lambda: self._stop_requested,
                        ignore_cooldown=True,
                        pan_focus_max_sharpness=75.0,
                    )
                    if story.chapters:
                        stories.append(story)
                        self._shift_state["total_stories"] += 1
            elif is_revisit:
                self.revisit_queue.mark_visit(float(spot["x_deg"]), float(spot["y_deg"]), produced_activity=False)

        if total_active_seen == 0:
            self._consecutive_empty_scouts += 1
        else:
            self._consecutive_empty_scouts = 0

        summary = {
            "visits": len(visit_plan),
            "revisit_expeditions": revisit_runs,
            "revisit_queue_size": self.revisit_queue.count,
            "stories_recorded": len(stories),
            "crossroads_camps": crossroads_runs,
            "active_tracks_seen": total_active_seen,
            "consecutive_empty_scouts": self._consecutive_empty_scouts,
        }
        return stories, summary

    def _run_post_cycle_curation(
        self,
        cycle_stories: list[StoryResult],
        pre_cycle_enc_ids: set[str],
    ) -> dict:
        cfg = self.config
        stitched_outputs: list[dict] = []
        sr_photos: list[dict] = []
        regraded = False

        all_encs = (self.client.list_encounters(limit=500) or {}).get("encounters") or []
        new_encs = [e for e in all_encs if e.get("id") and str(e["id"]) not in pre_cycle_enc_ids]
        if new_encs:
            new_ids = [str(e["id"]) for e in new_encs if e.get("id")]
            try:
                try:
                    self.client.regrade_encounters(enc_ids=new_ids)
                except TypeError:
                    self.client.regrade_encounters()
                regraded = True
                all_encs = (self.client.list_encounters(limit=500) or {}).get("encounters") or []
                new_encs = [e for e in all_encs if e.get("id") and str(e["id"]) not in pre_cycle_enc_ids]
            except Exception as exc:
                logger.warning("Post-cycle regrade failed: %s", exc)

        # 1) Automatically stitch any completed >= 2-chapter stories into 1920x1080 VP80 WebMs
        # Strictly verify unique, surviving, NEW-cycle chapters (never stitch discarded or old historical clips!).
        live_new_ids = {str(e["id"]) for e in new_encs if e.get("id")}
        for story in cycle_stories:
            if len(story.chapters) < 2:
                continue
            seen_ch_ids: set[str] = set()
            valid_chapters: list[ChapterRecord] = []
            for ch in story.chapters:
                cid = str(ch.encounter_id or "")
                if (
                    cid
                    and cid not in seen_ch_ids
                    and cid in live_new_ids
                    and ch.video_path
                    and Path(ch.video_path).exists()
                ):
                    seen_ch_ids.add(cid)
                    valid_chapters.append(ch)
            if len(valid_chapters) < 2:
                continue
            clip_paths = [Path(c.video_path) for c in valid_chapters]
            labels = [c.chapter_label for c in valid_chapters]
            self.stories_dir.mkdir(parents=True, exist_ok=True)
            out_webm = self.stories_dir / f"{story.story_id}.webm"
            try:
                res = self._stitch_fn(
                    clip_paths=clip_paths,
                    out_webm_path=out_webm,
                    title=story.title,
                    chapter_labels=labels,
                    fade_s=0.45,
                    out_size=(1920, 1080),
                )
                story.stitched_path = str(out_webm)
                meta_path = self.stories_dir / f"{story.story_id}_meta.json"
                meta_path.write_text(json.dumps({"story": story.to_dict(), "render": res}, indent=2), encoding="utf-8")
                stitched_outputs.append({"story_id": story.story_id, "out_path": str(out_webm), "chapters": len(clip_paths)})
                self._shift_state["total_stitched_stories"] += 1
            except Exception as exc:
                logger.warning("Failed to stitch story %s: %s", story.story_id, exc)

        # 1b) Oasis Highlight Mini-Documentary: when a high-yield cycle captures >=2 verified new clips
        # (Quality v2 calibrated: Q >= 66 or U >= 62 & Q >= 60, dur >= 2.0s) during Crossroads Camps,
        # assemble a polished 2-4 chapter 1920x1080 Oasis Mini-Documentary automatically!
        if not stitched_outputs:
            oasis_clips = [
                e
                for e in new_encs
                if (
                    float(e.get("quality_score") or 0.0) >= 66.0
                    or (
                        float(e.get("uniqueness_score") or 0.0) >= 62.0
                        and float(e.get("quality_score") or 0.0) >= 60.0
                    )
                )
                and float(e.get("duration_s") or 0.0) >= 2.0
                and not any(str(tg).startswith("audit_flagged_") for tg in (e.get("behavior_tags") or []))
                and e.get("video_path")
                and Path(str(e["video_path"])).exists()
            ]
            # Sort chronologically (oldest -> newest) after picking top 4 by quality
            oasis_clips.sort(key=lambda e: float(e.get("quality_score") or 0.0), reverse=True)
            oasis_pick = sorted(oasis_clips[:4], key=lambda e: str(e.get("id") or ""))
            if len(oasis_pick) >= 2:
                stamp_o = datetime.now().strftime("%Y%m%d_%H%M%S")
                oasis_id = f"story_{stamp_o}_oasis"
                clip_paths_o = [Path(str(e["video_path"])) for e in oasis_pick]
                labels_o = [
                    f"Chapter {k + 1} · {str(e.get('taxon_label') or 'Micro-Organism')} (Q={float(e.get('quality_score') or 0.0):.0f})"
                    for k, e in enumerate(oasis_pick)
                ]
                lead_taxon = str(oasis_pick[0].get("taxon_label") or "Pond Oasis")
                self.stories_dir.mkdir(parents=True, exist_ok=True)
                out_webm_o = self.stories_dir / f"{oasis_id}.webm"
                try:
                    res_o = self._stitch_fn(
                        clip_paths=clip_paths_o,
                        out_webm_path=out_webm_o,
                        title=f"{lead_taxon} Oasis Highlights",
                        chapter_labels=labels_o,
                        fade_s=0.45,
                        out_size=(1920, 1080),
                    )
                    meta_o = {
                        "story": {
                            "story_id": oasis_id,
                            "title": f"{lead_taxon} Oasis Highlights",
                            "kind": "oasis_highlight_reel",
                            "encounter_ids": [str(e.get("id")) for e in oasis_pick],
                            "chapter_labels": labels_o,
                            "stitched_path": str(out_webm_o),
                        },
                        "render": res_o,
                    }
                    (self.stories_dir / f"{oasis_id}_meta.json").write_text(
                        json.dumps(meta_o, indent=2), encoding="utf-8"
                    )
                    stitched_outputs.append(
                        {"story_id": oasis_id, "out_path": str(out_webm_o), "chapters": len(clip_paths_o)}
                    )
                    self._shift_state["total_stitched_stories"] += 1
                except Exception as exc:
                    logger.warning("Failed to stitch oasis highlight story %s: %s", oasis_id, exc)

        # 2) Extract up to `sr_max_per_cycle` multi-frame SR 1920x1080 photo from new top clips (Q >= 88, dur >= 3.5s)
        sr_candidates = [
            e
            for e in new_encs
            if str(e.get("id")) not in self._photographed_enc_ids
            and float(e.get("quality_score") or 0.0) >= float(cfg.sr_min_quality)
            and float(e.get("duration_s") or 0.0) >= float(cfg.sr_min_duration_s)
            and not any(str(tg).startswith("audit_flagged_") for tg in (e.get("behavior_tags") or []))
            and e.get("video_path")
        ]
        sr_candidates.sort(key=lambda e: float(e.get("quality_score") or 0.0), reverse=True)
        for enc in sr_candidates[: max(0, int(cfg.sr_max_per_cycle))]:
            try:
                meta = self._sr_extract_fn(enc, self.photos_dir)
                if meta is not None:
                    self._photographed_enc_ids.add(str(enc["id"]))
                    sr_photos.append({"photo_id": meta.get("id"), "source_encounter_id": enc.get("id")})
                    self._shift_state["total_sr_photos"] += 1
            except Exception as exc:
                logger.warning("SR photo extraction failed for %s: %s", enc.get("id"), exc)

        # 3) Record high-value / rare / multi-organism new sightings into persistent Revisit Queue!
        revisit_added = 0
        for enc in new_encs:
            q_e = float(enc.get("quality_score") or 0.0)
            u_e = float(enc.get("uniqueness_score") or 0.0)
            tags_e = [str(tg).lower() for tg in (enc.get("behavior_tags") or [])]
            if any(tg.startswith("audit_flagged_") for tg in tags_e):
                continue
            lbl_e = str(enc.get("taxon_label") or "")
            is_rare_kw = any(k in lbl_e.lower() for k in SpecimenRevisitQueue.RARE_TAXA_KEYWORDS)
            is_rare_cls, _ = is_rare_specimen(enc)
            is_rare = is_rare_kw or is_rare_cls
            n_org = int(enc.get("max_sharp_microbes") or 1)
            starred_e = bool(enc.get("starred"))
            if not (
                q_e >= 70.0
                or u_e >= 68.0
                or starred_e
                or (is_rare and q_e >= 62.0)
                or (n_org >= 2 and q_e >= 65.0)
            ):
                continue
            tpath = enc.get("telemetry_path")
            if not tpath or not Path(str(tpath)).exists():
                continue
            try:
                first_line = Path(str(tpath)).read_text(encoding="utf-8").splitlines()[0]
                st_d = (json.loads(first_line).get("stage") or {})
                if st_d.get("X") is not None and st_d.get("Y") is not None:
                    self.revisit_queue.record_sighting(
                        x_deg=float(st_d["X"]),
                        y_deg=float(st_d["Y"]),
                        z_deg=float(st_d["Z"]) if st_d.get("Z") is not None else None,
                        label=lbl_e or "Notable Organism",
                        quality_score=q_e,
                        source="clip",
                        multi_org=n_org,
                        starred=starred_e,
                        encounter_id=str(enc.get("id") or ""),
                    )
                    revisit_added += 1
            except Exception:
                continue

        return {
            "regraded": regraded,
            "new_encounters": len(new_encs),
            "stitched_stories": stitched_outputs,
            "sr_photos": sr_photos,
            "revisit_added": revisit_added,
        }

    def run_cycle(self, cycle_idx: int) -> dict:
        """Execute ONE complete unattended observatory cycle."""
        t0 = self._monotonic()
        cycle_rec: dict[str, Any] = {
            "cycle": cycle_idx,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "safety": None,
            "pump": None,
            "bio_plane": None,
            "map": None,
            "hunting": None,
            "curation": None,
            "status": "RUNNING",
        }

        # 1) Safety check
        safety_rep = self._ensure_safe()
        cycle_rec["safety"] = safety_rep.to_dict()
        if not safety_rep.ok:
            cycle_rec["status"] = f"ABORTED_{safety_rep.action.upper()}"
            self._shift_state["abort_reason"] = "; ".join(safety_rep.reasons)
            return cycle_rec

        pre_encs = (self.client.list_encounters(limit=500) or {}).get("encounters") or []
        pre_enc_ids = {str(e["id"]) for e in pre_encs if e.get("id")}

        # 2) Slide freshness & biological plane lock
        cycle_rec["pump"] = self._run_pump_freshness(cycle_idx)
        if self._stop_requested:
            cycle_rec["status"] = "STOPPED"
            return cycle_rec
        cycle_rec["bio_plane"] = self._lock_safe_bio_plane(cycle_idx=cycle_idx)
        if self._stop_requested:
            cycle_rec["status"] = "STOPPED"
            return cycle_rec

        # 3) Full-Slide 10x Map (periodic)
        cycle_rec["map"] = self._run_full_slide_map(cycle_idx)
        if str((cycle_rec["map"] or {}).get("state", "")).startswith("SAFETY_"):
            cycle_rec["status"] = str(cycle_rec["map"]["state"])
            self._shift_state["abort_reason"] = "; ".join(cycle_rec["map"].get("safety_reasons") or [])
            return cycle_rec
        if self._stop_requested:
            cycle_rec["status"] = "STOPPED"
            return cycle_rec

        # 3b) Adaptive Live Whole-Slide Microbe Scout (45-60s):
        # Run on Cycle 1, right after any fresh pond clear, or whenever the previous cycle saved 0 clips
        # so we fly straight to wherever live microbes are swarming RIGHT NOW (e.g. inlet/outlet ends)!
        if (
            self.config.live_scout_enabled
            and float(self.config.crossroads_dwell_s) >= 45.0
            and (
                cycle_idx == 1
                or bool((cycle_rec["pump"] or {}).get("pumped"))
                or self._last_cycle_new_clips == 0
            )
            and not self._stop_requested
        ):
            cycle_rec["live_scout"] = self.run_live_activity_scout()
            if self._stop_requested:
                cycle_rec["status"] = "STOPPED"
                return cycle_rec

        # 4) Mixed Clip Hunting + Step-and-Camp Story Following
        cycle_stories, hunt_summary = self._run_mixed_hunting_phase(cycle_idx)
        cycle_rec["hunting"] = hunt_summary

        # 5) Post-Cycle Auto-Curation
        cycle_rec["curation"] = self._run_post_cycle_curation(cycle_stories, pre_enc_ids)
        self._last_cycle_new_clips = int((cycle_rec["curation"] or {}).get("new_clips_count") or 0)
        cycle_rec["elapsed_s"] = round(self._monotonic() - t0, 2)
        cycle_rec["ended_at"] = datetime.now().isoformat(timespec="seconds")
        cycle_rec["status"] = "COMPLETED"
        return cycle_rec

    def _graceful_shutdown_park(self) -> None:
        """Leave microscope parked on the best recent active habitat in live darkfield observe mode."""
        try:
            rep = self.watchdog.check(halt_on_breach=False)
            if rep.ok and self._best_habitat is not None:
                self.client.move_stage("X", float(self._best_habitat["x_deg"]))
                self.client.move_stage("Y", float(self._best_habitat["y_deg"]))
                if "z_deg" in self._best_habitat:
                    self.client.move_stage("Z", float(self._best_habitat["z_deg"]))
                self._wait_stage_idle(timeout_s=8.0)
        except Exception as exc:
            logger.warning("Could not park on best habitat during shutdown: %s", exc)
        try:
            self.client.set_vision_optics(look_mode=self._preferred_filming_look(), digital_zoom="1.0")
        except Exception:
            pass
        try:
            self.client.set_vision_mode("observe", auto_record=False)
        except Exception:
            pass
        try:
            self.client.set_agent_control(False, "")
        except Exception:
            pass

    def run_shift(self, install_signal_handlers: bool = True) -> dict:
        """Run the unattended multi-day shift with SIGINT/SIGTERM safety and persistent shift_log.json."""
        cfg = self.config
        self._stop_requested = False
        self._shift_state["started_at"] = datetime.now().isoformat(timespec="seconds")
        self._shift_state["status"] = "RUNNING"
        self._shift_state["abort_reason"] = None
        self._save_shift_log()

        prev_handlers: dict[int, Any] = {}
        is_main_thread = threading.current_thread() is threading.main_thread()
        if install_signal_handlers and is_main_thread:
            def _handle_sig(signum, _frame):
                logger.info("Signal %s received — requesting graceful observatory shutdown.", signum)
                self.request_stop()

            for sig_name in ("SIGINT", "SIGTERM"):
                sig = getattr(signal, sig_name, None)
                if sig is not None:
                    try:
                        prev_handlers[sig] = signal.getsignal(sig)
                        signal.signal(sig, _handle_sig)
                    except Exception:
                        pass

        shift_deadline = self._monotonic() + max(0.0, float(cfg.hours)) * 3600.0
        cycle_idx = 0

        try:
            while not self._stop_requested:
                if cfg.max_cycles is not None and cycle_idx >= int(cfg.max_cycles):
                    break
                if cycle_idx > 0 and self._monotonic() >= shift_deadline:
                    break
                cycle_idx += 1
                try:
                    rec = self.run_cycle(cycle_idx)
                except Exception as exc:
                    logger.exception("Unhandled error in shift cycle %d: %s", cycle_idx, exc)
                    rec = {
                        "cycle": cycle_idx,
                        "status": "ERROR",
                        "error": str(exc),
                        "ended_at": datetime.now().isoformat(timespec="seconds"),
                    }
                    # Verify hardware safety before deciding whether to continue
                    rep = self.watchdog.check(halt_on_breach=True)
                    if not rep.ok:
                        self._shift_state["abort_reason"] = "; ".join(rep.reasons)
                        self._shift_state["cycles"].append(rec)
                        self._shift_state["status"] = "ABORTED_SAFETY"
                        self._save_shift_log()
                        break

                self._shift_state["cycles"].append(rec)
                if rec.get("status") == "COMPLETED":
                    self._shift_state["cycles_completed"] += 1
                self._save_shift_log()

                if str(rec.get("status", "")).startswith(("ABORTED", "SAFETY_")):
                    self._shift_state["status"] = "ABORTED_SAFETY"
                    break
            else:
                self._shift_state["status"] = "STOPPED"

            if self._shift_state["status"] == "RUNNING":
                self._shift_state["status"] = "COMPLETED"
        finally:
            self._graceful_shutdown_park()
            self._shift_state["ended_at"] = datetime.now().isoformat(timespec="seconds")
            self._save_shift_log()
            for sig, prev in prev_handlers.items():
                try:
                    signal.signal(sig, prev)
                except Exception:
                    pass

        return dict(self._shift_state)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m app.vision.story_director",
        description="AutoScope Step-and-Camp Documentary Chapter Follower & Multi-Day Unsupervised Shift Runner.",
    )
    p.add_argument("--base-url", default="http://127.0.0.1:8000", help="AutoScope server URL (default: http://127.0.0.1:8000).")
    p.add_argument("--hours", type=float, default=48.0, help="Total unattended shift duration in hours (default: 48).")
    p.add_argument("--max-cycles", type=int, default=None, help="Optional hard cap on number of cycles.")
    p.add_argument("--map-every", type=int, default=2, help="Run a full-slide 10x RAW map every N cycles (default: 2).")
    p.add_argument("--pump-every", type=int, default=4, help="Run fresh pond pump cycle every N cycles (default: 4, rate-limited <=2/hr).")
    p.add_argument("--pump-seconds", type=float, default=8.0, help="Fresh pond water flush duration in seconds (default: 8, hard cap 10s for slide seal safety).")
    p.add_argument("--hunters-per-cycle", type=int, default=4, help="Habitat story/crossroads visits per cycle (default: 4).")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="AutoScope data directory for logs, stories, and SR photos.")
    p.add_argument("--no-initial-map", action="store_true", help="Skip mapping on cycle 1 (jump straight into clip hunting + story following; map on next interval).")
    p.add_argument("--no-initial-pump", action="store_true", help="Skip pumping on cycle 1 (keep current slide sample first).")
    p.add_argument("--seed-scan-id", default=None, help="Optional completed scan_id whose hotspots seed Cycle 1 clip hunting.")
    p.add_argument("--crossroads-dwell", type=float, default=90.0, help="Crossroads multi-interaction dwell seconds per spot (default: 90).")
    p.add_argument(
        "--filming-look",
        default=None,
        choices=["auto", "raw", "raw_wb", "brightfield", "darkfield", "dic", "rheinberg"],
        help="Optional override for live filming optical look (default: auto -> 'raw_wb' on 40x/100x, 'darkfield' on 10x/4x).",
    )
    p.add_argument("--dry-safety-check", action="store_true", help="Run a single HardwareSafetyWatchdog check and exit.")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    client = HttpAutoScopeClient(base_url=args.base_url)

    if args.dry_safety_check:
        wd = HardwareSafetyWatchdog(client=client, disk_path=args.data_dir)
        rep = wd.check(halt_on_breach=False)
        print(json.dumps(rep.to_dict(), indent=2))
        return 0 if rep.ok else 2

    cfg = ShiftConfig(
        hours=args.hours,
        max_cycles=args.max_cycles,
        map_every_n_cycles=args.map_every,
        map_on_first_cycle=not bool(args.no_initial_map),
        pump_every_n_cycles=args.pump_every,
        pump_on_first_cycle=not bool(args.no_initial_pump),
        pump_seconds=max(0.5, min(10.0, float(args.pump_seconds))),
        hunters_per_cycle=args.hunters_per_cycle,
        crossroads_dwell_s=args.crossroads_dwell,
        filming_look_mode=args.filming_look,
        data_dir=args.data_dir,
    )
    director = UnsupervisedObservatoryDirector(client=client, config=cfg)
    if args.seed_scan_id:
        try:
            hs = director.seed_from_scan(args.seed_scan_id, reset_z_offset=False)
            if hs:
                logger.info("Seeded Cycle 1 with %d hotspots from %s", len(hs), args.seed_scan_id)
        except Exception as exc:
            logger.warning("Could not load seed hotspots from %s: %s", args.seed_scan_id, exc)
    result = director.run_shift(install_signal_handlers=True)
    logger.info(
        "Shift finished with status=%s | cycles=%d | maps=%d | stories=%d | stitched=%d | sr_photos=%d",
        result.get("status"),
        result.get("cycles_completed", 0),
        result.get("total_maps", 0),
        result.get("total_stories", 0),
        result.get("total_stitched_stories", 0),
        result.get("total_sr_photos", 0),
    )
    return 0 if result.get("status") in ("COMPLETED", "STOPPED") else 1


if __name__ == "__main__":
    sys.exit(main())
