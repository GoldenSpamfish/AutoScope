"""Unit tests for rare-specimen classification, extended follow budgets, priority lock-on,
StoryDirector extended rare follows, and short-clip quality demotion with rare exemption."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.vision.autonomy import AutonomyController
from app.vision.recorder import (
    RARE_EXTRA_IDLE_GRACE_S,
    RARE_MAX_RECORD_DURATION_S,
    SHORT_CLIP_THRESHOLD_S,
    STANDARD_IDLE_GRACE_S,
    STANDARD_MAX_RECORD_DURATION_S,
    EncounterCatalog,
    EncounterRecorder,
    apply_short_clip_penalty,
    compute_quality_score,
    is_rare_specimen,
)
from app.vision.story_director import (
    STORY_TARGET_SPECS,
    HardwareSafetyWatchdog,
    ShiftConfig,
    StepAndCampChapterFollower,
    UnsupervisedObservatoryDirector,
    plan_follow_budget_for_track,
)
from app.vision.tracker import Detection, TrackedMicrobe


class _StubCamera:
    def set_overlay_renderer(self, fn: Any) -> None:
        self._renderer = fn

    def get_status(self) -> dict:
        return {"streaming": False, "fps": 20.0, "width": 1920, "height": 1080}


class _StubStage:
    def __init__(self, objective: str = "40x") -> None:
        self._objective = objective

    def get_calibration(self) -> dict:
        return {
            "active_objective": self._objective,
            "objectives": {
                "10x": {"um_per_px": 0.65, "deg_per_px_matrix": [[0.005, 0.0], [0.0, 0.005]]},
                "40x": {"um_per_px": 0.16, "deg_per_px_matrix": [[0.00125, 0.0], [0.0, 0.00125]]},
            },
        }

    def get_positions_snapshot(self) -> dict:
        return {"X": -50.0, "Y": -200.0, "Z": -3300.0}

    def get_motion_flags(self) -> dict:
        return {"X": False, "Y": False, "Z": False}

    def get_status(self) -> dict:
        return {"connected": True, "axes": []}


class _StubRelay:
    def get_status(self) -> dict:
        return {"connected": False, "running": False}


def _make_track(
    track_id: int,
    *,
    cx: float = 960.0,
    cy: float = 540.0,
    diam_um: float = 10.0,
    um_per_px: float = 0.16,
    speed_um_s: float = 25.0,
    net_disp_um: float = 30.0,
    total_travel_um: float = 45.0,
    focus_score: float = 2200.0,
    hits: int = 12,
    misses: int = 0,
    taxon_label: str = "Agile Flagellate",
    taxon_group: str = "flagellate",
    is_static_bg: bool = False,
    interest_score: float = 80.0,
    area_hist: list[float] | None = None,
    extent_hist: list[float] | None = None,
) -> TrackedMicrobe:
    diam_px = max(4.0, diam_um / max(1e-4, um_per_px))
    area_px = math.pi * (diam_px * 0.5) ** 2
    bw = max(6, int(round(diam_px)))
    bh = max(6, int(round(diam_px)))
    tr = TrackedMicrobe(
        track_id=track_id,
        bbox=(int(round(cx - bw * 0.5)), int(round(cy - bh * 0.5)), bw, bh),
        cx=cx,
        cy=cy,
        vx_px_s=speed_um_s / max(1e-4, um_per_px),
        vy_px_s=0.0,
        area_px=area_px,
        focus_score=focus_score,
        peak_focus_score=focus_score,
        hits=hits,
        misses=misses,
        total_travel_px=total_travel_um / max(1e-4, um_per_px),
        interest_score=interest_score,
        taxon_label=taxon_label,
        taxon_confidence=0.85,
        taxon_group=taxon_group,
        is_static_bg=is_static_bg,
    )
    tr.start_cx = cx - (net_disp_um / max(1e-4, um_per_px))
    tr.start_cy = cy
    if area_hist:
        tr.area_hist.clear()
        for a in area_hist:
            tr.area_hist.append(float(a))
    if extent_hist:
        tr.extent_hist.clear()
        for e in extent_hist:
            tr.extent_hist.append(float(e))
    return tr


class TestRareSpecimenClassifier(unittest.TestCase):
    def test_rare_taxa_keywords_and_behaviors_detected(self) -> None:
        rare_cases = [
            {"taxon_label": "Bdelloid Rotifer", "equiv_diam_um": 35.0, "speed_um_s": 12.0},
            {"taxon_label": "Gonium pectorale (16-Cell Colonial Green Alga)", "equiv_diam_um": 34.0},
            {"taxon_label": "Pandorina Colony", "equiv_diam_um": 28.0},
            {"taxon_label": "Cosmarium Desmid", "equiv_diam_um": 24.0},
            {"taxon_label": "Stentor coeruleus"},
            {"taxon_label": "Paramecium bursaria"},
            {"taxon_label": "Frontonia leucas"},
            {"taxon_label": "Spirostomum ambiguum"},
            {"taxon_label": "Vorticella"},
            {"taxon_label": "Tardigrade"},
            {"taxon_label": "Nematode"},
            {"taxon_label": "Amoeba proteus"},
            {"taxon_label": "Euglena gracilis"},
            {"taxon_label": "Unclassified", "behavior_tags": ["predation", "feeding"]},
            {"taxon_label": "Unclassified", "behavior_tags": ["macro_reveal", "1080p"]},
            {"taxon_label": "Unclassified", "agent_notes": "Caught cell budding and dividing mid-frame"},
            {"taxon_label": "Unclassified", "agent_notes": "Conjugating bilobed pair with strike"},
        ]
        for case in rare_cases:
            ok, reason = is_rare_specimen(case)
            self.assertTrue(ok, f"Expected rare=True for {case}, got ({ok}, {reason})")
            self.assertTrue(bool(reason), f"Expected non-empty rarity reason for {case}")

    def test_pulsating_anchored_rotifer_tracks_detected(self) -> None:
        # 1. Real TrackedMicrobe with telescoping area & extent history (tracker.py relative swing >= 0.24)
        rot = TrackedMicrobe(
            track_id=501,
            bbox=(920, 480, 60, 80),
            cx=950.0,
            cy=520.0,
            area_px=2600.0,
            focus_score=2100.0,
            peak_focus_score=2100.0,
            motion_cue=14.0,
            taxon_label="Micro-Organism",
        )
        for idx, (bw, bh, area) in enumerate([(60, 80, 2600.0), (66, 108, 3600.0), (70, 124, 4400.0), (62, 84, 2750.0)], start=1):
            rot.predict(0.1, (0.0, 0.0), frame_shape=(1080, 1920))
            rot.update(
                Detection(bbox=(920, 480, bw, bh), cx=950.0, cy=520.0, area_px=area, focus_score=2100.0, motion_cue=14.0),
                dt=0.1,
                timestamp=10.0 + idx * 0.1,
            )
        self.assertGreaterEqual(rot.area_pulsation_ratio, 0.24)
        self.assertGreaterEqual(rot.extent_pulsation_ratio, 0.24)
        ok, reason = is_rare_specimen(rot, objective="10x", um_per_px=0.65)
        self.assertTrue(ok, f"Pulsating TrackedMicrobe must be classified rare: {reason}")
        self.assertEqual(reason, "pulsating_telescoping")

        # 2. Dict passing ratio >= 1.24 (explicit max/min convention) also passes cleanly
        ok_hi, reason_hi = is_rare_specimen(
            {"extent_pulsation_ratio": 1.32, "area_pulsation_ratio": 1.28, "equiv_diam_um": 32.0, "is_static_bg": False},
            objective="40x",
        )
        self.assertTrue(ok_hi)
        self.assertEqual(reason_hi, "pulsating_telescoping")

    def test_large_motile_macro_swimmers_40x_and_10x(self) -> None:
        # 40x: >= 22 um motile swimmer is rare; 18 um common ciliate is NOT rare
        swimmer_40x = _make_track(1, diam_um=24.5, um_per_px=0.16, speed_um_s=18.0, net_disp_um=25.0, taxon_label="Oval Ciliate")
        ok_40, reason_40 = is_rare_specimen(swimmer_40x, objective="40x", um_per_px=0.16)
        self.assertTrue(ok_40, f"24.5um swimmer on 40x must be rare: {reason_40}")
        self.assertIn("macro_swimmer_40x", reason_40)

        small_40x = _make_track(2, diam_um=16.0, um_per_px=0.16, speed_um_s=30.0, net_disp_um=40.0, taxon_label="Oval Ciliate")
        self.assertFalse(is_rare_specimen(small_40x, objective="40x", um_per_px=0.16)[0])

        # 10x: >= 42 um motile swimmer is rare; 30 um routine ciliate is NOT rare
        swimmer_10x = _make_track(3, diam_um=46.0, um_per_px=0.65, speed_um_s=22.0, net_disp_um=32.0, taxon_label="Large Ciliate")
        ok_10, reason_10 = is_rare_specimen(swimmer_10x, objective="10x", um_per_px=0.65)
        self.assertTrue(ok_10, f"46um swimmer on 10x must be rare: {reason_10}")
        self.assertIn("macro_swimmer_10x", reason_10)

        routine_10x = _make_track(4, diam_um=28.0, um_per_px=0.65, speed_um_s=35.0, net_disp_um=45.0, taxon_label="Fast Ciliate")
        self.assertFalse(is_rare_specimen(routine_10x, objective="10x", um_per_px=0.65)[0])

    def test_common_flagellates_static_debris_and_artifacts_rejected(self) -> None:
        # Common 9 um flagellate on 40x & 10x MUST be False!
        flag_40 = _make_track(10, diam_um=9.0, um_per_px=0.16, speed_um_s=45.0, net_disp_um=60.0, taxon_label="Agile Flagellate")
        self.assertFalse(is_rare_specimen(flag_40, objective="40x", um_per_px=0.16)[0])
        self.assertFalse(is_rare_specimen(flag_40, objective="10x", um_per_px=0.16)[0])

        # Tiny noisy 9 um flagellate with slight bbox area jitter must NOT falsely trigger pulsation rarity!
        noisy_flag = _make_track(
            11,
            diam_um=9.0,
            um_per_px=0.16,
            speed_um_s=40.0,
            net_disp_um=50.0,
            taxon_label="Agile Flagellate",
            area_hist=[2000.0, 2700.0],
        )
        self.assertFalse(is_rare_specimen(noisy_flag, objective="40x", um_per_px=0.16)[0])

        # Static debris marked is_static_bg=True MUST be False even if huge & labeled!
        debris_bg = _make_track(
            12,
            diam_um=60.0,
            um_per_px=0.65,
            speed_um_s=15.0,
            net_disp_um=20.0,
            taxon_label="Rotifer",
            is_static_bg=True,
        )
        ok_bg, why_bg = is_rare_specimen(debris_bg, objective="10x", um_per_px=0.65)
        self.assertFalse(ok_bg)
        self.assertEqual(why_bg, "static_bg")

        # Huge motionless debris (not yet marked is_static_bg, near-zero speed & displacement) MUST be False!
        debris_still = {
            "equiv_diam_um": 58.0,
            "speed_um_s": 0.8,
            "net_disp_um": 1.2,
            "total_travel_um": 2.0,
            "area_pulsation_ratio": 0.04,
            "extent_pulsation_ratio": 0.03,
            "is_static_bg": False,
            "taxon_label": "Unclassified",
        }
        self.assertFalse(is_rare_specimen(debris_still, objective="10x")[0])
        self.assertFalse(is_rare_specimen(debris_still, objective="40x")[0])

        # Audit-flagged stage-pan artifact MUST be False even if starred or tagged predation!
        artifact = {
            "taxon_label": "Predatory Rotifer",
            "behavior_tags": ["audit_flagged_stage_pan", "predation"],
            "starred": True,
            "uniqueness_score": 95.0,
        }
        ok_art, why_art = is_rare_specimen(artifact)
        self.assertFalse(ok_art)
        self.assertEqual(why_art, "artifact_flagged")

    def test_catalog_uniqueness_and_starred_flags(self) -> None:
        self.assertTrue(is_rare_specimen({"taxon_label": "Unclassified", "uniqueness_score": 68.5})[0])
        self.assertFalse(is_rare_specimen({"taxon_label": "Unclassified", "uniqueness_score": 48.0})[0])
        self.assertTrue(is_rare_specimen({"taxon_label": "Agile Flagellate", "starred": True})[0])


class TestRareCreatureFollowAndBudget(unittest.TestCase):
    def test_recorder_and_autonomy_extended_budget_and_tagging(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(data_dir=Path(td))
            rec = EncounterRecorder(cat)
            ctrl = AutonomyController(_StubCamera(), _StubStage("40x"), _StubRelay(), catalog=cat)

            # Budget comparison: rare gets 28.0 s max duration and +1.8 s extra idle & lost-track grace!
            std_b = ctrl.get_recording_budget(is_rare=False)
            rare_b = ctrl.get_recording_budget(is_rare=True)
            self.assertEqual(std_b["max_duration_s"], STANDARD_MAX_RECORD_DURATION_S)
            self.assertGreaterEqual(rare_b["max_duration_s"], RARE_MAX_RECORD_DURATION_S)
            self.assertAlmostEqual(rare_b["idle_grace_s"], std_b["idle_grace_s"] + RARE_EXTRA_IDLE_GRACE_S, places=2)
            self.assertAlmostEqual(
                rare_b["lost_track_grace_s"],
                std_b["lost_track_grace_s"] + RARE_EXTRA_IDLE_GRACE_S,
                places=2,
            )
            self.assertGreater(rare_b["max_lock_misses_rec"], std_b["max_lock_misses_rec"])
            self.assertGreater(rare_b["border_limit_f"], std_b["border_limit_f"])

            # EncounterRecorder.start honors is_rare defaults and tags rare_specimen / rare_follow / rare_long_follow
            frame = np.full((240, 320, 3), 24, dtype=np.uint8)
            cv2.circle(frame, (160, 120), 18, (235, 235, 210), -1)
            rec.start(frame_shape=(240, 320), fps=20.0, objective="40x", track_id=42, is_rare=True, rare_reason="keyword:rotifer")
            self.assertTrue(rec.is_rare_recording)
            self.assertEqual(rec.max_duration_s, RARE_MAX_RECORD_DURATION_S)
            self.assertAlmostEqual(rec.idle_grace_s, STANDARD_IDLE_GRACE_S + RARE_EXTRA_IDLE_GRACE_S, places=2)
            rec.mark_rare_followed()
            # Simulate a 9.5s followed clip by backdating _started_mono
            rec._started_mono -= 9.5
            for k in range(20):
                fr = frame.copy()
                # Subtle stretching pulsation on an anchored rotifer
                cv2.ellipse(fr, (160, 120), (14 + (k % 5) * 4, 10), 0, 0, 360, (240, 240, 220), -1)
                rec.write_frame(
                    fr,
                    {
                        "track_id": 42,
                        "bbox": [140, 100, 36 + (k % 5) * 8, 28],
                        "focus_score": 2600.0,
                        "speed_um_s": 14.0,
                        "net_disp_um": 26.0,
                        "total_travel_um": 38.0,
                        "equiv_diam_um": 28.0,
                        "area_pulsation_ratio": 0.40,
                        "extent_pulsation_ratio": 0.35,
                        "misses": 0,
                        "suppressed": False,
                        "border_clipped": False,
                        "is_static_bg": False,
                    },
                    {"X": -50.0 + k * 0.05, "Y": -200.0, "Z": -3300.0},
                )
            saved = rec.stop(discard_if_poor=True, min_duration_s=2.0, min_peak_focus=900.0, auto_stabilize=False)
            self.assertIsNotNone(saved)
            self.assertFalse(saved.get("discarded", False), f"Rare followed rotifer must save cleanly: {saved}")
            tags = saved.get("behavior_tags") or []
            self.assertIn("rare_specimen", tags)
            self.assertIn("rare_follow", tags)
            self.assertIn("rare_long_follow", tags)

            # Mid-recording promotion: starts non-rare, then a rare signal promotes max_duration_s & idle_grace_s!
            rec.start(frame_shape=(240, 320), fps=20.0, objective="40x", track_id=43, is_rare=False)
            self.assertFalse(rec.is_rare_recording)
            self.assertEqual(rec.max_duration_s, STANDARD_MAX_RECORD_DURATION_S)
            rec.write_frame(
                frame,
                {
                    "track_id": 43,
                    "bbox": [120, 90, 60, 40],
                    "focus_score": 2400.0,
                    "speed_um_s": 18.0,
                    "net_disp_um": 24.0,
                    "equiv_diam_um": 26.0,
                    "taxon_label": "Gonium pectorale",
                    "misses": 0,
                    "suppressed": False,
                    "border_clipped": False,
                    "is_static_bg": False,
                },
                {"X": -50.0, "Y": -200.0, "Z": -3300.0},
            )
            self.assertTrue(rec.is_rare_recording)
            self.assertEqual(rec.max_duration_s, RARE_MAX_RECORD_DURATION_S)
            self.assertAlmostEqual(rec.idle_grace_s, STANDARD_IDLE_GRACE_S + RARE_EXTRA_IDLE_GRACE_S, places=2)
            rec.stop(discard_if_poor=True, min_duration_s=99.0, auto_stabilize=False)

    def test_autonomy_priority_lock_preemption_and_smooth_xy_follow(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(data_dir=Path(td))
            ctrl = AutonomyController(_StubCamera(), _StubStage("40x"), _StubRelay(), catalog=cat)

            common_flag = _make_track(
                101,
                cx=960.0,
                cy=540.0,
                diam_um=9.0,
                um_per_px=0.16,
                speed_um_s=85.0,
                net_disp_um=90.0,
                focus_score=3200.0,
                taxon_label="Agile Flagellate",
                taxon_group="flagellate",
                interest_score=140.0,
            )
            rare_rotifer = _make_track(
                202,
                cx=1520.0,  # 29% right of center (> 24%)
                cy=540.0,
                diam_um=32.0,
                um_per_px=0.16,
                speed_um_s=14.0,
                net_disp_um=22.0,
                focus_score=2400.0,
                taxon_label="Bdelloid Rotifer",
                taxon_group="rotifer",
                interest_score=85.0,
            )
            rare_colony = _make_track(
                203,
                cx=960.0,
                cy=860.0,  # 29.6% below center (> 24%)
                diam_um=28.0,
                um_per_px=0.16,
                speed_um_s=16.0,
                net_disp_um=24.0,
                focus_score=2300.0,
                taxon_label="Gonium pectorale",
                taxon_group="colonial",
                interest_score=80.0,
            )

            # 1. Rare rotifer & colonial alga decisively outscore fast 9 um flagellate across presets!
            for preset in ("balanced", "group_action", "species_hunter", "macro_hunter", "cinema_follow"):
                ctrl.set_mission(preset=preset)
                s_common = ctrl.score_lock_candidate(
                    common_flag, [common_flag, rare_rotifer], um_per_px=0.16, objective="40x", sharp_track_min=520.0, group_frame_um=120.0
                )
                s_rot = ctrl.score_lock_candidate(
                    rare_rotifer, [common_flag, rare_rotifer], um_per_px=0.16, objective="40x", sharp_track_min=520.0, group_frame_um=120.0
                )
                s_col = ctrl.score_lock_candidate(
                    rare_colony, [common_flag, rare_colony], um_per_px=0.16, objective="40x", sharp_track_min=520.0, group_frame_um=120.0
                )
                self.assertGreater(s_rot, s_common + 100.0, f"Rotifer must beat 9um flagellate in {preset}: {s_rot} vs {s_common}")
                self.assertGreater(s_col, s_common + 100.0, f"Colony must beat 9um flagellate in {preset}: {s_col} vs {s_common}")

            # 2. Preemption immediately switches off common 9 um flagellate when a rare rotifer enters view!
            pre = ctrl.pick_rare_preemption_candidate(
                common_flag,
                [common_flag, rare_rotifer],
                objective="40x",
                um_per_px=0.16,
                sharp_track_min=520.0,
                group_frame_um=120.0,
            )
            self.assertIsNotNone(pre)
            assert pre is not None
            self.assertEqual(pre[0].track_id, 202)

            # Already locked onto a rare creature -> do NOT randomly preempt!
            self.assertIsNone(
                ctrl.pick_rare_preemption_candidate(
                    rare_rotifer,
                    [rare_rotifer, rare_colony],
                    objective="40x",
                    um_per_px=0.16,
                    sharp_track_min=520.0,
                    group_frame_um=120.0,
                )
            )
            # Explicitly user-pinned common track -> respect user pin!
            ctrl._user_locked_id = common_flag.track_id
            self.assertIsNone(
                ctrl.pick_rare_preemption_candidate(
                    common_flag,
                    [common_flag, rare_rotifer],
                    objective="40x",
                    um_per_px=0.16,
                    sharp_track_min=520.0,
                    group_frame_um=120.0,
                )
            )
            ctrl._user_locked_id = None

            # 3. Smooth XY follow for rare creatures past >24% from center!
            # Inside center (<= 24%): no pan needed yet
            centered_rot = _make_track(204, cx=1100.0, cy=540.0, diam_um=32.0, um_per_px=0.16, taxon_label="Bdelloid Rotifer")
            self.assertFalse(
                ctrl.should_smooth_xy_follow_rare(centered_rot, (1920, 1080), mode="autonomous", camp_xy=True, objective="40x", um_per_px=0.16)[0]
            )
            # >24% from center in autonomous mode (even with camp_xy=True): MUST allow smooth XY follow!
            self.assertTrue(
                ctrl.should_smooth_xy_follow_rare(rare_rotifer, (1920, 1080), mode="autonomous", camp_xy=True, objective="40x", um_per_px=0.16)[0]
            )
            # >24% from center in track_live with camp_xy=False (cinema_follow / balanced): MUST allow smooth XY follow!
            self.assertTrue(
                ctrl.should_smooth_xy_follow_rare(rare_rotifer, (1920, 1080), mode="track_live", camp_xy=False, objective="40x", um_per_px=0.16)[0]
            )
            # Explicit camp_xy=True in track_live without rare_follow_override: RESPECT tripod lock!
            self.assertFalse(
                ctrl.should_smooth_xy_follow_rare(rare_rotifer, (1920, 1080), mode="track_live", camp_xy=True, objective="40x", um_per_px=0.16)[0]
            )
            # Explicit camp_xy=True in track_live WITH rare_follow_override=True: allow smooth rare follow!
            ctrl.set_mission(rare_follow_override=True)
            self.assertTrue(
                ctrl.should_smooth_xy_follow_rare(rare_rotifer, (1920, 1080), mode="track_live", camp_xy=True, objective="40x", um_per_px=0.16)[0]
            )
            # Never moves stage in manual observe mode, and never triggers for common 9 um flagellate!
            self.assertFalse(
                ctrl.should_smooth_xy_follow_rare(rare_rotifer, (1920, 1080), mode="observe", camp_xy=False, objective="40x", um_per_px=0.16)[0]
            )
            outer_flag = _make_track(105, cx=1600.0, cy=540.0, diam_um=9.0, um_per_px=0.16, taxon_label="Agile Flagellate")
            self.assertFalse(
                ctrl.should_smooth_xy_follow_rare(outer_flag, (1920, 1080), mode="autonomous", camp_xy=False, objective="40x", um_per_px=0.16)[0]
            )


class TestStoryDirectorRareFollowDuration(unittest.TestCase):
    def test_story_director_allocates_extended_duration_for_rare_specimens(self) -> None:
        self.assertGreaterEqual(STORY_TARGET_SPECS["rare_specimen"]["target_duration_s"], 14.0)
        self.assertEqual(STORY_TARGET_SPECS["rare_specimen"]["max_duration_s"], 28.0)

        rot_track = {
            "track_id": 77,
            "cx": 960.0,
            "cy": 540.0,
            "bbox": [900, 500, 120, 60],
            "equiv_diam_um": 36.0,
            "speed_um_s": 16.0,
            "net_disp_um": 24.0,
            "total_travel_um": 38.0,
            "focus_score": 2400.0,
            "hits": 10,
            "misses": 0,
            "confidence": 0.9,
            "taxon_label": "Bdelloid Rotifer",
            "taxon_group": "rotifer",
            "is_static_bg": False,
        }
        macro_40x = {
            "track_id": 78,
            "cx": 960.0,
            "cy": 540.0,
            "bbox": [900, 500, 150, 140],
            "equiv_diam_um": 25.0,
            "speed_um_s": 18.0,
            "net_disp_um": 28.0,
            "total_travel_um": 40.0,
            "focus_score": 2100.0,
            "hits": 10,
            "misses": 0,
            "confidence": 0.85,
            "taxon_label": "Oval Ciliate",
            "taxon_group": "oval_ciliate",
            "is_static_bg": False,
        }
        common_40x = {
            "track_id": 79,
            "cx": 960.0,
            "cy": 540.0,
            "bbox": [940, 520, 48, 48],
            "equiv_diam_um": 9.0,
            "speed_um_s": 42.0,
            "net_disp_um": 55.0,
            "total_travel_um": 70.0,
            "focus_score": 2500.0,
            "hits": 10,
            "misses": 0,
            "confidence": 0.85,
            "taxon_label": "Agile Flagellate",
            "taxon_group": "flagellate",
            "is_static_bg": False,
        }

        b_rot = plan_follow_budget_for_track(rot_track, objective="10x")
        self.assertTrue(b_rot["is_rare"])
        self.assertGreaterEqual(b_rot["target_duration_s"], 14.0)
        self.assertEqual(b_rot["max_duration_s"], 28.0)

        b_macro40 = plan_follow_budget_for_track(macro_40x, objective="40x")
        self.assertTrue(b_macro40["is_rare"])
        self.assertGreaterEqual(b_macro40["target_duration_s"], 14.0)
        self.assertEqual(b_macro40["max_duration_s"], 28.0)

        b_common = plan_follow_budget_for_track(common_40x, objective="40x")
        self.assertFalse(b_common["is_rare"])
        self.assertLess(b_common["max_duration_s"], b_rot["max_duration_s"])

        # select_odd_follow_subject picks 25 um macro-swimmer on 40x & annotates extended budget
        pick_40 = StepAndCampChapterFollower.select_odd_follow_subject([common_40x, macro_40x], objective="40x")
        self.assertIsNotNone(pick_40)
        assert pick_40 is not None
        self.assertEqual(pick_40["track_id"], 78)
        self.assertTrue(pick_40["is_rare_specimen"])
        self.assertGreaterEqual(pick_40["target_duration_s"], 14.0)
        self.assertEqual(pick_40["max_duration_s"], 28.0)

        # select_hero_subject prioritizes rare rotifer over common swimmer and attaches target/max duration
        hero = StepAndCampChapterFollower.select_hero_subject([common_40x, rot_track], objective="40x")
        self.assertIsNotNone(hero)
        assert hero is not None
        self.assertEqual(hero["track_id"], 77)
        self.assertTrue(hero["is_rare_specimen"])
        self.assertGreaterEqual(hero["target_duration_s"], 14.0)
        self.assertEqual(hero["max_duration_s"], 28.0)

    def test_smooth_creature_follow_defaults_to_28s_for_rare_specimen(self) -> None:
        from tests.test_story_director import FakeClock, FakeDiskUsage, MockAutoScopeClient

        with tempfile.TemporaryDirectory() as td:
            clock = FakeClock(start=1000.0)
            client = MockAutoScopeClient(temp_dir=Path(td))
            client.active_objective = "40x"
            gonium = {
                "track_id": 88,
                "cx": 960.0,
                "cy": 540.0,
                "bbox": [900, 480, 120, 120],
                "equiv_diam_um": 32.0,
                "speed_um_s": 18.0,
                "net_disp_um": 24.0,
                "total_travel_um": 36.0,
                "focus_score": 2500.0,
                "hits": 9,
                "misses": 0,
                "taxon_label": "Gonium pectorale",
                "taxon_group": "colonial",
                "is_static_bg": False,
            }
            client.tracks = [gonium]
            wd = HardwareSafetyWatchdog(
                client=client,
                disk_path=Path(td),
                disk_usage_fn=FakeDiskUsage(free_gb=80.0),
                sleep_fn=clock.sleep,
                monotonic_fn=clock.monotonic,
            )
            director = UnsupervisedObservatoryDirector(
                client=client,
                config=ShiftConfig(data_dir=Path(td)),
                watchdog=wd,
                sleep_fn=clock.sleep,
                monotonic_fn=clock.monotonic,
            )
            t_start = clock.monotonic()
            res = director._run_smooth_creature_follow(gonium)
            elapsed = clock.monotonic() - t_start

            self.assertTrue(res["ok"])
            self.assertTrue(res["is_rare"])
            self.assertGreaterEqual(res["target_duration_s"], 14.0)
            self.assertEqual(res["max_duration_s"], 28.0)
            self.assertGreaterEqual(elapsed, 28.0)
            mission_calls = [kw for n, kw in client.calls if n == "set_vision_mission"]
            self.assertTrue(
                any(
                    m.get("preset") == "cinema_follow"
                    and m.get("camp_xy") is False
                    and float(m.get("max_chase_s") or 0.0) >= 38.0
                    for m in mission_calls
                ),
                f"Expected cinema_follow camp_xy=False with extended max_chase_s, got {mission_calls}",
            )


class TestShortClipDemotionAndRareExemption(unittest.TestCase):
    def test_direct_short_clip_penalty_and_rare_exemption(self) -> None:
        common_short = {
            "taxon_label": "Agile Flagellate",
            "duration_s": 4.0,
            "raw_craft_score": 85.0,
            "quality_score": 78.0,
            "uniqueness_score": 35.0,
            "equiv_diam_um": 9.0,
            "avg_speed_um_s": 40.0,
            "objective": "40x",
            "behavior_tags": ["1080p", "cinema_tripod_fixed"],
        }
        common_long = dict(common_short, duration_s=9.5)
        rare_short_gonium = dict(
            common_short,
            taxon_label="Gonium pectorale (16-Cell Colonial Green Alga)",
            duration_s=4.6,
            equiv_diam_um=34.0,
            uniqueness_score=78.0,
        )
        rare_short_rotifer = dict(
            common_short,
            taxon_label="Telescoping Rotifer",
            duration_s=2.4,
            equiv_diam_um=45.0,
            uniqueness_score=82.0,
        )
        rare_long_rotifer = dict(rare_short_rotifer, duration_s=11.0)
        macro_rev = dict(
            common_short,
            taxon_label="Filament Panorama",
            duration_s=3.5,
            behavior_tags=["macro_reveal", "1080p"],
        )
        artifact = dict(
            rare_long_rotifer,
            behavior_tags=["audit_flagged_stage_pan", "predation"],
        )

        q_c_short = compute_quality_score(common_short)
        q_c_long = compute_quality_score(common_long)
        q_gonium = compute_quality_score(rare_short_gonium)
        q_rot_short = compute_quality_score(rare_short_rotifer)
        q_rot_long = compute_quality_score(rare_long_rotifer)
        q_macro = compute_quality_score(macro_rev)
        q_art = compute_quality_score(artifact)

        # Common 4.0s clip receives a meaningful penalty vs 9.5s common clip!
        self.assertLess(q_c_short, common_short["quality_score"] - 5.0)
        self.assertGreater(q_c_long, q_c_short + 12.0)

        # Rare 4.6s Gonium, 2.4s rotifer, and 3.5s macro_reveal are EXEMPT from short-clip penalty!
        self.assertEqual(q_gonium, 78.0)
        self.assertEqual(q_rot_short, 78.0)
        self.assertEqual(q_macro, 78.0)
        self.assertGreater(q_gonium, q_c_short + 8.0)

        # Longer >=8s rare clip is rewarded EVEN HIGHER than an equal-craft short rare clip!
        self.assertGreater(q_rot_long, q_rot_short + 2.0)

        # Audit-flagged artifact ALWAYS stays capped <= 15.0!
        self.assertLessEqual(q_art, 15.0)

    def test_catalog_recalibrate_demotes_short_common_and_exempts_rare(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(data_dir=Path(td))
            base_sig = json.dumps(
                {
                    "hue_green": 0.2,
                    "hue_gold": 0.1,
                    "hue_red": 0.01,
                    "sat_p80": 0.35,
                    "luma_p85": 0.65,
                    "aspect": 1.4,
                    "fg_frac": 0.12,
                    "edge": 0.55,
                }
            )
            # Populate realistic background cohort of routine clips (short + watchable)
            for i in range(10):
                eid = f"enc_bg_{i:02d}"
                cat.create_encounter(eid, f"2026-12-18T02:{i:02d}:00", "40x", i, "", "", "", "")
                cat.finish_encounter(
                    enc_id=eid,
                    ended_at=f"2026-12-18T02:{i:02d}:08",
                    duration_s=4.5 if (i % 2 == 0) else 9.0,
                    frame_count=120,
                    peak_focus=20000.0,
                    avg_speed_um_s=38.0,
                    equiv_diam_um=9.5,
                    quality_score=85.0,
                    behavior_tags=["1080p", "cinema_tripod_fixed"],
                )
                cat.annotate_encounter(eid, taxon_label="Agile Flagellate")

            # Add the 4 head-to-head test encounters with identical raw craft (87.0)
            specs = [
                ("enc_common_4s", "Agile Flagellate", 4.0, 9.0, ["1080p", "cinema_tripod_fixed"]),
                ("enc_common_95s", "Agile Flagellate", 9.5, 9.0, ["1080p", "cinema_tripod_fixed"]),
                ("enc_gonium_46s", "Gonium pectorale", 4.6, 34.0, ["1080p", "cinema_tripod_fixed", "colonial_algae"]),
                ("enc_rotifer_24s", "Telescoping Rotifer", 2.4, 42.0, ["1080p", "cinema_tripod_fixed", "rotifer_present"]),
                ("enc_rotifer_11s", "Predatory Rotifer", 11.0, 48.0, ["1080p", "cinema_tripod_fixed", "predation"]),
                ("enc_artifact", "Predatory Rotifer", 12.0, 48.0, ["audit_flagged_stage_pan", "predation"]),
            ]
            for idx, (eid, taxon, dur, diam, tags) in enumerate(specs, start=20):
                cat.create_encounter(eid, f"2026-12-18T03:{idx:02d}:00", "40x", idx, "", "", "", "")
                cat.finish_encounter(
                    enc_id=eid,
                    ended_at=f"2026-12-18T03:{idx:02d}:12",
                    duration_s=dur,
                    frame_count=int(dur * 20),
                    peak_focus=22000.0,
                    avg_speed_um_s=30.0,
                    equiv_diam_um=diam,
                    quality_score=87.0,
                    behavior_tags=tags,
                )
                cat.annotate_encounter(eid, taxon_label=taxon, behavior_tags=tags)

            cat.recalibrate_quality_scores(extract_missing_sigs=False)

            e_c4 = cat.get_encounter("enc_common_4s")
            e_c95 = cat.get_encounter("enc_common_95s")
            e_gon = cat.get_encounter("enc_gonium_46s")
            e_rot24 = cat.get_encounter("enc_rotifer_24s")
            e_rot11 = cat.get_encounter("enc_rotifer_11s")
            e_art = cat.get_encounter("enc_artifact")

            assert e_c4 and e_c95 and e_gon and e_rot24 and e_rot11 and e_art
            # 4.0s common flagellate is cleanly demoted well below 9.5s common clip!
            self.assertGreater(
                e_c95["quality_score"],
                e_c4["quality_score"] + 10.0,
                f"Expected 9.5s common ({e_c95['quality_score']}) >> 4.0s common ({e_c4['quality_score']})",
            )
            # Rare 4.6s Gonium & 2.4s telescoping rotifer are exempt & outrank 4.0s common decisively!
            self.assertGreater(e_gon["quality_score"], e_c4["quality_score"] + 15.0)
            self.assertGreater(e_rot24["quality_score"], e_c4["quality_score"] + 15.0)
            # Longer 11s rare rotifer ranks even higher than short rare rotifer!
            self.assertGreater(e_rot11["quality_score"], e_rot24["quality_score"])
            # Artifact stays strictly capped <= 15.0!
            self.assertLessEqual(e_art["quality_score"], 15.0)

            # Retroactive star or rare annotation restores full unpenalized score cleanly (raw_craft_score intact!)
            q_before_star = e_c4["quality_score"]
            starred = cat.star_encounter("enc_common_4s", True)
            assert starred is not None
            self.assertGreater(starred["quality_score"], q_before_star + 4.0)

    def test_10x_static_floc_flicker_and_false_giant_flyby_rejected(self) -> None:
        from app.vision.classifier import classify_track_morphology
        from app.vision.recorder import is_sharp_giant_flyby

        # 1. Static fibrous detritus (#3035 pattern): area_pulsation=0.98 from threshold flicker,
        #    extent_pulsation=0.07 (zero telescoping), net_disp=3.6 over 110.8 um travel.
        floc_flicker = {
            "equiv_diam_um": 22.7,
            "major_um": 69.8,
            "focus_score": 1479.0,
            "speed_um_s": 6.5,
            "net_disp_um": 3.6,
            "total_travel_um": 110.8,
            "area_pulsation_ratio": 0.977,
            "extent_pulsation_ratio": 0.071,
            "is_static_bg": False,
        }
        is_r, why = is_rare_specimen(floc_flicker, objective="10x", um_per_px=0.435)
        self.assertFalse(is_r, f"Area-only static floc flicker must NOT trigger rare: {why}")
        g_floc = classify_track_morphology(22.7, 76, 161, 6.5, 3.6, 110.8, 0.435)
        self.assertEqual(g_floc.label, "Micro-Organism")

        # 2. Giant jittering floc (#2860 pattern): high travel (1023 um) from edge flicker, low straightness (0.045)
        jitter_giant = {
            "equiv_diam_um": 36.0,
            "major_um": 120.5,
            "focus_score": 2554.0,
            "speed_um_s": 43.9,
            "net_disp_um": 46.1,
            "total_travel_um": 1023.7,
            "area_pulsation_ratio": 0.027,
            "extent_pulsation_ratio": 0.176,
            "is_static_bg": False,
        }
        self.assertFalse(is_sharp_giant_flyby(jitter_giant, objective="10x"))
        g_jit = classify_track_morphology(36.0, 235, 278, 43.9, 46.1, 1023.7, 0.435)
        self.assertEqual(g_jit.label, "Micro-Organism")

        # 3. Routine 30 um ovoid ciliate moving 12 um/s is NOT a 10x giant flyby,
        #    while a genuine sharp 46 um giant crossing (26 um/s, 30 um disp) IS!
        routine_ciliate = {
            "equiv_diam_um": 30.0,
            "major_um": 48.0,
            "focus_score": 3200.0,
            "speed_um_s": 16.0,
            "net_disp_um": 20.0,
            "total_travel_um": 24.0,
            "is_static_bg": False,
        }
        self.assertFalse(is_sharp_giant_flyby(routine_ciliate, objective="10x"))

        true_giant = {
            "equiv_diam_um": 46.0,
            "major_um": 82.0,
            "focus_score": 3400.0,
            "speed_um_s": 26.0,
            "net_disp_um": 30.0,
            "total_travel_um": 36.0,
            "is_static_bg": False,
        }
        self.assertTrue(is_sharp_giant_flyby(true_giant, objective="10x"))

    def test_10x_quick_focus_escapes_upper_bokeh_shoulder_to_find_sharp_bio_plane(self) -> None:
        import math
        import tempfile
        import threading
        from pathlib import Path
        from app.vision.autonomy import AutonomyController
        from app.vision.recorder import EncounterCatalog

        class _Stage10x:
            def __init__(self, z_pos: float):
                self._lock = threading.RLock()
                self._connected = True
                self._z_pwm_cap = 420
                self.stop_generation = 0
                self.z_crash_ceiling_deg = None
                self.z = float(z_pos)
            def get_status(self):
                return {
                    "connected": True,
                    "axes": [{"name": "Z", "online": True, "position_deg": self.z, "min_deg": -1217.0, "max_deg": -1072.0}],
                    "calibration": {
                        "active_objective": "10x",
                        "z_up_sign": 1,
                        "objectives": {"10x": {"z_floor_deg": -1217.0, "z_ceiling_deg": -1072.0, "focus_band_deg": [-1217.0, -1072.0]}},
                    },
                }
            def get_calibration(self): return self.get_status()["calibration"]
            def read_axis_live(self, ax: str): return self.z, False, False
            def move_axis_and_wait(self, ax: str, tgt: float, **kw):
                self.z = float(tgt)
                return self.z
            def record_focus_sample(self, *a, **kw): pass

        class _Cam10x:
            def set_overlay_renderer(self, fn): pass
            def get_status(self): return {"streaming": True}

        # Synthetic 10x focus curve: mild upper-glass bokeh shoulder around -1108 (sharp=3400)
        # while the real biological specimen plane sits at -1164 (sharp=6800)!
        def _curve(z: float) -> float:
            shoulder = 3400.0 * math.exp(-((z - (-1108.0)) / 14.0) ** 2)
            bio = 6800.0 * math.exp(-((z - (-1164.0)) / 5.0) ** 2)
            return 25.0 + shoulder + bio

        with tempfile.TemporaryDirectory() as td:
            st = _Stage10x(z_pos=-1122.0)
            ac = AutonomyController(_Cam10x(), st, relay=None, catalog=EncounterCatalog(Path(td)))
            ac._z_backlash_deg = 0.0
            ac._measure_settled_sharpness = lambda tz, _r, vel=24, last_seq=0: (
                setattr(st, "z", float(tz)) or float(tz),
                _curve(float(tz)),
                last_seq + 1,
            )
            ac._ramp_to_peak_z = lambda sz, ss, direction, max_t, lo, hi, roi, **kw: (
                (-1108.0, 3400.0, kw.get("last_seq", 0) + 1) if direction > 0 else (-1164.0, 6800.0, kw.get("last_seq", 0) + 1)
            )
            ac._fine_polish_z = lambda ze, _o, blo, bhi: (float(ze), _curve(float(ze)))
            def _glide(z_from, z_to, blo, bhi, obj_name, vel, **kw):
                zs = [float(z_from) + (float(z_to) - float(z_from)) * (k / 40.0) for k in range(41)]
                st.z = float(z_to)
                return [(zk, _curve(zk)) for zk in zs], False
            ac._watched_z_glide = _glide
            ac._select_best_bio_peak = lambda peaks, obj, lo, hi, **kw: (
                float(peaks[0]["z_deg"]),
                float(peaks[0]["sharpness"]),
                peaks,
            )

            res = ac.quick_focus(span_deg=120.0, full_range=False)
            self.assertTrue(res["found"])
            self.assertAlmostEqual(float(res["z_deg"]), -1164.0, delta=3.5, msg=f"Locked onto bokeh shoulder instead of bio plane: {res}")
            self.assertGreater(float(res["sharpness"]), 6000.0)

    def test_10x_local_bubble_ignores_backlash_down_sawtooth_and_no_recamp_same_xy(self) -> None:
        import math
        import tempfile
        import threading
        import time
        from pathlib import Path
        from app.vision.autonomy import AutonomyController
        from app.vision.recorder import EncounterCatalog

        class _StageLocal:
            def __init__(self, z_pos: float):
                self._lock = threading.RLock()
                self._connected = True
                self._z_pwm_cap = 420
                self.stop_generation = 0
                self.z_crash_ceiling_deg = None
                self.z = float(z_pos)

            def get_status(self):
                return {
                    "connected": True,
                    "axes": [
                        {"name": "X", "online": True, "position_deg": -40.0, "min_deg": -80.0, "max_deg": 0.0},
                        {"name": "Y", "online": True, "position_deg": -240.0, "min_deg": -300.0, "max_deg": -180.0},
                        {"name": "Z", "online": True, "position_deg": self.z, "min_deg": -1217.0, "max_deg": -1072.0},
                    ],
                    "calibration": {
                        "active_objective": "10x",
                        "z_up_sign": 1,
                        "objectives": {"10x": {"z_floor_deg": -1217.0, "z_ceiling_deg": -1072.0, "focus_band_deg": [-1217.0, -1072.0]}},
                    },
                }

            def get_calibration(self):
                return self.get_status()["calibration"]

            def get_positions_snapshot(self):
                return {"X": -40.0, "Y": -240.0, "Z": self.z}

            def read_axis_live(self, ax: str):
                return self.z, False, False

            def move_axis_and_wait(self, ax: str, tgt: float, **kw):
                self.z = float(tgt)
                return self.z

            def record_focus_sample(self, *a, **kw):
                pass

        class _CamLocal:
            def set_overlay_renderer(self, fn):
                pass

            def get_status(self):
                return {"streaming": True}

        class _RelayIdle:
            def get_status(self):
                return {"connected": False, "running": False}

        with tempfile.TemporaryDirectory() as td:
            st = _StageLocal(z_pos=-1120.0)
            ac = AutonomyController(_CamLocal(), st, relay=_RelayIdle(), catalog=EncounterCatalog(Path(td)))
            ac._z_backlash_deg = 5.0
            ac._measure_settled_sharpness = lambda tz, _r, vel=24, last_seq=0: (
                setattr(st, "z", float(tz)) or float(tz),
                20.0,
                last_seq + 1,
            )

            # Downward pass suffers 5-deg gear lag & noisy spikes; upward pass is clean monotonic peak at -1138!
            def _glide_dir(z_from, z_to, blo, bhi, obj_name, vel, **kw):
                zs = [float(z_from) + (float(z_to) - float(z_from)) * (k / 24.0) for k in range(25)]
                st.z = float(z_to)
                if z_to < z_from:
                    return [(zk, 80.0 + (2200.0 if abs(zk - (-1126.0)) < 2.5 else 0.0)) for zk in zs], False
                return [(zk, 20.0 + 18000.0 * math.exp(-((zk - (-1138.0)) / 3.0) ** 2)) for zk in zs], False

            ac._watched_z_glide = _glide_dir
            ac._fine_polish_z = lambda ze, _o, blo, bhi: (float(ze), 18000.0 * math.exp(-((float(ze) - (-1138.0)) / 3.0) ** 2))
            ac._select_best_bio_peak = lambda peaks, obj, lo, hi, **kw: (
                float(peaks[0]["z_deg"]),
                float(peaks[0]["sharpness"]),
                peaks,
            )

            res = ac.quick_focus(span_deg=105.0, full_range=False)
            self.assertTrue(res["found"])
            self.assertAlmostEqual(float(res["z_deg"]), -1138.0, delta=3.0)
            self.assertGreater(float(res["sharpness"]), 14000.0)

            # Habitat Camp completion sets _camp_completed_here so same XY never re-camps in a loop
            ac._mode = "autonomous"
            ac._patrol_waypoints = [(-40.0, -240.0), (-28.5, -240.0)]
            ac._patrol_idx = 1
            ac._patrol_focus_pulled_here = True
            ac._patrol_planes_checked_here = 1
            ac._patrol_active_surface = "upper"
            ac._mission["camp_xy"] = True
            ac._aoi_info = {"score": 45.0, "is_rich": True, "active_n": 1}
            now = time.monotonic()
            ac._camp_started_mono = now - 65.0
            ac._camp_last_activity_mono = now - 1.0
            ac._camp_last_mover_mono = now - 1.0
            ac._last_patrol_step_mono = now - 2.0
            ac._patrol_surface_arrived_mono = now - 2.0

            act1 = ac._step_autonomous_patrol_locked(now, frame_sharpness=2000.0)
            self.assertIsNone(act1)
            self.assertTrue(ac._camp_completed_here)

            # Next tick at same XY advances waypoint instead of re-entering HABITAT-CAMP
            act2 = ac._step_autonomous_patrol_locked(now + 0.6, frame_sharpness=2000.0)
            self.assertIsNotNone(act2)
            self.assertFalse(ac._camp_completed_here)

    def test_10x_recorder_giant_flyby_floor_is_40um_and_no_bare_frame_sharpness_in_vision_loop(self) -> None:
        import inspect
        from app.vision import autonomy
        from app.vision.recorder import is_sharp_giant_flyby

        # 34 um merged flagellate must NOT qualify on 10x
        self.assertFalse(
            is_sharp_giant_flyby(
                {"equiv_diam_um": 34.0, "major_um": 46.0, "focus_score": 4000.0, "speed_um_s": 35.0, "net_disp_um": 32.0, "total_travel_um": 40.0},
                objective="10x",
            )
        )
        # Ensure camp_10x_rec_lock uses scene_sharp_now, not undefined frame_sharpness
        src = inspect.getsource(autonomy.AutonomyController._vision_loop)
        self.assertIn("camp_10x_rec_lock", src)
        self.assertNotIn("frame_sharpness >=", src)


if __name__ == "__main__":
    unittest.main()
