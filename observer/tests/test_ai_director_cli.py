"""Unit tests for the AI Microscope Director CLI & visual/safety gates."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

OBSERVER_DIR = Path(__file__).resolve().parent.parent
if str(OBSERVER_DIR) not in sys.path:
    sys.path.insert(0, str(OBSERVER_DIR))

from scripts import ai_director_cli as cli


def _write_synthetic_clip(path: Path, *, moving: bool = True, width: int = 800, height: int = 480, n_frames: int = 16) -> None:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (width, height))
    try:
        for i in range(n_frames):
            frm = np.full((height, width, 3), (8, 8, 8), dtype=np.uint8)
            cx = (180 + i * 26) if moving else 400
            cv2.circle(frm, (cx, height // 2), 20, (220, 235, 225), -1)
            vw.write(frm)
    finally:
        vw.release()


class TestAIDirectorCLI(unittest.TestCase):
    def test_lock_acquire_contention_stale_reclaim_and_release(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_p = Path(td) / "ai_director.lock"

            ok1, info1 = cli.acquire_lock(lock_p, ttl_min=20.0)
            self.assertTrue(ok1)
            self.assertTrue(info1.get("acquired"))

            # Immediate second acquire must fail contention
            ok2, info2 = cli.acquire_lock(lock_p, ttl_min=20.0)
            self.assertFalse(ok2)
            self.assertTrue(info2.get("locked"))

            # Backdate timestamp > 20 min -> stale lock auto-reclaimed
            stale = json.loads(lock_p.read_text(encoding="utf-8"))
            stale["ts"] = time.time() - 1500.0
            lock_p.write_text(json.dumps(stale), encoding="utf-8")
            ok3, info3 = cli.acquire_lock(lock_p, ttl_min=20.0)
            self.assertTrue(ok3)
            self.assertTrue(info3.get("acquired"))

            rel = cli.release_lock(lock_p)
            self.assertTrue(rel.get("released"))
            self.assertFalse(lock_p.exists())

    def test_build_clip_qa_sheet_and_mp4_review_moving_vs_static(self) -> None:
        cv2.setNumThreads(1)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            vid_mov = td_p / "moving.avi"
            vid_stat = td_p / "static.avi"
            _write_synthetic_clip(vid_mov, moving=True)
            _write_synthetic_clip(vid_stat, moving=False)

            qa_mov = cli.build_clip_qa_sheet(
                vid_mov,
                td_p / "moving_qa.jpg",
                {"id": "enc_mov", "duration_s": 0.8, "quality_score": 88.0, "uniqueness_score": 55.0, "taxon_label": "Ciliate"},
            )
            self.assertTrue(Path(qa_mov["qa_image_path"]).exists())
            self.assertEqual(qa_mov["qa_width"], 1920)
            self.assertEqual(qa_mov["qa_height"], 592)
            self.assertEqual(qa_mov["decoded_frames"], 16)
            self.assertGreater(qa_mov["mean_frame_diff"], 0.1)

            qa_stat = cli.build_clip_qa_sheet(vid_stat, td_p / "static_qa.jpg", {"id": "enc_stat"})
            self.assertLess(qa_stat["mean_frame_diff"], 0.05)

            mp4_info = cli.transcode_review_mp4(vid_mov, td_p / "moving_review.mp4")
            self.assertTrue(Path(mp4_info["review_mp4_path"]).exists())
            self.assertGreater(mp4_info["size_mb"], 0.0)
            self.assertLess(mp4_info["size_mb"], 2.5)

    def test_safe_deploy_refuses_active_scan_and_failed_tests(self) -> None:
        # 1) Refuses when mosaic scan is running (exit code 3)
        code_scan, info_scan = cli.run_safe_deploy(
            "noop",
            api_get=lambda path: {"running": True, "active_scan_id": "scan_123"},
        )
        self.assertEqual(code_scan, 3)
        self.assertEqual(info_scan.get("deferred"), "scan_running")

        # 2) Refuses when tests fail without committing or restarting server (exit code 1)
        with tempfile.TemporaryDirectory() as td:
            # Create minimal isolated fake repo with one dirty observer/app file
            fake_repo = Path(td)
            (fake_repo / "observer" / "app").mkdir(parents=True)
            import subprocess
            subprocess.run(["git", "init"], cwd=str(fake_repo), check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(fake_repo), check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=str(fake_repo), check=True)
            app_f = fake_repo / "observer" / "app" / "x.py"
            app_f.write_text("X = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=str(fake_repo), check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=str(fake_repo), check=True, stdout=subprocess.DEVNULL)
            app_f.write_text("X = 2\n", encoding="utf-8")

            restarts: list[bool] = []
            code_fail, info_fail = cli.run_safe_deploy(
                "should_not_commit",
                repo_dir=fake_repo,
                api_get=lambda path: {"running": False},
                test_runner=lambda: (False, {"ok": False, "returncode": 1}),
                restart_fn=lambda: restarts.append(True) or {},
            )
            self.assertEqual(code_fail, 1)
            self.assertEqual(info_fail.get("reason"), "test_suite_failed")
            self.assertEqual(restarts, [])


if __name__ == "__main__":
    unittest.main()
