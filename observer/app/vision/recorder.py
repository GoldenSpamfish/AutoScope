"""Encounter clip recorder (pre-roll MP4 + JSONL telemetry + sharpest vignettes) & SQLite catalog."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


class EncounterCatalog:
    """Thread-safe SQLite catalog storing microbe encounters, thumbnails, metrics, and agent tags."""

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self.encounters_dir = self.data_dir / "encounters"
        self.db_path = self.data_dir / "catalog.db"
        self._lock = threading.RLock()
        self.encounters_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS encounters (
                    id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    objective TEXT DEFAULT '10x',
                    track_id INTEGER,
                    duration_s REAL DEFAULT 0.0,
                    frame_count INTEGER DEFAULT 0,
                    peak_focus REAL DEFAULT 0.0,
                    avg_speed_um_s REAL DEFAULT 0.0,
                    equiv_diam_um REAL DEFAULT 0.0,
                    quality_score REAL DEFAULT 0.0,
                    taxon_label TEXT DEFAULT 'Unclassified',
                    taxon_confidence REAL DEFAULT 0.0,
                    behavior_tags TEXT DEFAULT '[]',
                    agent_notes TEXT DEFAULT '',
                    video_path TEXT,
                    best_frame_path TEXT,
                    best_crop_path TEXT,
                    telemetry_path TEXT
                )
                """
            )
            conn.commit()

    def create_encounter(
        self,
        enc_id: str,
        started_at: str,
        objective: str,
        track_id: int,
        video_path: str,
        best_frame_path: str,
        best_crop_path: str,
        telemetry_path: str,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO encounters
                (id, started_at, objective, track_id, video_path, best_frame_path, best_crop_path, telemetry_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (enc_id, started_at, objective, track_id, video_path, best_frame_path, best_crop_path, telemetry_path),
            )
            conn.commit()

    def finish_encounter(
        self,
        enc_id: str,
        ended_at: str,
        duration_s: float,
        frame_count: int,
        peak_focus: float,
        avg_speed_um_s: float,
        equiv_diam_um: float,
        quality_score: float,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE encounters
                SET ended_at = ?, duration_s = ?, frame_count = ?, peak_focus = ?,
                    avg_speed_um_s = ?, equiv_diam_um = ?, quality_score = ?
                WHERE id = ?
                """,
                (
                    ended_at,
                    round(duration_s, 2),
                    int(frame_count),
                    round(peak_focus, 1),
                    round(avg_speed_um_s, 1),
                    round(equiv_diam_um, 1),
                    round(quality_score, 3),
                    enc_id,
                ),
            )
            conn.commit()

    def annotate_encounter(
        self,
        enc_id: str,
        taxon_label: Optional[str] = None,
        taxon_confidence: Optional[float] = None,
        behavior_tags: Optional[list[str]] = None,
        agent_notes: Optional[str] = None,
    ) -> Optional[dict]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM encounters WHERE id = ?", (enc_id,)).fetchone()
            if row is None:
                return None
            new_taxon = taxon_label if taxon_label is not None else row["taxon_label"]
            new_conf = float(taxon_confidence) if taxon_confidence is not None else row["taxon_confidence"]
            new_tags = json.dumps(behavior_tags) if behavior_tags is not None else row["behavior_tags"]
            new_notes = agent_notes if agent_notes is not None else row["agent_notes"]
            conn.execute(
                """
                UPDATE encounters
                SET taxon_label = ?, taxon_confidence = ?, behavior_tags = ?, agent_notes = ?
                WHERE id = ?
                """,
                (new_taxon, new_conf, new_tags, new_notes, enc_id),
            )
            conn.commit()
            updated = conn.execute("SELECT * FROM encounters WHERE id = ?", (enc_id,)).fetchone()
            return self._row_to_dict(updated) if updated else None

    def list_encounters(self, limit: int = 30) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM encounters ORDER BY started_at DESC LIMIT ?",
                (max(1, min(200, int(limit))),),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_encounter(self, enc_id: str) -> Optional[dict]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM encounters WHERE id = ?", (enc_id,)).fetchone()
            return self._row_to_dict(row) if row else None

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        d = dict(row)
        try:
            d["behavior_tags"] = json.loads(d.get("behavior_tags") or "[]")
        except Exception:
            d["behavior_tags"] = []
        return d


class EncounterRecorder:
    """Records clean MP4 encounter clips with pre-roll, JSONL telemetry, and sharpest vignette crops."""

    def __init__(self, catalog: EncounterCatalog) -> None:
        self.catalog = catalog
        self._lock = threading.RLock()
        self._active_id: Optional[str] = None
        self._writer: Optional[cv2.VideoWriter] = None
        self._telemetry_fp = None
        self._started_mono: float = 0.0
        self._frame_count: int = 0
        self._peak_focus: float = 0.0
        self._speed_sum: float = 0.0
        self._diam_sum: float = 0.0
        self._best_frame_path: Optional[Path] = None
        self._best_crop_path: Optional[Path] = None
        self._enc_dir: Optional[Path] = None
        self._size: tuple[int, int] = (0, 0)

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._active_id is not None

    @property
    def active_encounter_id(self) -> Optional[str]:
        with self._lock:
            return self._active_id

    def start(
        self,
        frame_shape: tuple[int, int],
        fps: float,
        objective: str,
        track_id: int,
        preroll_jpegs: Optional[list[tuple[float, bytes]]] = None,
    ) -> str:
        with self._lock:
            if self._active_id is not None:
                self.stop()

            h, w = frame_shape
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            enc_id = f"enc_{stamp}_t{track_id}"
            enc_dir = self.catalog.encounters_dir / enc_id
            enc_dir.mkdir(parents=True, exist_ok=True)

            video_path = enc_dir / "clip.mp4"
            best_frame_path = enc_dir / "best_frame.jpg"
            best_crop_path = enc_dir / "best_crop.jpg"
            telemetry_path = enc_dir / "telemetry.jsonl"

            target_fps = max(5.0, min(60.0, float(fps) if fps and fps > 1.0 else 15.0))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, target_fps, (w, h))
            if not writer.isOpened():
                raise RuntimeError(f"Could not open MP4 VideoWriter at {video_path}")

            # Write pre-roll frames first so the lead-in to the encounter is never lost
            written = 0
            if preroll_jpegs:
                for _ts, jpg_bytes in preroll_jpegs:
                    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img is not None:
                        if img.shape[1] != w or img.shape[0] != h:
                            img = cv2.resize(img, (w, h))
                        writer.write(img)
                        written += 1

            self._active_id = enc_id
            self._writer = writer
            self._telemetry_fp = telemetry_path.open("w", encoding="utf-8")
            self._started_mono = time.monotonic()
            self._frame_count = written
            self._peak_focus = 0.0
            self._speed_sum = 0.0
            self._diam_sum = 0.0
            self._best_frame_path = best_frame_path
            self._best_crop_path = best_crop_path
            self._enc_dir = enc_dir
            self._size = (w, h)

            self.catalog.create_encounter(
                enc_id=enc_id,
                started_at=datetime.now().isoformat(timespec="seconds"),
                objective=objective,
                track_id=track_id,
                video_path=str(video_path),
                best_frame_path=str(best_frame_path),
                best_crop_path=str(best_crop_path),
                telemetry_path=str(telemetry_path),
            )
            return enc_id

    def write_frame(
        self,
        bgr: np.ndarray,
        track_dict: Optional[dict],
        stage_pos: dict,
    ) -> None:
        with self._lock:
            if self._active_id is None or self._writer is None:
                return
            w, h = self._size
            frame = bgr if (bgr.shape[1] == w and bgr.shape[0] == h) else cv2.resize(bgr, (w, h))
            self._writer.write(frame)
            self._frame_count += 1

            focus = float(track_dict.get("focus_score", 0.0)) if track_dict else 0.0
            speed = float(track_dict.get("speed_um_s", 0.0)) if track_dict else 0.0
            diam = float(track_dict.get("equiv_diam_um", 0.0)) if track_dict else 0.0
            self._speed_sum += speed
            self._diam_sum += diam

            # Save sharpest frame & padded organism crop for classification & VLM narration
            if focus >= self._peak_focus or (self._best_frame_path and not self._best_frame_path.exists()):
                self._peak_focus = max(self._peak_focus, focus)
                if self._best_frame_path:
                    cv2.imwrite(str(self._best_frame_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if self._best_crop_path and track_dict and "bbox" in track_dict:
                    x, y, bw, bh = track_dict["bbox"]
                    pad = max(24, int(max(bw, bh) * 0.45))
                    x0 = max(0, x - pad)
                    y0 = max(0, y - pad)
                    x1 = min(w, x + bw + pad)
                    y1 = min(h, y + bh + pad)
                    crop = frame[y0:y1, x0:x1]
                    if crop.size > 0:
                        cv2.imwrite(str(self._best_crop_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            if self._telemetry_fp is not None:
                rec = {
                    "t_s": round(time.monotonic() - self._started_mono, 3),
                    "stage": stage_pos,
                    "target": track_dict,
                }
                self._telemetry_fp.write(json.dumps(rec) + "\n")

    def stop(self) -> Optional[dict]:
        with self._lock:
            if self._active_id is None:
                return None
            enc_id = self._active_id
            duration_s = max(0.0, time.monotonic() - self._started_mono)
            frames = self._frame_count
            avg_speed = self._speed_sum / max(1, frames)
            avg_diam = self._diam_sum / max(1, frames)
            # Composite cinema-readiness score (0..100)
            sharp_pts = min(40.0, (self._peak_focus / 400.0) * 40.0)
            dur_pts = min(30.0, (duration_s / 20.0) * 30.0)
            motil_pts = min(30.0, (avg_speed / 80.0) * 30.0)
            quality = sharp_pts + dur_pts + motil_pts

            if self._writer is not None:
                try:
                    self._writer.release()
                except Exception:
                    pass
                self._writer = None
            if self._telemetry_fp is not None:
                try:
                    self._telemetry_fp.flush()
                    self._telemetry_fp.close()
                except Exception:
                    pass
                self._telemetry_fp = None

            self._active_id = None
            self.catalog.finish_encounter(
                enc_id=enc_id,
                ended_at=datetime.now().isoformat(timespec="seconds"),
                duration_s=duration_s,
                frame_count=frames,
                peak_focus=self._peak_focus,
                avg_speed_um_s=avg_speed,
                equiv_diam_um=avg_diam,
                quality_score=quality,
            )
            return self.catalog.get_encounter(enc_id)
