import json
import tempfile
import unittest
from pathlib import Path

from app.vision.quality_ranker import (
    count_distinct_taxon_sightings,
    recalibrate_encounters_corpus,
)
from app.vision.recorder import EncounterCatalog


def _make_clip(
    cid: str,
    *,
    taxon: str = "Agile Flagellate",
    raw_craft: float = 85.0,
    dur: float = 5.0,
    org: int = 1,
    diam: float = 16.0,
    speed: float = 35.0,
    tags: list[str] | None = None,
    started_at: str = "2026-12-18T01:00:00",
    inter: int = 0,
    sig: dict | None = None,
) -> dict:
    return {
        "id": cid,
        "started_at": started_at,
        "taxon_label": taxon,
        "quality_score": raw_craft,
        "raw_craft_score": raw_craft,
        "smoothness_score": 100.0,
        "duration_s": dur,
        "peak_focus": 35000.0,
        "equiv_diam_um": diam,
        "avg_speed_um_s": speed,
        "max_sharp_microbes": org,
        "interaction_events": inter,
        "behavior_tags": list(tags or ["1080p", "cinema_tripod_fixed", "cinema_smooth"]),
        "visual_sig": json.dumps(
            sig
            or {
                "hue_green": 0.25,
                "hue_gold": 0.12,
                "hue_red": 0.01,
                "sat_p80": 0.40,
                "luma_p85": 0.72,
                "aspect": 1.5,
                "fg_frac": 0.10,
                "edge": 0.55,
            }
        ),
    }


class TestQualityRankerV2(unittest.TestCase):
    def test_distinct_sightings_clusters_same_organism_within_180s(self):
        rows = [
            {"taxon_label": "Gonium pectorale", "started_at": "2026-12-18T07:01:57"},
            {"taxon_label": "Gonium pectorale", "started_at": "2026-12-18T07:02:18"},
            {"taxon_label": "Biofilm Grazers in Dense Detritus", "started_at": "2026-12-18T01:00:00"},
            {"taxon_label": "Biofilm Oasis with Grazing Ciliates", "started_at": "2026-12-18T02:00:00"},
            {"taxon_label": "Agile Flagellate", "started_at": "2026-12-18T03:00:00"},
        ]
        counts = count_distinct_taxon_sightings(rows, window_s=180.0)
        self.assertEqual(counts["gonium_pectorale"], 1)
        self.assertEqual(counts["biofilm_grazer"], 2)
        self.assertEqual(counts["generic_flagellate"], 1)

    def test_anti_saturation_and_uniqueness_ranking(self):
        corpus = []
        # 24 routine crisp 1080p flagellates
        for i in range(24):
            corpus.append(
                _make_clip(
                    f"routine_{i:02d}",
                    taxon="Agile Flagellate",
                    raw_craft=87.0 + (i % 4) * 0.5,
                    dur=4.0 + (i % 3) * 0.5,
                    org=1 + (i % 2),
                    diam=15.0 + (i % 4),
                    speed=35.0 + i * 2.0,
                    started_at=f"2026-12-18T01:{i:02d}:00",
                )
            )
        # Rare predatory masterpiece
        corpus.append(
            _make_clip(
                "hero_predation",
                taxon="Predatory Giant Rotifer - Feeding Strike!",
                raw_craft=94.0,
                dur=9.0,
                org=2,
                diam=48.0,
                speed=22.0,
                inter=2,
                tags=["1080p", "cinema_tripod_fixed", "predation", "feeding", "interaction"],
                started_at="2026-12-17T13:16:27",
                sig={
                    "hue_green": 0.05,
                    "hue_gold": 0.65,
                    "hue_red": 0.12,
                    "sat_p80": 0.72,
                    "luma_p85": 0.85,
                    "aspect": 2.9,
                    "fg_frac": 0.28,
                    "edge": 0.78,
                },
            )
        )
        # Rare 16-cell Gonium tumbling hero
        corpus.append(
            _make_clip(
                "hero_gonium",
                taxon="Gonium pectorale (16-Cell Colonial Green Alga)",
                raw_craft=92.0,
                dur=5.2,
                org=2,
                diam=34.0,
                speed=26.0,
                tags=["cinema_tripod_fixed", "3d_tumbling", "colonial_algae", "multi_microbe_pass"],
                started_at="2026-12-17T07:01:57",
                sig={
                    "hue_green": 0.82,
                    "hue_gold": 0.05,
                    "hue_red": 0.01,
                    "sat_p80": 0.85,
                    "luma_p85": 0.80,
                    "aspect": 1.1,
                    "fg_frac": 0.24,
                    "edge": 0.74,
                },
            )
        )
        # Low-craft blurry rare clip MUST NOT outrank crisp heroes
        corpus.append(
            _make_clip(
                "blurry_rare",
                taxon="Ultra-Rare Blurry Thing",
                raw_craft=32.0,
                dur=4.0,
                org=1,
                tags=["predation"],
                started_at="2026-12-17T05:00:00",
            )
        )
        # Audit-flagged stage-pan artifact MUST stay <= 15
        corpus.append(
            _make_clip(
                "artifact_pan",
                taxon="Stage-Pan Artifact",
                raw_craft=90.0,
                tags=["audit_flagged_stage_pan", "predation"],
                started_at="2026-12-17T04:00:00",
            )
        )

        res = recalibrate_encounters_corpus(corpus, extract_missing_sigs=False)

        # Masterpieces lead cleanly with non-saturated routine median around ~65
        self.assertGreater(res["hero_predation"]["quality_score"], 92.0)
        self.assertGreater(res["hero_gonium"]["quality_score"], 88.0)
        self.assertGreater(res["hero_predation"]["quality_score"], res["routine_00"]["quality_score"] + 20.0)
        self.assertLess(res["routine_00"]["quality_score"], 75.0)
        self.assertGreater(res["hero_predation"]["uniqueness_score"], res["routine_00"]["uniqueness_score"] + 25.0)

        # Craft gate & artifact cap enforced strictly
        self.assertLess(res["blurry_rare"]["quality_score"], res["routine_00"]["quality_score"])
        self.assertLessEqual(res["artifact_pan"]["quality_score"], 15.0)

    def test_catalog_migration_and_auto_recalibrate(self):
        with tempfile.TemporaryDirectory() as td:
            cat = EncounterCatalog(data_dir=Path(td))
            for i in range(6):
                eid = f"enc_20261218_010{i}00_t{i}"
                cat.create_encounter(eid, f"2026-12-18T01:0{i}:00", "10x", i, "", "", "", "")
                cat.finish_encounter(
                    enc_id=eid,
                    ended_at=f"2026-12-18T01:0{i}:06",
                    duration_s=5.5,
                    frame_count=110,
                    peak_focus=25000.0,
                    avg_speed_um_s=30.0 + i * 5.0,
                    equiv_diam_um=16.0,
                    quality_score=86.0,
                    behavior_tags=["1080p", "cinema_tripod_fixed"],
                )
            # Annotate one clip as a rare predatory strike -> its uniqueness & quality jump immediately!
            updated = cat.annotate_encounter(
                "enc_20261218_010500_t5",
                taxon_label="Predatory Rotifer",
                behavior_tags=["1080p", "cinema_tripod_fixed", "predation", "feeding"],
            )
            routine = cat.get_encounter("enc_20261218_010000_t0")
            self.assertIsNotNone(updated)
            self.assertIsNotNone(routine)
            self.assertGreater(updated["uniqueness_score"], routine["uniqueness_score"] + 15.0)
            self.assertGreater(updated["quality_score"], routine["quality_score"] + 5.0)


if __name__ == "__main__":
    unittest.main()
