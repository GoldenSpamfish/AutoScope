import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.vision.quality_ranker import (
    VISUAL_SIG_VERSION,
    count_distinct_taxon_sightings,
    extract_visual_signature,
    normalize_taxon_key,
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

    def test_taxon_clades_and_brightfield_vs_darkfield_visual_sig(self):
        self.assertEqual(
            normalize_taxon_key("40x Slow Dolly Pan — Sculpted Ciliate to Giant Cosmarium Desmid Reef"),
            "cosmarium_desmid",
        )
        self.assertEqual(
            normalize_taxon_key("40x 3D Z-Glide — Stalked Vorticella / Bell Ciliate & Diatom Field"),
            "vorticella",
        )
        self.assertEqual(
            normalize_taxon_key("40x Colpoda-Type Ciliate Community & Figure-8 Pairing"),
            "ovoid_ciliate",
        )
        self.assertEqual(
            normalize_taxon_key("Predatory Giant Rotifer - Feeding Strike!"),
            "predatory_rotifer",
        )
        self.assertEqual(
            normalize_taxon_key("Telescoping Rotifer at Bottom Edge"),
            "rotifer",
        )

        with tempfile.TemporaryDirectory() as td:
            # 1) Brightfield pearl-gray water (BGR ~ 165,165,165) with dark emerald Cosmarium circle
            bf = np.full((120, 160, 3), 165, dtype=np.uint8)
            cv2.circle(bf, (80, 60), 22, (48, 92, 52), -1)  # dark emerald absorbing body
            bf_path = Path(td) / "bf.jpg"
            cv2.imwrite(str(bf_path), bf)
            bf_sig = extract_visual_signature(bf_path, None)
            self.assertEqual(bf_sig["v"], VISUAL_SIG_VERSION)
            self.assertGreater(bf_sig["hue_green"], 0.5)
            self.assertGreater(bf_sig["fg_frac"], 0.04)
            self.assertLess(bf_sig["fg_frac"], 0.35)

            # 2) Tight darkfield crop where bright glowing organism fills >55% of interior, rim stays black
            df = np.zeros((100, 100, 3), dtype=np.uint8)
            cv2.rectangle(df, (10, 10), (90, 90), (40, 195, 220), -1)  # bright golden organism
            df_path = Path(td) / "df.jpg"
            cv2.imwrite(str(df_path), df)
            df_sig = extract_visual_signature(df_path, None)
            self.assertEqual(df_sig["v"], VISUAL_SIG_VERSION)
            self.assertGreater(df_sig["hue_gold"], 0.5)
            self.assertGreater(df_sig["luma_p85"], 0.7)

    def test_40x_macro_reveal_honest_ranking_without_inflating_blurry(self):
        corpus = []
        # 18 routine 10x darkfield clips
        for i in range(18):
            c = _make_clip(
                f"df_routine_{i:02d}",
                taxon="Agile Flagellate",
                raw_craft=84.0 + (i % 4) * 0.6,
                dur=4.2 + (i % 3) * 0.5,
                org=1,
                diam=15.0 + (i % 3),
                speed=34.0 + i * 1.5,
                started_at=f"2026-12-18T01:{i:02d}:00",
            )
            c["objective"] = "10x"
            corpus.append(c)
        # 10 routine 40x brightfield clips
        for i in range(10):
            c = _make_clip(
                f"bf_routine_{i:02d}",
                taxon="40x Ovoid Ciliate",
                raw_craft=78.0 + (i % 4) * 1.0,
                dur=5.5 + (i % 3) * 0.6,
                org=1,
                diam=9.5 + (i % 2),
                speed=14.0 + i,
                tags=["1080p", "cinema_tripod_fixed", "cinema_smooth", "40x_raw_wb"],
                started_at=f"2026-12-18T12:{i:02d}:00",
                sig={
                    "v": 2,
                    "hue_green": 0.01,
                    "hue_gold": 0.01,
                    "hue_red": 0.0,
                    "sat_p80": 0.08,
                    "luma_p85": 0.56,
                    "aspect": 1.3,
                    "fg_frac": 0.08,
                    "edge": 0.42,
                },
            )
            c["objective"] = "40x"
            corpus.append(c)

        # Crisp 40x Cosmarium Slow Dolly Pan Macro Reveal (diam=0, speed=0)
        hero_macro = _make_clip(
            "hero_40x_macro",
            taxon="40x Slow Dolly Pan — Sculpted Ciliate to Giant Cosmarium Desmid Reef",
            raw_craft=86.4,
            dur=10.1,
            org=1,
            diam=0.0,
            speed=0.0,
            tags=["macro_reveal", "slow_pan", "1080p", "cinema_smooth", "desmid", "cosmarium", "filament", "40x_raw_wb"],
            started_at="2026-12-18T13:35:13",
            sig={
                "v": 2,
                "hue_green": 0.14,
                "hue_gold": 0.22,
                "hue_red": 0.04,
                "sat_p80": 0.14,
                "luma_p85": 0.48,
                "aspect": 1.78,
                "fg_frac": 0.24,
                "edge": 0.50,
            },
        )
        hero_macro["objective"] = "40x"
        corpus.append(hero_macro)

        # Blurry 40x Macro Reveal MUST stay low despite rare tags
        blurry_macro = _make_clip(
            "blurry_40x_macro",
            taxon="40x 3D Z-Glide — Blurry Cosmarium",
            raw_craft=32.0,
            dur=10.0,
            org=1,
            diam=0.0,
            speed=0.0,
            tags=["macro_reveal", "z_glide", "1080p", "desmid", "cosmarium"],
            started_at="2026-12-18T13:45:00",
        )
        blurry_macro["objective"] = "40x"
        corpus.append(blurry_macro)

        res = recalibrate_encounters_corpus(corpus, extract_missing_sigs=False)
        self.assertGreater(res["hero_40x_macro"]["quality_score"], 84.0)
        self.assertGreater(res["hero_40x_macro"]["uniqueness_score"], 65.0)
        self.assertGreater(
            res["hero_40x_macro"]["quality_score"],
            res["bf_routine_00"]["quality_score"] + 15.0,
        )
        self.assertLess(res["blurry_40x_macro"]["quality_score"], res["bf_routine_00"]["quality_score"])

    def test_duplicate_take_attenuation_and_tier_s_predation_lead(self):
        corpus = []
        for i in range(18):
            c = _make_clip(
                f"bg_{i:02d}",
                taxon="Agile Flagellate",
                raw_craft=82.0 + (i % 4),
                dur=5.0 + (i % 3),
                diam=15.0 + (i % 3),
                speed=35.0 + i,
                started_at=f"2026-12-18T01:{i:02d}:00",
            )
            c["objective"] = "10x"
            corpus.append(c)
        # Predatory feeding strike (Tier-S) vs long non-predation grazer
        pred = _make_clip(
            "pred_strike",
            taxon="Predatory Giant Rotifer - Feeding Strike!",
            raw_craft=99.0,
            dur=8.7,
            org=2,
            diam=22.0,
            speed=36.0,
            tags=["1080p", "cinema_tripod_fixed", "predation", "feeding", "interaction"],
            started_at="2026-12-17T13:16:27",
            sig={"v": 2, "hue_green": 0.30, "hue_gold": 0.68, "hue_red": 0.01, "sat_p80": 0.68, "luma_p85": 0.35, "aspect": 1.45, "fg_frac": 0.05, "edge": 0.52},
        )
        pred["objective"] = "10x"
        grazer = _make_clip(
            "long_grazer",
            taxon="Stentor Grazing Algal Filament",
            raw_craft=90.6,
            dur=26.9,
            org=2,
            diam=18.0,
            speed=20.0,
            tags=["1080p", "cinema_tripod_fixed", "cilia_halo", "filamentous_algae", "biofilm_grazing", "long_documentary"],
            started_at="2026-12-18T08:19:23",
            sig={"v": 2, "hue_green": 0.12, "hue_gold": 0.85, "hue_red": 0.01, "sat_p80": 0.64, "luma_p85": 0.48, "aspect": 1.05, "fg_frac": 0.25, "edge": 0.52},
        )
        grazer["objective"] = "10x"
        # Two Z-glides of the EXACT same Cosmarium desmid: superior focal-dwell vs weaker linear take
        zg_best = _make_clip(
            "zglide_best",
            taxon="40x Focal-Dwell 3D Z-Glide — Giant Cosmarium Desmid",
            raw_craft=86.0,
            dur=10.1,
            diam=0.0,
            speed=0.0,
            tags=["macro_reveal", "z_glide", "1080p", "cinema_smooth", "desmid", "cosmarium", "40x_raw_wb"],
            started_at="2026-12-18T13:38:38",
            sig={"v": 2, "hue_green": 0.10, "hue_gold": 0.08, "hue_red": 0.01, "sat_p80": 0.10, "luma_p85": 0.55, "aspect": 1.78, "fg_frac": 0.16, "edge": 0.48},
        )
        zg_best["objective"] = "40x"
        zg_dup = _make_clip(
            "zglide_dup",
            taxon="40x 3D Z-Glide — Giant Cosmarium Desmid",
            raw_craft=83.0,
            dur=10.2,
            diam=0.0,
            speed=0.0,
            tags=["macro_reveal", "z_glide", "1080p", "cinema_smooth", "desmid", "40x_raw_wb"],
            started_at="2026-12-18T13:18:01",
            sig={"v": 2, "hue_green": 0.0, "hue_gold": 0.0, "hue_red": 0.0, "sat_p80": 0.12, "luma_p85": 0.58, "aspect": 1.78, "fg_frac": 0.03, "edge": 0.46},
        )
        zg_dup["objective"] = "40x"
        corpus.extend([pred, grazer, zg_best, zg_dup])

        res = recalibrate_encounters_corpus(corpus, extract_missing_sigs=False)
        self.assertGreater(res["pred_strike"]["quality_score"], res["long_grazer"]["quality_score"])
        self.assertGreater(res["zglide_best"]["quality_score"], res["zglide_dup"]["quality_score"] + 6.0)
        self.assertGreater(res["zglide_best"]["uniqueness_score"], res["zglide_dup"]["uniqueness_score"] + 15.0)


if __name__ == "__main__":
    unittest.main()
