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
        # Static camera pans receive tempered uniqueness compared with live action while still beating routine static biofilm
        self.assertGreater(res["hero_40x_macro"]["uniqueness_score"], 48.0)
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

    def test_static_macro_pan_ranks_below_live_rotifer_gonium_and_hypotrich(self):
        corpus = []
        for i in range(18):
            c = _make_clip(
                f"df_{i:02d}",
                taxon="Agile Flagellate",
                raw_craft=83.0 + (i % 3),
                dur=5.0 + (i % 3),
                diam=14.0,
                speed=28.0 + i,
                started_at=f"2026-12-18T02:{i:02d}:00",
            )
            c["objective"] = "10x"
            c["frame_count"] = 100
            c["active_frames"] = 45
            corpus.append(c)
        for i in range(10):
            c = _make_clip(
                f"bf_{i:02d}",
                taxon="Oval Ciliate",
                raw_craft=81.0 + (i % 3),
                dur=8.0 + (i % 3),
                diam=10.0,
                speed=8.0 + i,
                tags=["1080p", "cinema_tripod_fixed", "40x_raw_wb"],
                started_at=f"2026-12-19T02:{i:02d}:00",
            )
            c["objective"] = "40x"
            c["frame_count"] = 180
            c["active_frames"] = 45
            corpus.append(c)

        rotifer = _make_clip(
            "rotifer_strike",
            taxon="Predatory Giant Rotifer / Ciliate - Feeding Strike!",
            raw_craft=99.5,
            dur=8.7,
            org=2,
            diam=20.5,
            speed=36.2,
            tags=["predation", "feeding", "interaction", "cinema_tripod_fixed", "1080p", "chloroplasts_visible"],
            started_at="2026-12-17T13:16:27",
            sig={"v": 2, "hue_green": 0.32, "hue_gold": 0.68, "hue_red": 0.0, "sat_p80": 0.68, "luma_p85": 0.35, "aspect": 1.46, "fg_frac": 0.044, "edge": 0.52},
        )
        rotifer["objective"] = "10x"
        rotifer["frame_count"] = 173
        rotifer["active_frames"] = 80

        gonium = _make_clip(
            "gonium_16",
            taxon="Gonium pectorale (16-Cell Colonial Green Alga)",
            raw_craft=93.8,
            dur=4.6,
            org=2,
            diam=32.8,
            speed=26.3,
            tags=["cinema_tripod_fixed", "full360_darkfield", "3d_tumbling", "colonial_algae", "chloroplasts_visible"],
            started_at="2026-12-17T07:01:57",
            sig={"v": 2, "hue_green": 0.89, "hue_gold": 0.11, "hue_red": 0.0, "sat_p80": 0.75, "luma_p85": 0.55, "aspect": 1.06, "fg_frac": 0.114, "edge": 0.56},
        )
        gonium["objective"] = "10x"
        gonium["frame_count"] = 92
        gonium["active_frames"] = 60

        hypotrich = _make_clip(
            "hypo_1995",
            taxon="40x Sculpted Hypotrich Ciliate Grazing Pennate Diatom & Bacterial Carpet",
            raw_craft=89.2,
            dur=11.8,
            org=1,
            diam=36.0,
            speed=4.0,
            inter=1,
            tags=["1080p", "cinema_tripod_fixed", "cinema_smooth", "cilia_or_flagella_visible", "diatom_present", "biofilm_grazing", "40x_raw_wb", "active_maneuvers"],
            started_at="2026-12-19T19:08:02",
            sig={"v": 2, "hue_green": 0.01, "hue_gold": 0.02, "hue_red": 0.0, "sat_p80": 0.21, "luma_p85": 0.76, "aspect": 1.22, "fg_frac": 0.127, "edge": 0.45},
        )
        hypotrich["objective"] = "40x"
        hypotrich["frame_count"] = 236
        hypotrich["active_frames"] = 62

        static_pan = _make_clip(
            "static_amber_pan",
            taxon="40x Slow Dolly Pan — Amber Algal Cyst Reef, Coelastrum Morula & Radiate Heliozoan",
            raw_craft=89.7,
            dur=10.6,
            org=1,
            diam=0.0,
            speed=0.0,
            tags=["macro_reveal", "slow_pan", "1080p", "cinema_smooth", "40x_raw_wb", "colonial_algae", "multi_species_oasis", "multi_organism"],
            started_at="2026-12-19T23:24:10",
            sig={"v": 2, "hue_green": 0.0, "hue_gold": 0.11, "hue_red": 0.33, "sat_p80": 0.18, "luma_p85": 0.72, "aspect": 1.77, "fg_frac": 0.393, "edge": 0.63},
        )
        static_pan["objective"] = "40x"
        static_pan["frame_count"] = 212
        static_pan["active_frames"] = 0

        corpus.extend([rotifer, gonium, hypotrich, static_pan])
        res = recalibrate_encounters_corpus(corpus, extract_missing_sigs=False)

        self.assertGreater(res["rotifer_strike"]["quality_score"], res["gonium_16"]["quality_score"] - 0.5)
        self.assertGreater(res["rotifer_strike"]["quality_score"], res["static_amber_pan"]["quality_score"] + 12.0)
        self.assertGreater(res["gonium_16"]["quality_score"], res["static_amber_pan"]["quality_score"] + 7.0)
        self.assertGreater(res["hypo_1995"]["quality_score"], res["static_amber_pan"]["quality_score"] + 5.0)

    def test_generic_auto_labels_and_cyst_reefs_cannot_fake_rarity(self):
        self.assertEqual(normalize_taxon_key("Predatory Giant Rotifer - Feeding Strike!"), "predatory_rotifer")
        self.assertEqual(normalize_taxon_key("Predatory Ciliate"), "generic_ciliate")
        self.assertEqual(normalize_taxon_key("40x Grazing Ciliate Orbiting Algal Cell at 16-Cell Colonial Oasis"), "generic_ciliate")
        self.assertEqual(normalize_taxon_key("Gonium pectorale (16-Cell Colonial Green Alga)"), "gonium_pectorale")
        self.assertEqual(normalize_taxon_key("40x Slow Dolly Pan — Amber Algal Cyst Reef, Coelastrum Morula"), "algal_cyst_reef")
        self.assertEqual(normalize_taxon_key("40x Sculpted Hypotrich Ciliate Grazing Pennate Diatom"), "hypotrich_ciliate")
        self.assertEqual(normalize_taxon_key("40x Slow Dolly Pan — Sculpted Testate Shell (Difflugia-type)"), "testate_amoeba")
        self.assertEqual(normalize_taxon_key("Amoeba / Grazer"), "generic_amoeba_grazer")
        self.assertEqual(normalize_taxon_key("Amoeba & Sheathed Filament"), "generic_amoeba_grazer")
        self.assertEqual(normalize_taxon_key("Amoeba / Grazer at Sheathed Filament"), "generic_amoeba_grazer")
        self.assertEqual(normalize_taxon_key("Stalked Ciliate & Contractile Grazer"), "stalked_ciliate")
        self.assertEqual(normalize_taxon_key("Nematode / Looping Filament"), "nematode")
        self.assertEqual(normalize_taxon_key("Micro-Organism"), "micro_organism")


if __name__ == "__main__":
    unittest.main()
