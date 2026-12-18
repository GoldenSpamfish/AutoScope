"""Self-calibrating Quality v2 + Dynamic Corpus Uniqueness ranker for AutoScope clips.

Why this exists:
- Fixed absolute heuristics saturate once the microscope consistently captures crisp,
  smooth 1080p tripod footage (half the catalog piles into Q = 80-89).
- This module keeps two orthogonal, continuously re-calibrated signals across the live
  encounter corpus:
    1. `raw_craft_score` (0-100): intrinsic pixel-space technical craft (smoothness,
       sharpness, living-subject occupancy, FWHM scale, native 1080p, documentary duration).
    2. `uniqueness_score` (0-100): dynamic corpus-relative novelty combining:
       - Distinct-sighting Taxon IDF rarity (clips of the same taxon within 180 s count
         as one sighting so filming two angles of a rare organism never destroys its rarity),
       - Visual + kinematic 12-D k-NN feature-space distance (color/hue signature, aspect
         ratio, edge density, size, speed, duration, organism count),
       - Corpus-rarity-weighted verified biological events (predation, feeding, 3D tumbling,
         colonial algae, tandem pairs, chloroplasts/eyespot, diatoms, rotifers, interactions),
       - Documentary arc & smooth follow coverage.
    3. Self-calibrating `quality_score` (0-100): craft-gated composite merit mapped through
       an adaptive cohort curve anchored to live corpus percentiles (blended with a Bayesian
       prior for tiny catalogs). As AutoScope improves, the bar rises automatically so
       routine clips drift back toward ~65 while genuinely extraordinary standouts stay 90-99.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

ARTIFACT_TAG_PREFIX = "audit_flagged_"

GENERIC_TAXA = frozenset(
    {
        "",
        "unclassified",
        "unknown",
        "agile flagellate",
        "fast ciliate",
        "large ciliate",
        "paramecium-like",
        "oval ciliate",
        "microbe",
        "protist",
        "biofilm_grazer",
        "generic_flagellate",
        "emerald_ovoid_ciliate",
        "paramecium_like",
        "ovoid_ciliate",
        "generic_ciliate",
        "small_green_protist",
    }
)

# Verified rare biology & documentary behavior weights (scaled further by live corpus IDF!)
TIER_S_TAGS: dict[str, float] = {
    "predation": 1.00,
    "feeding": 0.95,
    "cell_division": 1.00,
    "conjugation": 1.00,
    "cilia_or_flagella_visible": 0.85,
    "rotifer_present": 0.80,
}

TIER_A_TAGS: dict[str, float] = {
    "3d_tumbling": 0.78,
    "quartet_tumbling": 0.74,
    "tandem_pair": 0.74,
    "colonial_algae": 0.72,
    "eyespot_visible": 0.68,
    "chloroplasts_visible": 0.62,
    "emerald_chloroplasts": 0.62,
    "diatom_present": 0.65,
    "close_interaction": 0.60,
    "interaction": 0.68,
    "multi_microbe_pass": 0.60,
    "multi_species_oasis": 0.68,
    "dramatic_arrival": 0.62,
}

TIER_B_TAGS: dict[str, float] = {
    "smooth_follow": 0.48,
    "story_follow": 0.38,
    "high_speed_chase": 0.35,
    "biofilm_grazing": 0.32,
    "clockwise_loop": 0.25,
    "bold_macro": 0.25,
    "active_maneuvers": 0.12,
    "cinema_ensemble": 0.14,
}

ALL_BIO_TAG_WEIGHTS: dict[str, float] = {
    **TIER_S_TAGS,
    **TIER_A_TAGS,
    **TIER_B_TAGS,
}

DEFAULT_VISUAL_SIG: dict[str, float] = {
    "hue_green": 0.15,
    "hue_gold": 0.10,
    "hue_red": 0.02,
    "sat_p80": 0.35,
    "luma_p85": 0.65,
    "aspect": 1.4,
    "fg_frac": 0.12,
    "edge": 0.55,
}


def normalize_taxon_key(taxon_label: Any) -> str:
    """Map descriptive taxon labels to canonical biological clades/families so phrasing
    variations of common organisms (e.g. 'Biofilm Grazers in Detritus' vs 'Biofilm Oasis')
    never fake count=1 species rarity, while genuinely distinct rare taxa stay unique!
    """
    s = " ".join(str(taxon_label or "Unclassified").strip().lower().split())
    if not s or s in ("unclassified", "unknown"):
        return "unclassified"
    # Specific rare biological taxa stay distinct clades
    if "predat" in s or "rotifer" in s:
        if "spirostomum" in s:
            return "spirostomum_glider"
        return "predatory_rotifer"
    if "gonium pectorale" in s or "16-cell" in s:
        return "gonium_pectorale"
    if "gonium sociale" in s or "4-cell" in s:
        return "gonium_sociale"
    if "pandorina" in s or "tandem" in s:
        return "pandorina_tandem"
    if "stentor" in s:
        return "stentor"
    if "vorticella" in s:
        return "vorticella"
    if "halteria" in s:
        return "halteria"
    if "spirostomum" in s:
        return "spirostomum_glider"
    if "stigma" in s or "euglen" in s or "spindle" in s:
        return "euglenoid_flagellate"
    if "chlorella" in s or "symbiotic ciliate" in s:
        return "chlorella_symbiotic_ciliate"
    if "frontonia" in s or "holotrich" in s:
        return "large_holotrich_ciliate"
    if "diatom" in s and "biofilm" not in s and "ciliate" not in s:
        return "pennate_diatom"
    # Common ecological/morphotype buckets collapse phrasing variants honestly
    if "biofilm" in s or "detritus" in s:
        return "biofilm_grazer"
    if "flagellate" in s:
        return "generic_flagellate"
    if "emerald" in s and ("ovoid" in s or "ciliate" in s or "bean" in s):
        return "emerald_ovoid_ciliate"
    if "paramecium" in s:
        return "paramecium_like"
    if "ovoid" in s or "oval" in s or "globular" in s:
        return "ovoid_ciliate"
    if "ciliate" in s:
        return "generic_ciliate"
    if "green protist" in s:
        return "small_green_protist"
    return s


def _parse_iso_ts(val: Any) -> float:
    if not val:
        return 0.0
    try:
        return datetime.fromisoformat(str(val)).timestamp()
    except Exception:
        return 0.0


def _parse_tags(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        return [str(t).strip() for t in raw if str(t).strip()]
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(t).strip() for t in parsed if str(t).strip()]
        except Exception:
            pass
    return []


def _parse_visual_sig(raw: Any) -> dict[str, float] | None:
    if isinstance(raw, Mapping) and "hue_green" in raw and "edge" in raw:
        try:
            return {k: float(raw.get(k, v)) for k, v in DEFAULT_VISUAL_SIG.items()}
        except Exception:
            return None
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, Mapping) and "hue_green" in parsed and "edge" in parsed:
                return {k: float(parsed.get(k, v)) for k, v in DEFAULT_VISUAL_SIG.items()}
        except Exception:
            return None
    return None


def extract_visual_signature(crop_path: str | Path | None, frame_path: str | Path | None) -> dict[str, float]:
    """Extract a compact 8-feature darkfield/brightfield visual appearance signature.

    Runs on a <=160 px thumbnail so it completes in <2 ms per clip and is cached in SQLite.
    """
    img = None
    for candidate in (crop_path, frame_path):
        if not candidate:
            continue
        p = Path(candidate)
        if p.exists() and p.is_file():
            img = cv2.imread(str(p))
            if img is not None and img.size > 0:
                break
    if img is None:
        return dict(DEFAULT_VISUAL_SIG)

    h, w = img.shape[:2]
    if max(h, w) > 160:
        scale = 160.0 / float(max(h, w))
        img = cv2.resize(
            img,
            (max(8, int(round(w * scale))), max(8, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = max(28.0, float(np.percentile(gray, 72)))
    fg = gray > thresh
    fg_n = int(np.count_nonzero(fg))
    fg_frac = fg_n / float(max(1, gray.size))

    if fg_n >= 12:
        h_fg = hsv[:, :, 0][fg]
        s_fg = hsv[:, :, 1][fg]
        v_fg = hsv[:, :, 2][fg]
        hue_green = float(np.mean((h_fg >= 34) & (h_fg <= 88) & (s_fg >= 35)))
        hue_gold = float(np.mean((h_fg >= 12) & (h_fg < 34) & (s_fg >= 35)))
        hue_red = float(np.mean(((h_fg < 12) | (h_fg >= 165)) & (s_fg >= 45)))
        sat_p80 = float(np.percentile(s_fg, 80)) / 255.0
        luma_p85 = float(np.percentile(v_fg, 85)) / 255.0
        ys, xs = np.nonzero(fg)
        bw = max(1.0, float(xs.max() - xs.min() + 1))
        bh = max(1.0, float(ys.max() - ys.min() + 1))
        aspect = min(8.0, max(bw / bh, bh / bw))
    else:
        hue_green = hue_gold = hue_red = sat_p80 = luma_p85 = 0.0
        aspect = 1.0

    lap = cv2.Laplacian(gray, cv2.CV_32F)
    edge = float(np.log1p(max(0.0, float(np.var(lap))))) / 10.0
    return {
        "hue_green": round(hue_green, 3),
        "hue_gold": round(hue_gold, 3),
        "hue_red": round(hue_red, 3),
        "sat_p80": round(sat_p80, 3),
        "luma_p85": round(luma_p85, 3),
        "aspect": round(aspect, 3),
        "fg_frac": round(fg_frac, 3),
        "edge": round(edge, 3),
    }


def count_distinct_taxon_sightings(rows: Sequence[Mapping[str, Any]], window_s: float = 180.0) -> Counter[str]:
    """Count distinct sighting episodes per taxon (clips within `window_s` count as one sighting)."""
    by_taxon: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_taxon[normalize_taxon_key(r.get("taxon_label"))].append(_parse_iso_ts(r.get("started_at")))
    counts: Counter[str] = Counter()
    for taxon_k, ts_list in by_taxon.items():
        ts_list.sort()
        n_sightings = 0
        last_ts = -1e18
        for ts in ts_list:
            if ts <= 0.0 or (ts - last_ts) > window_s:
                n_sightings += 1
                last_ts = ts
        counts[taxon_k] = max(1, n_sightings)
    return counts


def recalibrate_encounters_corpus(
    rows: Sequence[Mapping[str, Any]],
    *,
    extract_missing_sigs: bool = True,
) -> dict[str, dict[str, Any]]:
    """Compute self-calibrating Quality v2 & Corpus Uniqueness scores for all encounters.

    Returns a dict keyed by `enc_id` with:
      - `quality_score` (float, 0-100, non-saturating cohort-calibrated score)
      - `raw_craft_score` (float, 0-100, preserved intrinsic technical craft)
      - `uniqueness_score` (float, 0-100, live corpus-relative novelty & biology score)
      - `visual_sig` (str, compact JSON visual signature for caching in SQLite)
    """
    if not rows:
        return {}

    sigs: dict[str, dict[str, float]] = {}
    raw_craft_map: dict[str, float] = {}
    tags_map: dict[str, set[str]] = {}
    valid_ids: set[str] = set()

    for r in rows:
        eid = str(r["id"])
        tags = {t.lower() for t in _parse_tags(r.get("behavior_tags"))}
        tags_map[eid] = tags

        # Prefer preserved raw_craft_score; backfill from existing quality_score on first migration
        rc_val = r.get("raw_craft_score")
        if rc_val is None:
            rc = float(r.get("quality_score") or 0.0)
        else:
            rc = float(rc_val)
        rc = float(np.clip(rc, 0.0, 100.0))
        raw_craft_map[eid] = rc

        is_art = any(t.startswith(ARTIFACT_TAG_PREFIX) for t in tags) or rc <= 22.0
        if not is_art:
            valid_ids.add(eid)

        cached_sig = _parse_visual_sig(r.get("visual_sig"))
        if cached_sig is not None:
            sigs[eid] = cached_sig
        elif extract_missing_sigs:
            sigs[eid] = extract_visual_signature(r.get("best_crop_path"), r.get("best_frame_path"))
        else:
            sigs[eid] = dict(DEFAULT_VISUAL_SIG)

    valid_rows = [r for r in rows if str(r["id"]) in valid_ids]
    n_valid = len(valid_rows)

    # Edge case: no valid clips at all (all artifacts/empty)
    if n_valid == 0:
        out_empty: dict[str, dict[str, Any]] = {}
        for r in rows:
            eid = str(r["id"])
            tags = tags_map[eid]
            rc = raw_craft_map[eid]
            cap = 15.0 if any(t.startswith(ARTIFACT_TAG_PREFIX) for t in tags) else 20.0
            out_empty[eid] = {
                "quality_score": round(min(rc, cap), 1),
                "raw_craft_score": round(rc, 1),
                "uniqueness_score": 10.0,
                "visual_sig": json.dumps(sigs[eid], separators=(",", ":")),
            }
        return out_empty

    taxon_sightings = count_distinct_taxon_sightings(valid_rows, window_s=180.0)
    total_sightings = max(1, sum(taxon_sightings.values()))

    tag_counts: Counter[str] = Counter()
    for r in valid_rows:
        for t in tags_map[str(r["id"])]:
            tag_counts[t] += 1

    # Build 12-D standardized feature matrix for visual + kinematic k-NN novelty
    feats: list[np.ndarray] = []
    valid_id_order: list[str] = []
    for r in valid_rows:
        eid = str(r["id"])
        valid_id_order.append(eid)
        s = sigs[eid]
        feats.append(
            np.array(
                [
                    math.log1p(max(0.0, float(r.get("equiv_diam_um") or 0.0))),
                    math.log1p(max(0.0, float(r.get("avg_speed_um_s") or 0.0))),
                    math.log1p(max(0.0, float(r.get("duration_s") or 0.0))),
                    min(5.0, float(r.get("max_sharp_microbes") or 1)),
                    s["hue_green"] * 2.0,
                    s["hue_gold"] * 2.0,
                    s["hue_red"] * 2.5,
                    s["sat_p80"] * 1.5,
                    s["luma_p85"],
                    math.log1p(max(0.0, s["aspect"])),
                    s["fg_frac"] * 1.5,
                    s["edge"],
                ],
                dtype=np.float64,
            )
        )

    mat = np.vstack(feats)
    med = np.median(mat, axis=0)
    iqr = np.percentile(mat, 75, axis=0) - np.percentile(mat, 25, axis=0)
    scale = np.where(iqr > 1e-4, iqr, np.maximum(np.std(mat, axis=0), 0.25))
    z_mat = np.clip((mat - med) / scale, -4.0, 4.0)

    k_nn = min(5, max(1, n_valid - 1))
    knn_dists: dict[str, float] = {}
    for idx, eid in enumerate(valid_id_order):
        if n_valid <= 1:
            knn_dists[eid] = 1.5
            continue
        diffs = z_mat - z_mat[idx]
        d = np.sqrt(np.sum(diffs * diffs, axis=1))
        d[idx] = 1e9
        knn_dists[eid] = float(np.mean(np.sort(d)[:k_nn]))

    d_vals = list(knn_dists.values())
    d_p10 = float(np.percentile(d_vals, 10))
    d_p95 = max(d_p10 + 0.5, float(np.percentile(d_vals, 95)))

    merits: dict[str, float] = {}
    uniq_scores: dict[str, float] = {}

    for r in rows:
        eid = str(r["id"])
        tags = tags_map[eid]
        rc = raw_craft_map[eid]
        dur = float(r.get("duration_s") or 0.0)
        org = int(r.get("max_sharp_microbes") or 1)
        inter = int(r.get("interaction_events") or 0)
        smooth = float(r.get("smoothness_score") if r.get("smoothness_score") is not None else 100.0)

        if eid not in valid_ids:
            uniq_scores[eid] = 10.0
            continue

        # Refined craft: watchable >=7s documentary arc + TRUE native 1080p (not macro upscale!) + multi-org craft
        if dur < 2.8:
            dur_adj = -6.0
        elif dur < 4.5:
            dur_adj = -2.2
        elif dur < 7.0:
            dur_adj = (dur - 4.5) * 1.0  # 0.0 -> +2.5
        elif dur <= 22.0:
            dur_adj = 2.5 + min(3.0, (dur - 7.0) * 0.28)  # +2.5 -> +5.5 for >=7s watchable clips!
        else:
            dur_adj = 5.0

        is_native_hd = ("1080p" in tags or "full360_darkfield" in tags) and ("cinema_macro" not in tags)
        res_adj = 2.5 if is_native_hd else (-5.0 if "cinema_macro" in tags else -1.0)
        multi_adj = min(3.0, 1.0 * max(0, org - 1))
        craft_adj = float(np.clip(rc * 0.95 + dur_adj + res_adj + multi_adj, 15.0, 99.5))

        # A. Distinct-sighting Taxon Rarity (0-32 pts)
        nt = normalize_taxon_key(r.get("taxon_label"))
        if nt in ("", "unclassified", "unknown"):
            taxon_pts = 4.0
        else:
            cnt = taxon_sightings[nt]
            denom_n = max(float(total_sightings), 12.0)
            idf = math.log((denom_n + 1.5) / (cnt + 0.5)) / math.log(denom_n + 1.5)
            if nt in GENERIC_TAXA:
                idf *= 0.62
            taxon_pts = 32.0 * float(np.clip(idf, 0.0, 1.0))

        # B. Visual + Kinematic k-NN Novelty (0-28 pts)
        if n_valid <= 2:
            knn_norm = 0.5
        else:
            knn_norm = float(np.clip((knn_dists[eid] - d_p10) / (d_p95 - d_p10), 0.0, 1.0))
        knn_pts = 28.0 * (knn_norm ** 0.85)

        # C. Corpus-Rarity-Weighted Biological & Behavioral Events (0-30 pts)
        bio_sum = 0.0
        denom_tags = max(float(n_valid), 12.0)
        for tag, wt in ALL_BIO_TAG_WEIGHTS.items():
            if tag in tags:
                tc = max(1, tag_counts[tag])
                t_idf = math.log((denom_tags + 2.0) / (tc + 0.5)) / math.log(denom_tags + 2.0)
                bio_sum += wt * (0.45 + 0.55 * t_idf)
        if inter > 0:
            bio_sum += min(0.65, 0.25 * inter)
        if org >= 3:
            bio_sum += min(0.45, 0.15 * (org - 2))
        bio_pts = 30.0 * (1.0 - math.exp(-1.15 * bio_sum))

        # D. Documentary Arc & Smooth Follow Coverage (0-10 pts)
        arc_pts = 6.0 * float(np.clip((dur - 2.5) / 8.5, 0.0, 1.0))
        if ("story_follow" in tags or "high_speed_chase" in tags) and smooth >= 82.0:
            follow_pts = 4.0
        elif org >= 2 and dur >= 4.2:
            follow_pts = 2.0
        else:
            follow_pts = 0.0
        doc_pts = min(10.0, arc_pts + follow_pts)

        uniq = float(np.clip(taxon_pts + knn_pts + bio_pts + doc_pts, 0.0, 100.0))
        uniq_scores[eid] = uniq

        # Craft-gated composite merit: blurry/low-craft clips cannot leapfrog crisp masterpieces via rarity alone
        craft_gate = float(np.clip((craft_adj - 25.0) / 55.0, 0.15, 1.0)) ** 1.25
        merits[eid] = 0.60 * craft_adj + 0.40 * uniq * craft_gate

    # Adaptive continuous cohort calibration (blended with Bayesian prior for tiny N < 15!)
    m_vals = np.array(list(merits.values()), dtype=np.float64)
    prior_w = float(np.clip(10.0 / (n_valid + 10.0), 0.0, 0.85)) if n_valid < 20 else 0.0
    prior_knots = (44.0, 58.0, 66.0, 73.0, 81.0, 86.0)
    emp_p15, emp_p50, emp_p75, emp_p90, emp_p98 = [
        float(np.percentile(m_vals, p)) for p in (15, 50, 75, 90, 98)
    ]
    emp_max = float(np.max(m_vals))

    p15 = (1.0 - prior_w) * emp_p15 + prior_w * prior_knots[0]
    p50 = (1.0 - prior_w) * emp_p50 + prior_w * prior_knots[1]
    p75 = (1.0 - prior_w) * emp_p75 + prior_w * prior_knots[2]
    p90 = (1.0 - prior_w) * emp_p90 + prior_w * prior_knots[3]
    p98 = (1.0 - prior_w) * emp_p98 + prior_w * prior_knots[4]
    m_max = max(emp_max, (1.0 - prior_w) * emp_max + prior_w * prior_knots[5])

    spread = max(3.5, p90 - p50)
    lead_z = (m_max - p90) / spread
    top_cap = float(np.clip(93.5 + 3.0 * min(1.85, max(0.0, lead_z)), 93.5, 99.0))

    k0 = min(p15 - 15.0, float(np.min(m_vals)) - 1.0)
    k1 = max(k0 + 0.5, p15)
    k2 = max(k1 + 0.5, p50)
    k3 = max(k2 + 0.5, p75)
    k4 = max(k3 + 0.5, p90)
    k5 = max(k4 + 0.5, p98)
    k6 = max(k5 + 0.5, m_max)
    knots_x = [k0, k1, k2, k3, k4, k5, k6]
    knots_y = [26.0, 48.0, 65.0, 75.5, 84.5, 93.5, top_cap]

    results: dict[str, dict[str, Any]] = {}
    for r in rows:
        eid = str(r["id"])
        tags = tags_map[eid]
        rc = raw_craft_map[eid]
        if eid not in valid_ids:
            cap = 15.0 if any(t.startswith(ARTIFACT_TAG_PREFIX) for t in tags) else 20.0
            new_q = min(rc, cap)
        else:
            new_q = float(np.interp(merits[eid], knots_x, knots_y))
            new_q = float(np.clip(new_q, 22.0, 99.5))
        results[eid] = {
            "quality_score": round(new_q, 1),
            "raw_craft_score": round(rc, 1),
            "uniqueness_score": round(float(np.clip(uniq_scores[eid], 0.0, 100.0)), 1),
            "visual_sig": json.dumps(sigs[eid], separators=(",", ":")),
        }
    return results
