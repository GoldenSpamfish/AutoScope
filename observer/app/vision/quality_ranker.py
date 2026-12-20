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
        "algal_cyst_reef",
        "generic_amoeba_grazer",
        "micro_organism",
    }
)

# Verified rare biology & documentary behavior weights (scaled further by live corpus IDF!)
TIER_S_TAGS: dict[str, float] = {
    "predation": 1.00,
    "feeding": 0.95,
    "cell_division": 1.00,
    "dividing": 0.92,
    "budding": 0.90,
    "conjugation": 1.00,
    "rotifer_present": 0.75,
}

TIER_A_TAGS: dict[str, float] = {
    "cilia_or_flagella_visible": 0.78,
    "cilia_halo": 0.68,
    "3d_tumbling": 0.78,
    "quartet_tumbling": 0.74,
    "tandem_pair": 0.74,
    "colonial_algae": 0.72,
    "eyespot_visible": 0.68,
    "chloroplasts_visible": 0.62,
    "emerald_chloroplasts": 0.62,
    "diatom_present": 0.55,
    "pairing": 0.42,
    "swarm": 0.45,
    "close_interaction": 0.52,
    "interaction": 0.62,
    "multi_organism": 0.32,
    "multi_microbe_pass": 0.60,
    "multi_species_oasis": 0.68,
    "dramatic_arrival": 0.62,
}

TIER_B_TAGS: dict[str, float] = {
    "smooth_follow": 0.48,
    "story_follow": 0.38,
    "high_speed_chase": 0.35,
    "cosmarium": 0.42,
    "desmid": 0.38,
    "vorticella": 0.42,
    "macro_reveal": 0.15,
    "diatom": 0.32,
    "oscillatoria": 0.35,
    "filament": 0.30,
    "filamentous_algae": 0.45,
    "long_documentary": 0.42,
    "giant_flyby": 0.42,
    "biofilm_grazing": 0.32,
    "40x_raw_wb": 0.15,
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

VISUAL_SIG_VERSION = 2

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
    for pref in (
        "40x slow dolly pan — ",
        "40x slow dolly pan - ",
        "40x focal-dwell 3d z-glide — ",
        "40x focal-dwell 3d z-glide - ",
        "40x 3d z-glide — ",
        "40x 3d z-glide - ",
        "40x slow dolly — ",
        "40x slow dolly - ",
        "40x ",
        "10x ",
    ):
        if s.startswith(pref):
            s = s[len(pref) :].strip()
    if not s or s in ("unclassified", "unknown"):
        return "unclassified"
    # Specific rare biological taxa stay distinct clades (checked BEFORE generic ciliate/flagellate buckets!)
    if "spirostomum" in s:
        return "spirostomum_glider"
    if "predat" in s and "rotifer" in s:
        return "predatory_rotifer"
    if "rotifer" in s:
        return "rotifer"
    if "nematode" in s:
        return "nematode"
    if "cosmarium" in s or "desmid" in s:
        return "cosmarium_desmid"
    if "synura" in s or "gomphonema" in s:
        return "synura_rosette"
    if "gonium pectorale" in s or ("16-cell" in s and "ciliate" not in s):
        return "gonium_pectorale"
    if "gonium sociale" in s or ("4-cell" in s and "ciliate" not in s):
        return "gonium_sociale"
    if "pandorina" in s or "tandem" in s:
        return "pandorina_tandem"
    if "haematococcus" in s or "ruby-amber" in s:
        return "haematococcus_colony"
    if "stentor" in s:
        return "stentor"
    if "vorticella" in s:
        return "vorticella"
    if "stalked" in s and "ciliate" in s:
        return "stalked_ciliate"
    if "budding" in s or "dividing" in s:
        return "dividing_ciliate"
    if "oscillatoria" in s or ("cyanobacterial" in s and "filament" in s and "ciliate" not in s):
        return "oscillatoria_filament"
    if "halteria" in s:
        return "halteria"
    if "stigma" in s or "euglen" in s or "spindle" in s:
        return "euglenoid_flagellate"
    if "chlorella" in s or "symbiotic ciliate" in s:
        return "chlorella_symbiotic_ciliate"
    if "frontonia" in s or "holotrich" in s:
        return "large_holotrich_ciliate"
    if "hypotrich" in s or "euplotes" in s or "chilodonella" in s or "stylonychia" in s:
        return "hypotrich_ciliate"
    if "testate" in s or "difflugia" in s or "arcella" in s:
        return "testate_amoeba"
    if "diatom" in s and "biofilm" not in s and "ciliate" not in s:
        return "pennate_diatom"
    if "algal cyst" in s or "cyst reef" in s or ("coelastrum" in s and "ciliate" not in s):
        return "algal_cyst_reef"
    if s in ("amoeba / grazer", "amoeba/grazer") or "amoeba" in s:
        return "generic_amoeba_grazer"
    if "micro-organism" in s:
        return "micro_organism"
    # Common ecological/morphotype buckets collapse phrasing variants honestly
    if "biofilm" in s or "detritus" in s:
        return "biofilm_grazer"
    if "flagellate" in s:
        return "generic_flagellate"
    if "emerald" in s and ("ovoid" in s or "ciliate" in s or "bean" in s):
        return "emerald_ovoid_ciliate"
    if "paramecium" in s:
        return "paramecium_like"
    if "ovoid" in s or "oval" in s or "globular" in s or "colpoda" in s:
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


def _parse_visual_sig(raw: Any, *, require_version: int = 1) -> dict[str, Any] | None:
    parsed: Mapping[str, Any] | None = None
    if isinstance(raw, Mapping) and "hue_green" in raw and "edge" in raw:
        parsed = raw
    elif isinstance(raw, str) and raw.strip():
        try:
            obj = json.loads(raw)
            if isinstance(obj, Mapping) and "hue_green" in obj and "edge" in obj:
                parsed = obj
        except Exception:
            return None
    if parsed is None:
        return None
    try:
        ver = int(parsed.get("v", 1))
        if ver < require_version:
            return None
        out: dict[str, Any] = {k: float(parsed.get(k, v)) for k, v in DEFAULT_VISUAL_SIG.items()}
        if "v" in parsed:
            out["v"] = ver
        return out
    except Exception:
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
    # Detect brightfield vs darkfield from the image rim + lower quartile (not interior median),
    # so a bright glowing giant darkfield organism filling >50% of a tight crop is never inverted!
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    border_med = float(np.median(border))
    bg_med = float(np.median(gray))
    is_bf = border_med >= 90.0 and float(np.percentile(gray, 25)) >= 65.0
    if is_bf:
        # Brightfield / 40x oblique Natural Raw (WB): organisms absorb light (darker than pearl-gray water!)
        # Never treat empty bright water (gray > p72) as foreground!
        ref_bg = max(bg_med, border_med)
        fg = (ref_bg - gray.astype(np.float32)) > max(14.0, 0.10 * ref_bg)
        if int(np.count_nonzero(fg)) < 12:
            fg = np.abs(gray.astype(np.float32) - ref_bg) > max(10.0, 0.07 * ref_bg)
    else:
        thresh = max(28.0, float(np.percentile(gray, 72)))
        fg = gray > thresh
    fg_n = int(np.count_nonzero(fg))
    fg_frac = fg_n / float(max(1, gray.size))

    if fg_n >= 12:
        h_fg = hsv[:, :, 0][fg]
        s_fg = hsv[:, :, 1][fg]
        v_fg = hsv[:, :, 2][fg]
        sat_min = 16 if is_bf else 35
        sat_min_red = 22 if is_bf else 45
        hue_green = float(np.mean((h_fg >= 34) & (h_fg <= 88) & (s_fg >= sat_min)))
        hue_gold = float(np.mean((h_fg >= 12) & (h_fg < 34) & (s_fg >= sat_min)))
        hue_red = float(np.mean(((h_fg < 12) | (h_fg >= 165)) & (s_fg >= sat_min_red)))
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
        "v": VISUAL_SIG_VERSION,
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

        has_img = bool(r.get("best_crop_path") or r.get("best_frame_path"))
        req_v = VISUAL_SIG_VERSION if (extract_missing_sigs and has_img) else 1
        cached_sig = _parse_visual_sig(r.get("visual_sig"), require_version=req_v)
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

    # Build 12-D standardized feature matrix for visual + kinematic k-NN novelty.
    # Impute missing tracker kinematics (equiv_diam_um == 0 on macro reveals) with cohort median
    # so macro reveals are compared on visual morphology + duration instead of clumping at (0, 0).
    pos_diams = [float(r.get("equiv_diam_um") or 0.0) for r in valid_rows if float(r.get("equiv_diam_um") or 0.0) > 0.0]
    pos_spds = [float(r.get("avg_speed_um_s") or 0.0) for r in valid_rows if float(r.get("avg_speed_um_s") or 0.0) > 0.0]
    med_diam = float(np.median(pos_diams)) if pos_diams else 18.0
    med_spd = float(np.median(pos_spds)) if pos_spds else 25.0

    feats: list[np.ndarray] = []
    valid_id_order: list[str] = []
    modalities: list[str] = []
    for r in valid_rows:
        eid = str(r["id"])
        valid_id_order.append(eid)
        s = sigs[eid]
        obj_k = str(r.get("objective") or "10x").strip().lower()
        mod_k = "high_mag" if obj_k in ("40x", "100x") else "low_mag"
        modalities.append(mod_k)
        diam_v = float(r.get("equiv_diam_um") or 0.0)
        spd_v = float(r.get("avg_speed_um_s") or 0.0)
        if diam_v <= 0.0:
            diam_v = med_diam
        if spd_v <= 0.0 and "macro_reveal" in tags_map[eid]:
            spd_v = med_spd
        feats.append(
            np.array(
                [
                    math.log1p(max(0.0, diam_v)),
                    math.log1p(max(5.0, spd_v)),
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
    # Compute k-NN visual/kinematic novelty within each imaging modality cohort (darkfield 10x vs brightfield 40x)
    # whenever a cohort has >= 8 clips, so one illumination mode never distorts the other's IQR or d_p95!
    mod_indices: dict[str, list[int]] = defaultdict(list)
    for idx, mk in enumerate(modalities):
        mod_indices[mk].append(idx)

    knn_norms: dict[str, float] = {}
    if all(len(idxs) >= 8 for idxs in mod_indices.values()) and len(mod_indices) > 1:
        cohorts = list(mod_indices.values())
    else:
        cohorts = [list(range(n_valid))]

    for idxs in cohorts:
        sub = mat[idxs]
        nc = len(idxs)
        med = np.median(sub, axis=0)
        iqr = np.percentile(sub, 75, axis=0) - np.percentile(sub, 25, axis=0)
        scale = np.where(iqr > 1e-4, iqr, np.maximum(np.std(sub, axis=0), 0.25))
        z_sub = np.clip((sub - med) / scale, -4.0, 4.0)
        k_nn = min(5, max(1, nc - 1))
        sub_dists: list[float] = []
        for local_i in range(nc):
            if nc <= 1:
                sub_dists.append(1.5)
                continue
            diffs = z_sub - z_sub[local_i]
            d = np.sqrt(np.sum(diffs * diffs, axis=1))
            d[local_i] = 1e9
            sub_dists.append(float(np.mean(np.sort(d)[:k_nn])))
        d_p10 = float(np.percentile(sub_dists, 10))
        d_p95 = max(d_p10 + 0.5, float(np.percentile(sub_dists, 95)))
        for local_i, global_i in enumerate(idxs):
            eid = valid_id_order[global_i]
            if nc <= 2:
                knn_norms[eid] = 0.5
            else:
                knn_norms[eid] = float(np.clip((sub_dists[local_i] - d_p10) / (d_p95 - d_p10), 0.0, 1.0))

    merits: dict[str, float] = {}
    uniq_scores: dict[str, float] = {}

    # Pre-compute intrinsic craft & shot family so inferior duplicate takes of the exact same
    # (taxon, shot_family) — e.g. an earlier blurry linear Z-glide superseded by a sharper
    # Focal-Dwell Z-glide of the same Cosmarium — are honestly attenuated as alternates rather
    # than crowding the Top 10 alongside the superior take!
    craft_adj_map: dict[str, float] = {}
    taxon_key_map: dict[str, str] = {}
    shot_fam_map: dict[str, str] = {}
    static_pan_map: dict[str, bool] = {}
    for r in valid_rows:
        eid = str(r["id"])
        tags = tags_map[eid]
        rc = raw_craft_map[eid]
        dur = float(r.get("duration_s") or 0.0)
        org = int(r.get("max_sharp_microbes") or 1)
        smooth = float(r.get("smoothness_score") if r.get("smoothness_score") is not None else 100.0)
        fc_n = int(r.get("frame_count") or 0)
        af_n = int(r.get("active_frames") or 0)
        spd_live = float(r.get("avg_speed_um_s") or 0.0)
        diam_um = float(r.get("equiv_diam_um") or 0.0)
        is_macro_rev = "macro_reveal" in tags
        is_static_pan = bool(is_macro_rev and af_n <= 2 and spd_live <= 0.5)
        static_pan_map[eid] = is_static_pan

        is_sharp_giant_flyby_clip = ("giant_flyby" in tags) and (rc >= 72.0)
        is_crisp_fast_tripod = (
            (not is_macro_rev)
            and (rc >= 88.0)
            and (spd_live >= 18.0)
            and ("cinema_tripod_fixed" in tags)
        )
        if dur < 2.8:
            dur_adj = 0.0 if is_sharp_giant_flyby_clip else -6.0
        elif dur < 4.5:
            dur_adj = (
                0.0
                if is_sharp_giant_flyby_clip
                else (-0.8 if (is_crisp_fast_tripod and dur >= 3.6) else -2.2)
            )
        elif dur < 7.0:
            dur_adj = (dur - 4.5) * 1.0
            if is_crisp_fast_tripod:
                dur_adj = max(dur_adj, 2.2)
        elif dur <= 12.0:
            dur_adj = 2.5 + (dur - 7.0) * 0.30
        else:
            dur_adj = 4.0 + min(0.8, (dur - 12.0) * 0.06)
        if is_static_pan:
            dur_adj = min(dur_adj, 1.0)

        is_native_hd = ("1080p" in tags or "full360_darkfield" in tags) and ("cinema_macro" not in tags)
        res_adj = 2.5 if is_native_hd else (-5.0 if "cinema_macro" in tags else -1.0)

        # Static camera pans never outrank genuine live motile microbes on craft alone
        if is_static_pan:
            macro_craft_adj = -3.8 if rc >= 83.5 else -5.8
        elif is_macro_rev and rc < 82.0:
            macro_craft_adj = -2.5
        else:
            macro_craft_adj = 0.0

        # Reward active living motion & cleanly resolved large organisms
        act_ratio = (af_n / float(fc_n)) if fc_n >= 20 else (0.5 if spd_live >= 10.0 else 0.0)
        live_motion_adj = 0.0
        if not is_macro_rev:
            if (act_ratio >= 0.25 and spd_live >= 12.0) or (
                act_ratio >= 0.20 and diam_um >= 24.0 and spd_live >= 3.5
            ):
                live_motion_adj += 1.6
            if diam_um >= 24.0 and rc >= 84.0 and (act_ratio >= 0.12 or spd_live >= 4.0):
                live_motion_adj += min(2.8, (diam_um - 20.0) * 0.16)

        multi_adj = min(3.0, 1.0 * max(0, org - 1))
        # Penalize near-static live recordings (<10% active frames & <4.5 um/s drift) so slow
        # empty-water drifts don't outscore lively swimmers, rotifers, or colonial algae!
        sluggish_adj = (
            -5.5
            if ((not is_macro_rev) and fc_n >= 40 and af_n > 0 and (af_n / float(fc_n)) < 0.10 and 0.0 < spd_live < 4.5)
            else 0.0
        )
        craft_adj_map[eid] = float(
            np.clip(
                rc * 0.95 + dur_adj + res_adj + macro_craft_adj + live_motion_adj + multi_adj + sluggish_adj,
                15.0,
                99.5,
            )
        )
        taxon_key_map[eid] = normalize_taxon_key(r.get("taxon_label"))
        if "z_glide" in tags:
            shot_fam_map[eid] = "z_glide"
        elif "slow_pan" in tags:
            shot_fam_map[eid] = "slow_pan"
        elif is_macro_rev:
            shot_fam_map[eid] = "macro_reveal"
        else:
            shot_fam_map[eid] = "live"

    # Rank takes within each (taxon, shot_family), scoping live takes to 20-minute episodes so distinct
    # living encounters hours or days apart are not penalized as duplicate takes of the same clip!
    ts_map = {str(r["id"]): _parse_iso_ts(r.get("started_at")) for r in valid_rows}
    by_taxon_shot: dict[tuple[str, str, int], list[str]] = defaultdict(list)
    by_taxon_all: dict[str, list[str]] = defaultdict(list)
    by_live_taxon: dict[str, list[str]] = defaultdict(list)
    for r in valid_rows:
        eid = str(r["id"])
        nt = taxon_key_map[eid]
        if nt not in ("", "unclassified", "unknown") and nt not in GENERIC_TAXA:
            sf = shot_fam_map[eid]
            if sf != "live":
                by_taxon_shot[(nt, sf, 0)].append(eid)
            else:
                by_live_taxon[nt].append(eid)
            by_taxon_all[nt].append(eid)

    for nt, eids in by_live_taxon.items():
        eids.sort(key=lambda x: ts_map[x])
        ep_idx = 0
        last_t = -1e18
        for eid in eids:
            t_cur = ts_map[eid]
            if last_t > 0.0 and t_cur > 0.0 and (t_cur - last_t) > 1200.0:
                ep_idx += 1
            by_taxon_shot[(nt, "live", ep_idx)].append(eid)
            if t_cur > 0.0:
                last_t = t_cur

    dup_shot_rank: dict[str, int] = {}
    dup_shot_best_craft: dict[str, float] = {}
    for _key_ts, eids in by_taxon_shot.items():
        eids.sort(
            key=lambda x: (craft_adj_map[x], float(sigs[x].get("fg_frac", 0.0)), float(sigs[x].get("edge", 0.0))),
            reverse=True,
        )
        best_c = craft_adj_map[eids[0]]
        for rank_i, eid in enumerate(eids):
            dup_shot_rank[eid] = rank_i
            dup_shot_best_craft[eid] = best_c

    dup_taxon_rank: dict[str, int] = {}
    for nt, eids in by_taxon_all.items():
        eids.sort(key=lambda x: craft_adj_map[x], reverse=True)
        for rank_i, eid in enumerate(eids):
            dup_taxon_rank[eid] = rank_i

    for r in rows:
        eid = str(r["id"])
        tags = tags_map[eid]
        rc = raw_craft_map[eid]
        dur = float(r.get("duration_s") or 0.0)
        org = int(r.get("max_sharp_microbes") or 1)
        inter = int(r.get("interaction_events") or 0)
        smooth = float(r.get("smoothness_score") if r.get("smoothness_score") is not None else 100.0)
        spd_live = float(r.get("avg_speed_um_s") or 0.0)

        if eid not in valid_ids:
            uniq_scores[eid] = 10.0
            continue

        is_static_pan = static_pan_map.get(eid, False)
        craft_adj = craft_adj_map[eid]
        nt = taxon_key_map[eid]
        s_rank = dup_shot_rank.get(eid, 0)
        t_rank = dup_taxon_rank.get(eid, 0)
        # Inferior duplicate take of the EXACT same (rare taxon, shot_family/episode): attenuate redundancy honestly
        if s_rank >= 1:
            craft_gap = max(0.0, dup_shot_best_craft.get(eid, craft_adj) - craft_adj)
            craft_adj = max(15.0, craft_adj - (3.5 + min(4.0, craft_gap * 0.6)))
        same_shot_mult = 1.0 if s_rank == 0 else (0.58 if s_rank == 1 else 0.42)
        same_taxon_mult = 1.0 if t_rank == 0 else (0.94 if t_rank == 1 else (0.86 if t_rank == 2 else 0.78))

        # A. Distinct-sighting Taxon Rarity (0-32 pts)
        if nt in ("", "unclassified", "unknown"):
            taxon_pts = 4.0
        else:
            cnt = taxon_sightings[nt]
            denom_n = max(float(total_sightings), 12.0)
            idf = math.log((denom_n + 1.5) / (cnt + 0.5)) / math.log(denom_n + 1.5)
            if nt in GENERIC_TAXA:
                idf *= 0.55 if nt == "algal_cyst_reef" else 0.62
            taxon_pts = 32.0 * float(np.clip(idf, 0.0, 1.0)) * min(same_shot_mult, same_taxon_mult)

        # B. Visual + Kinematic k-NN Novelty (0-28 pts)
        knn_norm = knn_norms.get(eid, 0.5)
        knn_pts = 28.0 * (knn_norm ** 0.85) * (0.70 if s_rank >= 1 else 1.0) * (0.52 if is_static_pan else 1.0)

        # C. Corpus-Rarity-Weighted Biological & Behavioral Events (0-34 pts)
        bio_s_sum = 0.0
        bio_ab_sum = 0.0
        denom_tags = max(float(n_valid), 12.0)
        for tag, wt in TIER_S_TAGS.items():
            if tag in tags:
                tc = max(1, tag_counts[tag])
                t_idf = math.log((denom_tags + 2.0) / (tc + 0.5)) / math.log(denom_tags + 2.0)
                bio_s_sum += wt * (0.45 + 0.55 * t_idf)
        if (not is_static_pan) and ("colonial_algae" in tags) and ("3d_tumbling" in tags) and spd_live >= 8.0:
            bio_s_sum += 0.65
        for tag, wt in (*TIER_A_TAGS.items(), *TIER_B_TAGS.items()):
            if tag in tags:
                eff_wt = wt
                if is_static_pan and tag in ("colonial_algae", "multi_species_oasis", "multi_organism"):
                    eff_wt *= 0.30
                tc = max(1, tag_counts[tag])
                t_idf = math.log((denom_tags + 2.0) / (tc + 0.5)) / math.log(denom_tags + 2.0)
                bio_ab_sum += eff_wt * (0.45 + 0.55 * t_idf)
        if inter > 0:
            bio_ab_sum += min(0.55, 0.22 * inter)
        if org >= 3:
            bio_ab_sum += min(0.35, 0.12 * (org - 2))
        ab_pts = 20.5 * (1.0 - math.exp(-1.05 * bio_ab_sum))
        s_bonus = 14.0 * (1.0 - math.exp(-1.25 * bio_s_sum))
        bio_pts = min(34.0, ab_pts + s_bonus) * (0.72 if s_rank >= 1 else 1.0)

        # D. Documentary Arc, Smooth Follow & Action Coverage (0-10 pts)
        arc_pts = 6.0 * float(np.clip((dur - 2.5) / 6.0, 0.0, 1.0))
        if (not is_static_pan) and rc >= 88.0 and spd_live >= 18.0 and dur >= 4.0 and ("cinema_tripod_fixed" in tags):
            arc_pts = max(arc_pts, 4.2)
        if is_static_pan:
            arc_pts *= 0.50
            follow_pts = 1.0 if (smooth >= 90.0 and rc >= 83.5 and s_rank == 0) else 0.0
        elif ("story_follow" in tags or "high_speed_chase" in tags) and smooth >= 82.0:
            follow_pts = 4.0
        elif org >= 2 and dur >= 4.2:
            follow_pts = 2.5
        elif ("cilia_or_flagella_visible" in tags or "active_maneuvers" in tags) and dur >= 8.0 and smooth >= 90.0:
            follow_pts = 2.5
        else:
            follow_pts = 0.0
        doc_pts = min(10.0, arc_pts + follow_pts)

        uniq = float(np.clip(taxon_pts + knn_pts + bio_pts + doc_pts, 0.0, 100.0))
        uniq_scores[eid] = uniq

        # Craft-gated composite merit: mediocre/low-craft or sparse empty-water clips cannot leapfrog crisp masterpieces via rarity alone
        craft_gate = float(np.clip((craft_adj - 35.0) / 56.0, 0.12, 1.0)) ** 1.45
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

    # Anchor top_cap to how far the top masterpieces rise above the routine median (p50 -> p75),
    # NOT above p90, so adding multiple genuine masterpieces never drags the #1 score downward!
    base_spread = max(4.0, p75 - p50)
    lead_z = (m_max - p50) / base_spread
    top_cap = float(np.clip(93.5 + 1.90 * min(3.2, max(0.0, lead_z - 1.1)), 93.5, 99.2))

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
