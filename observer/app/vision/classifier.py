"""Fast real-time brightfield microbe morphotype classifier & session diversity tracker.

Computes lightweight biophysical features (size in um, elongation/aspect ratio, speed,
path straightness/sinuosity) per confirmed track (<0.2 ms/track) to assign an honest,
transparent morphotype label + confidence for the live HUD and documentary metadata.
Supports instant override from VLM / BioCLIP / user species annotations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class TaxonGuess:
    label: str
    confidence: float
    group: str  # coarse diversity bucket: ciliate | flagellate | amoeba | worm | rotifer | diatom | microbe


def classify_track_morphology(
    equiv_diam_um: float,
    bbox_w_px: int,
    bbox_h_px: int,
    speed_um_s: float,
    net_disp_um: float,
    total_travel_um: float,
    um_per_px: float,
    override_label: Optional[str] = None,
) -> TaxonGuess:
    """Classify a tracked brightfield organism into a descriptive morphotype + confidence."""
    if override_label and override_label.strip():
        clean = override_label.strip()[:36]
        return TaxonGuess(label=clean, confidence=0.95, group=clean.lower().split()[0])

    w_um = max(1.0, float(bbox_w_px) * um_per_px)
    h_um = max(1.0, float(bbox_h_px) * um_per_px)
    major_um = max(w_um, h_um)
    minor_um = min(w_um, h_um)
    aspect = major_um / max(1.0, minor_um)
    straightness = (net_disp_um / max(1.0, total_travel_um)) if total_travel_um >= 8.0 else 0.5

    # 1. Long worm-like / nematode / Spirostomum-like (high aspect & large major axis)
    if aspect >= 3.2 and major_um >= 75.0:
        if speed_um_s >= 22.0:
            return TaxonGuess("Nematode / Worm-like", 0.80, "worm")
        return TaxonGuess("Elongate Ciliate", 0.76, "elongate_ciliate")

    # 2. Large ciliate / Paramecium-like / Stentor / Rotifer
    # Catch flexing/browsing rotifers under -7 EV darkfield (36+ um core or 72+ um length, elongated 1.75x+, sinuous 6-42 um/s)
    if (
        (equiv_diam_um >= 36.0 or major_um >= 72.0)
        and aspect >= 1.75
        and 6.0 <= speed_um_s <= 42.0
        and straightness < 0.78
    ):
        return TaxonGuess("Rotifer / Grazer", 0.76, "rotifer")
    if equiv_diam_um >= 55.0 or major_um >= 95.0:
        if speed_um_s >= 35.0 and aspect >= 1.65:
            return TaxonGuess("Paramecium-like", 0.82, "paramecium")
        if speed_um_s < 12.0 and straightness < 0.45:
            if net_disp_um >= 8.0 and (total_travel_um < 120.0 or straightness >= 0.12):
                return TaxonGuess("Amoeba / Crawler", 0.74, "amoeba")
            return TaxonGuess("Micro-Organism", 0.60, "microbe")
        if speed_um_s >= 14.0:
            if total_travel_um >= 150.0 and straightness < 0.10:
                return TaxonGuess("Micro-Organism", 0.60, "microbe")
            return TaxonGuess("Large Ciliate", 0.78, "large_ciliate")
        return TaxonGuess("Rotifer / Grazer", 0.72, "rotifer")

    # 3. Medium oval/fast ciliates (22 - 55 um — classic terrarium ciliates!)
    if equiv_diam_um >= 20.0:
        if speed_um_s >= 65.0:
            return TaxonGuess("Fast Ciliate", 0.84, "fast_ciliate")
        if speed_um_s >= 18.0:
            if aspect >= 2.0 and straightness >= 0.70:
                return TaxonGuess("Spindle Ciliate", 0.77, "spindle_ciliate")
            return TaxonGuess("Oval Ciliate", 0.81, "oval_ciliate")
        if aspect >= 2.6 and speed_um_s >= 3.0 and straightness >= 0.65:
            return TaxonGuess("Diatom / Glider", 0.73, "diatom")
        if speed_um_s < 10.0 and total_travel_um >= 12.0:
            if net_disp_um >= 8.0 and (total_travel_um < 90.0 or straightness >= 0.12):
                return TaxonGuess("Amoeba / Grazer", 0.71, "amoeba")
            return TaxonGuess("Micro-Organism", 0.60, "microbe")
        return TaxonGuess("Ciliate", 0.72, "oval_ciliate")

    # 4. Small agile flagellates / micro-ciliates (< 20 um)
    if speed_um_s >= 30.0:
        return TaxonGuess("Agile Flagellate", 0.79, "flagellate")
    if speed_um_s >= 8.0:
        return TaxonGuess("Micro-Flagellate", 0.72, "flagellate")
    return TaxonGuess("Micro-Organism", 0.60, "microbe")


class SpeciesDiversityTracker:
    """Tracks observed & recorded morphotypes across the session to prioritize novel species."""

    def __init__(self) -> None:
        self._seen_counts: dict[str, int] = {}
        self._recorded_counts: dict[str, int] = {}
        self._seen_track_ids: set[int] = set()

    def record_observation(self, track_id: int, guess: TaxonGuess) -> None:
        if track_id in self._seen_track_ids:
            return
        self._seen_track_ids.add(track_id)
        if len(self._seen_track_ids) > 2000:
            self._seen_track_ids.clear()
        self._seen_counts[guess.label] = self._seen_counts.get(guess.label, 0) + 1

    def record_saved_clip(self, label: str) -> None:
        if label:
            self._recorded_counts[label] = self._recorded_counts.get(label, 0) + 1

    def novelty_bonus(self, guess: TaxonGuess) -> float:
        """Higher priority bonus for organisms we haven't filmed yet this session!"""
        n_rec = self._recorded_counts.get(guess.label, 0)
        if n_rec == 0:
            # Never-before-filmed morphotype gets a big documentary diversity boost!
            return 115.0 if guess.group != "microbe" else 35.0
        if n_rec == 1:
            return 45.0
        return max(0.0, 20.0 - 8.0 * (n_rec - 1))

    def summary_items(self, limit: int = 4) -> list[tuple[str, int, int]]:
        """Return top (label, seen_count, recorded_count) sorted by recorded then seen."""
        items = [
            (lbl, cnt, self._recorded_counts.get(lbl, 0))
            for lbl, cnt in self._seen_counts.items()
        ]
        items.sort(key=lambda it: (it[2], it[1]), reverse=True)
        return items[:limit]

    def reset_for_new_sample(self) -> None:
        """Called after Clear Slide pumping: keeps recorded_counts so we still hunt novel species,
        while refreshing active seen_track_ids for the fresh water sample."""
        self._seen_track_ids.clear()
