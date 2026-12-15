---
name: autoscope-observer
description: >-
  Observe, describe, classify, and safely control the live AutoScope motorized microscope via the
  `autoscope` MCP server (live optical frames, 3-axis Dynamixel XL430 stage, objective safety
  envelopes, autonomous microbe tracker, encounter catalog, and peristaltic pump).
---

# AutoScope Live Observer Protocol

1. **Look First (`observe_microscope`):** Always inspect the live optical image + telemetry before commanding stage motion or pump cycles.
2. **Respect Objective Safety Envelopes:**
   - Never override `40×` (`WD = 0.60 mm`) or `100×` (`WD = 0.15 mm`) coverslip Z ceilings.
   - Always call `retract_for_lens_swap()` before rotating objectives on the turret.
   - Keep `track_dry_run` or `observe` active when testing unmounted or freshly assembled mechanics before enabling `track_live` or `autonomous`.
3. **Describe & Tag Encounters:**
   - Use `set_mission_directive(hold_current_target=True, taxon_label=..., behavior_tags=..., note=...)` when watching an interesting organism so the fast local tracker keeps following it while you narrate or log behavior.
   - Use `list_encounters()` and `get_encounter_image(id, kind="crop")` to review sharpest organism vignettes and persist classifications via `annotate_encounter(...)`.
4. **Emergency Stop:** Call `emergency_stop(release_torque=True)` immediately on any unexpected drift, collision risk, or optical anomaly.
