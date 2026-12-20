---
trigger: model_decision
description: >-
  Apply whenever slicing, exporting, configuring supports/brims, or sending 3D prints to the
  Bambu Lab H2D (or any FDM printer) for AutoScope parts. Enforces multi-material support
  interfaces, no full brims (targeted brim ears only), camera bed-clear verification, and
  H2D LAN/eMMC printing settings.
---

# AutoScope 3D Printing Rules (Bambu Lab H2D)

1. **Multi-Material Support Interface ONLY (MANDATORY Whenever Available & Needed):**
   - Whenever a part genuinely requires supports and a compatible breakaway/dissolvable support interface filament is loaded on the second nozzle (e.g., **Generic HIPS** on External Spool `254` / Left nozzle `N1` when printing **PolyLite ASA** from AMS Unit 0 Slot 0 / Right nozzle `N0`), **ALWAYS use it ONLY for the support interface** (`support_interface_filament: "2"`, `support_filament: "1"` / primary build material for the support base — **NEVER** print the entire support structure out of HIPS!) with `0 mm` top/bottom Z-distance and `2` solid interface layers (`support_interface_spacing: "0"`) for clean-break separation without wasting HIPS or adding unnecessary tool swaps.
   - Still design parts for **zero-support flat-bed printability first** (per `solidcraft-cad-engineering`); only invoke supports when functionally required (e.g., horizontal deflection slots or captive overhangs).
   - When dual-nozzle support interface is enabled on the H2D, map both nozzles explicitly in `ams_mapping` / `ams_mapping2` (`N0` = AMS Slot 0 ASA, `N1` = External Spool `254` HIPS) and verify both extruders + `M141 S60` active chamber heating in the sliced G-code before uploading.

2. **No Full Brims (Use Targeted Brim Ears Only If Needed):**
   - Default to `brim_type: "no_brim"` for H2D ASA prints (the H2D's `60°C` heated chamber + `100°C` Textured PEI plate holds parts cleanly without full skirts/brims).
   - If a tall/narrow or sharp-cornered part genuinely risks warping, use specifically placed **brim ears / mouse ears** on the vulnerable corners rather than a full perimeter brim.

3. **Camera Bed-Clear Verification Before Every Print:**
   - Always check the live H2D chamber camera (`agcad-bambu camera`) to verify the build plate is physically clear before starting a print, unless the user explicitly confirms the bed is clear (e.g., chamber lights turned off).

4. **Bambu Lab H2D LAN-Only Printing Protocol (`sdcard: False`):**
   - Upload `.gcode.3mf` directly to `"emmc"` via TLS port `6000` (`BambuTunnelLocal`) when no USB flash drive is mounted (`sdcard: False`), and start via MQTT `project_file` with `url: "brtc://emmc/<name>"`, `md5: "from_sd_card"`.
   - Always merge all 6 sibling `Bambu Lab H2D 0.4 nozzle template *.json` files into `machine.json`, set `activate_chamber_temp_control = ["1"]` and `support_chamber_temp_control = "1"`, and verify `printer_model_id="O1D"` in `Metadata/slice_info.config` + `M141 S60` / `M190 S100` in `Metadata/plate_1.gcode`.
