# AutoScope — Project Context & Agent Handoff

Use this file to bootstrap a fresh chat or a new computer with full context on both the **motorized microscope** and the **microfluidic pumped slides** + **direct Bambu Lab P1S LAN printing** workflow.

---

## 1. Project Goals
1. **Motorized 4-Axis Microscope:** Motorize **Stage X**, **Stage Y**, **Focus**, and **Objective Turret** using **4× Robotis Dynamixel XL430-W250-T** servos, 3D-printed **arcuate herringbone gears**, **flat-bed zero-support brackets**, and **split clamps** (`>= 2.0 mm` preload gap) that adapt parametrically if host microscope dimensions change.
2. **Microfluidic Pumped Slides (1×3" & 2×2"):** Zero-leak, zero-support, PolyLite ASA clamped microfluidic flow-cell slides with hand-cut silicone gaskets and aggressive barbed tubing fittings (`3.0 mm` ID / `5.0 mm` OD silicone tubing) that clear the microscope's `22.5°`-tilted 4-objective carousel (`4× / 10× / 40× / 100×`).

---

## 2. Authoritative Files & Repos
- **This repo (`AutoScope`)**: `https://github.com/GoldenSpamfish/AutoScope`
  - **Motorized microscope master CAD**: `cad/microscope_motorized_master.sc` (17 components, 217 sketches) & `cad/asm_microscope_motorized.sc`
  - **1×3" Pumped Slide (bench-verified leak-free)**: `cad/Pumped Slide.sc`
  - **2×2" Pumped Slide (V4 Leak-Proof & Glass-Safe Billet)**: `cad/Pumped Slide 2x2.sc`
  - **Inline Silicone Tube Joiner (V2 aggressive barbs)**: `cad/Silicone Tube Joiner.sc`
  - **Other standalone CAD**: `cad/Ball Jar Pump Lid.sc`
  - **CAD build/patch/slice scripts**: `scripts/` (note: `.sc` files are the Single Source of Truth; several scripts in `scripts/` use Windows paths from the original workstation — update `ROOT` if re-running on another machine)
  - **Workspace agent rules & skills**: `.agents/rules/antigravity-cad.md`, `.agents/skills/solidcraft-cad-engineering/SKILL.md`, `.agents/skills/solidcraft-bottom-up/SKILL.md`
  - **Camera / dashboard app**: `observer/`
- **CAD & Verification Suite (`VeriMent`, supersedes standalone `Antigravity-CAD`)**: `https://github.com/GoldenSpamfish/VeriMent`
  - Provides `antigravity_cad` (`sc_client`, `sketch_audit`, `dfm_lint`, `mate_check`, `adapt_check`, `collab`, `bambu_print`) and multi-domain verification CLIs (`env-grade`, `env-reqs`, `env-tolerance`).
  - Requires **64-bit Python 3.12+** (do **not** use 32-bit Python — `scipy` lacks `win32` wheels), **SolidCraft `0.55.0+`** (`solidcraft-cli`), and **Bambu Studio** (for CLI slicing).

---

## 3. Current Verified Baseline — Motorized Microscope (`cad/microscope_motorized_master.sc`)
All quality gates **PASS**:
- **Rebuild & Collisions**: `0` eval errors (`microscope_motorized_master.sc` & `asm_microscope_motorized.sc`), `0` B-rep interferences.
- **Sketch & Associativity Hygiene (`sketch_audit`)**: `217/217` PASS — `0` `bad_fix` points, `0` `DOF != 0` sketches, `0` `root_sketches`, `0` axis-aligned custom planes, `0` world-origin dimensions across all 11 motorized components.
- **Fastener Mate Continuity (`mate_check`)**: `13/13` interfaces PASS across all 10 printed motorized parts (all 4 XL430 powered Ø19 mm horns seated `0.00 mm` flush to pinions; split clamps at `2.20 mm` / `2.00 mm`).
- **Parametric Adaptation (`adapt_check`)**: Sweeping `base_spine_width = 36 mm, 32 mm` passes with `0` rebuild errors, `0.000 mm` deck mate gap, and `0.000 mm` turret pinion drift.
- **Turret Kinematics (from `scripts/sc_native_frame.py`):** `22.5°`-tilted revolving carousel centered at `(0, -8.5, 204.5)` with `Obj40x` (`L = 45.5 mm`, `WD = 0.6 mm`), `Obj100x` (`L = 46–47 mm`), `Obj10x` (`L = 38 mm`), `Obj4x` (`L = 31 mm`).

---

## 4. Current Verified Baseline — Microfluidic Pumped Slides & Fittings

### Physical Hardware & Materials
- **Tubing:** `3.0 mm` ID / `5.0 mm` OD silicone tubing.
- **2×2" Glasses (McMaster-Carr):**
  - Top coverslip: **Corning Willow Glass**, `0.008"` (`0.2032 mm`), `2" × 2"` (`50.80 × 50.80 mm`) — flexible borosilicate, high bulk strength (`200+ MPa`) but cut edges fracture around `~80–150 MPa` if bent over wide unsupported gaps.
  - Bottom slide: **Quartz Glass Sheet**, `1/16"` (`1.5875 mm`), `2" × 2"` (`50.80 × 50.80 mm`).
- **Silicone Gaskets (hand-cut by user with printed ASA cutting guides):**
  - `Bottom_Gasket` & `Middle_Gasket`: `0.50 mm` silicone sheet (straight-cut only — zero curves).
  - `Top_Gasket`: **`1.50 mm` Shore 20A** ultra-soft silicone sheet (Amazon Siliconlms `B0H6TSFMYY`), shaped to sit strictly **inside all M3 bolt standoffs** (zero bolt holes to punch; the M3 standoffs act as an alignment fence).

### File-by-File Status
1. **`cad/Pumped Slide.sc` (1×3" Slide) — BENCH-VERIFIED LEAK-FREE**
   - `+0.35 mm` raised glass seat, `0.20 mm` `Top_SealRidge`, `0.15 mm` `Floor_SealRidge`, straight-cut L-flared `Middle_Gasket` (`8.0 mm` feed mouth), `1.50 mm` Shore 20A plain rectangular `Top_Gasket` (`107.9 × 29.6 mm`, `2.25 mm` 45° window chamfers, `4.5 × 4.5 mm` square ports), and `3.0 × 4.5 mm` wing stiffening ribs on `Top Half`.
2. **`cad/Silicone Tube Joiner.sc` (V2 Aggressive Barbs) — PRINTED & VERIFIED**
   - `0` eval errors, `0` `sketch_audit` offenders, `0.26%` overhang (prints upright support-free with `5 mm` outer brim + `10` concentric solid walls).
   - Dimensions: `29.50 mm` length, `Ø1.80 mm` through-bore (`0.875 mm` min wall), `Ø3.00 mm` tip, **`Ø3.55 mm` shank/valley**, **`Ø4.60 mm` barb peak** (`38.9°` overhang hook — replaced V1 `3.2/4.0 mm` which popped under pressure), `6.8 mm` AF rounded-hex collar.
3. **`cad/Pumped Slide 2x2.sc` (V4 Leak-Proof & Glass-Safe Billet) — PRINTED, PENDING BENCH TEST**
   - **Audit status:** `0` eval errors, `0` new `sketch_audit` offenders, **`0.0%` FDM overhang** on both `Bottom Half` and `Top Half`.
   - **`Top Half` (`5.50 mm` Monolithic Billet Lid):**
     - Uniform `5.50 mm` thick ASA slab (**`11.4×` stiffer** than V1 `2.2 mm` lid, `~0.05 mm` deflection, zero protruding ribs).
     - Sculpted lofted deep funnel (`±21.4 R4` at `0.60 mm` lip → `±29.0 × ±25.8 R6` at `5.50 mm`, `32°` L/R / `48°` F/R) hugging the `22.5°` turret cone: **`+1.13 mm` clear of `40×`** and **`+0.64 mm` clear of `100×`** during a full 360° carousel spin at slide center *(drop Z ~2 mm before switching lenses if shifted `≥ 3 mm` off-center)*.
     - **18 flush `Ø6.00 × 3.20 mm` M3 SHCS counterbores** (`2.30 mm` solid ASA floor → reuses `M3×8` SHCS screws with `5.7 mm` thread engagement; includes 4 new bolts at `(±40.0, ±11.5)` flanking the inlet/outlet shoulders).
     - Aggressive **`3.55 / 4.50 mm`** barbed nozzles (`Ø1.80 mm` bore, `R1.5` base fillets).
   - **`Bottom Half`:**
     - **Glass-safe + high-rim-squeeze Z-stackup:** `Pocket_Floor_Pln` & `GlassSeat_Top_Pln` lowered to **`2.35 mm`** (gives `3.69 mm` cavity over glass → gentle `0.60 mm` squeeze across 3 silicone layers so `0.203 mm` Willow Glass won't crack), while **`+0.75 mm` compression-limiter bolt standoffs** (`Z = 5.2907 → 6.0407 mm`) compress the outer `1.50 mm` Shore 20A `Top_Gasket` by **`50%`** (`0.75 mm`) and the doubled **`+0.40 mm` `Top_SealRidge`** (2 crisp layers) bites **`77%`** (`1.15 mm`) to seal Textured PEI micro-valleys!
     - **`2.00 mm` deep flared diffuser troughs** (`Z = 3.2907 → 5.2907 mm`, `3.29 mm` solid floor) — eliminated the Shore 20A pinch-off back-pressure from V1 (`0.70 mm` deep).
     - **Top-Surface Ironing ON** (`ironing_type: "top"`, `15%` flow) when slicing so `Mating_Top_Pln` is glass-smooth.
   - **Gaskets (`V4`):**
     - `Top_Gasket`: Smooth **`R8.0 mm` curved concave shoulders** at `(±30.6, ±9.6)` (easy to cut with scissors/craft knife; covers 100% of `Top_SealRidge` with `+1.62 mm` extra outer land; clears all 18 bolt standoffs by `≥ 0.50 mm`) + enlarged **`Ø6.0 mm` circular inlet/outlet ports** at `(±50.0, 0.0)`.
     - `Middle_Gasket`: Safe **`4.5 mm` entry mouth** (`Y = ±2.25 mm`, `2.4×` lower glass edge bending stress than V3's `7.0 mm` gap which cracked a Willow Glass slip).
   - **Next step for incoming agent:** Ask Ryan how the V4 2×2 slide bench-tested (leaks, flow resistance, Willow Glass intact, 18-screw clamp feel). If any weeping persists on Textured PEI, either light 400-grit lapping of `Top Half`'s underside / thin silicone grease film, or move to a printed `Ø2.0 mm` silicone O-ring cord groove on `Bottom Half`.

---

## 5. Direct Bambu Lab P1S LAN Printing Workflow
The P1S is configured in **LAN-Only Mode + Developer Mode ON** (bypasses Bambu Cloud `-3120 / HTTP 403` errors) with **External Spool (`ams_mapping=[254]`, `use_ams=False`)** and **Textured PEI Plate** (no smooth PEI plate on hand).

### Print Profile (PolyLite ASA)
- **Printer:** `Bambu Lab P1S 0.4 nozzle` | **Plate:** `Textured PEI Plate` (`curr_bed_type` MUST be set in both machine & process JSONs for Bambu Studio CLI!)
- **Filament:** `PolyLite ASA @BBL X1C` (`260°C` nozzle / `100°C` bed) with **`filament_flow_ratio` bumped to `["1.00", "1.00"]`** *(MUST preserve exact array length matching base preset — a 1-element list crashes Bambu Studio CLI!)*
- **Process:** `0.20mm  Actual` (4 wall loops); add `"ironing_type": "top"`, `"ironing_flow": "15%"` for sealing faces; use `"wall_loops": "10"`, `"brim_type": "outer_only"`, `"brim_width": "5"` for tall narrow upright joiners.
- **Multi-part CLI slicing rule:** Bambu CLI `--arrange 0` overlaps multiple STLs. Always pre-position meshes with `trimesh` (`>= 12 mm` gaps), concatenate into one plate STL, and slice with `--arrange 1 --ensure-on-bed`.
- **Mandatory Bed-Safety Rule:** Always capture and visually inspect the live P1S camera (`bambu_print camera` — already flushes the first 2 stale ESP32 ring-buffer frames via `skip_frames=2`) before sending any MQTT `project_file` command!

---

## 6. New Computer Bootstrap Checklist
1. **Clone repos (with Git LFS):**
   ```bash
   git lfs install
   git clone https://github.com/GoldenSpamfish/AutoScope.git
   git clone https://github.com/GoldenSpamfish/VeriMent.git
   ```
2. **Create 64-bit Python 3.12+ venv & install VeriMent/CAD tooling:**
   ```bash
   cd VeriMent
   uv venv --python 3.12 .venv
   # activate .venv, then install VeriMent + paho-mqtt, trimesh, matplotlib, pillow, scipy, numpy
   ```
3. **Install desktop apps:** SolidCraft (`0.55.0+` with `solidcraft-cli`) and Bambu Studio (with user process preset `0.20mm  Actual` if desired, or standard `0.20mm Strength @BBL X1C`).
4. **Configure P1S LAN credentials (local only — gitignored):**
   - Copy `AutoScope/.env.example` → `AutoScope/.env` and fill in `BAMBU_IP`, `BAMBU_SERIAL`, and `BAMBU_ACCESS_CODE` from the P1S LCD screen (`Settings → WLAN → LAN Only Mode`).
   - Verify connection: `python -m antigravity_cad.bambu_print status` and `camera`.

---

## 7. Non-Negotiable CAD & Git Rules (Enforced by `.agents/rules/antigravity-cad.md`)
1. **Read `.agents/skills/solidcraft-cad-engineering/SKILL.md`** before creating or modifying any `.sc` geometry.
2. **Respect human GUI edits:** Run `python -m antigravity_cad.collab status <file.sc>` before modifying any `.sc` file; always patch incrementally (`in_file=target`), never overwrite from scratch.
3. **Zero-support flat-bed printability & native GPU visuals only:** Render via `sc_client.snapshot_cad(..., quality="ultra")` and visually inspect every PNG before replying.
4. **Git workflow:** `.sc` files are tracked via **Git LFS**; `exports/`, `renders/`, and `.env` are gitignored. Start of session: `git pull`; end of session: `git add -A && git commit -m "<summary>" && git push`.
