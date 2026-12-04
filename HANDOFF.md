# AutoScope — Project Context & Agent Handoff

Use this file to bootstrap a fresh chat or a second computer with full context on the motorized microscope CAD project.

---

## 1. Project Goal
Motorize 4 axes of a laboratory microscope (**Stage X**, **Stage Y**, **Focus**, and **Objective Turret**) using **4× Robotis Dynamixel XL430-W250-T** servos, 3D-printed **arcuate herringbone gears**, **flat-bed zero-support brackets**, and **split clamps** (`>= 2.0 mm` preload gap) that adapt parametrically if host microscope dimensions change.

---

## 2. Authoritative Files & Repos
- **This repo (`AutoScope`)**: `https://github.com/GoldenSpamfish/AutoScope`
  - **Master parametric CAD**: `cad/microscope_motorized_master.sc` (17 components, 217 sketches)
  - **Synced assembly**: `cad/asm_microscope_motorized.sc`
  - **Other standalone CAD**: `cad/Ball Jar Pump Lid.sc`, `cad/Pumped Slide.sc`, `cad/Pumped Slide 2x2.sc`
  - **Workspace agent rules & skills**: `.agents/rules/antigravity-cad.md`, `.agents/skills/solidcraft-cad-engineering/SKILL.md`, `.agents/skills/solidcraft-bottom-up/SKILL.md`
  - **Camera / dashboard app**: `observer/`
- **CAD Tooling repo (`Antigravity-CAD`)**: `https://github.com/GoldenSpamfish/Antigravity-CAD`
  - Install once per machine: `pip install -e ./Antigravity-CAD` (requires SolidCraft `0.52.0+` / `solidcraft-cli`).

---

## 3. Current Verified Baseline (`cad/microscope_motorized_master.sc`)
All quality gates currently **PASS**:
- **Rebuild & Collisions**: `0` eval errors (`microscope_motorized_master.sc` & `asm_microscope_motorized.sc`), `0` B-rep interferences.
- **Sketch & Associativity Hygiene (`sketch_audit`)**: `217/217` PASS — `0` `bad_fix` points, `0` `DOF != 0` sketches, `0` `root_sketches`, `0` axis-aligned custom planes, `0` world-origin dimensions across all 11 motorized components.
- **Fastener Mate Continuity (`mate_check`)**: `13/13` interfaces PASS across all 10 printed motorized parts:
  - All 4 XL430 servos (`XL430_W250_T`, `XL430_W250_T (2)`, `XL430_W250_T (3)`, `XL430_Import: XL430_W250_T`) are oriented with their **powered Ø19 mm output horns** facing their pinions.
  - All 4 pinions (`P2_XY_PinionY`, `P2_XY_PinionX`, `P2_Focus_Pinion`, `P2_Turret_ObjPinion_10T`) seat **`0.00 mm` flush** onto the powered horn faces with center screw clearance + 4× horn bolt holes.
  - All servo case mounts (`P2_XY_ServoY_Mount`, `P2_XY_ServoX_Wing`, `P2_Turret_Servo_Deck`) and adjustment slots (`P2_XY_OpenDeck_Carrier`, `P2_Turret_CArm_Clamp_Right`) verified flush + coaxial.
  - Split clamps (`P2_Focus_OpenLPlate_Left ↔ P2_Focus_Collar_Right` at `2.20 mm`, `P2_Turret_CArm_Clamp_Right ↔ P2_Turret_CArm_Clamp_Left` at `2.00 mm`) verified coaxial.
- **Parametric Adaptation (`adapt_check`)**: Sweeping `base_spine_width = 36 mm, 32 mm` passes with `0` rebuild errors, preserved `2.000 mm` clamp split gap, `0.000 mm` deck mate gap, and `0.000 mm` turret pinion drift.

---

## 4. Non-Negotiable Engineering Rules (Enforced by `.agents/rules/antigravity-cad.md`)
1. **Read `.agents/skills/solidcraft-cad-engineering/SKILL.md`** before creating or modifying any `.sc` geometry.
2. **Respect human GUI edits**: Run `python -m antigravity_cad.collab status <file.sc>` before modifying any `.sc` file; always patch incrementally (`in_file=target`), never overwrite from scratch.
3. **Zero-support flat-bed printability**: Split compound-angle mechanisms at flat orthogonal bolted faces; keep flat print-bed faces sharp (un-chamfered).
4. **Clean subtractive bracing & continuous fillets**: Extrude one unified outer envelope and carve pockets subtractively with pre-rounded 2D corners; use `corner="rolling"` interior fillets and `tangent_chain=True` exterior chamfers; never stick separate ribs onto skewed planes.
5. **Zero hardcoded coordinates on new/motorized parts**: Use `antigravity_cad.sc_client` associative helpers (`face_ref`, `project_refs`, `concentric_circle_cmds`, `hex_pocket_on_circle_cmds`, `slot_on_circle_cmds`, `rounded_polygon_cmds`).
6. **Run the verification gate before declaring work done**:
   ```bash
   python -m antigravity_cad.sketch_audit cad/microscope_motorized_master.sc --allow-compound-custom-planes
   python -m antigravity_cad.dfm_lint cad/microscope_motorized_master.sc --exclude-bodies Microscope_Frame
   python -m antigravity_cad.mate_check cad/microscope_motorized_master.sc --bodies P2_XY_PinionY P2_XY_PinionX P2_Focus_Pinion P2_Turret_ObjPinion_10T P2_Focus_OpenLPlate_Left P2_XY_ServoY_Mount P2_XY_ServoX_Wing P2_Turret_Servo_Deck P2_Turret_CArm_Clamp_Right P2_Turret_CArm_Clamp_Left
   python -m antigravity_cad.adapt_check cad/microscope_motorized_master.sc --param "base_spine_width=36 mm,32 mm" --keep-components Microscope_Frame Turret_CArm_Clamp_Right Turret_CArm_Clamp_Left Turret_Servo_Deck Turret_ObjPinion_10T --assert-fixed P2_Turret_ObjPinion_10T --check-gap "P2_Turret_CArm_Clamp_Right:x_min-P2_Turret_CArm_Clamp_Left:x_max=2.0:0.05"
   ```
7. **Native GPU visuals only**: Render all screenshots via `antigravity_cad.sc_client.snapshot_cad(...)` (`--quality ultra`) and visually inspect every PNG before replying. Never export STEP/STL/3MF unless explicitly requested.

---

## 5. Git Workflow (Multi-Machine Collaboration)
- `.sc` files are binary and tracked via **Git LFS** — avoid simultaneous edits to the same `.sc` file.
- Start of session: `git pull`
- End of session: `git add -A && git commit -m "<summary>" && git push`
