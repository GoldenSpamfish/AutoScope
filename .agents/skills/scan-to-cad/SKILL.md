---
name: scan-to-cad
description: >-
  End-to-end multi-agent reverse-engineering workflow from physical photos,
  cutting-mat orthographic shots, LiDAR scans, and caliper ground-truth
  measurements to high-fidelity, parametric, multi-part, realistically colored,
  kinematically mated native Onshape CAD assemblies with visual critic
  verification.
---

# Scan-to-CAD Reverse Engineering Workflow (Onshape Native)

Use this workflow whenever reverse-engineering a physical product or mechanism into a clean, native, parametric, multi-part Onshape CAD assembly from photos, cutting-mat grids, LiDAR/3D scans, and/or caliper measurements.

---

## Pipeline Overview

```mermaid
flowchart LR
    S1["1. Calibrate & Reconcile\n(Homography + Calipers + LiDAR)"]
    S2["2. Master Spec & Wireframe\n(spec.json + Overlay Check)"]
    S3["3. Parallel Native CAD Build\n(Variable Studio + Part Studios)"]
    S4["4. Assembly & Kinematic Mates\n(Rigid Groups + Exact MC Align)"]
    S5["5. Matched-View Critic Loop\n(Photo vs CAD Overlays -> Fixes)"]
    S1 --> S2 --> S3 --> S4 --> S5
    S5 -- "Discrepancies found" --> S3
```

---

## Stage 1: Photo Calibration & Multi-Modal Metrology Reconciliation

Never trust raw pixel measurements from close-up phone photos without compensating for perspective foreshortening, nor raw consumer LiDAR meshes without checking vertical scale drift.

1. **Establish a canonical world coordinate frame** early and freeze it across every spec, script, and sub-assembly:
   - e.g., `Z = 0` tabletop, `X = 0` symmetry plane (`+X` right), `Y = 0` primary functional axis (`-Y` front, `+Y` rear).
2. **Pinhole cutting-mat homography (orthographic side/front photos)**:
   - Level each photo using the cutting-mat grid lines (`scipy.ndimage.rotate`).
   - Fit a planar homography `H` from mat grid intersections (`1 in = 25.4 mm` or `10 mm` squares) to pixel coordinates (target RMS `< 1.0 px`).
   - Recover camera height above the mat (`H_cam`) from known focal equivalent (`f_35mm`) + sensor geometry so features at height `h` above the mat scale accurately by `(H_cam - h) / H_cam` (eliminating close-range perspective inflation!).
3. **Reconcile against caliper ground truth & LiDAR**:
   - Lock hard ground-truth constraints from digital calipers (e.g., base width, knob OD, stage depth, rib pocket width) and verify homography-recovered dimensions agree within `±1.0 mm`.
   - Use 3/4 and close-up flash photos to capture hidden geometry (underside ribs, bevels, switch tilt, graduations, cable jacks, spring clips).

---

## Stage 2: Single-Source-of-Truth `spec.json` & Wireframe Overlay Gate

Before creating a single Onshape feature, commit all reconciled 3D coordinates, angles, radii, and sub-assembly local origins into one structured JSON file (e.g., `scans/analysis/<product>_spec.json`).

1. Record **exact vertex polygons**, **extrude/revolve envelopes**, **draft/tilt angles**, **fillet/chamfer radii**, **multi-part colors**, and **sub-assembly local-to-world offsets**.
2. Generate a **multi-view wireframe projection overlay** directly from `spec.json` onto the leveled reference photos (`side`, `front`, `rear`, `3/4`).
3. Do **not** begin CAD building until the wireframe matches all reference silhouettes within `±1–2 mm` and `±1°`.

---

## Stage 3: Parallel Native Onshape CAD Build (Swarm Pattern)

Split the assembly into independent sub-assemblies (e.g., `Frame & Neck`, `Stage & Underside`, `Focus Knobs`), assigning **one dedicated builder agent per Part Studio + script**, plus **one shared Variable Studio** and **one Assembler/Critic (`verifier`)**.

### Native Feature Tree Rules
- **100% native Onshape features only** (`Sketch`, `Extrude` with `draftAngle` / `startOffset` / `booleanScope`, `Revolve` for spheres/cones/bellows/condensers/objectives/knobs, `Fillet`, `Chamfer`, `OffsetPlane`) — **no monolithic FeatureScript black boxes**.
- **Constraint-first, Origin-anchored, fully-dimensioned sketches (MANDATORY from the start!)**:
  - Every sketch MUST be fully defined (**black** in Onshape UI, `featureStatus == "OK"`, zero `WARNING`/`ERROR`, zero `SKETCH_OVERCONSTRAINED` / `SKETCH_SOLVE_FAILED`) from the very first build — never build coordinate-only "blue" sketches with bare `COINCIDENT` closures!
  - **Origin pinning (verified Onshape v9 wire format)**: Pin a local sketch point (e.g., `circle.center`, `axis.start`, or a construction anchor point `_orig` at `[0, 0]`) to the Origin vertex using a `COINCIDENT` constraint with `localFirst = "<point_ref>"` and **`externalSecond`** (NOT `externalFirst`!) carrying `BTMIndividualQuery-138` with `queryString = 'query = qCreatedBy(makeId("Origin"), EntityType.VERTEX);'`. Works on both standard planes and offset planar faces!
  - **Signed distance & midpoint gotchas (live-verified)**: `HORIZONTAL_DISTANCE` / `VERTICAL_DISTANCE` (`[A, B]` with a positive value `d`) is **signed** (`x(B) - x(A) = +d`, `y(B) - y(A) = +d`) — for negative-coordinate points, pass `[point, "_orig"]` rather than `["_orig", point]` so Onshape never flips the sketch across an axis! Prefer `COINCIDENT(pt, line)` + explicit half-width `DISTANCE` over 2-ref `MIDPOINT` (which can emit a solver `WARNING`).
  - **Editable structural sketches** (base, neck, spine/C-arm, stage plate, rib pockets, carriages, apertures, revolved optical housings, heads, domes, objectives): apply full geometric constraints (`HORIZONTAL`, `VERTICAL`, `PARALLEL`, `PERPENDICULAR`, `TANGENT`, `CONCENTRIC`, `EQUAL`, `MIDPOINT`) + clickable engineering dimensions (`DISTANCE` with `HORIZONTAL`/`VERTICAL`/`MINIMUM`, `DIAMETER`, `RADIUS`, `ANGLE`) anchored to the Origin, using direct numeric dimensions for one-off features and `#variables` only where shared or variant-driven.
  - **High-vertex decorative profiles** (12/14/18-flute knobs, toothed racks, fine pinions): anchor a dimensioned **construction reference OD/root circle or length** (`DIAMETER` linked to `#var` or exact mm) to the Origin, then `FIX` the decorative flute/tooth vertices so the sketch turns cleanly black and solves instantly without 100 overlapping dimensions.
  - **Non-destructive in-place sketch edits**: When refining or adding constraints to an existing sketch, update it in-place via `POST /api/v9/partstudios/.../features/featureid/{sketch_id}` (`H.update_sketch_in_place`) to preserve `featureId`, body IDs, part colors, and Assembly mates — strictly asserting `featureStatus == "OK"` (rejecting `WARNING` and `ERROR`).
- **Parametric Variable Studio (Disciplined Usage Rule)**: Pre-populate a shared Variable Studio (auto-inserted into every Part Studio) **ONLY** for dimensions that genuinely drive design variants (e.g., gear tooth counts, module, ratios, derived center distances) or are repeated across multiple parts/features/mating interfaces (e.g., `#print_clearance`, `#m3_hole_dia`, `#m3_nut_af`, shared mating widths/axes). For **one-off part dimensions**, use **direct clickable numeric dimensions** in the sketch/extrude rather than over-binding single-use variables, so any reader can immediately see and edit what each dimension controls directly in place.
- **Multi-part realistic appearances (vs. Consolidated Reference Geometry)**:
  - In primary reverse-engineered models, keep visually distinct materials as separate solid bodies when rendering appearance fidelity matters.
  - **Reference-geometry consolidation rule (MANDATORY for downstream mods & assemblies!)**: When creating reference geometry imported into modification designs (e.g., base microscope or COTS servo STEP like XL430), **consolidate parts that move rigidly together into ONE single body per kinematic group** (`solid.combine` with `operation: "join", touching: "one_body"`, stripping open sheet bodies) — e.g., 1 `Microscope_Frame`, 1 `Stage_Y_Table`, 1 `Stage_X_Carriage`, 1 body per knob, and 1 single-body `XL430_W250_T` instead of 25–42 loose sub-bodies!
  - **Multi-body Part-Studio style sub-designs**: Organize each functional modification sub-assembly (e.g., `xy_stage_mod.sc`, `focus_mod.sc`) like an Onshape multi-body Part Studio containing the static consolidated reference bodies plus all printable mod bodies modeled together against those shared static references, before assembling them bottom-up into the final kinematic assembly.
  - **Feature-tree & browser folder organization**: Group timeline features by part/stage (`timeline.group`) and browser bodies by role (`browser.group` — e.g., `Reference Geometry`, `<Mod> Printable Parts`, `XL430 Servos`) so navigating complex designs is effortless.
- **Clean mate-face contracts**: Each builder explicitly preserves clean, unfilleted planar or circular mate faces at agreed coordinates and reports body manifests + mate-face deterministic IDs on completion.

### Onshape API Quota Hygiene
- Use a single lean POST helper (`POST /api/v9/partstudios/.../features`) and read `featureState.featureStatus` directly from the POST response (1 API call per feature — avoid extra GET `/features` checks after every feature).
- Use `GET /api/v9/partstudios/.../bodydetails` **once per phase** (instead of per-face FeatureScript eval calls) to query planar faces, edge IDs for fillets/chamfers, body names, and local bounding boxes locally in Python.
- Support targeted `--resume` / incremental updates on builder scripts so Pass 2 → Pass 3 fixes do not waste calls rebuilding unchanged features when avoidable.

---

## Stage 4: Multi-Part Assembly, Rigid Grouping & Zero-Drift Kinematic Mates

1. **Insert every styled solid body explicitly by `part_id`** (`am.add_instance(..., part_id=pid)`) so every body's color and name render faithfully in the Assembly.
2. **Batch-position each sub-assembly** in one `transform_occurrences(..., is_relative=False)` call per sub-assembly.
3. **Rigidly group multi-part sub-assemblies** using native `BTMMateGroup-65` (`featureType: "mateGroup"`, `parameterId: "occurrencesQuery"`, `BTMIndividualOccurrenceQuery-626` with `path: [iid]`) — 1 API call per sub-assembly instead of `N-1` Fastened mates.
4. **Zero-drift kinematic mate alignment**:
   - Create `BTMMateConnector-66` features on the paired mate faces (`flipPrimary=True` on opposing outward normals so axes align cleanly).
   - Call `get_assembly_definition(..., params={"includeMateFeatures": "true", "includeMateConnectors": "true"})` once to read each connector's evaluated `mateConnectorCS` (`origin`, `xAxis`, `yAxis`, `zAxis`).
   - Compute exact world-space origin & axis deltas and update the reference connector in-place so `origin_err == 0.0000 mm`, `dot(x) == 1.0`, and `dot(z) == 1.0` **before** posting `REVOLUTE` / `SLIDER` mates (with physical travel limits). Always URL-encode `feature_id` (`urllib.parse.quote(fid, safe="")`) when updating or deleting Onshape assembly features because base64-like assembly feature IDs frequently contain `/`.
5. **Automated post-mate & constraint audit**:
   - When cleaning an Assembly before re-mating, enumerate existing features via `GET /assemblies/.../features` (NOT `get_assembly_definition`), because `get_assembly_definition` can omit errored/orphan `mateConnector` features.
   - Re-read occurrence transforms and feature statuses across all Part Studios + Assembly after every build/constraint update: assert **ZERO `ERROR` and ZERO `WARNING`** across all features, **100% of sketches** anchored + dimensioned (zero bare-`COINCIDENT` or zero-constraint sketches), **100% valid `#variable` resolution**, `max_pos_err < 0.05 mm`, `max_rot_err < 1e-4`, and positive working clearances across all moving envelopes.
   - Render 2D sketch diagrams via `onshape_mcp.api.sketch_render` (`0` extra shadedviews calls!) on key editable sketches to visually verify constraint/dimension cleanliness before final handoff.

---

## Stage 5: Matched-ViewMatrix Visual Critic Loop

Never judge CAD accuracy from a single generic isometric view.

1. **Compute camera-matched Onshape `viewMatrix` strings** (`right`, `up`, `eye` orthonormal rows from `(azimuth_deg, elevation_deg)`) matching every reference photo:
   - Orthographic Side (`az=90°, el=0°`), Orthographic Front (`az=0°, el=0°`), Elevated Rear (`az=180°, el=16°`), Right-Rear 3/4, Left-Rear 3/4, Underside Bottom 3/4, Head/Detail Close-Up, and Flash Close-Up.
2. **Share high-res renders across full + cropped close-ups** (e.g., crop the Flash close-up from the Front-Right 3/4 hero render) so each verification round consumes only **~7–8 `shadedviews` API calls**.
3. **Generate 3-panel comparison strips** (`[Real Photo | Matched CAD Render | Translucent Cyan-Tinted Overlay]`) and visually inspect **every single panel** directly.
4. **Issue concrete millimeter/degree critique tickets** directly to only the affected builder(s) (referencing exact comparison PNGs, target world coordinates, widths, slopes, fillet radii, and clearance gaps):
   - Check slants/tapers, spherical profiles, overhang contours, step thicknesses, part widths, elevations, clip/lever shapes, colors, and moving-envelope collisions.
5. **Re-assemble, re-render (`pass3`), and re-inspect every panel** until all views pass cleanly with zero geometric discrepancies or collisions.

---

## Stage 6: SolidCraft Bottom-Up Engineering Verification & Clean-Sheet Mod Design Rules

When designing functional 3D-printed mechanical modifications (brackets, clamps, gear drives, enclosures) in **SolidCraft `0.49.1+`** using `.agents/skills/solidcraft-bottom-up/SKILL.md`, enforce this **2-stage design gate** and **4-tool automated verification suite** so structural, printability, fillet, and assembly traps are caught **before** investing in polish or printing.

### A. Mandatory 2-Minute Visual Blockout Gate (Before Details & Fillets!)
Never jump straight from code to deeply nested pockets, counterbores, and partial fillets without first verifying macro structural form!
1. **Build the bare functional blockout FIRST** (~2 minutes): macro structural envelope, load-carrying cross-sections connecting mounts to actuators, clamp jaw clearance gaps, and open servo/fastener access corridors — **no decorative pockets, no chamfers, no exterior fillets yet**.
2. **Render an isolated per-part "Studio Sheet"** (4-view isolated part alone on a grid, just like `Fridge_Bracket.step`, plus a single assembly context iso) and visually inspect it directly:
   - Check that every load path between clamp and actuator has a continuous, deep structural web (never a tiny corner sliver!).
   - Check that every COTS actuator (e.g., Dynamixel XL430) has an unobstructed open-sided insertion channel (never boxed in on 5 faces!).
   - Check that every fastener hole/counterbore sits well inside solid material with `>= 1.5 mm` radial wall (`>= 2.2 mm` for direct-tap M3 `Ø2.8 mm`).
3. **Run fast `sc_dfm_lint.py` + `sc_fea_check.py` on the blockout** to confirm zero thin necks, zero breached holes, rock-solid clamp preload transfer, and `< 0.25 mm` working gear-center deflection BEFORE adding lightening truss pockets and edge dress-up!

### B. Interior-First Fillet & Uniform `0.5 mm` Exterior Chamfer Policy
Inconsistent partial fillets (an `R2.0` round abruptly crashing into a sharp `90°` edge) ruin both aesthetics and stress distribution. Always dress edges in strict order:
1. **Interior concave corners FIRST (structural load paths)**: Fillet ALL concave structural junctions (`R2.0–R5.0 mm` at flange roots, gusset junctions, and pocket floors/corners) BEFORE touching exterior corners. Unfilleted `90°` interior grooves act as FDM delamination stress risers.
2. **Consistent exterior edge breaks SECOND (NO broken partial fillet chains!)**:
   - Either fillet an **entire continuous tangent loop** (`R1.5–R3.0 mm`) around a contour, OR apply a **uniform `0.5 mm` chamfer / small edge break** across ALL remaining exposed exterior edges (excluding the flat print-bed bottom face so bed adhesion stays maximized!).
   - **Hard rule**: Never terminate a cylindrical fillet abruptly into an unfilleted sharp `90°` exterior edge (`sc_dfm_lint.py` flags every such vertex as `[FAIL] INCONSISTENT_PARTIAL_FILLET`).

### C. Mechanical Clamping & Servo-Insertion Design Rules
- **Bolt Preload Seam Gap Rule**: On any 2-piece clamp (vise clamp or 360° split collar), the plastic-to-plastic split seam gap MUST be strictly larger than `2×` the combined clamp-to-microscope radial print clearance (e.g. `>= 1.5–2.0 mm` split gap for `0.25 mm` print clearance). If the seam gap is smaller (e.g. `0.25 mm`), the plastic seam bottoms out first and **short-circuits bolt preload** instead of gripping the microscope!
- **Open Servo Insertion Corridor**: Never enclose a servo on 5 sides with a front horn hole narrower than the servo body — leave at least one full open side or split housing so the servo slides straight in on the workbench without a "ship-in-a-bottle" trap.

### D. Automated SolidCraft Engineering Verification Suite
All 3 specialized physics/DFM/assembly tools are standalone CLIs AND integrated directly into **`scripts/sc_verify_design.py --full-suite`**:

1. **Core 5-Gate B-Rep Verifier (`scripts/sc_verify_design.py`)**:
   - Gate 1 (static B-Rep interference + zero leaked `Ref_*` hygiene), Gate 2 (full multi-axis slew + 8-angle `360°` gear/pinion rotation sweeps), Gate 3 (`40 mm` hex-driver clearance cylinders for all `bench` + `on_microscope` fasteners), Gate 4 (zero-disassembly slide-on paths), Gate 5 (`--param` tooth-count swaps + mass/compactness scorecard).
   - **Unified Full-Suite CLI**:
     ```bash
     python -m scripts.sc_verify_design cad/asm_var_a_compact.sc \
       --manifest scans/analysis/var_a_xy_manifest.json scans/analysis/var_a_focus_manifest.json \
       --context none --full-suite --fea-presets var_a_xy var_a_focus \
       --artifact-dir scans/analysis/var_a_suite --out scans/analysis/var_a_suite_report.json
     ```
2. **Tool 1 — 3D Unilateral Contact & Coulomb Friction Voxel FEA (`scripts/sc_fea_check.py`)**:
   - Vectorized `Hex8` voxel FEM (`E_xy = 2100 MPa`, FDM `E_z = 0.7 * E_xy = 1470 MPa`), real two-stage VDI-2230 bolt preload (`150 N`/M3), compression-only unilateral contact + Coulomb friction (`mu = 0.25`, zero fake gluing!), operating gear mesh forces (`F_t`, `F_sep`) + `10 N` lateral bump load.
   - Reports gear center-distance deflection `dC_mm`, `u_max`, `VM_max` / `VM_p99`, `Z_peel_p99`, `N_rigid` vs inter-body seam short-circuit `InterBody_N`, contact retention %, friction slip SF, top 5 `(x,y,z)` stress hotspots, and 4-panel dark-studio stress/deflection/contact heatmap PNGs (`~30s` per run).
   - CLI: `python -m scripts.sc_fea_check --sc <asm.sc> --preset <name> | --loadcase <lc.json> --json-out <out.json> --plot <out.png>`
3. **Tool 2 — Autonomous Assembleability Planner & Visual Instruction Animator (`scripts/sc_assembly_planner.py`)**:
   - True backward disassembly search (26 spherical directions + tiered 2-stage L-paths + legal operator prep moves + strict causal fastener precedence + recursive bench sub-assembly planning) with **zero hardcoded vectors**.
   - Catches physical **"ship-in-a-bottle" traps** (e.g., boxed-in servos) and generates both a smooth animated **`.gif`** and a multi-panel **illustrated Storyboard `.png`** with 3D SHCS screws, `40 mm` hex drivers, trajectory arrows, and crimson `TRAP ALERT` diagnostic panels.
   - CLI: `python -m scripts.sc_assembly_planner <asm.sc> --manifest <xy.json> <focus.json> --out-json <plan.json> --out-gif <anim.gif> --out-storyboard <board.png>`
4. **Tool 3 — B-Rep DFM, Hole-Ligament, Thin-Neck & Fillet-Consistency Linter (`scripts/sc_dfm_lint.py`)**:
   - Pure-geometric audit directly on SolidCraft's `model.faces`, `model.edges`, and `model.mesh`:
     - **Check 1**: 360° radial hole/slot perimeter sampling (`[CRITICAL] HOLE_BREACHED`, `[FAIL] THIN_HOLE_WALL < 1.5/2.2 mm`).
     - **Check 2**: 3-axis cross-section & 3D lobe-to-lobe bridge bottleneck slicing (`[FAIL] THIN_STRUCTURAL_NECK`).
     - **Check 3**: Interior-first concave corner check (`UNFILLETED_INTERIOR_CORNER`), broken fillet-chain detector (`INCONSISTENT_PARTIAL_FILLET`), and exposed sharp-edge audit.
     - **Check 4**: Auto bed-orientation & `>45°` FDM overhang check.
   - Outputs isolated per-part 4-panel Studio Audit Sheets + multi-part summary PNG with red numbered callout markers (`~23s` for 4 parts).
   - CLI: `python -m scripts.sc_dfm_lint <asm_or_part.sc> --out-json <audit.json> --out-png <summary.png> --out-dir <sheets_dir>`
