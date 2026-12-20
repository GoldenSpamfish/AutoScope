---
trigger: model_decision
description: >-
  Apply whenever designing, editing, adding parts/axes to, or reviewing SolidCraft (`.sc`)
  CAD models using Antigravity CAD (`c:\Code\Antigravity CAD`). Enforces the full
  `antigravity_cad` tooling suite, flat-bed zero-support printability, interior-first rolling
  fillets, continuous exterior chamfers, sketch hygiene, and native GPU visual verification.
---

# Mandatory Antigravity CAD Quality & Tooling Standard

Whenever you create or modify production SolidCraft (`.sc`) mechanical parts, brackets, clamps, enclosures, or gears:

1. **Read the Full Playbook First**: Load the `solidcraft-cad-engineering` skill (`SKILL.md`) before writing geometry — especially after context compaction or in a new conversation.
2. **Respect Human Edits**: Run `python -m antigravity_cad.collab status <file.sc>` before touching an existing `.sc` file. Never overwrite a human-edited file from scratch; patch incrementally (`in_file=target`).
3. **Zero-Support Flat-Bed Printability (Modular Splits)**:
   - Every printable part MUST have a 100% flat print-bed face with zero overhangs > 45°.
   - Never fuse a tilted mechanism onto a differently-oriented clamp into one unprintable compound-angle monolith — split cleanly at a flat orthogonal bolted mating face (with captive M3 hex nuts + counterbored SHCS).
   - Keep split gears/rings uniformly flat on both faces (recess split-clamp bolts flush inside the ring height instead of hanging protruding underside tabs).
4. **Clean-Boolean Bracing & Production Surface Finish (NO Stick-On Ribs, Slivers, or Incomplete Fillets)**:
   - **Subtractive Envelope First (NEVER Stick-On Skewed Ribs)**: Build gusseted L-brackets and ribbed mounts by extruding **ONE clean outer envelope** (coplanar with the outer silhouette) and **carving out the open bolt/servo bay subtractively** with `R3–5 mm` rounded inner corners already in the 2D pocket sketch, then sloping the outer profile with a single clean side-cut. Never stick separate blind gusset blocks onto skewed planes or across rounded outer corners (which causes poke-through ears and sliver strips).
   - **Complete Continuous Fillets (NEVER Single-Edge Blind Loops)**: Pre-round vertical interior bay corners in the 2D sketch so ONE `fillet_edges(..., corner="rolling", tangent_chain=True)` wraps seamlessly around the entire bay floor. When 3D concave edges meet, fillet all meeting edges in ONE multi-edge `corner="rolling"` call — never `except: pass` a broken fillet!
   - **Counterbore-to-Fillet Clearance Formula**: Keep every bolt/slot center `>= R_cb + slot_half + R_fillet + 1.5 mm` from every adjacent rib, gusset, or wall so counterbores never clip or break interior fillets.
   - Use rounded outer profiles (`rounded_polygon_cmds` with `R3–R6 mm` corners), matched outer corner radii on mating parts, continuous exterior chamfers (`chamfer_edges(..., distance=0.5, tangent_chain=True)`), crisp **`0.4–0.6 mm` 45° buildplate-touching chamfers** (`tangent_chain=True`; NEVER fillets on buildplate edges!), CNC lightening pockets (`>= 4 mm` border, `>= 3 mm` ribs), and `>= 2.0 mm` split-clamp seam gaps.
5. **Component, Sketch & Zero-Hardcoded Associativity Hygiene**:
   - Organize every new part/subassembly into a named component (`component.create(..., parent="root", activate=True)`) — never leave sketches loose in `ROOT`.
   - Zero hidden `Fix` points (`bad_fix=0`), zero under-constrained sketches (`dof=0`), **zero world-origin dimensions on add-on/motorized parts** (`--no-origin-dims`), and **zero axis-aligned `custom` planes** (only allow compound-angled revolve `custom` planes when no real planar face exists; chain tilted add-on parts via `construct.plane.offset` off real host planar faces!).
   - Use `antigravity_cad.sc_client` associative helpers (`face_ref`, `project_refs`, `concentric_circle_cmds`, `hex_pocket_on_circle_cmds`, `slot_on_circle_cmds`, `rounded_polygon_cmds(..., start_line_idx=...)`). Always pick `face["point"]` (never `face["centroid"]`, which lands in holes on annular rings), pre-anchor offset planes before cuts, constrain adjacent coplanar extrudes `collinear` via `projection_link=True` so faces merge across parameter edits, and never pass negative values to unsigned `horizontal`/`vertical` dimensions.
6. **Mandatory Automated Verification Gate (Run BEFORE Delivering Production CAD!)**:
   - Run `python -m antigravity_cad.sketch_audit <file.sc> --allow-compound-custom-planes` (and `--components <new_parts> --no-origin-dims`) — verify `bad_fix=0`, `dof=0`, `axis_aligned_custom_planes=0`, `root_sketches=0`, and `origin_dims=0` on all new parts.
   - Run `python -m antigravity_cad.dfm_lint <file.sc> --exclude-bodies <host_bodies>` — verify `CRITICAL=0`, `FAIL=0` across all 6 checks (`SLIVER_STEP_ARTIFACT=0`, `HOLE_FILLET_COLLISION=0`, `DEAD_END_CONCAVE_FILLET=0`, `INCONSISTENT_PARTIAL_FILLET=0`, flat-bed overhang PASS).
   - Run `python -m antigravity_cad.mate_check <file.sc> --bodies <printed_parts>` — verify `0` `FLOATING_FASTENER_GAP` failures (all bolted faces and rotary servo-horn bolt circles seated `<= 0.25 mm` flush; only intentional `1.5–3.5 mm` coaxial split-clamp preload gaps exempted) and `0` `BLIND_MATING_FACE_NO_HOLES` failures (catches flipped/backwards actuators and blind mating faces).
   - Run `inspect.interference` — verify `0` solid collisions with host parts, actuators, and moving parts.
   - Run `python -m antigravity_cad.adapt_check <file.sc> --param "<host_param>=<+2mm>,<-2mm>"` — verify `0` rebuild errors, preserved split/mate gaps, and `0` drift on axis-locked gears/mounts when host dimensions change.
   - Run `python -m antigravity_cad.fea_check` on load-bearing mounts/clamps when stiffness or clamp slip is critical.
7. **Native Vulkan GPU Visuals Only**:
   - Always render inspection & user visuals with `antigravity_cad.sc_client.snapshot_cad(...)` (`solidcraft-cli snapshot --quality ultra`) — never matplotlib 3D meshes — and visually inspect every PNG via `read_file` before replying.
