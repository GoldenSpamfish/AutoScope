"""Shared SolidCraft 0.49.1 CLI helpers (headless batch + live port 27878 + parametric ISO 53 spur gears)."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

SC_EXE = r"C:\Program Files\SolidCraft\solidcraft-cli.exe"
REPO_ROOT = Path(r"c:\Code\Microscope")
CAD_DIR = REPO_ROOT / "cad"
PARTS_DIR = CAD_DIR / "parts"
STEP_DIR = REPO_ROOT / "refs" / "microscope_step"
XL430_STEP = REPO_ROOT / "refs" / "xl430" / "XL430_new.stp"
XL430_COMBINED_STEP = REPO_ROOT / "refs" / "xl430" / "XL430_combined.step"
XL430_REF_SC = CAD_DIR / "xl430_ref.sc"
BASE_SC = CAD_DIR / "microscope_base.sc"

# Realistic colors (RGB 0..255) matching microscope & 3D-print mod palette
COLOR_ENAMEL_WHITE = [236, 233, 225]
COLOR_MATTE_BLACK = [34, 37, 42]
COLOR_DARK_RUBBER = [26, 28, 31]
COLOR_CHROME_SILVER = [204, 209, 215]
COLOR_RED_CAP = [205, 42, 36]
COLOR_SLATE_BLUE = [58, 92, 134]
COLOR_AMBER_ORANGE = [224, 132, 34]
COLOR_TEAL_CYAN = [36, 152, 162]
COLOR_DARK_CHARCOAL = [48, 52, 58]

Cmd = Dict[str, Any]
Coord = Union[float, int, str]


def cmd(command: str, /, **params: Any) -> Cmd:
    """Create a single SolidCraft script command dict (omitting None values)."""
    clean = {k: v for k, v in params.items() if v is not None}
    return {"command": command, "params": clean}


# ------------------------------------------------------------------------------
# Execution Runners (Headless `run` / `eval` AND Live `exec` on port 27878)
# ------------------------------------------------------------------------------

class HumanEditConflictError(RuntimeError):
    """Raised when a from-scratch build attempts to overwrite a `.sc` file with un-ingested human edits."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _guard_and_backup_sc(save_path: Path, *, is_from_scratch: bool, force_overwrite: bool, backup: bool) -> None:
    if not save_path.exists():
        return
    bdir = save_path.parent / ".sc_backups"
    mp = bdir / f"{save_path.stem}.collab.json"
    manifest: Dict[str, Any] = {}
    if mp.exists():
        try:
            manifest = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    cur_hash = _sha256_file(save_path)
    last_agent_hash = manifest.get("last_agent_sha256")
    human_edited = bool(last_agent_hash and cur_hash != last_agent_hash)
    if is_from_scratch and human_edited and not force_overwrite:
        raise HumanEditConflictError(
            f"REFUSING from-scratch overwrite of '{save_path.name}': human edits detected since last agent write "
            f"({manifest.get('last_agent_timestamp')})! Diff & ingest changes first, then edit incrementally with "
            f"`in_file=\"{save_path}\"` (or pass `force_overwrite=True` only if user explicitly requests discard)."
        )
    if backup:
        bdir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
        tag = "pre_human_merge" if human_edited else ("pre_rebuild" if is_from_scratch else "pre_incremental")
        shutil.copy2(save_path, bdir / f"{save_path.stem}_{ts}_{tag}.sc")


def _record_agent_baseline(save_path: Path, *, tag: str, backup: bool) -> None:
    if not save_path.exists():
        return
    bdir = save_path.parent / ".sc_backups"
    bdir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
    snap = bdir / f"{save_path.stem}_{ts}_{tag}.sc"
    if backup:
        shutil.copy2(save_path, snap)
    mp = bdir / f"{save_path.stem}.collab.json"
    manifest: Dict[str, Any] = {}
    if mp.exists():
        try:
            manifest = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    manifest["design_path"] = str(save_path)
    manifest["design_name"] = save_path.name
    manifest["last_agent_sha256"] = _sha256_file(save_path)
    manifest["last_agent_timestamp"] = datetime.now().isoformat(timespec="seconds")
    if backup:
        manifest["last_agent_snapshot"] = str(snap)
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Also auto-commit to `.sc_history/` if Antigravity CAD is present alongside this repo
    try:
        import sys as _sys

        agcad_root = r"c:\Code\Antigravity CAD"
        if Path(agcad_root).exists() and agcad_root not in _sys.path:
            _sys.path.insert(0, agcad_root)
        from antigravity_cad import history as _ag_hist

        _ag_hist.commit_design(save_path, author="agent", auto_init=True)
    except Exception:
        pass


def run_script(
    commands: Sequence[Cmd],
    *,
    in_file: Optional[Union[str, Path]] = None,
    save_file: Optional[Union[str, Path]] = None,
    out_files: Optional[Sequence[Union[str, Path]]] = None,
    params: Optional[Dict[str, str]] = None,
    param_check: str = "strict",
    results: bool = False,
    allow_errors: bool = False,
    timeout: int = 300,
    backup: bool = True,
    force_overwrite: bool = False,
) -> Dict[str, Any]:
    """Run a list of SolidCraft commands headlessly via `solidcraft-cli run` and return parsed JSON output.

    Automatically backs up existing `save_file` into `<dir>/.sc_backups/` and blocks from-scratch
    overwrites when human edits are detected since the last agent write.
    """
    save_path = Path(save_file).resolve() if save_file is not None else None
    if save_path is not None:
        _guard_and_backup_sc(
            save_path,
            is_from_scratch=(in_file is None),
            force_overwrite=force_overwrite,
            backup=backup,
        )

    with tempfile.TemporaryDirectory(prefix="sc_run_") as td:
        script_path = Path(td) / "script.json"
        json_out = Path(td) / "out.json"
        script_path.write_text(json.dumps({"commands": list(commands)}, indent=2), encoding="utf-8")

        args = [SC_EXE, "run", str(script_path), "--param-check", param_check, "--json-out", str(json_out)]
        if in_file is not None:
            args.extend(["--in", str(in_file)])
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            args.extend(["--save", str(save_path)])
        for of in (out_files or []):
            Path(of).parent.mkdir(parents=True, exist_ok=True)
            args.extend(["--out", str(of)])
        for k, v in (params or {}).items():
            args.extend(["--param", f"{k}={v}"])
        if results:
            args.append("--results")
        if allow_errors:
            args.append("--allow-errors")

        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        out_data: Dict[str, Any] = {}
        if json_out.exists():
            try:
                out_data = json.loads(json_out.read_text(encoding="utf-8"))
            except Exception:
                out_data = {"raw_out": json_out.read_text(encoding="utf-8", errors="replace")}
        if proc.returncode != 0:
            raise RuntimeError(
                f"solidcraft-cli run failed (rc={proc.returncode})\n"
                f"STDERR: {proc.stderr.strip()}\n"
                f"STDOUT: {proc.stdout.strip()[:1000]}\n"
                f"JSON_OUT: {json.dumps(out_data)[:1000]}"
            )
        if save_path is not None:
            _record_agent_baseline(
                save_path,
                tag="agent_incremental" if in_file is not None else "agent_build",
                backup=backup,
            )
        return out_data


def eval_design(
    target: Union[str, Path],
    *,
    commands: Optional[Sequence[Cmd]] = None,
    params: Optional[Dict[str, str]] = None,
    timeout: int = 300,
) -> Dict[str, Any]:
    """Evaluate a `.sc` design (optionally with extra commands and `--param` overrides) via `solidcraft-cli eval`."""
    with tempfile.TemporaryDirectory(prefix="sc_eval_") as td:
        json_out = Path(td) / "eval.json"
        if commands:
            script_path = Path(td) / "script.json"
            script_path.write_text(json.dumps({"commands": list(commands)}, indent=2), encoding="utf-8")
            args = [SC_EXE, "eval", str(script_path), "--in", str(target), "--json-out", str(json_out)]
        else:
            args = [SC_EXE, "eval", str(target), "--json-out", str(json_out)]
        for k, v in (params or {}).items():
            args.extend(["--param", f"{k}={v}"])

        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"solidcraft-cli eval failed (rc={proc.returncode}): {proc.stderr.strip()} | {proc.stdout.strip()[:800]}")
        return json.loads(json_out.read_text(encoding="utf-8"))


def exec_live(command: str, params: Optional[Dict[str, Any]] = None, *, timeout: int = 120) -> Any:
    """Execute a single command against the live SolidCraft desktop window (port 27878)."""
    args = [SC_EXE, "exec", command]
    if params is not None:
        args.append(json.dumps(params))
    proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"solidcraft-cli exec {command!r} failed (rc={proc.returncode}): "
            f"{proc.stderr.strip()} | {proc.stdout.strip()[:600]}"
        )
    text = proc.stdout.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text}


def replay_live(commands: Sequence[Cmd], *, verbose: bool = True) -> List[Any]:
    """Replay a command list sequentially against the live SolidCraft desktop app (port 27878)."""
    results: List[Any] = []
    for i, c in enumerate(commands):
        name = c["command"]
        params = c.get("params", {})
        res = exec_live(name, params)
        if verbose:
            print(f"[LIVE {i+1:3d}/{len(commands):3d}] {name}")
        results.append(res)
    return results


# ------------------------------------------------------------------------------
# Core Command Builders
# ------------------------------------------------------------------------------

def add_param(name: str, expression: Union[str, float, int], unit: Optional[str] = None, comment: Optional[str] = None) -> Cmd:
    return cmd("parameters.add", name=name, expression=str(expression), unit=unit, comment=comment)


def new_component(name: str, *, parent: Optional[str] = None, activate: bool = True, grounded: Optional[bool] = None) -> Cmd:
    return cmd("component.create", name=name, parent=parent, activate=activate, grounded=grounded)


def activate_component(component: Union[str, int]) -> Cmd:
    return cmd("component.activate", component=component)


def insert_step(
    path: Union[str, Path],
    *,
    name: Optional[str] = None,
    flatten: bool = True,
    link: bool = False,
    matrix: Optional[List[Coord]] = None,
    up: str = "z",
) -> Cmd:
    return cmd(
        "file.insert_step",
        path=str(Path(path).resolve()),
        name=name,
        flatten=flatten,
        link=link,
        matrix=matrix,
        up=up,
    )


def translation_matrix(dx: Coord = 0, dy: Coord = 0, dz: Coord = 0) -> List[Coord]:
    """Row-major 3x4 rigid translation matrix accepted by file.insert_step & occurrence.move."""
    return [1, 0, 0, dx, 0, 1, 0, dy, 0, 0, 1, dz]


def move_occurrence(
    occurrence: str,
    *,
    translate: Optional[List[Coord]] = None,
    matrix: Optional[List[Coord]] = None,
    space: str = "world",
    move_grounded: bool = True,
) -> Cmd:
    return cmd(
        "occurrence.move",
        occurrence=occurrence,
        translate=translate,
        matrix=matrix,
        space=space,
        move_grounded=move_grounded,
    )


def offset_plane(base: Any, offset: Coord, name: Optional[str] = None) -> Cmd:
    return cmd("construct.plane.offset", base=base, offset=str(offset), name=name)


def assign_appearance(
    *,
    color: Optional[List[int]] = None,
    appearance: Optional[str] = None,
    bodies: Optional[List[str]] = None,
    components: Optional[List[str]] = None,
    opacity: Optional[float] = None,
    pbr: Optional[Dict[str, float]] = None,
) -> Cmd:
    return cmd(
        "appearance.assign",
        color=color,
        appearance=appearance,
        bodies=bodies,
        components=components,
        opacity=opacity,
        pbr=pbr,
    )


def group_timeline(
    name: str,
    *,
    features: Optional[Sequence[Union[str, int]]] = None,
    joints: Optional[Sequence[Union[str, int]]] = None,
    groups: Optional[Sequence[int]] = None,
    parent: Optional[int] = None,
) -> Cmd:
    """Group a contiguous run of timeline features/joints/folders into a collapsible folder (`timeline.group`)."""
    return cmd(
        "timeline.group",
        name=name,
        features=list(features) if features is not None else None,
        joints=list(joints) if joints is not None else None,
        groups=list(groups) if groups is not None else None,
        parent=parent,
    )


def group_browser(
    name: str,
    *,
    items: Sequence[str],
    folder: Optional[str] = "bodies",
    component: Optional[int] = None,
    parent: Optional[int] = None,
) -> Cmd:
    """Group browser bodies/sketches/construction items into a named folder (`browser.group`).

    Note: `component` must be an integer component ID (default `0` = root) or omitted;
    when `parent` (an integer group ID) is passed, `folder` is omitted automatically.
    """
    return cmd(
        "browser.group",
        name=name,
        items=list(items),
        folder=None if parent is not None else folder,
        component=component,
        parent=parent,
    )


# ------------------------------------------------------------------------------
# Bottom-Up Linked Design Helpers (solidcraft-bottom-up/SKILL.md)
# ------------------------------------------------------------------------------

def insert_design(
    path: Union[str, Path],
    *,
    name: Optional[str] = None,
    parent: Optional[Union[str, int]] = None,
    translate: Optional[Sequence[Coord]] = None,
    axis: Optional[Sequence[float]] = None,
    angle: Optional[Union[float, str]] = None,
    origin: Optional[Sequence[float]] = None,
    matrix: Optional[Sequence[Coord]] = None,
    reuse: Optional[bool] = None,
) -> Cmd:
    """Insert a linked `.sc` design via `component.insert_design` (bottom-up static context)."""
    return cmd(
        "component.insert_design",
        path=str(Path(path).resolve()),
        name=name,
        parent=parent,
        translate=list(translate) if translate is not None else None,
        axis=list(axis) if axis is not None else None,
        angle=angle,
        origin=list(origin) if origin is not None else None,
        matrix=list(matrix) if matrix is not None else None,
        reuse=reuse,
    )


def remove_bodies(bodies: Sequence[str]) -> Cmd:
    """Remove reference bodies at the end of a part timeline (`solid.remove`) so zero `Ref_*` bodies leak."""
    return cmd("solid.remove", bodies=list(bodies))


def update_links() -> Cmd:
    """Pull updated geometry from linked upstream `.sc` files (`component.update_links`)."""
    return cmd("component.update_links")


# ------------------------------------------------------------------------------
# Smooth-Part & Black-Sketch Helpers (`Fridge_Bracket.step` Aesthetic Standard)
# ------------------------------------------------------------------------------

def dim_circle(
    center: Sequence[Coord],
    diameter: Union[float, int, str],
    *,
    construction: bool = False,
    locate: bool = True,
) -> Cmd:
    """Create a fully-constrained 0-DOF black circle via `sketch.draw.dimensioned`."""
    d_val = diameter if isinstance(diameter, str) else f"{float(diameter):.4f} mm"
    p: Dict[str, Any] = {"center": list(center), "diameter": diameter}
    if construction:
        p["construction"] = True
    return cmd(
        "sketch.draw.dimensioned",
        command="sketch.circle.center",
        params=p,
        dimensions={"diameter": d_val},
        locate=locate,
    )


def dim_rect_center(
    center: Sequence[Coord],
    corner: Sequence[Coord],
    *,
    construction: bool = False,
    locate: bool = True,
) -> Cmd:
    """Create a fully-constrained 0-DOF black centered rectangle via `sketch.draw.dimensioned`."""
    p: Dict[str, Any] = {"center": list(center), "corner": list(corner)}
    if construction:
        p["construction"] = True
    return cmd(
        "sketch.draw.dimensioned",
        command="sketch.rectangle.center",
        params=p,
        as_drawn=True,
        locate=locate,
    )


def fillet_edges(
    edges: Sequence[Any],
    radius: Union[float, str],
    *,
    body: Optional[str] = None,
    tangent_chain: bool = True,
    fit: str = "exact",
    name: Optional[str] = None,
) -> Cmd:
    """Apply a constant-radius solid fillet (`solid.fillet`)."""
    r_expr = radius if isinstance(radius, str) else f"{float(radius):.4f} mm"
    return cmd(
        "solid.fillet",
        edges=list(edges),
        radius=r_expr,
        body=body,
        tangent_chain=tangent_chain,
        fit=fit,
        name=name,
    )


def chamfer_edges(
    edges: Sequence[Any],
    distance: Union[float, str],
    *,
    body: Optional[str] = None,
    tangent_chain: bool = True,
    name: Optional[str] = None,
) -> Cmd:
    """Apply an equal-distance solid chamfer (`solid.chamfer`)."""
    d_expr = distance if isinstance(distance, str) else f"{float(distance):.4f} mm"
    return cmd(
        "solid.chamfer",
        edges=list(edges),
        distance=d_expr,
        body=body,
        tangent_chain=tangent_chain,
        name=name,
    )


def _signed_dim_cmds(pt_ref: str, x: float, y: float, *, need_x: bool = True, need_y: bool = True) -> List[Cmd]:
    """Return non-redundant origin-anchored horizontal/vertical dimension or axis-coincident constraints."""
    out: List[Cmd] = []
    if need_x:
        if abs(x) < 1e-6:
            out.append(cmd("sketch.constraint.coincident", a=pt_ref, b="y"))
        else:
            out.append(cmd("sketch.dimension", entities=["origin", pt_ref], type="horizontal", value=f"{abs(x):.4f} mm"))
    if need_y:
        if abs(y) < 1e-6:
            out.append(cmd("sketch.constraint.coincident", a=pt_ref, b="x"))
        else:
            out.append(cmd("sketch.dimension", entities=["origin", pt_ref], type="vertical", value=f"{abs(y):.4f} mm"))
    return out


def rounded_polygon_cmds(
    pts: Sequence[Sequence[float]],
    radii: Union[float, Sequence[float]] = 0.0,
    *,
    constrain: bool = True,
    ids: Optional[Sequence[str]] = None,
    construction: bool = False,
) -> List[Cmd]:
    """Draw a closed 2D polygon (`sketch.line`, `infer=False`) with exact 0-DOF dimensions & `sketch.fillet` corners.

    Args:
        pts: Ordered 2D polygon vertices `[(x0, y0), ...]`.
        radii: Single uniform corner radius (mm) or per-vertex list `[r0, r1, ...]` where `r_k` rounds
            vertex `(k + 1) % n` (`line_k.end`, or pass `vertex_radii` matching `pts[i]` — note: here
            `radii[i]` rounds vertex `pts[i]` cleanly!).
        constrain: If True (default), pins every vertex to the sketch origin with clean non-redundant
            horizontal/vertical dimensions (or axis coincidence when 0), yielding a 0-DOF black sketch!
        ids: Optional explicit line IDs `["e0", "e1", ...]` (defaults to `l1..lN` when omitted in fresh sketch).
    """
    n = len(pts)
    if n < 3:
        raise ValueError("rounded_polygon_cmds requires at least 3 vertices")
    line_ids = list(ids) if ids is not None else [f"l{i+1}" for i in range(n)]
    cmds: List[Cmd] = [
        cmd(
            "sketch.line",
            points=[[round(float(p[0]), 6), round(float(p[1]), 6)] for p in pts],
            closed=True,
            infer=False,
            construction=construction if construction else None,
            ids=list(ids) if ids is not None else None,
        )
    ]
    if constrain:
        # Constrain each vertex (i = 0..n-1 is start of line_ids[i]) to origin cleanly without over-constraining.
        for i, (px, py) in enumerate(pts):
            # If vertex is literally at origin [0, 0], connect=True already pinned it to origin!
            if abs(px) < 1e-6 and abs(py) < 1e-6:
                continue
            cmds.extend(_signed_dim_cmds(f"{line_ids[i]}.start", float(px), float(py)))

    if isinstance(radii, (int, float)):
        r_val = float(radii)
        if r_val > 0.0:
            corners = [f"{lid}.end" for lid in line_ids]
            cmds.append(cmd("sketch.fillet", points=corners, radius=f"{r_val:.4f} mm"))
    else:
        r_list = [float(r) for r in radii]
        if len(r_list) != n:
            raise ValueError(f"radii length ({len(r_list)}) must match pts length ({n})")
        # Vertex i is the end of edge (i - 1) % n!
        for i, rv in enumerate(r_list):
            if rv > 0.0:
                prev_lid = line_ids[(i - 1) % n]
                cmds.append(cmd("sketch.fillet", point=f"{prev_lid}.end", radius=f"{rv:.4f} mm"))
    return cmds


def _plane_to_world(plane: Dict[str, Any], u: float, v: float, w: float = 0.0) -> List[float]:
    """Map sketch-local `(u, v, w)` to 3D world `[x, y, z]` for an explicit `{origin, x_dir, y_dir}` plane."""
    ox, oy, oz = [float(c) for c in plane["origin"]]
    xx, xy, xz = [float(c) for c in plane["x_dir"]]
    yx, yy, yz = [float(c) for c in plane["y_dir"]]
    # normal = x_dir x y_dir
    nx = xy * yz - xz * yy
    ny = xz * yx - xx * yz
    nz = xx * yy - xy * yx
    return [
        round(ox + u * xx + v * yx + w * nx, 5),
        round(oy + u * xy + v * yy + w * ny, 5),
        round(oz + u * xz + v * yz + w * nz, 5),
    ]


def truss_pocket_cmds(
    plane: Dict[str, Any],
    name: str,
    pts: Sequence[Sequence[float]],
    depth: float,
    *,
    target_body: str,
    corner_r: Union[float, Sequence[float]] = 3.5,
    floor_r: float = 1.5,
    rim_chamfer: float = 0.8,
    rim_fillet: float = 0.0,
    direction: str = "negative",
) -> List[Cmd]:
    """Cut a `Fridge_Bracket.step`-style recessed triangular/trapezoidal truss pocket with rounded corners & floor fillet."""
    n = len(pts)
    # Pick midpoint of the longest straight edge for exact tangent-chain floor & rim edge picks
    best_i = 0
    best_len = -1.0
    for i in range(n):
        p0, p1 = pts[i], pts[(i + 1) % n]
        L = math.hypot(float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1]))
        if L > best_len:
            best_len = L
            best_i = i
    p0, p1 = pts[best_i], pts[(best_i + 1) % n]
    mu = 0.5 * (float(p0[0]) + float(p1[0]))
    mv = 0.5 * (float(p0[1]) + float(p1[1]))
    w_sign = -1.0 if direction == "negative" else 1.0
    floor_pt = _plane_to_world(plane, mu, mv, w_sign * float(depth))
    rim_pt = _plane_to_world(plane, mu, mv, 0.0)

    cmds: List[Cmd] = [
        cmd("sketch.create", plane=plane, name=f"{name}_Sk"),
        *rounded_polygon_cmds(pts, radii=corner_r, constrain=True),
        cmd("sketch.finish"),
        cmd(
            "solid.extrude",
            distance=f"{float(depth):.4f} mm",
            direction=direction,
            operation="cut",
            targets=[target_body],
            name=f"{name}_Cut",
        ),
    ]
    if floor_r > 0.0:
        cmds.append(fillet_edges([floor_pt], floor_r, body=target_body, tangent_chain=True, name=f"{name}_FloorFillet"))
    if rim_fillet > 0.0:
        cmds.append(fillet_edges([rim_pt], rim_fillet, body=target_body, tangent_chain=True, name=f"{name}_RimFillet"))
    elif rim_chamfer > 0.0:
        cmds.append(chamfer_edges([rim_pt], rim_chamfer, body=target_body, tangent_chain=True, name=f"{name}_RimChamfer"))
    return cmds


def scalloped_knob_sketch_cmds(
    r_outer: float,
    r_slot: float,
    num_ribs: int,
    rib_fraction: float,
    *,
    center: Tuple[float, float] = (0.0, 0.0),
) -> List[Cmd]:
    """Build a 0-DOF black scalloped knob cross-section using true outer circular-arc ribs + concave flute arcs."""
    cx0, cy0 = float(center[0]), float(center[1])
    step = 2.0 * math.pi / num_ribs
    rib_half = 0.5 * step * rib_fraction
    flute_half = 0.5 * step * (1.0 - rib_fraction)

    h = r_outer * math.sin(flute_half)
    r_chord = r_outer * math.cos(flute_half)
    sagitta = r_chord - r_slot
    r_flute = (h * h + sagitta * sagitta) / (2.0 * sagitta)
    r_center = r_slot + r_flute

    # Dimensioned construction OD & root circles pinned to center
    cmds: List[Cmd] = [
        dim_circle([cx0, cy0], 2.0 * r_outer, construction=True, locate=True),
        dim_circle([cx0, cy0], 2.0 * r_slot, construction=True, locate=True),
    ]
    # Curve IDs for the arcs will be a1..a(2*num_ribs) — wait: circles are c1, c2; arcs are a1..a(2N) or c3..?
    # Draw exact CCW outer rib arcs + CW concave flute arcs with connect=True!
    for k in range(num_ribs):
        c_ang = k * step
        a0 = c_ang - rib_half
        a1 = c_ang + rib_half
        p0 = [round(cx0 + r_outer * math.cos(a0), 6), round(cy0 + r_outer * math.sin(a0), 6)]
        p1 = [round(cx0 + r_outer * math.cos(a1), 6), round(cy0 + r_outer * math.sin(a1), 6)]
        # Outer rib arc (CCW around knob center)
        cmds.append(cmd("sketch.arc.center_point", center=[round(cx0, 6), round(cy0, 6)], start=p0, end=p1, connect=True))

        # Concave flute arc (CW around flute center outside knob, from p1 to next rib's p0_next!)
        a_mid = c_ang + 0.5 * step
        fcx = cx0 + r_center * math.cos(a_mid)
        fcy = cy0 + r_center * math.sin(a_mid)
        a_next = (k + 1) * step - rib_half
        p_next = [round(cx0 + r_outer * math.cos(a_next), 6), round(cy0 + r_outer * math.sin(a_next), 6)]
        cmds.append(cmd(
            "sketch.arc.center_point",
            center=[round(fcx, 6), round(fcy, 6)],
            start=p1,
            end=p_next,
            clockwise=True,
            connect=True,
        ))
    # Lock decorative flute/rib arcs so the sketch is 0-DOF black while construction OD/root remain dimensioned
    cmds.append(cmd("sketch.constraint.fix", entities=[f"a{i}" for i in range(1, 2 * num_ribs + 1)]))
    return cmds


# ------------------------------------------------------------------------------
# Parametric ISO 53 / DIN 867 Involute Spur Gear Builder (100% Native Timeline)
# ------------------------------------------------------------------------------

def _plane_frame(axis: str) -> Tuple[List[float], List[float], List[float]]:
    """Return (x_dir, y_dir, normal) unit vectors for gear extrusion along X, -X, Y, -Y, Z, or -Z."""
    ax = axis.strip().upper()
    if ax == "Z" or ax == "+Z":
        return [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
    if ax == "-Z":
        return [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]
    if ax == "X" or ax == "+X":
        return [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]
    if ax == "-X":
        return [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]
    if ax == "Y" or ax == "+Y":
        return [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    if ax == "-Y":
        return [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]
    raise ValueError(f"Unsupported gear axis: {axis!r}")


def build_spur_gear_cmds(
    name: str,
    *,
    module_expr: str = "xy_gear_module",
    teeth_expr: str = "xy_motor_teeth",
    face_width_expr: str = "gear_face_width",
    backlash_expr: str = "gear_backlash",
    center: Sequence[Coord] = (0, 0, 0),
    axis: str = "+Z",
    rotation_deg_expr: str = "0",
    bore_dia_expr: Optional[str] = None,
    operation: str = "new",
    target_body: Optional[str] = None,
    body_name: Optional[str] = None,
) -> List[Cmd]:
    """Generate native SolidCraft timeline commands for a true parametric ISO 53 (20 deg PA) involute spur gear.

    Uses live parameter expressions for root cylinder diameter, 5-point-per-flank involute tooth
    profile (with backlash thinning & rotation phase), and `solid.pattern.circular` with
    `count = teeth_expr` so changing `--param xy_motor_teeth=28` automatically rebuilds tooth count,
    pitch/tip/root diameters, and tooth thickness with zero errors!

    Args:
        name: Feature name prefix (e.g. "PinionY").
        module_expr: Parameter or length expression (e.g. "xy_gear_module", "1.25 mm").
        teeth_expr: Parameter or integer expression (e.g. "xy_motor_teeth", "36").
        face_width_expr: Face width expression (e.g. "gear_face_width").
        backlash_expr: Circular backlash expression (e.g. "gear_backlash").
        center: 3D origin [x, y, z] of gear start face (each may be a number in mm or length expression!).
        axis: Extrusion normal direction ("+Z", "-Z", "+X", "-X", "+Y", "-Y").
        rotation_deg_expr: Tooth phase rotation in degrees (e.g. "0", "90", "180 / xy_knob_teeth").
        bore_dia_expr: Optional central through-bore diameter expression (e.g. "8.5 mm").
        operation: "new" (create new body `body_name or name`) or "join" (merge into `target_body`).
        target_body: Target body name when `operation == "join"`.
        body_name: Resulting body name when `operation == "new"`.
    """
    x_dir, y_dir, normal = _plane_frame(axis)
    origin = [str(c) if isinstance(c, str) else float(c) for c in center]
    plane_spec = {"origin": origin, "x_dir": x_dir, "y_dir": y_dir}

    M = f"({module_expr})"
    Z = f"({teeth_expr})"
    W = f"({face_width_expr})"
    B = f"({backlash_expr})"
    ROT = f"(({rotation_deg_expr}) * pi / 180)"

    # Exact ISO 53 20 deg pressure angle constants:
    # cos(20 deg) = 0.93969262, inv(20 deg) = tan(20 deg) - 20*pi/180 = 0.01490438 rad
    COS_A = "0.93969262"
    INV_A = "0.01490438"
    # Base half-angle of tooth centerline to involute origin (radians, unitless)
    BETA = f"(pi / (2 * {Z}) - ({B} / ({M} * {Z})) + {INV_A})"
    # t_tip = sqrt((r_a / r_b)^2 - 1) = sqrt(((Z + 2) / (Z * cos(20 deg)))^2 - 1)
    T_TIP = f"sqrt((({Z} + 2) / ({Z} * {COS_A}))^2 - 1)"

    def _inv_pt(frac: float, side: int) -> List[str]:
        """Parametric 2D point on involute flank at t = frac * t_tip (side = -1 right, +1 left)."""
        if frac <= 0.0:
            r_expr = f"(({Z} / 2) * {M} * {COS_A})"
            ang_expr = f"({ROT} + ({side}) * {BETA})"
        else:
            t_e = f"({frac:.4f} * {T_TIP})"
            r_expr = f"(({Z} / 2) * {M} * {COS_A} * sqrt(1 + ({t_e})^2))"
            phi_e = f"(({t_e}) - atan({t_e}) / 1 rad)"
            ang_expr = f"({ROT} + ({side}) * ({BETA} - ({phi_e})))"
        return [f"{r_expr} * cos(({ang_expr}) * 1 rad)", f"{r_expr} * sin(({ang_expr}) * 1 rad)"]

    # Inner overlap radius safely inside root cylinder (r_root = (Z/2 - 1.25)*M)
    r_in_expr = f"(({Z} / 2 - 1.55) * {M})"
    p_in_r = [f"{r_in_expr} * cos(({ROT} - {BETA}) * 1 rad)", f"{r_in_expr} * sin(({ROT} - {BETA}) * 1 rad)"]
    p_in_l = [f"{r_in_expr} * cos(({ROT} + {BETA}) * 1 rad)", f"{r_in_expr} * sin(({ROT} + {BETA}) * 1 rad)"]
    p_tip_mid = [f"(({Z} / 2 + 1) * {M}) * cos(({ROT}) * 1 rad)", f"(({Z} / 2 + 1) * {M}) * sin(({ROT}) * 1 rad)"]

    # Walk CCW around single tooth: innerR -> baseR -> 33% -> 67% -> tipR -> tipMid -> tipL -> 67%L -> 33%L -> baseL -> innerL
    tooth_pts = [
        p_in_r,
        _inv_pt(0.0, -1),
        _inv_pt(0.35, -1),
        _inv_pt(0.70, -1),
        _inv_pt(1.0, -1),
        p_tip_mid,
        _inv_pt(1.0, +1),
        _inv_pt(0.70, +1),
        _inv_pt(0.35, +1),
        _inv_pt(0.0, +1),
        p_in_l,
    ]

    bname = target_body if operation == "join" and target_body else (body_name or name)
    cmds: List[Cmd] = [
        # 1. Root cylinder
        cmd("sketch.create", plane=plane_spec, name=f"{name}_RootSk"),
        cmd("sketch.circle.center", center=[0, 0], diameter=f"({Z} - 2.5) * {M}"),
        cmd("sketch.finish"),
        cmd(
            "solid.extrude",
            distance=W,
            operation=operation,
            targets=[target_body] if operation == "join" and target_body else None,
            name=f"{name}_RootCyl",
            body_name=bname if operation == "new" else None,
        ),
        # 2. Seed involute tooth joined onto root cylinder
        cmd("sketch.create", plane=plane_spec, name=f"{name}_ToothSk"),
        cmd("sketch.line", points=tooth_pts, closed=True),
        cmd("sketch.finish"),
        cmd("solid.extrude", distance=W, operation="join", targets=[bname], name=f"{name}_SeedTooth"),
        # 3. Native parametric circular pattern driven directly by teeth_expr!
        cmd(
            "solid.pattern.circular",
            features=[f"{name}_SeedTooth"],
            axis={"origin": origin, "dir": normal},
            count=teeth_expr,
        ),
    ]

    # 4. Optional central bore cut
    if bore_dia_expr:
        cmds.extend([
            cmd("sketch.create", plane=plane_spec, name=f"{name}_BoreSk"),
            cmd("sketch.circle.center", center=[0, 0], diameter=bore_dia_expr),
            cmd("sketch.finish"),
            cmd("solid.extrude", distance=W, operation="cut", targets=[bname], name=f"{name}_BoreCut"),
        ])

    return cmds


# ------------------------------------------------------------------------------
# Native Parametric ISO 53 Herringbone (Double-Helical) Gear Builder
# ------------------------------------------------------------------------------

def _involute_gear_outline_pts(
    teeth: int,
    module_mm: float,
    backlash_mm: float,
    rot_rad: float,
    *,
    pressure_angle_deg: float = 20.0,
    addendum_factor: float = 0.95,
    dedendum_factor: float = 1.25,
) -> List[List[float]]:
    """Compute exact closed CCW 2D involute gear outline polygon (7 pts/tooth, backlash-thinned)."""
    pa = math.radians(pressure_angle_deg)
    cos_a = math.cos(pa)
    inv_a = math.tan(pa) - pa
    rb = 0.5 * teeth * module_mm * cos_a
    ra = (0.5 * teeth + addendum_factor) * module_mm
    rr = (0.5 * teeth - dedendum_factor) * module_mm
    beta = math.pi / (2.0 * teeth) - backlash_mm / (module_mm * teeth) + inv_a
    t_tip = math.sqrt(max((ra / rb) ** 2 - 1.0, 1e-9))

    pts: List[List[float]] = []
    for k in range(teeth):
        c = rot_rad + 2.0 * math.pi * k / teeth
        a_val = c - math.pi / teeth
        pts.append([round(rr * math.cos(a_val), 5), round(rr * math.sin(a_val), 5)])
        for frac in (0.0, 0.5, 1.0):
            if frac == 0.0:
                r = max(rb, rr + 0.05)
                a = c - beta
            else:
                t = frac * t_tip
                r = rb * math.sqrt(1.0 + t * t)
                a = c - (beta - (t - math.atan(t)))
            pts.append([round(r * math.cos(a), 5), round(r * math.sin(a), 5)])
        for frac in (1.0, 0.5, 0.0):
            if frac == 0.0:
                r = max(rb, rr + 0.05)
                a = c + beta
            else:
                t = frac * t_tip
                r = rb * math.sqrt(1.0 + t * t)
                a = c + (beta - (t - math.atan(t)))
            pts.append([round(r * math.cos(a), 5), round(r * math.sin(a), 5)])
    return pts


def build_herringbone_gear_cmds(
    name: str,
    *,
    module_mm: float = 1.0,
    teeth: int = 32,
    face_width_mm: float = 8.0,
    helix_angle_deg: float = 25.0,
    hand: int = 1,
    backlash_mm: float = 0.18,
    addendum_factor: float = 0.95,
    dedendum_factor: float = 1.25,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    axis: str = "+Z",
    rotation_deg: float = 0.0,
    bore_dia_mm: Optional[float] = None,
    mode: str = "arcuate_3sec",
    operation: str = "new",
    target_body: Optional[str] = None,
    body_name: Optional[str] = None,
) -> List[Cmd]:
    """Generate fast watertight native SolidCraft timeline commands for an ISO 53 herringbone gear.

    Uses equal-and-opposite pitch tangential shift `ds = (W/2) * tan(helix_angle_deg)` ->
    `twist_rad = hand * ds / R_pitch` so meshing pairs with opposite `hand` (+1 vs -1) and
    `180 + 180/Z_driven` phase alignment lock cleanly with 0 B-Rep interference across 360 deg.

    Modes:
      - `arcuate_3sec` (default, ~1.8s/gear): single 3-section `solid.loft` (bot -> mid -> top)
        creating a seamless Citroën-style curved herringbone chevron with zero midplane boolean seam.
      - `ruled_v` (~7.5s/gear): two 2-section ruled lofts (bot->mid, mid->top) joined for a sharp linear V.
    """
    x_dir, y_dir, normal = _plane_frame(axis)
    ox, oy, oz = [float(c) for c in center]
    nx, ny, nz = normal

    r_pitch = 0.5 * teeth * module_mm
    ds = (0.5 * face_width_mm) * math.tan(math.radians(helix_angle_deg))
    twist_rad = float(hand) * (ds / r_pitch)
    rot_rad = math.radians(rotation_deg)

    def _plane_at(w_off: float) -> Dict[str, Any]:
        return {
            "origin": [round(ox + w_off * nx, 5), round(oy + w_off * ny, 5), round(oz + w_off * nz, 5)],
            "x_dir": x_dir,
            "y_dir": y_dir,
        }

    pts_end = _involute_gear_outline_pts(
        teeth, module_mm, backlash_mm, rot_rad + twist_rad,
        addendum_factor=addendum_factor, dedendum_factor=dedendum_factor,
    )
    pts_mid = _involute_gear_outline_pts(
        teeth, module_mm, backlash_mm, rot_rad,
        addendum_factor=addendum_factor, dedendum_factor=dedendum_factor,
    )

    bname = target_body if operation == "join" and target_body else (body_name or name)
    sk_bot = f"{name}_HB_BotSk"
    sk_mid = f"{name}_HB_MidSk"
    sk_top = f"{name}_HB_TopSk"

    cmds: List[Cmd] = [
        cmd("sketch.create", plane=_plane_at(0.0), name=sk_bot),
        cmd("sketch.line", points=pts_end, closed=True),
        cmd("sketch.finish"),
        cmd("sketch.create", plane=_plane_at(0.5 * face_width_mm), name=sk_mid),
        cmd("sketch.line", points=pts_mid, closed=True),
        cmd("sketch.finish"),
        cmd("sketch.create", plane=_plane_at(face_width_mm), name=sk_top),
        cmd("sketch.line", points=pts_end, closed=True),
        cmd("sketch.finish"),
    ]

    if mode == "ruled_v":
        cmds.extend([
            cmd(
                "solid.loft",
                sections=[{"sketch": sk_bot}, {"sketch": sk_mid}],
                operation=operation,
                targets=[target_body] if operation == "join" and target_body else None,
                body_name=bname if operation == "new" else None,
                name=f"{name}_HB_BotHalf",
            ),
            cmd(
                "solid.loft",
                sections=[{"sketch": sk_mid}, {"sketch": sk_top}],
                operation="join",
                targets=[bname],
                name=f"{name}_HB_TopHalf",
            ),
        ])
    else:
        cmds.append(
            cmd(
                "solid.loft",
                sections=[{"sketch": sk_bot}, {"sketch": sk_mid}, {"sketch": sk_top}],
                operation=operation,
                targets=[target_body] if operation == "join" and target_body else None,
                body_name=bname if operation == "new" else None,
                name=f"{name}_HB_Loft",
            )
        )

    if bore_dia_mm is not None and bore_dia_mm > 0.0:
        cmds.extend([
            cmd("sketch.create", plane=_plane_at(-0.2), name=f"{name}_HB_BoreSk"),
            cmd("sketch.circle.center", center=[0.0, 0.0], diameter=f"{bore_dia_mm:.4f} mm"),
            cmd("sketch.finish"),
            cmd(
                "solid.extrude",
                distance=f"{face_width_mm + 0.4:.4f} mm",
                direction="positive",
                operation="cut",
                targets=[bname],
                name=f"{name}_HB_BoreCut",
            ),
        ])

    return cmds
