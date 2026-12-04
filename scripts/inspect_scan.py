"""Inspect, align, slice, and render orthographic views of a scanned 3D mesh.

Usage:
    C:\Code\Microscope\tools\onshape-mcp\.venv\Scripts\python.exe scripts\inspect_scan.py scans\<your_scan.glb> [--scale 1000]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import trimesh


def load_single_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.dump(concatenate=True)
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"Could not extract triangle mesh from {path}")
    return loaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a phone-captured 3D mesh for parametric CAD reconstruction.")
    parser.add_argument("mesh_path", type=Path, help="Path to .glb, .obj, .stl, or .ply scan")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale factor to convert mesh units to mm (e.g. 1000 for meters->mm)")
    parser.add_argument("--out-dir", type=Path, default=Path("scans/analysis"), help="Output directory for orthographic plots and slice data")
    args = parser.parse_args()

    mesh = load_single_mesh(args.mesh_path).copy()
    if args.scale != 1.0:
        mesh.apply_scale(args.scale)

    # Shift bounding-box bottom-center to origin (X=0, Y=0, Z_min=0)
    bounds = mesh.bounds
    center_xy = 0.5 * (bounds[0, :2] + bounds[1, :2])
    translation = np.array([-center_xy[0], -center_xy[1], -bounds[0, 2]])
    mesh.apply_translation(translation)

    extents = mesh.extents
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Sample horizontal Z-slices at 10%..90% height
    slice_heights = np.linspace(0.05 * extents[2], 0.95 * extents[2], 10)
    slice_summaries = []
    for z in slice_heights:
        section = mesh.section(plane_origin=[0, 0, float(z)], plane_normal=[0, 0, 1])
        if section is None:
            continue
        pts = section.vertices
        s_min = pts[:, :2].min(axis=0)
        s_max = pts[:, :2].max(axis=0)
        slice_summaries.append({
            "z_mm": round(float(z), 2),
            "x_min_mm": round(float(s_min[0]), 2),
            "x_max_mm": round(float(s_max[0]), 2),
            "x_span_mm": round(float(s_max[0] - s_min[0]), 2),
            "y_min_mm": round(float(s_min[1]), 2),
            "y_max_mm": round(float(s_max[1]), 2),
            "y_span_mm": round(float(s_max[1] - s_min[1]), 2),
        })

    summary = {
        "file": str(args.mesh_path),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "scale_applied": args.scale,
        "extents_mm": {
            "x_width": round(float(extents[0]), 2),
            "y_depth": round(float(extents[1]), 2),
            "z_height": round(float(extents[2]), 2),
        },
        "z_slices": slice_summaries,
    }

    summary_path = args.out_dir / "scan_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render clean orthographic silhouettes with millimeter grid for CAD reference
    verts = mesh.vertices
    if len(verts) > 60_000:
        rng = np.random.default_rng(42)
        verts = verts[rng.choice(len(verts), size=60_000, replace=False)]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=160)
    views = [
        ("Front (X vs Z)", verts[:, 0], verts[:, 2], "X (mm)", "Z (mm)"),
        ("Right (Y vs Z)", verts[:, 1], verts[:, 2], "Y (mm)", "Z (mm)"),
        ("Top (X vs Y)", verts[:, 0], verts[:, 1], "X (mm)", "Y (mm)"),
    ]
    for ax, (title, u, v, xlabel, ylabel) in zip(axes, views):
        ax.scatter(u, v, s=0.4, alpha=0.25, c="#1f77b4")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(
        f"{args.mesh_path.name} — {extents[0]:.1f} × {extents[1]:.1f} × {extents[2]:.1f} (assumed mm)",
        fontsize=12,
    )
    fig.tight_layout()
    ortho_path = args.out_dir / "orthographic_views.png"
    fig.savefig(ortho_path)
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    print(f"\nSaved orthographic reference views to: {ortho_path}")


if __name__ == "__main__":
    main()
