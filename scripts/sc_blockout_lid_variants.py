"""Generate 3 bare structural blockout variants (zero fillets/chamfers) of the Ball Jar Pump Lid
for user review BEFORE detailed dress-up.

Variants:
  - Variant 1: Horizontal Bolted Open U-Saddle (tubing up, 2x slotted M3 bolts, rear flank ports)
  - Variant 2: Toolless Drop-In Flange-Slot Cradle (0 screws — captures 4.0 mm flange in twin U-channels)
  - Variant 3: 90-deg Rolled Side-Exit Mount (tubing exits horizontally sideways -> 90-deg suction drop, straight discharge)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, List, Sequence

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, r"c:\Code\Antigravity CAD")
from antigravity_cad import sc_client as SC

SCRATCH = Path(
    r"C:\Users\Fish\.gemini\antigravity\brain\56ad3977-8f55-42a2-b00a-221570bccd94\scratch\variants"
)
SCRATCH.mkdir(parents=True, exist_ok=True)

COLOR_V1 = [42, 108, 102]   # Teal-Slate
COLOR_V2 = [58, 92, 134]    # Slate Blue
COLOR_V3 = [184, 108, 42]   # Warm Amber-Bronze
COLOR_PUMP_BLUE = [28, 118, 210]
COLOR_FLANGE_BLK = [36, 39, 44]
COLOR_MOTOR_SILV = [198, 204, 212]
COLOR_GLASS = [180, 220, 225]
COLOR_TIN_BAND = [195, 198, 202]

LID_OD = 68.8
BAND_CLEAR_OD = 58.6
RIM_THICK = 3.2
DECK_THICK = 5.0
MOTOR_OD = 27.55
BORE_R = (MOTOR_OD + 0.7) / 2.0  # 14.125
FLANGE_THICK = 4.0
FLANGE_W = 56.58


def _base_lid_cmds(body: str, color: List[int]) -> List[SC.Cmd]:
    return [
        SC.new_component(body, parent=0, activate=True, grounded=True),
        SC.cmd("sketch.create", plane="XY", name="Flange_Sk"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=LID_OD / 2.0, id="c0"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance=f"{RIM_THICK} mm", direction="positive", operation="new", body_name=body),
        SC.cmd("sketch.create", plane={"face": [0.0, 0.0, RIM_THICK]}, project_edges=False, name="Deck_Sk"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=BAND_CLEAR_OD / 2.0, id="c1"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance=f"{DECK_THICK - RIM_THICK} mm", direction="positive", operation="join", targets=[body]),
        SC.assign_appearance(bodies=[body], color=color),
    ]


def _jar_ref_cmds() -> List[SC.Cmd]:
    return [
        SC.new_component("Ref_Jar", parent=0, activate=True, grounded=True),
        SC.cmd("sketch.create", plane="XY", name="Glass_Sk"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=33.1, id="g0"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=60.85 / 2.0, id="g1"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="24 mm", direction="negative", operation="new", body_name="Ref_Glass"),
        SC.offset_plane("XY", f"{RIM_THICK} mm", name="Band_Pl"),
        SC.cmd("sketch.create", plane="Band_Pl", name="Band_Sk"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=36.1, id="b0"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=30.25, id="b1"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="1.4 mm", direction="positive", operation="new", body_name="Ref_Band"),
        SC.cmd("sketch.create", plane="Band_Pl", name="BandS_Sk"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=36.1, id="bs0"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=34.9, id="bs1"),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="14 mm", direction="negative", operation="join", targets=["Ref_Band"]),
        SC.assign_appearance(bodies=["Ref_Glass"], color=COLOR_GLASS, opacity=0.22),
        SC.assign_appearance(bodies=["Ref_Band"], color=COLOR_TIN_BAND, opacity=0.28),
    ]


def _pump_horiz_cmds(y_front: float, axis_z: float, rolled_90: bool = False) -> List[SC.Cmd]:
    """Reference Kamoer pump along Y (blue head toward +Y, motor toward -Y).
    If rolled_90=False: ears horizontal (+-X), tube ports UP (+Z).
    If rolled_90=True: ears vertical (+-Z), tube ports RIGHT (+X).
    """
    cmds: List[SC.Cmd] = [
        SC.new_component("Ref_Pump", parent=0, activate=True, grounded=True),
        SC.offset_plane("XZ", f"{y_front} mm", name="PF_Pl"),
        SC.cmd("sketch.create", plane="PF_Pl", name="PF_Sk"),
    ]
    if not rolled_90:
        pts = [
            [-28.29, -(axis_z - 3.5)], [-28.29, -(axis_z + 3.5)],
            [-16.0, -(axis_z + 18.0)], [16.0, -(axis_z + 18.0)],
            [28.29, -(axis_z + 3.5)], [28.29, -(axis_z - 3.5)],
            [8.0, -(axis_z - 21.5)], [-8.0, -(axis_z - 21.5)],
        ]
    else:
        # Rotated 90° CW looking from +Y (ports point toward +X, ears vertical +-Z!)
        # Original (x, dz) -> (dz, -x) so top (+dz) goes to +X!
        orig = [
            (-28.29, -3.5), (-28.29, 3.5),
            (-16.0, 18.0), (16.0, 18.0),
            (28.29, 3.5), (28.29, -3.5),
            (8.0, -21.5), (-8.0, -21.5),
        ]
        pts = [[dz, -(axis_z - ox)] for (ox, dz) in orig]

    cmds.extend([
        SC.cmd("sketch.line", points=pts, closed=True, infer=False),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance=f"{FLANGE_THICK} mm", direction="positive", operation="new", body_name="Ref_Flange"),
        SC.cmd("sketch.create", plane="PF_Pl", name="PM_Sk"),
        SC.cmd("sketch.circle.center", center=[0.0, -axis_z], radius=MOTOR_OD / 2.0),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="41.5 mm", direction="negative", operation="new", body_name="Ref_Motor"),
        SC.offset_plane("XZ", f"{y_front + FLANGE_THICK} mm", name="PH_Pl"),
        SC.cmd("sketch.create", plane="PH_Pl", name="PH_Sk"),
        SC.cmd("sketch.circle.center", center=[0.0, -axis_z], radius=16.4),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="20.0 mm", direction="positive", operation="new", body_name="Ref_Head"),
    ])
    if not rolled_90:
        cmds.extend([
            SC.offset_plane("XY", f"{axis_z + 12.0} mm", name="PP_Pl"),
            SC.cmd("sketch.create", plane="PP_Pl", name="PP_Sk"),
            SC.cmd("sketch.circle.center", center=[-9.0, y_front + FLANGE_THICK + 10.0], radius=3.5),
            SC.cmd("sketch.circle.center", center=[9.0, y_front + FLANGE_THICK + 10.0], radius=3.5),
            SC.cmd("sketch.finish"),
            SC.cmd("solid.extrude", distance="9.0 mm", direction="positive", operation="join", targets=["Ref_Head"]),
        ])
    else:
        # Ports exit horizontally toward +X from the right side of the blue head!
        cmds.extend([
            SC.offset_plane("YZ", "12.0 mm", name="PP_Pl"),
            SC.cmd("sketch.create", plane="PP_Pl", name="PP_Sk"),
            SC.cmd("sketch.circle.center", center=[y_front + FLANGE_THICK + 10.0, axis_z - 9.0], radius=3.5),
            SC.cmd("sketch.circle.center", center=[y_front + FLANGE_THICK + 10.0, axis_z + 9.0], radius=3.5),
            SC.cmd("sketch.finish"),
            SC.cmd("solid.extrude", distance="9.0 mm", direction="positive", operation="join", targets=["Ref_Head"]),
        ])
    cmds.extend([
        SC.assign_appearance(bodies=["Ref_Flange"], color=COLOR_FLANGE_BLK),
        SC.assign_appearance(bodies=["Ref_Motor"], color=COLOR_MOTOR_SILV),
        SC.assign_appearance(bodies=["Ref_Head"], color=COLOR_PUMP_BLUE),
    ])
    return cmds


def _add_ports(body: str, ports: Sequence[tuple[float, float]], vent: tuple[float, float]) -> List[SC.Cmd]:
    cmds: List[SC.Cmd] = [
        SC.cmd("sketch.create", plane={"face": [0.0, 20.0, DECK_THICK]}, project_edges=False, name="PortBoss_Sk"),
    ]
    for px, py in ports:
        cmds.append(SC.cmd("sketch.circle.center", center=[px, py], radius=4.5))
    cmds.extend([
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="8.0 mm", direction="positive", operation="join", targets=[body]),
        SC.cmd("sketch.create", plane={"face": [ports[0][0], ports[0][1], DECK_THICK + 8.0]}, project_edges=False, name="PortBore_Sk"),
    ])
    for px, py in ports:
        cmds.append(SC.cmd("sketch.circle.center", center=[px, py], radius=5.15 / 2.0))
    cmds.extend([
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="15.0 mm", direction="negative", operation="cut", targets=[body]),
        SC.cmd("sketch.create", plane={"face": [0.0, 20.0, DECK_THICK]}, project_edges=False, name="VentBoss_Sk"),
        SC.cmd("sketch.circle.center", center=[vent[0], vent[1]], radius=2.8),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="3.0 mm", direction="positive", operation="join", targets=[body]),
        SC.cmd("sketch.create", plane={"face": [vent[0], vent[1], DECK_THICK + 3.0]}, project_edges=False, name="VentBore_Sk"),
        SC.cmd("sketch.circle.center", center=[vent[0], vent[1]], radius=1.1),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="10.0 mm", direction="negative", operation="cut", targets=[body]),
    ])
    return cmds


def build_variant_1() -> List[SC.Cmd]:
    """Variant 1: Horizontal Bolted Open U-Saddle (Tubing UP, 2x Slotted M3, Rear Flank Ports)."""
    b = "Lid_V1_BoltedSaddle"
    az = 29.0
    cmds = _base_lid_cmds(b, COLOR_V1)
    # Bulkhead Y = -3..+3
    cmds.extend([
        SC.offset_plane("XZ", "3.0 mm", name="BH_Pl"),
        SC.cmd("sketch.create", plane="BH_Pl", name="BH_Sk"),
        SC.cmd("sketch.line", points=[
            [-26.2, -DECK_THICK], [26.2, -DECK_THICK], [28.9, -22.0], [28.9, -36.0], [BORE_R, -36.0], [BORE_R, -az]
        ], closed=False, infer=False),
        SC.cmd("sketch.line", points=[
            [-BORE_R, -az], [-BORE_R, -36.0], [-28.9, -36.0], [-28.9, -22.0], [-26.2, -DECK_THICK]
        ], closed=False, infer=False),
        SC.cmd("sketch.arc.center_point", center=[0.0, -az], start=[BORE_R, -az], end=[-BORE_R, -az]),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="6.0 mm", direction="negative", operation="join", targets=[b]),
        # M3 holes
        SC.cmd("sketch.create", plane="BH_Pl", name="M3_Sk"),
        SC.cmd("sketch.circle.center", center=[-24.75, -az], radius=1.7),
        SC.cmd("sketch.circle.center", center=[24.75, -az], radius=1.7),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="7.0 mm", direction="negative", operation="cut", targets=[b]),
        # Rear motor cradle Y = -3..-22.5
        SC.offset_plane("XZ", "-3.0 mm", name="CR_Pl"),
        SC.cmd("sketch.create", plane="CR_Pl", name="CR_Sk"),
        SC.cmd("sketch.line", points=[[-11.5, -DECK_THICK], [11.5, -DECK_THICK], [17.4, -az], [BORE_R, -az]], closed=False, infer=False),
        SC.cmd("sketch.line", points=[[-BORE_R, -az], [-17.4, -az], [-11.5, -DECK_THICK]], closed=False, infer=False),
        SC.cmd("sketch.arc.center_point", center=[0.0, -az], start=[BORE_R, -az], end=[-BORE_R, -az]),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="19.5 mm", direction="negative", operation="join", targets=[b]),
    ])
    cmds.extend(_add_ports(b, [(-20.2, -11.5), (20.2, -11.5)], (0.0, 20.0)))
    cmds.extend(_pump_horiz_cmds(3.0, az, rolled_90=False))
    cmds.extend(_jar_ref_cmds())
    cmds.append(SC.activate_component(0))
    return cmds


def build_variant_2() -> List[SC.Cmd]:
    """Variant 2: Toolless Drop-In Flange-Slot Cradle (0 Screws — Twin U-Channels Capture 4.0mm Flange!)."""
    b = "Lid_V2_ToollessSlot"
    az = 29.0
    # Flange sits at Y = +1.0 .. +5.0 mm (4.0 mm thick), captured between rear wall (Y=-3..+0.8) & front cheek ears (Y=+5.2..+9.0)!
    cmds = _base_lid_cmds(b, COLOR_V2)
    # 1. Rear flange wall (Y = -3.0 .. +0.85 mm)
    cmds.extend([
        SC.offset_plane("XZ", "0.85 mm", name="RW_Pl"),
        SC.cmd("sketch.create", plane="RW_Pl", name="RW_Sk"),
        SC.cmd("sketch.line", points=[
            [-26.0, -DECK_THICK], [26.0, -DECK_THICK], [28.6, -22.0], [28.6, -34.0], [BORE_R, -34.0], [BORE_R, -az]
        ], closed=False, infer=False),
        SC.cmd("sketch.line", points=[
            [-BORE_R, -az], [-BORE_R, -34.0], [-28.6, -34.0], [-28.6, -22.0], [-26.0, -DECK_THICK]
        ], closed=False, infer=False),
        SC.cmd("sketch.arc.center_point", center=[0.0, -az], start=[BORE_R, -az], end=[-BORE_R, -az]),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="3.85 mm", direction="negative", operation="join", targets=[b]),
        # 2. Front flange capture cheeks (Y = +5.15 .. +8.65 mm, open 35 mm center gap so blue head clears!)
        SC.offset_plane("XZ", "5.15 mm", name="FW_Pl"),
        SC.cmd("sketch.create", plane="FW_Pl", name="FW_Sk"),
        SC.cmd("sketch.line", points=[[-26.0, -DECK_THICK], [-19.5, -DECK_THICK], [-19.5, -34.0], [-27.8, -34.0], [-27.8, -22.0]], closed=True, infer=False),
        SC.cmd("sketch.line", points=[[19.5, -DECK_THICK], [26.0, -DECK_THICK], [27.8, -22.0], [27.8, -34.0], [19.5, -34.0]], closed=True, infer=False),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="3.5 mm", direction="positive", operation="join", targets=[b]),
        # 3. Side retention stop ribs connecting front & rear walls at X = ±28.6 (keeps flange centered in X!)
        SC.offset_plane("XZ", "8.65 mm", name="SS_Pl"),
        SC.cmd("sketch.create", plane="SS_Pl", name="SS_Sk"),
        SC.cmd("sketch.line", points=[[-28.8, -DECK_THICK], [-28.8, -34.0], [-28.45, -34.0], [-28.45, -DECK_THICK]], closed=True, infer=False),
        SC.cmd("sketch.finish"),
        # Better: bridge the bottom pocket floor at Y = +0.85..+5.15 (Z=5..7.2) so flange drops in & stops cleanly!
        SC.cmd("sketch.create", plane={"face": [0.0, 20.0, DECK_THICK]}, project_edges=False, name="SlotSide_Sk"),
        SC.cmd("sketch.rectangle.two_point", p1=[-28.6, -3.0], p2=[-28.4, 8.65]),  # dummy skip? no, use outer side wings!
        SC.cmd("sketch.finish"),
    ])
    # Replace dummy SlotSide_Sk cleanly:
    cmds = cmds[:-4]
    cmds.extend([
        # Rear motor cradle Y = -3.0 .. -22.5
        SC.offset_plane("XZ", "-3.0 mm", name="CR2_Pl"),
        SC.cmd("sketch.create", plane="CR2_Pl", name="CR2_Sk"),
        SC.cmd("sketch.line", points=[[-11.5, -DECK_THICK], [11.5, -DECK_THICK], [17.4, -az], [BORE_R, -az]], closed=False, infer=False),
        SC.cmd("sketch.line", points=[[-BORE_R, -az], [-17.4, -az], [-11.5, -DECK_THICK]], closed=False, infer=False),
        SC.cmd("sketch.arc.center_point", center=[0.0, -az], start=[BORE_R, -az], end=[-BORE_R, -az]),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="19.5 mm", direction="negative", operation="join", targets=[b]),
    ])
    cmds.extend(_add_ports(b, [(-20.2, -12.5), (20.2, -12.5)], (0.0, 20.0)))
    cmds.extend(_pump_horiz_cmds(1.0, az, rolled_90=False))
    cmds.extend(_jar_ref_cmds())
    cmds.append(SC.activate_component(0))
    return cmds


def build_variant_3() -> List[SC.Cmd]:
    """Variant 3: 90-deg Rolled Side-Exit Mount (Horizontal Tubing Exit -> 90-deg Suction Drop, Straight Discharge)."""
    b = "Lid_V3_SideExit90"
    # Ears are VERTICAL (+-Z, 56.58 mm span -> half = 28.29 mm).
    # Put pump shaft at Z = 35.5 mm so bottom ear tip sits at Z = 7.2 mm (2.2 mm above Z=5.0 deck!).
    # Top ear sits at Z = 63.8 mm; bulkhead is narrow in X (only 36 mm wide -> HUGE open deck on +X and -X!).
    az = 35.5
    cmds = _base_lid_cmds(b, COLOR_V3)
    cmds.extend([
        # Vertical slim bulkhead tower Y = -3.0 .. +3.0 mm, X = -18.5 .. +18.5 mm, Z = 5 .. 65.5 mm
        # With semicircular saddle + upper M3 tower! Wait: open on +X side so pump slides in sideways?
        # Even cleaner: full narrow vertical bulkhead (X=-18..+18) with circular motor bore (Ø28.25) + top/bottom M3 holes at X=0, Z=35.5±24.75 (Z=10.75 and Z=60.25)!
        SC.offset_plane("XZ", "3.0 mm", name="BH3_Pl"),
        SC.cmd("sketch.create", plane="BH3_Pl", name="BH3_Sk"),
        SC.cmd("sketch.line", points=[
            [-18.5, -DECK_THICK], [18.5, -DECK_THICK], [18.5, -50.0], [10.0, -65.0], [-10.0, -65.0], [-18.5, -50.0]
        ], closed=True, infer=False),
        SC.cmd("sketch.circle.center", center=[0.0, -az], radius=BORE_R),
        SC.cmd("sketch.circle.center", center=[0.0, -(az - 24.75)], radius=1.7),
        SC.cmd("sketch.circle.center", center=[0.0, -(az + 24.75)], radius=1.7),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="6.0 mm", direction="negative", operation="join", targets=[b]),
        # Rear motor cradle Y = -3.0 .. -22.5 (Z = 5 .. 35.5)
        SC.offset_plane("XZ", "-3.0 mm", name="CR3_Pl"),
        SC.cmd("sketch.create", plane="CR3_Pl", name="CR3_Sk"),
        SC.cmd("sketch.line", points=[[-12.0, -DECK_THICK], [12.0, -DECK_THICK], [17.4, -az], [BORE_R, -az]], closed=False, infer=False),
        SC.cmd("sketch.line", points=[[-BORE_R, -az], [-17.4, -az], [-12.0, -DECK_THICK]], closed=False, infer=False),
        SC.cmd("sketch.arc.center_point", center=[0.0, -az], start=[BORE_R, -az], end=[-BORE_R, -az]),
        SC.cmd("sketch.finish"),
        SC.cmd("solid.extrude", distance="19.5 mm", direction="negative", operation="join", targets=[b]),
    ])
    # Look at the HUGE open deck right underneath the +X horizontal tube ports (X=+22, Y=+10) and opposite side (X=-22, Y=+10)!
    cmds.extend(_add_ports(b, [(22.0, 8.0), (-22.0, 8.0)], (0.0, 22.0)))
    cmds.extend(_pump_horiz_cmds(3.0, az, rolled_90=True))
    cmds.extend(_jar_ref_cmds())
    cmds.append(SC.activate_component(0))
    return cmds


def render_variant(name: str, cmds: List[SC.Cmd]) -> tuple[Path, Path]:
    sc_path = SCRATCH / f"{name}.sc"
    SC.run_script(cmds, save_file=sc_path, param_check="warn", force_overwrite=True, backup=False, track_baseline=False)
    iso_png = SCRATCH / f"{name}_iso.png"
    side_png = SCRATCH / f"{name}_side.png"
    for out_p, view in [(iso_png, "iso"), (side_png, "front")]:
        subprocess.run(
            [SC.SC_EXE, "snapshot", str(sc_path), "--out", str(out_p), "--width", "800", "--height", "640", "--no-grid", "--view", view],
            check=True,
        )
    return iso_png, side_png


def make_sheet(panels: List[tuple[str, str, Path, Path]], out_png: Path) -> None:
    w, h = 800, 640
    header_h = 84
    sheet = Image.new("RGB", (w * 3, h * 2 + header_h), (244, 246, 249))
    draw = ImageDraw.Draw(sheet)
    try:
        font_title = ImageFont.truetype("arialbd.ttf", 26)
        font_sub = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    for col, (title, subtitle, iso_p, side_p) in enumerate(panels):
        x0 = col * w
        draw.rectangle([x0 + 4, 4, x0 + w - 4, header_h - 4], fill=(32, 42, 52))
        draw.text((x0 + 18, 12), title, fill=(255, 255, 255), font=font_title)
        draw.text((x0 + 18, 48), subtitle, fill=(195, 215, 230), font=font_sub)
        im_iso = Image.open(iso_p).resize((w, h))
        im_side = Image.open(side_p).resize((w, h))
        sheet.paste(im_iso, (x0, header_h))
        sheet.paste(im_side, (x0, header_h + h))
        draw.rectangle([x0, 0, x0 + w - 1, h * 2 + header_h - 1], outline=(180, 188, 196), width=2)
    sheet.save(out_png)
    print(f"Saved comparison sheet -> {out_png}")


def main() -> None:
    p1 = render_variant("v1_bolted_saddle", build_variant_1())
    p2 = render_variant("v2_toolless_slot", build_variant_2())
    p3 = render_variant("v3_side_exit_90", build_variant_3())
    sheet_path = SCRATCH / "blockout_variants_comparison.png"
    make_sheet(
        [
            ("VARIANT 1: Bolted Open U-Saddle", "2x M3 slots | Tubing UP | H=50mm | 0% overhang", *p1),
            ("VARIANT 2: Toolless Drop-In Slot", "0 screws (4.2mm flange slot) | Tubing UP | Instant lift-out", *p2),
            ("VARIANT 3: 90-deg Side-Exit Tower", "Tubing exits HORIZONTAL -> 90-deg drop, straight to slide", *p3),
        ],
        sheet_path,
    )


if __name__ == "__main__":
    main()
