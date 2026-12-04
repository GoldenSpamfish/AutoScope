"""Parametric SolidCraft builder for the Ball Regular Mouth Jar Peristaltic Pump Lid Insert.

Creates `cad/Ball Jar Pump Lid.sc` containing:
  1. `Ball_Jar_Pump_Lid`   - 3D-printable one-piece Regular Mouth Ball jar lid insert
                             that clamps under the standard metal screw band, holds a
                             Kamoer NKP-DC-S10B peristaltic pump dry & horizontally
                             balanced above the jar, and routes 5 mm OD / 3 mm ID
                             silicone suction + return tubing plus an air breather port.
  2. `Ref_Kamoer_NKP_Pump` - Non-printable caliper-measured reference model of the
                             Kamoer NKP-DC-S10B (motor OD 27.55 mm, flange 56.58 x 4.00 mm).
  3. `Ref_Ball_Jar_Neck`   - Non-printable translucent reference of the Ball Regular Mouth
                             glass rim (ID 60.85 mm) and metal screw band (top aperture ~60.5 mm).

SolidCraft Plane Axis Conventions:
  - XY: (u, v) = (+X, +Y), normal = +Z
  - XZ: (u, v) = (+X, -Z), normal = +Y  (so world Z -> sketch v = -Z; +offset -> +Y)
  - YZ: (u, v) = (+Y, +Z), normal = +X

Run:
  $env:PYTHONPATH = "c:\\Code\\Antigravity CAD"
  C:\\Code\\Microscope\\tools\\onshape-mcp\\.venv\\Scripts\\python.exe scripts/build_ball_jar_pump_lid.py
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

sys.path.insert(0, r"c:\Code\Antigravity CAD")
from antigravity_cad import sc_client as SC

REPO_ROOT = Path(r"c:\Code\Microscope")
OUT_SC = REPO_ROOT / "cad" / "Ball Jar Pump Lid.sc"
OUT_STL = REPO_ROOT / "exports" / "Ball_Jar_Pump_Lid.stl"
SNAP_DIR = Path(
    r"C:\Users\Fish\.gemini\antigravity\brain\56ad3977-8f55-42a2-b00a-221570bccd94\scratch\lid_snaps"
)

BODY_LID = "Ball_Jar_Pump_Lid"
BODY_PUMP_MOTOR = "Ref_Pump_Motor"
BODY_PUMP_FLANGE = "Ref_Pump_Flange"
BODY_PUMP_HEAD = "Ref_Pump_Head"
BODY_JAR_GLASS = "Ref_Ball_Jar_Glass"
BODY_JAR_BAND = "Ref_Ball_Metal_Band"

COLOR_LID = [42, 108, 102]       # Microscope project signature Teal-Slate
COLOR_PUMP_BLUE = [28, 118, 210] # Kamoer NKP Royal Blue head
COLOR_FLANGE_BLK = [36, 39, 44]  # Matte Black mounting plate
COLOR_MOTOR_SILV = [198, 204, 212]
COLOR_GLASS = [180, 220, 225]
COLOR_TIN_BAND = [195, 198, 202]

# Nominal parameter values (mm)
LID_OD = 68.8
BAND_CLEAR_OD = 58.6
RIM_THICK = 3.2
DECK_THICK = 5.0

MOTOR_OD = 27.55
MOTOR_CLEAR = 0.35
BORE_DIA = MOTOR_OD + 2.0 * MOTOR_CLEAR  # 28.25
BORE_R = BORE_DIA / 2.0                  # 14.125

FLANGE_THICK = 4.0
FLANGE_WIDTH = 56.58
PUMP_HOLE_PITCH = 49.5
SLOT_TRAVEL = 1.8                        # +/-0.9 mm per side -> fits 47.7..51.3 mm pitch!
M3_CLEAR_DIA = 3.3

PUMP_AXIS_Z = 29.0                       # +1.0 mm clearance between black flange bottom (Z=7.5) and R1.5 base fillet (Z=6.5)
BULKHEAD_BASE_HALF_W = 26.2              # Tapered base sits 3.0 mm inside Ø58.6 deck for 360° rolling fillet!
BULKHEAD_HALF_W = 28.9                   # Upper ear width (57.8 mm) strictly inside Ø58.6 band aperture!
BULKHEAD_FLARE_Z = 22.0                  # Gentle 9.0° flare from Z=5.0 -> Z=22.0 (100% zero-overhang FDM)
BULKHEAD_TOP_Z = 36.0
BULKHEAD_Y_FRONT = 3.0
BULKHEAD_THICK = 6.0                     # Y = -3.0 .. +3.0 mm
BULKHEAD_Y_BACK = BULKHEAD_Y_FRONT - BULKHEAD_THICK  # -3.0

CRADLE_LEN = 19.5                        # Y = -3.0 .. -22.5 mm
CRADLE_REAR_Y = BULKHEAD_Y_BACK - CRADLE_LEN         # -22.5
CRADLE_BASE_HALF_W = 11.5                # Sculpted flared cheek base at Z=5.0
CRADLE_TOP_HALF_W = 17.5                 # Outer cradle wall at Z=25.5 (wall >= 3.8 mm; R=28.5 < 29.3!)
CRADLE_TOP_Z = 25.5                      # Lower 151° motor wrap (eliminates 0° tangent cusp at bulkhead bore!)
CRADLE_BORE_X = math.sqrt(BORE_R ** 2 - (PUMP_AXIS_Z - CRADLE_TOP_Z) ** 2)  # 13.6845 mm

PORT_X = 20.2
PORT_Y = -11.5
PORT_BOSS_OD = 9.0
PORT_BOSS_Z = 13.0
TUBE_PORT_DIA = 5.15

VENT_Y = 20.0
VENT_BOSS_OD = 5.6
VENT_BOSS_Z = 8.0
VENT_DIA = 2.2

CABLE_HOLE_Y = -14.5
CABLE_HOLE_Z = 9.5
CABLE_HOLE_DIA = 4.0


def _hv(line_id: str, mode: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.horizontal_vertical", line=line_id, mode=mode)


def _hv_pts(p1: str, p2: str, mode: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.horizontal_vertical", points=[p1, p2], mode=mode)


def _coincident(a: str, b: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.coincident", a=a, b=b)


def _concentric(a: str, b: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.concentric", a=a, b=b)


def _collinear(a: str, b: str) -> SC.Cmd:
    return SC.cmd("sketch.constraint.collinear", a=a, b=b)


def _equal(curves: Sequence[str]) -> SC.Cmd:
    return SC.cmd("sketch.constraint.equal", curves=list(curves))


def _dim(entities: Sequence[Any], value: str, dim_type: str = "distance") -> SC.Cmd:
    return SC.cmd("sketch.dimension", entities=list(entities), type=dim_type, value=value)


def _fillet(
    edges: Sequence[Any],
    radius: float,
    *,
    body: str,
    tangent_chain: bool = True,
    corner: str = "rolling",
    name: str,
) -> SC.Cmd:
    return SC.cmd(
        "solid.fillet",
        edges=list(edges),
        radius=f"{radius:.4f} mm",
        body=body,
        tangent_chain=tangent_chain,
        corner=corner,
        fit="exact",
        name=name,
    )


def _chamfer(
    edges: Sequence[Any],
    distance: float,
    *,
    body: str,
    tangent_chain: bool = True,
    name: str,
) -> SC.Cmd:
    return SC.cmd(
        "solid.chamfer",
        edges=list(edges),
        distance=f"{distance:.4f} mm",
        body=body,
        tangent_chain=tangent_chain,
        name=name,
    )


def build_parameters() -> List[SC.Cmd]:
    return [
        SC.add_param("lid_od", f"{LID_OD} mm", "mm", "Ball Regular Mouth flat lid clamping flange OD"),
        SC.add_param("band_clear_od", f"{BAND_CLEAR_OD} mm", "mm", "Max upper superstructure OD clearing ~60.5 mm metal band opening"),
        SC.add_param("rim_thick", f"{RIM_THICK} mm", "mm", "Outer lid clamping rim thickness"),
        SC.add_param("deck_thick", f"{DECK_THICK} mm", "mm", "Center deck thickness above Z=0 print bed"),
        SC.add_param("motor_od", f"{MOTOR_OD} mm", "mm", "Measured Kamoer NKP-DC-S10B brushed motor can OD"),
        SC.add_param("motor_clear", f"{MOTOR_CLEAR} mm", "mm", "Radial FDM clearance around motor can"),
        SC.add_param("flange_thick", f"{FLANGE_THICK} mm", "mm", "Measured Kamoer black mounting flange thickness"),
        SC.add_param("flange_width", f"{FLANGE_WIDTH} mm", "mm", "Measured Kamoer black mounting flange ear-to-ear span"),
        SC.add_param("pump_hole_pitch", f"{PUMP_HOLE_PITCH} mm", "mm", "Nominal M3 mounting hole pitch (slotted +/-0.9 mm per side)"),
        SC.add_param("slot_travel", f"{SLOT_TRAVEL} mm", "mm", "M3 mounting slot center-to-center adjustment length"),
        SC.add_param("m3_clear_dia", f"{M3_CLEAR_DIA} mm", "mm", "M3 clearance slot height"),
        SC.add_param("pump_axis_z", f"{PUMP_AXIS_Z} mm", "mm", "Pump shaft axis height above Z=0 lid bottom"),
        SC.add_param("bulkhead_base_half_w", f"{BULKHEAD_BASE_HALF_W} mm", "mm", "Tapered bulkhead deck base half-width (leaves deck fillet land)"),
        SC.add_param("bulkhead_half_w", f"{BULKHEAD_HALF_W} mm", "mm", "Upper pump bulkhead ear half-width (fits inside band_clear_od)"),
        SC.add_param("bulkhead_flare_z", f"{BULKHEAD_FLARE_Z} mm", "mm", "Z height where tapered bulkhead side flare reaches full ear width"),
        SC.add_param("bulkhead_top_z", f"{BULKHEAD_TOP_Z} mm", "mm", "Top height of open-top U-saddle bulkhead"),
        SC.add_param("bulkhead_y_front", f"{BULKHEAD_Y_FRONT} mm", "mm", "Front +Y face where pump flange bolts"),
        SC.add_param("bulkhead_thick", f"{BULKHEAD_THICK} mm", "mm", "Pump mounting bulkhead thickness"),
        SC.add_param("cradle_len", f"{CRADLE_LEN} mm", "mm", "Rear motor cradle support length behind bulkhead"),
        SC.add_param("cradle_base_half_w", f"{CRADLE_BASE_HALF_W} mm", "mm", "Motor cradle sculpted base half-width on deck"),
        SC.add_param("cradle_top_half_w", f"{CRADLE_TOP_HALF_W} mm", "mm", "Motor cradle cheek outer half-width"),
        SC.add_param("cradle_top_z", f"{CRADLE_TOP_Z} mm", "mm", "Motor cradle cheek top height (151 deg motor wrap)"),
        SC.add_param("port_x", f"{PORT_X} mm", "mm", "Lateral X offset for suction (-X) and return (+X) tubing ports"),
        SC.add_param("port_y", f"{PORT_Y} mm", "mm", "Fore-aft Y offset for suction and return tubing ports"),
        SC.add_param("port_boss_od", f"{PORT_BOSS_OD} mm", "mm", "Outer diameter of raised tubing strain-relief collars"),
        SC.add_param("port_boss_z", f"{PORT_BOSS_Z} mm", "mm", "Top Z height of raised tubing strain-relief collars"),
        SC.add_param("tube_port_dia", f"{TUBE_PORT_DIA} mm", "mm", "Snug pass-through bore for 5.0 mm OD silicone tubing"),
        SC.add_param("vent_y", f"{VENT_Y} mm", "mm", "Front Y position of pressure-equalization breather vent"),
        SC.add_param("vent_boss_od", f"{VENT_BOSS_OD} mm", "mm", "Breather splash-guard collar OD"),
        SC.add_param("vent_boss_z", f"{VENT_BOSS_Z} mm", "mm", "Breather splash-guard collar top Z"),
        SC.add_param("vent_dia", f"{VENT_DIA} mm", "mm", "Breather air vent hole diameter"),
        SC.add_param("cable_hole_y", f"{CABLE_HOLE_Y} mm", "mm", "Rear cradle cable-tie hole Y coordinate"),
        SC.add_param("cable_hole_z", f"{CABLE_HOLE_Z} mm", "mm", "Rear cradle cable-tie hole Z coordinate"),
        SC.add_param("cable_hole_dia", f"{CABLE_HOLE_DIA} mm", "mm", "Rear cradle 12V wire zip-tie pass-through diameter"),
    ]


def build_lid_commands(*, add_dressup: bool = True) -> List[SC.Cmd]:
    cmds: List[SC.Cmd] = [
        SC.new_component(BODY_LID, parent=0, activate=True, grounded=True),
    ]

    # ------------------------------------------------------------------
    # 1. Base Clamping Flange (Z = 0 .. rim_thick, Ø68.8 mm)
    # ------------------------------------------------------------------
    cmds.extend([
        SC.cmd("sketch.create", plane="XY", name="Lid_Flange_Sk"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=LID_OD / 2.0, id="c_flange"),
        _coincident("c_flange.center", "origin"),
        _dim(["c_flange"], "lid_od", "diameter"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="rim_thick",
            direction="positive",
            operation="new",
            body_name=BODY_LID,
            name="Lid_Flange_Ext",
        ),
    ])

    # ------------------------------------------------------------------
    # 2. Raised Aperture Center Deck (Z = rim_thick .. deck_thick, Ø58.6 mm)
    # ------------------------------------------------------------------
    cmds.extend([
        SC.cmd("sketch.create", plane={"face": [0.0, 0.0, RIM_THICK]}, project_edges=False, name="Lid_Deck_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[{"edge": [LID_OD / 2.0, 0.0, RIM_THICK]}],
            construction=True,
            projection_link=True,
        ),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=BAND_CLEAR_OD / 2.0, id="c_deck"),
        _concentric("c_deck", "c1"),
        _dim(["c_deck"], "band_clear_od", "diameter"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="deck_thick - rim_thick",
            direction="positive",
            operation="join",
            targets=[BODY_LID],
            name="Lid_Deck_Ext",
        ),
    ])

    # ------------------------------------------------------------------
    # 3. Vertical Pump Mounting Bulkhead (Sculpted Open-Top U-Saddle, Y = -3.0 .. +3.0 mm)
    #    Gentle 9° flared sides from ±26.2 mm at Z=5 to ±28.9 mm at Z=22,
    #    plus R2.5 mm sketch fillets on upper ear corners -> 360° continuous base fillet!
    # ------------------------------------------------------------------
    cmds.extend([
        SC.offset_plane("XZ", "bulkhead_y_front", name="Bulkhead_Front_Plane"),
        SC.cmd("sketch.create", plane="Bulkhead_Front_Plane", name="Bulkhead_USaddle_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[{"face": [0.0, 0.0, DECK_THICK]}],
            construction=True,
            projection_link=True,
        ),
        SC.cmd(
            "sketch.line",
            points=[
                [-BULKHEAD_BASE_HALF_W, -DECK_THICK],    # b0: bottom horiz on deck (Z=5)
                [BULKHEAD_BASE_HALF_W, -DECK_THICK],     # b1r: right gentle 9° flare
                [BULKHEAD_HALF_W, -BULKHEAD_FLARE_Z],    # b1: right outer ear vert
                [BULKHEAD_HALF_W, -BULKHEAD_TOP_Z],      # b2: right ear top horiz (Z=36)
                [BORE_R, -BULKHEAD_TOP_Z],               # b3: right bore cheek vert
                [BORE_R, -PUMP_AXIS_Z],
            ],
            closed=False,
            infer=False,
            ids=["b0", "b1r", "b1", "b2", "b3"],
        ),
        SC.cmd(
            "sketch.line",
            points=[
                [-BORE_R, -PUMP_AXIS_Z],                 # b4: left bore cheek vert
                [-BORE_R, -BULKHEAD_TOP_Z],              # b5: left ear top horiz
                [-BULKHEAD_HALF_W, -BULKHEAD_TOP_Z],     # b6: left outer ear vert
                [-BULKHEAD_HALF_W, -BULKHEAD_FLARE_Z],   # b6l: left gentle 9° flare
                [-BULKHEAD_BASE_HALF_W, -DECK_THICK],
            ],
            closed=False,
            infer=False,
            ids=["b4", "b5", "b6", "b6l"],
        ),
        SC.cmd(
            "sketch.arc.center_point",
            center=[0.0, -PUMP_AXIS_Z],
            start=[BORE_R, -PUMP_AXIS_Z],
            end=[-BORE_R, -PUMP_AXIS_Z],
            id="a_bore",
        ),
        _coincident("b6l.end", "b0.start"),
        _coincident("a_bore.start", "b3.end"),
        _coincident("a_bore.end", "b4.start"),
        *[_hv(eid, "horizontal") for eid in ("b0", "b2", "b5")],
        *[_hv(eid, "vertical") for eid in ("b1", "b3", "b4", "b6")],
        _hv_pts("a_bore.center", "b3.end", "horizontal"),
        _hv_pts("a_bore.center", "b4.start", "horizontal"),
        _hv_pts("a_bore.center", "origin", "vertical"),
        _collinear("b0", "l1"),
        _hv_pts("b2.start", "b5.end", "horizontal"),
        _hv_pts("b1.start", "b6.end", "horizontal"),
        _equal(["b2", "b5"]),
        _equal(["b1r", "b6l"]),
        _dim(["a_bore"], "(motor_od + 2 * motor_clear) / 2", "radius"),
        _dim(["a_bore.center", "b0"], "pump_axis_z - deck_thick", "vertical"),
        _dim(["b0"], "2 * bulkhead_base_half_w", "distance"),
        _dim(["b1", "b6"], "2 * bulkhead_half_w", "distance"),
        _dim(["b1.start", "b0"], "bulkhead_flare_z - deck_thick", "vertical"),
        _dim(["b2", "b0"], "bulkhead_top_z - deck_thick", "vertical"),
        # Smooth R2.5 mm outer ear corners + R1.5 mm inner bore-top corners + R3.0 mm flare knees (zero 3-way corners!)
        SC.cmd("sketch.fillet", points=["b1.end", "b5.end"], radius="2.5 mm"),
        SC.cmd("sketch.fillet", points=["b2.end", "b4.end"], radius="1.5 mm"),
        SC.cmd("sketch.fillet", points=["b1r.end", "b6.end"], radius="3.0 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="bulkhead_thick",
            direction="negative",
            operation="join",
            targets=[BODY_LID],
            name="Bulkhead_USaddle_Ext",
        ),
    ])

    # ------------------------------------------------------------------
    # 4. Horizontal M3 Mounting Slots on Bulkhead Front Plane (Y = +3.0 mm)
    #    Two cleanly constrained oblong slots spanning 47.7..51.3 mm pitch!
    # ------------------------------------------------------------------
    slot_cx = PUMP_HOLE_PITCH / 2.0        # 24.75
    slot_hl = SLOT_TRAVEL / 2.0            # 0.90
    slot_r = M3_CLEAR_DIA / 2.0            # 1.65

    def _hslot_cmds(prefix: str, cx: float, is_left: bool) -> List[SC.Cmd]:
        x0 = cx - slot_hl
        x1 = cx + slot_hl
        cy = -PUMP_AXIS_Z
        return [
            SC.cmd("sketch.line", points=[[x0, cy - slot_r], [x1, cy - slot_r]], closed=False, infer=False, ids=[f"{prefix}_top"]),
            SC.cmd("sketch.line", points=[[x1, cy + slot_r], [x0, cy + slot_r]], closed=False, infer=False, ids=[f"{prefix}_bot"]),
            SC.cmd("sketch.arc.center_point", center=[x0, cy], start=[x0, cy + slot_r], end=[x0, cy - slot_r], id=f"{prefix}_al"),
            SC.cmd("sketch.arc.center_point", center=[x1, cy], start=[x1, cy - slot_r], end=[x1, cy + slot_r], id=f"{prefix}_ar"),
            _coincident(f"{prefix}_al.end", f"{prefix}_top.start"),
            _coincident(f"{prefix}_ar.start", f"{prefix}_top.end"),
            _coincident(f"{prefix}_ar.end", f"{prefix}_bot.start"),
            _coincident(f"{prefix}_al.start", f"{prefix}_bot.end"),
            _hv(f"{prefix}_top", "horizontal"),
            _hv(f"{prefix}_bot", "horizontal"),
            _hv_pts(f"{prefix}_al.center", f"{prefix}_top.start", "vertical"),
            _hv_pts(f"{prefix}_ar.center", f"{prefix}_top.end", "vertical"),
            _hv_pts(f"{prefix}_al.center", f"{prefix}_bot.end", "vertical"),
            _hv_pts(f"{prefix}_ar.center", f"{prefix}_bot.start", "vertical"),
            _hv_pts(f"{prefix}_al.center", "a1.center", "horizontal"),
            _hv_pts(f"{prefix}_ar.center", "a1.center", "horizontal"),
            _equal([f"{prefix}_al", f"{prefix}_ar"]),
            _dim([f"{prefix}_al"], "m3_clear_dia / 2", "radius"),
            _dim([f"{prefix}_top"], "slot_travel", "distance"),
            _dim(
                [f"{prefix}_ar.center", "a1.center"] if is_left else ["a1.center", f"{prefix}_al.center"],
                "(pump_hole_pitch - slot_travel) / 2",
                "horizontal",
            ),
        ]

    cmds.extend([
        SC.cmd("sketch.create", plane="Bulkhead_Front_Plane", name="Bulkhead_M3Slots_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[{"edge": [0.0, BULKHEAD_Y_FRONT, PUMP_AXIS_Z - BORE_R]}],
            construction=True,
            projection_link=True,
        ),
        *_hslot_cmds("sl", -slot_cx, is_left=True),
        *_hslot_cmds("sr", slot_cx, is_left=False),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="bulkhead_thick + 0.5 mm",
            direction="negative",
            operation="cut",
            targets=[BODY_LID],
            name="Bulkhead_M3Slots_Cut",
        ),
    ])

    # ------------------------------------------------------------------
    # 5. Sculpted Rear Motor Cradle (Y = -3.0 .. -22.5 mm, <15° self-supporting flare!)
    # ------------------------------------------------------------------
    cmds.extend([
        SC.offset_plane("XZ", "bulkhead_y_front - bulkhead_thick", name="Bulkhead_Back_Plane"),
        SC.cmd("sketch.create", plane="Bulkhead_Back_Plane", name="Motor_Cradle_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[
                {"edge": [0.0, BULKHEAD_Y_BACK, PUMP_AXIS_Z - BORE_R]},
                {"face": [0.0, 15.0, DECK_THICK]},
            ],
            construction=True,
            projection_link=True,
        ),
        SC.cmd(
            "sketch.line",
            points=[
                [-CRADLE_BASE_HALF_W, -DECK_THICK],    # cr0: bottom horiz on deck
                [CRADLE_BASE_HALF_W, -DECK_THICK],     # cr1: right flared cheek
                [CRADLE_TOP_HALF_W, -CRADLE_TOP_Z],    # cr2: right top flat
                [CRADLE_BORE_X, -CRADLE_TOP_Z],
            ],
            closed=False,
            infer=False,
            ids=["cr0", "cr1", "cr2"],
        ),
        SC.cmd(
            "sketch.line",
            points=[
                [-CRADLE_BORE_X, -CRADLE_TOP_Z],       # cr3: left top flat
                [-CRADLE_TOP_HALF_W, -CRADLE_TOP_Z],   # cr4: left flared cheek
                [-CRADLE_BASE_HALF_W, -DECK_THICK],
            ],
            closed=False,
            infer=False,
            ids=["cr3", "cr4"],
        ),
        SC.cmd(
            "sketch.arc.center_point",
            center=[0.0, -PUMP_AXIS_Z],
            start=[CRADLE_BORE_X, -CRADLE_TOP_Z],
            end=[-CRADLE_BORE_X, -CRADLE_TOP_Z],
            id="a_cradle",
        ),
        _coincident("cr4.end", "cr0.start"),
        _coincident("a_cradle.start", "cr2.end"),
        _coincident("a_cradle.end", "cr3.start"),
        _concentric("a_cradle", "a1"),
        _equal(["a_cradle", "a1"]),
        *[_hv(eid, "horizontal") for eid in ("cr0", "cr2", "cr3")],
        _hv_pts("cr2.end", "cr3.start", "horizontal"),
        _collinear("cr0", "l1"),
        _equal(["cr2", "cr3"]),
        _equal(["cr1", "cr4"]),
        _dim(["cr0"], "2 * cradle_base_half_w", "distance"),
        _dim(["cr2.start", "cr3.end"], "2 * cradle_top_half_w", "horizontal"),
        _dim(["cr2", "cr0"], "cradle_top_z - deck_thick", "vertical"),
        # Soft R1.2 mm sketch fillets on cradle top outer cheeks
        SC.cmd("sketch.fillet", points=["cr1.end", "cr3.end"], radius="1.2 mm"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="cradle_len",
            direction="negative",
            operation="join",
            targets=[BODY_LID],
            name="Motor_Cradle_Ext",
        ),
    ])

    # ------------------------------------------------------------------
    # 6. Rear Motor Cradle 12V Wire Zip-Tie Pass-Through Hole (Y=-14.5, Z=9.5)
    # ------------------------------------------------------------------
    cmds.extend([
        SC.cmd("sketch.create", plane="YZ", name="Cradle_CableTie_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[{"face": [0.0, CRADLE_REAR_Y, 10.0]}, {"face": [0.0, 15.0, DECK_THICK]}],
            construction=True,
            projection_link=True,
        ),
        SC.cmd("sketch.circle.center", center=[CABLE_HOLE_Y, CABLE_HOLE_Z], radius=CABLE_HOLE_DIA / 2.0, id="c_tie"),
        _dim(["c_tie"], "cable_hole_dia", "diameter"),
        _dim(["c_tie.center", "l1"], "cable_hole_y - (bulkhead_y_front - bulkhead_thick - cradle_len)", "horizontal"),
        _dim(["c_tie.center", "l2"], "cable_hole_z - deck_thick", "vertical"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="2 * cradle_top_half_w + 4 mm",
            direction="symmetric",
            operation="cut",
            targets=[BODY_LID],
            name="Cradle_CableTie_Cut",
        ),
    ])

    # ------------------------------------------------------------------
    # 7. Raised Tubing Strain-Relief Bosses (Suction -X, Return +X) + Breather Collar (+Y)
    # ------------------------------------------------------------------
    cmds.extend([
        SC.cmd("sketch.create", plane={"face": [0.0, 18.0, DECK_THICK]}, project_edges=False, name="Tubing_Bosses_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[{"edge": [0.0, BAND_CLEAR_OD / 2.0, DECK_THICK]}],
            construction=True,
            projection_link=True,
        ),
        SC.cmd("sketch.circle.center", center=[-PORT_X, PORT_Y], radius=PORT_BOSS_OD / 2.0, id="c_boss_l"),
        SC.cmd("sketch.circle.center", center=[PORT_X, PORT_Y], radius=PORT_BOSS_OD / 2.0, id="c_boss_r"),
        _equal(["c_boss_l", "c_boss_r"]),
        _dim(["c_boss_l"], "port_boss_od", "diameter"),
        _hv_pts("c_boss_l.center", "c_boss_r.center", "horizontal"),
        _dim(["c_boss_l.center", "c1.center"], "port_x", "horizontal"),
        _dim(["c1.center", "c_boss_r.center"], "port_x", "horizontal"),
        _dim(["c_boss_l.center", "c1.center"], "-port_y", "vertical"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="port_boss_z - deck_thick",
            direction="positive",
            operation="join",
            targets=[BODY_LID],
            name="Tubing_Bosses_Ext",
        ),
    ])

    cmds.extend([
        SC.cmd("sketch.create", plane={"face": [0.0, 18.0, DECK_THICK]}, project_edges=False, name="Vent_Boss_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[{"edge": [0.0, BAND_CLEAR_OD / 2.0, DECK_THICK]}],
            construction=True,
            projection_link=True,
        ),
        SC.cmd("sketch.circle.center", center=[0.0, VENT_Y], radius=VENT_BOSS_OD / 2.0, id="c_vent_b"),
        _hv_pts("c_vent_b.center", "c1.center", "vertical"),
        _dim(["c_vent_b"], "vent_boss_od", "diameter"),
        _dim(["c_vent_b.center", "c1.center"], "vent_y", "vertical"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="vent_boss_z - deck_thick",
            direction="positive",
            operation="join",
            targets=[BODY_LID],
            name="Vent_Boss_Ext",
        ),
    ])

    # ------------------------------------------------------------------
    # 8. Through-Lid Tubing Bores (Ø5.15 mm) & Air Breather Bore (Ø2.2 mm)
    # ------------------------------------------------------------------
    cmds.extend([
        SC.cmd("sketch.create", plane={"face": [-PORT_X, PORT_Y, PORT_BOSS_Z]}, project_edges=False, name="Tubing_Bores_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[
                {"edge": [-PORT_X + PORT_BOSS_OD / 2.0, PORT_Y, PORT_BOSS_Z]},
                {"edge": [PORT_X + PORT_BOSS_OD / 2.0, PORT_Y, PORT_BOSS_Z]},
            ],
            construction=True,
            projection_link=True,
        ),
        SC.cmd("sketch.circle.center", center=[-PORT_X, PORT_Y], radius=TUBE_PORT_DIA / 2.0, id="c_bore_l"),
        SC.cmd("sketch.circle.center", center=[PORT_X, PORT_Y], radius=TUBE_PORT_DIA / 2.0, id="c_bore_r"),
        _concentric("c_bore_l", "c1"),
        _concentric("c_bore_r", "c2"),
        _equal(["c_bore_l", "c_bore_r"]),
        _dim(["c_bore_l"], "tube_port_dia", "diameter"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="port_boss_z + 1 mm",
            direction="negative",
            operation="cut",
            targets=[BODY_LID],
            name="Tubing_Bores_Cut",
        ),
    ])

    cmds.extend([
        SC.cmd("sketch.create", plane={"face": [0.0, VENT_Y, VENT_BOSS_Z]}, project_edges=False, name="Vent_Bore_Sk"),
        SC.cmd(
            "sketch.project",
            refs=[{"edge": [VENT_BOSS_OD / 2.0, VENT_Y, VENT_BOSS_Z]}],
            construction=True,
            projection_link=True,
        ),
        SC.cmd("sketch.circle.center", center=[0.0, VENT_Y], radius=VENT_DIA / 2.0, id="c_vent_h"),
        _concentric("c_vent_h", "c1"),
        _dim(["c_vent_h"], "vent_dia", "diameter"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="vent_boss_z + 1 mm",
            direction="negative",
            operation="cut",
            targets=[BODY_LID],
            name="Vent_Bore_Cut",
        ),
    ])

    # ------------------------------------------------------------------
    # 9. Dress-Up: Interior-First 360° Rolling Fillets + Continuous Exterior Chamfers
    # ------------------------------------------------------------------
    if add_dressup:
        # 9a. ALL concave interior corners FIRST (`corner="rolling"`, full 360° closed base loop + cradle-bulkhead joint!)
        cmds.append(
            _fillet(
                [
                    [0.0, BULKHEAD_Y_FRONT, DECK_THICK],             # bulkhead front base
                    [-BULKHEAD_BASE_HALF_W, 0.0, DECK_THICK],        # bulkhead left side base
                    [BULKHEAD_BASE_HALF_W, 0.0, DECK_THICK],         # bulkhead right side base
                    [-20.0, BULKHEAD_Y_BACK, DECK_THICK],            # bulkhead rear left base
                    [20.0, BULKHEAD_Y_BACK, DECK_THICK],             # bulkhead rear right base
                    [-CRADLE_BASE_HALF_W, -12.0, DECK_THICK],        # cradle left base
                    [CRADLE_BASE_HALF_W, -12.0, DECK_THICK],         # cradle right base
                    [0.0, CRADLE_REAR_Y, DECK_THICK],                # cradle rear base
                    [-14.5, BULKHEAD_Y_BACK, 16.0],                  # bulkhead-to-cradle left sloped joint
                    [14.5, BULKHEAD_Y_BACK, 16.0],                   # bulkhead-to-cradle right sloped joint
                    [-15.5, BULKHEAD_Y_BACK, CRADLE_TOP_Z],          # bulkhead-to-cradle left top corner
                    [15.5, BULKHEAD_Y_BACK, CRADLE_TOP_Z],           # bulkhead-to-cradle right top corner
                ],
                1.5,
                body=BODY_LID,
                tangent_chain=True,
                corner="rolling",
                name="Interior_Root_Fillets",
            )
        )
        # 9b. Tubing boss & vent collar root fillets
        cmds.append(
            _fillet(
                [
                    [-PORT_X + PORT_BOSS_OD / 2.0, PORT_Y, DECK_THICK],
                    [PORT_X + PORT_BOSS_OD / 2.0, PORT_Y, DECK_THICK],
                    [VENT_BOSS_OD / 2.0, VENT_Y, DECK_THICK],
                ],
                1.2,
                body=BODY_LID,
                tangent_chain=True,
                corner="rolling",
                name="Boss_Root_Fillets",
            )
        )
        # 9c. Continuous exterior edge breaks:
        #     - 0.5 mm chamfer on circular flange rim, raised deck rim, boss rims, and tubing lead-in bores
        cmds.append(
            _chamfer(
                [
                    [LID_OD / 2.0, 0.0, RIM_THICK],                           # outer clamping flange top rim
                    [0.0, BAND_CLEAR_OD / 2.0, DECK_THICK],                   # raised deck top rim
                    [-PORT_X + PORT_BOSS_OD / 2.0, PORT_Y, PORT_BOSS_Z],      # tubing boss top outer rims
                    [PORT_X + PORT_BOSS_OD / 2.0, PORT_Y, PORT_BOSS_Z],
                    [VENT_BOSS_OD / 2.0, VENT_Y, VENT_BOSS_Z],                # vent collar top outer rim
                    [-PORT_X + TUBE_PORT_DIA / 2.0, PORT_Y, PORT_BOSS_Z],     # top tubing lead-in chamfers
                    [PORT_X + TUBE_PORT_DIA / 2.0, PORT_Y, PORT_BOSS_Z],
                    [-PORT_X + TUBE_PORT_DIA / 2.0, PORT_Y, 0.0],             # bottom tubing lead-in chamfers
                    [PORT_X + TUBE_PORT_DIA / 2.0, PORT_Y, 0.0],
                ],
                0.5,
                body=BODY_LID,
                tangent_chain=True,
                name="Rim_And_Bore_Chamfers",
            )
        )
        # 9d. Continuous 0.5 mm chamfer on ALL upper exterior loops (front bulkhead + rear bulkhead + cradle rear!)
        cmds.append(
            _chamfer(
                [
                    [-21.0, BULKHEAD_Y_FRONT, BULKHEAD_TOP_Z],                # ENTIRE front bulkhead loop (flare->ear->bore->ear->flare!)
                    [-21.0, BULKHEAD_Y_BACK, BULKHEAD_TOP_Z],                 # rear left bulkhead ear -> R1.5 -> bore -> cradle rim!
                    [21.0, BULKHEAD_Y_BACK, BULKHEAD_TOP_Z],                  # rear right bulkhead ear -> R1.5 -> bore -> cradle rim!
                    [0.0, CRADLE_REAR_Y, PUMP_AXIS_Z - BORE_R],               # cradle rear bore arc
                    [-14.5, CRADLE_REAR_Y, 16.0],                             # cradle rear left cheek -> R1.2 -> top flat
                    [14.5, CRADLE_REAR_Y, 16.0],                              # cradle rear right cheek -> R1.2 -> top flat
                ],
                0.5,
                body=BODY_LID,
                tangent_chain=True,
                name="Upper_Exterior_Chamfers",
            )
        )

    cmds.append(SC.group_timeline(
        "Lid Base & Rim",
        features=["Lid_Flange_Sk", "Lid_Flange_Ext", "Lid_Deck_Sk", "Lid_Deck_Ext"],
    ))
    cmds.append(SC.group_timeline(
        "Pump Bulkhead & Motor Cradle",
        features=[
            "Bulkhead_Front_Plane", "Bulkhead_USaddle_Sk", "Bulkhead_USaddle_Ext",
            "Bulkhead_M3Slots_Sk", "Bulkhead_M3Slots_Cut",
            "Bulkhead_Back_Plane", "Motor_Cradle_Sk", "Motor_Cradle_Ext",
            "Cradle_CableTie_Sk", "Cradle_CableTie_Cut",
        ],
    ))
    cmds.append(SC.group_timeline(
        "Tubing & Breather Ports",
        features=[
            "Tubing_Bosses_Sk", "Tubing_Bosses_Ext",
            "Vent_Boss_Sk", "Vent_Boss_Ext",
            "Tubing_Bores_Sk", "Tubing_Bores_Cut",
            "Vent_Bore_Sk", "Vent_Bore_Cut",
        ],
    ))
    if add_dressup:
        cmds.append(SC.group_timeline(
            "Edge Dress-Up",
            features=[
                "Interior_Root_Fillets", "Boss_Root_Fillets",
                "Rim_And_Bore_Chamfers", "Upper_Exterior_Chamfers",
            ],
        ))
    cmds.append(SC.assign_appearance(bodies=[BODY_LID], color=COLOR_LID))
    return cmds


def build_pump_ref_commands() -> List[SC.Cmd]:
    """Reference model of the Kamoer NKP-DC-S10B peristaltic pump (from user caliper photos)."""
    cmds: List[SC.Cmd] = [
        SC.new_component("Ref_Kamoer_NKP_Pump", parent=0, activate=True, grounded=True),
    ]
    cmds.extend([
        SC.offset_plane("XZ", "bulkhead_y_front", name="RefPump_Flange_Plane"),
        SC.cmd("sketch.create", plane="RefPump_Flange_Plane", name="RefPump_Flange_Sk"),
        SC.cmd(
            "sketch.line",
            points=[
                [-28.29, -(PUMP_AXIS_Z - 3.5)],
                [-28.29, -(PUMP_AXIS_Z + 3.5)],
                [-16.0, -(PUMP_AXIS_Z + 18.0)],
                [16.0, -(PUMP_AXIS_Z + 18.0)],
                [28.29, -(PUMP_AXIS_Z + 3.5)],
                [28.29, -(PUMP_AXIS_Z - 3.5)],
                [8.0, -(PUMP_AXIS_Z - 21.5)],
                [-8.0, -(PUMP_AXIS_Z - 21.5)],
            ],
            closed=True,
            infer=False,
            ids=["pf0", "pf1", "pf2", "pf3", "pf4", "pf5", "pf6", "pf7"],
        ),
        *[_hv(eid, "vertical") for eid in ("pf0", "pf4")],
        *[_hv(eid, "horizontal") for eid in ("pf2", "pf6")],
        _equal(["pf0", "pf4"]),
        _equal(["pf1", "pf3"]),
        _equal(["pf5", "pf7"]),
        _hv_pts("pf0.start", "pf4.end", "horizontal"),
        _dim(["pf0", "pf4"], "flange_width", "distance"),
        _dim(["pf0"], "7.0 mm", "distance"),
        _dim(["pf2"], "32.0 mm", "distance"),
        _dim(["pf6"], "16.0 mm", "distance"),
        _dim(["pf0.start", "origin"], "flange_width / 2", "horizontal"),
        _dim(["pf0.start", "origin"], "pump_axis_z - 3.5 mm", "vertical"),
        _dim(["pf2", "pf0.end"], "14.5 mm", "vertical"),
        _dim(["pf6", "pf0.start"], "18.0 mm", "vertical"),
        SC.cmd("sketch.circle.center", center=[-PUMP_HOLE_PITCH / 2.0, -PUMP_AXIS_Z], radius=1.6, id="pf_hl"),
        SC.cmd("sketch.circle.center", center=[PUMP_HOLE_PITCH / 2.0, -PUMP_AXIS_Z], radius=1.6, id="pf_hr"),
        _equal(["pf_hl", "pf_hr"]),
        _dim(["pf_hl"], "3.2 mm", "diameter"),
        _hv_pts("pf_hl.center", "pf_hr.center", "horizontal"),
        _dim(["pf_hl.center", "origin"], "pump_hole_pitch / 2", "horizontal"),
        _dim(["origin", "pf_hr.center"], "pump_hole_pitch / 2", "horizontal"),
        _dim(["pf_hl.center", "origin"], "pump_axis_z", "vertical"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="flange_thick",
            direction="positive",
            operation="new",
            body_name=BODY_PUMP_FLANGE,
            name="RefPump_Flange_Ext",
        ),
    ])
    cmds.extend([
        SC.cmd("sketch.create", plane="RefPump_Flange_Plane", name="RefPump_Motor_Sk"),
        SC.cmd("sketch.circle.center", center=[0.0, -PUMP_AXIS_Z], radius=MOTOR_OD / 2.0, id="pm_c"),
        _hv_pts("pm_c.center", "origin", "vertical"),
        _dim(["pm_c"], "motor_od", "diameter"),
        _dim(["pm_c.center", "origin"], "pump_axis_z", "vertical"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="41.5 mm",
            direction="negative",
            operation="new",
            body_name=BODY_PUMP_MOTOR,
            name="RefPump_Motor_Ext",
        ),
    ])
    cmds.extend([
        SC.offset_plane("XZ", "bulkhead_y_front + flange_thick", name="RefPump_Head_Plane"),
        SC.cmd("sketch.create", plane="RefPump_Head_Plane", name="RefPump_Head_Sk"),
        SC.cmd("sketch.circle.center", center=[0.0, -PUMP_AXIS_Z], radius=16.4, id="ph_c"),
        _hv_pts("ph_c.center", "origin", "vertical"),
        _dim(["ph_c"], "32.8 mm", "diameter"),
        _dim(["ph_c.center", "origin"], "pump_axis_z", "vertical"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="20.0 mm",
            direction="positive",
            operation="new",
            body_name=BODY_PUMP_HEAD,
            name="RefPump_Head_Ext",
        ),
        SC.offset_plane("XY", "pump_axis_z + 12.0 mm", name="RefPump_Ports_Plane"),
        SC.cmd("sketch.create", plane="RefPump_Ports_Plane", name="RefPump_Ports_Sk"),
        SC.cmd("sketch.circle.center", center=[-9.0, 17.0], radius=3.5, id="pp_l"),
        SC.cmd("sketch.circle.center", center=[9.0, 17.0], radius=3.5, id="pp_r"),
        _equal(["pp_l", "pp_r"]),
        _hv_pts("pp_l.center", "pp_r.center", "horizontal"),
        _dim(["pp_l"], "7.0 mm", "diameter"),
        _dim(["pp_l.center", "origin"], "9.0 mm", "horizontal"),
        _dim(["origin", "pp_r.center"], "9.0 mm", "horizontal"),
        _dim(["pp_l.center", "origin"], "bulkhead_y_front + flange_thick + 10.0 mm", "vertical"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="9.0 mm",
            direction="positive",
            operation="join",
            targets=[BODY_PUMP_HEAD],
            name="RefPump_Ports_Ext",
        ),
    ])
    cmds.extend([
        SC.assign_appearance(bodies=[BODY_PUMP_FLANGE], color=COLOR_FLANGE_BLK),
        SC.assign_appearance(bodies=[BODY_PUMP_MOTOR], color=COLOR_MOTOR_SILV),
        SC.assign_appearance(bodies=[BODY_PUMP_HEAD], color=COLOR_PUMP_BLUE),
    ])
    return cmds


def build_jar_ref_commands() -> List[SC.Cmd]:
    """Translucent reference model of Ball Regular Mouth glass neck (ID 60.85 mm) & metal screw band."""
    cmds: List[SC.Cmd] = [
        SC.new_component("Ref_Ball_Jar_Neck", parent=0, activate=True, grounded=True),
    ]
    cmds.extend([
        SC.cmd("sketch.create", plane="XY", name="RefJar_Glass_Sk"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=33.1, id="jg_out"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=60.85 / 2.0, id="jg_in"),
        _coincident("jg_out.center", "origin"),
        _concentric("jg_in", "jg_out"),
        _dim(["jg_out"], "66.2 mm", "diameter"),
        _dim(["jg_in"], "60.85 mm", "diameter"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="28.0 mm",
            direction="negative",
            operation="new",
            body_name=BODY_JAR_GLASS,
            name="RefJar_Glass_Ext",
        ),
    ])
    cmds.extend([
        SC.offset_plane("XY", "rim_thick", name="RefBand_Lip_Plane"),
        SC.cmd("sketch.create", plane="RefBand_Lip_Plane", name="RefBand_Top_Sk"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=72.2 / 2.0, id="jb_out"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=60.5 / 2.0, id="jb_in"),
        _coincident("jb_out.center", "origin"),
        _concentric("jb_in", "jb_out"),
        _dim(["jb_out"], "72.2 mm", "diameter"),
        _dim(["jb_in"], "60.5 mm", "diameter"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="1.4 mm",
            direction="positive",
            operation="new",
            body_name=BODY_JAR_BAND,
            name="RefBand_Top_Ext",
        ),
        SC.cmd("sketch.create", plane="RefBand_Lip_Plane", name="RefBand_Skirt_Sk"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=72.2 / 2.0, id="js_out"),
        SC.cmd("sketch.circle.center", center=[0.0, 0.0], radius=69.8 / 2.0, id="js_in"),
        _coincident("js_out.center", "origin"),
        _concentric("js_in", "js_out"),
        _dim(["js_out"], "72.2 mm", "diameter"),
        _dim(["js_in"], "69.8 mm", "diameter"),
        SC.cmd("sketch.finish"),
        SC.cmd(
            "solid.extrude",
            distance="14.0 mm",
            direction="negative",
            operation="join",
            targets=[BODY_JAR_BAND],
            name="RefBand_Skirt_Ext",
        ),
    ])
    cmds.extend([
        SC.assign_appearance(bodies=[BODY_JAR_GLASS], color=COLOR_GLASS, opacity=0.25),
        SC.assign_appearance(bodies=[BODY_JAR_BAND], color=COLOR_TIN_BAND, opacity=0.30),
    ])
    return cmds


def build_all_commands(*, add_dressup: bool = True) -> List[SC.Cmd]:
    cmds: List[SC.Cmd] = []
    cmds.extend(build_parameters())
    cmds.extend(build_lid_commands(add_dressup=add_dressup))
    cmds.extend(build_pump_ref_commands())
    cmds.extend(build_jar_ref_commands())
    cmds.append(SC.activate_component(0))
    return cmds


def render_snapshots(sc_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    views = [
        ("01_asm_iso.png", ["--view", "iso"]),
        ("02_asm_front.png", ["--view", "front"]),
        ("03_asm_right.png", ["--view", "right"]),
        ("04_asm_top.png", ["--view", "top"]),
        ("05_asm_section_x0.png", ["--view", "right", "--section", "YZ"]),
    ]
    for fname, extra in views:
        cmd = [
            SC.SC_EXE,
            "snapshot",
            str(sc_path),
            "--out",
            str(out_dir / fname),
            "--width",
            "1024",
            "--height",
            "768",
            "--no-grid",
            *extra,
        ]
        subprocess.run(cmd, check=True)
    hide_refs = [
        "--body", f"{BODY_PUMP_MOTOR}:opacity=0",
        "--body", f"{BODY_PUMP_FLANGE}:opacity=0",
        "--body", f"{BODY_PUMP_HEAD}:opacity=0",
        "--body", f"{BODY_JAR_GLASS}:opacity=0",
        "--body", f"{BODY_JAR_BAND}:opacity=0",
    ]
    for fname, view in [
        ("06_lid_iso.png", "iso"),
        ("07_lid_front.png", "front"),
        ("08_lid_top.png", "top"),
        ("09_lid_bottom.png", "bottom"),
    ]:
        cmd = [
            SC.SC_EXE,
            "snapshot",
            str(sc_path),
            "--out",
            str(out_dir / fname),
            "--width",
            "1024",
            "--height",
            "768",
            "--no-grid",
            "--view",
            view,
            *hide_refs,
        ]
        subprocess.run(cmd, check=True)


def main() -> None:
    cmds = build_all_commands(add_dressup=True)
    print(f"Building {OUT_SC} ({len(cmds)} commands)...")
    res = SC.run_script(
        cmds,
        save_file=OUT_SC,
        param_check="strict",
        force_overwrite=True,
    )
    print("Build succeeded! Bodies:")
    for b in res.get("bodies", []):
        print(" ", b.get("name"), "bbox=", b.get("bbox"))
    # Export ONLY the 3D-printable lid body to fine-resolution STL
    OUT_STL.parent.mkdir(parents=True, exist_ok=True)
    SC.run_script(
        [
            SC.cmd(
                "file.export",
                path=str(OUT_STL),
                bodies=[BODY_LID],
                quality="fine",
            )
        ],
        in_file=OUT_SC,
        param_check="strict",
        backup=False,
        track_baseline=False,
    )
    print(f"Exported print-ready STL -> {OUT_STL} ({OUT_STL.stat().st_size:,} bytes)")
    render_snapshots(OUT_SC, SNAP_DIR)
    print(f"Snapshots saved to {SNAP_DIR}")


if __name__ == "__main__":
    main()
