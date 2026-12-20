# AutoScope — Base XY & Focus Axis Controls Assembly Guide

Step-by-step build manual for the **12 printed Base XY + Focus parts** and **3× Dynamixel XL430-W250-T servos** (`cad/microscope_motorized_master.sc`).

![Assembled Base XY and Focus Overview](assets/xy_focus_assembly/01_hero_overview.png)

---

## 1. Parts & Fastener Checklist

### Printed Parts (12 Total)
| Group | Qty | Part Name | Role |
| :--- | :---: | :--- | :--- |
| **Focus (4)** | 1 | `P2_Focus_OpenLPlate_Left` | Left microscope-spine clamp + XL430-Z mount |
| | 1 | `P2_Focus_Collar_Right` | Right microscope-spine clamp half |
| | 1 | `P2_Focus_Pinion` | 16T herringbone drive pinion (on XL430-Z horn) |
| | 1 | `P2_Focus_KnobGear` | Split-clamp herringbone gear (on left fine-focus knob) |
| **Base XY (8)** | 1 | `P2_XY_OpenDeck_Carrier` | Main under-stage deck with dual alignment bay keys |
| | 1 | `P2_XY_FrontRight_Saddle` | Over-stage dual-lip clamp (locks Carrier to stage rail) |
| | 1 | `P2_XY_ServoY_Mount` | Y-axis servo cradle (bolts up into Carrier via Y-slots) |
| | 1 | `P2_XY_ServoX_Wing` | X-axis servo wing (hangs from Carrier via X-slots) |
| | 1 | `P2_XY_PinionY` | Herringbone drive pinion (on XL430-Y horn, facing UP) |
| | 1 | `P2_XY_PinionX` | Herringbone drive pinion (on XL430-X horn, facing DOWN) |
| | 1 | `P2_XY_UpperY_Gear` | Split-clamp gear for upper coaxial Y knob (`45°` cone down) |
| | 1 | `P2_XY_LowerX_Gear` | Split-clamp gear for lower coaxial X knob (flush M3 CB) |

### Hardware & Fastener BOM (Exact CAD-Verified Lengths)
> All structural M3 joints are **direct-tap into `Ø2.80 mm` ASA bores** (no hex nuts needed on XY/Focus). Drive M3 screws slowly straight in on first assembly to cut crisp threads, and stop as soon as snug—do not over-torque fit-check prints (`2 walls`).

| Joint | Qty | Fastener | Source / Critical Note |
| :--- | :---: | :--- | :--- |
| **XL430 → Brackets** (`Focus`, `ServoY`, `ServoX`) | **12** | **M2.5×12–14 mm CSK (90° flathead)** | Each XL430 box includes 5× M2.5×14 (15 total). Brackets have `1.10 mm` 90° flush countersinks on the pinion face; if using included pan-head M2.5 screws, confirm heads clear the `2.0–2.5 mm` stepped pinion hub (or swap to M2.5×12 flathead CSK). |
| **Pinions → `HN11-N101` Horns** (`Focus`, `Y`, `X`) | **12** | **M2.0×8 mm SHCS** | 4× per pinion into the powered front horn (`HN11-N101`), seated in `Ø4.2 × 2.2–2.5 mm` counterbores. |
| **Focus Spine Collar** (`Collar_Right → OpenLPlate_Left`) | **3** | **M3×30 mm SHCS** | `20.4 mm` through-bore + `2.2 mm` seam + `7.4 mm` direct-tap (`35.2 mm` max depth). |
| **XY Stage Clamp — Front** (`Saddle → Carrier`) | **3** | **M3×25 mm SHCS** | Tall front lip (`18.5 mm` through + `6.5 mm` tap; `27.5 mm` max). |
| **XY Stage Clamp — Rear** (`Saddle → Carrier`) | **1** | **M3×18 mm SHCS** | Lower rear step (`11.5 mm` through + `6.5 mm` tap; `20.5 mm` max; `M3×20` fits with 1 washer). |
| **Y Servo Cradle → Carrier** (`ServoY_Mount → Carrier`) | **3** | **M3×18 mm SHCS** | Upward through Y-adjustment slots (`12.8 mm` through + `5.2 mm` tap; `19.8 mm` max). |
| **Carrier → X Servo Wing** (`Carrier → ServoX_Wing`) | **3** | **M3×16 mm SHCS** | Downward through X-adjustment slots (`4.65 mm` through + `11.35 mm` tap; `16.85 mm` max). |
| **Split Knob Clamps** (`Focus_KnobGear`, `UpperY_Gear`) | **2** | **M3×14 mm SHCS** | `M3×12` also works (`15.0 mm` max depth). |
| **Split Knob Clamp** (`LowerX_Gear`) | **1** | **M3×10 mm SHCS** | **CRITICAL LENGTH:** Head must sit completely flush inside the `Ø5.80 × 3.20 mm` counterbore (`11.55 mm` max depth) to keep `+0.29 mm` clearance to `XL430_XY_X` through 360°. |
| **Actuators & Bus** | **3** | **Dynamixel XL430-W250-T** + 3-pin JST TTL cables + U2D2 + 12 V PSU | Factory servos ship with `HN11-N101` front horn installed. |

---

## 2. Step 0 — Bench-Prep & Label Your 3 XL430 Servos (Do This FIRST!)

> Brand-new XL430-W250-T servos all ship at **ID `1`** and **`57,600` baud**. Assign unique IDs **one servo at a time** on the bench before bolting them into the brackets.

1. Connect **one** XL430 at a time to your U2D2 + 12 V power supply and open the AutoScope Observer dashboard (or Dynamixel Wizard 2.0).
2. Assign IDs matching `observer/app/hardware/dynamixel.py` and label each servo body:
   - **ID `1` → `X Stage`** (`P2_XY_ServoX_Wing`, drives `Lower_X_Knob`)
   - **ID `2` → `Y Stage`** (`P2_XY_ServoY_Mount`, drives `Upper_Y_Knob`)
   - **ID `3` → `Z Focus`** (`P2_Focus_OpenLPlate_Left`, drives `Fine_Focus_Knobs`)
3. Confirm **`HN11-N101` powered front horn** is installed on the output spline of all 3 servos (opposite the free-spinning rear idler bearing).
4. `observer` auto-upgrades servos from `57,600` → **`1,000,000` baud (1 Mbps)** and sets **Extended Position Mode (Mode `4`)** on connect.

---

## 3. Sub-Assembly A — Focus Drive (Z-Axis, ID `3`)

![Focus Drive Left View — Pinion, Knob Gear, and Flush M2.5 Countersinks](assets/xy_focus_assembly/03_focus_rear_collar_jst.png)

![Focus Drive Right/Rear View — Spine Collar Clamp](assets/xy_focus_assembly/02_focus_left_drive.png)

### Step A1 — Mount `XL430 (ID 3)` into `P2_Focus_OpenLPlate_Left`
1. Orient **XL430 ID `3`** so its **powered front horn (`HN11-N101`) pokes outward through the `Ø21 mm` horn bore on the `-X` (left) face**, and its **3-pin JST connectors face inward/rearward** into the `3.0 mm` deep `Focus_JST_Relief_Cut` pocket.
2. Plug a 3-pin TTL cable into the rear JST port **before** bolting the servo down.
3. Fasten from the outer (pinion) face using **4× M2.5×12–14 mm screws** seated flush in the 90° countersinks.

### Step A2 — Bolt `P2_Focus_Pinion` onto the Horn
1. Seat `P2_Focus_Pinion` onto the `HN11-N101` horn with the **stepped `Ø20 mm` hub facing inward** (`Ø8.0 mm` horn boss registers into the `Ø8.2 mm` pinion center bore).
2. Install **4× M2.0×8 mm SHCS** through the pinion counterbores into the horn and confirm free spin over the M2.5 screw heads.

### Step A3 — Clamp `P2_Focus_KnobGear` onto the Left Fine-Focus Knob
1. Slide `P2_Focus_KnobGear` onto the **left fine-focus knob** with the **herringbone teeth on the outer (`-X`) side**.
2. Tighten **1× M3×14 mm SHCS** across the `2.20 mm` split slot into the direct-tap ear (coarse-focus knob stays free).

### Step A4 — Clamp Focus Drive onto the Microscope Spine
1. Seat `P2_Focus_OpenLPlate_Left` onto the left upper rear spine step while engaging `P2_Focus_Pinion ↔ P2_Focus_KnobGear`.
2. Mate `P2_Focus_Collar_Right` on the right side (preserving the `2.2 mm` clamping gap) and drive **3× M3×30 mm SHCS** evenly.
3. Spin the right-hand fine-focus knob by hand to confirm smooth, bind-free meshing.

---

## 4. Sub-Assembly B — Base XY Stage Drive (ID `1` & ID `2`)

### Step B1 — Clamp `P2_XY_OpenDeck_Carrier` + `P2_XY_FrontRight_Saddle` to the Stage

![Step B1 Exploded — Stage Clamp Screw Lines](assets/xy_focus_assembly/B1_exploded_stage_clamp.png)

![XY Stage Clamp — Carrier and Dual-Lip Front-Right Saddle](assets/xy_focus_assembly/04_xy_carrier_saddle.png)

1. Seat `P2_XY_OpenDeck_Carrier` under the **front-right edge** of `Stage_Y_Table` so both **`10.5 mm` bay keys** index into the stage underside.
2. Place `P2_XY_FrontRight_Saddle` over the top corner and fasten **DOWNWARD** with **3× M3×25 mm SHCS** (orange — front tall lip) and **1× M3×18 mm SHCS** (yellow — rear stepped lip).

### Step B2 — Clamp Both Coaxial Stage Knob Gears (`UpperY_Gear` & `LowerX_Gear`)
1. **`P2_XY_UpperY_Gear`:** Slide onto the upper coaxial knob with **gear teeth UP and the `45°` undercut cone facing DOWN**. Tighten **1× M3×14 mm SHCS**.
2. **`P2_XY_LowerX_Gear`:** Slide onto the lower coaxial knob with **gear teeth DOWN** and tighten **1× M3×10 mm SHCS** so the socket head sits **100% flush inside the `Ø5.80 × 3.20 mm` counterbore** (preserves `+0.29 mm` 360° clearance to `XL430_XY_X`).

### Step B3 — Assemble & Bolt on the Y-Axis Module (`XL430 ID 2`)

![Step B2 Exploded — Y-Axis Screw Lines](assets/xy_focus_assembly/B2_exploded_y_axis.png)

![Y-Axis Drive — ServoY Mount, XL430 ID 2, PinionY, and UpperY Gear](assets/xy_focus_assembly/05_xy_servoy_uppery.png)

1. Bolt **XL430 ID `2`** under `P2_XY_ServoY_Mount` with the **powered horn pointing UP (`+Z`)** using **4× M2.5×12–14 mm screws** flush in the top countersinks.
2. Bolt `P2_XY_PinionY` onto the horn (**stepped `Ø20 mm` hub DOWN**) using **4× M2.0×8 mm SHCS**.
3. Lift `ServoY_Mount` under `Carrier`, mesh `PinionY ↔ UpperY_Gear`, and install **3× M3×18 mm SHCS** upward through the Y-adjustment slots. Slide slightly to zero out backlash, then tighten.

### Step B4 — Assemble & Bolt on the X-Axis Module (`XL430 ID 1`)

![Step B3 Exploded — X-Axis Screw Lines](assets/xy_focus_assembly/B3_exploded_x_axis.png)

![X-Axis Drive — ServoX Wing, XL430 ID 1, PinionX, and LowerX Gear](assets/xy_focus_assembly/06_xy_servox_lowerx.png)

1. Seat **XL430 ID `1`** inside `P2_XY_ServoX_Wing` with the **powered horn pointing DOWN (`-Z`)** and JST ports facing out the right window. Fasten from underneath with **4× M2.5×12–14 mm screws** flush in the bottom countersinks.
2. Bolt `P2_XY_PinionX` onto the horn (**stepped `Ø20 mm` hub UP**) using **4× M2.0×8 mm SHCS**.
3. Hang `ServoX_Wing` under `Carrier`, mesh `PinionX ↔ LowerX_Gear`, and install **3× M3×16 mm SHCS** downward through the top X-adjustment slots on `Carrier`. Slide to zero out backlash, then tighten.

---

## 5. Final Clearance Check, Wiring & Bring-Up

![Complete Base XY Underside View — Slotted Adjusters, Pinions, and JST Access](assets/xy_focus_assembly/07_xy_complete_under.png)

### Mechanical Hand-Check (Power OFF!)
- [ ] **LowerX 360° clearance:** Spin `Lower_X_Knob` 360° by hand and verify `LowerX_Gear`'s ear and flush `M3×10` head clear `XL430_XY_X` and `ServoX_Wing` cleanly.
- [ ] **UpperY cone clearance:** Spin `Upper_Y_Knob` 360° and verify the `45°` cone clears `PinionY`.
- [ ] **Focus mesh:** Turn the right fine-focus knob through travel and verify zero binding or coarse-knob rub.
- [ ] **Stage travel:** Move the mechanical XY stage across its envelope to verify cable slack and base clearance.

### Daisy-Chain Wiring & First Power-On
1. Daisy-chain 3-pin TTL cables: `U2D2 (USB + 12 V) → ID 1 (X Wing) → ID 2 (Y Mount) → ID 3 (Z Focus rear JST relief)`.
2. Power on 12 V, start AutoScope Observer (`observer/start_dashboard.bat`), verify `X (ID 1)`, `Y (ID 2)`, `Z (ID 3)` online at `1 Mbps`, and test small `±5°` jogs before full travel.
