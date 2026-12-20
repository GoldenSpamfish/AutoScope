# AutoScope — Master Bill of Materials (BOM)

Itemized BOM split cleanly into **(1) CNC Motorized Microscope Only** and **(2) Microfluidic Pumped Slide & Fluidics Subsystem**, matching [AutoScope_Master_BOM.xlsx](AutoScope_Master_BOM.xlsx) (`Summary`, `CNC Microscope`, and `Pumped Slide` tabs with live formulas).

> **Pricing Note:** Verified manufacturer MSRP is marked **`MSRP`**. Amazon and specialty glass/consumable prices fluctuate and are marked **`Est. Retail`** (update `AutoScope_Master_BOM.xlsx` with exact invoice numbers anytime). Excludes host PC and 3D printer.

---

## Executive Cost Summary

| Configuration | Low | Expected | High |
| :--- | :---: | :---: | :---: |
| **CNC Microscope Only (3-Axis Live: X, Y, Focus + Cam + Darkfield)** | **\$455.39** | **\$474.05** | **\$493.92** |
| **CNC Microscope Only (Full 4-Axis w/ Optional Turret Servo)** | **\$503.79** | **\$523.45** | **\$544.82** |
| **Pumped Slide & Fluidics Subsystem Only** | **\$109.52** | **\$153.59** | **\$190.62** |
| **COMBINED LIVE SYSTEM (3-Axis + Pumped Slide)** | **\$564.91** | **\$627.63** | **\$684.54** |
| **COMBINED FULL SYSTEM (4-Axis + Pumped Slide)** | **\$613.31** | **\$677.03** | **\$735.44** |

---

## Tab 1: CNC Motorized Microscope Only

| ID | Status | Item | Spec / Vendor | Qty | Unit Est. | Ext. Expected | Basis |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `OPT-01` | Built | **Woehrsh Trinocular Microscope + Bundled HD USB Camera** | 40X–5000X, 1.25 NA Abbe (`32 mm` tray), stock LED brick ([Amazon `B0D2DNB2DG`](https://www.amazon.com/dp/B0D2DNB2DG)) | `1` | `\$265.00` | `\$265.00` | Est. Retail |
| `MOT-01` | Built | **ROBOTIS Dynamixel XL430-W250-T** (`ID 1=X, 2=Y, 3=Z`) | `12 V` TTL `1 Mbps`, Mode 4, incl. cables & horns (ROBOTIS US) | `3` | `\$44.90` | `\$134.70` | MSRP |
| `MOT-02` | Built | **ROBOTIS DYNAMIXEL Starter Set** | U2D2 + U2D2 Power Hub + **SMPS `12 V 5 A` (`60 W`)** + cables (ROBOTIS US) | `1` | `\$59.70` | `\$59.70` | MSRP |
| `PRT-01` | Built | **Motorized Stage, Focus & U2D2 Mount Prints** | PolyLite ASA (`~210 g`) + `< 2 g` HIPS ear interface (Bambu H2D) | `210 g` | `\$0.031/g` | `\$6.51` | Slicer |
| `PRT-02` | Built | **`32 mm` Darkfield 5-Stop Filter Kit** | Generic Black PLA (`Ø10/16/20/22/24 mm`, `5.52 g`, Bambu H2D) | `5.52 g` | `\$0.025/g` | `\$0.14` | Slicer |
| `HDW-01` | Built | **Metric SHCS Fastener Share** | `M3`, `M2.5`, `M2` SHCS (`~37` pcs across brackets/clamps/U2D2 mount) | `1 set` | `\$8.00` | `\$8.00` | Est. Share |
| — | — | **Subtotal — CNC Microscope Only (3-Axis Live)** | | | | **`\$474.05`** | (`\$455–\$494`) |
| `OPT-TUR-01` | Planned | *Optional 4th Axis: XL430-W250-T (Turret)* | *Objective carousel (`ID 4`), ROBOTIS US* | `1` | `\$44.90` | *`\$44.90`* | MSRP |
| `OPT-TUR-02` | Planned | *Optional 4th Axis: ASA Turret Deck/Gear + Hardware* | *PolyLite ASA (`~90 g`) + M3 screws* | `1 set` | `\$4.50` | *`\$4.50`* | Slicer Est. |
| — | — | **Total — CNC Microscope Only (4-Axis w/ Turret)** | | | | **`\$523.45`** | (`\$504–\$545`) |

---

## Tab 2: Pumped Slide & Fluidics Subsystem Only

| ID | Status | Item | Spec / Vendor | Qty | Unit Est. | Ext. Expected | Basis |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `PMP-01` | Built | **Kamoer NKP Low-Flow Peristaltic Pump** | `NKP-DC-S10B`, `12 V DC`, `~0.42 A` steady / `~1 A` inrush ([Amazon `B07GWJ78FN`](https://www.amazon.com/dp/B07GWJ78FN)) | `1` | `\$13.50` | `\$13.50` | Est. Retail |
| `PMP-02` | Built | **DSD TECH SH-UR01A USB Relay** | `CP2102N` (`9600 8N1`) + Omron `G5V-1` (`1 A @ 24 VDC`), `COM/NO/NC` | `1` | `\$14.50` | `\$14.50` | Est. Retail |
| `PMP-03` | Temp | **Separate `12 V` Pump Brick** *(Retirable)* | `12 V ≥ 1 A` wall brick (`\$0` once shared onto U2D2 `12 V 5 A` SMPS!) | `1` | `\$10.00` | `\$10.00` | Est. Retail |
| `PMP-04` | Rec. | **`1N4007` Flyback Diode + `18 AWG` Silicone Leads** | Solder `1N4007` across pump tabs (stripe → `+12V`); `18 AWG` protected by SMPS `5 A` OCP (no extra inline fuse needed!) | `1 set` | `\$2.50` | `\$2.50` | Est. Retail |
| `GLS-01` | Built | **Bottom Fused Quartz Window** | `2" × 2" × 1/16"` (`1.59 mm`, Specialty/Lab) | `1` | `\$50.00` | `\$50.00` | Est. Retail |
| `GLS-02` | Built | **Top Corning Willow Glass Coverslip** | `2" × 2" × 0.008"` (`0.203 mm`, Specialty/Lab) | `1` | `\$22.50` | `\$22.50` | Est. Retail |
| `FLU-01` | Built | **Top Soft Silicone Sheet (`1.50 mm`)** | Shore 20A silicone sheet (Siliconlms `B0H6TSFMYY`) | `1` | `\$12.00` | `\$12.00` | Est. Retail |
| `FLU-02` | Built | **Bottom/Middle Silicone Sheet (`0.50 mm`)** | `0.50 mm` silicone gasket sheet | `1` | `\$10.00` | `\$10.00` | Est. Retail |
| `FLU-03` | Built | **Silicone Tubing & Reservoir** | `3.0 mm` ID / `5.0 mm` OD silicone tubing + Ball Mason Jar | `1 set` | `\$12.50` | `\$12.50` | Est. Retail |
| `PRT-03` | Built | **Printed V4 Pumped Slide, Joiner & Jar Lid** | PolyLite ASA (`~115 g`, Bambu H2D, ironed sealing face) | `115 g` | `\$0.031/g` | `\$3.57` | Slicer |
| `HDW-02` | Built | **`18× M3×8` SHCS Perimeter Bolts** | Flush counterbored billet clamp fasteners | `18` | `\$0.14` | `\$2.52` | Est. Share |
| — | — | **Subtotal — Pumped Slide & Fluidics Only** | | | | **`\$153.59`** | (`\$110–\$191`) |
