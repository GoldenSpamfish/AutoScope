# Condenser Height & Aperture Adjustment Guide (AutoScope)

Practical bench guide for tuning the **Abbe `1.25 NA` rack-and-pinion condenser** and its **iris diaphragm** on AutoScope for **Brightfield**, **Darkfield** (using the 5-stop `32 mm` kit), and **Oblique Illumination**.

![AutoScope Abbe 1.25 NA Condenser — Height & Aperture Optical Guide](assets/condenser_optics_diagram.png)

---

## The Two Controls (What Each One Actually Does)

| Control | Physical Location | What It Controls | Golden Rule |
| :--- | :--- | :--- | :--- |
| **Condenser Height Knob** | Rack-and-pinion knob under the left side of the stage | Focuses the illumination cone onto the exact plane of the microbes | Almost always **all the way UP** (or `1–2 mm` below the slide). **Never use condenser height as a dimmer!** |
| **Condenser Iris Lever** | Small horizontal lever built into the side of the condenser | Controls the **cone angle (Numerical Aperture)** — i.e., **contrast vs. resolution & depth of field** | **Never use the iris as a dimmer!** Control brightness with the **LED dimmer knob**; use the iris purely for optical contrast. |

---

## 1. Brightfield Tuning (Everyday Microbe Observation)

### Step-by-Step Setup (~15 seconds)
1. **Focus your specimen** cleanly at `10×` (or your working objective) with the LED at comfortable mid-brightness.
2. **Set Condenser Height (Pseudo-Köhler on AmScope):**
   - Start with the condenser racked **all the way UP** so the top lens sits `~1 mm` below the underside of the slide.
   - *(Optional exact-height trick if your scope has no field diaphragm):* Hold the tip of a pencil or sharp card right on top of the bottom LED collector glass lens, and slowly tweak the condenser height knob until the pencil tip comes into sharp focus alongside your microbes — then rack the condenser **just a hair down (`~0.5–1 mm`)** if you notice LED texture or dust on the bottom glass.
3. **Set Aperture (The `60–80%` Rule):**
   - **Quick Eyepiece Method:** Pull one eyepiece out and look straight down the tube at the glowing circle (the objective's back focal plane). Slide the iris lever until the closed iris edges cover the outer **`20–30%`** of that circle (leaving **`70–80%`** open).
   - **Live-Camera / AutoScope Method:** Watch a transparent ciliate or diatom on screen while sweeping the iris lever:
     - **100% open:** Image looks flat, milky, low-contrast, washed out by glare.
     - **65–75% open (Sweet Spot):** Internal organelles (vacuoles, cilia, nuclei) pop cleanly with razor-sharp edges and no thick dark outlines.
     - **<30% closed:** Thick dark "plastic" refraction halos appear around every microbe, resolution drops, and dust/scratches on the glass suddenly become distracting.
4. **Re-tweak whenever you change objectives!** Higher-NA objectives have wider acceptance cones, so they want the iris progressively wider:

| Objective | Typical NA | Condenser Height | Iris Lever Position (Brightfield) |
| :--- | :--- | :--- | :--- |
| **`4×`** | `0.10` | Slightly down (`2–4 mm`) for even wide-field fill | **`20–35%` open** (most closed) |
| **`10×`** | `0.25` | Near top (`~1–2 mm` below slide) | **`45–60%` open** |
| **`20×`** | `0.40` | Near top (`~1 mm` below slide) | **`60–70%` open** |
| **`40×`** | `0.65` | **All the way UP** | **`75–85%` open** |
| **`100×` Oil** | `1.25` | **All the way UP** (+ oil on slide & condenser top for full NA) | **`80–90%` open** |

---

## 2. Darkfield Tuning (Using the 32 mm Patch-Stop Kit)

Darkfield flips the brightfield iris rule completely upside down: you need the **steepest possible outer ring of light** so zero direct rays enter the objective.

### Step-by-Step Setup
1. **Swing out the `32 mm` filter tray** underneath the condenser and drop in the matching Black PLA stop.
2. **Open the condenser iris `100%` WIDE OPEN.** *(Closing the iris in darkfield cuts off the outer light ring and turns the entire view pitch black!)*
3. **Turn the LED brightness UP** (typically `70–100%`, since the center stop blocks most of the lamp output).
4. **Rack the condenser height slowly UP while watching the live view:**
   - When the condenser is **too low**, you will see a glowing gray/white ring or washed-out bright patch in the center.
   - As you rack **UP**, that bright ring shrinks and suddenly snaps into a **uniform jet-black background** with brightly glowing microbes.
   - At `4×` and `10×`, the sweet spot is usually `0–2 mm` below top stop. At `40×`, the condenser almost always needs to be **all the way UP** against its upper mechanical stop.

### Patch-Stop Selection Cheat Sheet

| Objective | Recommended Stop | Condenser Height | Iris Position | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`4×`** (`NA 0.10`) | **`Ø10 mm`** or **`Ø16 mm`** | Near top (tune until evenly black across whole frame) | **100% OPEN** | `Ø10 mm` = brightest; `Ø16 mm` = deepest black background |
| **`10×`** (`NA 0.25`) | **`Ø16 mm`** or **`Ø20 mm`** | Near top / UP | **100% OPEN** | `Ø20 mm` kills gray haze in deeper water chambers |
| **`20×`** (`NA 0.40`) | **`Ø20 mm`** or **`Ø22 mm`** | **All the way UP** | **100% OPEN** | Watch for uniform black corners |
| **`40×`** (`NA 0.65`) | **`Ø22 mm`** or **`Ø24 mm`** | **All the way UP** | **100% OPEN** | Max LED brightness; see Pumped Slide note below |

> **AutoScope `2×2"` Pumped Slide Note (Thick Quartz Window):**
> Standard slides are `1.0 mm` thick, whereas the AutoScope Pumped Slide uses a `1.59 mm` fused-quartz bottom plus ASA frame clearance.
> - At **`4×` and `10×`**, dry darkfield works effortlessly.
> - At **`40×`**, if racking the condenser all the way UP still leaves a slightly bright/gray center on the pumped slide, check if the condenser top lens can safely rise right up inside the stage opening without touching the ASA frame. If dry air NA falls just shy of `0.65`, putting **one drop of immersion oil between the condenser top lens and the bottom of the slide** (keeping the `40×` objective completely dry!) boosts the condenser from `~0.90 NA` to full `1.25 NA` and locks in jet-black `40×` darkfield.

---

## 3. Bonus Mode: Oblique Illumination (3D Pseudo-DIC)

Want dramatic **3D relief shading** on transparent microbes without a DIC prism?
1. Leave the condenser **UP** and iris **`100%` open** (or `70%` open).
2. Swing the `32 mm` filter tray **halfway out** (with any darkfield stop sitting in it) so it blocks roughly **one half** of the condenser's light cone.
3. Microbes immediately gain crisp **3D side-lit shadow relief** — super useful for seeing cilia, translucent amoebas, and internal streaming at `10×–40×`.

---

## 4. Quick Troubleshooting Table

| What You See on Screen | Likely Cause | Fix |
| :--- | :--- | :--- |
| **Brightfield looks milky / washed out** | Iris is too wide open (`~100%`) | Slowly close iris until contrast snaps in (`~65–75%` open) |
| **Thick dark halos & grainy dust specks everywhere** | Iris is pinched too shut (`<25%`) or condenser is racked way too low | Open iris to `60–75%`, rack condenser back UP, lower **LED knob** for brightness instead |
| **Darkfield has a bright glowing center or ring** | Condenser is too low **OR** patch stop diameter is too small for this objective | First rack condenser **UP**; if still bright at top stop, step up to the next larger stop (`16 → 20 → 22 → 24 mm`) |
| **Darkfield is pitch black (even microbes are invisible)** | Iris was left partially closed from brightfield **OR** stop is too large (`Ø24 mm` at low LED) | Open iris **100%**, turn LED up, and step down one stop size |
| **Darkfield is dark on one side and bright on the other** | Swing-out filter tray isn't fully clicked centered, or condenser centering screws are off | Nudge the swing-out tray slightly until the dark zone centers evenly across the field |
| **Uneven illumination / dark vignetted corners at `4×`** | Condenser is too close to the slide for the very wide `4×` field of view | Drop the condenser **`2–4 mm`** down until the entire `4×` frame illuminates evenly |
