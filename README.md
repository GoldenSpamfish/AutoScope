# AutoScope

<img src="docs/assets/autoscope.webp" alt="The microscope with its motor brackets and gears" width="300" align="right">

Motors for a bench microscope, and slides that pump liquid past the lens.

**Status: built and running.** Stage X, stage Y and focus are motorized. The fourth motor, for the lens turret, is optional.

- **Cost:** about $475 for the microscope with three motors, or $630 with the pumped slide. [Full parts list](docs/BOM.md)
- **Printed parts:** ASA, no supports
- **1 × 3 inch slide:** tested on the bench, no leaks
- **2 × 2 inch slide:** printed, not tested yet

![A colony of 16 Gonium cells](docs/assets/gonium.webp)

*Gonium, photographed with AutoScope. The motors stepped the focus and the software stacked the shots.*

## Where things are

| Folder | What's in it |
| :--- | :--- |
| `cad/` | SolidCraft files. Start with `asm_microscope_motorized.sc` |
| `docs/` | Parts list, [assembly guide](docs/ASSEMBLY_GUIDE_XY_FOCUS.md), wiring, condenser setup |
| `observer/` | The camera and motor software |
| `scripts/` | Slicing and CAD scripts. Some still have folder paths from the computer they were written on, so change `ROOT` first |
| `reports/` | Print checks for each part |

Working on it with an AI agent? Point it at [HANDOFF.md](HANDOFF.md). The checks and CAD tools come from [VeriMent](https://github.com/GoldenSpamfish/VeriMent).
