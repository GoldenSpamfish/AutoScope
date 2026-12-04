"""Tier-0 Hardware Part: `cad/parts/00_xl430_w250_t.sc` (1 single closed solid body `XL430_W250_T`).

Imports the consolidated single-body `refs/xl430/XL430_combined.step` (Z-up, matte black),
renames the solid body cleanly to `XL430_W250_T`, and saves as a Tier-0 linked hardware part.

Local Coordinate Frame (exact Dynamixel XL430-W250-T):
  - Horn axis = Z through (0, 0), front horn face at Z = +20.90 mm, front case at Z = +17.00 mm.
  - Body bbox: X=[-14.25, +14.25], Y=[-35.25, +11.25], Z=[-20.00, +20.90].
"""

from __future__ import annotations

import scripts.sc_helpers as SC

OUT_SC = SC.PARTS_DIR / "00_xl430_w250_t.sc"


def main() -> None:
    print(f"\n--- Building Tier-0 Hardware Part {OUT_SC} (headless strict) ---")
    cmds = [
        SC.cmd("file.new", name="00_XL430_W250_T"),
        SC.insert_step(SC.XL430_COMBINED_STEP, name="XL430_Hardware", flatten=True, link=False, up="z"),
        SC.activate_component("XL430_Hardware"),
        SC.cmd("body.rename", body="XL430_Import: XL430_W250_T", name="XL430_W250_T"),
        SC.assign_appearance(bodies=["XL430_W250_T"], color=SC.COLOR_MATTE_BLACK),
        SC.activate_component("root"),
        SC.group_timeline("XL430-W250-T Servo", features=["XL430_Hardware"]),
    ]
    SC.run_script(cmds, save_file=OUT_SC, param_check="strict")
    ev = SC.eval_design(OUT_SC)
    bodies = ev.get("bodies", [])
    tl_errs = [t for t in ev.get("timeline", []) if t.get("error")]
    print(f"Saved {OUT_SC} OK! bodies={len(bodies)}, timeline_errors={len(tl_errs)}")
    for b in bodies:
        mn, mx = b["bbox"]["min"], b["bbox"]["max"]
        print(f"  {b['name']:22s} closed={b['closed']} "
              f"X=[{mn[0]:7.2f},{mx[0]:7.2f}] Y=[{mn[1]:7.2f},{mx[1]:7.2f}] Z=[{mn[2]:7.2f},{mx[2]:7.2f}]")
    assert len(bodies) == 1 and bodies[0]["name"] == "XL430_W250_T" and bodies[0]["closed"], f"Unexpected bodies: {bodies}"
    assert not tl_errs, f"Timeline errors: {tl_errs}"


if __name__ == "__main__":
    main()
