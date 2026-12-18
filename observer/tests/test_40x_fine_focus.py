import time
import unittest
from unittest.mock import patch

from app.vision.autonomy import OBJECTIVE_VISION_PROFILES, ZFocusChaser


class Test40xFineFocusController(unittest.TestCase):
    def test_40x_profile_fine_steps_and_gentle_ramp(self):
        p = OBJECTIVE_VISION_PROFILES["40x"]
        self.assertLessEqual(float(p["tiny_step_deg"]), 1.0)
        self.assertLessEqual(float(p["polish_step_deg"]), 1.0)
        self.assertLessEqual(float(p["probe_fine_deg"]), 1.0)
        self.assertLessEqual(int(p["ramp_vel"]), 12)

    def test_z_chaser_40x_reversal_clears_full_gear_backlash_no_ratchet(self):
        chaser = ZFocusChaser(probe_deg_40x=0.85, z_backlash_deg=5.0, min_probe_interval_s=0.40)
        t_now = [100.0]
        with patch("app.vision.autonomy.time.monotonic", side_effect=lambda: t_now[0]):
            # Establish sharp peak, then drop 3 consecutive frames to trigger probe
            chaser.step(1200.0, "40x", 0.05, target_sharp=520.0)
            dz = 0.0
            for _ in range(3):
                t_now[0] += 0.2
                dz = chaser.step(800.0, "40x", 0.05, target_sharp=520.0)
            self.assertGreater(dz, 0.5)
            self.assertFalse(chaser.last_was_reversal)

            # Focus drops sharply after +Z probe -> MUST reverse with full 0.90*5.0 backlash take-up!
            t_now[0] += 0.5
            dz_rev = chaser.step(600.0, "40x", 0.05, target_sharp=520.0)
            self.assertTrue(chaser.last_was_reversal)
            self.assertLess(dz_rev, -5.0, f"Expected full backlash reversal <= -5.0 deg, got {dz_rev}")

            # Immediately after returning to peak, ZFocusChaser MUST hold 0.0 during settle hold
            t_now[0] += 0.5
            dz_hold = chaser.step(820.0, "40x", 0.05, target_sharp=520.0)
            self.assertEqual(dz_hold, 0.0)

    def test_z_chaser_40x_halts_after_flat_non_improving_walk(self):
        chaser = ZFocusChaser(probe_deg_40x=0.85, z_backlash_deg=5.0, min_probe_interval_s=0.40)
        t_now = [200.0]
        with patch("app.vision.autonomy.time.monotonic", side_effect=lambda: t_now[0]):
            # Feed flat soft score (300 < 520 * 0.80) repeatedly -> must settle instead of drifting forever
            moves = 0
            settled = False
            for _ in range(20):
                t_now[0] += 0.5
                dz = chaser.step(300.0, "40x", 0.05, target_sharp=520.0)
                if abs(dz) > 0.0:
                    moves += 1
                elif moves >= 2 and chaser._settle_until_mono > t_now[0]:
                    settled = True
                    break
            self.assertTrue(settled, f"Expected 40x ZFocusChaser to halt & settle on flat soft blur (moves={moves})")
            self.assertLessEqual(moves, 4)


if __name__ == "__main__":
    unittest.main()
