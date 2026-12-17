"""Unit tests verifying AutoScope MCP server tool registration & safety guards."""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path

OBSERVER_DIR = Path(__file__).resolve().parent.parent
if str(OBSERVER_DIR) not in sys.path:
    sys.path.insert(0, str(OBSERVER_DIR))

from app.mcp_server import clear_slide, mcp


class TestMCPServer(unittest.TestCase):
    def test_mcp_tools_registered(self) -> None:
        tools = asyncio.run(mcp.list_tools())
        names = {t.name for t in tools}
        expected = {
            "observe_microscope",
            "get_encounter_image",
            "start_camera",
            "set_tracker_mode",
            "lock_microbe",
            "set_mission_directive",
            "list_encounters",
            "annotate_encounter",
            "get_stage_status",
            "move_stage",
            "jog_stage",
            "set_stage_torque",
            "emergency_stop",
            "switch_objective",
            "retract_for_lens_swap",
            "calibrate_xy_optics",
            "fine_focus",
            "set_ai_control",
            "clear_slide",
            "stop_pump",
        }
        self.assertTrue(expected.issubset(names), f"Missing MCP tools: {expected - names}")

    def test_clear_slide_mcp_safety_cap(self) -> None:
        with self.assertRaises(ValueError):
            clear_slide(seconds=120.0)
        with self.assertRaises(ValueError):
            clear_slide(seconds=0.0)


if __name__ == "__main__":
    unittest.main()
