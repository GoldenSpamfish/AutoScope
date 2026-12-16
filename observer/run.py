"""Launcher for the Microscope Continuous Observer dashboard."""

from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path

# Ensure observer/ is importable regardless of current working directory
OBSERVER_DIR = Path(__file__).resolve().parent
if str(OBSERVER_DIR) not in sys.path:
    sys.path.insert(0, str(OBSERVER_DIR))

import uvicorn


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Microscope Continuous Observer dashboard."
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0 for localhost control + LAN view-only)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    lan_ip = _detect_lan_ip()
    print(f"AutoScope Local Control -> http://127.0.0.1:{args.port}")
    if args.host == "0.0.0.0":
        print(f"AutoScope LAN View-Only -> http://{lan_ip}:{args.port} (Watch, Clips & Slide Map)")
    uvicorn.run("app.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
