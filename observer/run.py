"""Launcher for the Microscope Continuous Observer dashboard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure observer/ is importable regardless of current working directory
OBSERVER_DIR = Path(__file__).resolve().parent
if str(OBSERVER_DIR) not in sys.path:
    sys.path.insert(0, str(OBSERVER_DIR))

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Microscope Continuous Observer dashboard."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    print(f"Microscope Continuous Observer -> http://{args.host}:{args.port}")
    uvicorn.run("app.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
