"""Launcher for the Microscope Continuous Observer dashboard."""

from __future__ import annotations

import argparse
import asyncio
import socket
import sys
from pathlib import Path

# Ensure observer/ is importable regardless of current working directory
OBSERVER_DIR = Path(__file__).resolve().parent
if str(OBSERVER_DIR) not in sys.path:
    sys.path.insert(0, str(OBSERVER_DIR))

import cv2
import uvicorn

# Cap OpenCV threadpool to 3 workers (default 12 thrashes caches at 720p & starves COM3 serial / FastAPI)
cv2.setNumThreads(3)


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


async def _serve_dual(admin_host: str, admin_port: int, public_port: int) -> None:
    from app.server import app, public_app

    admin_cfg = uvicorn.Config(app, host=admin_host, port=admin_port, log_level="info")
    admin_srv = uvicorn.Server(admin_cfg)

    if public_port <= 0 or public_port == admin_port:
        await admin_srv.serve()
        return

    pub_cfg = uvicorn.Config(public_app, host="0.0.0.0", port=public_port, log_level="warning")
    pub_srv = uvicorn.Server(pub_cfg)
    # Only the primary server installs signal handlers; clean shutdown stops both cleanly
    pub_srv.install_signal_handlers = lambda: None

    async def _run_admin():
        try:
            await admin_srv.serve()
        finally:
            pub_srv.should_exit = True

    async def _run_public():
        try:
            await pub_srv.serve()
        except Exception as exc:
            print(f"[Public Showcase :{public_port}] stopped: {exc}")

    await asyncio.gather(_run_admin(), _run_public())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Microscope Continuous Observer dashboard."
    )
    parser.add_argument("--host", default="0.0.0.0", help="Admin bind host (default: 0.0.0.0 for localhost control + LAN view-only)")
    parser.add_argument("--port", type=int, default=8000, help="Admin bind port (default: 8000)")
    parser.add_argument("--public-port", type=int, default=8001, help="Dedicated zero-control read-only public showcase port (0 to disable; default: 8001)")
    args = parser.parse_args()

    lan_ip = _detect_lan_ip()
    print(f"AutoScope Local Control      -> http://127.0.0.1:{args.port}")
    if args.public_port > 0 and args.public_port != args.port:
        print(f"AutoScope Public Read-Only   -> http://{lan_ip}:{args.public_port} (Zero-control, bandwidth-capped 540p)")
        print(f"Internet Quick Tunnel (Safe) -> cloudflared tunnel --url http://127.0.0.1:{args.public_port}")
    elif args.host == "0.0.0.0":
        print(f"AutoScope LAN View-Only      -> http://{lan_ip}:{args.port} (Watch, Clips & Slide Map)")
    asyncio.run(_serve_dual(args.host, args.port, args.public_port))


if __name__ == "__main__":
    main()
