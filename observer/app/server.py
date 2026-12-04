"""FastAPI server for the Microscope Continuous Observer dashboard."""

from __future__ import annotations

import asyncio
import atexit
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.hardware.camera import CameraController, list_cameras
from app.hardware.relay import (
    MAX_DURATION_S,
    MIN_DURATION_S,
    RelayBusyError,
    RelayConnectionError,
    SHUR01AController,
    list_serial_ports,
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

relay = SHUR01AController()
camera = CameraController()


def _shutdown_all() -> None:
    relay.shutdown()
    camera.shutdown()


atexit.register(_shutdown_all)


class ClearRequest(BaseModel):
    seconds: float = Field(
        ...,
        ge=MIN_DURATION_S,
        le=MAX_DURATION_S,
        description="Duration in seconds to run the peristaltic pump relay.",
    )


class ConnectRequest(BaseModel):
    port: Optional[str] = Field(
        default=None,
        description="COM port (e.g. COM6). Omit to auto-detect Silicon Labs CP210x.",
    )


class CameraStartRequest(BaseModel):
    index: Optional[int] = Field(
        default=None,
        description="Camera index. Omit to auto-select external USB microscope camera.",
    )
    width: Optional[int] = Field(default=1280, ge=160, le=3840)
    height: Optional[int] = Field(default=720, ge=120, le=2160)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Attempt automatic connection to the SH-UR01A on startup
    try:
        relay.connect()
    except RelayConnectionError:
        pass
    try:
        yield
    finally:
        _shutdown_all()


app = FastAPI(
    title="Microscope Continuous Observer",
    version="0.2.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


# ------------------------------------------------------------------
# Fluidics / Relay Endpoints
# ------------------------------------------------------------------
@app.get("/api/ports")
async def get_ports() -> dict:
    return {"ports": list_serial_ports()}


@app.get("/api/pump/status")
async def get_pump_status() -> dict:
    return relay.get_status()


@app.post("/api/pump/connect")
async def connect_pump(body: ConnectRequest) -> dict:
    try:
        return relay.connect(body.port)
    except RelayConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/pump/disconnect")
async def disconnect_pump() -> dict:
    return relay.disconnect()


@app.post("/api/pump/clear")
async def start_slide_clear(body: ClearRequest) -> dict:
    try:
        return relay.start_slide_clear(body.seconds)
    except RelayBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RelayConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/pump/stop")
async def stop_pump() -> dict:
    return relay.stop()


# ------------------------------------------------------------------
# Camera / Optical Feed Endpoints
# ------------------------------------------------------------------
@app.get("/api/cameras")
async def get_cameras() -> dict:
    return {
        "cameras": list_cameras(),
        "status": camera.get_status(),
    }


@app.get("/api/camera/status")
async def get_camera_status() -> dict:
    return camera.get_status()


@app.post("/api/camera/start")
async def start_camera(body: CameraStartRequest) -> dict:
    try:
        return await asyncio.to_thread(camera.start, body.index, body.width, body.height)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/camera/stop")
async def stop_camera() -> dict:
    return await asyncio.to_thread(camera.stop)


@app.get("/api/camera/snapshot")
async def camera_snapshot() -> Response:
    jpeg = camera.get_latest_jpeg()
    if not jpeg:
        raise HTTPException(status_code=404, detail="No camera frame available.")
    return Response(content=jpeg, media_type="image/jpeg")


@app.get("/api/camera/stream")
async def camera_stream() -> StreamingResponse:
    """Live MJPEG stream of the active OpenCV camera."""
    if not camera.get_status()["streaming"]:
        raise HTTPException(status_code=503, detail="Camera stream is not running.")

    async def mjpeg_generator():
        last_seq = -1
        while camera.get_status()["streaming"]:
            seq, jpeg = await asyncio.to_thread(camera.wait_for_frame, last_seq, 0.5)
            if jpeg is not None and seq != last_seq:
                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
            else:
                await asyncio.sleep(0.02)

    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Connection": "keep-alive",
        },
    )


# ------------------------------------------------------------------
# Live SSE State Stream
# ------------------------------------------------------------------
@app.get("/api/events")
async def stream_events() -> StreamingResponse:
    """Server-Sent Events stream pushing real-time pump/relay state updates."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[None] = asyncio.Queue(maxsize=4)

    def _on_change() -> None:
        def _put() -> None:
            if not queue.full():
                queue.put_nowait(None)

        loop.call_soon_threadsafe(_put)

    relay.subscribe(_on_change)

    async def event_generator():
        try:
            yield f"data: {json.dumps(relay.get_status())}\n\n"
            while True:
                try:
                    await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(relay.get_status())}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            relay.unsubscribe(_on_change)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
