"""Frame sources. Only the RGB image is used for termite detection."""

from __future__ import annotations

import time
import re
import logging
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator

from PIL import Image

from .locks import exclusive_lock

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LOG = logging.getLogger("termite_edge.camera")


def _natural_key(path: Path):
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", str(path))]


@dataclass
class Frame:
    image: Image.Image
    captured_at: datetime
    source_name: str
    is_live: bool


def image_directory(directory: Path, interval: float = 0.0) -> Iterator[Frame]:
    if not directory.is_dir():
        raise FileNotFoundError(f"image directory not found: {directory}")
    paths = sorted((p for p in directory.rglob("*") if p.is_file() and
                    p.suffix.lower() in IMAGE_SUFFIXES), key=_natural_key)
    if not paths:
        raise ValueError(f"no images found in {directory}")
    for path in paths:
        with Image.open(path) as source:
            image = source.convert("RGB")
        yield Frame(image, datetime.now().astimezone(), str(path), False)
        if interval > 0:
            time.sleep(interval)


def _orbbec_frame_to_image(color_frame) -> Image.Image:
    """Convert known Orbbec color formats without assuming the camera emits RGB."""
    import cv2
    import numpy as np
    from pyorbbecsdk import OBFormat

    width, height = color_frame.get_width(), color_frame.get_height()
    # SDK builds may expose the buffer as bytes or a NumPy uint8 array.
    # frombuffer keeps both forms as a one-dimensional byte buffer for MJPG.
    raw = np.frombuffer(color_frame.get_data(), dtype=np.uint8)
    fmt = color_frame.get_format()
    if fmt == OBFormat.RGB:
        rgb = raw.reshape(height, width, 3)
    elif fmt == OBFormat.BGR:
        rgb = cv2.cvtColor(raw.reshape(height, width, 3), cv2.COLOR_BGR2RGB)
    elif fmt == OBFormat.MJPG:
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Orbbec MJPG decode failed")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif fmt == OBFormat.YUYV:
        rgb = cv2.cvtColor(raw.reshape(height, width, 2), cv2.COLOR_YUV2RGB_YUY2)
    elif fmt == OBFormat.UYVY:
        rgb = cv2.cvtColor(raw.reshape(height, width, 2), cv2.COLOR_YUV2RGB_UYVY)
    elif fmt == OBFormat.NV12:
        rgb = cv2.cvtColor(raw.reshape(height * 3 // 2, width), cv2.COLOR_YUV2RGB_NV12)
    elif fmt == OBFormat.NV21:
        rgb = cv2.cvtColor(raw.reshape(height * 3 // 2, width), cv2.COLOR_YUV2RGB_NV21)
    elif fmt == OBFormat.I420:
        rgb = cv2.cvtColor(raw.reshape(height * 3 // 2, width), cv2.COLOR_YUV2RGB_I420)
    else:
        raise ValueError(f"unsupported Orbbec color format: {fmt}")
    return Image.fromarray(rgb.copy(), "RGB")


def orbbec_options(source: dict) -> dict:
    """One shared config mapping for service and all on-device test tools."""
    return {
        "wait_ms": int(source.get("orbbec_wait_ms", 1000)),
        "max_timeouts": int(source.get("orbbec_max_timeouts", 10)),
        "serial_number": str(source.get("serial_number", "")),
        "color_width": int(source.get("color_width", 1280)),
        "color_height": int(source.get("color_height", 720)),
        "color_fps": int(source.get("color_fps", 30)),
        "color_format": str(source.get("color_format", "MJPG")),
    }


def orbbec_color(wait_ms: int = 1000, max_timeouts: int = 10,
                 serial_number: str = "", color_width: int = 1280,
                 color_height: int = 720, color_fps: int = 30,
                 color_format: str = "MJPG", *, should_continue=None) -> Iterator[Frame]:
    """Explicit device selection and COLOR-ONLY stream; never starts the other camera."""
    args = (wait_ms, max_timeouts, serial_number, color_width, color_height,
            color_fps, color_format, should_continue)
    if sys.platform != "linux":
        yield from _orbbec_color(*args)
        return
    lock = Path(__file__).resolve().parents[1] / "output" / "termite_rgb.lock"
    with exclusive_lock(lock, "Gemini335 is already in use by another termite process"):
        yield from _orbbec_color(*args)


def _orbbec_color(wait_ms, max_timeouts, serial_number, color_width,
                  color_height, color_fps, color_format, should_continue):
    from pyorbbecsdk import Context, Pipeline, Config, OBSensorType, OBFormat

    if min(wait_ms, max_timeouts, color_width, color_height, color_fps) <= 0:
        raise ValueError("Camera timeout, profile dimensions and FPS must be positive")
    color_format = color_format.upper()
    if color_format not in ("RGB", "BGR", "MJPG", "YUYV", "UYVY", "NV12", "NV21", "I420"):
        raise ValueError(f"Unsupported configured color format: {color_format}")
    if should_continue is not None and not should_continue():
        return
    context = Context()
    devices = context.query_devices()
    count = devices.get_count()
    if count == 0:
        raise RuntimeError("No Orbbec device found")
    if serial_number:
        device = devices.get_device_by_serial_number(serial_number)
    elif count == 1:
        device = devices.get_device_by_index(0)
    else:
        raise RuntimeError("Multiple Orbbec cameras detected; configure source.serial_number explicitly")
    info = device.get_device_info()
    actual_serial = info.get_serial_number()
    if serial_number and actual_serial != serial_number:
        raise RuntimeError("SDK returned a different device serial; refusing to start")
    pipeline = Pipeline(device)
    profiles = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    profile = profiles.get_video_stream_profile(color_width, color_height,
                                                getattr(OBFormat, color_format), color_fps)
    config = Config()
    config.disable_all_stream()
    config.enable_stream(profile)
    LOG.info("Opening COLOR ONLY: name=%s serial=%s profile=%dx%d %dfps %s",
             info.get_name(), actual_serial, color_width, color_height, color_fps, color_format)
    source_name = f"{info.get_name()} RGB serial={actual_serial} {color_width}x{color_height} {color_fps}fps {color_format}"
    timeouts = 0
    started = False
    try:
        if should_continue is not None and not should_continue():
            return
        pipeline.start(config)
        started = True
        while should_continue is None or should_continue():
            frames = pipeline.wait_for_frames(wait_ms)
            if should_continue is not None and not should_continue():
                break
            if frames is None:
                timeouts += 1
                if timeouts >= max_timeouts:
                    raise TimeoutError("Gemini335 color frames timed out; restart the camera service")
                continue
            color = frames.get_color_frame()
            if color is None:
                timeouts += 1
                if timeouts >= max_timeouts:
                    raise TimeoutError("Gemini335 color stream unavailable")
                continue
            timeouts = 0
            yield Frame(_orbbec_frame_to_image(color), datetime.now().astimezone(),
                        source_name, True)
    finally:
        if started:
            pipeline.stop()
