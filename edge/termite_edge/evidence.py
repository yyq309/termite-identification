"""Frame-aligned RTK lookup and private event image delivery."""
import base64
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_FIX_AGE_SECONDS = 5
MAX_JPEG_BYTES = 2 * 1024 * 1024
UPLOAD_PASSWORD_ENV = "TERMITE_HTTPS_PASSWORD"


def fix_sample(sec, nanosec, status, latitude, longitude, received_at):
    """Keep invalid observations as barriers; don't substitute old coordinates."""
    measured = None
    try:
        if sec > 0 and 0 <= nanosec < 1_000_000_000:
            measured = datetime.fromtimestamp(sec + nanosec / 1e9, timezone.utc)
    except (ValueError, OverflowError, OSError):
        pass
    result = {"receivedAt": received_at.isoformat(), "position": None}
    if measured and status in (0, 1, 2) and 0 <= (received_at - measured).total_seconds() <= 5 \
            and -90 <= latitude <= 90 and -180 <= longitude <= 180:
        result["timestamp"] = measured.isoformat()
        result["position"] = {"lng": longitude, "lat": latitude, "coordSystem": "WGS84"}
    return result


def frame_fix(path: Path, captured: datetime) -> dict:
    """Use a recent fix received no later than the frame (not inference completion)."""
    try:
        with path.open("rb") as file:
            samples = json.loads(file.read(65536))["samples"]
        if not isinstance(samples, list):
            return {}
        for sample in reversed(samples[-256:]):
            received = datetime.fromisoformat(sample["receivedAt"])
            if received > captured:
                continue
            if not sample.get("position"):
                return {}
            measured = datetime.fromisoformat(sample["timestamp"])
            if not 0 <= (captured - measured).total_seconds() <= MAX_FIX_AGE_SECONDS:
                return {}
            pos = sample["position"]
            lng, lat = pos["lng"], pos["lat"]
            if type(lng) not in (int, float) or type(lat) not in (int, float) or not (
                -180 <= lng <= 180 and -90 <= lat <= 90 and pos["coordSystem"] == "WGS84"
            ):
                return {}
            return {"position": pos, "timestamp": measured.isoformat(timespec="milliseconds")}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}
    return {}


def validate_upload_origin(value: str) -> str:
    parsed = urlsplit(value)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment
            or parsed.path not in ("", "/")):
        raise ValueError("evidence.upload_origin must be an HTTPS origin without credentials")
    return value.rstrip("/")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def upload_image(origin: str, device: str, message_id: str, image: Path, *, password=None) -> str:
    if password is None:
        password = os.environ.get(UPLOAD_PASSWORD_ENV)
    if not password:
        return "not_configured"
    origin = validate_upload_origin(origin)
    auth = base64.b64encode(f"{device}:{password}".encode()).decode("ascii")
    with image.open("rb") as file:
        body = file.read(MAX_JPEG_BYTES + 1)
    if len(body) > MAX_JPEG_BYTES:
        return "image_too_large"
    request = Request(f"{origin}/api/device-ingest/{device}/termite-events/{message_id}/image",
                      data=body, headers={"Authorization": f"Basic {auth}",
                                          "Content-Type": "image/jpeg"}, method="POST")
    opener = build_opener(NoRedirect())
    for attempt in range(3):
        try:
            with opener.open(request, timeout=3) as response:
                data = json.loads(response.read(8192))
                if data.get("code") == 0 and data.get("data", {}).get("alarmId"):
                    return "uploaded"
                return "api_rejected"
        except HTTPError as exc:
            code = exc.code
            exc.close()
            if code != 404 or attempt == 2:
                return "alarm_not_found_or_deduplicated" if code == 404 else f"http_{code}"
            time.sleep(0.3 * (attempt + 1))
    return "not_uploaded"
