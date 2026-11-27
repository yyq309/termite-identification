"""Jetson-local capture -> infer -> confirm -> evidence -> current MQTT alarm."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

from PIL import ImageDraw

from .alarm import DryRunPublisher, MqttPublisher, alarm_payload, load_telemetry, new_boot_id
from .confirmation import ConfirmGate
from .detection import Detection, YoloDetector
from .evidence import frame_fix, upload_image, validate_upload_origin
from .findings import FindingTracker
from .sources import Frame, image_directory, orbbec_color, orbbec_options


LOG = logging.getLogger("termite_edge")


def resolve_path(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def load_config(path: Path) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    base = path.resolve().parent
    for section, key in (("model", "weights"), ("output", "directory"),
                         ("source", "directory"), ("mqtt", "ca_file"),
                         ("telemetry", "latest_json"), ("evidence", "rtk_json")):
        value = cfg.get(section, {}).get(key, "")
        if value:
            cfg[section][key] = str(resolve_path(base, value))
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cfg.get("device_code", "")):
        raise ValueError("device_code must be 1-64 letters, digits, hyphens or underscores")
    if cfg["source"]["kind"] not in ("directory", "orbbec"):
        raise ValueError("source.kind must be directory or orbbec")
    if cfg["mqtt"]["mode"] not in ("dry_run", "mqtt"):
        raise ValueError("mqtt.mode must be dry_run or mqtt")
    if cfg["source"]["kind"] == "directory" and cfg["mqtt"]["mode"] == "mqtt":
        raise ValueError("refusing to publish directory replay images as live MQTT alarms")
    if cfg["source"].get("frame_interval_seconds", 0) < 0:
        raise ValueError("frame interval must be nonnegative")
    if cfg["source"].get("orbbec_wait_ms", 1000) <= 0:
        raise ValueError("Orbbec wait timeout must be positive")
    if cfg["source"].get("orbbec_max_timeouts", 10) <= 0:
        raise ValueError("Orbbec maximum timeout count must be positive")
    if cfg["mqtt"].get("max_alarm_age_seconds", 10) <= 0:
        raise ValueError("max_alarm_age_seconds must be positive")
    origin = cfg.get("evidence", {}).get("upload_origin")
    if origin:
        validate_upload_origin(origin)
    return cfg


class EdgeService:
    def __init__(self, cfg: dict, detector=None, publisher=None, *,
                 mqtt_credentials=None, upload_password=None):
        self.cfg = cfg
        model = cfg["model"]
        weights = Path(model["weights"])
        if detector is None and not weights.is_file():
            raise FileNotFoundError(f"model weights not found: {weights}")
        self.detector = detector or YoloDetector(str(weights), str(model["device"]),
                                                float(model["confidence"]), int(model["tile_size"]),
                                                float(model["tile_overlap"]), float(model["nms_iou"]))
        confirm = cfg["confirmation"]
        self.gate = ConfirmGate(int(confirm["hits"]), int(confirm["window"]),
                                float(confirm["center_tolerance_px"]),
                                float(confirm["cooldown_seconds"]))
        finding_cfg = cfg.get("findings", {})
        enabled = finding_cfg.get("enabled", True)
        if type(enabled) is not bool:
            raise ValueError("findings.enabled must be true or false")
        self.findings = FindingTracker(finding_cfg, self.gate.tolerance_px) if enabled else None
        self.output = Path(cfg["output"]["directory"])
        self.output.mkdir(parents=True, exist_ok=True)
        self.boot_id = new_boot_id()
        self.sequence = 0
        self.topic = f"tower-inspection/dog/{cfg['device_code']}/alarm"
        self.upload_password = upload_password
        mqtt_cfg = cfg["mqtt"]
        self.publisher = publisher or (DryRunPublisher(self.output) if mqtt_cfg["mode"] == "dry_run"
                                       else MqttPublisher(mqtt_cfg, cfg["device_code"], self.boot_id,
                                                          credentials=mqtt_credentials))
        self.model_sha256 = self._sha256(weights) if weights.is_file() else "test-double"

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def reset_observations(self):
        self.gate.reset_history()
        if self.findings:
            self.findings.reset_observations()

    def process_frame(self, frame: Frame, now_monotonic: float | None = None, *,
                      should_continue=None, trigger: dict | None = None) -> dict | None:
        if should_continue is not None and not should_continue():
            return None
        detections: list[Detection] = self.detector.detect(frame.image)
        if should_continue is not None and not should_continue():
            return None
        tick = time.monotonic() if now_monotonic is None else now_monotonic
        task = None
        if self.findings and frame.is_live and trigger and (
            trigger.get("kind") in {"person_follow", "navigation"}
            and isinstance(trigger.get("id"), str) and trigger["id"]
        ):
            task = (trigger["kind"], trigger["id"])
        confirmed = self.gate.update(detections, tick, use_cooldown=task is None)
        evidence_cfg = self.cfg.get("evidence", {})
        rtk_path = evidence_cfg.get("rtk_json")
        fix = (frame_fix(Path(rtk_path), frame.captured_at)
               if rtk_path and frame.is_live and (task is not None or confirmed) else {})
        finding = (self.findings.observe(task, detections, confirmed, tick, fix, frame.captured_at)
                   if task is not None else None)
        event_ready = bool(confirmed) and (task is None or finding is not None)
        if event_ready or self.cfg["output"].get("log_frames", True):
            LOG.info("frame=%s detections=%d confirmed_event=%s", frame.source_name,
                     len(detections), event_ready)
        if not event_ready:
            return None
        min_free = self.cfg["output"].get("min_free_bytes", 0)
        if min_free and shutil.disk_usage(self.output).free < min_free:
            LOG.warning("Skipped termite event: insufficient space to preserve evidence")
            return None
        self.sequence += 1
        telemetry_path = self.cfg.get("telemetry", {}).get("latest_json", "")
        telemetry = (load_telemetry(Path(telemetry_path),
                                    float(self.cfg.get("telemetry", {}).get("max_age_seconds", 10)))
                     if telemetry_path else {})
        # A generic recent pose is not proof of position at the confirming frame.
        telemetry = {"taskId": telemetry.get("taskId")}
        if fix:
            telemetry["position"] = fix["position"]
        payload = alarm_payload(self.cfg["device_code"], self.sequence, self.boot_id,
                                frame.captured_at, confirmed, telemetry)
        if finding is not None:
            payload["findingId"] = finding.key
        payload["evidence"] = {"capturedAt": payload["timestamp"],
                               "positionStatus": "AVAILABLE" if fix else "UNAVAILABLE"}
        if fix:
            payload["evidence"]["positionMeasuredAt"] = fix["timestamp"]
        event_dir = self.output / "events" / payload["messageId"]
        event_dir.mkdir(parents=True, exist_ok=False)
        original = event_dir / "original.jpg"
        annotated = event_dir / "annotated.jpg"
        frame.image.save(original, quality=92)
        visualization = frame.image.copy()
        draw = ImageDraw.Draw(visualization)
        for det in confirmed:
            draw.rectangle(det.xyxy, outline="red", width=max(2, frame.image.width // 400))
            draw.text((det.xyxy[0], max(0, det.xyxy[1] - 14)), f"{det.confidence:.2f}", fill="red")
        visualization.save(annotated, quality=92)
        event = {
            "topic": self.topic,
            "payload": payload,
            "source": frame.source_name,
            "source_is_live": frame.is_live,
            "model_sha256": self.model_sha256,
            "detections": [d.as_dict() for d in confirmed],
            "original_image": str(original),
            "annotated_image": str(annotated),
            "delivery": "not_sent",
        }
        if trigger is not None:
            event["trigger"] = trigger
        event_path = event_dir / "event.json"
        event_path.write_text(json.dumps(event, ensure_ascii=False, indent=2, allow_nan=False),
                              encoding="utf-8")
        # An image-directory run is never a live field alarm, even if a test publisher is injected.
        if should_continue is not None and not should_continue():
            event["delivery"] = "suppressed_task_inactive"
        elif not frame.is_live and self.cfg["mqtt"]["mode"] == "mqtt":
            event["delivery"] = "suppressed_replay"
        elif frame.is_live and self.cfg["mqtt"]["mode"] == "mqtt" and \
                (datetime.now().astimezone() - frame.captured_at).total_seconds() > \
                float(self.cfg["mqtt"].get("max_alarm_age_seconds", 10)):
            event["delivery"] = "suppressed_stale"
        else:
            try:
                if should_continue is not None and isinstance(self.publisher, MqttPublisher):
                    event["delivery"] = self.publisher.publish(
                        self.topic, payload, should_send=should_continue,
                    )
                else:
                    event["delivery"] = self.publisher.publish(self.topic, payload)
            except Exception as exc:
                event["delivery"] = "failed_or_uncertain"
                event["delivery_error"] = f"{type(exc).__name__}: {exc}"
                LOG.error("alarm delivery failed or uncertain: %s", exc)
        if finding is not None and event["delivery"] in {"dry_run", "broker_puback", "failed_or_uncertain"}:
            # Do not blindly replay after an ambiguous network error.
            self.findings.accept(finding, confirmed)
        origin = evidence_cfg.get("upload_origin")
        event["image_delivery"] = "not_sent"
        if origin and frame.is_live and self.cfg["mqtt"]["mode"] == "mqtt" and \
                event["delivery"] == "broker_puback":
            try:
                args = (origin, self.cfg["device_code"], payload["messageId"], annotated)
                event["image_delivery"] = (upload_image(*args) if self.upload_password is None
                                           else upload_image(*args, password=self.upload_password))
            except Exception as exc:
                # Do not put HTTP request contents or credentials in logs.
                event["image_delivery"] = f"failed:{type(exc).__name__}"
        event_path.write_text(json.dumps(event, ensure_ascii=False, indent=2, allow_nan=False),
                              encoding="utf-8")
        LOG.info("event=%s delivery=%s image_delivery=%s position=%s evidence=%s",
                 payload["messageId"], event["delivery"], event["image_delivery"],
                 payload["evidence"]["positionStatus"], event_dir)
        return event

    def run(self, max_frames: int | None = None) -> int:
        source_cfg = self.cfg["source"]
        if source_cfg["kind"] == "directory":
            frames = image_directory(Path(source_cfg["directory"]),
                                     float(source_cfg.get("frame_interval_seconds", 0)))
        else:
            frames = orbbec_color(**orbbec_options(source_cfg))
        count = 0
        for frame in frames:
            self.process_frame(frame)
            count += 1
            if max_frames is not None and count >= max_frames:
                break
        return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Jetson-local termite detection and MQTT alarm service")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Useful for finite on-device smoke tests")
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be >= 1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    service = EdgeService(load_config(args.config))
    LOG.info("started source=%s mqtt=%s model_sha256=%s",
             service.cfg["source"]["kind"], service.cfg["mqtt"]["mode"], service.model_sha256)
    try:
        count = service.run(args.max_frames)
        LOG.info("finished after %d frames", count)
    except KeyboardInterrupt:
        LOG.info("stopped by operator")


if __name__ == "__main__":
    main()
