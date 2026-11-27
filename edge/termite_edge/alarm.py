"""Project MQTT alarm schema and deliberately non-replaying publisher."""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path

from .detection import Detection


def alarm_payload(device_code: str, sequence: int, boot_id: str,
                  occurred_at: datetime, detections: list[Detection],
                  telemetry: dict | None = None) -> dict:
    if occurred_at.tzinfo is None:
        raise ValueError("alarm timestamp must include timezone")
    if not detections:
        raise ValueError("alarm requires confirmed detections")
    if sequence < 0:
        raise ValueError("sequence must be nonnegative")
    payload = {
        "messageId": f"{device_code}-termite-{boot_id}-{sequence}",
        "seq": sequence,
        "deviceCode": device_code,
        "timestamp": occurred_at.isoformat(timespec="milliseconds"),
        "version": "1.0",
        "messageType": "alarm",
        "alarmType": "TERMITE_DETECTED",
        "level": "WARN",
        "title": "发现疑似白蚁",
        "content": f"机器狗本地视觉模型经多帧确认，发现 {len(detections)} 处疑似白蚁；请人工复核。",
    }
    # JPEG bytes are transferred separately by authenticated HTTPS.
    telemetry = telemetry or {}
    task_id = telemetry.get("taskId")
    if isinstance(task_id, int) and not isinstance(task_id, bool) and task_id > 0:
        payload["taskId"] = task_id
    pos = telemetry.get("position", telemetry.get("pose", {}))
    if isinstance(pos, dict):
        lng, lat = pos.get("lng"), pos.get("lat")
        valid_pair = all(isinstance(v, (int, float)) and not isinstance(v, bool)
                         for v in (lng, lat))
        if valid_pair and -180 <= lng <= 180 and -90 <= lat <= 90:
            coord_system = pos.get("coordSystem", "WGS84")
            if coord_system in ("WGS84", "GCJ02"):
                payload["position"] = {"lng": lng, "lat": lat, "coordSystem": coord_system}
    return payload


def load_telemetry(path: Path | None, max_age_seconds: float = 10) -> dict:
    if path is None:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            return {}
        timestamp = datetime.fromisoformat(value["timestamp"].replace("Z", "+00:00"))
        if timestamp.tzinfo is None:
            return {}
        age = (datetime.now().astimezone() - timestamp).total_seconds()
        return value if 0 <= age <= max_age_seconds else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


class DryRunPublisher:
    def __init__(self, output_dir: Path):
        self.path = output_dir / "dry_run_alarms.jsonl"
        output_dir.mkdir(parents=True, exist_ok=True)

    def publish(self, topic: str, payload: dict) -> str:
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"topic": topic, "payload": payload}, ensure_ascii=False,
                                  allow_nan=False) + "\n")
        return "dry_run"


class MqttPublisher:
    """Publish a current alarm once; failed/uncertain alarms are not later replayed."""

    def __init__(self, config: dict, device_code: str, boot_id: str, *, credentials=None):
        self.host = config["host"]
        self.port = int(config.get("port", 8883))
        self.ca_file = config["ca_file"]
        self.timeout = float(config.get("timeout_seconds", 5))
        self.max_alarm_age = float(config.get("max_alarm_age_seconds", 10))
        self.client_id = config.get("client_id") or f"{device_code}-termite-{boot_id}"
        if credentials is None:
            self.username = os.environ.get(config.get("username_env", "TERMITE_MQTT_USERNAME"))
            self.password = os.environ.get(config.get("password_env", "TERMITE_MQTT_PASSWORD"))
        else:
            self.username, self.password = credentials
        if not self.host or not Path(self.ca_file).is_file():
            raise ValueError("MQTT requires host and a valid CA file")
        if not self.username or not self.password:
            raise ValueError("MQTT credentials are required")
        if self.timeout <= 0:
            raise ValueError("MQTT timeout must be positive")

    def publish(self, topic: str, payload: dict, *, should_send=None) -> str:
        import paho.mqtt.client as mqtt

        connected = threading.Event()
        accepted = {"value": False}
        client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                             client_id=self.client_id, protocol=mqtt.MQTTv311)
        client.username_pw_set(self.username, self.password)
        client.tls_set(ca_certs=self.ca_file)  # Default certificate and hostname validation remain enabled.

        def on_connect(_client, _userdata, _flags, reason_code, _properties):
            accepted["value"] = reason_code == 0
            connected.set()

        client.on_connect = on_connect
        try:
            client.connect(self.host, self.port, keepalive=30)
            client.loop_start()
            if not connected.wait(self.timeout) or not accepted["value"]:
                raise ConnectionError("MQTT connection was not accepted before timeout")
            occurred = datetime.fromisoformat(payload["timestamp"])
            if (datetime.now().astimezone() - occurred).total_seconds() > self.max_alarm_age:
                raise TimeoutError("alarm became stale while connecting; not published")
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False,
                              separators=(",", ":"))
            if should_send is not None and not should_send():
                return "suppressed_task_inactive"
            info = client.publish(topic, body.encode("utf-8"), qos=1, retain=False)
            if info.rc != mqtt.MQTT_ERR_SUCCESS:
                raise ConnectionError(f"MQTT publish failed with rc={info.rc}")
            info.wait_for_publish(timeout=self.timeout)
            if not info.is_published():
                raise TimeoutError("MQTT PUBACK not received before timeout; delivery is uncertain")
            return "broker_puback"
        finally:
            client.disconnect()
            client.loop_stop()


def new_boot_id() -> str:
    return uuid.uuid4().hex[:10]
