"""Explicit opt-in MQTT setup. Password is prompted, never saved in config or reports."""
import getpass
import json
import os
import re
from pathlib import Path

from common import ROOT, MODEL_SHA256, sha256, verify_manifest


def validate_cloud_policy(cfg: dict) -> None:
    if cfg.get("mqtt", {}).get("mode") != "mqtt":
        raise ValueError("Cloud test requires mqtt.mode=mqtt in a separate config.mqtt.json")
    if cfg.get("source", {}).get("kind") != "orbbec":
        raise ValueError("Cloud live configuration must use real camera source")
    if cfg.get("device_code") != "DOG-EXAMPLE-01":
        raise ValueError("This delivery is verified for registered DOG-EXAMPLE-01 only; do not publish placeholder device IDs")
    if str(cfg.get("model", {}).get("device")) != "0":
        raise ValueError("The camera recognition test must use GPU 0")
    if cfg.get("mqtt", {}).get("client_id"):
        raise ValueError("Leave client_id empty: each run generates a unique termite-module Client ID")
    if cfg["mqtt"].get("host") != "mqtt.example.com" or int(cfg["mqtt"].get("port", 0)) != 8883:
        raise ValueError("Broker differs from the verified cloud target; reconfirm configuration before sending")
    if cfg["mqtt"].get("username_env") != "TERMITE_MQTT_USERNAME" or cfg["mqtt"].get("password_env") != "TERMITE_MQTT_PASSWORD":
        raise ValueError("Use the delivered credential environment-variable names")


def load_cloud_config(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError("Create config.mqtt.json from config.mqtt.example.json first; do not change local-test config")
    bad = verify_manifest()
    if bad:
        raise ValueError("Package integrity failed: " + ", ".join(bad))
    from termite_edge.service import load_config
    cfg = load_config(path)
    validate_cloud_policy(cfg)
    if sha256(Path(cfg["model"]["weights"])) != MODEL_SHA256:
        raise ValueError("Candidate model checksum mismatch")
    if not Path(cfg["mqtt"]["ca_file"]).is_file():
        raise FileNotFoundError("MQTT CA certificate not found")
    if sha256(Path(cfg["mqtt"]["ca_file"])) != "0000000000000000000000000000000000000000000000000000000000000000":
        raise ValueError("Configured CA differs from the certificate verified against the cloud Broker")
    return cfg


def confirm_and_credentials(cfg: dict, purpose: str) -> None:
    device = cfg["device_code"]
    print("\nREAL MQTT TEST:", purpose)
    print("Broker:", cfg["mqtt"]["host"], "TLS port:", cfg["mqtt"]["port"])
    print("Topic:", f"tower-inspection/dog/{device}/alarm")
    print("This can create a REAL backend alarm. Existing open TERMITE_DETECTED alarms may suppress a new row.")
    print("No hardware status, heartbeat, motion command or old alarm will be sent.")
    if input(f"Type {device} to confirm, or press Enter to cancel: ").strip() != device:
        raise RuntimeError("Cancelled by operator; no MQTT connection made")
    username = os.environ.get("TERMITE_MQTT_USERNAME") or input(f"Device MQTT username [{device}]: ").strip() or device
    if username != device:
        raise ValueError("Use the device publisher account, not the read-only monitor or Web login")
    password = os.environ.get("TERMITE_MQTT_PASSWORD") or getpass.getpass("Device MQTT password (hidden; not saved): ")
    if not password:
        raise ValueError("Empty password; no message sent")
    os.environ["TERMITE_MQTT_USERNAME"] = username
    os.environ["TERMITE_MQTT_PASSWORD"] = password


def forget_credentials() -> None:
    os.environ.pop("TERMITE_MQTT_PASSWORD", None)
