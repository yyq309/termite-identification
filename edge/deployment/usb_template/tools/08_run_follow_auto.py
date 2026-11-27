"""Follow-triggered Jetson termite detection. Default: local evidence only."""
import argparse
import getpass
import logging
import os
import signal
import time
from contextlib import ExitStack
from pathlib import Path

from common import MIN_FREE_BYTES, ROOT, check_runtime, new_run
from cloud_common import load_cloud_config


def read_service_credentials(directory):
    if not directory or not Path(directory).is_absolute():
        raise RuntimeError("Start --service through the installed systemd service with LoadCredential")
    values = []
    for name in ("mqtt_password", "https_password"):
        try:
            with (Path(directory) / name).open("rb") as file:
                raw = file.read(4097)
            value = raw.decode("utf-8").rstrip("\r\n")
            if len(raw) > 4096 or not value or any(ord(c) < 32 for c in value):
                raise ValueError("invalid credential")
        except (OSError, ValueError):
            raise RuntimeError(f"Missing or invalid systemd credential: {name}") from None
        values.append(value)
    return tuple(values)


def _terminate(_sig, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.mqtt.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--observe", action="store_true", help="Read status only; never open camera")
    mode.add_argument("--send-live-alarms", action="store_true", help="Allow actual cloud alarms")
    mode.add_argument("--service", action="store_true", help="Noninteractive live mode for installed systemd unit")
    parser.add_argument("--status-lease-seconds", type=float, default=15)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from termite_edge.evidence import UPLOAD_PASSWORD_ENV
    from termite_edge.follow import FollowGate, FollowRunner, FollowSubscriber
    from termite_edge.locks import exclusive_lock
    from termite_edge.service import EdgeService
    from termite_edge.sources import orbbec_color, orbbec_options

    gate = FollowGate(args.status_lease_seconds)
    cfg = load_cloud_config(args.config.resolve())
    device = cfg["device_code"]
    if cfg["source"].get("serial_number") != "GEMINI335_SERIAL":
        raise ValueError("Auto-follow capture requires the registered Gemini335 GEMINI335_SERIAL")
    if not args.observe:
        check_runtime()
    mqtt_cfg = dict(cfg["mqtt"])
    live = args.send_live_alarms or args.service
    https_password = None
    if args.service:
        password, https_password = read_service_credentials(os.environ.get("CREDENTIALS_DIRECTORY"))
    else:
        if args.send_live_alarms:
            print("LIVE mode: creates real termite alerts during real follow tasks. Backend dedupe still applies.")
            if input(f"Type {device} to authorize this run: ").strip() != device:
                parser.error("cancelled before connecting")
        password = os.environ.get("TERMITE_MQTT_PASSWORD") or getpass.getpass(
            f"{device} MQTT password (not saved): ",
        )
        if not password:
            parser.error("empty device MQTT password")
        if args.send_live_alarms:
            https_password = os.environ.get(UPLOAD_PASSWORD_ENV) or getpass.getpass(
                "Separate device HTTPS upload password (blank skips JPEG): ",
            )
    cfg["mqtt"]["mode"] = "mqtt" if live else "dry_run"
    cfg["evidence"] = {"rtk_json": str(ROOT / "output" / "rtk_fix.json")}
    if https_password:
        cfg["evidence"]["upload_origin"] = "https://robot.example.com"
    if args.service:
        cfg["output"]["log_frames"] = False
        cfg["output"]["min_free_bytes"] = MIN_FREE_BYTES
        logging.info("Production mode armed; waiting for confirmed hardware FOLLOWING")
    signal.signal(signal.SIGTERM, _terminate)
    try:
        with exclusive_lock(ROOT / "output" / "follow_auto.lock",
                            "A follow auto runner is already active for this deployment"):
            with ExitStack() as stack:
                def service_factory(settings=None):
                    selected = cfg if settings is None else settings
                    folder = new_run("follow_auto")
                    selected["output"]["directory"] = str(folder)
                    logging.info("Evidence directory: %s; alarm mode: %s", folder, selected["mqtt"]["mode"])
                    return EdgeService(selected, mqtt_credentials=(device, password) if live else None,
                                       upload_password=https_password if live else None)

                updates = None
                if args.service and (ROOT / "config.model-update.pub.pem").exists():
                    from termite_edge.model_updates import ModelUpdates
                    try:
                        updates = stack.enter_context(ModelUpdates(ROOT, cfg, https_password, service_factory))
                    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                        logging.error("Remote model updates unavailable; keeping the baseline model (%s)",
                                      type(exc).__name__)
                update_options = {"updates": updates} if updates else {}
                stack.enter_context(FollowSubscriber(mqtt_cfg, device, gate, device, password, **update_options))
                if args.observe:
                    previous = gate.accepted_count()
                    while True:
                        time.sleep(5)
                        count = gate.accepted_count()
                        logging.info("Observe only: active=%s accepted_updates_in_5s=%d",
                                     gate.active() is not None, count - previous)
                        previous = count
                else:
                    options = orbbec_options(cfg["source"])
                    options["wait_ms"] = min(options["wait_ms"], 1000)
                    factory = updates.initial_service if updates else service_factory
                    FollowRunner(gate, factory, lambda active: orbbec_color(**options, should_continue=active),
                                 **update_options).run()
    except KeyboardInterrupt:
        logging.info("Follow auto runner stopped")


if __name__ == "__main__":
    main()
