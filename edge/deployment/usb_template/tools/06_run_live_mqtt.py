"""Real camera -> inference -> at most one attempted MQTT alarm per run."""
import argparse
import getpass
import logging
import os
import sys
import time
from pathlib import Path

from common import ROOT, check_runtime, new_run, write_json
from cloud_common import confirm_and_credentials, forget_credentials, load_cloud_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.mqtt.json")
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--send-live-alarms", action="store_true")
    parser.add_argument("--with-evidence", action="store_true",
                        help="Read RTK bridge output and upload annotated JPEG to the cloud")
    args = parser.parse_args()
    if not args.send_live_alarms:
        parser.error("No action taken. Add --send-live-alarms only for a real field alarm test")
    if args.max_frames < 1:
        parser.error("--max-frames must be positive")
    cfg = load_cloud_config(args.config.resolve())
    check_runtime()
    from termite_edge.service import EdgeService
    from termite_edge.evidence import UPLOAD_PASSWORD_ENV
    from termite_edge.sources import orbbec_color, orbbec_options
    confirm_and_credentials(cfg, "REAL CAMERA DETECTION; maximum ONE event delivery attempt")
    if args.with_evidence:
        cfg["evidence"] = {"rtk_json": str(ROOT / "output" / "rtk_fix.json"),
                           "upload_origin": "https://robot.example.com"}
    else:
        cfg.pop("evidence", None)
    folder = new_run("live_mqtt")
    cfg["output"]["directory"] = str(folder)
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(folder / "run.log", encoding="utf-8")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True,
                        handlers=handlers)
    summary = {"mode": "mqtt", "processed_frames": 0, "max_frames": args.max_frames,
               "max_event_attempts": 1, "event_attempts": 0, "status": "starting", "backend_ingestion": "not_verified"}
    write_json(folder / "run_summary.json", summary)
    stream = None
    started = time.monotonic()
    try:
        if args.with_evidence and not os.environ.get(UPLOAD_PASSWORD_ENV):
            password = getpass.getpass("Device HTTPS upload password (separate from MQTT; blank skips image): ")
            if password:
                os.environ[UPLOAD_PASSWORD_ENV] = password
            del password
        service = EdgeService(cfg)
        src = cfg["source"]
        stream = orbbec_color(**orbbec_options(src))
        for frame in stream:
            event = service.process_frame(frame)
            summary["processed_frames"] += 1
            if event:
                summary["event_attempts"] = 1
                summary["messageId"] = event["payload"]["messageId"]
                summary["delivery"] = event["delivery"]
                summary["image_delivery"] = event["image_delivery"]
                summary["position_status"] = event["payload"]["evidence"]["positionStatus"]
                logging.info("One event attempted; stopping to prevent repeated/uncertain alarms")
                break
            if summary["processed_frames"] >= args.max_frames:
                break
        summary["status"] = "completed"
    except KeyboardInterrupt:
        summary["status"] = "stopped_by_operator"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        logging.exception("Live MQTT test failed")
        raise
    finally:
        try:
            if stream is not None:
                stream.close()
        finally:
            forget_credentials()
            os.environ.pop(UPLOAD_PASSWORD_ENV, None)
            summary["elapsed_seconds_including_setup"] = round(time.monotonic() - started, 3)
            write_json(folder / "run_summary.json", summary)
            print("Results:", folder)
            print("Check backend ingestion separately. No event means no alarm was attempted.")
            for handler in handlers:
                logging.getLogger().removeHandler(handler)
                handler.close()


if __name__ == "__main__":
    main()
