"""Finite live-camera local-only test, with per-run logs. Cannot publish real MQTT."""
import argparse
import logging
import sys
import time

from common import ROOT, check_files, check_runtime, new_run, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-frames", type=int, default=100)
    args = parser.parse_args()
    if args.max_frames < 1:
        parser.error("--max-frames must be >=1")
    check_files()
    check_runtime()
    from termite_edge.service import EdgeService, load_config
    from termite_edge.sources import orbbec_color, orbbec_options
    cfg = load_config(ROOT / "config.local_test.json")
    folder = new_run("live_test")
    cfg["output"]["directory"] = str(folder)
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(folder / "run.log", encoding="utf-8")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True,
                        handlers=handlers)
    summary = {"mode": "dry_run", "max_frames": args.max_frames, "processed_frames": 0,
               "status": "starting", "output": str(folder)}
    write_json(folder / "run_summary.json", summary)
    stream = None
    started = time.monotonic()
    try:
        service = EdgeService(cfg)
        logging.info("LOCAL TEST ONLY; no MQTT; camera opens now; model_sha256=%s", service.model_sha256)
        src = cfg["source"]
        stream = orbbec_color(**orbbec_options(src))
        for frame in stream:
            service.process_frame(frame)
            summary["processed_frames"] += 1
            if summary["processed_frames"] >= args.max_frames:
                break
        summary["status"] = "completed"
    except KeyboardInterrupt:
        summary["status"] = "stopped_by_operator"
        logging.info("Operator stopped test")
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        logging.exception("Local test failed")
        raise
    finally:
        try:
            if stream is not None:
                stream.close()
        finally:
            summary["elapsed_seconds_including_setup"] = round(time.monotonic() - started, 3)
            summary["event_count"] = len(list((folder / "events").glob("*/event.json")))
            write_json(folder / "run_summary.json", summary)
            print("Results:", folder, flush=True)
            for handler in handlers:
                logging.getLogger().removeHandler(handler)
                handler.close()


if __name__ == "__main__":
    main()
