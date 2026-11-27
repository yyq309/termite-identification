"""Read 20 real color frames and save two samples; no model or MQTT."""
import time
import logging

from common import ROOT, check_files, check_space, new_run, write_json


def main():
    cfg = check_files()
    check_space()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from termite_edge.sources import orbbec_color, orbbec_options
    folder = new_run("camera_check")
    stream = orbbec_color(**orbbec_options(cfg["source"]))
    count = 0
    started = time.monotonic()
    try:
        for frame in stream:
            count += 1
            if count == 1:
                frame.image.save(folder / "first.jpg", quality=92)
            if count == 20:
                frame.image.save(folder / "last.jpg", quality=92)
                break
            print("color frame", count, "size", frame.image.size, flush=True)
        if count != 20:
            raise RuntimeError(f"Camera stopped early after {count} frames")
        metadata = {"frames": count, "width": frame.image.width, "height": frame.image.height,
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                    "sample_image": str((folder / "last.jpg").relative_to(ROOT)),
                    "source": frame.source_name,
                    "configured_serial_number": cfg["source"].get("serial_number", "")}
        write_json(folder / "camera.json", metadata)
        write_json(ROOT / "output" / "camera_check" / "latest.json", metadata)
        print("PASS: 20 color frames. Open first.jpg and last.jpg:", folder)
        print("No model inference, video recording or MQTT was performed.")
    finally:
        stream.close()


if __name__ == "__main__":
    main()
