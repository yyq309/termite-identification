"""Run GPU still-image inference on a captured real frame; not a temporal accuracy test."""
import argparse
import json
import time
from pathlib import Path

from common import ROOT, check_files, check_runtime, new_run, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, help="Optional known real sample image")
    args = parser.parse_args()
    cfg = check_files()
    check_runtime()
    from PIL import Image, ImageDraw
    from termite_edge.detection import YoloDetector
    if args.image:
        sample = args.image.resolve()
    else:
        meta = ROOT / "output" / "camera_check" / "latest.json"
        if not meta.is_file():
            raise RuntimeError("Run tools/02_check_camera.py first, or pass --image /path/to/photo.jpg")
        sample = (ROOT / json.loads(meta.read_text(encoding="utf-8"))["sample_image"]).resolve()
        sample.relative_to(ROOT.resolve())
    model = cfg["model"]
    detector = YoloDetector(str(ROOT / model["weights"]), "0", model["confidence"],
                            model["tile_size"], model["tile_overlap"], model["nms_iou"])
    with Image.open(sample) as source:
        image = source.convert("RGB")
    started = time.monotonic()
    detections = detector.detect(image)
    elapsed = time.monotonic() - started
    folder = new_run("model_check")
    image.save(folder / "original.jpg", quality=92)
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    for det in detections:
        draw.rectangle(det.xyxy, outline="red", width=3)
        draw.text((det.xyxy[0], max(0, det.xyxy[1] - 14)), f"{det.confidence:.2f}", fill="red")
    marked.save(folder / "annotated.jpg", quality=92)
    write_json(folder / "inference.json", {"sample": str(sample), "detections": [d.as_dict() for d in detections],
               "inference_seconds": round(elapsed, 3), "note": "GPU still-image plumbing check, not temporal or accuracy validation"})
    print(f"PASS: GPU inference executed; candidate boxes={len(detections)}, time={elapsed:.3f}s")
    print("Inspect original.jpg and annotated.jpg:", folder)
    print("Zero boxes does not mean camera failure. No MQTT or temporal gate was used.")


if __name__ == "__main__":
    main()
