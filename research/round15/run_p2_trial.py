"""Run the archived P2 checkpoint on one local still photo; no camera or alert I/O."""

import argparse
import hashlib
import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw


WEIGHT_NAME = "termite_detect_round15_p2.pt"
WEIGHT_SHA256 = "71b0870235c6440c9a765f09e3ce8957d6bd384bd6bdf56a98fef930703a7647"
PROFILE = dict(tile=640, imgsz=640, overlap=.25, conf=.65, patch_iou=.70, merge_iou=.50)


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def origins(length):
    end = max(0, length - PROFILE["tile"])
    steps = list(range(0, end + 1, int(PROFILE["tile"] * (1 - PROFILE["overlap"]))))
    return steps if steps[-1] == end else steps + [end]


def merge_nms(boxes):
    if not boxes:
        return []
    values = np.asarray(boxes, dtype=float)
    areas = np.maximum(0, values[:, 2] - values[:, 0]) * np.maximum(0, values[:, 3] - values[:, 1])
    order = values[:, 4].argsort()[::-1]
    keep = []
    while order.size:
        i = int(order[0])
        keep.append(boxes[i])
        neighbors = order[1:]
        dx = np.maximum(0, np.minimum(values[i, 2], values[neighbors, 2]) -
                        np.maximum(values[i, 0], values[neighbors, 0]))
        dy = np.maximum(0, np.minimum(values[i, 3], values[neighbors, 3]) -
                        np.maximum(values[i, 1], values[neighbors, 1]))
        overlap = dx * dy
        keep_neighbors = overlap / (areas[i] + areas[neighbors] - overlap + 1e-9)
        order = neighbors[keep_neighbors <= PROFILE["merge_iou"]]
    return keep


def run_detector(model, photo, device):
    w, h = photo.size
    t = PROFILE["tile"]
    tiles = [(0, 0, photo)]
    if w > t or h > t:
        tiles.extend((x, y, photo.crop((x, y, min(x + t, w), min(y + t, h))))
                     for y in origins(h) for x in origins(w))
    boxes = []
    for x, y, tile in tiles:
        out = model.predict(tile, imgsz=PROFILE["imgsz"], conf=PROFILE["conf"],
                            iou=PROFILE["patch_iou"], device=device, verbose=False)[0].boxes
        if out is None:
            continue
        for b, score in zip(out.xyxy.cpu().numpy(), out.conf.cpu().numpy()):
            vals = [float(b[0]) + x, float(b[1]) + y, float(b[2]) + x, float(b[3]) + y, float(score)]
            if not all(np.isfinite(vals)):
                raise ValueError("Non-finite detection")
            if 0 <= vals[0] < vals[2] <= w and 0 <= vals[1] < vals[3] <= h:
                boxes.append(vals)
    return merge_nms(boxes)


def default_weights():
    folder = Path(__file__).resolve().parent
    local = folder / WEIGHT_NAME
    if local.is_file() or len(folder.parents) < 2:
        return local
    return folder.parents[1] / "models" / "candidates" / WEIGHT_NAME


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--image", type=Path, required=True)
    cli.add_argument("--weights", type=Path, default=default_weights())
    cli.add_argument("--device", default="0", help="Use 0 on Jetson, or cpu for a local check")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    weights = args.weights.resolve(strict=True)
    if sha256(weights) != WEIGHT_SHA256:
        raise ValueError("Wrong checkpoint or Git LFS pointer only. Run git lfs pull and try again.")
    source = args.image.resolve(strict=True)
    with Image.open(source) as image:
        photo = image.convert("RGB")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    import torch
    from ultralytics import YOLO

    if args.device == "cpu":
        torch.set_num_threads(4)
    model = YOLO(str(weights))
    if model.task != "detect" or len(model.names) != 1 or model.model.model[-1].stride.tolist() != [4., 8., 16., 32.]:
        raise ValueError("Expected the four-scale P2 object detector")
    start = time.perf_counter()
    boxes = run_detector(model, photo, args.device)
    elapsed = time.perf_counter() - start
    out = args.output or Path("trial_output") / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6])
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source, out / ("original" + source.suffix.lower()))
    draw = ImageDraw.Draw(photo)
    for x1, y1, x2, y2, score in boxes:
        draw.rectangle((x1, y1, x2, y2), outline="#ff3030", width=3)
        label = f"{score:.2f}"
        xy = (x1, max(0, y1 - 14))
        draw.rectangle(draw.textbbox(xy, label), fill="black")
        draw.text(xy, label, fill="white")
    photo.save(out / "annotated.png")
    payload = dict(weight_sha256=WEIGHT_SHA256, settings=PROFILE, source=source.name,
                   source_sha256=sha256(source), width=photo.width, height=photo.height,
                   boxes_xyxy_conf=boxes, inference_seconds=elapsed, alarm_sent=False)
    (out / "result.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{len(boxes)} candidate box(es) in {elapsed:.2f}s. Output: {out.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        raise SystemExit(str(exc))
