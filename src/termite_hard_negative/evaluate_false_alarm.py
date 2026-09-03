from __future__ import annotations

"""Evaluate false alarms on termite-free folders."""

import argparse
import sys
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

from common import iter_images, write_rows

TERMITE_DETECT_DIR = Path(__file__).resolve().parents[1] / "termite_detect"
if str(TERMITE_DETECT_DIR) not in sys.path:
    sys.path.insert(0, str(TERMITE_DETECT_DIR))
from sliced_infer import detect_sliced  # noqa: E402


def _predict_whole(model: YOLO, img: Image.Image, imgsz: int, conf: float, iou: float, device: str):
    result = model.predict(img, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)[0]
    scores = result.boxes.conf.cpu().numpy() if len(result.boxes) else []
    return [float(s) for s in scores]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--neg-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--confs", type=float, nargs="+", default=[0.10, 0.25, 0.45, 0.55, 0.75])
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--no-sliced", action="store_true")
    args = ap.parse_args()

    images = iter_images(args.neg_dir)
    if not images:
        raise SystemExit(f"No images found under {args.neg_dir}")

    model = YOLO(str(args.weights))
    rows = []
    for conf in args.confs:
        fired = 0
        boxes = 0
        max_scores = []
        for path in images:
            img = Image.open(path).convert("RGB")
            if args.no_sliced:
                scores = _predict_whole(model, img, args.imgsz, conf, args.iou, args.device)
            else:
                scores = [score for _, score in detect_sliced(model, img, args.tile, args.overlap, conf, args.iou, args.device)]
            if scores:
                fired += 1
                boxes += len(scores)
                max_scores.append(max(scores))
        rows.append(
            {
                "conf": f"{conf:.3f}",
                "num_images": len(images),
                "fp_images": fired,
                "fp_boxes": boxes,
                "false_alarm_rate": f"{fired / len(images):.6f}",
                "false_positives_per_image": f"{boxes / len(images):.6f}",
                "mean_max_conf_when_fired": f"{sum(max_scores) / len(max_scores):.6f}" if max_scores else "0",
                "max_conf": f"{max(max_scores):.6f}" if max_scores else "0",
            }
        )
        print(f"conf={conf:.2f}: FAR={fired}/{len(images)} ({fired / len(images):.1%}), FPPI={boxes / len(images):.2f}")

    fields = [
        "conf",
        "num_images",
        "fp_images",
        "fp_boxes",
        "false_alarm_rate",
        "false_positives_per_image",
        "mean_max_conf_when_fired",
        "max_conf",
    ]
    write_rows(args.out, rows, fields)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
