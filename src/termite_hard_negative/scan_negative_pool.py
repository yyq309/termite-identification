from __future__ import annotations

"""Scan termite-free images and collect false-positive hard-negative candidates."""

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from ultralytics import YOLO

from common import category_for, iter_images, safe_stem, write_rows

TERMITE_DETECT_DIR = Path(__file__).resolve().parents[1] / "termite_detect"
if str(TERMITE_DETECT_DIR) not in sys.path:
    sys.path.insert(0, str(TERMITE_DETECT_DIR))
from sliced_infer import detect_sliced  # noqa: E402


def _termite_index(names: dict[int, str]) -> int:
    for idx, name in names.items():
        if str(name).lower() == "termite":
            return int(idx)
    raise ValueError(f"'termite' class not found in classifier names: {names}")


def _predict_whole(model: YOLO, img: Image.Image, imgsz: int, conf: float, iou: float, device: str):
    result = model.predict(img, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)[0]
    boxes = result.boxes.xyxy.cpu().numpy() if len(result.boxes) else []
    scores = result.boxes.conf.cpu().numpy() if len(result.boxes) else []
    return [(list(b), float(s)) for b, s in zip(boxes, scores)]


def _crop_prob(cls_model: YOLO | None, termite_idx: int | None, img: Image.Image, box, imgsz: int, device: str) -> float:
    if cls_model is None or termite_idx is None:
        return -1.0
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.width, x2), min(img.height, y2)
    if x2 <= x1 or y2 <= y1:
        return -1.0
    crop = img.crop((x1, y1, x2, y2))
    result = cls_model.predict(crop, imgsz=imgsz, device=device, verbose=False)[0]
    return float(result.probs.data[termite_idx].item())


def _annotate(img: Image.Image, detections, out_path: Path) -> None:
    vis = img.copy()
    draw = ImageDraw.Draw(vis)
    width = max(2, img.width // 400)
    for box, score in detections:
        draw.rectangle(list(box), outline=(255, 0, 0), width=width)
        draw.text((box[0], max(0, box[1] - 14)), f"{score:.2f}", fill=(255, 0, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.save(out_path, quality=88)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--detector-weights", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True, help="Termite-free image file or directory.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--binary-weights", type=Path, default=None, help="Optional termite/non-termite classifier.")
    ap.add_argument("--det-conf", type=float, default=0.10)
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--no-sliced", action="store_true")
    ap.add_argument("--save-annotated", action="store_true")
    ap.add_argument("--save-crops", action="store_true")
    ap.add_argument("--max-images", type=int, default=0)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    detector = YOLO(str(args.detector_weights))
    classifier = YOLO(str(args.binary_weights)) if args.binary_weights else None
    termite_idx = _termite_index(classifier.names) if classifier else None

    images = iter_images(args.source)
    if args.max_images > 0:
        images = images[: args.max_images]
    if not images:
        raise SystemExit(f"No images found under {args.source}")

    prediction_rows: list[dict] = []
    crop_rows: list[dict] = []

    for n, path in enumerate(images, 1):
        img = Image.open(path).convert("RGB")
        if args.no_sliced:
            detections = _predict_whole(detector, img, args.imgsz, args.det_conf, args.iou, args.device)
        else:
            detections = detect_sliced(detector, img, args.tile, args.overlap, args.det_conf, args.iou, args.device)

        max_conf = max((score for _, score in detections), default=0.0)
        max_area = max((((b[2] - b[0]) * (b[3] - b[1])) / (img.width * img.height) for b, _ in detections), default=0.0)
        max_cls_prob = -1.0
        crop_dir = ""

        if detections and args.save_crops:
            crop_dir_path = args.out / "crops" / safe_stem(path, args.source if args.source.is_dir() else None)
            crop_dir_path.mkdir(parents=True, exist_ok=True)
            crop_dir = str(crop_dir_path)
        for det_idx, (box, score) in enumerate(detections):
            cls_prob = _crop_prob(classifier, termite_idx, img, box, 320, args.device)
            max_cls_prob = max(max_cls_prob, cls_prob)
            crop_path = ""
            if args.save_crops:
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(img.width, x2), min(img.height, y2)
                crop_path = str(Path(crop_dir) / f"{det_idx:03d}_{score:.2f}.jpg")
                img.crop((x1, y1, x2, y2)).save(crop_path, quality=92)
            crop_rows.append(
                {
                    "image_path": str(path),
                    "det_idx": det_idx,
                    "conf": f"{score:.6f}",
                    "classifier_termite_prob": "" if cls_prob < 0 else f"{cls_prob:.6f}",
                    "x1": f"{box[0]:.2f}",
                    "y1": f"{box[1]:.2f}",
                    "x2": f"{box[2]:.2f}",
                    "y2": f"{box[3]:.2f}",
                    "crop_path": crop_path,
                }
            )

        annotated_path = ""
        if detections and args.save_annotated:
            ann = args.out / "annotated" / f"{safe_stem(path, args.source if args.source.is_dir() else None)}.jpg"
            _annotate(img, detections, ann)
            annotated_path = str(ann)

        category = category_for(args.source, path) if args.source.is_dir() else path.parent.name
        prediction_rows.append(
            {
                "image_path": str(path),
                "source_dataset": path.parent.name,
                "negative_category": category,
                "detector_max_conf": f"{max_conf:.6f}",
                "detector_box_count": len(detections),
                "classifier_max_termite_prob": "" if max_cls_prob < 0 else f"{max_cls_prob:.6f}",
                "max_box_area_ratio": f"{max_area:.8f}",
                "is_sahi": int(not args.no_sliced),
                "human_label": "hard_negative" if detections else "",
                "review_note": "auto_fp_candidate" if detections else "",
                "annotated_image": annotated_path,
                "crop_dir": crop_dir,
            }
        )
        print(f"[{n}/{len(images)}] {path.name}: boxes={len(detections)} max_conf={max_conf:.3f}")

    fields = [
        "image_path",
        "source_dataset",
        "negative_category",
        "detector_max_conf",
        "detector_box_count",
        "classifier_max_termite_prob",
        "max_box_area_ratio",
        "is_sahi",
        "human_label",
        "review_note",
        "annotated_image",
        "crop_dir",
    ]
    write_rows(args.out / "predictions.csv", prediction_rows, fields)
    write_rows(args.out / "hard_negative_candidates.csv", [r for r in prediction_rows if int(r["detector_box_count"]) > 0], fields)
    if crop_rows:
        write_rows(
            args.out / "false_positive_boxes.csv",
            crop_rows,
            ["image_path", "det_idx", "conf", "classifier_termite_prob", "x1", "y1", "x2", "y2", "crop_path"],
        )
    print(f"Wrote {args.out / 'predictions.csv'}")


if __name__ == "__main__":
    main()
