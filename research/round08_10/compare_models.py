"""Compare detector checkpoints on original images, holdout by default."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

TILE = 640
IMGSZ = 640
OVERLAP = 0.25
CONFIDENCE = 0.65
PATCH_NMS_IOU = 0.70  # Historical YOLO predictor default, made explicit for both models.
MERGE_NMS_IOU = 0.50
MATCH_THRESHOLDS = (0.50, 0.30)


def digest(path: Path) -> str:
    out = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            out.update(chunk)
    return out.hexdigest()


def tile_origins(width, height):
    step = int(TILE * (1 - OVERLAP))

    def axis(size):
        end = max(0, size - TILE)
        values = list(range(0, end + 1, step))
        if values[-1] != end:
            values.append(end)
        return values

    return [(x, y) for y in axis(height) for x in axis(width)]


def box_iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (total - intersection) if total > intersection else 0.0


def merge_nms(rows):
    """Same score sort and threshold convention as termite_edge.detection.nms."""
    if not rows:
        return []
    boxes = np.asarray(rows, dtype=float)
    areas = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    order = boxes[:, 4].argsort()[::-1]
    kept = []
    while order.size:
        i = int(order[0])
        kept.append(rows[i])
        rest = order[1:]
        iw = np.maximum(0, np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0]))
        ih = np.maximum(0, np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1]))
        intersection = iw * ih
        overlaps = intersection / (areas[i] + areas[rest] - intersection + 1e-9)
        order = rest[overlaps <= MERGE_NMS_IOU]
    return kept


def match_boxes(targets, predictions, threshold):
    """Highest confidence first; a target can be assigned to only one prediction."""
    available = set(range(len(targets)))
    matches, unmatched_predictions = [], []
    order = sorted(range(len(predictions)), key=lambda i: -predictions[i][4])
    for pred_index in order:
        best_iou, _, target_index = max(
            ((box_iou(predictions[pred_index], targets[i]), -i, i) for i in available),
            default=(0.0, 0, None),
        )
        if target_index is None or best_iou < threshold:
            unmatched_predictions.append(pred_index)
            continue
        available.remove(target_index)
        matches.append({"target_index": target_index, "prediction_index": pred_index, "iou": best_iou})
    return {
        "tp": len(matches),
        "fp": len(unmatched_predictions),
        "fn": len(available),
        "matches": matches,
        "unmatched_predictions": unmatched_predictions,
        "unmatched_targets": sorted(available),
    }


def threshold_key(value):
    return f"{value:.2f}"


def holdout_frames(pack, split="holdout"):
    manifest = pack / "review_frames.json"
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("review_frames.json must contain a nonempty frame array")
    scene_splits = {}
    for row in rows:
        if type(row["scene"]) is not int or row["split"] not in ("train", "holdout"):
            raise ValueError("Malformed scene or split in review_frames.json")
        if scene_splits.setdefault(row["scene"], row["split"]) != row["split"]:
            raise ValueError(f"Scene crosses train and holdout: {row['scene']}")
    holdout = [row for row in rows if row["split"] == split]
    if not holdout:
        raise ValueError(f"No {split} frames in review_frames.json")
    seen_images, seen_paths = set(), set()
    for row in holdout:
        name = row["image"]
        if name in seen_images or row["packed_image"] in seen_paths:
            raise ValueError(f"Duplicate holdout entry: {name}")
        seen_images.add(name)
        seen_paths.add(row["packed_image"])
        status, width, height, boxes = (row[k] for k in ("status", "width", "height", "boxes_xyxy"))
        if status not in ("visible", "empty", "uncertain"):
            raise ValueError(f"Unconfirmed frame status: {name}")
        if type(width) is not int or type(height) is not int or width < 1 or height < 1:
            raise ValueError(f"Invalid image dimensions: {name}")
        if not isinstance(boxes, list) or (status == "visible") != bool(boxes):
            raise ValueError(f"Invalid box count for status {status}: {name}")
        for box in boxes:
            if (not isinstance(box, list) or len(box) != 4
                    or not all(type(v) in (float, int) and math.isfinite(v) for v in box)):
                raise ValueError(f"Invalid annotation box: {name}")
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"Annotation outside original image: {name}")
        img = (pack / row["packed_image"]).resolve(strict=True)
        if pack not in img.parents or digest(img) != row["sha256"]:
            raise ValueError(f"Holdout path or SHA-256 mismatch: {name}")
        with Image.open(img) as image:
            if image.size != (width, height):
                raise ValueError(f"Holdout dimension mismatch: {name}")
        row["_path"] = img
    return sorted(holdout, key=lambda row: (row["scene"], row["image"]))


def infer(model, image, device):
    width, height = image.size
    patches = [(0, 0, image)]
    if width > TILE or height > TILE:
        patches.extend(
            (x, y, image.crop((x, y, min(x + TILE, width), min(y + TILE, height))))
            for x, y in tile_origins(width, height)
        )
    all_boxes = []
    for x, y, patch in patches:
        result = model.predict(
            patch, imgsz=IMGSZ, conf=CONFIDENCE, iou=PATCH_NMS_IOU,
            device=device, half=False, verbose=False,
        )[0]
        if result.boxes is None:
            continue
        for box, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
            candidate = [float(box[0]) + x, float(box[1]) + y,
                         float(box[2]) + x, float(box[3]) + y, float(score)]
            if not all(math.isfinite(value) for value in candidate):
                raise ValueError("Detector returned a nonfinite coordinate or score")
            all_boxes.append(candidate)
    return merge_nms(all_boxes), len(patches)


def summarize(records):
    n_empty = sum(row["status"] == "empty" for row in records)
    n_visible = sum(row["status"] == "visible" for row in records)
    empty_fp_frames = sum(row["status"] == "empty" and bool(row["predictions_xyxy_conf"]) for row in records)
    latencies = [row["latency_ms"] for row in records]

    def rate(n, d):
        return n / d if d else None

    summary = {
        "images": len(records),
        "positive_images": n_visible,
        "empty_images": n_empty,
        "reference_targets": sum(len(row["targets_xyxy"]) for row in records),
        "empty_false_positive_images": empty_fp_frames,
        "empty_false_positive_image_rate": rate(empty_fp_frames, n_empty),
        "empty_false_positive_boxes": sum(len(row["predictions_xyxy_conf"]) for row in records
                                          if row["status"] == "empty"),
        "latency_ms": {"mean": statistics.mean(latencies), "median": statistics.median(latencies),
                       "p95": float(np.percentile(latencies, 95)), "max": max(latencies)},
        "matching": {},
    }
    for threshold in MATCH_THRESHOLDS:
        key = threshold_key(threshold)
        counts = {name: sum(row["matching"][key][name] for row in records) for name in ("tp", "fp", "fn")}
        hit_frames = sum(row["status"] == "visible" and row["matching"][key]["tp"] > 0 for row in records)
        counts.update(
            recall=rate(counts["tp"], counts["tp"] + counts["fn"]),
            precision=rate(counts["tp"], counts["tp"] + counts["fp"]),
            positive_images_with_match=hit_frames,
            positive_image_recall=rate(hit_frames, n_visible),
        )
        summary["matching"][key] = counts
    return summary


def assess(role, weights, device, rows, yolo):
    weight_sha = digest(weights)
    model = yolo(str(weights))
    if model.task != "detect" or len(model.names) != 1:
        raise ValueError(f"{role} must be a single-class detection checkpoint: {weights.name}")
    with Image.open(rows[0]["_path"]) as file:
        infer(model, file.convert("RGB"), device)  # warm up full-size and tile-size passes
    records = []
    for index, row in enumerate(rows, 1):
        with Image.open(row["_path"]) as file:
            image = file.convert("RGB")
        start = time.perf_counter()
        predictions, passes = infer(model, image, device)
        ms = (time.perf_counter() - start) * 1000
        targets = row["boxes_xyxy"]
        records.append({
            "image": row["image"], "scene": row["scene"], "status": row["status"],
            "width": row["width"], "height": row["height"], "sha256": row["sha256"],
            "targets_xyxy": targets, "predictions_xyxy_conf": predictions, "latency_ms": ms,
            "passes": passes,
            "matching": {threshold_key(t): match_boxes(targets, predictions, t) for t in MATCH_THRESHOLDS},
        })
        print(f"{role} {index}/{len(rows)} scene={row['scene']} "
              f"status={row['status']} boxes={len(predictions)} latency_ms={ms:.1f}", flush=True)
    if digest(weights) != weight_sha:
        raise ValueError(f"{role} weights were changed during evaluation")
    return {"weights": weights.name, "weights_sha256": weight_sha, "class_names": model.names,
            "summary": summarize(records), "frames": records}


def differences(a, b):
    aa, bb = a["summary"], b["summary"]
    return {
        "empty_false_positive_images": bb["empty_false_positive_images"] - aa["empty_false_positive_images"],
        "empty_false_positive_boxes": bb["empty_false_positive_boxes"] - aa["empty_false_positive_boxes"],
        "matching": {
            key: {metric: bb["matching"][key][metric] - aa["matching"][key][metric]
                  for metric in ("tp", "fp", "fn", "positive_images_with_match")}
            for key in aa["matching"]
        },
        "p95_latency_ms": bb["latency_ms"]["p95"] - aa["latency_ms"]["p95"],
    }


def model_path(path):
    weights = path.resolve(strict=True)
    if not weights.is_file() or weights.suffix.lower() != ".pt":
        raise ValueError(f"Not a local .pt checkpoint: {path}")
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="Trusted local .pt checkpoint")
    role = parser.add_mutually_exclusive_group(required=True)
    role.add_argument("--candidate", type=Path, help="Trusted local .pt checkpoint")
    role.add_argument("--baseline-only", action="store_true", help="Run only the baseline on the holdout")
    parser.add_argument("--device", default="0", help="Ultralytics device, e.g. 0 or cpu")
    parser.add_argument("--threads", type=int, default=4, help="Torch CPU thread count")
    parser.add_argument("--training-diagnostic", action="store_true",
                        help="Explicitly evaluate training originals; result is not an independent test")
    parser.add_argument("--output", type=Path, required=True, help="New JSON path (must not exist)")
    args = parser.parse_args()
    pack = args.pack.resolve(strict=True)
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        parser.error(f"Will not overwrite existing output: {output}")
    if not output.parent.is_dir():
        parser.error(f"Output parent directory does not exist: {output.parent}")
    if args.threads < 1:
        parser.error("--threads must be positive")
    baseline = model_path(args.baseline)
    candidate = model_path(args.candidate) if args.candidate else None
    if candidate is not None and (candidate == baseline or digest(candidate) == digest(baseline)):
        parser.error("Baseline and candidate must have different checkpoint bytes")
    manifest = pack / "review_frames.json"
    manifest_sha = digest(manifest)
    split = "train" if args.training_diagnostic else "holdout"
    rows = holdout_frames(pack, split=split)
    usable = [row for row in rows if row["status"] != "uncertain"]
    if not usable:
        parser.error(f"No confirmed {split} frames to evaluate")

    import torch
    import ultralytics
    from ultralytics import YOLO

    torch.set_num_threads(args.threads)
    results = {
        "schema_version": 1,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "review_frames_sha256": manifest_sha,
        "evaluated_split": split,
        "independent_evaluation": not args.training_diagnostic,
        "evaluated_scenes": sorted({row["scene"] for row in rows}),
        "excluded_uncertain": [row["image"] for row in rows if row["status"] == "uncertain"],
        "settings": {
            "full_image_pass": True, "tile_size": TILE, "imgsz": IMGSZ, "tile_overlap": OVERLAP,
            "confidence": CONFIDENCE, "patch_nms_iou": PATCH_NMS_IOU, "merge_nms_iou": MERGE_NMS_IOU,
            "match_iou": MATCH_THRESHOLDS, "device": args.device, "half": False, "torch_threads": args.threads,
            "torch_version": str(torch.__version__), "ultralytics_version": ultralytics.__version__,
            "latency_scope": "one untimed warmup per model; tiling + inference + NMS, excludes image decode",
            "latency_is_not_jetson_performance": True,
        },
        "baseline": assess("baseline", baseline, args.device, usable, YOLO),
    }
    if not args.training_diagnostic:
        results["holdout_scenes"] = results["evaluated_scenes"]
    if candidate:
        results["candidate"] = assess("candidate", candidate, args.device, usable, YOLO)
        results["candidate_minus_baseline"] = differences(results["baseline"], results["candidate"])
    if digest(manifest) != manifest_sha or any(digest(r["_path"]) != r["sha256"] for r in rows):
        raise ValueError("Manifest or holdout image changed during evaluation")
    payload = json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(f"PASS: {split} comparison written to {output}", flush=True)


if __name__ == "__main__":
    main()
