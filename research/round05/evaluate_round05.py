from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from build_round05_dataset import SPLITS, STANDALONE_TEST_EMPTY, field_images


ROOT = Path(r"E:\机器狗\gemini335白蚁拍摄\新场景")
IMAGES = ROOT / "新场景"
OUT = ROOT / "analysis_20261014"
PREDICTIONS = OUT / "baseline_round04" / "predictions.csv"
ANNOTATIONS = [
    ROOT / "annotations_scene01_07.json",
    ROOT / "annotations_scene08_14.json",
    ROOT / "annotations_scene15_21.json",
]
EXCLUDED = {"有白蚁1/86_Color.png", "白蚁多/87_Color.png"}


def iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + bb - inter) if aa + bb > inter else 0.0


def match(gt: list[list[float]], preds: list[list[float]]) -> tuple[int, int, int]:
    used: set[int] = set()
    tp = 0
    for pred in sorted(preds, key=lambda item: item[4], reverse=True):
        candidates = [(iou(pred, box), index) for index, box in enumerate(gt) if index not in used]
        if candidates:
            overlap, index = max(candidates)
            if overlap >= 0.30:
                tp += 1
                used.add(index)
    return tp, len(preds) - tp, len(gt) - tp


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score reviewed Round05 boxes against sliced predictions.")
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--score-out", type=Path, default=OUT)
    parser.add_argument("--skip-qa", action="store_true")
    args = parser.parse_args()
    args.score_out.mkdir(parents=True, exist_ok=True)
    by_image: dict[str, dict] = {}
    notes: dict[str, str] = {}
    for path in ANNOTATIONS:
        data = json.loads(path.read_text(encoding="utf-8"))
        notes.update(data.get("notes", {}))
        for entry in data["annotations"]:
            key = entry["image"].replace("\\", "/")
            if key in by_image:
                raise ValueError(f"Duplicate annotation {key}")
            for box in entry["boxes"]:
                if not (0 <= box[0] < box[2] <= 1280 and 0 <= box[1] < box[3] <= 720):
                    raise ValueError(f"Invalid box in {key}: {box}")
            by_image[key] = entry

    for path in (IMAGES / "无白蚁空场景").glob("*.png"):
        key = f"无白蚁空场景/{path.name}"
        by_image.setdefault(key, {"image": key, "boxes": []})

    actual = {f"{path.parent.name}/{path.name}" for path in IMAGES.glob("*/*.png")}
    if set(by_image) != actual:
        raise ValueError(f"Annotation coverage mismatch; missing={actual-set(by_image)}, extra={set(by_image)-actual}")

    merged = {
        "image_size": [1280, 720],
        "coordinate_convention": "0-based xyxy, right/bottom exclusive",
        "annotations": [by_image[key] for key in sorted(by_image)],
        "excluded_from_scoring": sorted(EXCLUDED),
        "notes": notes,
    }
    (OUT / "field_annotations_round05.json").write_text(
        json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    rows: list[dict] = []
    totals: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"images": 0, "targets": 0, "tp": 0, "fp": 0, "fn": 0, "images_with_detection": 0}
    )
    with args.predictions.open(newline="", encoding="utf-8-sig") as handle:
        for record in csv.DictReader(handle):
            key = f"{record['folder']}/{record['filename']}"
            if key in EXCLUDED:
                continue
            gt = by_image[key]["boxes"]
            preds = json.loads(record["boxes_xyxy_conf"])
            tp, fp, fn = match(gt, preds)
            threshold, group = record["threshold"], record["group"]
            rows.append({
                "threshold": threshold, "group": group, "image": key,
                "targets": len(gt), "predictions": len(preds),
                "tp": tp, "fp": fp, "fn": fn,
            })
            sums = totals[(threshold, group)]
            sums["images"] += 1
            sums["targets"] += len(gt)
            sums["tp"] += tp
            sums["fp"] += fp
            sums["fn"] += fn
            sums["images_with_detection"] += bool(preds)

    write_csv(args.score_out / "per_image_metrics.csv", rows,
              ["threshold", "group", "image", "targets", "predictions", "tp", "fp", "fn"])
    summary = []
    for (threshold, group), s in sorted(totals.items()):
        summary.append({
            "threshold": threshold, "group": group, **s,
            "precision": round(s["tp"] / (s["tp"] + s["fp"]), 4) if s["tp"] + s["fp"] else "",
            "recall": round(s["tp"] / (s["tp"] + s["fn"]), 4) if s["tp"] + s["fn"] else "",
            "image_detection_rate": round(s["images_with_detection"] / s["images"], 4),
        })
    write_csv(args.score_out / "metrics_by_threshold.csv", summary,
              ["threshold", "group", "images", "targets", "tp", "fp", "fn",
               "images_with_detection", "precision", "recall", "image_detection_rate"])

    image_split = {
        relative: split
        for split, scenes in SPLITS.items()
        for scene in scenes
        for relative in field_images(scene).values()
    }
    image_split[f"无白蚁空场景/{STANDALONE_TEST_EMPTY}_Color.png"] = "test"
    if set(image_split) != set(by_image) - EXCLUDED:
        raise ValueError(f"Split coverage mismatch: {set(by_image)-EXCLUDED-set(image_split)}")
    split_sums: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"images": 0, "targets": 0, "tp": 0, "fp": 0, "fn": 0,
                 "empty_images": 0, "empty_false_alarm_images": 0}
    )
    for row in rows:
        sums = split_sums[(row["threshold"], image_split[row["image"]])]
        sums["images"] += 1
        for key in ("targets", "tp", "fp", "fn"):
            sums[key] += row[key]
        if row["group"] == "empty":
            sums["empty_images"] += 1
            sums["empty_false_alarm_images"] += row["predictions"] > 0
    split_summary = []
    for (threshold, split), sums in sorted(split_sums.items()):
        split_summary.append({
            "threshold": threshold, "split": split, **sums,
            "precision": round(sums["tp"] / (sums["tp"] + sums["fp"]), 4)
                         if sums["tp"] + sums["fp"] else "",
            "recall": round(sums["tp"] / sums["targets"], 4) if sums["targets"] else "",
            "empty_far": round(sums["empty_false_alarm_images"] / sums["empty_images"], 4)
                         if sums["empty_images"] else "",
        })
    write_csv(args.score_out / "metrics_by_split.csv", split_summary,
              ["threshold", "split", "images", "targets", "tp", "fp", "fn",
               "empty_images", "empty_false_alarm_images", "precision", "recall", "empty_far"])

    if not args.skip_qa:
        qa = OUT / "annotation_qa"
        qa.mkdir(exist_ok=True)
        for key, entry in by_image.items():
            if not entry["boxes"]:
                continue
            image = Image.open(IMAGES / key).convert("RGB")
            draw = ImageDraw.Draw(image)
            for index, box in enumerate(entry["boxes"], 1):
                draw.rectangle(box, outline=(0, 255, 0), width=3)
                draw.text((box[0], max(0, box[1] - 13)), str(index), fill=(0, 255, 0))
            image.save(qa / key.replace("/", "__").replace(".png", ".jpg"), quality=90)

    print(f"Annotated images: {len(by_image)}; scored: {len(by_image)-len(EXCLUDED)}")
    print(f"Annotated targets: {sum(len(x['boxes']) for x in by_image.values())}")
    for row in summary:
        print(row)
    for row in split_summary:
        print(row)


if __name__ == "__main__":
    main()
