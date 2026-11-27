from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from build_round05_dataset import SPLITS, STANDALONE_TEST_EMPTY, field_images
from evaluate_round05 import ANNOTATIONS, EXCLUDED, IMAGES, match, write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Rescore sliced detections across operating thresholds.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    labels = {}
    for source in ANNOTATIONS:
        for entry in json.loads(source.read_text(encoding="utf-8"))["annotations"]:
            labels[entry["image"]] = entry["boxes"]
    for image in (IMAGES / "无白蚁空场景").glob("*.png"):
        labels.setdefault(f"无白蚁空场景/{image.name}", [])

    split_for = {
        relative: split
        for split, scenes in SPLITS.items()
        for scene in scenes
        for relative in field_images(scene).values()
    }
    split_for[f"无白蚁空场景/{STANDALONE_TEST_EMPTY}_Color.png"] = "test"
    if set(split_for) != set(labels) - EXCLUDED:
        raise ValueError("Split coverage does not match scored labels")

    records = {}
    with args.predictions.open(newline="", encoding="utf-8-sig") as handle:
        for record in csv.DictReader(handle):
            if record["threshold"] != "0.35":
                continue
            key = f"{record['folder']}/{record['filename']}"
            if key not in EXCLUDED:
                records[key] = json.loads(record["boxes_xyxy_conf"])
    if set(records) != set(split_for):
        raise ValueError("Predictions do not cover all scored images")

    thresholds = [round(value / 100, 2) for value in range(35, 81, 5)]
    rows = []
    for threshold in thresholds:
        sums = defaultdict(lambda: {"images": 0, "targets": 0, "tp": 0, "fp": 0, "fn": 0,
                                   "empty_images": 0, "empty_false_alarm_images": 0})
        for key, all_preds in records.items():
            preds = [p for p in all_preds if p[4] >= threshold]
            gt = labels[key]
            tp, fp, fn = match(gt, preds)
            for split in (split_for[key], "all"):
                s = sums[split]
                s["images"] += 1
                s["targets"] += len(gt)
                s["tp"] += tp
                s["fp"] += fp
                s["fn"] += fn
                if key.startswith("无白蚁空场景/"):
                    s["empty_images"] += 1
                    s["empty_false_alarm_images"] += bool(preds)
        for split, s in sorted(sums.items()):
            rows.append({
                "threshold": f"{threshold:.2f}", "split": split, **s,
                "precision": round(s["tp"] / (s["tp"] + s["fp"]), 4)
                             if s["tp"] + s["fp"] else "",
                "recall": round(s["tp"] / s["targets"], 4) if s["targets"] else "",
                "empty_far": round(s["empty_false_alarm_images"] / s["empty_images"], 4)
                             if s["empty_images"] else "",
            })
    write_csv(args.out, rows, ["threshold", "split", "images", "targets", "tp", "fp", "fn",
                               "empty_images", "empty_false_alarm_images", "precision", "recall", "empty_far"])
    for row in rows:
        if row["split"] in ("val", "test"):
            print(row)


if __name__ == "__main__":
    main()
