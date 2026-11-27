"""Audit whether low IoU results stem from smaller but correctly located boxes."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from finalize_grass_annotations import iou


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    truth = {row["id"]: row for row in json.loads(args.review.read_text(encoding="utf-8"))["frames"]}
    with args.predictions.open(newline="", encoding="utf-8-sig") as file:
        predictions = list(csv.DictReader(file))
    rows = []
    for item in predictions:
        manual = truth[item["id"]]["boxes_xyxy"]
        detections = json.loads(item["detections_json"])
        for threshold in (.2, .65):
            boxes = [det["xyxy"] for det in detections if det["confidence"] >= threshold]
            for number, box in enumerate(manual, 1):
                scores = [iou(box, other) for other in boxes]
                centers_inside = sum(box[0] <= (other[0] + other[2]) / 2 <= box[2]
                                     and box[1] <= (other[1] + other[3]) / 2 <= box[3]
                                     for other in boxes)
                rows.append({"model": item["model"], "confidence": threshold,
                             "id": item["id"], "source_video": item["video"],
                             "time_sec": item["time_sec"], "truth_box_index": number,
                             "max_iou": round(max(scores, default=0), 4),
                             "prediction_center_inside_truth": bool(centers_inside),
                             "predicted_box_count": len(boxes)})
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "bbox_overlap_audit.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    lines = ["# 人工框与模型框位置核对", "",
             "每个人工框取同一帧全部预测框的最大 IoU；另计算预测框中心是否进入人工框。"
             "这可区分‘完全预测错位置’与‘框很小但落在目标里’。", "",
             "| 模型 | 阈值 | 人工框数 | max IoU>0 | max IoU≥0.25 | max IoU≥0.5 | 至少一个预测中心落在人工框内 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for model in sorted({row["model"] for row in rows}):
        for threshold in (.2, .65):
            selected = [row for row in rows if row["model"] == model and row["confidence"] == threshold]
            lines.append(f"| {model} | {threshold:.2f} | {len(selected)} | "
                         f"{sum(row['max_iou'] > 0 for row in selected)} | "
                         f"{sum(row['max_iou'] >= .25 for row in selected)} | "
                         f"{sum(row['max_iou'] >= .5 for row in selected)} | "
                         f"{sum(row['prediction_center_inside_truth'] for row in selected)} |")
    matches = [row for row in rows if row["max_iou"] >= .5]
    lines += ["", "IoU≥0.5 的逐帧命中：", ""]
    lines.extend(f"- {row['model']} @ {row['confidence']:.2f}: {row['id']}，IoU {row['max_iou']:.3f}"
                 for row in matches)
    if not matches:
        lines.append("- 无")
    (args.output / "OVERLAP_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
