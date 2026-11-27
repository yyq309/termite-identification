"""Diagnostic evaluation of models on human-reviewed scene-3 frames.

Frames are highly correlated and from one scene group. These numbers are for
error analysis, NOT an independent acceptance benchmark.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from finalize_grass_annotations import iou, validate
from termite_edge.detection import YoloDetector


def match_boxes(predictions: list[list[float]], truths: list[list[float]], threshold: float = .5) -> int:
    candidates = sorted(((iou(pred, truth), pi, ti)
                         for pi, pred in enumerate(predictions)
                         for ti, truth in enumerate(truths)), reverse=True)
    used_pred, used_truth = set(), set()
    for score, pi, ti in candidates:
        if score < threshold:
            break
        if pi not in used_pred and ti not in used_truth:
            used_pred.add(pi); used_truth.add(ti)
    return len(used_truth)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate(args) -> None:
    source, reviewed = validate(args.pack, args.review)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    models = {}
    model_paths = {}
    for entry in args.model:
        name, sep, path = entry.partition("=")
        if not sep or not name or not Path(path).is_file():
            raise ValueError(f"Expected --model name=existing.pt: {entry}")
        model_paths[name] = Path(path)
        models[name] = YoloDetector(path, args.device, args.min_confidence,
                                    args.tile_size, args.tile_overlap, args.nms_iou)
    thresholds = sorted(set(args.threshold))
    if not thresholds or min(thresholds) < args.min_confidence:
        raise ValueError("Thresholds must be >= min-confidence")
    frame_rows = []
    totals = {(name, threshold): Counter() for name in models for threshold in thresholds}
    for index, entry in enumerate(source, 1):
        truth = reviewed[entry["id"]]["boxes_xyxy"]
        with Image.open(args.pack / entry["image"]) as source_image:
            image = source_image.convert("RGB")
        for name, model in models.items():
            detections = model.detect(image)
            frame_rows.append({"id": entry["id"], "video": entry["source_video"],
                               "time_sec": entry["time_sec"], "status": reviewed[entry["id"]]["status"],
                               "truth_boxes": len(truth), "model": name,
                               "detections_json": json.dumps([{"xyxy": list(d.xyxy),
                                                                 "confidence": d.confidence} for d in detections])})
            for threshold in thresholds:
                selected = [list(d.xyxy) for d in detections if d.confidence >= threshold]
                matched = match_boxes(selected, truth)
                counter = totals[(name, threshold)]
                counter["frames"] += 1
                counter["truth_boxes"] += len(truth)
                counter["predicted_boxes"] += len(selected)
                counter["tp_boxes"] += matched
                counter["fp_boxes"] += len(selected) - matched
                counter["fn_boxes"] += len(truth) - matched
                if truth:
                    counter["visible_frames"] += 1
                    counter["visible_frames_with_correct_box"] += matched > 0
                    counter["visible_frames_with_any_box"] += bool(selected)
                else:
                    counter["empty_frames"] += 1
                    counter["empty_frames_with_any_box"] += bool(selected)
        if index % 10 == 0 or index == len(source):
            print(f"{index}/{len(source)} reviewed frames", flush=True)
    with (args.output / "frame_predictions.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(frame_rows[0]))
        writer.writeheader(); writer.writerows(frame_rows)
    rows = []
    for (name, threshold), counts in sorted(totals.items()):
        tp, fp, fn = counts["tp_boxes"], counts["fp_boxes"], counts["fn_boxes"]
        rows.append({"model": name, "confidence": threshold,
                     **{key: counts[key] for key in (
                         "frames", "visible_frames", "empty_frames", "truth_boxes",
                         "predicted_boxes", "tp_boxes", "fp_boxes", "fn_boxes",
                         "visible_frames_with_correct_box", "visible_frames_with_any_box",
                         "empty_frames_with_any_box")},
                     "box_precision_iou50": round(tp / (tp + fp), 4) if tp + fp else None,
                     "box_recall_iou50": round(tp / (tp + fn), 4) if tp + fn else None})
    with (args.output / "threshold_diagnostics.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    metadata = {"pack": str(args.pack), "review": str(args.review),
                "models": {name: {"path": str(path), "sha256": sha256(path)}
                           for name, path in model_paths.items()},
                "tile_size": args.tile_size, "tile_overlap": args.tile_overlap,
                "nms_iou": args.nms_iou, "min_confidence": args.min_confidence,
                "thresholds": thresholds,
                "warning": "One scene group; adjacent video frames are correlated. "
                           "Do not present these as independent generalization metrics."}
    (args.output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 草地第 3 组人工标注后模型诊断", "",
             "66 张 2 fps 抽样帧：31 帧可见白蚁、35 帧确认无白蚁，共 46 个人工框。"
             "同场景相邻帧高度相关，以下仅用于排查问题，不是独立验收指标。", "",
             "| 模型 | 置信度 | 正确框 TP | 错误框 FP | 漏框 FN | 有正确框的正帧/31 | 有误框的空帧/35 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(f"| {row['model']} | {row['confidence']:.2f} | {row['tp_boxes']} | "
                     f"{row['fp_boxes']} | {row['fn_boxes']} | "
                     f"{row['visible_frames_with_correct_box']}/31 | {row['empty_frames_with_any_box']}/35 |")
    lines += ["", "匹配口径：预测框与人工框 IoU ≥ 0.5，逐帧一对一匹配。"
              "黄色旧建议框不自动成为真值；本报告从模型权重重新推理。",
              "详细逐帧预测见 `frame_predictions.csv`，阈值统计见 `threshold_diagnostics.csv`。", ""]
    (args.output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--min-confidence", type=float, default=.2)
    parser.add_argument("--threshold", action="append", type=float, default=None)
    parser.add_argument("--tile-size", type=int, default=640)
    parser.add_argument("--tile-overlap", type=float, default=.25)
    parser.add_argument("--nms-iou", type=float, default=.5)
    args = parser.parse_args()
    if args.threshold is None:
        args.threshold = [.2, .35, .5, .65]
    evaluate(args)


if __name__ == "__main__":
    main()
