"""Offline video evaluation for paired empty/single/multi Gemini335 clips.

This is deliberately separate from the live alarm service: it never publishes MQTT.
Video labels only support clip-level screening, not box-level precision/recall.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from termite_edge.confirmation import ConfirmGate
from termite_edge.detection import YoloDetector


def video_label(name: str) -> str:
    if name.startswith("空场景"):
        return "empty"
    if name.startswith("1白蚁"):
        return "single"
    if name.startswith("多白蚁"):
        return "multi"
    return "unknown"


def scene_number(name: str) -> str:
    match = re.search(r"(\d+)$", Path(name).stem)
    return match.group(1) if match else "?"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def annotate_thumbnail(image: Image.Image, detections, title: str, alarm: bool) -> Image.Image:
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    for detection in detections:
        x1, y1, x2, y2 = detection.xyxy
        draw.rectangle((x1, y1, x2, y2), outline="red", width=5)
        draw.text((x1, max(0, y1 - 20)), f"{detection.confidence:.2f}", fill="red")
    preview.thumbnail((640, 360))
    tile = Image.new("RGB", (640, 390), "#181818")
    tile.paste(preview, ((640 - preview.width) // 2, 30))
    ImageDraw.Draw(tile).text((8, 8), title + ("  ALARM" if alarm else ""),
                             fill="#ff6464" if alarm else "white", font=ImageFont.load_default())
    return tile


def save_contact_sheet(thumbnails: list[Image.Image], path: Path) -> None:
    if not thumbnails:
        return
    cols = 3
    rows = math.ceil(len(thumbnails) / cols)
    sheet = Image.new("RGB", (cols * 640, rows * 390), "#111111")
    for index, tile in enumerate(thumbnails):
        sheet.paste(tile, ((index % cols) * 640, (index // cols) * 390))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=86)


def evaluate(args) -> None:
    videos = sorted(args.input_dir.glob("*.avi"), key=lambda p: (scene_number(p.name), video_label(p.name)))
    if args.video:
        requested = set(args.video)
        videos = [video for video in videos if video.name in requested]
        missing = requested - {video.name for video in videos}
        if missing:
            raise ValueError(f"Requested videos not found: {sorted(missing)}")
    if not videos:
        raise ValueError(f"No AVI files in {args.input_dir}")
    args.output.mkdir(parents=True, exist_ok=True)
    model_paths = {}
    for entry in args.model:
        name, sep, path = entry.partition("=")
        if not sep or not name or not Path(path).is_file():
            raise ValueError(f"Expected --model name=existing.pt, got {entry!r}")
        model_paths[name] = Path(path)
    models = {name: YoloDetector(str(path), args.device, args.confidence,
                                 args.tile_size, args.tile_overlap, args.nms_iou)
              for name, path in model_paths.items()}
    frame_rows = []
    clip_rows = []
    inventory = []
    start = time.monotonic()
    for video_index, video in enumerate(videos, 1):
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open {video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or total_frames <= 0:
            raise RuntimeError(f"Invalid video metadata: {video}")
        duration = total_frames / fps
        sample_step = max(1, round(fps / args.sample_fps))
        indices = list(range(0, total_frames, sample_step))
        if args.max_samples_per_video:
            indices = indices[:args.max_samples_per_video]
        gates = {name: ConfirmGate(args.hits, args.window, args.tolerance_px,
                                   args.cooldown_seconds) for name in models}
        model_stats = {name: {"detected_frames": 0, "alarm_events": 0,
                              "first_detect_sec": None, "first_alarm_sec": None,
                              "max_confidence": 0.0, "inference_seconds": 0.0}
                       for name in models}
        thumbnail_indices = set(indices[round(j * (len(indices) - 1) / max(1, args.sheet_frames - 1))]
                                for j in range(min(args.sheet_frames, len(indices))))
        thumbnails = defaultdict(list)
        decoded = 0
        for frame_index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, bgr = capture.read()
            if not ok:
                continue
            decoded += 1
            image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            sample_sec = round(frame_index / fps, 3)
            for name, detector in models.items():
                infer_start = time.monotonic()
                detections = detector.detect(image)
                infer_seconds = time.monotonic() - infer_start
                confirmed = gates[name].update(detections, sample_sec)
                stats = model_stats[name]
                stats["inference_seconds"] += infer_seconds
                if detections:
                    stats["detected_frames"] += 1
                    if stats["first_detect_sec"] is None:
                        stats["first_detect_sec"] = sample_sec
                    stats["max_confidence"] = max(stats["max_confidence"],
                                                  max(d.confidence for d in detections))
                if confirmed:
                    stats["alarm_events"] += 1
                    if stats["first_alarm_sec"] is None:
                        stats["first_alarm_sec"] = sample_sec
                frame_rows.append({
                    "video": video.name, "scene": scene_number(video.name),
                    "label": video_label(video.name), "model": name,
                    "frame_index": frame_index, "sample_sec": sample_sec,
                    "detection_count": len(detections),
                    "max_confidence": round(max((d.confidence for d in detections), default=0), 5),
                    "alarm_trigger": bool(confirmed),
                    "inference_seconds": round(infer_seconds, 3),
                    "detections_json": json.dumps([d.as_dict() for d in detections], ensure_ascii=False),
                })
                if frame_index in thumbnail_indices:
                    thumbnails[name].append(annotate_thumbnail(
                        image, detections, f"{sample_sec:.1f}s  {name}  boxes={len(detections)}",
                        bool(confirmed)))
        capture.release()
        inventory.append({"video": video.name, "label": video_label(video.name),
                          "scene": scene_number(video.name), "file_bytes": video.stat().st_size,
                          "fps": round(fps, 3), "frames": total_frames,
                          "duration_seconds": round(duration, 3),
                          "width": width, "height": height,
                          "scheduled_samples": len(indices), "decoded_samples": decoded})
        for name, stats in model_stats.items():
            sheet_path = args.output / "contact_sheets" / name / f"{video.stem}.jpg"
            save_contact_sheet(thumbnails[name], sheet_path)
            clip_rows.append({"video": video.name, "scene": scene_number(video.name),
                              "label": video_label(video.name), "model": name,
                              "samples": decoded, "detected_frames": stats["detected_frames"],
                              "alarm_events": stats["alarm_events"],
                              "first_detect_sec": stats["first_detect_sec"],
                              "first_alarm_sec": stats["first_alarm_sec"],
                              "max_confidence": round(stats["max_confidence"], 5),
                              "inference_seconds": round(stats["inference_seconds"], 2),
                              "contact_sheet": str(sheet_path)})
        print(f"[{video_index}/{len(videos)}] {video.name}: {decoded} frames, " +
              "; ".join(f"{name} det={model_stats[name]['detected_frames']} "
                        f"alarm={model_stats[name]['alarm_events']}" for name in models), flush=True)

    def write_csv(path, rows):
        with path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.output / "frames.csv", frame_rows)
    write_csv(args.output / "clips.csv", clip_rows)
    metadata = {
        "input_dir": str(args.input_dir), "sample_fps_requested": args.sample_fps,
        "confidence": args.confidence, "tile_size": args.tile_size,
        "tile_overlap": args.tile_overlap, "nms_iou": args.nms_iou,
        "temporal": {"hits": args.hits, "window": args.window,
                     "tolerance_px": args.tolerance_px,
                     "cooldown_seconds": args.cooldown_seconds},
        "models": {name: {"path": str(path), "sha256": sha256(path)}
                   for name, path in model_paths.items()},
        "inventory": inventory,
        "elapsed_seconds": round(time.monotonic() - start, 2),
        "note": "Clip labels do not establish per-frame or per-box ground truth. "
                "Results are sampled offline, not Jetson live performance.",
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False,
                                                           indent=2), encoding="utf-8")
    lines = ["# Gemini335 白蚁视频流离线检测（自动汇总）", "",
             f"输入：`{args.input_dir}`；共 {len(videos)} 段 AVI。每段按约 {args.sample_fps:g} fps 抽帧，"
             f"置信度阈值 {args.confidence}，切片 {args.tile_size} / 重叠 {args.tile_overlap}，"
             f"时序确认 {args.hits}/{args.window}、中心距 {args.tolerance_px}px。", "",
             "| 场景 | 视频 | 模型 | 抽帧 | 检出帧 | 模拟告警次数 | 首次检出 s | 首次告警 s | 最大置信度 |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in clip_rows:
        lines.append(f"| {row['scene']} | {row['video']} | {row['model']} | {row['samples']} | "
                     f"{row['detected_frames']} | {row['alarm_events']} | "
                     f"{row['first_detect_sec'] if row['first_detect_sec'] is not None else '—'} | "
                     f"{row['first_alarm_sec'] if row['first_alarm_sec'] is not None else '—'} | "
                     f"{row['max_confidence']:.3f} |")
    lines += ["", "## 按视频类型汇总", "",
              "| 模型 | 空场景有检出/4 | 空场景触发告警/4 | 单只检出/4 | 单只告警/4 | 多只检出/4 | 多只告警/4 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in models:
        selected = [r for r in clip_rows if r["model"] == name]
        def count(label, key):
            return sum(r[key] > 0 for r in selected if r["label"] == label)
        lines.append(f"| {name} | {count('empty','detected_frames')} | {count('empty','alarm_events')} | "
                     f"{count('single','detected_frames')} | {count('single','alarm_events')} | "
                     f"{count('multi','detected_frames')} | {count('multi','alarm_events')} |")
    lines += ["", "## 解释边界", "",
              "- 文件名只说明整段视频的拍摄类别；没有逐帧目标框真值，不能据此计算 precision、recall、mAP 或严格的误报率。",
              "- ‘模拟告警’是离线抽样帧依次送入 K/N 门后的结果，**未发送 MQTT**；不代表 Jetson 上按 30 fps 实时运行的实际时序和性能。",
              "- 同一编号的空场景、单只、多只视频可能共享背景；它们不是独立场景数。",
              "- 可在 `contact_sheets/` 查看每段采样帧标注；逐帧框和耗时在 `frames.csv`，视频级统计在 `clips.csv`。",
              ""]
    (args.output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.output / 'RESULTS.md'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True,
                        help="Repeat name=weights.pt to compare checkpoints")
    parser.add_argument("--video", action="append", help="Evaluate only this exact AVI filename; repeatable")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument("--max-samples-per-video", type=int, default=0)
    parser.add_argument("--sheet-frames", type=int, default=6)
    parser.add_argument("--confidence", type=float, default=.65)
    parser.add_argument("--tile-size", type=int, default=640)
    parser.add_argument("--tile-overlap", type=float, default=.25)
    parser.add_argument("--nms-iou", type=float, default=.5)
    parser.add_argument("--hits", type=int, default=3)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--tolerance-px", type=float, default=60)
    parser.add_argument("--cooldown-seconds", type=float, default=60)
    args = parser.parse_args()
    if args.sample_fps <= 0 or args.sheet_frames <= 0 or args.max_samples_per_video < 0:
        parser.error("sample-fps and sheet-frames must be positive; max-samples must be nonnegative")
    evaluate(args)


if __name__ == "__main__":
    main()
