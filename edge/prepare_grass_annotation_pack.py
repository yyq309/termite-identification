"""Export clean scene-3 video frames and untrusted model suggestions for human review."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
from PIL import Image, ImageDraw


SCENE = "3"
LABELS = {"empty": "empty", "single": "single", "multi": "multi"}


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = [row for row in csv.DictReader(file)
                if row["scene"] == SCENE and row["model"] == "round05"]
    if len(rows) != 66:
        raise ValueError(f"Expected 66 Round05 scene-3 sampled frames, found {len(rows)}")
    return sorted(rows, key=lambda r: (r["label"], int(r["frame_index"])))


def extract_clean_frame(capture, frame_index: int) -> Image.Image:
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, bgr = capture.read()
    if not ok:
        raise RuntimeError(f"Could not decode frame {frame_index}")
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def make_sheets(entries: list[dict], output: Path) -> None:
    for label in ("empty", "single", "multi"):
        selected = [e for e in entries if e["label_intent"] == label]
        for page, offset in enumerate(range(0, len(selected), 6), 1):
            sheet = Image.new("RGB", (1920, 790), "#171717")
            for index, entry in enumerate(selected[offset:offset + 6]):
                with Image.open(output / entry["image"]) as source:
                    tile = source.copy()
                tile.thumbnail((640, 360))
                x = (index % 3) * 640
                y = (index // 3) * 395
                sheet.paste(tile, (x + (640 - tile.width) // 2, y + 30))
                ImageDraw.Draw(sheet).text(
                    (x + 10, y + 8),
                    f"{label}  frame={entry['frame_index']}  t={entry['time_sec']:.1f}s  suggestions={len(entry['proposals'])}",
                    fill="white")
            target = output / "overview" / f"{label}_{page:02d}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(target, quality=88)


def prepare(input_dir: Path, frames_csv: Path, output: Path) -> None:
    rows = read_rows(frames_csv)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output folder is not empty; refusing to overwrite: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir(exist_ok=True)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["video"]].append(row)
    entries = []
    for video_name, video_rows in sorted(grouped.items()):
        video_path = input_dir / video_name
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open {video_path}")
        try:
            for row in video_rows:
                frame_index = int(row["frame_index"])
                time_sec = float(row["sample_sec"])
                label = row["label"]
                clean = extract_clean_frame(capture, frame_index)
                image_name = f"scene3_{LABELS[label]}_f{frame_index:06d}_t{round(time_sec * 1000):06d}ms.jpg"
                relative_image = f"images/{image_name}"
                clean.save(output / relative_image, quality=96, subsampling=0)
                proposals = []
                for detection in json.loads(row["detections_json"]):
                    box = detection["bbox"]
                    x, y = float(box["x"]), float(box["y"])
                    proposals.append({
                        "xyxy": [x, y, x + float(box["w"]), y + float(box["h"])],
                        "confidence": float(detection["confidence"]),
                    })
                entries.append({
                    "id": Path(image_name).stem,
                    "image": relative_image,
                    "source_video": video_name,
                    "label_intent": label,
                    "frame_index": frame_index,
                    "time_sec": time_sec,
                    "width": clean.width,
                    "height": clean.height,
                    "proposals": proposals,
                })
        finally:
            capture.release()
    if len(entries) != 66 or sum(len(e["proposals"]) for e in entries) != 8:
        raise AssertionError("Unexpected exported frame or model-suggestion count")
    manifest = {"schema_version": 1, "scene": "3", "frames": entries,
                "warning": "Model suggestions are not ground truth. No frame has been manually reviewed."}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "manifest.js").write_text("window.GRASS_MANIFEST = " +
                                        json.dumps(manifest, ensure_ascii=False) + ";\n", encoding="utf-8")
    template = Path(__file__).with_name("grass_annotation_viewer.html")
    shutil.copyfile(template, output / "index.html")
    make_sheets(entries, output)
    with (output / "review_template.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "source_video", "time_sec", "image",
                                                   "model_suggestion_count", "manual_status",
                                                   "manual_boxes_xyxy_json", "notes"])
        writer.writeheader()
        for entry in entries:
            writer.writerow({"id": entry["id"], "source_video": entry["source_video"],
                             "time_sec": entry["time_sec"], "image": entry["image"],
                             "model_suggestion_count": len(entry["proposals"]),
                             "manual_status": "TODO", "manual_boxes_xyxy_json": "", "notes": ""})
    guide = """# 草地第 3 组待审核标注包

本包从 3 段原始视频按 2 fps 导出 66 张**无红框的原始帧**：空场景 21 张、单只白蚁 31 张、多只白蚁 14 张。全部为 1920×1080。模型只在 8 张帧上提出 8 个候选框；这些是提示，**不是人工真值**。尤其“多白蚁3”的 14 张帧模型零检出，不代表白蚁不在画面中。

## 最省事的审核方式

双击 `index.html`，浏览器可离线逐张查看。每张选择“白蚁可见”“确定无白蚁”或“无法判断”。白蚁可见时用鼠标框住每只白蚁的**可见部分**；黄色虚线是模型建议框，只有点击“复制建议框”并人工确认后才算你的框。可用“撤销最后一框”；审核会暂存在这个浏览器的本地存储。完成后点击“导出审核 JSON”，将下载的 JSON 交回用于生成正式 YOLO 标签。

先看 `multi` 和 `single`，确认白蚁实际出现的时间段；再看 `empty` 中有建议框的帧，判断是否把叶片、土粒等错认成白蚁。浏览器换电脑或清缓存可能丢失暂存，务必定期导出 JSON。

## 标注口径

- 文件名中的 `single/multi` 是**整段视频的拍摄意图**，不意味着每个抽样帧都有白蚁。目标不在画面时应选“确定无白蚁”。
- 遮挡时只框可见身体，不补画想象中的隐藏部分；严重模糊或无法确认则选“无法判断”，不要强迫标负样本。
- 空场景的模型建议框通常是误检线索，不要直接复制为真值。
- 这 66 帧主要用于**定位漏检原因**，不能把同一场景相邻帧分到训练和验证两边，也不能未经复核直接训练。

`review_template.csv` 是无需浏览器时的备用清单。`manifest.json` 和 `manifest.js` 供程序读取；`overview/` 是干净帧概览，不用于画精确框。原始 AVI 未修改。
"""
    (output / "README.md").write_text(guide, encoding="utf-8")
    print(f"Created {output}: {len(entries)} clean frames, 8 unverified suggestions")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--frames-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.input_dir, args.frames_csv, args.output)


if __name__ == "__main__":
    main()
