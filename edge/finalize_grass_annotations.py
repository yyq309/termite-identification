"""Validate reviewed scene-3 JSON; export YOLO labels and visual QA artifacts.

No train/validation split is made here: adjacent frames of one scene must not be
split across training and evaluation. Source videos and reviewed JSON stay intact.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw


STATUS = {"visible", "empty", "uncertain"}


def validate(pack: Path, review_path: Path) -> tuple[list[dict], dict[str, dict]]:
    manifest = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    reviewed = json.loads(review_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or reviewed.get("schema_version") != 1:
        raise ValueError("Unsupported schema version")
    source = manifest["frames"]
    rows = reviewed["frames"]
    if len(source) != 66 or len(rows) != 66:
        raise ValueError("Expected exactly 66 manifest and review entries")
    source_ids = {item["id"] for item in source}
    review_by_id = {item["id"]: item for item in rows}
    if len(source_ids) != 66 or len(review_by_id) != 66 or set(review_by_id) != source_ids:
        raise ValueError("Review IDs are missing, duplicate or not from this pack")
    for entry in source:
        row = review_by_id[entry["id"]]
        for field in ("image", "source_video", "frame_index", "time_sec", "width", "height"):
            if row.get(field) != entry[field]:
                raise ValueError(f"Review metadata mismatch: {entry['id']} / {field}")
        image = pack / entry["image"]
        if not image.is_file():
            raise FileNotFoundError(image)
        if row.get("status") not in STATUS:
            raise ValueError(f"Invalid or incomplete status: {entry['id']}")
        boxes = row.get("boxes_xyxy")
        if not isinstance(boxes, list):
            raise ValueError(f"Missing box list: {entry['id']}")
        if row["status"] == "visible" and not boxes:
            raise ValueError(f"Visible frame has no box: {entry['id']}")
        if row["status"] in ("empty", "uncertain") and boxes:
            raise ValueError(f"Non-visible frame has boxes: {entry['id']}")
        for box in boxes:
            if not isinstance(box, list) or len(box) != 4 or not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    for v in box):
                raise ValueError(f"Invalid box values: {entry['id']}")
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= entry["width"] and 0 <= y1 < y2 <= entry["height"]):
                raise ValueError(f"Out-of-bounds or zero-area box: {entry['id']}")
    return source, review_by_id


def yolo_line(box: list[float], width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    return f"0 {(x1 + x2) / (2 * width):.6f} {(y1 + y2) / (2 * height):.6f} " \
           f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"


def iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap) if area_a + area_b - overlap else 0.0


def make_qa_sheets(source: list[dict], review_by_id: dict[str, dict], pack: Path,
                   output: Path) -> None:
    qa = output / "qa_sheets"
    qa.mkdir(parents=True, exist_ok=True)
    for group in ("single", "multi", "empty"):
        selected = [item for item in source if item["label_intent"] == group]
        for page, offset in enumerate(range(0, len(selected), 6), 1):
            sheet = Image.new("RGB", (1920, 790), "#151515")
            for local, entry in enumerate(selected[offset:offset + 6]):
                row = review_by_id[entry["id"]]
                with Image.open(pack / entry["image"]) as original:
                    visual = original.copy()
                draw = ImageDraw.Draw(visual)
                for box in row["boxes_xyxy"]:
                    draw.rectangle(box, outline="#00ffff", width=5)
                for proposal in entry["proposals"]:
                    draw.rectangle(proposal["xyxy"], outline="#ffff00", width=3)
                visual.thumbnail((640, 360))
                x, y = (local % 3) * 640, (local // 3) * 395
                sheet.paste(visual, (x + (640 - visual.width) // 2, y + 30))
                ImageDraw.Draw(sheet).text(
                    (x + 8, y + 8),
                    f"{group} {entry['time_sec']:.1f}s {row['status']} boxes={len(row['boxes_xyxy'])} proposals={len(entry['proposals'])}",
                    fill="white")
            sheet.save(qa / f"{group}_{page:02d}.jpg", quality=88)


def make_box_crops(source: list[dict], review_by_id: dict[str, dict], pack: Path,
                   output: Path) -> None:
    tiles = []
    for entry in source:
        row = review_by_id[entry["id"]]
        if not row["boxes_xyxy"]:
            continue
        with Image.open(pack / entry["image"]) as original:
            image = original.copy()
        for number, box in enumerate(row["boxes_xyxy"], 1):
            x1, y1, x2, y2 = box
            width, height = x2 - x1, y2 - y1
            margin = max(25, 0.7 * max(width, height))
            crop_origin = (max(0, int(x1 - margin)), max(0, int(y1 - margin)))
            crop = image.crop((crop_origin[0], crop_origin[1],
                               min(image.width, int(x2 + margin)),
                               min(image.height, int(y2 + margin))))
            draw = ImageDraw.Draw(crop)
            draw.rectangle((x1 - crop_origin[0], y1 - crop_origin[1],
                            x2 - crop_origin[0], y2 - crop_origin[1]),
                           outline="#00ffff", width=4)
            crop.thumbnail((440, 285))
            tile = Image.new("RGB", (480, 330), "#151515")
            tile.paste(crop, ((480 - crop.width) // 2, 35 + (285 - crop.height) // 2))
            ImageDraw.Draw(tile).text((8, 8),
                                     f"{entry['label_intent']} {entry['time_sec']:.1f}s box{number} {int(width)}x{int(height)}",
                                     fill="white")
            tiles.append(tile)
    qa = output / "qa_box_crops"
    qa.mkdir(parents=True, exist_ok=True)
    for page, offset in enumerate(range(0, len(tiles), 8), 1):
        sheet = Image.new("RGB", (1920, 660), "#0f0f0f")
        for local, tile in enumerate(tiles[offset:offset + 8]):
            sheet.paste(tile, ((local % 4) * 480, (local // 4) * 330))
        sheet.save(qa / f"boxes_{page:02d}.jpg", quality=92)


def finalize(pack: Path, review_path: Path, output: Path) -> None:
    source, reviewed = validate(pack, review_path)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty; refusing overwrite: {output}")
    (output / "images").mkdir(parents=True, exist_ok=True)
    (output / "labels").mkdir(exist_ok=True)
    counts = Counter()
    frame_rows = []
    for entry in source:
        row = reviewed[entry["id"]]
        counts[row["status"]] += 1
        counts["human_boxes"] += len(row["boxes_xyxy"])
        counts["model_proposals"] += len(entry["proposals"])
        proposals = [proposal["xyxy"] for proposal in entry["proposals"]]
        manual = row["boxes_xyxy"]
        if row["status"] == "visible":
            counts["visible_with_model_detection"] += bool(proposals)
            counts["visible_without_model_detection"] += not bool(proposals)
        elif row["status"] == "empty":
            counts["empty_with_model_detection"] += bool(proposals)
            counts["empty_without_model_detection"] += not bool(proposals)
        pair_scores = sorted(((iou(a, b), ai, bi) for ai, a in enumerate(manual)
                              for bi, b in enumerate(proposals)), reverse=True)
        used_manual, used_proposals = set(), set()
        for score, ai, bi in pair_scores:
            if score < 0.5:
                break
            if ai not in used_manual and bi not in used_proposals:
                used_manual.add(ai); used_proposals.add(bi)
        counts["iou50_matched"] += len(used_manual)
        frame_rows.append({"id": entry["id"], "video": entry["source_video"],
                           "time_sec": entry["time_sec"], "status": row["status"],
                           "human_boxes": len(manual), "model_boxes": len(proposals),
                           "iou50_matches": len(used_manual), "notes": row.get("notes", "")})
        if row["status"] != "uncertain":
            source_image = pack / entry["image"]
            target_image = output / "images" / Path(entry["image"]).name
            shutil.copy2(source_image, target_image)
            label_path = output / "labels" / f"{target_image.stem}.txt"
            label_path.write_text("\n".join(yolo_line(box, entry["width"], entry["height"])
                                              for box in manual) + ("\n" if manual else ""),
                                  encoding="utf-8")
    shutil.copy2(review_path, output / "reviewed_annotations.json")
    with (output / "frame_audit.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(frame_rows[0]))
        writer.writeheader(); writer.writerows(frame_rows)
    make_qa_sheets(source, reviewed, pack, output)
    make_box_crops(source, reviewed, pack, output)
    summary = {"source_review": str(review_path), "source_pack": str(pack),
               "scene": "3", "counts": dict(counts),
               "caution": "Human boxes are structurally valid, but visual QA is still required. "
                          "Do not split same-scene adjacent frames across training and validation."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "README.md").write_text(
        "# 草地第 3 组人工标注导出\n\n"
        "`images/` 与 `labels/` 为单类 YOLO 格式（类别 0 = 白蚁模型）；确定无白蚁的帧有空标签文件。"
        "不确定帧不导出。`reviewed_annotations.json` 是人工审核原始结果副本，`frame_audit.csv` 和 `summary.json` 用于核对。"
        "青框为人工标注、黄框为旧模型建议的 QA 拼图在 `qa_sheets/`；局部放大检查在 `qa_box_crops/`。\n\n"
        "**尚未按独立场景切分训练/验证集，不应直接将这 66 帧作为单独的模型性能验证集。**"
        "若要用于训练，应将场景 3 整组只放训练一侧，并另留未见过的场景组评估。\n",
        encoding="utf-8")
    print(json.dumps(summary["counts"], ensure_ascii=False, indent=2))
    print(f"Wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    finalize(args.pack, args.review, args.output)


if __name__ == "__main__":
    main()
