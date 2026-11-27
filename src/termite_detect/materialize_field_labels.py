from __future__ import annotations

"""Validate reviewed pixel boxes and materialize YOLO labels plus QA overlays."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--qa", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.annotations.read_text(encoding="utf-8"))
    entries = payload["annotations"]
    seen: set[str] = set()
    total_boxes = 0
    for entry in entries:
        rel = Path(entry["image"])
        key = rel.as_posix().lower()
        if key in seen:
            raise ValueError(f"Duplicate annotation entry: {rel}")
        seen.add(key)

        image_path = args.images / rel
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        lines: list[str] = []
        overlay = image.copy()
        draw = ImageDraw.Draw(overlay)
        for index, raw_box in enumerate(entry["boxes"], 1):
            if len(raw_box) != 4:
                raise ValueError(f"Expected xyxy box in {rel}: {raw_box}")
            x1, y1, x2, y2 = (float(value) for value in raw_box)
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"Out-of-bounds box in {rel}: {raw_box}, image={image.size}")
            cx = ((x1 + x2) / 2) / width
            cy = ((y1 + y2) / 2) / height
            box_width = (x2 - x1) / width
            box_height = (y2 - y1) / height
            lines.append(f"0 {cx:.8f} {cy:.8f} {box_width:.8f} {box_height:.8f}")
            draw.rectangle((x1, y1, x2, y2), outline=(0, 255, 0), width=max(2, width // 400))
            draw.text((x1, max(0, y1 - 14)), f"GT {index}", fill=(0, 255, 0))
            total_boxes += 1

        label_path = args.labels / rel.with_suffix(".txt")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        qa_path = args.qa / rel.with_suffix(".jpg")
        qa_path.parent.mkdir(parents=True, exist_ok=True)
        overlay.save(qa_path, quality=92)

    print(f"Wrote {len(entries)} label files with {total_boxes} boxes to {args.labels}")
    print(f"QA overlays: {args.qa}")


if __name__ == "__main__":
    main()
