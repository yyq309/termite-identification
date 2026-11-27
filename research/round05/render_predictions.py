from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    parser = argparse.ArgumentParser(description="Render sliced detections at the chosen threshold.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    total = 0
    with args.predictions.open(newline="", encoding="utf-8-sig") as handle:
        for record in csv.DictReader(handle):
            if record["threshold"] != "0.35":
                continue
            image = Image.open(args.raw / record["folder"] / record["filename"]).convert("RGB")
            draw = ImageDraw.Draw(image)
            boxes = [p for p in json.loads(record["boxes_xyxy_conf"]) if p[4] >= args.threshold]
            for x1, y1, x2, y2, score in boxes:
                draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=3)
                draw.text((x1, max(0, y1 - 13)), f"termite {score:.2f}", fill=(255, 0, 0))
            dest = args.out / record["group"]
            dest.mkdir(exist_ok=True)
            image.save(dest / f"{Path(record['filename']).stem}.jpg", quality=90)
            total += 1
    print(f"Rendered {total} images at confidence {args.threshold:.2f} to {args.out}")


if __name__ == "__main__":
    main()
