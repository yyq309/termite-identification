from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_images(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in IMG_EXTS else []
    return [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXTS]


def category_for(root: Path, image_path: Path) -> str:
    try:
        rel = image_path.parent.relative_to(root)
    except ValueError:
        return image_path.parent.name or "unknown"
    return rel.parts[0] if rel.parts else "root"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: Iterable[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def safe_stem(path: Path, root: Path | None = None) -> str:
    if root is not None:
        try:
            rel = path.relative_to(root)
            return "__".join(rel.with_suffix("").parts)
        except ValueError:
            pass
    return path.stem


def yolo_label_path(image_path: Path, image_root: Path, label_root: Path) -> Path:
    rel = image_path.relative_to(image_root).with_suffix(".txt")
    return label_root / rel
