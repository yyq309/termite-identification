from __future__ import annotations

"""Create a YOLO detection dataset with empty-label hard-negative images."""

import argparse
import random
import shutil
from pathlib import Path

from common import IMG_EXTS, read_rows, safe_stem, yolo_label_path


def _parse_data_yaml(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        data[key.strip()] = value.strip().strip("'\"")
    base = Path(data.get("path", path.parent))
    if not base.is_absolute():
        base = (path.parent / base).resolve()
    data["path"] = str(base)
    return data


def _image_paths(root: Path) -> list[Path]:
    return [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXTS]


def _copy_positive_split(base_root: Path, split: str, out_root: Path) -> int:
    img_root = base_root / "images" / split
    label_root = base_root / "labels" / split
    out_img_root = out_root / "images" / split
    out_label_root = out_root / "labels" / split
    count = 0
    for img in _image_paths(img_root):
        rel = img.relative_to(img_root)
        label = yolo_label_path(img, img_root, label_root)
        out_img = out_img_root / rel
        out_label = out_label_root / rel.with_suffix(".txt")
        out_img.parent.mkdir(parents=True, exist_ok=True)
        out_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, out_img)
        if label.exists():
            shutil.copy2(label, out_label)
        else:
            out_label.write_text("", encoding="utf-8")
        count += 1
    return count


def _candidate_images(csv_path: Path | None, neg_dirs: list[Path], only_fired: bool) -> list[Path]:
    paths: list[Path] = []
    if csv_path:
        for row in read_rows(csv_path):
            if only_fired and int(float(row.get("detector_box_count", "0") or 0)) <= 0:
                continue
            if row.get("human_label", "") not in {"", "hard_negative", "negative", "fp"}:
                continue
            p = Path(row["image_path"])
            if p.exists() and p.suffix.lower() in IMG_EXTS:
                paths.append(p)
    for root in neg_dirs:
        paths.extend(_image_paths(root))

    seen = set()
    uniq = []
    for p in paths:
        key = str(p.resolve()).lower()
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)
    return uniq


def _copy_negative(img: Path, out_root: Path, split: str, idx: int, stem_prefix: str) -> None:
    suffix = img.suffix.lower()
    name = f"{stem_prefix}_{idx:05d}_{safe_stem(img)}{suffix}"
    out_img = out_root / "images" / split / name
    out_label = out_root / "labels" / split / f"{Path(name).stem}.txt"
    out_img.parent.mkdir(parents=True, exist_ok=True)
    out_label.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(img, out_img)
    out_label.write_text("", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-data", type=Path, required=True, help="Existing termite detection data.yaml.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--candidates-csv", type=Path, default=None)
    ap.add_argument("--negative-dir", type=Path, action="append", default=[])
    ap.add_argument("--max-hard", type=int, default=0, help="0 means use all selected negative images.")
    ap.add_argument("--repeat-hard", type=int, default=1, help="Duplicate hard negatives to increase training weight.")
    ap.add_argument("--val-ratio", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include-non-fired", action="store_true", help="Also use negative images that did not fire.")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    cfg = _parse_data_yaml(args.base_data)
    base_root = Path(cfg["path"])
    args.out.mkdir(parents=True, exist_ok=True)

    copied = {split: _copy_positive_split(base_root, split, args.out) for split in ["train", "val"] if (base_root / "images" / split).exists()}

    negatives = _candidate_images(args.candidates_csv, args.negative_dir, only_fired=not args.include_non_fired)
    rng.shuffle(negatives)
    if args.max_hard > 0:
        negatives = negatives[: args.max_hard]

    # Split unique source images before applying any training weight.  The old
    # order repeated first and split second, which put byte-identical negative
    # images in both train and val and made validation metrics optimistic.
    val_count = int(round(len(negatives) * args.val_ratio))
    neg_val = negatives[:val_count]
    neg_train_unique = negatives[val_count:]
    neg_train = []
    for _ in range(max(1, args.repeat_hard)):
        neg_train.extend(neg_train_unique)
    rng.shuffle(neg_train)
    for i, img in enumerate(neg_train):
        _copy_negative(img, args.out, "train", i, "hardneg")
    for i, img in enumerate(neg_val):
        _copy_negative(img, args.out, "val", i, "hardneg")

    yaml_text = f"""path: {args.out.resolve().as_posix()}
train: images/train
val: images/val
names:
  0: termite
"""
    (args.out / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"Wrote {args.out / 'data.yaml'}")
    print(f"Positive images copied: {copied}")
    print(
        "Hard negatives: "
        f"unique={len(negatives)} unique_train={len(neg_train_unique)} "
        f"expanded_train={len(neg_train)} unique_val={len(neg_val)}"
    )


if __name__ == "__main__":
    main()
