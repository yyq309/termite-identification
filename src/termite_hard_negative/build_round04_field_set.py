from __future__ import annotations

"""Build a leak-free mixed dataset for the Round04 field fine-tune.

The field dataset is organised as paired scene triplets.  Scene membership is
resolved from the numeric image filename, so all three images from one scene
always remain in the same split.  Hard negatives are deduplicated and split
before training-only repetition is applied.
"""

import argparse
import csv
import hashlib
import random
import shutil
from pathlib import Path

from common import IMG_EXTS


FIELD_GROUPS = {
    "无白蚁空场景": "empty",
    "有白蚁1": "single",
    "白蚁多": "multiple",
}


def parse_yaml_root(path: Path) -> Path:
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("path:"):
            value = line.split(":", 1)[1].strip().strip("'\"")
            root = Path(value)
            return root if root.is_absolute() else (path.parent / root).resolve()
    raise ValueError(f"No path entry in {path}")


def parse_scenes(value: str) -> set[int]:
    return {int(item.strip()) for item in value.split(",") if item.strip()}


def image_paths(root: Path) -> list[Path]:
    return [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXTS]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def scene_id(path: Path) -> int:
    prefix = path.stem.split("_", 1)[0]
    return (int(prefix) - 1) // 3 + 1


def copy_example(
    image: Path,
    label: Path | None,
    out: Path,
    split: str,
    name: str,
    manifest: list[dict],
    role: str,
    scene: int | None = None,
    repetition: int = 0,
) -> None:
    out_image = out / "images" / split / f"{name}{image.suffix.lower()}"
    out_label = out / "labels" / split / f"{name}.txt"
    out_image.parent.mkdir(parents=True, exist_ok=True)
    out_label.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, out_image)
    if label is not None:
        if not label.is_file():
            raise FileNotFoundError(label)
        shutil.copy2(label, out_label)
    else:
        out_label.write_text("", encoding="utf-8")
    manifest.append(
        {
            "split": split,
            "role": role,
            "scene_id": "" if scene is None else scene,
            "repetition": repetition,
            "source_image": str(image.resolve()),
            "output_image": str(out_image.resolve()),
            "sha256": digest(image),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-data", type=Path, required=True)
    parser.add_argument("--field-root", type=Path, required=True)
    parser.add_argument("--field-labels", type=Path, required=True)
    parser.add_argument("--negative-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-scenes", default="2,3,4,7,8,10,11,12,13,16,17,18")
    parser.add_argument("--val-scenes", default="5,6,15,20")
    parser.add_argument("--test-scenes", default="1,9,14,19")
    parser.add_argument("--field-repeat", type=int, default=5)
    parser.add_argument("--negative-repeat", type=int, default=2)
    parser.add_argument("--negative-val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=44)
    args = parser.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output directory: {args.out}")

    split_scenes = {
        "train": parse_scenes(args.train_scenes),
        "val": parse_scenes(args.val_scenes),
        "test": parse_scenes(args.test_scenes),
    }
    all_scenes = set().union(*split_scenes.values())
    if sum(len(v) for v in split_scenes.values()) != len(all_scenes):
        raise SystemExit("Scene split lists overlap")

    rng = random.Random(args.seed)
    manifest: list[dict] = []
    base_root = parse_yaml_root(args.base_data)

    # Preserve the established positive train/validation split.
    for split in ("train", "val"):
        image_root = base_root / "images" / split
        label_root = base_root / "labels" / split
        for index, image in enumerate(image_paths(image_root)):
            rel = image.relative_to(image_root)
            label = label_root / rel.with_suffix(".txt")
            copy_example(image, label, args.out, split, f"base_{index:05d}", manifest, "base_positive")

    # Deduplicate hard negatives, split unique images, then repeat train only.
    unique_negatives: dict[str, Path] = {}
    for image in image_paths(args.negative_dir):
        unique_negatives.setdefault(digest(image), image)
    negatives = list(unique_negatives.values())
    rng.shuffle(negatives)
    n_val = int(round(len(negatives) * args.negative_val_ratio))
    negative_val = negatives[:n_val]
    negative_train = negatives[n_val:]
    for index, image in enumerate(negative_val):
        copy_example(image, None, args.out, "val", f"hardneg_{index:05d}", manifest, "hard_negative")
    for repetition in range(args.negative_repeat):
        shuffled = negative_train[:]
        rng.shuffle(shuffled)
        for index, image in enumerate(shuffled):
            copy_example(
                image, None, args.out, "train", f"hardneg_r{repetition:02d}_{index:05d}",
                manifest, "hard_negative", repetition=repetition,
            )

    # Field triplets are always split by scene.  Validation/test are never repeated.
    field_counts = {"train": 0, "val": 0, "test": 0}
    for folder_name, role in FIELD_GROUPS.items():
        folder = args.field_root / folder_name
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for image in image_paths(folder):
            sid = scene_id(image)
            split = next((name for name, scenes in split_scenes.items() if sid in scenes), None)
            if split is None:
                raise SystemExit(f"Scene {sid} is absent from the configured splits: {image}")
            label = None if role == "empty" else args.field_labels / folder_name / f"{image.stem}.txt"
            repetitions = args.field_repeat if split == "train" else 1
            for repetition in range(repetitions):
                name = f"field_s{sid:02d}_{role}_r{repetition:02d}_{image.stem}"
                copy_example(image, label, args.out, split, name, manifest, f"field_{role}", sid, repetition)
                field_counts[split] += 1

    yaml_text = f"""path: {args.out.resolve().as_posix()}
train: images/train
val: images/val
test: images/test
names:
  0: termite
"""
    (args.out / "data.yaml").write_text(yaml_text, encoding="utf-8")
    with (args.out / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = ["split", "role", "scene_id", "repetition", "source_image", "output_image", "sha256"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest)

    print(f"Wrote {args.out / 'data.yaml'}")
    print(f"Unique hard negatives: train={len(negative_train)} val={len(negative_val)}")
    print(f"Field examples after train-only repetition: {field_counts}")
    for split in ("train", "val", "test"):
        print(f"{split}: {len(image_paths(args.out / 'images' / split))} images")


if __name__ == "__main__":
    main()
