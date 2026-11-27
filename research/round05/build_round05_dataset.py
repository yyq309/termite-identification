from __future__ import annotations

"""Build a scene-separated Round05 fine-tuning dataset from reviewed labels."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path


SPLITS = {
    "train": [1, 2, 5, 6, 7, 11, 13, 14, 15, 18, 19, 21],
    "val": [3, 10, 17],
    "test": [4, 8, 12, 16, 20],
}
EXCLUDED_SCENE = 9
STANDALONE_TEST_EMPTY = 124


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def field_images(scene: int) -> dict[str, str]:
    single = 59 + 3 * scene
    multiple = 60 + 3 * scene
    empty = 61 + 3 * scene if scene <= 8 else 58 + 3 * scene
    return {
        "single": f"有白蚁1/{single}_Color.png",
        "multiple": f"白蚁多/{multiple}_Color.png",
        "empty": f"无白蚁空场景/{empty}_Color.png",
    }


def yolo_label(boxes: list[list[int]], width: int = 1280, height: int = 720) -> str:
    lines = []
    for x1, y1, x2, y2 in boxes:
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid bounding box: {[x1, y1, x2, y2]}")
        lines.append(f"0 {(x1+x2)/(2*width):.6f} {(y1+y2)/(2*height):.6f} "
                     f"{(x2-x1)/width:.6f} {(y2-y1)/height:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def add_image(source: Path, label_text: str, out: Path, split: str, name: str,
              role: str, scene: int | str, repetition: int, manifest: list[dict]) -> None:
    image_dest = out / "images" / split / f"{name}{source.suffix.lower()}"
    label_dest = out / "labels" / split / f"{name}.txt"
    image_dest.parent.mkdir(parents=True, exist_ok=True)
    label_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, image_dest)
    label_dest.write_text(label_text, encoding="utf-8")
    manifest.append({
        "split": split, "role": role, "scene_id": scene, "repetition": repetition,
        "source_image": str(source.resolve()), "output_image": str(image_dest.resolve()),
        "sha256": file_hash(source),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-data", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--field-repeat", type=int, default=5)
    args = parser.parse_args()

    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"Refusing to overwrite existing output: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    annotation_json = json.loads(args.annotations.read_text(encoding="utf-8"))
    annotations = {entry["image"]: entry["boxes"] for entry in annotation_json["annotations"]}
    if any(set(a) & set(b) for a in SPLITS.values() for b in SPLITS.values() if a is not b):
        raise ValueError("Overlapping scene splits")
    if set().union(*map(set, SPLITS.values())) != set(range(1, 22)) - {EXCLUDED_SCENE}:
        raise ValueError("Scene split does not cover exactly the 20 reviewed scenes")

    manifest: list[dict] = []
    for split in ("train", "val"):
        image_dir = args.old_data / "images" / split
        label_dir = args.old_data / "labels" / split
        for image in sorted(image_dir.iterdir()):
            if not image.is_file():
                continue
            label = label_dir / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(label)
            add_image(image, label.read_text(encoding="utf-8"), args.out,
                      split, f"old_{image.stem}", "old_round04", "", 0, manifest)

    for split, scenes in SPLITS.items():
        for scene in scenes:
            for role, relative in field_images(scene).items():
                image = args.raw / relative
                if not image.is_file():
                    raise FileNotFoundError(image)
                boxes = annotations[relative]
                if role != "empty" and not boxes:
                    raise ValueError(f"Missing positive label: {relative}")
                if role == "empty" and boxes:
                    raise ValueError(f"Unexpected empty-scene labels: {relative}")
                repeats = args.field_repeat if split == "train" else 1
                for repeat in range(repeats):
                    name = f"new_s{scene:02d}_{role}_r{repeat:02d}_{image.stem}"
                    add_image(image, yolo_label(boxes), args.out, split, name,
                              f"new_{role}", scene, repeat, manifest)

    standalone = args.raw / "无白蚁空场景" / f"{STANDALONE_TEST_EMPTY}_Color.png"
    add_image(standalone, "", args.out, "test", f"new_unpaired_empty_{standalone.stem}",
              "new_unpaired_empty", "unpaired", 0, manifest)

    hashes: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        hashes[split] = {item["sha256"] for item in manifest if item["split"] == split}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = hashes[first] & hashes[second]
        if overlap:
            raise ValueError(f"Cross-split image hash leakage {first}/{second}: {len(overlap)}")

    yaml = (f"path: {args.out.resolve().as_posix()}\ntrain: images/train\n"
            "val: images/val\ntest: images/test\nnames:\n  0: termite\n")
    (args.out / "data.yaml").write_text(yaml, encoding="utf-8")
    with (args.out / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    (args.out / "split_plan.json").write_text(json.dumps({
        "splits": SPLITS,
        "excluded_positive_scene": EXCLUDED_SCENE,
        "unpaired_empty_test_image": f"无白蚁空场景/{STANDALONE_TEST_EMPTY}_Color.png",
        "reason": "86/87 contain no visually confirmed target; empty images 88-121 precede their positive pair.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for split in ("train", "val", "test"):
        entries = [item for item in manifest if item["split"] == split]
        print(f"{split}: {len(entries)} files, {len(hashes[split])} unique hashes")
    print(f"Wrote {args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
