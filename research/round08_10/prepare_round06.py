"""Prepare scene-disjoint high-mount tiles and mix historical Round05 replay."""

import argparse
import hashlib
import json
import math
import random
import re
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

GROUPS = ("single", "multiple", "empty")
FOLDER = {"single": "有白蚁1", "multiple": "白蚁多", "empty": "无白蚁空场景"}
HOLDOUT = {137, 143, 152}
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def tile_origins(length):
    out = list(range(0, length - 640 + 1, 480))
    if out[-1] != length - 640:
        out.append(length - 640)
    return out


def box_in_tile(boxes, tile):
    """None means ambiguous crop: intersects a termite whose box crosses the edge."""
    x, y, w, h = tile
    out = []
    for l, t, r, b in boxes:
        if min(r, x+w) <= max(l, x) or min(b, y+h) <= max(t, y):
            continue
        if l < x or t < y or r > x+w or b > y+h:
            return None
        out.append(((l+r-2*x)/(2*w), (t+b-2*y)/(2*h), (r-l)/w, (b-t)/h))
    return out


def centered(w, h, size, box, dx=0, dy=0):
    x = max(0, min(w-size, round((box[0]+box[2]-size)/2 + dx)))
    y = max(0, min(h-size, round((box[1]+box[3]-size)/2 + dy)))
    return x, y, size, size


def pack(args):
    review = load(args.review)
    raw = args.manifest.read_text(encoding="utf-8-sig").strip()
    prefix = "window.TERMITE_REVIEW = "
    if not (raw.startswith(prefix) and raw.endswith(";")):
        raise ValueError("Unexpected local review manifest format")
    manifest = json.loads(raw[len(prefix):-1])
    if (review["complete"] is not True or review["schema_version"] != 1 or
            review["coordinate_convention"] != "original-image xyxy pixels" or
            review["dataset_id"] != manifest["dataset_id"]):
        raise ValueError("Not a complete original-pixel review of this dataset")
    reviewed = {f["image"]: f for f in review["frames"]}
    expected = {f"{FOLDER[g]}/{s+i}_Color.png" for s in range(125, 156, 3)
                for i, g in enumerate(GROUPS)}
    if len(review["frames"]) != 33 or set(reviewed) != expected or len(manifest["frames"]) != 33:
        raise ValueError("Unexpected/missing scene frames")
    preds = load(args.predictions)
    holdout = set() if args.all_train else HOLDOUT
    rows, hashes = [], set()
    for f in manifest["frames"]:
        r = reviewed[f["image"]]
        group = f["group"]
        n = int(Path(r["image"]).stem.split("_")[0])
        scene = n - GROUPS.index(group)
        if scene not in range(125, 156, 3) or any(r[k] != f[k] for k in
                ("group", "sha256", "width", "height")):
            raise ValueError(f"Frame provenance mismatch: {r['image']}")
        src = args.images / r["image"]
        if (r["sha256"] in hashes or sha(src) != r["sha256"] or
                [r["width"], r["height"]] != [1280, 720]):
            raise ValueError(f"Duplicate, changed or unexpected original: {r['image']}")
        hashes.add(r["sha256"])
        boxes = r["boxes_xyxy"]
        if (r["status"] not in {"visible", "empty", "uncertain"} or
                bool(boxes) != (r["status"] == "visible") or
                (group == "empty" and r["status"] == "visible")):
            raise ValueError(f"Unexpected review: {r['image']}")
        for l, t, rt, b in boxes:
            if not (0 <= l < rt <= r["width"] and 0 <= t < b <= r["height"]):
                raise ValueError(f"Box outside original: {r['image']}")
        split = "holdout" if scene in holdout else "train"
        slot = f"scene_{scene}_{group}"
        rows.append({**r, "scene": scene, "split": split,
                     "packed_image": f"originals/{split}/{slot}.png"})
    if set(f["image"] for f in rows) != expected or len(rows) != 33:
        raise ValueError("Unexpected manifest images")
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    xorig, yorig = tile_origins(1280), tile_origins(720)
    for r in rows:
        source = args.images / r["image"]
        target = args.output / r["packed_image"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if r["split"] != "train" or r["status"] == "uncertain":
            continue
        boxes = r["boxes_xyxy"]
        tiles = {}
        if r["status"] == "empty":
            accepted = []
            candidates = [b for p in preds if p["image"] == r["image"] for b in p["boxes"]]
            for box in sorted(candidates, key=lambda b: -b[4]):
                cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
                if any(math.hypot(cx-x, cy-y) < 100 for x, y in accepted):
                    continue
                accepted.append((cx, cy))
                for size in (448, 640):
                    tiles[centered(1280, 720, size, box)] = "hard_negative"
                if len(accepted) == 3:
                    break
        else:
            for i, b in enumerate(boxes):
                sign = (-1) ** i
                for size, dx, dy in ((448, 70*sign, -50*sign), (512, -85*sign, 65*sign)):
                    tiles.setdefault(centered(1280, 720, size, b, dx, dy), "target_context")
        for y in yorig:
            for x in xorig:
                tiles.setdefault((x, y, 640, 640), "deployment_grid")
        with Image.open(source) as src:
            src = src.convert("RGB")
            covered = set()
            for (x, y, w, h), kind in tiles.items():
                labels = box_in_tile(boxes, (x, y, w, h))
                if labels is None or (not labels and (boxes or kind == "target_context")):
                    continue
                slot = target.stem + f"_{x}_{y}_{w}"
                dest = args.output / "new_tiles" / "images" / f"{slot}.jpg"
                label = args.output / "new_tiles" / "labels" / f"{slot}.txt"
                dest.parent.mkdir(parents=True, exist_ok=True)
                label.parent.mkdir(parents=True, exist_ok=True)
                src.crop((x, y, x+w, y+h)).save(dest, quality=96, subsampling=0)
                label.write_text("".join("0 " + " ".join(f"{v:.8f}" for v in b) + "\n"
                                         for b in labels), encoding="ascii")
                covered.update(i for i,b in enumerate(boxes) if box_in_tile([b], (x,y,w,h)))
                records.append(dict(scene=r["scene"], image=r["image"], tile=[x,y,w,h],
                                    file=dest.name, kind=kind, boxes=len(labels)))
            if len(covered) != len(boxes):
                raise ValueError(f"Unrepresented training target: {r['image']}")
    write(args.output / "review_frames.json", rows)
    write(args.output / "tile_manifest.json", records)
    summary = dict(dataset_id=review["dataset_id"], review_sha256=sha(args.review),
                   mining_predictions_sha256=sha(args.predictions), holdout=sorted(holdout),
                   training_only=not holdout,
                   originals=dict(Counter(r["split"] for r in rows)), train_tiles=len(records),
                   train_positive_tiles=sum(bool(r["boxes"]) for r in records),
                   train_hard_negative_tiles=sum(r["kind"] == "hard_negative" for r in records))
    write(args.output / "pack_summary.json", summary)
    print(json.dumps(summary, indent=2))


def images_at(root, split):
    return sorted((p for p in (root/"images"/split).iterdir() if p.suffix.lower() in EXTS),
                  key=lambda p: p.name)


def label_at(root, split, p):
    return root/"labels"/split/(p.stem+".txt")


def data_yaml(dest):
    (dest/"data.yaml").write_text(f"path: {json.dumps(dest.as_posix(), ensure_ascii=False)}\n"
                                "train: images/train\nval: images/val\nnames:\n  0: termite\n",
                                encoding="utf-8")


def blend(args):
    historical = args.historical.resolve(strict=True)
    dest = args.output.resolve()
    val = images_at(historical, "val")
    old_test = images_at(historical, "test")
    if not val or not old_test:
        raise ValueError("Historical val/test data missing")
    hashes = {sha(p) for p in val + old_test}
    hashes.update(r["sha256"] for r in load(args.pack/"review_frames.json"))
    replay = {True: [], False: []}
    quotas = {True: args.replay_positive or args.replay_per_class,
              False: args.replay_negative or args.replay_per_class}
    train = images_at(historical, "train")
    rng = random.Random(44)
    rng.shuffle(train)
    if args.prefer_field_replay:
        def priority(p):
            field = p.name.startswith(("old_field_", "new_s"))
            return 0 if field and "_r00_" in p.name else 2 if field else 1
        train.sort(key=priority)
    for p in train:
        label = label_at(historical, "train", p)
        has_target = bool(label.read_text(encoding="utf-8").strip())
        if len(replay[has_target]) >= quotas[has_target]:
            continue
        h = sha(p)
        if h in hashes:
            continue
        hashes.add(h)
        replay[has_target].append(p)
        if all(len(v) == quotas[k] for k, v in replay.items()):
            break
    if not all(len(v) == quotas[k] for k, v in replay.items()):
        raise ValueError("Insufficient distinct historical replay images")
    dest.mkdir(parents=True, exist_ok=False)
    sources = []

    def copy(split, image, label, name):
        image_out = dest/"images"/split/(name+image.suffix.lower())
        label_out = dest/"labels"/split/(name+".txt")
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, image_out)
        shutil.copyfile(label, label_out)
        sources.append(dict(split=split, name=image_out.name, source=image.name, sha256=sha(image_out)))

    new_tiles = args.pack/"new_tiles"
    for image in sorted((new_tiles/"images").glob("*.jpg")):
        copy("train", image, new_tiles/"labels"/(image.stem+".txt"), "new_"+image.stem)
    for i, image in enumerate(replay[True] + replay[False]):
        copy("train", image, label_at(historical, "train", image), f"replay_{i:04}")
    for i, image in enumerate(val):
        copy("val", image, label_at(historical, "val", image), f"legacy_val_{i:04}")
    data_yaml(dest)
    write(dest/"blend_manifest.json", sources)
    legacy = dest/"legacy_test"
    legacy.mkdir()
    frames = []
    for i, image in enumerate(old_test):
        with Image.open(image) as im:
            w, h = im.size
        boxes = []
        for line in label_at(historical, "test", image).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cl, x, y, bw, bh = map(float, line.split())
            if cl != 0:
                raise ValueError("Unexpected class")
            boxes.append([max(0,(x-bw/2)*w), max(0,(y-bh/2)*h),
                          min(w,(x+bw/2)*w), min(h,(y+bh/2)*h)])
        name = f"historical_{i:04}"+image.suffix.lower()
        shutil.copyfile(image, legacy/name)
        frames.append(dict(image=image.name, scene=i, split="holdout", width=w, height=h,
                           group="empty" if not boxes else ("single" if len(boxes)==1 else "multiple"),
                           packed_image=name, sha256=sha(image), boxes_xyxy=boxes,
                           status="visible" if boxes else "empty"))
    write(legacy/"review_frames.json", frames)
    print(json.dumps({**Counter(r["split"] for r in sources), "legacy_test": len(frames)}))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("pack")
    for path in ("images", "review", "manifest", "predictions", "output"):
        p.add_argument("--"+path, type=Path, required=True)
    p.add_argument("--all-train", action="store_true",
                   help="Use all confirmed new scenes for training; no independent high-mount test in this pack")
    b = sub.add_parser("blend")
    for path in ("pack", "historical", "output"):
        b.add_argument("--"+path, type=Path, required=True)
    b.add_argument("--replay-per-class", type=int, default=128)
    b.add_argument("--replay-positive", type=int)
    b.add_argument("--replay-negative", type=int)
    b.add_argument("--prefer-field-replay", action="store_true")
    args = cli.parse_args()
    if args.mode == "pack":
        pack(args)
    else:
        if any(x is not None and x < 1 for x in
               (args.replay_per_class, args.replay_positive, args.replay_negative)):
            cli.error("Replay quotas must be positive")
        blend(args)


if __name__ == "__main__":
    main()
