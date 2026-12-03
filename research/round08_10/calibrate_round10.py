"""Select a Round08–Round10 photo-detector configuration on validation only."""

import argparse
import json
import os
from pathlib import Path
import time

from PIL import Image

import compare_models as scoring


GRID = (0.65, 0.70, 0.75, 0.80, 0.85)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
LEGACY_REAL = ("old_field_", "new_s")
LEGACY_NEGATIVE = ("old_hardneg_",)
RULE = (
    "Compare against V7 at 0.65. On each validation domain, require target TP "
    "not lower, empty photos with a detection not higher, and all FP boxes not "
    "higher. Require at least one strict improvement. Rank eligible settings "
    "by fewest field empty false-positive photos, fewest historical empty "
    "false-positive photos, most field TP, most historical TP, then fewest "
    "total FP boxes and higher confidence. No eligible setting: retain V7. "
    "Regression cohorts are read after selection and never used to select. "
    "Validation overlap with earlier model-development runs and the single "
    "field validation scene limit generalization claims."
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_boxes(boxes, width, height, image):
    if any(not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)
           for x1, y1, x2, y2 in boxes):
        raise ValueError("Invalid annotation geometry: " + image)


def packed_frames(pack, manifest, expected_split):
    root = pack.resolve()
    data = load_json(manifest)
    rows = []
    seen = set()
    for raw in data:
        if raw["split"] != expected_split:
            continue
        if raw["status"] == "uncertain":
            continue
        path = (root / raw["packed_image"]).resolve(strict=True)
        path.relative_to(root)
        digest = scoring.digest(path)
        if digest != raw["sha256"] or digest in seen:
            raise ValueError("Unexpected or duplicate manifest photo: " + path.name)
        seen.add(digest)
        with Image.open(path) as image:
            width, height = image.size
        boxes = raw["boxes_xyxy"]
        if (width, height) != (raw["width"], raw["height"]):
            raise ValueError("Photo geometry mismatch: " + path.name)
        if raw["status"] not in {"empty", "visible"} or bool(boxes) != (raw["status"] == "visible"):
            raise ValueError("Photo status mismatch: " + path.name)
        check_boxes(boxes, width, height, path.name)
        rows.append(dict(path=path, image=raw["image"], scene=raw["scene"],
                         sha256=digest, status=raw["status"], targets_xyxy=boxes))
    if not rows:
        raise ValueError("No usable original photos in " + str(manifest))
    return rows


def old_validation(root, forbidden):
    # This calibration loader intentionally has no train or test mode.
    images = (root / "images" / "val").resolve(strict=True)
    labels = (root / "labels" / "val").resolve(strict=True)
    rows = []
    seen = set()
    for item in sorted(images.iterdir()):
        if item.suffix.lower() not in IMAGE_EXTS or not item.name.startswith(LEGACY_REAL + LEGACY_NEGATIVE):
            continue
        path = item.resolve(strict=True)
        path.relative_to(images)
        digest = scoring.digest(path)
        if digest in forbidden:
            raise ValueError("Historical calibration overlaps regression manifest: " + path.name)
        if digest in seen:
            continue
        seen.add(digest)
        label = (labels / (path.stem + ".txt")).resolve(strict=True)
        label.relative_to(labels)
        with Image.open(path) as image:
            w, h = image.size
        boxes = []
        for line in label.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls, x, y, bw, bh = map(float, line.split())
            if cls != 0:
                raise ValueError("Unexpected class: " + label.name)
            boxes.append([max(0.0, (x - bw / 2) * w), max(0.0, (y - bh / 2) * h),
                          min(float(w), (x + bw / 2) * w), min(float(h), (y + bh / 2) * h)])
        if boxes and path.name.startswith(LEGACY_NEGATIVE):
            raise ValueError("Historical negative is not empty: " + path.name)
        check_boxes(boxes, w, h, path.name)
        rows.append(dict(path=path, image=path.name, scene=None, sha256=digest,
                         status="visible" if boxes else "empty", targets_xyxy=boxes))
    if not rows or len({row["status"] for row in rows}) != 2:
        raise ValueError("Historical validation must include positive and empty photographs")
    return rows


def predict(model, frames, device, stage, role):
    scoring.CONFIDENCE = min(GRID)
    results = []
    for index, row in enumerate(frames, 1):
        with Image.open(row["path"]) as image:
            rgb = image.convert("RGB")
        start = time.perf_counter()
        boxes, passes = scoring.infer(model, rgb, device)
        latency_ms = (time.perf_counter() - start) * 1000
        results.append(dict(image=row["image"], scene=row["scene"], status=row["status"],
                            targets_xyxy=row["targets_xyxy"], predictions_xyxy_conf=boxes,
                            image_sha256=row["sha256"], passes=passes, latency_ms=latency_ms))
        if index == 1 or index % 40 == 0 or index == len(frames):
            print(f"{stage} {role}: {index}/{len(frames)} photos", flush=True)
    return results


def with_confidence(records, threshold):
    filtered = []
    for row in records:
        boxes = [b for b in row["predictions_xyxy_conf"] if b[4] >= threshold]
        matches = {scoring.threshold_key(t): scoring.match_boxes(row["targets_xyxy"], boxes, t)
                   for t in scoring.MATCH_THRESHOLDS}
        filtered.append(dict(row, predictions_xyxy_conf=boxes, matching=matches))
    return dict(summary=scoring.summarize(filtered), frames=filtered)


def metrics(summary):
    box = summary["matching"]["0.50"]
    return (summary["empty_false_positive_images"], box["tp"], box["fp"])


def choose(sweep):
    reference = next(row for row in sweep if row["role"] == "v7" and row["confidence"] == GRID[0])
    ref_field = metrics(reference["field_val"])
    ref_old = metrics(reference["old_val"])
    eligible = []
    for row in sweep:
        comparisons = []
        for name, ref in (("field_val", ref_field), ("old_val", ref_old)):
            n_empty, tp, fp = metrics(row[name])
            comparisons.append(n_empty <= ref[0] and tp >= ref[1] and fp <= ref[2])
        fld, old = metrics(row["field_val"]), metrics(row["old_val"])
        if all(comparisons) and (fld != ref_field or old != ref_old):
            rank = (fld[0], old[0], -fld[1], -old[1], fld[2] + old[2], -row["confidence"], row["role"])
            eligible.append((rank, row))
    if not eligible:
        return reference, False
    return min(eligible, key=lambda x: x[0])[1], True


def dump(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("round08", "historical", "v7", "r08", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--r09", type=Path)
    parser.add_argument("--r10", type=Path)
    parser.add_argument("--background-pack", type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--regression", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("YOLO_OFFLINE", "true")
    from ultralytics import YOLO

    root = args.round08.resolve(strict=True)
    pack = root / "data_pack"
    old_pack = root / "blend" / "legacy_test"
    field_reg_manifest = pack / "review_frames.json"
    old_reg_manifest = old_pack / "review_frames.json"
    # Read manifest hashes only before selection, not regression images or results.
    locked = {r["sha256"] for p in (field_reg_manifest, old_reg_manifest)
              for r in load_json(p) if r["split"] == "holdout"}
    if args.background_pack:
        args.background_pack = args.background_pack.resolve(strict=True)
        background_manifest = args.background_pack / "review_frames.json"
        backgrounds = load_json(background_manifest)
        background_locked = {r["sha256"] for r in backgrounds if r["split"] == "holdout"}
        if background_locked & locked or background_locked & {r["sha256"] for r in backgrounds if r["split"] == "train"}:
            raise ValueError("New background regression overlaps another cohort")
        locked |= background_locked
    field_val = packed_frames(pack, pack / "field_validation_frames.json", "val")
    if any(r["sha256"] in locked for r in field_val):
        raise ValueError("Field validation overlaps a regression cohort")
    historical_val = old_validation(args.historical, locked | {r["sha256"] for r in field_val})
    weight_files = {"v7": args.v7, "r08": args.r08}
    if args.r09 is not None:
        weight_files["r09"] = args.r09
    if args.r10 is not None:
        weight_files["r10"] = args.r10
    weight_meta = {}
    for role, path in weight_files.items():
        resolved = path.resolve(strict=True)
        weight_files[role] = resolved
        weight_meta[role] = dict(filename=resolved.name, sha256=scoring.digest(resolved))

    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    cohort_details = {}
    sweep = []
    for role, path in weight_files.items():
        model = YOLO(str(path))
        field = predict(model, field_val, args.device, "field validation", role)
        old = predict(model, historical_val, args.device, "historical validation", role)
        cohort_details[role] = dict(field_val=field, old_val=old)
        for threshold in GRID:
            sweep.append(dict(role=role, confidence=threshold,
                              field_val=with_confidence(field, threshold)["summary"],
                              old_val=with_confidence(old, threshold)["summary"]))
        del model
    selected, improved = choose(sweep)
    dump(dest / "calibration.json", dict(
        schema_version=1, selection_basis="validation_only", rule=RULE,
        candidate_improves_validation=improved,
        production_release_recommended=False,
        selected=dict(selected, weights=weight_meta[selected["role"]]),
        settings=dict(tile_size=scoring.TILE, tile_overlap=scoring.OVERLAP,
                      imgsz=scoring.IMGSZ, patch_nms_iou=scoring.PATCH_NMS_IOU,
                      merge_nms_iou=scoring.MERGE_NMS_IOU, selection_match_iou=0.50, grid=GRID),
        weights=weight_meta,
        datasets=dict(field_val=len(field_val), old_val=len(historical_val),
                      old_val_empty=sum(r["status"] == "empty" for r in historical_val)),
        validation_sweep=sweep,
    ))
    dump(dest / "validation_frames.json", cohort_details)
    print("Validation selection:", selected["role"], selected["confidence"],
          "criterion_improved=" + str(improved), flush=True)

    if args.regression:
        field_reg = packed_frames(pack, field_reg_manifest, "holdout")
        old_reg = packed_frames(old_pack, old_reg_manifest, "holdout")
        background_reg = packed_frames(args.background_pack, background_manifest, "holdout") if args.background_pack else []
        regression = {}
        for role, path in weight_files.items():
            model = YOLO(str(path))
            field = predict(model, field_reg, args.device, "field regression", role)
            old = predict(model, old_reg, args.device, "historical regression", role)
            background = predict(model, background_reg, args.device, "crack background regression", role) if background_reg else []
            for threshold in ({GRID[0], selected["confidence"]} if role == selected["role"] else {GRID[0]}):
                key = f"{role}@{threshold:.2f}"
                regression[key] = dict(field=with_confidence(field, threshold),
                                       historical=with_confidence(old, threshold))
                if background:
                    regression[key]["crack_background"] = with_confidence(background, threshold)
            del model
        dump(dest / "regression.json", dict(
            used_for_selection=False, cohorts_are_development_regression_not_new_acceptance=True,
            weights=weight_meta, results=regression,
        ))


if __name__ == "__main__":
    main()
