"""Assemble private Dec 03 Gemini static photos for scene-disjoint Round08."""

import argparse
from collections import Counter
import math
from pathlib import Path
import random
import shutil

from PIL import Image

from prepare_round06 import blend, box_in_tile, centered, load, sha, write


def frames_for(session, review_path, plan, source_manifest=None):
    source_manifest = source_manifest or (session / "白蚁复核" / "review_manifest_20261203.js")
    text = source_manifest.read_text(encoding="utf-8-sig").strip()
    import json
    prefix = "window.TERMITE_REVIEW = "
    if not text.startswith(prefix) or not text.endswith(";"):
        raise ValueError("Not the review page manifest")
    manifest = json.loads(text[len(prefix):-1])
    review = load(review_path)
    if (review["complete"] is not True or review["schema_version"] != 1
            or review["dataset_id"] != manifest["dataset_id"] or review["dataset"] != manifest["dataset"]
            or review["coordinate_convention"] != "original-image xyxy pixels"):
        raise ValueError("Expected a complete human review of the 12.03 still photos")
    rows = {r["image"]: r for r in review["frames"]}
    assigned = {}
    for s in plan["scenes"]:
        if s["split"] not in {"train", "val", "holdout"} or type(s["scene"]) is not int:
            raise ValueError("Invalid split/scene")
        for fp in s["frames"]:
            if fp in assigned:
                raise ValueError("A photo can belong to only one scene")
            assigned[fp] = (s["scene"], s["split"])
    seen_scenes = {s["scene"] for s in plan["scenes"]}
    if len(seen_scenes) != len(plan["scenes"]):
        raise ValueError("Repeated scene")
    result, hashes = [], set()
    for f in manifest["frames"]:
        r = rows[f["image"]]
        src = (session / r["image"]).resolve(strict=True)
        src.relative_to(session)
        w, h = r["width"], r["height"]
        with Image.open(src) as photo:
            size = photo.size
        if (any(f[k] != r[k] for k in ("group", "sha256", "width", "height"))
                or size != (w,h) or (w,h) != (1920,1080) or sha(src) != r["sha256"]
                or r["sha256"] in hashes):
            raise ValueError(f"Photo or provenance mismatch: {src.name}")
        hashes.add(r["sha256"])
        boxes = r["boxes_xyxy"]
        if (r["status"] not in {"visible", "empty", "uncertain"}
                or bool(boxes) != (r["status"] == "visible")
                or not all(0<=l<rt<=w and 0<=t<b<=h for l,t,rt,b in boxes)):
            raise ValueError(f"Unusable human review: {src.name}")
        slot = f["short_name"] if f["group"] == "capture" else "alarm"
        scene, split = assigned.pop(slot)
        result.append(dict(image=r["image"], sha256=r["sha256"], width=w, height=h,
                           status=r["status"], boxes_xyxy=boxes, group=r["group"],
                           scene=scene, split=split, slot=slot,
                           packed_image=f"originals/{split}/{slot}{src.suffix.lower()}"))
    if len(result) != len(rows) or len(review["frames"]) != len(rows) or assigned:
        raise ValueError("Missing, duplicate, or extra photos")
    return result


def grid(length, size):
    step = int(size*.75)
    origins = list(range(0, length-size+1, step))
    if origins[-1] != length-size:
        origins.append(length-size)
    return origins


def propose(r, preds):
    w, h, boxes = r["width"], r["height"], r["boxes_xyxy"]
    tiles = {}
    # Keep native deployment tiles, without training on a partially cut target.
    for y in grid(h, 640):
        for x in grid(w, 640):
            tiles[(x,y,640,640)] = "deployment_grid"
    if r["split"] == "val":
        return tiles
    if boxes:
        for i, b in enumerate(boxes):
            sign = (-1)**i
            for size in (352,448,560,640):
                for dx,dy in ((0,0),(91*sign,51),(-74*sign,-60),(100*sign,-45)):
                    tile = centered(w,h,size,b,dx,dy)
                    tiles.setdefault(tile,"target_context")
    else:
        # Mine false regions only on photographs the human explicitly confirmed empty.
        picked = []
        for b in sorted(preds, key=lambda b:-b[4]):
            cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
            if any(math.hypot(cx-x,cy-y)<80 for x,y in picked):
                continue
            picked.append((cx,cy))
            for size in (352,448,640):
                for dx,dy in ((0,0),(-52,50),(65,-40)):
                    tiles[centered(w,h,size,b,dx,dy)]="hard_negative"
            if len(picked)==4:
                break
    return tiles


def pack(args):
    root = args.session.resolve(strict=True)
    rows = frames_for(root,args.review,load(args.split_plan),args.review_manifest)
    old = load(args.predictions)
    predictions = {r["image"]:r for r in old["records"]}
    if old.get("weight_sha256") != "434967858ab516e66cc2b8a7f89fee3125461df60edc43398b691a6d0a98078f":
        raise ValueError("Hard negatives must come from the archived V7 diagnostic")
    for r in rows:
        if predictions[Path(r["image"]).name]["sha256"] != r["sha256"]:
            raise ValueError("Hard-negative diagnostic is from a different photo")
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    records = []
    for r in rows:
        source = root/r["image"]
        original = out/r["packed_image"]
        original.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,original)
        if r["split"] == "holdout" or r["status"] == "uncertain":
            continue
        predictions_on_image = predictions[source.name]["native"]["boxes"]
        dest = out/("new_tiles" if r["split"] == "train" else "field_val_tiles")
        with Image.open(source) as file:
            image = file.convert("RGB")
            covered = set()
            for (x,y,w,h),kind in propose(r,predictions_on_image).items():
                tile = (x,y,w,h)
                labels = box_in_tile(r["boxes_xyxy"],tile)
                if labels is None or (r["status"]=="visible" and not labels):
                    continue
                key = f"d03_{r['slot']}_{x}_{y}_{w}"
                dest_im, dest_lab = dest/"images"/(key+".jpg"), dest/"labels"/(key+".txt")
                dest_im.parent.mkdir(parents=True,exist_ok=True)
                dest_lab.parent.mkdir(parents=True,exist_ok=True)
                image.crop((x,y,x+w,y+h)).save(dest_im,quality=95,subsampling=0)
                dest_lab.write_text("".join("0 "+" ".join(f"{v:.8f}" for v in b)+"\n" for b in labels),
                                    encoding="ascii")
                covered.update(i for i,b in enumerate(r["boxes_xyxy"]) if box_in_tile([b],tile))
                records.append(dict(file=dest_im.name, split=r["split"], source_photo=r["slot"],
                                    scene=r["scene"], tile=tile, kind=kind, boxes=len(labels)))
            if len(covered)!=len(r["boxes_xyxy"]):
                raise ValueError(f"Uncovered human box in {source.name}")

    # Distinct static tiles from the earlier higher-mount exercise, not from this holdout.
    if args.extra_replay:
        previous = args.extra_replay
        buckets = {True: [], False: []}
        for r in load(previous/"tile_manifest.json"):
            if r["scene"] is None:
                raise ValueError("Replay tile missing source scene")
            buckets[bool(r["boxes"])].append(r)
        rng = random.Random(20261203)
        for positive, candidates in buckets.items():
            rng.shuffle(candidates)
            for r in candidates[:32]:
                filename = r["file"]
                if Path(filename).name != filename:
                    raise ValueError("Unexpected replay tile path")
                label = Path(filename).with_suffix(".txt").name
                shutil.copyfile(previous/"new_tiles"/"images"/filename,
                                out/"new_tiles"/"images"/("nov30_"+filename))
                shutil.copyfile(previous/"new_tiles"/"labels"/label,
                                out/"new_tiles"/"labels"/("nov30_"+label))
                records.append(dict(file="nov30_"+filename, split="train", source_photo=r["image"],
                                    replay_set="20261130", scene=r["scene"], tile=r["tile"],
                                    kind="higher_mount_replay", boxes=r["boxes"]))

    # Keep validation distinct from the original-photo A/B holdout.
    write(out/"review_frames.json", [r for r in rows if r["split"]!="val"])
    write(out/"field_validation_frames.json", [r for r in rows if r["split"]=="val"])
    write(out/"tile_manifest.json", records)
    summary = {s:dict(photos=sum(r["split"]==s for r in rows),
                      boxes=sum(len(r["boxes_xyxy"]) for r in rows if r["split"]==s),
                      empty=sum(r["status"]=="empty" for r in rows if r["split"]==s),
                      tiles=sum(r["split"]==s for r in records))
               for s in ("train","val","holdout")}
    summary["review_sha256"]=sha(args.review)
    summary["hard_negative_tiles"]=sum(r["kind"]=="hard_negative" for r in records)
    summary["higher_mount_replay_tiles"]=sum(r["kind"]=="higher_mount_replay" for r in records)
    write(out/"pack_summary.json",summary)
    print(summary)


def mix(args):
    args.prefer_field_replay=True
    args.replay_positive=240
    args.replay_negative=160
    args.replay_per_class=128
    blend(args)
    audit = args.output/"blend_manifest.json"
    manifest = load(audit)
    existing = {r["sha256"] for r in manifest}
    old_test = load(args.output/"legacy_test"/"review_frames.json")
    holdout = [r for r in load(args.pack/"review_frames.json") if r["split"]=="holdout"]
    locked = {r["sha256"] for r in old_test+holdout}
    if existing & locked:
        raise ValueError("Training/validation image also appears in a test set")
    for p in sorted((args.pack/"field_val_tiles"/"images").glob("*.jpg")):
        digest=sha(p)
        if digest in existing or digest in locked:
            raise ValueError("Field validation tile appears in another split")
        existing.add(digest)
        label = p.with_suffix(".txt").name
        shutil.copyfile(p,args.output/"images"/"val"/p.name)
        shutil.copyfile(args.pack/"field_val_tiles"/"labels"/label,args.output/"labels"/"val"/label)
        manifest.append(dict(split="val",name=p.name,source="field_validation",sha256=digest))
    write(audit,manifest)
    print("Round08 mix:",dict(Counter(r["split"] for r in manifest)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="mode",required=True)
    prepare=modes.add_parser("pack")
    for k in ("session","review","split-plan","predictions","output"):
        prepare.add_argument("--"+k,type=Path,required=True)
    prepare.add_argument("--extra-replay",type=Path)
    prepare.add_argument("--review-manifest",type=Path,help="Local JS manifest exported with the review tool")
    assembler=modes.add_parser("mix")
    for k in ("pack","historical","output"):
        assembler.add_argument("--"+k,type=Path,required=True)
    args=parser.parse_args()
    if args.mode=="pack":
        pack(args)
    else:
        mix(args)


if __name__=="__main__":
    main()
