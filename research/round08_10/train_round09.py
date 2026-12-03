"""Round09 conservative fine-tune with false detections mined only from train empties."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import shutil

from PIL import Image

import compare_models as eval640


R08_SHA = "663ddf929b3687407698bef4f2c3491f09be9ca0265b78fa5f6398b182b782f1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def focus_tile(w, h, b, size, dx, dy):
    sw, sh = min(w,size), min(h,size)
    x = max(0, min(w-sw, round((b[0]+b[2]-sw)/2+dx)))
    y = max(0, min(h-sh, round((b[1]+b[3]-sh)/2+dy)))
    return (x,y,x+sw,y+sh)


def prepare(round08, dest, model, device):
    blend = round08/"blend"
    r = read(blend/"blend_manifest.json")
    source = round08/"data_pack"
    photos = read(source/"review_frames.json")
    val_native = read(source/"field_validation_frames.json")
    legacy_test = read(blend/"legacy_test"/"review_frames.json")
    held = {f["sha256"] for f in photos if f["split"]=="holdout"}
    forbidden = held | {f["sha256"] for f in val_native+legacy_test}
    if any(x["split"]=="train" and x["sha256"] in forbidden for x in r):
        raise ValueError("Round08 training set overlaps validation or holdout")
    train_empty = [x for x in photos if x["split"]=="train" and x["status"]=="empty"]
    mine = []
    for f in train_empty:
        p = (source/f["packed_image"]).resolve(strict=True)
        p.relative_to(source.resolve())
        assert eval640.digest(p)==f["sha256"]
        mine.append(("field_photo",p,f["sha256"]))
    historical = []
    seen = {digest for _,_,digest in mine}
    for item in r:
        if item["split"]!="train" or not item["name"].startswith("replay_") or item["sha256"] in seen:
            continue
        orig = item["source"]
        if not orig.startswith(("old_hardneg_", "old_field_", "new_s")):
            continue
        p = blend/"images"/"train"/item["name"]
        lab = blend/"labels"/"train"/(p.stem+".txt")
        if not lab.read_text(encoding="utf-8").strip():
            historical.append(("legacy_empty",p,item["sha256"]))
            seen.add(item["sha256"])
    random.Random(20261203).shuffle(historical)
    mine.extend(historical[:112])

    dest.mkdir(parents=True,exist_ok=False)
    catalog = []
    for item in r:
        split, name = item["split"], item["name"]
        if Path(name).name!=name or split not in {"train", "val"}:
            raise ValueError("Invalid blend manifest")
        for folder, filename in (("images",name),("labels",Path(name).stem+".txt")):
            dst = dest/folder/split/filename
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(blend/folder/split/filename,dst)
        catalog.append(item)

    # Train-only backgrounds: generate fresh context around a box that is known false.
    eval640.CONFIDENCE=.30
    miners = []
    for i,(origin,p,sha) in enumerate(mine):
        if sha in forbidden or eval640.digest(p)!=sha:
            raise ValueError(f"Unexpected mining image {p.name}")
        with Image.open(p) as f:
            photo=f.convert("RGB")
        preds,_=eval640.infer(model,photo,device)
        min_score=.30 if origin=="field_photo" else .42
        centers=[]
        for b in sorted(preds,key=lambda b:-b[4]):
            if b[4]<min_score:
                continue
            cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
            if any((cx-x)**2+(cy-y)**2<74**2 for x,y in centers):
                continue
            centers.append((cx,cy))
            miners.append((origin,i,p,sha,b))
            if len(centers)==(4 if origin=="field_photo" else 2):
                break
        if (i+1)%24==0:
            print(f"Mined {i+1}/{len(mine)} known-empty source images",flush=True)

    count=Counter()
    locations=set()
    known_hashes={x["sha256"] for x in r}
    additions=[]
    source_limit=Counter()
    for origin,i,p,sha,b in sorted(miners,key=lambda t:(t[0]!="field_photo",-t[4][4],t[1])):
        if len(additions)>=108:
            break
        with Image.open(p) as f:
            img=f.convert("RGB")
        settings=((352,0,0),(448,58,-44),(512,-63,55),(608,36,67)) if origin=="field_photo" else (
            (352,0,0),(512,57,-42))
        for size,dx,dy in settings:
            if len(additions)>=108 or source_limit[i]>=(12 if origin=="field_photo" else 3):
                break
            box=focus_tile(*img.size,b,size,dx,dy)
            if (*box,i) in locations or box==(0,0,*img.size):
                continue
            locations.add((*box,i))
            name=f"r09_negative_{len(additions):04d}"
            target=dest/"images"/"train"/(name+".jpg")
            img.crop(box).save(target,quality=96,subsampling=0)
            d=eval640.digest(target)
            if d in known_hashes or d in forbidden:
                target.unlink()
                continue
            known_hashes.add(d)
            (dest/"labels"/"train"/(name+".txt")).touch(exist_ok=False)
            record=dict(split="train",name=target.name,sha256=d,source=p.name,source_sha256=sha,
                        source_scope=origin, native_crop=list(box), false_box_xyxy_conf=b)
            additions.append(record)
            source_limit[i]+=1
            count[origin]+=1
    if not additions:
        raise RuntimeError("No additional hard negatives found; refusing to present this as a new training recipe")

    (dest/"data.yaml").write_text(
        f"path: {json.dumps(dest.resolve().as_posix())}\ntrain: images/train\nval: images/val\nnames:\n  0: termite\n",
        encoding="utf-8")
    write(dest/"blend_manifest.json",catalog+additions)
    summary=dict(known_empty_sources=len(mine),hard_negatives=len(additions),
                 hard_negative_sources=dict(count), original_train=sum(x["split"]=="train" for x in r),
                 total_train=sum(x["split"]=="train" for x in catalog+additions),
                 validation=sum(x["split"]=="val" for x in r), heldout_used_for_training=False)
    write(dest/"mining_summary.json",summary)
    print(json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("round08","weights","experiment"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--device",default="0")
    args=p.parse_args()
    os.environ.setdefault("YOLO_OFFLINE","true")
    from ultralytics import YOLO
    import torch
    torch.set_num_threads(4)
    baseline=args.weights.resolve(strict=True)
    if eval640.digest(baseline)!=R08_SHA:
        raise ValueError("Expected the verified Round08 checkpoint")
    exp=args.experiment.resolve(strict=True)
    round08=args.round08.resolve(strict=True)
    data=exp/"blend"
    miner=YOLO(str(baseline))
    prepare(round08,data,miner,args.device)
    del miner
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    result=YOLO(str(baseline)).train(
        data=str(data/"data.yaml"), project=str(exp/"runs"), name="round09_hard_negative",
        device=args.device, epochs=5, patience=3, batch=12, workers=0, amp=False, imgsz=640,
        optimizer="AdamW", lr0=.000085, lrf=.20, cos_lr=True, freeze=8,
        warmup_epochs=1.0, warmup_bias_lr=0.0,
        mosaic=0.0, scale=.10, translate=.035, degrees=3,
        hsv_h=.008, hsv_s=.20, hsv_v=.22, fliplr=.5, flipud=.15,
        cls=.65, seed=44, deterministic=True, plots=True,
    )
    best=Path(result.save_dir)/"weights"/"best.pt"
    if not best.is_file():
        raise RuntimeError("Round09 did not produce best.pt")
    print(f"ROUND09_TRAIN_COMPLETE {best} {eval640.digest(best)}",flush=True)


if __name__=="__main__":
    main()
