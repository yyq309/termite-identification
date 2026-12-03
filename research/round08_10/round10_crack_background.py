"""Round10: mine robot-dog crack photos as termite backgrounds, never crack labels."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil

from PIL import Image

import compare_models as scoring


V7_SHA = "434967858ab516e66cc2b8a7f89fee3125461df60edc43398b691a6d0a98078f"
R09_SHA = "7ea823ec33f3a5f67bee745eaac5384fa10a3ee33f6bce4f60d906cb0990baee"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value,file,ensure_ascii=False,allow_nan=False,indent=2)
        file.write("\n")


def pack(args):
    session = args.session.resolve(strict=True)
    review = read(args.termite_review)
    session_id = re.fullmatch(r"gemini335_robot_dog_(\d{8}_\d{6}_[0-9a-f]{6})",
                              review.get("dataset", ""))
    if (review.get("complete") is not True or review.get("schema_version") != 1
            or not session_id):
        raise ValueError("Expected the existing machine-mounted termite review")
    reserved = {r["sha256"] for r in review["frames"]}
    audit = read(args.audit)
    excluded = {int(i) for i in audit["excluded_ids"]}
    if not audit.get("rationale"):
        raise ValueError("Missing documented visual split audit")
    inputs = {}
    for p in sorted((session/"裂缝").glob("*.png")):
        m = re.fullmatch(re.escape(session_id.group(1))+r"_(\d{5})_Color\.png",p.name)
        if not m:
            continue
        i = int(m.group(1))
        if i in inputs:
            raise ValueError("Duplicate source sequence")
        inputs[i] = p
    if not inputs:
        raise ValueError("No source photographs")
    rejected_refs, candidates, seen = [], {}, set()
    for i,p in inputs.items():
        h = scoring.digest(p)
        if h in reserved:
            rejected_refs.append(i)
            continue
        if i in excluded or h in seen:
            continue
        seen.add(h)
        candidates[i]=(p,h)
    # No random interleaving: widely separated acquisition blocks, with a guard band.
    # Sampling stride reduces highly similar adjacent frames within each block.
    train=[i for i in candidates if 26<=i<=115][::2]
    holdout=[int(i) for i in audit["holdout_ids"]]
    if (len(set(holdout))!=len(holdout) or any(i not in candidates or not 132<=i<=150 for i in holdout)):
        raise ValueError("Audited holdout list contains an unavailable, duplicate or ineligible photo")
    if len(train)<30 or len(holdout)<6:
        raise ValueError("Too few safe-to-use background photos after auditing")
    dest=args.output
    dest.mkdir(parents=True,exist_ok=False)
    rows = []
    for split,ids in (("train",train),("holdout",holdout)):
        for i in ids:
            p,h = candidates[i]
            target = dest / split / f"crack_field_{i:05d}.png"
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,target)
            if scoring.digest(target)!=h:
                raise ValueError("Source bytes changed during packing")
            with Image.open(target) as img:
                img.verify()
            with Image.open(target) as img:
                w,ht=img.size
            rows.append(dict(image=p.name,packed_image=target.relative_to(dest).as_posix(),
                             width=w,height=ht,group="crack_background",scene=i,split=split,
                             status="empty",boxes_xyxy=[],sha256=h))
    write(dest/"review_frames.json",rows)
    summary=dict(directory_source_images=len(inputs),exact_matches_to_termite_removed=rejected_refs,
                 all_excluded_ids=sorted(excluded),selected=dict(Counter(r["split"] for r in rows)),
                 source_review_sha256=scoring.digest(args.termite_review),
                 empty_for_termite="operator-confirmed crack-photo collection; not a crack label",
                 guard_block="00116-00131 unused; 00151 onward and near the termite capture block unused",
                 background_holdout_scope="later acquisition segment, same session; not a new acceptance campaign")
    write(dest/"background_pack_summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def center_crop(w,h,b,size,dx=0,dy=0):
    sw,sh=min(w,size),min(h,size)
    x=max(0,min(w-sw,round((b[0]+b[2]-sw)/2+dx)))
    y=max(0,min(h-sh,round((b[1]+b[3]-sh)/2+dy)))
    return x,y,x+sw,y+sh


def stage_training(args, models):
    source=args.round09/"blend"
    dest=args.experiment/"blend"
    manifest=read(source/"blend_manifest.json")
    background=read(args.pack/"review_frames.json")
    background_test={r["sha256"] for r in background if r["split"]=="holdout"}
    starting_hashes={r["sha256"] for r in manifest}
    if any(r["sha256"] in starting_hashes for r in background):
        raise ValueError("A source photo already belongs to the earlier blend")
    dest.mkdir(parents=True,exist_ok=False)
    for item in manifest:
        split,name=item["split"],item["name"]
        if split not in ("train","val") or Path(name).name!=name:
            raise ValueError("Unexpected blend manifest path")
        for folder,filename in (("images",name),("labels",Path(name).stem+".txt")):
            out=dest/folder/split/filename
            out.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/folder/split/filename,out)
    scoring.CONFIDENCE=.35
    additions=[]
    originals=[r for r in background if r["split"]=="train"]
    per_source=Counter()
    for i,r in enumerate(originals):
        if r["status"]!="empty" or r["boxes_xyxy"] or r["sha256"] in background_test:
            raise ValueError("A background image was not a confirmed training negative")
        file=(args.pack/r["packed_image"]).resolve(strict=True)
        file.relative_to(args.pack.resolve())
        if scoring.digest(file)!=r["sha256"]:
            raise ValueError("Background pack changed")
        with Image.open(file) as f:
            im=f.convert("RGB")
        preds=[]
        for role,m in models:
            found,_=scoring.infer(m,im,args.device)
            preds.extend((box,role) for box in found)
        centers=[]
        windows={}
        for b,role in sorted(preds,key=lambda p:-p[0][4]):
            cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
            if any((cx-x)**2+(cy-y)**2<85**2 for x,y in centers):
                continue
            centers.append((cx,cy))
            for size,dx,dy in ((440,0,0),(640,42,-34)):
                windows[center_crop(*im.size,b,size,dx,dy)]=(role,b)
            if len(centers)>=2:
                break
        if i%4==0:
            w,h=im.size
            cx,cy=w*(.38 if i%8 else .54),h*.37
            windows.setdefault(center_crop(w,h,(cx,cy,cx,cy),640),("generic_ground",None))
        for crop,(role,box) in windows.items():
            if per_source[r["scene"]]>=4:
                break
            # Limit the addition budget without only sampling the earliest capture segment.
            additions.append(dict(photo=r,crop=crop,role=role,box=box,source_path=file))
            per_source[r["scene"]]+=1
        if (i+1)%16==0:
            print(f"Checked {i+1}/{len(originals)} user-confirmed background photos",flush=True)

    def sample(items, maximum):
        ordered=sorted(items,key=lambda a:(a["photo"]["scene"],a["crop"]))
        if len(ordered)<=maximum:
            return ordered
        return [ordered[(k*len(ordered))//maximum] for k in range(maximum)]
    hard=sample([a for a in additions if a["box"] is not None],100)
    general=sample([a for a in additions if a["box"] is None],20)
    if not hard:
        raise RuntimeError("No hard negatives mined; do not train a nominal Round10")
    added=[]
    for n,a in enumerate(hard+general):
        name=f"r10_crack_background_{n:04d}"
        result=dest/"images"/"train"/(name+".jpg")
        with Image.open(a["source_path"]) as f:
            f.convert("RGB").crop(a["crop"]).save(result,quality=95,subsampling=0)
        sha=scoring.digest(result)
        if sha in starting_hashes or sha in background_test:
            result.unlink()
            continue
        starting_hashes.add(sha)
        (dest/"labels"/"train"/(name+".txt")).touch(exist_ok=False)
        added.append(dict(split="train",name=result.name,sha256=sha,source=a["photo"]["image"],
                          source_sha256=a["photo"]["sha256"],crop=a["crop"],miner=a["role"],box=a["box"]))
    if not any(r["box"] is not None for r in added):
        raise RuntimeError("No usable mined hard negatives after duplication checks")
    (dest/"data.yaml").write_text(
        f"path: {json.dumps(dest.resolve().as_posix())}\ntrain: images/train\nval: images/val\nnames:\n  0: termite\n",
        encoding="utf-8")
    write(dest/"blend_manifest.json",manifest+added)
    stats=dict(crack_photo_train_sources=len(originals),
               background_holdout_photos=len(background_test),
               hard_negatives=sum(a["box"] is not None for a in added),
               representative_ground=sum(a["box"] is None for a in added),
               photos_used_for_added_tiles=len({a["source"] for a in added}),
               total_train=sum(r["split"]=="train" for r in manifest+added))
    write(dest/"background_training_summary.json",stats)
    print(json.dumps(stats),flush=True)


def train(args):
    os.environ.setdefault("YOLO_OFFLINE","true")
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    for w,h in ((args.v7,V7_SHA),(args.r09,R09_SHA)):
        if scoring.digest(w)!=h:
            raise ValueError("Unexpected archived checkpoint")
    models=[("v7",YOLO(str(args.v7))),("r09",YOLO(str(args.r09)))]
    stage_training(args,models)
    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    result=YOLO(str(args.r09)).train(
        data=str(args.experiment/"blend"/"data.yaml"),
        project=str(args.experiment/"runs"),name="round10_crack_background",device=args.device,
        epochs=4,patience=3,batch=12,workers=0,amp=False,imgsz=640,
        optimizer="AdamW",lr0=.000065,lrf=.20,cos_lr=True,freeze=8,
        warmup_epochs=.8,warmup_bias_lr=0.0,mosaic=0.0,scale=.08,translate=.03,degrees=3,
        hsv_h=.008,hsv_s=.20,hsv_v=.20,fliplr=.50,flipud=.15,cls=.65,
        seed=44,deterministic=True,plots=True,
    )
    best=Path(result.save_dir)/"weights"/"best.pt"
    print(f"ROUND10_TRAIN_COMPLETE {best} {scoring.digest(best)}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    pk=sub.add_parser("pack")
    for k in ("session","termite-review","audit","output"):
        pk.add_argument("--"+k,type=Path,required=True)
    tr=sub.add_parser("train")
    for k in ("pack","round09","experiment","v7","r09"):
        tr.add_argument("--"+k,type=Path,required=True)
    tr.add_argument("--device",default="0")
    a=p.parse_args()
    if a.mode=="pack":
        pack(a)
    else:
        train(a)


if __name__=="__main__":
    main()
