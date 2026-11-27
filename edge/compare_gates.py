"""Re-evaluate simple temporal gates from evaluate_videos.py frame CSV without rerunning YOLO."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict, deque
from pathlib import Path


def presence_gate(rows: list[dict], hits: int, window: int, cooldown: float = 60) -> list[float]:
    recent: deque[bool] = deque(maxlen=window)
    fired = []
    last = None
    for row in rows:
        t = float(row["sample_sec"])
        recent.append(int(row["detection_count"]) > 0)
        if sum(recent) >= hits and (last is None or t - last >= cooldown):
            fired.append(t)
            last = t
    return fired


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    grouped = defaultdict(list)
    with args.frames.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            grouped[(row["model"], row["video"], row["label"])].append(row)
    records = []
    for (model, video, label), rows in sorted(grouped.items()):
        rows.sort(key=lambda r: int(r["frame_index"]))
        spatial = [float(r["sample_sec"]) for r in rows if r["alarm_trigger"] == "True"]
        for name, hits, window in (("spatial_3of5_60px", None, None),
                                   ("presence_3of5", 3, 5),
                                   ("presence_2of3", 2, 3)):
            fired = spatial if hits is None else presence_gate(rows, hits, window)
            records.append({"model": model, "video": video, "label": label,
                            "gate": name, "detected_frames": sum(int(r["detection_count"]) > 0 for r in rows),
                            "alarm_count": len(fired),
                            "first_alarm_sec": fired[0] if fired else ""})
    args.output.mkdir(parents=True, exist_ok=True)
    metadata_path = args.frames.parent / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    sample_fps = metadata.get("sample_fps_requested", "unknown")
    path = args.output / "gate_comparison.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    counts_by_label = {label: len({r["video"] for r in records if r["label"] == label})
                       for label in ("empty", "single", "multi")}
    positive_total = counts_by_label["single"] + counts_by_label["multi"]
    lines = ["# 多帧确认策略离线对比", "",
             f"同一批 {sample_fps} fps 抽样帧、检测阈值 {metadata.get('confidence', 'unknown')}；仅重新计算门控，不重复运行模型。",
             "presence 表示最近 N 帧中有 K 帧出现任意检测框，不要求像素位置一致。", "",
             f"| 模型 | 门控 | 空场景告警/{counts_by_label['empty']} | 单只告警/{counts_by_label['single']} | 多只告警/{counts_by_label['multi']} | 正场景告警/{positive_total} |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for model in sorted({r["model"] for r in records}):
        for gate in ("spatial_3of5_60px", "presence_3of5", "presence_2of3"):
            selected = [r for r in records if r["model"] == model and r["gate"] == gate]
            counts = {label: sum(r["alarm_count"] > 0 for r in selected if r["label"] == label)
                      for label in ("empty", "single", "multi")}
            lines.append(f"| {model} | {gate} | {counts['empty']} | {counts['single']} | "
                         f"{counts['multi']} | {counts['single'] + counts['multi']} |")
    lines += ["", "单段细节见 `gate_comparison.csv`。正视频的文件名只表示整段有模型白蚁，"
              "没有逐帧标注，故‘正场景告警’仅是片段级筛查，不是算法召回率。",
              "presence 门对移动相机可能更敏感，但也可能把持续硬负样本误报升级成报警；"
              "在未完成更多负视频和 Jetson 连续帧验证前不应直接替换正式门控。", ""]
    (args.output / "GATE_ANALYSIS.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
