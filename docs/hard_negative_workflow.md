# 白蚁识别难负样本优化闭环

这套流程用于解决“螺帽、螺丝、碎石、反光、其他昆虫被识别成白蚁”的问题。原模型不覆盖，先保存在 `models/baseline/`；新模型作为候选版本输出，人工确认后再替换部署权重。

## 目录建议

```text
data/hard_negative_pool/
  01_ant/
  02_other_insects/
  03_metal_and_gravel/
  04_building_wall/
  05_concrete/
  06_tower_scene/
  07_corrosion/
  08_ground_fod/
  09_soil_mud/
  10_wood_debris/
  11_reflection_shadow/
  12_school_scene/
  13_field_negative/
```

所有负样本都必须是不含白蚁的图片。YOLO 检测训练中，这些图片对应空的 `.txt` 标签文件。

## 1. 扫描负样本池

```bash
python src/termite_hard_negative/scan_negative_pool.py \
  --detector-weights models/termite_detect_yolov8m.pt \
  --binary-weights models/termite_binary_yolov8m.pt \
  --source data/hard_negative_pool \
  --out reports/hard_negative/round01_scan \
  --det-conf 0.10 --tile 640 --overlap 0.25 --device 0 \
  --save-annotated --save-crops
```

主要输出：

- `predictions.csv`：所有负样本的模型反应。
- `hard_negative_candidates.csv`：发生误报的候选难负样本。
- `false_positive_boxes.csv`：误报框坐标和裁剪图。
- `annotated/`：误报可视化图。

## 2. 汇总误报报告

```bash
python src/termite_hard_negative/build_fp_report.py \
  --predictions reports/hard_negative/round01_scan/predictions.csv \
  --out reports/hard_negative/round01_false_alarm_report.csv
```

先看哪些类别误报最高，再决定下一批补拍或下载哪些负样本。

## 3. 构建增量训练集

```bash
python src/termite_hard_negative/build_hard_negative_set.py \
  --base-data data/termite_detect/data.yaml \
  --candidates-csv reports/hard_negative/round01_scan/hard_negative_candidates.csv \
  --negative-dir data/hard_negative_pool/13_field_negative \
  --out data/termite_detect_hard_round01 \
  --repeat-hard 30 --include-non-fired
```

`repeat-hard` 用于在首批真实误报图片较少时提高 hard negative 权重。正式数据量起来后，把这个值降到 1-5。

## 4. 4090 微调

```bash
/root/termite/python/bin/python src/termite_detect/finetune.py \
  --weights models/baseline/termite_detect_yolov8m_baseline.pt \
  --data data/termite_detect_hard_round01/data.yaml \
  --epochs 20 --imgsz 768 --batch 16 --lr0 0.0005 \
  --device 1 --workers 0 --patience 10 \
  --name termite_detect_hard_round01
```

## 5. 回测误报

```bash
python src/termite_hard_negative/evaluate_false_alarm.py \
  --weights runs/detect/termite_detect_hard_round01/weights/best.pt \
  --neg-dir data/hard_negative_pool \
  --out reports/hard_negative/round01_eval_after.csv \
  --device 0
```

部署前需要同时看两件事：负样本误报率下降，真实白蚁照片召回没有明显下降。
