# Gemini 335 难负样本优化结果

日期：2026-09-03

## 本轮目标

针对 Gemini 335 室内测试中出现的螺帽/螺丝误报，按 `termite_hard_negative_optimization_plan.md` 做一个小闭环：新增真实难负样本，低学习率微调检测模型，并回测 8/9 原图。

## 新增数据

本轮新增 23 张真实负样本，均不含白蚁：

- 13 张螺帽、螺丝、地砖缝、反光裁剪块：`data/hard_negative_pool/03_metal_and_gravel/gemini335_nut_screw_fp_round01`
- 6 张更大的 SAHI 上下文负样本：`data/hard_negative_pool/03_metal_and_gravel/gemini335_context_tiles_round02`
- 4 张无白蚁标定整图：`data/hard_negative_pool/13_field_negative/gemini335_scale_no_termite_round01`

训练集构建时使用空 YOLO label 表示“没有白蚁”。round02 中 23 张负样本按 45 倍权重展开：

- train：2500 张原正样本 + 828 张 hard negative
- val：400 张原正样本 + 207 张 hard negative

## 训练记录

服务器：`ssh 4090`，项目目录 `/root/termite`

baseline 备份：

- `models/baseline/termite_detect_yolov8m_baseline.pt`
- `models/baseline/termite_binary_yolov8m_baseline.pt`

round01：

- 输出：`runs/detect/termite_detect_hard_round01_gemini335_640e10_gpu0/weights/best.pt`
- 实际完成 6 epoch 后停止
- 最佳记录：P=0.714，R=0.772，mAP50=0.775，mAP50-95=0.504

round02：

- 输出：`runs/detect/termite_detect_hard_round02_context_640e5_gpu0/weights/best.pt`
- 完成 1 epoch 后停止
- 记录：P=0.756，R=0.693，mAP50=0.763，mAP50-95=0.482
- 这版是误报专项候选，不建议直接替换正式部署模型。

候选权重：

- 服务器：`/root/termite/models/candidates/termite_detect_hardneg_gemini335_round02.pt`
- 本地：`models/candidates/termite_detect_hardneg_gemini335_round02.pt`

## 回测结论

优化前，17 张首批纯负样本中 6 张触发误报，共 70 个误报框，FAR=35.29%，FPPI=4.12。

round01 后：

- 螺帽/螺丝小裁剪块：13 张从 2 张误报降到 0 张
- 无白蚁标定整图：误报框从 68 个降到 34 个
- 8/9 原图在 conf=0.75 下仍各有 2 个框，螺帽误报仍存在

round02 后：

- 8/9 原图在 conf=0.75 下都从 2 个框降到 1 个框，剩下的框是白蚁本体
- 12 张白蚁图在 conf=0.55 下 11/12 有检出
- 12 张白蚁图在 conf=0.45 下 12/12 有检出，但 8 图出现一个低置信非白蚁框

因此当前建议：

- 临时测试使用 round02 候选模型，SAHI `conf=0.55`
- 不要把 `conf` 直接降到 0.45，除非后面接二分类 gate 或时间连续确认
- 继续采集真实负样本，尤其是铁塔现场的螺栓、垫片、碎石、地砖/水泥缝、反光、泥点、其他昆虫
