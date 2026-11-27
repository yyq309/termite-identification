# Round04 校园实拍适配试验归档（2026-09-07）

## 结论

Round04 校园实拍适配试验通过本轮候选门槛，已保存为候选模型，但不替换当前部署模型。推荐默认采用 640 切片、overlap 0.25、IoU 0.50、置信度 0.45；若现场更重视不漏检，可试用 0.35，并继续观察误报。

候选权重：

- 服务器：`/root/termite/models/candidates/termite_detect_round04_field_pilot.pt`
- 本地：`E:\蚂蚁\termite identification\models\candidates\termite_detect_round04_field_pilot.pt`
- SHA-256：`33bbcb7b4aecffa861b39c654768caf474e4f15bfcb6b52f5cbf40707a7084e4`

本轮是 20 个校园场景上的小样本试验，其中只有 4 个场景作为 Round04 训练隔离测试集。因此可以证明这次适配方向有效，但不能据此宣称已达到生产级泛化。

## 数据与标注

原始 Gemini335 实拍集共 60 张，组成 20 组三联场景：每组分别为空场景、单只白蚁、多只白蚁。40 张正样本经两轮人工复核后共标注 74 个目标框；20 张空场景按负样本处理。

固定场景划分：

- train：2、3、4、7、8、10、11、12、13、16、17、18（12 个场景）
- val：5、6、15、20（4 个场景）
- test：1、9、14、19（4 个场景）

训练集还包含原始检测集的 2500 张训练图与 391 张唯一困难负样本；验证集包含原始 400 张验证图、98 张唯一困难负样本以及 4 组三联场景。构建后计数为 train 3462、val 510、test 12。

构建器按唯一源图先划分、后重复，仅重复训练集。对 3984 条 manifest 做 SHA-256 与场景检查，跨 split 图像哈希重复数为 0，跨 split 实拍场景数为 0。修复了旧版困难负样本构建器“重复后再随机划分”造成的 train/val 泄漏。

## 初始化与训练

同协议实拍筛选后选用 Round02 的 stripped `best.pt` 初始化。Round03 在实拍正样本上召回明显偏低，不作为初始化模型。

主要训练参数：YOLOv8m、640、batch 8、AdamW、初始学习率 0.00015、最多 20 epoch、patience 6；mosaic 0.2、最后 5 轮关闭 mosaic、scale 0.25、translate 0.05、HSV 轻量增强、degrees 5。训练在第 18 轮早停，最佳检查点来自第 12 轮。

最佳轮混合验证指标：Precision 0.718、Recall 0.768、mAP50 0.775、mAP50-95 0.518。

## Round04 隔离测试结果

测试集为 4 个未进入 Round04 train/val 的实拍场景，共 12 张图、16 个白蚁目标。目标匹配 IoU 阈值为 0.30，与项目既有 `eval_sliced.py` 一致。

640 切片结果：

| conf | Round02 Recall / Precision | Round04 Recall / Precision | Round02 TP/FP/FN | Round04 TP/FP/FN |
|---:|---:|---:|---:|---:|
| 0.35 | 37.5% / 27.3% | 81.2% / 72.2% | 6/16/10 | 13/5/3 |
| 0.45 | 25.0% / 30.8% | 75.0% / 75.0% | 4/9/12 | 12/4/4 |
| 0.55 | 25.0% / 40.0% | 50.0% / 66.7% | 4/6/12 | 8/4/8 |
| 0.65 | 18.7% / 42.9% | 37.5% / 66.7% | 3/4/13 | 6/3/10 |
| 0.75 | 6.2% / 33.3% | 12.5% / 100.0% | 1/2/15 | 2/0/14 |

默认建议 0.45：相对 Round02，Recall 从 25.0% 提升到 75.0%，Precision 从 30.8% 提升到 75.0%，同时 FP 从 9 降到 4。0.35 可获得 81.2% Recall，但 FP 增至 5。

## 防退化检查

### 原始白蚁验证集

在原始 400 张、1819 个实例的 validation split 上：

| model | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Round02 | 0.725 | 0.763 | 0.778 | 0.513 |
| Round04 | 0.722 | 0.767 | 0.778 | 0.521 |

原始域检测能力整体持平，mAP50-95 略升，未发现明显灾难性遗忘。

### 489 张困难负样本池

| conf | Round02 FAR / FPPI | Round04 FAR / FPPI |
|---:|---:|---:|
| 0.45 | 7.98% / 0.096 | 4.29% / 0.057 |
| 0.55 | 4.50% / 0.051 | 2.86% / 0.031 |
| 0.75 | 0.82% / 0.0082 | 0.61% / 0.0061 |

Round04 在三个阈值上均降低了相对 Round02 的困难负样本误报；但 Round03 的负样本抑制仍更强，因此后续扩充真实正样本时应继续混入多样、去重的困难负样本。

## 产物与复现位置

- 服务器训练目录：`/root/termite/runs/detect/termite_detect_round04_field_pilot_640e20_gpu1`
- 服务器数据集：`/root/termite/data/termite_detect_round04_field_pilot`
- 服务器报告：`/root/termite/reports/field_eval/round04_20260907_work`
- 本地完整工作记录：`E:\机器狗\Gemini335模型测试_20260903\results\round04_20260907_work`
- 标注 JSON：本地工作记录中的 `field_annotations_round04.json`
- 标注可视化：本地工作记录中的 `qa` 目录
- 数据 manifest：本地工作记录中的 `dataset_manifest.csv`
- 训练参数/曲线原始值：本地工作记录中的 `training_args.yaml` 与 `training_results.csv`
- 阈值原始日志及汇总：本地工作记录中的 `heldout_thresholds` 与 `heldout_threshold_summary.csv`

## 限制与下一轮门槛

1. Round04 的严格测试集只有 4 个场景、16 个目标，置信区间很宽；而且这 60 张图此前参与过模型诊断，不能视为最终盲测集。
2. 仿真白蚁外观与真实白蚁仍可能存在域差异；本轮只证明对当前仿真模型和校园背景有效。
3. 下一轮应另外采集至少 30–50 个全新场景，保持整组三联且不进入训练；在这批盲测场景上重新确认 0.35/0.45 阈值。
4. 在新盲测通过前，不替换线上/机器人当前部署权重；Round04 仅作为候选。
