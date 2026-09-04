# 白蚁识别模型 Round03 开源负样本训练归档

归档日期：2026-09-04

## 1. 本轮目标

针对 Gemini 335 实拍图中螺帽、螺丝、石子、反光及其他昆虫可能被误识别为白蚁的问题，引入开源负样本，在 RTX 4090 服务器上继续微调检测模型，并与 Round02 在同一负样本池上进行对比。

## 2. 新增数据

本轮新增 466 张无白蚁负样本或视觉干扰样本，完整来源和许可信息见：

- `reports/hard_negative/round03_openneg/open_negatives_manifest.csv`

| 类别 | 数量 |
| --- | ---: |
| 其他非白蚁昆虫 | 150 |
| 石子/卵石 | 120 |
| 混凝土裂缝与无裂缝表面 | 160 |
| 阴影 | 20 |
| 阳光反射 | 16 |
| 合计 | 466 |

主要公开来源：

- Pebble Dataset：https://github.com/jeffThompson/Pebble-Dataset
- iNaturalist API：https://api.inaturalist.org/v1/observations
- Wikimedia Commons API：https://commons.wikimedia.org/w/api.php
- Mendeley Concrete Crack Images for Classification：https://data.mendeley.com/datasets/5y9wdsg2zt/2

数据下载脚本：`src/termite_hard_negative/fetch_open_negatives.py`

本地原始数据目录：`data/hard_negative_pool/open_negatives_round03`

## 3. 训练集构建

- 基础正样本：训练集 2500 张，验证集 400 张。
- 硬负样本：489 张唯一图片，包含既有 Gemini 335 实拍负样本和本轮公开负样本。
- 硬负样本重复采样：6 次。
- 展开后硬负样本：训练 2347 张，验证 587 张。
- 随机种子：43。
- 训练数据配置：服务器 `/root/termite/data/termite_detect_hard_round03_openneg/data.yaml`。

## 4. 训练配置

- 初始化权重：`termite_detect_hardneg_gemini335_round02.pt`
- 模型任务：单类白蚁目标检测
- 输入尺寸：640 x 640
- Epoch：8
- Batch：8
- 优化器：AdamW
- 初始学习率：0.00025
- GPU：RTX 4090，训练时映射为 `CUDA_VISIBLE_DEVICES=1`
- 训练耗时：约 23.2 分钟

完整参数见 `reports/hard_negative/round03_openneg/training_args.yaml`。

## 5. 模型指标

第 5 个 Epoch 的综合验证指标最佳：

| Precision | Recall | mAP50 | mAP50-95 |
| ---: | ---: | ---: | ---: |
| 0.7396 | 0.7482 | 0.7790 | 0.5128 |

完整曲线数据见 `reports/hard_negative/round03_openneg/training_results.csv`。

## 6. 负样本误报对比

Round02 与 Round03 均在同一批 489 张负样本上评估。

| 置信度阈值 | Round02 误报图片率 | Round03 误报图片率 | 相对变化 |
| ---: | ---: | ---: | ---: |
| 0.45 | 8.0%（39/489） | 2.5%（12/489） | 降低 69.2% |
| 0.55 | 4.5%（22/489） | 1.4%（7/489） | 降低 68.2% |
| 0.75 | 0.8%（4/489） | 0.2%（1/489） | 降低 75.0% |

原始评估文件：

- `reports/hard_negative/round03_openneg/round02_on_round03_pool_false_alarm_sweep.csv`
- `reports/hard_negative/round03_openneg/round03_openneg_false_alarm_sweep.csv`

## 7. Gemini 335 实拍复测

测试目录：`E:\机器狗\Gemini335模型测试_20260903\03_termite_individual`

结果目录：

- `E:\机器狗\Gemini335模型测试_20260903\results\gemini335_round03_conf55`
- `E:\机器狗\Gemini335模型测试_20260903\results\gemini335_round03_conf75`

重点复核结果：

- `8_Color.png`：`conf=0.75` 时只保留白蚁框，螺帽未被框出。
- `9_Color.png`：`conf=0.75` 时只保留白蚁框；`conf=0.55` 时仍有两个金属小件误报。
- 当前建议巡检报警阈值为 `conf=0.75`。
- `conf=0.55` 可用于离线候选采集，不宜直接触发现场报警。

注意：12 张实拍图数量仍太少，不能作为最终泛化结论。下一阶段需要采集铁塔周边真实环境中的连续视频与纯负样本，并按不同光线、距离、运动模糊、遮挡和地面材质分层验证。

## 8. 模型位置

本地：

`E:\蚂蚁\termite identification\models\candidates\termite_detect_hardneg_openneg_round03.pt`

4090 服务器：

`/root/termite/models/candidates/termite_detect_hardneg_openneg_round03.pt`

SHA-256 校验值记录在同目录的 `SHA256SUMS.txt` 中。

## 9. 当前结论与后续入口

Round03 已明显降低公开负样本和既有实拍负样本上的误报，且在 `conf=0.75` 时解决了当前第 8、9 张图中的螺帽误报。模型仍处于工程验证阶段，下一轮应优先补充 Gemini 335 在 20-30 cm 高度拍摄的螺帽、螺丝、垫片、石子、枯叶、其他昆虫、强反光和运动模糊纯负样本，并增加连续 2-3 帧确认逻辑。
