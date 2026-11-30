# Round07：高机位静态照片实验（2026-11-30）

**未部署。当前机器狗仍用 Round05。** 本轮处理 Gemini335 拍摄的单张照片，不依赖视频跟踪，也不把静态检测结果当作实际告警成绩。照片中使用仿真白蚁，结果不代表活体表现。

## 数据与训练

- 11 组人工复核照片（有白蚁 22 张、空景 11 张，共 33 个框）全部用于训练，包括 Round06 原先留出的 9 张；保留 223 张切片，其中 150 张有目标、10 张是旧检测误框附近的困难负样本切片。跨切片边界而无法完整标注的目标不当作背景。
- 混入 512 张去重后的历史训练样本，优先保留 72 张历史 Gemini 实拍。519 张历史验证图用于模型选择；16 张历史测试图（19 个框、6 张空景）未参与训练或模型选择。对三份数据做了文件哈希交叉检查。
- 以 Round05 初始化，在 RTX 4090 上低学习率微调，冻结前 8 层。训练日志中的逐轮指标见 [training_results.csv](training_results.csv)；该日志是历史验证集，不是下表的切片测试集。

## 与 Round05 的同条件对照

整图加 640 像素切片，重叠 25%，置信度 0.65，片内 NMS IoU 0.70，合并 NMS IoU 0.50。按原图坐标一对一匹配，匹配 IoU 至少 0.50。

| 数据 | 权重 | 命中 | 误检框 | 漏检 | 出现误检的空景 |
| --- | --- | ---: | ---: | ---: | ---: |
| 旧场景独立测试（16 张） | Round05 | 15/19 | 2 | 4 | 1/6 |
| 旧场景独立测试（16 张） | Round07 | 15/19 | 1 | 4 | 0/6 |
| 高机位训练照片复测（33 张） | Round05 | 6/33 | 14 | 27 | 4/11 |
| 高机位训练照片复测（33 张） | Round07 | 6/33 | 17 | 27 | 4/11 |

高机位复测不是独立测试。此口径下目标命中没有提升，误检框反而多了 3 个。应先用未参加训练的新照片做独立验证，再讨论 Jetson 替换。

## 复现入口

公开仓库不包含原图、标注、预测与定位明细，也不包含服务器配置。以下从仓库根目录运行，示例输入目录需替换为有权限的本地数据。包内的用户复核 JSON、对应复核图清单 JS 以及旧模型预测 JSON 必须属于同一批原图。运行时依赖见仓库根目录 requirements.txt。

~~~bash
python research/round07/prepare_round06.py pack --all-train \
  --images data/private-photos --review data/private/review.json \
  --manifest data/private/review_manifest.js --predictions data/private/predictions.json \
  --output data/round07-pack
python research/round07/prepare_round06.py blend --pack data/round07-pack \
  --historical data/round05 --output data/round07-blend --prefer-field-replay \
  --replay-positive 320 --replay-negative 192
python research/round07/train_round07.py --data data/round07-blend/data.yaml \
  --weights models/candidates/termite_detect_round05_new_scenes.pt \
  --project runs/round07 --device 0
python research/round07/compare_models.py --pack data/round07-blend/legacy_test \
  --baseline models/candidates/termite_detect_round05_new_scenes.pt \
  --candidate models/candidates/termite_round07_highmount_candidate.pt \
  --device 0 --output runs/round07/legacy_ab.json
~~~

复测训练图时，改用本轮训练照片包作为输入，加上 `--training-diagnostic` 并写入不同的 JSON。程序会将结果标为非独立评估。候选权重通过 Git LFS 下载，使用仓库的模型校验脚本核对 SHA-256 后再加载。
