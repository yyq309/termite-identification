# 白蚁模型说明

## 当前候选

文件为 models/candidates/termite_detect_round05_new_scenes.pt。
SHA-256 为 434967858ab516e66cc2b8a7f89fee3125461df60edc43398b691a6d0a98078f。
Round05 是 Gemini335 与 Jetson 联调使用的 YOLOv8m 检测候选，不是最终验收模型。
常用推理为全图加 640 切片、重叠 0.25、NMS IoU 0.50、置信度 0.65。
训练使用 RTX 4090，现场不依赖 4090 在线推理。

## Round15 P2 小目标试跑候选

文件为 models/candidates/termite_detect_round15_p2.pt，SHA-256 为 71b0870235c6440c9a765f09e3ce8957d6bd384bd6bdf56a98fef930703a7647。
本模型新增 P2 小目标分支，有四个检测尺度。与现场 V7 是不同权重，不建议直接替换线上模型。
同参数下，15 张实拍留出图的目标命中为 4/16（V7：5/16），误框为 10（V7：18）。
仅用于静态照片试跑；[拉取和试跑方法](../research/round15/README.md)。

## Round07 高机位实验候选

文件为 models/candidates/termite_round07_highmount_candidate.pt。
SHA-256 为 aaa073491c7beadac4fd9ea063a037f9d2d954f7a7e50defd7c67f5ee863bf57。
以 Round05 为起点，使用 33 张人工复核的 Gemini335 高机位静态照片和历史训练样本微调。
同一推理参数下，旧场景独立测试仍命中 15/19 个目标，空景误检由 1/6 变为 0/6。
在已用于训练的高机位照片上，命中数仍为 6/33，出现误检的空景仍为 4/11。
高机位没有独立测试结果。**仅供离线实验，不替换当前机器狗权重。**
训练、评估口径及明细汇总见 [Round07 实验](../research/round07/README.md)。

## 对照权重

候选目录中的 Round04 是校园实拍适配对照，Round03 是较早的困难负样本候选。
候选通过 Git LFS 保存；摘要和大小见 MODEL_MANIFEST.json。
原先已入库的 models/termite_detect_yolov8m.pt 与 models/termite_binary_yolov8m.pt 分别是检测与分类基线，不应混作 Round05。
本次不重新发布 Round02 大型训练检查点、冗余优化器状态或未经 Jetson 验证的 TensorRT engine。

## 实验边界

校园数据是实际环境中摆放的仿真白蚁，不证明活体表现。
同背景的空景、单只与多只照片按场景隔离，不能把每张图都视作一个独立场景。

新场景隔离测试共 16 张图、19 个目标。Round05 在置信度 0.65、匹配 IoU 0.30 下得到：
TP 15、FP 2、FN 4，精确率 88.24%，召回率 78.95%。
这项小样本结果不能外推为整个校园的总体精度。
混有训练场景的 61 张可计分图上，92.75% 精确率和 83.12% 召回率不是独立泛化成绩。

草地第 3 组人工复核 66 帧、46 个目标框，在阈值 0.65、匹配 IoU 0.50 下，
Round04 与 Round05 均没有正确命中。不能只靠降低阈值或“视频出现过框”宣称识别正确。
离线抽帧频率不是 Jetson 的在线帧率；多点告警和双相机并行性能须现场验证。

## 安全使用

只加载可信来源的 PyTorch 权重，下载后先校验摘要。
未经独立验证不要替换验收模型。ONNX 或 TensorRT 需在目标设备另行导出和回归，
不能直接把 4090 生成的 engine 当作 Jetson 制品。
