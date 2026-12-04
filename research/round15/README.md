# Round15 P2 小目标模型 · Jetson 离线试跑

这是新训练的 YOLOv8m-P2 权重，新增步幅为 4 的检测分支。**它不是 V7，也不要覆盖当前使用的 V7。** 本目录的脚本只读取本地静态照片，不打开相机、不发告警、不连接 MQTT，也不安装或停止服务。

## 另一台电脑拉取

需要安装 Git LFS。如果已有仓库，在仓库目录运行；没有则先克隆仓库并进入目录。

~~~bash
git lfs install
git pull --ff-only
git lfs pull --include="models/candidates/termite_detect_round15_p2.pt"
~~~

从 GitHub 仓库拉取后，把下面两个文件拷到 Jetson **同一个新目录**：

| 文件 | 用途 |
| --- | --- |
| `models/candidates/termite_detect_round15_p2.pt` | 新 P2 权重，54,334,407 字节。大小只有百余字节说明还未下载 LFS 对象。 |
| `research/round15/run_p2_trial.py` | 单张照片试跑脚本，启动时自动核对权重 SHA-256。 |

## Jetson 上试一张

进入新目录并激活原白蚁程序能正常运行的 Python 虚拟环境。用 Gemini335 采集的原图，不要传入已经画红框的图片。替换下面的示例路径：

~~~bash
python run_p2_trial.py --image /path/to/original.png
~~~

默认使用 GPU 0；可加 `--device cpu` 做加载检查。输出目录由终端打印，包含原图、带框图和 `result.json`。不需要移动线上模型或更改任何设备配置。

## 已知表现

固定 640 切片、0.65 置信度，按 IoU ≥ 0.50 一对一匹配：在 15 张机器狗实拍留出图上，本候选命中 **4/16**、误框 **10**；V7 为 **5/16**、误框 **18**。这版误框减少，但漏检没有改善，不建议直接替换线上 V7。已做离线加载与照片推理，Jetson 的现场耗时和识别结果仍需上机确认。原图、标签和设备配置不在仓库中。
