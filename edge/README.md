# 白蚁识别边缘端源码归档

日期 2026-11-27。收录本地最新源码，不仅是 11 月 12 日的 v7 冻结文件，包含其后的签名模型更新实现。
该同步不意味着又训练了模型，也不会自动改动任何设备。

## 目录

- termite_edge：Gemini335 彩色流、全图和切片 YOLO、3/5 多帧确认、RTK 时间对齐、图片与 MQTT、人员跟随、多点 findingId、签名模型更新。
- tests：核心离线测试。
- deployment/usb_template/tools 与 tests：相机检查、有限现场测试、RTK 订阅桥、跟随常驻进程、systemd 安装器与部署测试。
- deployment/build_model_release.py：生成 Web 模型发布 ZIP；签名和设备授权需配套后端。
- evaluate_videos.py 与草地审核工具：离线诊断，不自动上报告警。

公开副本采用 DOG-EXAMPLE-01、GEMINI335_SERIAL、mqtt.example.com、robot.example.com 和空白 CA 指纹占位。
SOURCE_MANIFEST.json 记录脱敏前后 SHA-256，便于比对。真实配置、签名私钥、证书、现场图像和完整 USB 历史包不在仓库。
不要跳过 TLS、签名或完整性校验来启动公开样例。

## 运行规则

常驻进程只读真实 V3 跟随状态，有效 FOLLOWING 才开启指定相机。
收到开始命令或 ACK、准备任务、选人、配置阶段均不开启白蚁取帧。
暂停、丢失目标、结束、断线或状态过期时释放相机，不发送运动命令。
导航执行状态尚未接入。

多点分组由设备生成 findingId，后端按设备与 ID 去重。不同发现可以同时存在未关闭告警；
各自保留首次确认帧、当时机器狗位置和带框照片。没有配套后端时该规则不会自动生效。
距离与间隔是待实地校准参数，不能等同于精确定位白蚁。

签名模型更新在任务间隙激活。公钥和设备上传密码由管理员单独配置。
代码归档和签名校验不等同于模型通过活体或现场验收。

## 离线测试

从仓库根目录开始：

```bash
python -m pip install numpy Pillow paho-mqtt
cd edge
python -m unittest discover -s tests -v
PYTHONPATH=".:deployment/usb_template" python -m unittest discover -s deployment/usb_template/tests -v
```

Jetson 上沿用已经核对的 CUDA PyTorch、torchvision、OpenCV 和 Orbbec SDK，不要直接升级已工作的硬件依赖栈。

## 组装目录

从仓库根目录执行，仅生成本地文件，不连接设备、MQTT 或云端：

```bash
python scripts/build_jetson_source_bundle.py --output /tmp/termite-edge --ca /path/to/your-mqtt-ca.crt
```

输出目录必须不存在。组装器复制当前 Round05 为 models/termite.pt 并生成 SHA256SUMS。
公开样例仍有占位配置；管理员需配置真实设备参数、域名和 CA 指纹，再构建完整性清单和做现场回归。
不要提交修改后的私有配置。

deployment/usb_template/docs 和 START_HERE.txt 保留各轮历史说明。
其中“已上线”“待上线”和版本号以原文日期为准，不证明当前任意设备的状态。
