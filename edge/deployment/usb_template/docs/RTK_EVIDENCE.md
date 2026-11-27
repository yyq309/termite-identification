# Jetson v4：白蚁告警定位和带框抓拍联调

模型、相机序列号和推理参数不变。不要重启已运行的 RTK 串口驱动，不要操作另一台 Gemini336L。
此前已有未关闭白蚁告警时，云端不会新建同类型告警，也不会把新的图片覆盖到旧告警上。
正式触发前由有权限人员在业务系统确认并处理旧告警。不要盲目重发。

1. 先退出旧白蚁测试程序；将 ASCII 更新器 `termite_evidence_update_20261111.py` 从 U 盘拷到 Jetson。本地当前目录进入旧版 `termite-edge`，执行 `python3 /实际路径/termite_evidence_update_20261111.py --target .`。升级前后会校验文件；保留模型、证书、`.venv`、旧输出和私有配置。
2. 在已配置好 ROS 环境、能成功执行 `ros2 topic echo /gps/fix_raw --once` 的终端，用系统 Python 运行 `python3 tools/07_rtk_bridge.py`（不要进入视觉虚拟环境）。保持该终端运行。首条有效定位会打印 `Valid GNSS fix received and cached`，不会打印坐标。默认缓存文件是 `output/rtk_fix.json`，最多保留最近 256 条定位观测；请不要外发。
3. 在另一个终端进入同一目录，执行 `source .venv/bin/activate`、`python tools/00_verify_package.py`。可先运行 `python tools/02_check_camera.py` 和 `python tools/04_run_local_test.py --max-frames 100`，它们不发送真实告警。
4. 确认云端已升级且现场可以产生真实测试记录后，运行 `python tools/06_run_live_mqtt.py --send-live-alarms --with-evidence --max-frames 100`。输入确认设备号、设备 MQTT 密码和单独的设备 HTTPS 上传密码（留空则只上报告警和定位）；不要把密码写进命令行或截图。
5. 对着白蚁仿真模型，出现确认事件后检查本次 `output/live_mqtt` 下的 `run_summary.json`、`events/.../event.json`、`annotated.jpg`。期望 `delivery=broker_puback`、`position_status=AVAILABLE`、`image_delivery=uploaded`，再从 Web 列表打开新告警，确认地图和图片都属于同一条。MQTT PUBACK 仅代表 broker 接收。

位置是确认帧附近的机器狗 GNSS 天线位置。只取拍摄时刻已收到、测量时间不晚于该帧、时间差不超过 5 秒的有效解；无解、过期或桥接未启动均不阻塞告警。照片是同一确认帧的带框 JPEG，不上传视频，也不上传原图。云端未确认创建或图片失败时，原图与带框图仍保存在 Jetson。联调工具最多尝试一个事件，不离线重放。
