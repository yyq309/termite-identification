# Jetson 正式服务：人员跟随联动白蚁识别

安装后，白蚁服务随 Jetson 开机启动并在后台等待，不会自动开启人员跟随，也不发任何运动指令。操作员照常在现有界面开始跟随。只有真机持续上报有效的 `FOLLOWING` 时才开启指定 Gemini335；暂停、丢失目标、停止、故障、断网或状态超时后关闭。已有告警联调的 MQTT、HTTPS 和 RTK 接口不变，导航不在此版本内。

## 一次性安装

1. 按交付消息用对应原地升级器更新现有 `termite-edge`，确认 `python3 tools/00_verify_package.py` 通过。保留私有 `config.mqtt.json` 和现有 `.venv`，不用重新装依赖。**无需先运行旧的识别程序，也不用登录 Web 配置服务。**
2. 退出之前手动开启的 `08_run_follow_auto.py`、白蚁相机测试或其他白蚁识别进程。若之前手动运行了 `07_rtk_bridge.py`，只退出这个桥接进程，**不要停止原有 RTK 串口驱动**。如桥接已由别的正式服务管理，安装时加 `--external-rtk`，不再起一份。
3. 保持机器狗待机，以现有 Jetson 用户执行：

```bash
cd ~/Desktop/termite-fixed-YUf2LX/termite-edge
python3 tools/00_verify_package.py
sudo python3 tools/09_install_follow_service.py --start
```

按提示分别输入已有 `DOG-EXAMPLE-01` 设备 MQTT 密码、单独的 HTTPS 上传密码，不回显，各确认一次。密码文件在 Jetson 本地的 `/etc/termite-follow`，仅 root 可直接读；由 systemd 提供给运行中的服务，不放进单位文件、运行参数、部署包或日志。**不要将密码粘贴到聊天或命令行。**

默认安装会启用开机自启；`--start` 表示现在也启动。仅准备下次启动、现在不运行时，可不加 `--start`。启动正式服务后，真实跟随中的白蚁事件可以创建正式告警。

默认一起管理一个 RTK **订阅桥**：ROS 2 Humble、`ROS_DOMAIN_ID=0`、只订阅 `/gps/fix_raw`，不会执行 `ros2 launch serial_rtk ...` 或重启串口。若实际 ROS 环境不同，第一次安装时指定对应的 `--ros-setup /绝对路径/setup.bash`、`--ros-domain-id`，必要时指定 `--rmw-implementation` 或 `--ros-localhost-only`。如果原 RTK 驱动没运行或没有有效定位，白蚁告警仍会上报，位置会标记不可用。

## 正式操作与验收

```bash
systemctl status termite-follow.service --no-pager
sudo journalctl -u termite-follow.service -u termite-follow-rtk.service -f
```

1. 待机、选人、配置阶段：日志显示等待 `FOLLOWING`，Gemini335 不应开启。
2. 用现有界面**实际开始跟随**：出现 `Hardware follow state=FOLLOWING` 与 `starting termite RGB capture`。保持至少 30 秒，确认没有状态过期，并确认人员跟随自身的画面与响应没有被第二路识别影响。
3. 使用白蚁仿真模型，观察 `confirmed_event=True`、`delivery=broker_puback`、`image_delivery=uploaded`。Web 检查同一条新告警的带框照片、定位和时间。若同设备已有未关闭的白蚁告警，后端目前仍会去重。
4. 用现有界面暂停、恢复和结束跟随，检查相机随状态关闭、重新打开、最终关闭。重启 Jetson 后再验证一次：无需手动运行白蚁程序，待机相机保持关闭。

若出现 `FOLLOWING status expired`，先验证真机是否持续发有效 V3 跟随状态，而不是关闭超时保护。临时需要切回手动白蚁测试时，先停止正式服务；同一时刻不要开两个白蚁相机程序：

```bash
sudo systemctl stop termite-follow.service
# 如需同时取消白蚁开机自启：
sudo systemctl disable termite-follow.service
```

停止服务不会关停人员跟随模块，也不会关闭原 RTK 串口驱动。由该服务管理的定位订阅桥会随之停止。
