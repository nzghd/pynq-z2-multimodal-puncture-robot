PYNQ-Z2 USB 红外相机 → Fast-v3 分割 → HDMI 屏幕
2026-10-18

文件位置
本地：F:\projects\静脉分割\pynq_hdmi_20261018
板端目标目录：/home/xilinx/jupyter_notebooks/HDMI_Display_Test/

实现
fast_v3_core.py 是 jetson_display_20261012 的原始副本；适配和优化集中在 pynq_vision.py。
强制 CPU 后端：保留 CLAHE、Black-hat、Frangi、骨架、候选与跟踪。
新增等价的连通区域查表过滤，避免对每个区域都扫描整幅图。
默认 turbo 算法尺寸 128×128；fast 为 160×160；detail 为原来的 256×256。缩放时同步调整像素阈值。
快速模式还减少候选点评估；它会损失一些细线细节，与 detail 输出不完全相同。
USB 相机请求 MJPG、640×480、5 FPS，实际接受参数由相机决定；程序记录实际值。
独立采集线程持续抓取；即使相机不接受低帧率，也跳过多余 JPEG 解码，只处理最新帧。
原来的灰底绿色分割和右侧跟踪视图绘制成 1024×600，再送入已验证的 49 MHz HDMI 通路。
不使用 Jetson 专用 CSI、CUDA 或桌面窗口。当前只有图像显示，没有电机控制和触摸操作。

接线
相机 USB → PYNQ USB HOST。
PYNQ HDMI OUT → 微雪 7inch HDMI LCD (C) 的 HDMI。
屏幕 USB 提供供电和触摸数据；仍接电脑时触摸仍作用于电脑。
电脑网线 → PYNQ（访问 Jupyter）；调试 USB 为 COM12 / 115200。

启动
先结束其它占用相机或 HDMI 的程序。
在 Jupyter 打开 PYNQ_Fast_v3_HDMI.ipynb，运行检查单元；再把 RUN_VISION 改为 True 并运行启动单元。
默认显示 300 秒，DURATION_SECONDS 可设置为 1～3600，PROFILE 可设置 turbo / fast / detail。
状态单元显示日志和最近保存的快照；屏幕上持续显示实时处理画面。
停止单元只停止本 Notebook 启动的进程，不会关闭其它 Jupyter 或 Python 程序。

板端终端仅检查相机和算法，不启动 HDMI：
sudo sh /home/xilinx/jupyter_notebooks/HDMI_Display_Test/start_vision.sh --check --frames 12 --seconds 90

板端终端启动屏幕预览：
sudo sh /home/xilinx/jupyter_notebooks/HDMI_Display_Test/start_vision.sh --display --profile turbo --device /dev/video0 --seconds 300

前提
依赖板上已有的 OpenCV、NumPy、PYNQ，以及同目录 native_waveshare 私有视频后端。
start_vision.sh 会加载 XRT 环境；pynq_vision.py 只复用已加载的 base，不会自动重新下载 FPGA。
这是对已完成的微雪屏显示工程的增量包，不能单独替代 FPGA/base 和 native_waveshare。
若 base 未加载或私有后端缺失，会报错停止。不要为了显示而直接覆盖正在运行的外设设计。

记录与异常
vision_status.json：状态、帧数、亮度、分割耗时、处理 FPS、二维候选坐标。
fps 为最近最多 15 个已显示/处理帧的实际更新率；average_fps_including_startup 含启动等待，不能混作稳定帧率。
vision_preview.jpg：最近一次 1024×600 界面快照。
vision_raw.jpg：最近一次原始相机帧。
相机失败或图像超过 5 秒未更新时停止，目标状态置为无效；程序结束释放 HDMI，黑屏为预期现象。
画面太暗或对比度过低时提示检查红外补光；普通可见光明亮不一定足够。
图像中心未经过机构标定，跟踪状态不能用作进针许可。

本次验证进度
已在板上确认 OpenCV 4.5.4、NumPy 1.21.5、PYNQ Python 3.10。
已识别 Microdia LRCP G720P（USB 0c45:1915），生成 /dev/video0 与 /dev/video1。
所有运行文件已上传并校验；本地 common_env 通过三种尺寸配置、空白帧、ROI/输出尺寸、24 组连通区域过滤一致性及 Notebook 格式/语法检查。
已在 PYNQ 完成 USB 相机连续 12 帧分割；原版实际约 0.58 FPS。
原版实时 HDMI 分割界面已获用户现场确认：“看到了，画面会更新”。
用户反馈速度慢后，进行了同一张真实相机帧的板上 CPU 基准比较（每组 3 次的中位数，含处理与绘图，不含采集/HDMI）：
  原版 256：1357 ms；仅查表优化 256：934 ms；fast 160：441 ms；turbo 128：367 ms。
turbo 实际相机/HDMI 预览已连续运行超过 60 帧，近期更新率约 1.89～1.98 FPS；比原版约 0.54 FPS 提升约 3～4 倍。
实际帧率随图像内容改变；这仍不是视频级流畅度。现场原版界面已确认可见，快速版由连续运行日志验证。
当前画面偏暗，且主要是背景纹理；显示与处理跑通不代表已经获得可靠血管分割。
