# 多模态静脉穿刺机器人源码

仓库保留 2026 FPGA 创新设计竞赛的 PYNQ-Z2（Zynq-7020）工程，并新增独立的 [Jetson Orin Nano 双相机视觉程序](jetson/README.md)。两套程序有各自的启动入口。

## Jetson 双相机视觉

随动 USB 相机观察假体管路，固定 CSI 相机观察外露针尖。程序支持分别识别、同图叠加、共面测距和带深度约束的三维距离估计。Jetson 版本独立运行，无需 FPGA，也不控制机构。

可直接下载 [单文件 Notebook](jetson/Jetson_双相机_单文件.ipynb)，或在安装 NumPy 和 OpenCV 的 Python 3.10 环境中执行以下命令。

```sh
cd jetson
python3 main.py
```

打开生成的 `01_双相机本地预览.html` 即可查看 12 个合成场景。板端已完成离线测试，实拍精度仍待标定和验证。

## 目录与版本

|目录|内容与来源|
|---|---|
|[jetson/](jetson/README.md)|Jetson 双相机程序、中文界面、合成回放、标定模板、单文件 Notebook 与测试工具|
|motor/|本次提供的《PYNQ_穿刺模块_电机控制源码.zip》，保留代码与测试，排除运行日志|
|motor/vendor/|此前联合工程使用的 Fast-v3 视觉依赖，补齐 runtime.py 的可选视觉导入|
|motor/firmware/|此前联合工程配套 robot_base.bit 与 robot_base.hwh；必须成对使用|
|vision/|2026-10-30 已交接的独立 Fast-v3 CPU 视觉与微雪 HDMI 显示版本，含 Notebook、启动脚本、后端构建脚本|
|hardware/|既有统一 FPGA 工程的 RTL、约束、Vivado/Tcl 构建脚本及 PYNQ 许可证|
|[SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)|按文件记录仓库内容与原始来源的 SHA-256。Jetson 启动和验证工具已适配相对路径，Notebook 不含历史输出。|

## PYNQ-Z2 功能

- X 直线模组横向定位，Y 直线模组进退，串口舵机调节针具角度。
- 视觉进行 CLAHE、Black-hat、Frangi、骨架提取、候选点与跟踪；PYNQ 使用 CPU 处理。
- 显示原图、静脉轮廓及目标偏差。识别输出是二维像素信息，不能直接当作机械位移或血管深度。
- 距离接口与运动保护相关代码保留在电机公共模块中。力传感已由团队确认接入，但本次提供的源码不包含独立力传感采集驱动，不将其宣称为本仓库已实现内容。

## PYNQ-Z2 使用

1. 电机源码入口、模块关系及离线测试命令见 [motor/README.md](motor/README.md)。在 motor 目录运行测试；本次整理未执行 Python 或实物动作。
2. 独立视觉见 [vision/README_Fast_v3_分割显示.txt](vision/README_Fast_v3_分割显示.txt) 及 [显示说明](vision/PYNQ显示使用说明_给队友_20261030.md)。部署到板端 HDMI_Display_Test 目录，通过 PYNQ_Fast_v3_HDMI.ipynb 使用。
3. 视觉依赖板端 OpenCV、NumPy、PYNQ 和 XRT 环境。电机界面另需 Jupyter / ipywidgets。既有板端参考环境为 PYNQ 3.1.1、Python 3.10、OpenCV 4.5.4、NumPy 1.21.5；不建议直接覆盖板端系统依赖。
4. 微雪 1024×600 显示需要匹配的 native_waveshare 后端；本仓库提供 build_waveshare_backend.py，在板端按原说明生成。未把本机缓存的二进制扩展当作通用安装包。
5. FPGA 重建步骤见 [hardware/BUILD_README.txt](hardware/BUILD_README.txt)，需要其中指定的官方 PYNQ 源码与 Vivado/Vitis。原文中的 F 盘路径为开发机布局，换机需适配。

## PYNQ-Z2 接口与运行边界

X PUL/DIR：AR2/AR3；Y：AR4/AR5；舵机 TX/RX：AR6/AR7（沿用 3.3V↔5V 电平转换与 UT-01）；ToF SDA/SCL：AR8/AR9。急停反馈 AR0，X 限位 AR10/11，Y 限位 AR12/13。

独立视觉入口引用 base.bit，电机使用联合 robot_base 配置；不能将两套独立初始化当作可直接并行的入口，更不能在运动时重新加载 FPGA。联合运行应由同一会话持有匹配 Overlay，复用 motor/vendor 视觉依赖。当前包是源码归档，不是重新验收的自动穿刺整机部署包。

运动前需完成现场限位、急停、方向、行程与脉冲标定；保留原有软件窗口和联锁。源码整理不改变运动参数，也不解除舵机故障锁定。仅用于原型实验和模型演示。

## 来源与许可

项目代码按本次团队提供文件与既有工作区版本整理，未擅自添加开源授权协议。第三方 PYNQ 代码与构建依赖保留其原有许可，见 hardware/PYNQ_LICENSE.txt。公开代码供赛事评审查阅，不替代第三方许可证或团队授权。
