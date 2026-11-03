# PYNQ 穿刺模块电机控制源码

来源为 2026-11-01 v3 交接包。主体采用 display_continuity_20261101/runtime，手动控制测试来自 integration_snapshot。

- pynq_robot/integrated_motion.py、hardware.py、overlay.py：运动许可、脉冲映射、GPIO 与 FPGA 配置校验。
- pynq_robot/panel_v15/：电机控制核心、JOHo 舵机协议和电机面板。
- pynq_robot/manual.py、sequencing.py、sequence_panel.py：手动控制与顺序动作。
- pynq_robot/motor_support.py：从原整合面板原样提取的 UART 校验与电机仿真类。相关测试已改为从这个模块导入。
- config/calibration.template.json：原标定模板。incoming/：原电机面板参考代码。
- tests/：手动控制、顺序动作、UART 校验与 FPGA 配置校验的离线测试。

解压后进入 PYNQ_motor_control 文件夹，运行 python -m unittest discover -s tests 可执行离线测试。面板界面依赖 Jupyter 和 ipywidgets。

这是电机控制源码包。原整合 Notebook、视觉和 HDMI 模块未纳入。交接包未提供板端 FPGA bitstream 和配套硬件描述文件。实体运行需使用原 PYNQ 工程的匹配固件、现有硬件初始化与现场标定。runtime.py 是手动控制的共用依赖。原程序内可选的视觉入口需要原工程的视觉模块。未在实体板上部署或执行电机动作。
