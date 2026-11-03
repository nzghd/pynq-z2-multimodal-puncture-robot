统一工程的构建文件及输出全部放在 F:\projects\静脉分割\integration\hardware。
R: 是指向其 build_workspace 的 SUBST 路径别名，用于避免 Vivado/HLS 的中文路径问题。
R: 上的文件实际存储于 F:。不要在 Vivado 打开期间解除此映射。

已安装工具：F:\Xilinx\Vivado\2024.2，F:\Xilinx\Vitis\2024.2。
桌面的 Vivado 2024.2.lnk 是启动快捷方式；不是缺少安装。

原始源码： https://github.com/Xilinx/PYNQ/archive/refs/tags/v3.1.zip
原始压缩包 SHA256：96b99f1085313eaea48860263fa405d11bb9bb9d3f315d9d41dec32071223dd1
源文件解压层次：build_workspace/PYNQ-3.1/boards/Pynq-Z2/base/base.tcl。
本地工作区已有源码和构建中间文件，交付 ZIP 不重复包含这些大文件。
更换电脑时自行把该官方源码解压到上述层次；项目脚本检查后再构建。

在 PowerShell 中（以当前 hardware 目录为位置）：
  .\Build.ps1 -Stage Open       打开当前 robot_build/robot_base.xpr
  .\Build.ps1 -Stage Simulate   运行实际 robot_io RTL 测试
  .\Build.ps1 -Stage Build      重新导出五个 HLS IP，创建带时间戳的新 FPGA 工程

2024.2 适配：只在生成的副本中把官方 base.tcl 的 2024.1 版本检查改为 2024.2。
IP 验证、综合、布线、时序和 DRC 均由实际构建判断；没有忽略时序失败。
global synthesis 模式须把 HDMI 输入 EDID 数据复制到当前输出目录，脚本已处理。
robot_io.v 的 XSim 测试不等同于实物线路验收。
最终只使用同一次构建得到的 robot_base.bit 与 robot_base.hwh。
