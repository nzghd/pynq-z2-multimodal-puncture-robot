#!/bin/sh
# 仅启动静态假体回放，双击此入口不会枚举设备、采集相机图像或控制机构。
set -eu
cd "$(dirname "$0")"
export PYTHONUTF8=1
if [ -z "${DISPLAY:-}" ]; then
    echo '请在 Jetson 图形桌面打开演示。无屏时可在 jetson 目录运行 python3 main.py 生成网页。' >&2
    exit 1
fi
exec "${PYTHON:-python3}" -B main.py --demo-window
