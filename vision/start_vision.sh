#!/bin/sh
set -eu
. /etc/profile.d/xrt_setup.sh
cd /home/xilinx/jupyter_notebooks/HDMI_Display_Test
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
exec /usr/local/share/pynq-venv/bin/python3 -u pynq_vision.py "$@"
