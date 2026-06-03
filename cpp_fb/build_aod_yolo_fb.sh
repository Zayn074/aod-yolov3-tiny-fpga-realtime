#!/usr/bin/env bash
set -e

CXX=${CXX:-/opt/vitis_ai/petalinux_sdk/sysroots/x86_64-petalinux-linux/usr/bin/aarch64-xilinx-linux/aarch64-xilinx-linux-g++}
SYSROOT=${SYSROOT:-/opt/vitis_ai/petalinux_sdk/sysroots/aarch64-xilinx-linux}

"${CXX}" \
  --sysroot="${SYSROOT}" \
  -std=c++11 -Ofast -ffast-math -Wall -Wextra \
  -I"${SYSROOT}/usr/include" \
  -I"${SYSROOT}/usr/include/libdrm" \
  -I"${SYSROOT}/usr/include/opencv" \
  -I"${SYSROOT}/usr/include/opencv2" \
  aod_yolo_fb_cam.cpp \
  ../vai_c_output_240x320/dpu_aodnet_240x320.elf \
  ../yolo_tiny/vai_c_output_tiny_1class/dpu_tf_yolov3_tiny_1class.elf \
  -L"${PWD}/.." \
  -L"${SYSROOT}/usr/lib" \
  -Wl,-rpath,'$ORIGIN/..' \
  -Wl,--no-as-needed \
  -ldpumodelaodnet_240x320 \
  -ldpumodeltf_yolov3_tiny_1class \
  -Wl,--as-needed \
  -ln2cube \
  -ldrm \
  -lopencv_videoio \
  -lopencv_imgproc \
  -lopencv_core \
  -lpthread -ldl -lrt \
  -o aod_yolo_fb_cam
