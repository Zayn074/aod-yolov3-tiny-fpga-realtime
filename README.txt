AOD + YOLOv3-tiny C++ DRM/KMS 部署备份

日期：2026-06-03
板端部署路径：/home/root/tf_yolov3_tiny_deploy

目录内容：
- cpp_fb/aod_yolo_fb_cam：ARM aarch64 可执行文件。
- cpp_fb/aod_yolo_fb_cam.cpp：C++ 源码。
- cpp_fb/build_aod_yolo_fb.sh：交叉编译脚本。
- cpp_fb/run_aod_yolo_fb.sh：板端运行脚本。
- libdpumodelaodnet_240x320.so：AOD DPU 模型库。
- libdpumodeltf_yolov3_tiny_1class.so：YOLOv3-tiny 单类别 DPU 模型库。

当前功能状态：
- 显示后端：DRM/KMS，使用 /dev/dri/card0。
- 显示缩放：fit，保持画面比例，左右留黑边，不裁剪。
- 当前板端实际显示模式：1600x900，因为当前 DP 显示器没有宣告 1920x1080。
- 左上角叠加：只显示总 FPS 和总延迟 ms。
- 检测框叠加：显示 pedestrian 类别和置信度。
- KMS page flip：非阻塞，主循环不再被 DP 翻页节拍锁到 10 FPS。

最近一次板端 200 帧测试结果：
- total avg：85.74ms
- total p95：86.59ms
- display avg：13.15ms
- display p95：13.60ms

板端运行：
  cd /home/root/tf_yolov3_tiny_deploy/cpp_fb
  ./run_aod_yolo_fb.sh

可选：每 20 帧打印一次延迟：
  ./run_aod_yolo_fb.sh --print-every 20

可选：显示缩放模式：
  ./run_aod_yolo_fb.sh --drm-scale fit
  ./run_aod_yolo_fb.sh --drm-scale fill
  ./run_aod_yolo_fb.sh --drm-scale stretch

说明：
- fit：保持比例，不裁剪，左右留黑边。
- fill：保持比例，铺满屏幕，会裁剪上下或左右部分画面。
- stretch：强行拉伸到屏幕尺寸，铺满但比例会变形。
