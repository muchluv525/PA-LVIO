# PA-LVIO · ROS 2 / Jetson

这是 PA-LVIO 的 ROS 2 移植版，面向 Jetson 上的 Livox 雷达、IMU 和相机融合定位。支持实时订阅和 ROS 2 bag 直读，板端可关闭可视化运行，也可用 RViz2 查看 FLU 轨迹和当前帧点云。

*ROS 2 and Jetson port of PA-LVIO with live sensor input, direct rosbag2 processing, visual front-end fixes, and FLU pose output.*

本分支基于上游 `5746618`。原算法、论文和 ROS 1 Docker 使用说明见 [i2Nav-WHU/PA-LVIO](https://github.com/i2Nav-WHU/PA-LVIO) 和 [对应的上游 README](https://github.com/i2Nav-WHU/PA-LVIO/blob/5746618b31748b0e62d8d6fabd6cf2fe91601c93/README.md)。

## 相对上游的改动

| 范围 | 改动 |
| --- | --- |
| ROS 2 接入 | 增加实时程序 `pa_lvio_ros2_live` 和离线程序 `pa_lvio_ros2_offline`，可直接构建 ROS 2 目标。离线程序使用 SQLite3 rosbag2 数据。 |
| 图像输入 | 直接订阅或读取压缩图像，在进程内解码。支持 `mono8`，默认使用配置中的原分辨率。单通道图像可以用于点云着色。 |
| Livox 接入 | 实时和离线共用 Livox 点云解析，并读取 YAML 中的扫描线过滤、距离范围与抽样步长。可将 Livox 原始 FLU、以 g 计的 IMU 输入换算为估计器所需的 FRD 和 SI 单位。 |
| 视觉前端 | 旋转补偿后重投影到像素平面再计算视差。速度辅助光流先在归一化平面预测，再投影回像素。特征检测掩膜使用与检测图像一致的带畸变像素坐标。 |
| 实时显示与诊断 | RViz2 默认显示 IMU 位姿、轨迹和当前帧点云。支持独立启动驱动、无界面运行和后台录包，可统计实际完成的视觉帧数。 |
| 输出坐标 | ROS 2 实时位姿、路径、显示点云和实时及离线轨迹文件采用 FLU。位姿输出同时转换位置与姿态。 |

另外，Ceres 线程数根据硬件并发数取 1–8，构建雷达平面因子时跳过已经缺少有效参考特征的匹配。

## 在 Jetson 上构建

已在 Jetson aarch64、Ubuntu 22.04、ROS 2 Humble 上构建和运行。需要 ROS 2 和 rosbag2 SQLite3 插件、Livox SDK2 与已构建的 `livox_ros_driver2`、带 CUDA 功能的 OpenCV，以及 Ceres、Eigen3、PCL、oneTBB、abseil-cpp、yaml-cpp。使用图形界面时另需 RViz2。

```bash
git clone https://github.com/muchluv525/PA-LVIO.git
cd PA-LVIO

source /opt/ros/humble/setup.bash
source ~/livox_ros_ws/install/local_setup.bash

cmake -S . -B build/ros2 \
  -DCMAKE_BUILD_TYPE=Release \
  -DPA_LVIO_ROS2_LIVE=ON \
  -DPA_LVIO_ROS2_OFFLINE=ON
cmake --build build/ros2 --parallel 2
```

依赖装在自定义前缀时，用 `CMAKE_PREFIX_PATH` 或 `OpenCV_DIR`、`Ceres_DIR` 等 CMake 参数指向对应的安装位置。

## 实时运行和录包

默认配置是 [config/lvio_fastlivo2.yaml](config/lvio_fastlivo2.yaml)。使用自己的设备时，按实际标定填写相机内参、畸变、分辨率，以及相机到 IMU、雷达到 IMU 的外参，并核对时间偏移、IMU 轴向和单位。

| 默认输入 | ROS 2 类型 |
| --- | --- |
| `/livox/lidar` | `livox_ros_driver2/msg/CustomMsg` |
| `/livox/imu` | `sensor_msgs/msg/Imu` |
| `/camera/image1/compressed` | `sensor_msgs/msg/CompressedImage` |

在已安装 `jh_camera_pkg` 的板端，可用驱动脚本启动上述话题。已有传感器节点时可直接使用它们发布的话题。带 RViz2 的启动脚本从仓库根目录读取配置和构建产物。

```bash
install -m 755 ROS2/start-pa-lvio.sh ROS2/start-pa-lvio-rviz.sh .

# 终端 1，启动相机和 Livox 驱动
./start-pa-lvio.sh

# 终端 2，启动 PA-LVIO 和 RViz2
./start-pa-lvio-rviz.sh
```

无界面运行时，将配置里的 `is_use_visualization` 设为 `false`。设置下面的环境变量会在 `lvio.log` 中按约 5 秒窗口输出实际完成的视觉帧数和帧率。

```bash
sed 's/^is_use_visualization:.*/is_use_visualization: false/' \
  config/lvio_fastlivo2.yaml > /tmp/pa-lvio-live.yaml
PA_LVIO_REPORT_VISUAL_FPS=1 \
  ./build/ros2/pa_lvio_ros2_live /tmp/pa-lvio-live.yaml
```

驱动运行后，可以在另一个终端录制三个默认话题。录制在后台继续，重新连接 SSH 后还可以手动结束。

```bash
bash ROS2/record-pa-lvio-bag.sh start
bash ROS2/record-pa-lvio-bag.sh stop
```

录制目录为 `~/bags/pa_lvio_*/`，脚本会打印具体路径。用 `ros2 bag info <录制目录>` 查看话题和消息数。

## 离线处理和轨迹

离线程序直接读取 rosbag2 中的压缩图像、雷达和 IMU。以下命令须在已加载 ROS 2 和 Livox 环境的仓库根目录运行。

```bash
sed -e 's/^is_use_visualization:.*/is_use_visualization: false/' \
    -e 's/^outputpath:.*/outputpath: offline-runs/my-bag/' \
    config/lvio_fastlivo2.yaml > /tmp/pa-lvio-offline.yaml
./build/ros2/pa_lvio_ros2_offline /tmp/pa-lvio-offline.yaml /path/to/ros2_bag
```

运行输出中的 `trajectory.csv` 按空白字符分隔，列顺序如下。

```text
timestamp_s x_m y_m z_m qx qy qz qw
```

位姿是 IMU 在启动时建立的局部世界坐标中的估计值。ROS 2 使用 FLU（X 前、Y 左、Z 上）。打开可视化时，`/pa_lvio/pose`、`/pa_lvio/path`、`/pa_lvio/cloud` 使用同一 `pa_lvio_world` 坐标系。

对于使用兼容 Livox 自定义消息定义、且已经包含上述三个默认话题的 ROS 1 bag，可安装 Python `rosbags` 后运行转换命令。

```bash
python3 ROS2/prepare_livox_bag.py /path/to/input.bag /path/to/new_ros2_bag
```

## 上游与许可证

PA-LVIO 原作者为武汉大学 i2Nav 团队的 Hailiang Tang。本仓库沿用上游的 GPL-3.0 许可证。算法说明、数据集和学术引用见上游项目及论文。[上游仓库](https://github.com/i2Nav-WHU/PA-LVIO) · [PA-LVIO 预印本](https://doi.org/10.48550/arXiv.2603.16228) · [许可证](LICENSE)
