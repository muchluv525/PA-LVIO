# PA-LVIO R4 运行时诊断

`test` 包含 R4 ROS 2 回放源码及运行时诊断。诊断默认关闭。构建所用的 `pa-lvio:humble-stationary-attitude-r4` 镜像需先存在于本机，提供 ROS 2 Humble、Livox 和已编译依赖。

```sh
docker build --network none -f tools/runtime-diagnostics/Dockerfile \
  -t pa-lvio:humble-stationary-attitude-r4-runtime-diagnostics .
```

把下列片段加入现有标定 YAML。输出写入 `outputpath` 下的 `runtime-diagnostics/`。传感器时间窗口单位为秒。

```yaml
runtime_diagnostics:
  enabled: true
  frame_every_n: 10
  optimization_every_n: 20
  max_anomaly_events: 100
  context_optimizations: 4
  position_jump_m: 0.10
  rotation_jump_deg: 3.0
  focus_sensor_windows: []
```

| CSV | 内容 |
| --- | --- |
| `initialization.csv` 和 `initialization_attempts.csv` | 初始化候选、跨帧关联、激励、状态和失败原因 |
| `visual.csv`、`lidar.csv` | 视觉跟踪与关键帧状态、LiDAR 点数和平面特征数 |
| `optimization.csv`、`states.csv` | 优化前、第一次求解后、剔除粗差后和第二次求解后的状态 |
| `factor_statistics.csv`、`state_information.csv` | 按因子组汇总白化残差、原始与鲁棒代价，以及按状态块汇总切空间雅可比、`Jᵀr` 和 `JᵀJ` 对角块 |
| `imu_propagation.csv`、`marginalization.csv` | 重传播前后的状态、边缘化维数与先验信息 |
| `events.csv`、`event_context.csv` | 异常触发值及附近优化上下文 |

使用同一数据、配置与回放速率进行开关对照。比较器按共同的传感器时间对齐输出位置和姿态，并报告进程耗时与 CSV 体积。

```sh
python tools/runtime-diagnostics/compare_replays.py \
  --bag /path/to/ros2-bag --profile /path/to/calibrated.yaml \
  --output /path/to/new-run --rate 1
```

R4 在同包重复回放时可能进入不同的前端观测分支。开关对照可加 `--repeat-off`，分别比较诊断影响和关闭状态下的重复性。
