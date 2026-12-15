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


## 后端专项诊断

保留原运行时诊断配置，并启用专项采集。时间窗口使用状态的传感器时间，单位为秒。窗口内每轮优化都会采集四个阶段。专项采集默认关闭，只在目标时段启用。多帧 Plane BA 和双帧平面残差分别标记为 lidar_plane_ba 和 lidar_plane_pair。D 只停用多帧 Plane BA。

    runtime_diagnostics:
      enabled: true
      backend_review: true
      focus_sensor_windows:
        - [1703981942.5, 1703981945.5]

compare_replays.py 接受 --backend-review 和 --focus 1703981942.5 1703981945.5。主后端第一次求解之前保存 backend-snapshots/optimization-<id>.yaml，其中包含参数初值、固定块、PoseManifold、参数边界、因子顺序、鲁棒核、粗差剔除资格、预积分测量和线性化矩阵、视觉和 LiDAR 观测、历史先验参考点及求解配置。遇到未知的因子、流形或鲁棒核，程序在 lvio.log 报告该轮快照失败。

使用同一构建生成的独立工具执行 A–F 两阶段试验。参数可包含多个快照。

    pa_lvio_backend_ablation /path/to/runtime-diagnostics /path/to/runtime-diagnostics/backend-snapshots/optimization-836.yaml

各组从同一份快照独立重建原有因子，按原粗差门限在两次求解之间复检。A 组应逐个状态与该轮在线求解核对。数值秩以 Hessian 最大特征值的 \(10^{-12}\) 为阈值，条件数以保留特征值计算。

| 文件 | 数据与单位 |
| --- | --- |
| factor_detail.csv | 因子、类型、源观测、参数块、核、移除状态、标准差、白化残差和成本。物理残差采用因子原生单位，重投影用归一化像平面。raw_cost 是去鲁棒核的 Ceres 代价 \(r^Tr/2\)，其中 \(r\) 已白化。 |
| factor_connectivity.csv | 各因子的切空间梯度及 Hessian 对角与交叉块。矩阵逐行存放。位姿切空间为平移 xyz、转动 xyz，mix 为速度、陀螺零偏、加表零偏各 xyz。固定块的 Jacobian 列以零展示。 |
| factor_subtype_statistics.csv | 类型级数量、维度、绝对值 P90、最大残差因子和有无鲁棒核的代价。 |
| f2m_diagnostics.csv | 两次局部求解、地图版本和已提交扫描、平面筛选、初末位姿、法向散布、几何与带先验的信息量及协方差。主后端位姿因子记录目标状态以及平移和旋转残差。已提交扫描列表表示送入全局树的历史扫描，树内每个存留邻点没有原生扫描 ID。 |
| visual_factor_diagnostics.csv | 主图双视图、多视图、混合 MSC、LiDAR 类型。depth_only_before 和 depth_only_after 来自独立深度子问题，并使用自己的因子编号。 |
| msc_diagnostics.csv | 路标点、参考帧、观测帧、两种深度和标准差。逆深度消元前的视觉、深度分量及代价和联合投影代价分别存放。 |
| stationary_factor_diagnostics.csv | 检测器快照、锚点、实际创建的静止因子、窗口各状态参数和直接连接。陀螺零偏约束和 ZUPT 分别记录。 |
| marginalization_detail.csv | Schur 消元实际输入、参数 ID 和地址、消元及保留节点、参考与当前值、压缩空间质量。入图历史先验的完整参考和 Jacobian 见求解前快照。 |
| ablation_summary.csv、ablation_states.csv、ablation_residual_groups.csv | A–F 各阶段的求解状态、秩、窗口状态修正、分组残差和成本。 |

重复回放时通过传感器时间对齐，优化轮次和关联观测可能变化。因子 ID 与参数块 ID 的范围为当前 optimization_id。边缘化参数 ID 由边缘化数据结构分配，可按状态 ID、时戳和块类型与主图对应。
