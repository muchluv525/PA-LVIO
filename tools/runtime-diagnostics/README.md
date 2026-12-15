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

## MSC 逐因子和 F2M 单因子消融

独立工具也接受一份实验计划。相同快照（schema 1）可以重复载入。

    pa_lvio_backend_ablation --suite PLAN.yaml OUTPUT_DIRECTORY

计划由 snapshots 列表、每项的 file 与 cases 组成。每次 case 可以给出 name、remove（第一次求解前排除的因子序号）、after_first（第二次求解前排除的序号）、shadow（选定 MSC 的 include_depth 以及 omit_observations 参数）和 trace（输出 QR 追踪）。序号从 1 开始，对应快照的 factors 数组和同轮在线 factor_detail.csv 的 factor_id。影子观察索引从 0 开始，按原始 ReprojectionFactor 子项顺序，仅用于离线。它保留相同的重投影和初始逆深度，按相同列主元 Householder QR 去掉一个逆深度方向。

factor_suite.py 是箱涵 858–861 的复现工具。prepare 检查旧快照的因子序号、类别和连接与在线 CSV 一致，生成只读快照实验计划。analyze 将输出和原日志联表，并按位置、速度、零偏、四阶段代价、求解状态和粗差数量校核 A 组。interaction 从逐因子排序生成附加的混合 MSC 与 F2M 组合。image_crosscheck.py 在只读 ROS 2 SQLite 包中定位实际图像，利用旧快照的归一化观测核对像素和独立 CPU LK。CPU 核对的跨关键帧轨迹与原运行逐帧 CUDA 光流有不同的时间跨度和初值，结果不能还原原运行记录。

    python tools/runtime-diagnostics/factor_suite.py prepare RUN_ON_DIRECTORY OUTPUT_DIRECTORY
    python tools/runtime-diagnostics/factor_suite.py analyze RUN_ON_DIRECTORY OUTPUT_DIRECTORY
    python tools/runtime-diagnostics/factor_suite.py interaction RUN_ON_DIRECTORY OUTPUT_DIRECTORY

需要采集更多现场来源信息时，在已有 enabled: true、backend_review: true 和 focus_sensor_windows 基础上启用 observation_history: true。跟踪模块保留已入图观测对应的逐帧光流状态、前后向像素误差，以及路标创建和深度来源摘要。焦点轮的快照在 MSC 因子记录中写入 observations_audit。只有原始匹配途径存在观测的光流记录时才填写状态和误差。参考点用帧 ID 和路标 ID 的组合作为特征键。缺失保留为 NaN 或 -1。例如初始化前生成的历史和录制前未采集的光流不能填造。f2m_covariance_detail.csv 保存各局部配准的六维完整协方差与相关系数矩阵，两个配准的跨扫描联合协方差需要额外建立估计。

## 859 相机几何、深度来源和独立地图复算

在原箱涵 ROS 2 SQLite 包、同一份 859 快照、原回放轨迹和上一轮图像复核 CSV 上做只读分析。Python 需要 NumPy、SciPy、OpenCV 和 PyYAML，绘图另需 Matplotlib。

    python frame_geometry_audit.py RUN_ON_DIR PREVIOUS_FACTOR_AUDIT_DIR BAG.db3 OUT
    python lidar_map_audit.py RUN_ON_DIR PREVIOUS_FACTOR_AUDIT_DIR BAG.db3 OUT
    pa_lvio_frame_pair_audit /out/cuda-plan.yaml /out/cuda
    pa_lvio_backend_ablation --suite /out/ablation-plan.yaml /out/ablation
    pa_lvio_backend_ablation --suite /out/replacement-plan.yaml /out/replacement
    python summarize_geometry.py OUT RUN_ON_DIR/runtime-diagnostics
    python plot_geometry.py OUT

容器内将 OUT 挂载到 /out，将原快照目录挂载到 /snapshots。诊断构建的两个可执行文件位于 /opt/pa-lvio/build/lvio。CUDA 复核需要 GPU。离线计划的 shadow 项支持 depth_sigma_scale，范围为有限正数。replace_f2m 项用原有的 lidar_f2m_pose 因子序号关联 xyz 和 xyzw 位姿。可选 std 为平移 xyz（m）与旋转 xyz（rad）的六元素对角标准差，省略时沿用原快照噪声。替换只发生于独立重建的图。

相机帧时间使用 ROS 2 Header 整数纳秒。CUDA 重跑匹配生产的 CLAHE 和逐帧光流参数，历史中间帧初值由发布轨迹经过 FLU 到 FRD 的坐标变换后插值得到。历史 CUDA、逐帧 CUDA 重算和跨关键帧 CPU 复核的记录带有独立来源字段。历史地图原始树和邻点对应缺失，独立验证使用原袋重建地图按原始扫描筛选并显式排除两条查询扫描。局部协方差以世界坐标平移与局部旋转切空间为基底，数组按行展开。共同地图扰动估计只适用于本次采样。

运行时需要启用 runtime_diagnostics.enabled、backend_review 和 observation_history，并设置 focus_sensor_windows。焦点快照中的 observations_audit 含深度事件时间、Z 向深度（m）、来源、最新一次成功关联的投影帧与关联帧及 5 个角度近邻。对 ROS 2 离线 Livox，original_packet_point_index 是原 CustomMsg 中从 0 开始的序号，可通过点时标、索引和原坐标定位原包。生产关联失败的中间量留待后续采集。f2m_covariance_detail.csv 另存实际局部求解的平面与先验 6×6 Hessian。
