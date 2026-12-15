/*
 * Copyright (C) 2026 i2Nav Group, Wuhan University
 *
 *     Author : Hailiang Tang
 *    Contact : thl@whu.edu.cn
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#ifndef LVIO_H
#define LVIO_H

#include "fileio/filesaver.h"
#include "lidar/lidar_frame.h"
#include "lidar/lidar_map.h"
#include "lidar/lidar_viewer.h"
#include <set>
#include "lvio/optimizer.h"
#include "stationary/attitude_still_check.h"
#include "stationary/diagnostics.h"
#include "visual/tracking.h"
#include "visual/visual_drawer.h"

#include "preintegration/preintegration.h"

#include <ceres/ceres.h>
#include <tbb/tbb.h>

#include <atomic>
#include <condition_variable>
#include <functional>
#include <iostream>
#include <thread>
#include <unordered_map>

using lidar::LidarFrame;
using visual::VisualFrame;

namespace vins_init { class Initializer; class PostDiagnostics; }

class LVIO {

public:
    enum LVIOState {
        LVIO_ERROR               = -1,
        LVIO_INITIALIZING        = 0,
        LVIO_INITIALIZING_VISUAL = 1,
        LVIO_NORMAL              = 2,
    };

    enum NodeType {
        NODE_IMU    = 0,
        NODE_VISUAL = 2,
        NODE_LIDAR  = 3,
    };

    typedef std::shared_ptr<LVIO> Ptr;
    typedef std::unique_lock<std::mutex> Lock;

    enum class TrajectoryFrame { FRD, FLU };
    enum class InputMode { Offline, Realtime };
    using OdometryCallback = std::function<void(const IntegrationState &, const IMU &)>;

    LVIO() = delete;
    explicit LVIO(const string &configfile, const string &outputpath, visual::VisualDrawer::Ptr visual_drawer,
                  lidar::LidarViewer::Ptr lidar_viewer, TrajectoryFrame trajectory_frame = TrajectoryFrame::FRD,
                  OdometryCallback odometry_callback = {}, InputMode input_mode = InputMode::Offline);

    bool addNewImu(const IMU &imu);
    bool addNewVisualFrame(const VisualFrame::Ptr &frame);
    bool addNewLidarFrame(const LidarFrame::Ptr &frame);
    bool addNewPointCloud(PointCloudCustomPtr pointcloud);
    bool canAddData(size_t lidar_queue_limit = 0);
    bool isBufferEmpty();

    void setFinished();

    bool isRunning() const {
        return !is_finished_;
    }

    LVIOState lvioState() const {
        return lviostate_;
    }

private:
    // 数据处理
    bool lvioInitialization(double last_time, double current_time);
    bool visualInertialInitialization(const VisualFrame::Ptr &frame);
    int lvioVisualTrackingProcessing(VisualFrame::Ptr frame);
    int lvioLidarProcessing(LidarFrame::Ptr frame);
    bool lvioOptimizationProcessing();
    void redoInsWithDiagnostics(const IntegrationState &state, std::size_t reserved);
    void recordDiagnosticLidar(const LidarFrame::Ptr &frame, bool keyframe);
    bool lvioVisualVisualization();
    bool lvioLidarVisualization(LidarFrame::Ptr frame, PointCloudPtr map_pointcloud);

    // 时间节点
    IntegrationState addNewTimeNode(double time, NodeType type);
    void addNewVisualFrameTimeNode(VisualFrame::Ptr frame);
    bool removeUnusedTimeNode();
    bool removeIntermediateTimeNode(double time, std::uint64_t id = 0);
    bool tryStationaryUpdate(double time);
    void markStationaryNode(double time, bool auxiliary);
    void addNewLidarFrameTimeNode(LidarFrame::Ptr frame, bool is_add_node);

    // INS数据
    bool waitImuData(double time);
    void doInsMechanization(double time);
    bool waitImuAddToInsWindow(double time);
    bool waitImuDoInsMechanization(double time);

    // 优化参数和因子
    void updateParametersFromOptimizer();
    bool removeNonKeyFrame();
    void parametersStatistic();

    // 线程
    void runFusion();

    void writeStateResult(const IntegrationState &state);

    void accumulateStationaryPointcloud(const IntegrationState &state, double end_time);
    bool accumulateDynamicPointcloud(double end_time);
    bool pointcloudStackForVisualTracking(const VisualFrame::Ptr frame, PointCloud &pointcloud);

    bool interpolatePixelColor(const cv::Mat &image, const cv::Point2f &pixel, vector<float> &rgb);
    void lvioRGBPointcloudVisualization(const VisualFrame::Ptr frame, const PointCloudPtr pointcloud);

private:
    // 正常重力
    const double NORMAL_GRAVITY = 9.793601;

    // INS窗口内的最大数量, 对于200Hz, 保留5秒数据
    const size_t MAXIMUM_INS_NUMBER = 1000;
    const size_t RESERVED_INS_NUM   = 400; // INS窗口内保留的数量

    const double RESERVED_BUFFER_LENGTH = 10.0; // Buffer保存的数据时间长度
    static constexpr size_t REALTIME_IMAGE_BUFFER_SIZE = 4;
    static constexpr double REALTIME_LIDAR_BUFFER_SECONDS = 2.0;
    const uint32_t WAITING_DELAY_IN_US  = 100;  // 数据等待微秒时间

    // INS初始化节点的时间间隔
    const double INS_INITIALIZATION_INTERVAL = 1.0; // 1.0 s

    // 激光深度增强点云累积时间
    const double LIDAR_DEPTH_POINT_STACK_INTERVAL = 0.5; // 0.5 s

    // 时间节点类型
    const std::map<NodeType, string> NODE_NAME = {{NODE_IMU, "IMU"}, {NODE_VISUAL, "visual"}, {NODE_LIDAR, "lidar"}};

    // 优化参数, 使用deque容器管理, 移除头尾不会造成数据内存移动
    deque<PreBasePtr> preintegrationlist_;
    deque<StateData> statedatalist_;
    deque<double> timelist_;

    double unused_time_node_{0};

    // 融合对象
    visual::Tracking::Ptr tracking_;
    std::shared_ptr<vins_init::Initializer> vins_initializer_;
    std::shared_ptr<vins_init::PostDiagnostics> startup_diagnostics_;
    bool initialization_uses_map_{false};
    bool legacy_multi_window_prior_{false};
    Vector3d initialization_gyro_prior_{Vector3d::Zero()}, initialization_accel_prior_{Vector3d::Zero()};
    visual::VisualMap::Ptr visual_map_;
    visual::Camera::Ptr camera_;
    visual::VisualDrawer::Ptr visual_drawer_;
    lidar::LidarMap::Ptr lidar_map_;
    lidar::LidarViewer::Ptr lidar_viewer_;
    Optimizer::Ptr optimizer_;
    std::shared_ptr<runtime_diag::Logger> runtime_diagnostics_;
    std::unique_ptr<stationary::Diagnostics> stationary_diagnostics_;
    bool stationary_updates_{false};
    std::unique_ptr<stationary::AttitudeStillCheck> stationary_attitude_check_;
    bool retain_auxiliary_nodes_{false};
    bool condense_auxiliary_nodes_{false};
    bool preserve_stationary_boundaries_{false};
    std::set<std::uint64_t> stationary_auxiliary_nodes_;
    double stationary_update_period_{0.25};
    std::uint64_t stationary_auxiliary_episode_{0};
    std::uint64_t stationary_anchor_id_{0};
    std::uint64_t stationary_rolling_id_{0};

    // 多线程
    tbb::task_group task_group_;
    std::thread visual_drawer_thread_;
    std::thread lidar_viewer_thread_;
    std::thread fusion_thread_;

    std::atomic<bool> is_finished_{false};
    std::atomic<bool> is_fusing_{false};
    std::atomic<double> start_time_{0};

    std::mutex imu_buffer_mutex_;
    std::mutex visual_frame_buffer_mutex_;
    std::mutex lidar_point_buffer_mutex_;
    std::mutex lidar_frame_buffer_mutex_;
    std::mutex write_state_mutex_;

    // 传感器数据
    std::queue<VisualFrame::Ptr> visual_frame_buffer_;
    std::queue<LidarFrame::Ptr> lidar_frame_buffer_;
    std::queue<IMU> imu_buffer_;
    std::deque<std::pair<IMU, IntegrationState>> ins_window_;
    std::deque<PointTypeCustom> lidar_point_buffer_;
    vector<IntegrationState> write_state_buffer_;
    LidarFrame::Ptr second_new_lidar_frame_;

    // IMU参数
    std::shared_ptr<IntegrationParameters> integration_parameters_;

    double imudatarate_{200};
    double imudatadt_{0.005};

    double lidar_frame_rate_;
    double lidar_frame_dt_;
    size_t reserved_buffer_counts_;

    // 传感器使用
    bool is_use_visual_{true};
    bool is_use_lidar_{false};
    bool is_use_lidar_depth_{false};
    bool is_use_zupt_{true};

    // 外参
    Pose pose_b_c_, pose_b_l_, pose_c_l_;
    double td_b_c_, td_b_l_;

    bool is_use_visualization_{true};

    // 优化选项
    bool optimize_estimate_cam_extrinsic_;
    bool optimize_estimate_cam_td_;
    bool optimize_estimate_lidar_extrinsic_;
    bool optimize_estimate_lidar_td_;
    bool optimize_calculate_covariance_;

    // 文件IO
    FileSaver::Ptr imu_err_filesaver_;
    FileSaver::Ptr std_filesaver_;
    FileSaver::Ptr visual_pts_filesaver_;
    FileSaver::Ptr visual_stat_filesaver_;
    FileSaver::Ptr lidar_stat_filesaver_;
    FileSaver::Ptr cam_ext_filesaver_;
    FileSaver::Ptr lidar_ext_filesaver_;
    FileSaver::Ptr traj_filesaver_;
    const TrajectoryFrame trajectory_frame_;
    const OdometryCallback odometry_callback_;
    const InputMode input_mode_;

    bool is_save_pointcloud_{false};
    string rgb_pcd_file_;
    RGBPointCloudPtr rgb_pointcloud_map_;

    // 统计参数
    double stat_visual_tracking_cost_;

    // 系统状态
    std::atomic<LVIOState> lviostate_{LVIO_ERROR};
};

#endif // LVIO_LVIO_H
