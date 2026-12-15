#pragma once

#include "preintegration/preintegration.h"
#include "stationary/monitor.h"

#include <ceres/problem.h>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace stationary {

class Diagnostics {
public:
    explicit Diagnostics(const std::string &output_path, bool write_logs = true);
    void observe(const IMU &sample, const IntegrationState &state, const Vector3d &gravity);
    void states(double solve_time, const char *phase, const std::deque<IntegrationStateData> &window);
    const Monitor &monitor() const { return monitor_; }
    const Vector3d &anchorPosition() const { return anchor_.p; }

private:
    void recordAnchor(double time, std::uint64_t id, const char *event);
    std::ofstream imu_;
    std::ofstream anchors_;
    std::ofstream states_;
    Monitor monitor_;
    std::uint64_t active_id_{0};
    IntegrationState anchor_{};
};

class LidarInformation {
public:
    explicit LidarInformation(const std::string &output_path);
    void record(double time, const char *source, ceres::Problem &problem, double *pose,
                const std::vector<ceres::ResidualBlockId> &lidar_factors, const Vector3d &axis_world);

private:
    std::ofstream stream_;
    std::mutex mutex_;
};

} // namespace stationary
