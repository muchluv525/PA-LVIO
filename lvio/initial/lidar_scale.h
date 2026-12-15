#pragma once

#include "initial/alignment.h"
#include "lidar/lidar_frame.h"

#include <map>
#include <optional>

namespace vins_init {

struct TimedLidarScan {
    double time;
    lidar::LidarFrame::Ptr frame;
};

struct LidarScaleDiagnostics {
    size_t pairs{0};
    size_t observable_pairs{0};
    double rms{0.};
};

std::optional<ScaleObservation> estimateLidarScale(const vector<TimedLidarScan> &scans,
    const vector<double> &times, const vector<Matrix3d> &rotations, const vector<Vector3d> &centers,
    const Pose &camera_in_body, const Pose &lidar_in_body, LidarScaleDiagnostics &diagnostics);

} // namespace vins_init
