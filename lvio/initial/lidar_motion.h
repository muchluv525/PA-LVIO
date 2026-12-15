#pragma once

#include "lidar/lidar.h"

#include <Eigen/Core>
#include <cstddef>

namespace vins_init {

struct LidarMotion {
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    // Tangent order is [delta t, delta theta]. Both are in the previous LiDAR
    // frame, with the angular perturbation applied to R on the left.
    Eigen::Matrix<double, 6, 6> information = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix3d translation_information = Eigen::Matrix3d::Zero();
    std::size_t planes = 0;
    double rms = 0.0;
    int rank = 0;
    int translation_rank = 0;
    // A valid partial alignment still has zero information in weak directions.
    bool valid = false;
};

// X_previous = rotation * X_current + translation. Translation starts at zero.
LidarMotion estimateLidarMotion(
    const PointCloud &previous, const PointCloud &current,
    const Eigen::Matrix3d &seed_rotation = Eigen::Matrix3d::Identity());
LidarMotion estimateLidarMotion(
    const PointCloudCustom &previous, const PointCloudCustom &current,
    const Eigen::Matrix3d &seed_rotation = Eigen::Matrix3d::Identity());

} // namespace vins_init
