#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace output_frame {

inline Eigen::Vector3d frdToFluPosition(const Eigen::Vector3d &position) {
    return {position.x(), -position.y(), -position.z()};
}

inline Eigen::Quaterniond frdToFluOrientation(const Eigen::Quaterniond &orientation) {
    // The world and IMU bases both rotate by 180 degrees about X.
    return {orientation.w(), orientation.x(), -orientation.y(), -orientation.z()};
}

} // namespace output_frame
