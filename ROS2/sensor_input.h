#pragma once

#include "common/types.h"

#include <builtin_interfaces/msg/time.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <yaml-cpp/yaml.h>

#include <cstdint>
#include <stdexcept>

namespace pa_lvio_ros2 {

inline int lidarPointFilterStride(const YAML::Node &lidar) {
    const int stride = lidar["point_filter_num"].as<int>(1);
    if (stride < 1) {
        throw std::invalid_argument("lidar.point_filter_num must be positive");
    }
    return stride;
}

inline cv::Mat decodeCompressedImage(const sensor_msgs::msg::CompressedImage &message) {
    if (message.data.empty()) {
        return {};
    }
    const auto encoding = message.format.substr(0, message.format.find(';'));
    const bool gray = encoding == "mono8" || encoding == "8UC1";
    auto image = cv::imdecode(message.data, gray ? cv::IMREAD_GRAYSCALE : cv::IMREAD_COLOR);
    if (!image.empty() && !gray) {
        cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
    }
    return image;
}

inline uint64_t sensorTime(const builtin_interfaces::msg::Time &stamp) {
    return uint64_t(stamp.sec) * 1'000'000'000 + stamp.nanosec;
}

inline IMU imuSample(const sensor_msgs::msg::Imu &message, uint64_t stamp, uint64_t previous,
                     bool livox_flu_accel_in_g) {
    IMU sample{};
    sample.time = static_cast<double>(stamp) * 1e-9;
    sample.dt = static_cast<double>(stamp - previous) * 1e-9;
    const double yz = livox_flu_accel_in_g ? -1.0 : 1.0;
    const double gravity = livox_flu_accel_in_g ? 9.80665 : 1.0;
    const auto &angular = message.angular_velocity;
    const auto &linear  = message.linear_acceleration;
    sample.dtheta = sample.dt * Vector3d(angular.x, yz * angular.y, yz * angular.z);
    sample.dvel = (sample.dt * gravity) * Vector3d(linear.x, yz * linear.y, yz * linear.z);
    return sample;
}

} // namespace pa_lvio_ros2
