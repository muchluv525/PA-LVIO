#pragma once

#include "common/output_frame.h"
#include "lvio/lvio.h"

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include <chrono>
#include <cmath>

namespace pa_lvio_ros2 {

using DisplayClock = std::chrono::steady_clock;
using namespace std::chrono_literals;
using Image = sensor_msgs::msg::Image;
using Odometry = nav_msgs::msg::Odometry;

inline std_msgs::msg::Header sensorHeader(double stamp, const char *frame) {
    std_msgs::msg::Header header;
    header.stamp = rclcpp::Time(std::llround(stamp * 1e9));
    header.frame_id = frame;
    return header;
}

inline geometry_msgs::msg::Pose fluPose(const Vector3d &position, const Eigen::Quaterniond &orientation) {
    const auto p = output_frame::frdToFluPosition(position);
    const auto q = output_frame::frdToFluOrientation(orientation);
    geometry_msgs::msg::Pose pose;
    pose.position.x = p.x();
    pose.position.y = p.y();
    pose.position.z = p.z();
    pose.orientation.x = q.x();
    pose.orientation.y = q.y();
    pose.orientation.z = q.z();
    pose.orientation.w = q.w();
    return pose;
}

inline LVIO::OdometryCallback odometryPublisher(rclcpp::Node &node) {
    auto publisher = node.create_publisher<Odometry>("/pa_lvio/odom", 10);
    return [publisher, last_stamp = 0.0](const IntegrationState &state, const IMU &imu) mutable {
        if (state.time <= last_stamp || imu.dt <= 0.0) {
            return;
        }
        last_stamp = state.time;

        Odometry message;
        message.header = sensorHeader(state.time, "pa_lvio_world");
        message.child_frame_id = "pa_lvio_imu";
        message.pose.pose = fluPose(state.p, state.q);
        const auto linear = output_frame::frdToFluPosition(state.q.conjugate() * state.v);
        const auto angular = output_frame::frdToFluPosition(imu.dtheta / imu.dt - state.bg);
        message.twist.twist.linear.x = linear.x();
        message.twist.twist.linear.y = linear.y();
        message.twist.twist.linear.z = linear.z();
        message.twist.twist.angular.x = angular.x();
        message.twist.twist.angular.y = angular.y();
        message.twist.twist.angular.z = angular.z();
        publisher->publish(std::move(message));
    };
}

// LVIO invokes the update callbacks on its fusion thread. The adapters publish the
// selected views directly, so they do not need their own worker loops.
class LiveView final : public lidar::LidarViewer, public visual::VisualDrawer {
public:
    LiveView(rclcpp::Node &node, bool use_lidar, bool use_visual, double tracking_scale = 1.,
             std::chrono::milliseconds tracking_interval = 200ms)
        : node_(node), use_lidar_(use_lidar), tracking_scale_(tracking_scale), tracking_interval_(tracking_interval) {
        pose_ = node_.create_publisher<geometry_msgs::msg::PoseStamped>("/pa_lvio/pose", 1);
        path_ = node_.create_publisher<nav_msgs::msg::Path>("/pa_lvio/path", 1);
        const auto display_qos = rclcpp::SensorDataQoS().keep_last(1);
        cloud_ = node_.create_publisher<sensor_msgs::msg::PointCloud2>("/pa_lvio/cloud", display_qos);
        if (use_visual) {
            tracking_ = node_.create_publisher<Image>("/pa_lvio/tracking", display_qos);
        }
    }

    void run() override {}
    void setFinished() override {}
    void updateMapPointCloud(PointCloudPtr) override {}
    bool wantsRGBMap() const override { return false; }
    void updateRGBMapPointCloud(RGBPointCloudPtr) override {}
    void updatePlanePointCloud(PointCloudPtr) override {}
    void updateCurrentMappoints(vector<Vector3d>) override {}
    void updateNewFixedMappoints(vector<Vector3d>) override {}
    bool wantsTrackingImage() const override {
        return tracking_ && DisplayClock::now() - last_tracking_ >= tracking_interval_ && tracking_->get_subscription_count() > 0;
    }

    void updateTrackedMapPoints(vector<cv::Point2f> map, vector<cv::Point2f> matched,
                                vector<visual::MapPointType> types) override {
        scalePoints(map);
        scalePoints(matched);
        pts2d_map_ = std::move(map);
        pts2d_matched_ = std::move(matched);
        mappoint_type_ = std::move(types);
    }

    void updateTrackedRefPoints(vector<cv::Point2f> ref, vector<cv::Point2f> current) override {
        scalePoints(ref);
        scalePoints(current);
        pts2d_ref_ = std::move(ref);
        pts2d_cur_ = std::move(current);
    }

    void updateFrame(visual::VisualFrame::Ptr frame) override {
        if (!tracking_ || !frame || frame->rawImage().empty()) {
            return;
        }
        cv::Mat image;
        cv::Mat input = frame->rawImage();
        if (tracking_scale_ < 1.) {
            cv::Mat resized;
            cv::resize(input, resized, {}, tracking_scale_, tracking_scale_, cv::INTER_AREA);
            input = std::move(resized);
        }
        drawTrackingImage(input, image);
        last_tracking_ = DisplayClock::now();
        if (tracking_stats_start_ == DisplayClock::time_point{}) {
            tracking_stats_start_ = last_tracking_;
        } else {
            ++tracking_frames_;
            const auto seconds = std::chrono::duration<double>(last_tracking_ - tracking_stats_start_).count();
            if (seconds >= 5.) {
                RCLCPP_INFO(node_.get_logger(), "Tracking published %.2f Hz at %dx%d",
                            tracking_frames_ / seconds, image.cols, image.rows);
                tracking_stats_start_ = last_tracking_;
                tracking_frames_ = 0;
            }
        }

        Image message;
        message.header = sensorHeader(frame->stamp(), "pa_lvio_camera_optical");
        message.encoding = "rgb8";
        message.width = image.cols;
        message.height = image.rows;
        message.step = image.step[0];
        message.data.assign(image.datastart, image.dataend);
        tracking_->publish(std::move(message));
    }

    void updateMap(const Pose &pose) override {
        if (!use_lidar_) {
            updateCurrentPose(pose);
        }
    }

    void updateCurrentPose(const Pose &pose) override {
        geometry_msgs::msg::PoseStamped message;
        message.header = header("pa_lvio_world");
        message.pose = fluPose(pose.t, Eigen::Quaterniond(pose.R));
        pose_->publish(message);

        const auto now = DisplayClock::now();
        if (now - last_path_ >= 500ms) {
            last_path_ = now;
            if (history_.poses.size() == 4000) {
                history_.poses.erase(history_.poses.begin());
            }
            history_.header = message.header;
            history_.poses.push_back(message);
            if (path_->get_subscription_count() > 0) {
                path_->publish(history_);
            }
        }
    }

    void updateCurrentPointCloud(PointCloudPtr points) override {
        const auto now = DisplayClock::now();
        if (!points || points->empty() || now - last_cloud_ < 200ms || cloud_->get_subscription_count() == 0) {
            return;
        }
        last_cloud_ = now;
        sensor_msgs::msg::PointCloud2 message;
        message.header = header("pa_lvio_world");
        sensor_msgs::PointCloud2Modifier builder(message);
        using Field = sensor_msgs::msg::PointField;
        builder.setPointCloud2Fields(4, "x", 1, Field::FLOAT32, "y", 1, Field::FLOAT32,
                                     "z", 1, Field::FLOAT32, "intensity", 1, Field::FLOAT32);
        builder.resize(points->size());
        sensor_msgs::PointCloud2Iterator<float> x(message, "x"), y(message, "y"), z(message, "z");
        sensor_msgs::PointCloud2Iterator<float> intensity(message, "intensity");
        for (const auto &point : points->points) {
            *x = point.x;
            *y = -point.y;
            *z = -point.z;
            *intensity = point.intensity;
            ++x;
            ++y;
            ++z;
            ++intensity;
        }
        cloud_->publish(std::move(message));
    }

private:
    void scalePoints(vector<cv::Point2f> &points) const {
        if (tracking_scale_ < 1.) {
            for (auto &point : points) {
                point *= static_cast<float>(tracking_scale_);
            }
        }
    }

    std_msgs::msg::Header header(const char *frame) {
        std_msgs::msg::Header message;
        message.stamp = node_.now();
        message.frame_id = frame;
        return message;
    }

    rclcpp::Node &node_;
    bool use_lidar_;
    double tracking_scale_;
    std::chrono::milliseconds tracking_interval_;
    DisplayClock::time_point tracking_stats_start_{};
    size_t tracking_frames_{0};
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_;
    rclcpp::Publisher<Image>::SharedPtr tracking_;
    nav_msgs::msg::Path history_;
    DisplayClock::time_point last_path_{}, last_cloud_{}, last_tracking_{};
};

} // namespace pa_lvio_ros2
