#include "common/logging.h"
#include "common/output_frame.h"
#include "lidar/livox_packet.h"
#include "lvio/lvio.h"
#include "sensor_input.h"

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <livox_ros_driver2/msg/custom_msg.hpp>
#include <nav_msgs/msg/path.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <yaml-cpp/yaml.h>

#include <csignal>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using CompressedImage = sensor_msgs::msg::CompressedImage;
using Image = sensor_msgs::msg::Image;
using Imu = sensor_msgs::msg::Imu;
using LivoxPacket = livox_ros_driver2::msg::CustomMsg;
using pa_lvio_ros2::decodeCompressedImage;
using pa_lvio_ros2::imuSample;
using pa_lvio_ros2::sensorTime;

volatile std::sig_atomic_t stopping = 0;

void stop(int) {
    stopping = 1;
}

// LVIO invokes the update callbacks on its fusion thread. The adapters publish the
// selected views directly, so they do not need their own worker loops.
class LiveView final : public lidar::LidarViewer, public visual::VisualDrawer {
public:
    LiveView(rclcpp::Node &node, bool use_lidar)
        : node_(node), use_lidar_(use_lidar) {
        pose_ = node_.create_publisher<geometry_msgs::msg::PoseStamped>("/pa_lvio/pose", 1);
        path_ = node_.create_publisher<nav_msgs::msg::Path>("/pa_lvio/path", 1);
        const auto display_qos = rclcpp::SensorDataQoS().keep_last(1);
        cloud_ = node_.create_publisher<sensor_msgs::msg::PointCloud2>("/pa_lvio/cloud", display_qos);
    }

    void run() override {}
    void setFinished() override {}
    void updateMapPointCloud(PointCloudPtr) override {}
    bool wantsRGBMap() const override { return false; }
    void updateRGBMapPointCloud(RGBPointCloudPtr) override {}
    void updatePlanePointCloud(PointCloudPtr) override {}
    void updateCurrentMappoints(vector<Vector3d>) override {}
    void updateNewFixedMappoints(vector<Vector3d>) override {}
    bool wantsTrackingImage() const override { return false; }
    void updateTrackedMapPoints(vector<cv::Point2f>, vector<cv::Point2f>, vector<visual::MapPointType>) override {}
    void updateTrackedRefPoints(vector<cv::Point2f>, vector<cv::Point2f>) override {}
    void updateFrame(visual::VisualFrame::Ptr) override {}

    void updateMap(const Pose &pose) override {
        if (!use_lidar_) {
            updateCurrentPose(pose);
        }
    }

    void updateCurrentPose(const Pose &pose) override {
        geometry_msgs::msg::PoseStamped message;
        message.header = header("pa_lvio_world");
        const auto position = output_frame::frdToFluPosition(pose.t);
        message.pose.position.x = position.x();
        message.pose.position.y = position.y();
        message.pose.position.z = position.z();
        const auto rotation = output_frame::frdToFluOrientation(Eigen::Quaterniond(pose.R));
        message.pose.orientation.x = rotation.x();
        message.pose.orientation.y = rotation.y();
        message.pose.orientation.z = rotation.z();
        message.pose.orientation.w = rotation.w();
        pose_->publish(message);

        const auto now = Clock::now();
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
        const auto now = Clock::now();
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
    std_msgs::msg::Header header(const char *frame) {
        std_msgs::msg::Header message;
        message.stamp = node_.now();
        message.frame_id = frame;
        return message;
    }

    rclcpp::Node &node_;
    bool use_lidar_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_;
    nav_msgs::msg::Path history_;
    Clock::time_point last_path_{}, last_cloud_{};
};

class LiveInput {
public:
    LiveInput(rclcpp::Node &node, LVIO &lvio, const YAML::Node &config)
        : node_(node), lvio_(lvio) {
        const auto ros = config["ros"];
        const auto visual = config["visual"];
        const auto lidar = config["lidar"];
        const bool use_visual = visual["is_use_visual"].as<bool>();
        use_lidar_ = lidar["is_use_lidar"].as<bool>();
        use_depth_ = use_visual && visual["is_use_lidar_depth"].as<bool>();
        resize_image_ = ros["resize_image_to_half"].as<bool>(false);
        imu_flu_in_g_ = ros["livox_imu_flu_accel_in_g"].as<bool>(false);
        scan_line_ = lidar["scan_line"].as<int>();
        point_filter_stride_ = pa_lvio_ros2::lidarPointFilterStride(lidar);
        const auto min_range = lidar["nearest_distance"].as<double>();
        const auto max_range = lidar["farthest_distance"].as<double>();
        min_range_squared_ = min_range * min_range;
        max_range_squared_ = max_range * max_range;
        const auto imu_topic = ros["imu_topic"].as<std::string>();
        imu_ = node_.create_subscription<Imu>(imu_topic, rclcpp::SensorDataQoS().keep_last(400),
            [this](Imu::ConstSharedPtr message) { onImu(*message); });
        if (use_visual) {
            const auto image_topic = ros["image_topic"].as<std::string>();
            const auto image_qos = rclcpp::SensorDataQoS().keep_last(4);
            if (ros["use_compressed_image"].as<bool>(false)) {
                compressed_image_ = node_.create_subscription<CompressedImage>(image_topic, image_qos,
                    [this](CompressedImage::ConstSharedPtr message) { onCompressedImage(*message); });
                image_report_ = node_.create_wall_timer(5s, [this] { reportImageInput(); });
            } else {
                image_ = node_.create_subscription<Image>(image_topic, image_qos,
                    [this](Image::ConstSharedPtr message) { onImage(*message); });
            }
        }
        if (use_lidar_ || use_depth_) {
            lidar_ = node_.create_subscription<LivoxPacket>(ros["lidar_topic"].as<std::string>(),
                rclcpp::SensorDataQoS().keep_last(8), [this](LivoxPacket::ConstSharedPtr message) { onLidar(*message); });
        }
    }

private:
    void onImu(const Imu &message) {
        const auto stamp = sensorTime(message.header.stamp);
        if (stamp <= previous_imu_) {
            return;
        }
        if (previous_imu_) {
            const auto sample = imuSample(message, stamp, previous_imu_, imu_flu_in_g_);
            while (!stopping && !lvio_.addNewImu(sample)) {
                std::this_thread::sleep_for(100us);
            }
        }
        previous_imu_ = stamp;
    }

    void onImage(const Image &message) {
        const auto stamp = sensorTime(message.header.stamp);
        if (stamp <= previous_image_ || !lvio_.canAddData()) {
            return;
        }
        const bool rgb = message.encoding == "rgb8";
        const bool bgr = message.encoding == "bgr8";
        const bool gray = message.encoding == "mono8" || message.encoding == "8UC1";
        const int channels = gray ? 1 : 3;
        if ((!rgb && !bgr && !gray) || !message.width || !message.height ||
            message.step < std::size_t(message.width) * channels ||
            message.data.size() < std::size_t(message.step) * message.height) {
            RCLCPP_WARN_THROTTLE(node_.get_logger(), *node_.get_clock(), 5000,
                                 "Invalid raw image or unsupported encoding: %s", message.encoding.c_str());
            return;
        }
        cv::Mat source(message.height, message.width, gray ? CV_8UC1 : CV_8UC3,
                       const_cast<uint8_t *>(message.data.data()), message.step);
        cv::Mat image;
        if (resize_image_) {
            cv::resize(source, image, source.size() / 2);
        } else {
            image = source;
        }
        if (bgr) {
            cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
        } else if (!resize_image_) {
            image = source.clone();
        }
        lvio_.addNewVisualFrame(visual::VisualFrame::createFrame(stamp * 1e-9, image));
        previous_image_ = stamp;
    }

    void onCompressedImage(const CompressedImage &message) {
        ++images_received_;
        const auto stamp = sensorTime(message.header.stamp);
        if (stamp <= previous_image_ || !lvio_.canAddData()) {
            return;
        }
        const auto start = Clock::now();
        cv::Mat image;
        try {
            image = decodeCompressedImage(message);
        } catch (const cv::Exception &error) {
            RCLCPP_WARN_THROTTLE(node_.get_logger(), *node_.get_clock(), 5000,
                                 "Compressed image decode failed: %s", error.what());
            return;
        }
        if (image.empty()) {
            RCLCPP_WARN_THROTTLE(node_.get_logger(), *node_.get_clock(), 5000,
                                 "Received an empty or invalid compressed image");
            return;
        }
        decode_time_ += Clock::now() - start;
        if (resize_image_) {
            cv::resize(image, image, image.size() / 2);
        }
        last_image_size_ = image.size();
        lvio_.addNewVisualFrame(visual::VisualFrame::createFrame(stamp * 1e-9, image));
        previous_image_ = stamp;
        ++images_submitted_;
    }

    void reportImageInput() {
        const auto now = Clock::now();
        const double elapsed = std::chrono::duration<double>(now - last_report_).count();
        if (images_submitted_ > 0) {
            RCLCPP_INFO(node_.get_logger(),
                        "Compressed images: received %.2f Hz, submitted %.2f Hz, decode %.2f ms/frame, %dx%d",
                        images_received_ / elapsed, images_submitted_ / elapsed,
                        1000.0 * decode_time_.count() / images_submitted_, last_image_size_.width, last_image_size_.height);
        }
        last_report_ = now;
        images_received_ = images_submitted_ = 0;
        decode_time_ = {};
    }

    void onLidar(const LivoxPacket &message) {
        const auto stamp = sensorTime(message.header.stamp);
        if (stamp <= previous_lidar_ || !lvio_.canAddData()) {
            return;
        }
        PointCloudCustomPtr raw(new PointCloudCustom);
        PointCloudCustomPtr filtered(new PointCloudCustom);
        double start, end;
        convertLivoxPacket(message.points, stamp, scan_line_, point_filter_stride_,
                           min_range_squared_, max_range_squared_, *raw, *filtered, start, end);
        if (!filtered->empty()) {
            if (use_lidar_) {
                lvio_.addNewLidarFrame(LidarFrame::createFrame(filtered->front().time, filtered->back().time,
                                                             filtered));
            }
            if (use_depth_) {
                lvio_.addNewPointCloud(raw);
            }
        }
        previous_lidar_ = stamp;
    }

    rclcpp::Node &node_;
    LVIO &lvio_;
    bool use_lidar_{false}, use_depth_{false}, resize_image_{false}, imu_flu_in_g_{false};
    int scan_line_{0};
    int point_filter_stride_{1};
    double min_range_squared_{0}, max_range_squared_{0};
    uint64_t previous_imu_{0}, previous_image_{0}, previous_lidar_{0};
    std::size_t images_received_{0}, images_submitted_{0};
    Clock::time_point last_report_{Clock::now()};
    std::chrono::duration<double> decode_time_{};
    cv::Size last_image_size_;
    rclcpp::Subscription<Imu>::SharedPtr imu_;
    rclcpp::Subscription<Image>::SharedPtr image_;
    rclcpp::Subscription<CompressedImage>::SharedPtr compressed_image_;
    rclcpp::TimerBase::SharedPtr image_report_;
    rclcpp::Subscription<LivoxPacket>::SharedPtr lidar_;
};

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage: pa_lvio_ros2_live CONFIG_YAML [--ros-args ...]\n";
        return 2;
    }
    rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
    std::signal(SIGINT, stop);
    std::signal(SIGTERM, stop);
    int status = 0;
    try {
        const auto config = YAML::LoadFile(argv[1]);
        const bool use_visual = config["visual"]["is_use_visual"].as<bool>();
        const bool use_lidar = config["lidar"]["is_use_lidar"].as<bool>();
        if ((!use_visual && !use_lidar) || config["lidar"]["lidar_type"].as<int>() != Livox) {
            throw std::runtime_error("Live mode expects Livox with at least one estimator enabled");
        }
        auto output = std::filesystem::path(config["outputpath"].as<std::string>());
        if (config["is_make_outputdir"].as<bool>()) {
            const auto time = std::time(nullptr);
            std::ostringstream name;
            name << std::put_time(std::localtime(&time), "%Y%m%d-%H%M%S");
            output /= name.str();
        }
        std::filesystem::create_directories(output);
        auto node = std::make_shared<rclcpp::Node>("pa_lvio");
        std::shared_ptr<LiveView> view;
        if (config["is_use_visualization"].as<bool>()) {
            view = std::make_shared<LiveView>(*node, use_lidar);
        }

        Logging::initialization(false, true, (output / "lvio.log").string());
        LVIO lvio(argv[1], output.string(), view, view, LVIO::TrajectoryFrame::FLU);
        if (!lvio.isRunning()) {
            throw std::runtime_error("Failed to initialize PA-LVIO");
        }
        try {
            LiveInput input(*node, lvio, config);
            RCLCPP_INFO(node->get_logger(), "Live PA-LVIO started. Output: %s", output.c_str());
            rclcpp::executors::SingleThreadedExecutor executor;
            executor.add_node(node);
            while (!stopping && rclcpp::ok()) {
                executor.spin_some(10ms);
                std::this_thread::sleep_for(1ms);
            }
        } catch (...) {
            lvio.setFinished();
            throw;
        }
        lvio.setFinished();
        Logging::shutdownLogging();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    rclcpp::shutdown();
    return status;
}
