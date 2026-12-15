#include "common/logging.h"
#include "lidar/livox_packet.h"
#include "lvio/lvio.h"
#include "sensor_input.h"
#include "replay_view.h"

#include <livox_ros_driver2/msg/custom_msg.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

using pa_lvio_ros2::decodeCompressedImage;
using pa_lvio_ros2::imuSample;
using pa_lvio_ros2::sensorTime;

template <class Message>
Message deserialize(const rosbag2_storage::SerializedBagMessage &bag_message) {
    rclcpp::SerializedMessage bytes(*bag_message.serialized_data);
    rclcpp::Serialization<Message> serializer;
    Message message;
    serializer.deserialize_message(&bytes, &message);
    return message;
}

cv::Mat decodeRawImage(const sensor_msgs::msg::Image &message) {
    const bool gray = message.encoding == "mono8" || message.encoding == "8UC1";
    const bool bgr = message.encoding == "bgr8";
    const size_t channels = gray ? 1 : 3;
    if ((!gray && !bgr && message.encoding != "rgb8") || !message.width || !message.height ||
        message.step < message.width * channels || message.data.size() < size_t(message.step) * message.height) {
        throw std::runtime_error("Invalid raw image or unsupported encoding: " + message.encoding);
    }
    cv::Mat source(message.height, message.width, gray ? CV_8UC1 : CV_8UC3,
                   const_cast<uint8_t *>(message.data.data()), message.step);
    if (bgr) {
        cv::Mat rgb;
        cv::cvtColor(source, rgb, cv::COLOR_BGR2RGB);
        return rgb;
    }
    return source.clone();
}

void waitForInput(LVIO &lvio, size_t lidar_queue_limit) {
    const auto deadline = Clock::now() + 25s;
    while (!lvio.canAddData(lidar_queue_limit)) {
        if (!rclcpp::ok() || !lvio.isRunning() || Clock::now() >= deadline) {
            throw std::runtime_error("PA-LVIO stopped accepting input");
        }
        std::this_thread::sleep_for(100us);
    }
}

void replay(LVIO &lvio, const YAML::Node &config, const std::string &bag_path, Clock::time_point begin) {
    const auto ros = config["ros"];
    const double playback_rate = ros["offline_playback_rate"].as<double>(0.);
    if (!std::isfinite(playback_rate) || playback_rate < 0.) {
        throw std::invalid_argument("offline_playback_rate must be finite and nonnegative");
    }
    const auto lidar = config["lidar"];
    // Keep camera and IMU delivery moving while scans wait through a long stop.
    const auto lidar_queue_limit = ros["offline_lidar_queue_frames"].as<size_t>(0);
    const auto imu_topic   = ros["imu_topic"].as<std::string>();
    const auto image_topic = ros["image_topic"].as<std::string>();
    const auto lidar_topic = ros["lidar_topic"].as<std::string>();
    const bool use_visual = config["visual"]["is_use_visual"].as<bool>();
    const bool use_lidar = lidar["is_use_lidar"].as<bool>();
    const bool use_depth = use_visual && config["visual"]["is_use_lidar_depth"].as<bool>();
    const bool compressed_image = ros["use_compressed_image"].as<bool>();
    const bool resize_image = ros["resize_image_to_half"].as<bool>(false);
    const bool imu_flu_in_g = ros["livox_imu_flu_accel_in_g"].as<bool>(false);
    const double min_range = lidar["nearest_distance"].as<double>();
    const double max_range = lidar["farthest_distance"].as<double>();
    const int scan_line = lidar["scan_line"].as<int>();
    const int point_filter_stride = pa_lvio_ros2::lidarPointFilterStride(lidar);
    const auto diagnostics = config["runtime_diagnostics"];
    const bool depth_audit = use_depth && diagnostics && diagnostics["enabled"].as<bool>(false) &&
        diagnostics["backend_review"].as<bool>(false) && diagnostics["observation_history"].as<bool>(false);

    rosbag2_storage::StorageOptions storage;
    storage.uri = bag_path;
    storage.storage_id = "sqlite3";
    rosbag2_cpp::Reader reader;
    reader.open(storage, {"cdr", "cdr"});
    rosbag2_storage::StorageFilter filter;
    filter.topics = {imu_topic};
    if (use_visual) {
        filter.topics.push_back(image_topic);
    }
    if (use_lidar || use_depth) {
        filter.topics.push_back(lidar_topic);
    }
    reader.set_filter(filter);

    int64_t first_stamp = 0, last_stamp = 0;
    uint64_t previous_imu_stamp = 0;
    std::size_t imu_count = 0, image_count = 0, lidar_count = 0;
    std::chrono::duration<double> decode_time{};
    while (reader.has_next()) {
        if (!rclcpp::ok()) {
            throw std::runtime_error("Offline replay interrupted");
        }
        waitForInput(lvio, lidar_queue_limit);
        const auto bag_message = reader.read_next();
        last_stamp = bag_message->time_stamp;
        if (first_stamp == 0) {
            first_stamp = last_stamp;
        }
        if (playback_rate > 0.) {
            const std::chrono::duration<double> elapsed((last_stamp - first_stamp) * 1.e-9 / playback_rate);
            std::this_thread::sleep_until(begin + std::chrono::duration_cast<Clock::duration>(elapsed));
        }

        if (bag_message->topic_name == imu_topic) {
            auto imu = deserialize<sensor_msgs::msg::Imu>(*bag_message);
            const auto stamp = sensorTime(imu.header.stamp);
            if (previous_imu_stamp) {
                if (stamp <= previous_imu_stamp) {
                    throw std::runtime_error("IMU stamps must be strictly increasing");
                }
                const auto sample = imuSample(imu, stamp, previous_imu_stamp, imu_flu_in_g);
                while (!lvio.addNewImu(sample)) {
                    if (!rclcpp::ok() || !lvio.isRunning()) {
                        throw std::runtime_error("Interrupted while feeding IMU");
                    }
                    std::this_thread::sleep_for(100us);
                }
            }
            previous_imu_stamp = stamp;
            ++imu_count;
        } else if (bag_message->topic_name == image_topic) {
            const auto decode_begin = Clock::now();
            cv::Mat image;
            uint64_t image_stamp;
            if (compressed_image) {
                const auto message = deserialize<sensor_msgs::msg::CompressedImage>(*bag_message);
                image_stamp = sensorTime(message.header.stamp);
                image = decodeCompressedImage(message);
            } else {
                const auto message = deserialize<sensor_msgs::msg::Image>(*bag_message);
                image_stamp = sensorTime(message.header.stamp);
                image = decodeRawImage(message);
            }
            decode_time += Clock::now() - decode_begin;
            if (image.empty()) {
                throw std::runtime_error("Failed to decode image");
            }
            if (resize_image) {
                cv::resize(image, image, image.size() / 2);
            }
            const double stamp = static_cast<double>(image_stamp) * 1e-9;
            lvio.addNewVisualFrame(visual::VisualFrame::createFrame(stamp, image));
            ++image_count;
        } else if (bag_message->topic_name == lidar_topic) {
            const auto message = deserialize<livox_ros_driver2::msg::CustomMsg>(*bag_message);
            PointCloudCustomPtr raw(new PointCloudCustom);
            PointCloudCustomPtr filtered(new PointCloudCustom);
            double start, end;
            convertLivoxPacket(message.points, sensorTime(message.header.stamp), scan_line, point_filter_stride,
                               min_range * min_range, max_range * max_range, *raw, *filtered, start, end, depth_audit);
            if (!filtered->empty()) {
                if (use_lidar) {
                    lvio.addNewLidarFrame(LidarFrame::createFrame(filtered->front().time, filtered->back().time,
                                                                filtered));
                }
                if (use_depth) {
                    lvio.addNewPointCloud(raw);
                }
            }
            ++lidar_count;
        }
    }
    if (imu_count < 2 || (use_visual && !image_count) || ((use_lidar || use_depth) && !lidar_count)) {
        throw std::runtime_error("Bag is missing one or more configured sensor topics");
    }
    const auto deadline = Clock::now() + 22s;
    while (!lvio.isBufferEmpty()) {
        if (!rclcpp::ok() || Clock::now() >= deadline) {
            throw std::runtime_error("PA-LVIO did not drain the input buffers");
        }
        std::this_thread::sleep_for(10ms);
    }
    const auto elapsed = std::chrono::duration<double>(Clock::now() - begin).count();
    const double bag_seconds = static_cast<double>(last_stamp - first_stamp) * 1e-9;
    std::cout << "OFFLINE_INPUT imu=" << imu_count << " images=" << image_count << " lidar=" << lidar_count
              << " bag_seconds=" << bag_seconds << " feed_seconds=" << elapsed
              << " image_decode_seconds=" << decode_time.count() << std::endl;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "Usage: pa_lvio_ros2_offline CONFIG_YAML ROS2_BAG_DIRECTORY\n";
        return 2;
    }
    rclcpp::init(argc, argv);
    int status = 0;
    try {
        const auto config = YAML::LoadFile(argv[1]);
        if (config["lidar"]["lidar_type"].as<int>() != Livox) {
            throw std::runtime_error("Offline mode requires Livox LiDAR");
        }
        rclcpp::Node::SharedPtr node;
        std::shared_ptr<pa_lvio_ros2::LiveView> view;
        if (config["is_use_visualization"].as<bool>()) {
            node = std::make_shared<rclcpp::Node>("pa_lvio_offline");
            const auto ros = config["ros"];
            const auto scale = ros["rviz_tracking_scale"].as<double>(0.5);
            const auto interval = ros["rviz_tracking_interval_ms"].as<int>(80);
            if (!(scale >= 0.25 && scale <= 1.) || interval < 25 || interval > 1000) {
                throw std::invalid_argument("invalid RViz tracking scale or interval");
            }
            view = std::make_shared<pa_lvio_ros2::LiveView>(*node, config["lidar"]["is_use_lidar"].as<bool>(),
                config["visual"]["is_use_visual"].as<bool>(), scale, std::chrono::milliseconds(interval));
        }
        const auto output = config["outputpath"].as<std::string>();
        std::filesystem::create_directories(output);
        Logging::initialization(true, true, output + "/lvio.log");
        const auto begin = Clock::now();
        LVIO lvio(argv[1], output, view, view, LVIO::TrajectoryFrame::FLU);
        if (!lvio.isRunning()) {
            throw std::runtime_error("Failed to initialize PA-LVIO");
        }
        try {
            replay(lvio, config, argv[2], begin);
        } catch (...) {
            lvio.setFinished();
            throw;
        }
        lvio.setFinished();
        std::cout << "OFFLINE_RESULT elapsed_seconds=" << std::chrono::duration<double>(Clock::now() - begin).count()
                  << std::endl;
        Logging::shutdownLogging();
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    rclcpp::shutdown();
    return status;
}
