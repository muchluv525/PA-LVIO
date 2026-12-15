#include "visual/camera.h"

#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudaoptflow.hpp>
#include <opencv2/imgcodecs.hpp>
#include <yaml-cpp/yaml.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>

namespace {
struct Input {
    cv::Mat raw, equalized;
    cv::cuda::GpuMat gpu;
    double time{};
};

cv::Point2f point(const YAML::Node &n) {
    return {n[0].as<float>(), n[1].as<float>()};
}

Eigen::Vector3d vector(const YAML::Node &n) {
    return {n[0].as<double>(), n[1].as<double>(), n[2].as<double>()};
}

Eigen::Quaterniond quaternion(const YAML::Node &n) {
    return {n[3].as<double>(), n[0].as<double>(), n[1].as<double>(), n[2].as<double>()};
}

void save(const std::filesystem::path &dir, const YAML::Node &plan) {
    auto camera = visual::Camera::createCamera(plan["intrinsic"].as<std::vector<double>>(),
        plan["distortion"].as<std::vector<double>>(), plan["resolution"].as<std::vector<int>>());
    auto clahe = cv::cuda::createCLAHE(3., {21, 21});
    std::map<std::int64_t, Input> frames;
    for (const auto &frame : plan["images"]) {
        const auto id = frame["id"].as<std::int64_t>();
        auto &entry = frames[id];
        entry.raw = cv::imread(frame["path"].as<std::string>(), cv::IMREAD_GRAYSCALE);
        entry.time = frame["time"].as<double>();
        if (entry.raw.empty()) throw std::runtime_error("missing grayscale image");
        entry.gpu.upload(entry.raw);
        clahe->apply(entry.gpu, entry.gpu);
        entry.gpu.download(entry.equalized);
        cv::imwrite((dir / ("clahe-" + std::to_string(id) + ".png")).string(), entry.equalized);
    }
    std::ofstream out(dir / "frame_pair_cuda.csv");
    if (!out) throw std::runtime_error("cannot write CUDA results");
    out << std::setprecision(17)
        << "frame_id,optimization_id,sensor_time,factor_id,landmark_id,source_frame_id,observation_frame_id,state_id,"
           "scan_id,map_generation,origin,mode,step,step_source_image,step_target_image,step_source_time,step_target_time,"
           "start_x,start_y,prediction_x,prediction_y,forward_x,forward_y,forward_status,cuda_patch_error,"
           "reverse_initial_x,reverse_initial_y,reverse_x,reverse_y,reverse_status,fb_px,accepted,initial_to_final_px,"
           "endpoint_error_px,pyramid_levels,window_px,iteration_limit,pose_source,cam_p_x,cam_p_y,cam_p_z,cam_q_x,cam_q_y,cam_q_z,cam_q_w\n";
    std::array<cv::Ptr<cv::cuda::SparsePyrLKOpticalFlow>, 2> lk{
        cv::cuda::SparsePyrLKOpticalFlow::create({21, 21}, 1, 30, true),
        cv::cuda::SparsePyrLKOpticalFlow::create({21, 21}, 3, 30, true)};
    for (const auto &entry : plan["tracks"]) {
        for (int mode : {0, 1}) {
            auto cursor = point(entry["raw_start"]);
            const auto final = point(entry["raw_target"]);
            const Eigen::Vector3d world = vector(entry["world"]);
            const auto steps = entry["steps"];
            bool previous_valid = true;
            for (std::size_t i = 1; i < steps.size() && previous_valid; ++i) {
                const auto source = steps[i-1], target = steps[i];
                const auto frame0 = source["image"].as<std::int64_t>(), frame1 = target["image"].as<std::int64_t>();
                const auto r0 = quaternion(source["q"]), r1 = quaternion(target["q"]);
                const auto p1 = vector(target["p"]);
                cv::Point2f prediction;
                if (mode == 0) {
                    prediction = camera->cam2pixel(r1.inverse() * (world - p1));
                } else {
                    std::vector<cv::Point2f> rectified{cursor};
                    camera->undistortPoints(rectified);
                    prediction = camera->cam2pixel(r1.inverse() * (r0 * camera->pixel2cam(rectified[0])));
                }
                camera->distortPoint(prediction);
                if (!std::isfinite(prediction.x) || !std::isfinite(prediction.y)) break;
                cv::cuda::GpuMat start(std::vector<cv::Point2f>{cursor});
                cv::cuda::GpuMat match(std::vector<cv::Point2f>{prediction});
                cv::cuda::GpuMat forward, reverse, errors;
                lk[mode]->calc(frames.at(frame0).gpu, frames.at(frame1).gpu, start, match, forward, errors);
                lk[mode]->calc(frames.at(frame1).gpu, frames.at(frame0).gpu, match, start, reverse);
                std::vector<cv::Point2f> matches, reversed;
                std::vector<unsigned char> fwd, rev;
                std::vector<float> cost;
                match.download(matches);
                start.download(reversed);
                forward.download(fwd);
                reverse.download(rev);
                errors.download(cost);
                const auto end = matches.at(0), back = reversed.at(0);
                const double fb = cv::norm(back - cursor);
                constexpr int border = 5;
                const auto &im = frames.at(frame1).raw;
                const bool accepted = fwd.at(0) && rev.at(0) && fb < .5 && end.x >= border && end.y >= border &&
                                      end.x <= im.cols - border && end.y <= im.rows - border;
                out << plan["frame_id"].as<std::uint64_t>() << ',' << plan["optimization_id"].as<unsigned>() << ','
                    << plan["sensor_time"].as<double>() << ',' << entry["factor_id"].as<unsigned>() << ','
                    << entry["landmark_id"].as<unsigned>() << ',' << entry["source_frame_id"].as<unsigned>() << ','
                    << entry["observation_frame_id"].as<unsigned>() << ',' << entry["state_id"].as<unsigned>() << ",,,"
                    << "targeted_cuda_recheck," << (mode == 0 ? "map_ins_position" : "reference_ins_rotation") << ','
                    << i << ',' << frame0 << ',' << frame1 << ',' << frames.at(frame0).time << ',' << frames.at(frame1).time
                    << ',' << cursor.x << ',' << cursor.y << ',' << prediction.x << ',' << prediction.y << ',' << end.x
                    << ',' << end.y << ',' << static_cast<int>(fwd.at(0)) << ',' << (fwd.at(0) ? cost.at(0) : NAN)
                    << ',' << cursor.x << ',' << cursor.y << ',' << back.x << ',' << back.y << ','
                    << static_cast<int>(rev.at(0)) << ',' << fb << ',' << accepted << ',' << cv::norm(end - prediction)
                    << ',' << (i + 1 == steps.size() ? cv::norm(end - final) : NAN) << ',' << (mode == 0 ? 1 : 3)
                    << ",21,30,archived_trajectory_pose_not_original_tracking_prediction,"
                    << p1.x() << ',' << p1.y() << ',' << p1.z() << ',' << r1.x() << ',' << r1.y() << ',' << r1.z()
                    << ',' << r1.w() << '\n';
                previous_valid = accepted;
                cursor = end;
            }
        }
    }
    if (!out) throw std::runtime_error("CUDA audit output was incomplete");
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 3) throw std::runtime_error("Usage: pa_lvio_frame_pair_audit PLAN.yaml OUTPUT_DIRECTORY");
        if (cv::cuda::getCudaEnabledDeviceCount() <= 0) throw std::runtime_error("OpenCV CUDA device unavailable");
        std::filesystem::create_directories(argv[2]);
        save(argv[2], YAML::LoadFile(argv[1]));
    } catch (const std::exception &error) {
        std::cerr << "Frame-pair audit: " << error.what() << '\n';
        return 1;
    }
}
