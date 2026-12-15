#pragma once

#include "initial/inertial_optimizer.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <stdexcept>

namespace vins_init {

enum class Mode { Legacy, Linear, Map, MapJoint };

struct InitializerConfig {
    Mode mode{Mode::Linear};
    std::string relative_pose{"fundamental"};
    double min_excitation{0.25};
    double min_baseline{0.10};
    size_t window_size{11};
    double max_window_duration{8.};
    size_t min_landmarks{30};
    bool use_static_prior{true};
    bool use_multi_window_prior{false};
    bool enforce_static_consistency{true};
    bool lock_gyro_after_static{true};
    bool use_lidar_scale{false};
    bool use_observability{true};
    bool diagnostics{true};
    int joint_iterations{20};
    double max_gyro_delta{0.15};
    double max_accel_delta{1.5};
    double max_initial_speed{25.};
    InertialOptions inertial;
};

inline InitializerConfig readInitializerConfig(const YAML::Node &config) {
    InitializerConfig out;
    const auto init = config["initialization"];
    const auto imu = config["imu"];
    out.mode = config["visual"]["vins_fusion_initialization"].as<bool>(true) ? Mode::Linear : Mode::Legacy;
    out.inertial.gyro_prior_std = imu["gb_prior_std"].as<double>(1500.) * D2R / 3600.;
    out.inertial.accel_prior_std = imu["ab_prior_std"].as<double>(10000.) * 1.e-5;
    if (!init) {
        return out;
    }
    const auto mode = init["mode"].as<std::string>("vins_linear");
    if (mode == "legacy") { out.mode = Mode::Legacy; }
    else if (mode == "vins_linear") { out.mode = Mode::Linear; }
    else if (mode == "vins_map") { out.mode = Mode::Map; }
    else if (mode == "vins_map_joint") { out.mode = Mode::MapJoint; }
    else { throw std::invalid_argument("unknown initialization.mode: " + mode); }
    out.relative_pose = init["relative_pose"].as<std::string>(out.relative_pose);
    out.window_size = init["window_size"].as<size_t>(out.window_size);
    out.max_window_duration = init["max_window_duration"].as<double>(out.max_window_duration);
    out.min_landmarks = init["min_landmarks"].as<size_t>(out.min_landmarks);
    out.min_excitation = init["min_excitation"].as<double>(out.min_excitation);
    out.min_baseline = init["min_metric_baseline"].as<double>(out.min_baseline);
    out.diagnostics = init["enable_diagnostics"].as<bool>(out.diagnostics);
    out.use_static_prior = init["enable_static_prior"].as<bool>(out.use_static_prior);
    out.use_multi_window_prior = init["enable_multi_window_prior"].as<bool>(false);
    out.enforce_static_consistency = init["enforce_static_consistency"].as<bool>(true);
    out.lock_gyro_after_static = init["lock_gyro_after_static"].as<bool>(true);
    out.use_lidar_scale = init["enable_lidar_scale"].as<bool>(false);
    out.use_observability = init["enable_observability_check"].as<bool>(out.use_observability);
    out.joint_iterations = init["joint_ba_max_iterations"].as<int>(out.joint_iterations);
    auto &opt = out.inertial;
    opt.check_observability = out.use_observability;
    opt.min_information_sigma = init["min_information_sigma"].as<double>(opt.min_information_sigma);
    out.max_gyro_delta = init["max_gyro_delta_rad_s"].as<double>(out.max_gyro_delta);
    out.max_accel_delta = init["max_accel_delta_m_s2"].as<double>(out.max_accel_delta);
    out.max_initial_speed = init["max_initial_speed_m_s"].as<double>(out.max_initial_speed);
    opt.estimate_gyro = init["estimate_gyro_bias"].as<bool>(opt.estimate_gyro);
    opt.estimate_accel = init["estimate_accel_bias"].as<bool>(opt.estimate_accel);
    opt.estimate_gravity = init["estimate_gravity_direction"].as<bool>(opt.estimate_gravity);
    opt.estimate_scale = init["estimate_scale"].as<bool>(opt.estimate_scale);
    opt.iterations = init["inertial_max_iterations"].as<int>(opt.iterations);
    opt.scale_min = init["min_scale"].as<double>(opt.scale_min);
    opt.scale_max = init["max_scale"].as<double>(opt.scale_max);
    opt.max_motion_rms = init["max_whitened_imu_rms"].as<double>(opt.max_motion_rms);
    opt.gyro_prior_std = init["gyro_prior_std_rad_s"].as<double>(opt.gyro_prior_std);
    opt.accel_prior_std = init["accel_prior_std_m_s2"].as<double>(opt.accel_prior_std);
    if (init["gyro_prior_rad_s"]) {
        const auto value = init["gyro_prior_rad_s"].as<vector<double>>();
        if (value.size() != 3) { throw std::invalid_argument("gyro_prior_rad_s requires three values"); }
        opt.gyro_prior = Eigen::Map<const Vector3d>(value.data());
    }
    if (init["accel_prior_m_s2"]) {
        const auto value = init["accel_prior_m_s2"].as<vector<double>>();
        if (value.size() != 3) { throw std::invalid_argument("accel_prior_m_s2 requires three values"); }
        opt.accel_prior = Eigen::Map<const Vector3d>(value.data());
    }
    if (!init["enable_joint_ba"].as<bool>(true) && out.mode == Mode::MapJoint) { out.mode = Mode::Map; }
    if (!init["enable_inertial_map_optimization"].as<bool>(true) && out.mode != Mode::Legacy) { out.mode = Mode::Linear; }
    if ((!init["enable_linear_alignment"].as<bool>(true) && out.mode != Mode::Legacy) ||
        init["estimate_extrinsic"].as<bool>(false) || init["estimate_time_delay"].as<bool>(false)) {
        throw std::invalid_argument("VINS initialization requires linear alignment and fixed camera calibration");
    }
    if ((out.relative_pose != "fundamental" && out.relative_pose != "essential") ||
        out.window_size < 4 || out.window_size > 32 || out.min_landmarks < 15 ||
        !(out.max_window_duration > 0.5 && out.max_window_duration <= 10.) ||
        !(out.min_baseline > 0. && out.min_excitation >= 0.) || opt.iterations < 1 || out.joint_iterations < 1 ||
        !(opt.scale_min > 0. && opt.scale_max > opt.scale_min && opt.max_motion_rms > 0.) ||
        !(opt.gyro_prior_std > 0. && opt.accel_prior_std > 0.) ||
        !(opt.min_information_sigma > 0. && out.max_gyro_delta > 0. && out.max_accel_delta > 0. &&
          out.max_initial_speed > 0.) ||
        !opt.gyro_prior.allFinite() || !opt.accel_prior.allFinite()) {
        throw std::invalid_argument("invalid initialization parameter limits");
    }
    return out;
}

} // namespace vins_init
