#pragma once

#include "initial/alignment.h"

#include <string>

namespace vins_init {

struct InertialOptions {
    bool estimate_gyro{true};
    bool estimate_accel{true};
    bool estimate_gravity{true};
    bool estimate_scale{true};
    bool check_observability{false};
    double min_information_sigma{0.35};
    int iterations{20};
    double scale_min{1.e-4};
    double scale_max{1.e3};
    double max_motion_rms{8.};
    std::optional<ScaleObservation> lidar_scale;
    std::optional<Vector3d> static_gyro_limit;
    std::optional<Vector3d> static_gravity_direction;
    double static_gravity_std{0.03};
    double gyro_prior_std{0.01};
    double accel_prior_std{0.15};
    Vector3d gyro_prior{Vector3d::Zero()};
    Vector3d accel_prior{Vector3d::Zero()};
};

struct InertialEstimate {
    Vector3d gyro{Vector3d::Zero()};
    Vector3d accel{Vector3d::Zero()};
    Vector3d gravity{Vector3d::Zero()}; // Physical gravity in SfM coordinates.
    vector<Vector3d> velocities;      // World-frame velocities.
    double scale{0};
};

struct InertialQuality {
    double rms_before{0};
    double rms_after{0};
    double elapsed_ms{0};
    int iterations{0};
};

InertialEstimate fromLinear(const vector<Matrix3d> &rotations, const Alignment &result);
vector<PreintegrationPtr> repropagate(const std::shared_ptr<const IntegrationParameters> &parameters,
                                     const vector<PreintegrationPtr> &intervals,
                                     const Vector3d &gyro, const Vector3d &accel, bool shared_bias_model);
bool optimizeInertial(const vector<Matrix3d> &rotations, const vector<Vector3d> &centers, const Vector3d &lever,
                      const std::shared_ptr<const IntegrationParameters> &parameters,
                      const vector<PreintegrationPtr> &intervals, const InertialOptions &options,
                      InertialEstimate &estimate, InertialQuality &quality, std::string &failure);

} // namespace vins_init
