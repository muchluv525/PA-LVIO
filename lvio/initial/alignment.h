#pragma once

#include "common/integration_state.h"
#include "preintegration/preintegration.h"

#include <optional>

namespace vins_init {

using PreintegrationPtr = std::shared_ptr<PreintegrationBase>;

struct ScaleObservation {
    double value;
    double sigma;
};

struct Alignment {
    double scale{0};
    Vector3d gravity{Vector3d::Zero()};
    Vector3d gyro_bias{Vector3d::Zero()};
    Vector3d accel_bias{Vector3d::Zero()};
    vector<Vector3d> body_velocities;
    double excitation{0};
    double condition{0};
    int rank{0};
};

// The input positions are camera centers in the unscaled SfM frame.
bool align(const vector<Matrix3d> &rotations, const vector<Vector3d> &camera_centers,
           const Vector3d &camera_in_body, double gravity_norm, const vector<PreintegrationPtr> &intervals,
           Alignment &result, double min_excitation = 0.25,
           const std::optional<ScaleObservation> &scale_observation = std::nullopt, bool lock_gyro_seed = false);

} // namespace vins_init
