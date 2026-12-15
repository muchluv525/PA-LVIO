#pragma once

#include "initial/alignment.h"

#include <ceres/ceres.h>

namespace vins_init {

struct InformationBlock {
    double *data;
    const char *label;
    double perturbation;
};

// IDs contain sensor factors only. Ceres evaluates tangent-space Jacobians
// with the accepted gauge, before any bias-prior factors are counted.
bool measurementInformation(ceres::Problem &problem, const vector<ceres::ResidualBlockId> &ids,
                            const vector<double *> &nuisance, const vector<InformationBlock> &interest,
                            const vector<double *> &landmarks, double min_sigma, const char *stage);

bool stateQuality(const vector<IntegrationState> &states, const Vector3d &gravity,
                  const Vector3d &linear_gravity, const Vector3d &gyro_prior, const Vector3d &accel_prior,
                  double max_gyro_delta, double max_accel_delta, double max_speed, std::string &reason);

} // namespace vins_init
