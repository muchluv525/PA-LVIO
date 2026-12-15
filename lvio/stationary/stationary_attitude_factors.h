#pragma once

#include "common/rotation.h"

#include <Eigen/Geometry>
#include <ceres/autodiff_cost_function.h>
#include <ceres/sized_cost_function.h>

namespace backend_diag { struct Codec; }

namespace stationary {

class AttitudeHold final : public ceres::SizedCostFunction<3, 7> {
    friend struct ::backend_diag::Codec;
public:
    AttitudeHold(const Eigen::Quaterniond &reference, double sigma)
        : reference_(reference), inverse_std_(1.0 / sigma) {}

    bool Evaluate(const double *const *parameters, double *result, double **jacobians) const override {
        const Eigen::Map<const Eigen::Quaterniond> rotation(parameters[0] + 3);
        const Eigen::Quaterniond difference = reference_.conjugate() * rotation;
        const double weight = difference.w() < 0. ? -inverse_std_ : inverse_std_;
        Eigen::Map<Eigen::Vector3d> residual(result);
        residual = 2. * weight * difference.vec();
        if (jacobians && jacobians[0]) {
            Eigen::Map<Eigen::Matrix<double, 3, 7, Eigen::RowMajor>> jacobian(jacobians[0]);
            jacobian.setZero();
            // PoseManifold uses a right rotation perturbation in its three attitude columns.
            jacobian.block<3, 3>(0, 3) =
                weight * (difference.w() * Eigen::Matrix3d::Identity() + Rotation::skewSymmetric(difference.vec()));
        }
        return true;
    }

private:
    Eigen::Quaterniond reference_;
    double inverse_std_;
};

struct GyroBiasAtRest {
    Eigen::Vector3d mean;
    double inverse_std;

    template <typename T>
    bool operator()(const T *mix, T *result) const {
        const Eigen::Map<const Eigen::Matrix<T, 3, 1>> bias(mix + 3);
        Eigen::Map<Eigen::Matrix<T, 3, 1>> residual(result);
        residual = T(inverse_std) * (bias - mean.cast<T>());
        return true;
    }
};

} // namespace stationary
