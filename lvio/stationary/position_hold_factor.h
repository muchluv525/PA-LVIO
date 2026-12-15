#pragma once

#include <Eigen/Core>
#include <ceres/sized_cost_function.h>

namespace backend_diag { struct Codec; }

namespace stationary {

class PositionHoldFactor final : public ceres::SizedCostFunction<3, 7> {
    friend struct ::backend_diag::Codec;
public:
    PositionHoldFactor(const Eigen::Vector3d &reference, double sigma)
        : reference_(reference), inverse_sigma_(1.0 / sigma) {}

    bool Evaluate(const double *const *parameters, double *residuals, double **jacobians) const override {
        const Eigen::Map<const Eigen::Vector3d> position(parameters[0]);
        Eigen::Map<Eigen::Vector3d> residual(residuals);
        residual = (position - reference_) * inverse_sigma_;
        if (jacobians && jacobians[0]) {
            Eigen::Map<Eigen::Matrix<double, 3, 7, Eigen::RowMajor>> jacobian(jacobians[0]);
            jacobian.setZero();
            jacobian.leftCols<3>().diagonal().setConstant(inverse_sigma_);
        }
        return true;
    }

private:
    Eigen::Vector3d reference_;
    double inverse_sigma_;
};

} // namespace stationary
