#pragma once

#include "stationary/recovery.h"
#include <ceres/sized_cost_function.h>

namespace backend_diag { struct Codec; }

namespace stationary {

class RelativePositionFactor final : public ceres::SizedCostFunction<3, 7, 7> {
    friend struct ::backend_diag::Codec;
public:
    explicit RelativePositionFactor(double sigma) : sigma_(sigma) {}

    bool Evaluate(const double *const *parameters, double *residuals, double **jacobians) const override {
        const Eigen::Map<const Eigen::Vector3d> first(parameters[0]), last(parameters[1]);
        Eigen::Map<Eigen::Vector3d> residual(residuals);
        residual = relativePositionError(first, last, sigma_);
        if (jacobians) {
            for (int i = 0; i < 2; ++i) {
                if (jacobians[i]) {
                    Eigen::Map<Eigen::Matrix<double, 3, 7, Eigen::RowMajor>> J(jacobians[i]);
                    J.setZero();
                    J.leftCols<3>().diagonal().setConstant((i == 0 ? -1.0 : 1.0) / sigma_);
                }
            }
        }
        return true;
    }

private:
    double sigma_;
};

} // namespace stationary
