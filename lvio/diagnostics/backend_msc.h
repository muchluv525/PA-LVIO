#pragma once

#include <ceres/ceres.h>
#include <yaml-cpp/yaml.h>
#include <Eigen/Core>

#include <memory>
#include <vector>

namespace backend_diag {

// Only used by the offline evaluator. Observations are numbered from zero in
// the order of the original ReprojectionFactor children.
struct MscEdit {
    bool include_depth{true};
    std::vector<std::size_t> omitted_observations;
    double depth_sigma_scale{1.};
};

struct MscTrace {
    Eigen::VectorXd before;
    Eigen::VectorXd inverse_depth_jacobian;
    Eigen::VectorXd projected;
    Eigen::MatrixXd nullspace;
    Eigen::MatrixXd retained_jacobian;
    bool valid{};
};

std::unique_ptr<ceres::CostFunction> makeMscShadow(const YAML::Node &cost, const MscEdit &edit);
MscTrace traceMsc(const YAML::Node &cost, const std::vector<double *> &parameters, const MscEdit &edit);

} // namespace backend_diag
