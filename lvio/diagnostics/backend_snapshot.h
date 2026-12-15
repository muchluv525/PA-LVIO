#pragma once

#include "common/integration_state.h"

#include <ceres/ceres.h>
#include <yaml-cpp/yaml.h>

#include <cstdint>
#include <deque>
#include <iosfwd>
#include <string>
#include <unordered_map>

class MarginalizationInfo;

namespace backend_diag {

struct FactorMetadata {
    std::int64_t source{-1}, reference{-1}, landmark{-1};
    std::vector<std::uint64_t> observations;
    double depth{NAN}, lidar_depth{NAN}, depth_std{NAN};
    bool cull{};
};

using Metadata = std::unordered_map<ceres::ResidualBlockId, FactorMetadata>;

struct Parameter {
    std::uint64_t state{};
    double time{NAN};
    std::string name;
};

using Parameters = std::unordered_map<const double *, Parameter>;

std::string subtype(const ceres::CostFunction &cost);
bool stationary(const std::string &type);
std::string kernel(const ceres::LossFunction *loss);

struct Codec {
    static YAML::Node encode(const ceres::CostFunction &cost);
    static std::unique_ptr<ceres::CostFunction> decode(const YAML::Node &node);
    static YAML::Node prior(const MarginalizationInfo &info);
    static std::shared_ptr<MarginalizationInfo> decodePrior(const YAML::Node &node);
    static YAML::Node priorInputs(const MarginalizationInfo &info);
    static std::shared_ptr<MarginalizationInfo> priorInfo(const ceres::CostFunction &cost);
    static std::vector<double> sigma(const ceres::CostFunction &cost);
    static Eigen::VectorXd mscComponents(const ceres::CostFunction &cost, const std::vector<double *> &blocks);
    static Eigen::Vector3d normal(const ceres::CostFunction &cost);
};

YAML::Node capture(const ceres::Problem &problem, const ceres::Solver::Options &options, int second_iterations,
                   const Parameters &parameters, const Metadata &metadata, std::uint64_t frame, std::uint64_t id,
                   const std::deque<IntegrationStateData> &states);
void save(const YAML::Node &payload, const std::string &path);
void ablate(const YAML::Node &snapshot, std::ostream &summary, std::ostream &states, std::ostream &groups);
void runFactorSuite(const YAML::Node &plan, const std::string &output);
void ablationHeaders(std::ostream &summary, std::ostream &states, std::ostream &groups);

} // namespace backend_diag
