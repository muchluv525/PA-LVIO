#include "stationary/condensed_edges.h"

#include "factors/pose_manifold.h"
#include "preintegration/imu_zero_velocity_factor.h"
#include "preintegration/preintegration.h"
#include "preintegration/preintegration_factor.h"
#include "stationary/relative_position_factor.h"
#include "stationary/recovery.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <string_view>

namespace {
using stationary::CondensedEdges;

struct Sample {
    CondensedEdges::States states;
    CondensedEdges::Edges edges;
};

Sample input() {
    auto params = std::make_shared<IntegrationParameters>();
    params->gravity.setZero();
    params->acc_vrw = 0.02;
    params->gyr_arw = 0.001;
    params->acc_bias_std = 0.01;
    params->gyr_bias_std = 0.0001;
    params->corr_time = 100.0;
    Sample sample;
    for (int k = 0; k < 3; ++k) {
        IntegrationState state;
        state.time = k;
        state.q.setIdentity();
        sample.states.push_back(Preintegration::stateToData(state));
        if (k == 2) break;
        IMU imu{};
        imu.time = k;
        imu.dt = 0.005;
        imu.dtheta.setZero();
        imu.dvel = {0.001, 0, 0};
        auto edge = Preintegration::createPreintegration(params, imu, state);
        for (int i = 1; i <= 200; ++i) {
            imu.time = k + i * imu.dt;
            edge->addNewImu(imu);
        }
        sample.edges.push_back(std::move(edge));
    }
    return sample;
}

Eigen::Vector3d optimize(CondensedEdges::States &states, CondensedEdges::Edges &edges,
                         const CondensedEdges &bridge, bool full, double right_sigma = 0.0) {
    ceres::Problem problem;
    for (auto &state : states) {
        problem.AddParameterBlock(state.pose, 7, new PoseManifold());
        problem.AddParameterBlock(state.mix, 9);
    }
    problem.SetParameterBlockConstant(states.front().pose);
    problem.SetParameterBlockConstant(states.front().mix);
    for (std::size_t i = 0; i + 1 < states.size(); ++i) {
        auto &first = states[i];
        auto &last = states[i + 1];
        if (!bridge.add(problem, first, last)) {
            problem.AddResidualBlock(new PreintegrationFactor(edges[i]), nullptr,
                                     first.pose, first.mix, last.pose, last.mix);
        }
    }
    if (full) {
        problem.AddResidualBlock(new ImuZeroVelocityFactor(0.03), nullptr, states[1].mix);
        problem.AddResidualBlock(new stationary::RelativePositionFactor(0.05), nullptr,
                                 states[0].pose, states[1].pose);
        if (right_sigma > 0.0) {
            problem.AddResidualBlock(new stationary::RelativePositionFactor(right_sigma), nullptr,
                                     states[1].pose, states[2].pose);
        }
    }
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR;
    options.max_num_iterations = 30;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    if (!summary.IsSolutionUsable()) {
        throw std::runtime_error(summary.BriefReport());
    }
    return Eigen::Map<const Eigen::Vector3d>(states.back().pose);
}

} // namespace

int main(int argc, char **argv) {
    auto original = input();
    auto removed = original;
    auto original_edges = input();
    const stationary::CondensedEdges empty;
    const bool raw_only = argc > 1 && std::string_view(argv[1]) == "--drop";
    const bool auxiliary = !(argc > 1 && std::string_view(argv[1]) == "--stationary-visual");
    const double right_sigma = auxiliary ? 0.0 : 0.07;
    const auto reference = optimize(original.states, original_edges.edges, empty, true, right_sigma);
    stationary::CondensedEdges bridge;
    if (!raw_only && !bridge.allowRemoval(removed.states, removed.edges, 1, auxiliary, true, 0.03, 0.05, right_sigma)) {
        std::cerr << "Elimination did not create a valid endpoint factor\n";
        return 1;
    }
    std::vector<double *> prior;
    if (!stationary::eraseStatePreservingPrior(removed.states, 1, prior)) {
        return 1;
    }
    if (!bridge.has(removed.states.front(), removed.states.back())) {
        const auto &samples = removed.edges[1]->imuBuffer();
        for (std::size_t i = 1; i < samples.size(); ++i) removed.edges[0]->addNewImu(samples[i]);
    }
    removed.edges.pop_back();
    const auto estimated = optimize(removed.states, removed.edges, bridge, false);
    const double error = (estimated - reference).norm();
    std::cout << "explicit " << reference.transpose() << " retained " << estimated.transpose()
              << " error " << error << '\n';
    return error < 0.001 ? 0 : 1;
}
