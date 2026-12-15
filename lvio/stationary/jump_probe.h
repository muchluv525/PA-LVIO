#pragma once

#include "common/integration_state.h"
#include "factors/marginalization_info.h"
#include "preintegration/preintegration_base.h"

#include <ceres/ceres.h>
#include <cstdint>
#include <deque>

namespace jump_probe {
using States = std::deque<IntegrationStateData>;
using ImuEdges = std::deque<std::shared_ptr<PreintegrationBase>>;

bool selected(double time);
void event(double time, const char *name, std::uint64_t episode, std::uint64_t anchor,
           const States &states, double duration, const char *reason, std::uint64_t affected = 0);
void graph(double time, const char *stage, const ceres::Problem &problem, const States &states);
void costs(double time, const char *stage, ceres::Problem &problem, const States &states);
void iterations(double time, const char *stage, const ceres::Solver::Summary &summary);
void imu(double time, const ImuEdges &edges, const States &states);
void prior(double time, MarginalizationInfo &info, const States &states, std::size_t removed,
           const std::vector<double *> &parameters, std::size_t zupt, std::size_t relative_position);
void counterfactuals(double time, ceres::Problem &problem, const ceres::Solver::Options &options,
                     const States &states);
} // namespace jump_probe
