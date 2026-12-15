#pragma once

#include "common/integration_state.h"
#include "factors/marginalization_factor.h"
#include "preintegration/preintegration_base.h"

#include <ceres/problem.h>
#include <deque>
#include <map>

namespace stationary {

// A retired auxiliary node is represented by one factor between the surviving
// endpoints. Its parameter block addresses are resolved afresh after every erase.
class CondensedEdges {
public:
    using States = std::deque<IntegrationStateData>;
    using Edges = std::deque<std::shared_ptr<PreintegrationBase>>;

    bool allowRemoval(const States &states, const Edges &edges, std::size_t index,
                      bool auxiliary, bool zupt, double velocity_std, double left_sigma, double right_sigma);
    bool has(const IntegrationStateData &left, const IntegrationStateData &right) const;
    bool add(ceres::Problem &problem, IntegrationStateData &left, IntegrationStateData &right) const;
    bool add(MarginalizationInfo &prior, IntegrationStateData &left, IntegrationStateData &right,
             bool remove_right) const;
    void forget(std::uint64_t id);

private:
    struct Edge {
        std::shared_ptr<MarginalizationInfo> info;
        std::vector<std::pair<std::uint64_t, bool>> block_ids;
        std::vector<double *> blocks(IntegrationStateData &left, IntegrationStateData &right) const;
    };
    using Key = std::pair<std::uint64_t, std::uint64_t>;
    std::map<Key, Edge> edges_;
};

class StationaryBridgeFactor final : public MarginalizationFactor {
public:
    using MarginalizationFactor::MarginalizationFactor;
};

} // namespace stationary
