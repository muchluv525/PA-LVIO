#include "stationary/condensed_edges.h"

#include "preintegration/imu_zero_velocity_factor.h"
#include "preintegration/preintegration_factor.h"
#include "stationary/relative_position_factor.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace stationary {
namespace {
using State = IntegrationStateData;

std::pair<std::uint64_t, std::uint64_t> key(const State &left, const State &right) {
    return {left.stable_id, right.stable_id};
}

std::vector<int> eliminated(const std::vector<double *> &blocks, const State &middle, const State *right = nullptr) {
    std::vector<int> result;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        if (blocks[i] == middle.pose || blocks[i] == middle.mix ||
            (right && (blocks[i] == right->pose || blocks[i] == right->mix))) {
            result.push_back(static_cast<int>(i));
        }
    }
    return result;
}

void attach(MarginalizationInfo &prior, std::shared_ptr<ceres::CostFunction> cost,
            const std::vector<double *> &blocks, const State &middle, const State *right = nullptr) {
    prior.addResidualBlockInfo(std::make_shared<ResidualBlockInfo>(std::move(cost), nullptr, blocks,
                                                                  eliminated(blocks, middle, right)));
}

} // namespace

std::vector<double *> CondensedEdges::Edge::blocks(State &left, State &right) const {
    std::vector<double *> result;
    for (const auto &[id, pose] : block_ids) {
        if (id != left.stable_id && id != right.stable_id) {
            throw std::logic_error("Stationary bridge has an invalid endpoint");
        }
        auto &state = id == left.stable_id ? left : right;
        result.push_back(pose ? state.pose : state.mix);
    }
    return result;
}

bool CondensedEdges::has(const State &left, const State &right) const {
    return edges_.count(key(left, right));
}

bool CondensedEdges::allowRemoval(const States &states, const Edges &imu, std::size_t index,
                                  bool auxiliary, bool zupt, double velocity_std,
                                  double left_sigma, double right_sigma) {
    if (index == 0 || index >= imu.size() || states.size() != imu.size() + 1) return false;
    const auto &before = states[index - 1];
    const auto &middle = states[index];
    const auto &after = states[index + 1];
    const auto left_edge = edges_.find(key(before, middle));
    const auto right_edge = edges_.find(key(middle, after));
    if (!auxiliary && !zupt && left_sigma <= 0.0 && right_sigma <= 0.0 &&
        left_edge == edges_.end() && right_edge == edges_.end()) {
        return true;
    }

    // The information object copies each linearization point before the deque changes.
    auto copy = std::array<State, 3>{before, middle, after};
    auto info = std::make_shared<MarginalizationInfo>();
    std::unordered_map<long, long> all_ids;
    std::unordered_map<long, double *> addresses;
    for (auto &state : copy) {
        for (auto *p : {state.pose, state.mix}) {
            const auto id = static_cast<long>(all_ids.size());
            all_ids.emplace(reinterpret_cast<long>(p), id);
            addresses.emplace(id, p);
        }
    }
    info->updateParamtersIds(all_ids);
    for (std::size_t side = 0; side < 2; ++side) {
        auto &left = copy[side];
        auto &right = copy[side + 1];
        const auto original = edges_.find(key(left, right));
        if (original != edges_.end()) {
            attach(*info, std::make_shared<StationaryBridgeFactor>(original->second.info),
                   original->second.blocks(left, right), copy[1]);
            continue;
        }
        attach(*info, std::make_shared<PreintegrationFactor>(imu[index - 1 + side]),
               {left.pose, left.mix, right.pose, right.mix}, copy[1]);
        const double sigma = side == 0 ? left_sigma : right_sigma;
        if (sigma > 0.0) {
            attach(*info, std::make_shared<RelativePositionFactor>(sigma), {left.pose, right.pose}, copy[1]);
        }
    }
    if (zupt) {
        attach(*info, std::make_shared<ImuZeroVelocityFactor>(velocity_std), {copy[1].mix}, copy[1]);
    }
    if (!info->marginalization() || !info->linearizedJacobians().allFinite() ||
        !info->linearizedResiduals().allFinite()) {
        return false;
    }
    Edge bridge{info, {}};
    for (auto *p : info->getParamterBlocks(addresses)) {
        if (p == copy[0].pose || p == copy[0].mix) {
            bridge.block_ids.emplace_back(before.stable_id, p == copy[0].pose);
        } else if (p == copy[2].pose || p == copy[2].mix) {
            bridge.block_ids.emplace_back(after.stable_id, p == copy[2].pose);
        } else {
            return false;
        }
    }
    edges_.erase(key(before, middle));
    edges_.erase(key(middle, after));
    edges_.emplace(key(before, after), std::move(bridge));
    return true;
}

bool CondensedEdges::add(ceres::Problem &problem, State &left, State &right) const {
    const auto edge = edges_.find(key(left, right));
    if (edge == edges_.end()) return false;
    problem.AddResidualBlock(new StationaryBridgeFactor(edge->second.info), nullptr, edge->second.blocks(left, right));
    return true;
}

bool CondensedEdges::add(MarginalizationInfo &prior, State &left, State &right, bool remove_right) const {
    const auto edge = edges_.find(key(left, right));
    if (edge == edges_.end()) return false;
    attach(prior, std::make_shared<StationaryBridgeFactor>(edge->second.info), edge->second.blocks(left, right),
           left, remove_right ? &right : nullptr);
    return true;
}

void CondensedEdges::forget(std::uint64_t id) {
    for (auto edge = edges_.begin(); edge != edges_.end();) {
        if (edge->first.first == id || edge->first.second == id) {
            edge = edges_.erase(edge);
        } else {
            ++edge;
        }
    }
}

} // namespace stationary
