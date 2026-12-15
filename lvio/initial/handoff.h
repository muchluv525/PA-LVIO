#pragma once

#include "initial/alignment.h"

#include <cmath>

namespace vins_init {

inline bool prepareHandoffIntervals(const std::shared_ptr<const IntegrationParameters> &parameters,
                                    const vector<IntegrationState> &states, vector<PreintegrationPtr> &intervals) {
    if (states.empty() || intervals.size() + 1 != states.size()) {
        return false;
    }
    vector<PreintegrationPtr> staged;
    for (size_t i = 0; i < intervals.size(); ++i) {
        if (!intervals[i]) {
            return false;
        }
        const auto &samples = intervals[i]->imuBuffer();
        const auto &state = states[i];
        if (samples.size() < 2 || std::abs(samples.front().time - state.time) > 1.e-6 ||
            std::abs(samples.back().time - states[i+1].time) > 1.e-6 || !state.bg.allFinite() || !state.ba.allFinite()) {
            return false;
        }
        auto interval = Preintegration::createPreintegration(parameters, samples.front(), state);
        for (size_t k = 1; k < samples.size(); ++k) {
            interval->addNewImu(samples[k]);
        }
        const auto &propagated = interval->currentState();
        if (std::abs(interval->deltaTime() - (states[i+1].time - state.time)) > 1.e-6 ||
            propagated.time != samples.back().time || !propagated.p.allFinite() || !propagated.v.allFinite() ||
            !propagated.q.coeffs().allFinite() || !interval->deltaState().bg.isApprox(state.bg, 1.e-9) ||
            !interval->deltaState().ba.isApprox(state.ba, 1.e-9)) {
            return false;
        }
        staged.push_back(std::move(interval));
    }
    intervals.swap(staged);
    return true;
}

} // namespace vins_init
