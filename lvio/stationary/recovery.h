#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <deque>
#include <map>
#include <vector>

namespace stationary {

class Recovery {
public:
    static bool due(double time, double previous, std::uint64_t episode, double confirmed_since,
                    double period = 0.25) {
        return episode != 0 && time >= confirmed_since && time - previous >= period;
    }

    void mark(std::uint64_t id, std::uint64_t episode) {
        if (episode) {
            episodes_[id] = episode;
        }
    }

    void forget(std::uint64_t id) { episodes_.erase(id); }
    bool has(std::uint64_t id) const { return episodes_.find(id) != episodes_.end(); }

    std::uint64_t diagnosticEpisode(std::uint64_t id) const {
        const auto it = episodes_.find(id);
        return it == episodes_.end() ? 0 : it->second;
    }

    bool sameEpisode(std::uint64_t first, std::uint64_t second) const {
        const auto first_episode = episodes_.find(first);
        const auto second_episode = episodes_.find(second);
        return first_episode != episodes_.end() && second_episode != episodes_.end() &&
               first_episode->second == second_episode->second;
    }

private:
    std::map<std::uint64_t, std::uint64_t> episodes_;
};

inline Eigen::Vector3d relativePositionError(const Eigen::Vector3d &first, const Eigen::Vector3d &last,
                                            double sigma) {
    return (last - first) / sigma;
}

template <class State>
bool eraseStatePreservingPrior(std::deque<State> &states, std::size_t index, std::vector<double *> &prior) {
    if (index >= states.size()) {
        return false;
    }
    struct Binding {
        std::size_t slot;
        std::size_t state;
        bool pose;
    };
    std::vector<Binding> bindings;
    for (std::size_t slot = 0; slot < prior.size(); ++slot) {
        for (std::size_t state = 0; state < states.size(); ++state) {
            const bool pose = prior[slot] == states[state].pose;
            if (pose || prior[slot] == states[state].mix) {
                if (state == index) {
                    return false;
                }
                bindings.push_back({slot, state, pose});
                break;
            }
        }
    }
    states.erase(states.begin() + index);
    for (const auto &binding : bindings) {
        auto &state = states[binding.state - (binding.state > index)];
        prior[binding.slot] = binding.pose ? state.pose : state.mix;
    }
    return true;
}

} // namespace stationary
