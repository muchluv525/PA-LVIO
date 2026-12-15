#pragma once

#include "common/integration_state.h"
#include "common/types.h"

#include <algorithm>
#include <cmath>
#include <deque>

namespace vins_init {

using ImuWindow = std::deque<std::pair<IMU, IntegrationState>>;

// Each input increment covers the sample interval ending at its timestamp.
inline bool sliceImu(const ImuWindow &window, double start, double end, double max_gap, vector<IMU> &samples) {
    samples.clear();
    if (window.size() < 2 || !std::isfinite(start) || !std::isfinite(end) ||
        start >= end || start < window.front().first.time || end > window.back().first.time) {
        return false;
    }
    auto it = std::upper_bound(window.begin(), window.end(), start,
                               [](double time, const auto &sample) { return time < sample.first.time; });
    if (it == window.begin() || it == window.end()) {
        return false;
    }
    double previous = std::prev(it)->first.time;
    const auto valid = [max_gap](const IMU &imu) {
        return std::isfinite(imu.dt) && imu.dt > 0. && imu.dt <= max_gap &&
               imu.dtheta.allFinite() && imu.dvel.allFinite();
    };
    if (start == previous) {
        const auto &sample = std::prev(it)->first;
        if (!valid(sample)) {
            return false;
        }
        samples.push_back(sample);
    } else {
        auto sample = it->first;
        if (!valid(sample) || sample.time - previous > max_gap) {
            return false;
        }
        const double fraction = (start - previous) / sample.dt;
        sample.time = start;
        sample.dt = start - previous;
        sample.dtheta *= fraction;
        sample.dvel *= fraction;
        samples.push_back(sample);
    }
    double cursor = start;
    for (; it != window.end() && cursor < end; ++it) {
        const auto &raw = it->first;
        if (!valid(raw) || raw.time <= previous || raw.time - previous > max_gap) {
            samples.clear();
            return false;
        }
        const double stop = std::min(raw.time, end);
        const double dt = stop - cursor;
        samples.push_back(IMU{.time = stop, .dt = dt, .dtheta = (dt / raw.dt) * raw.dtheta,
                              .dvel = (dt / raw.dt) * raw.dvel});
        cursor = stop;
        previous = raw.time;
    }
    return cursor == end && samples.size() >= 2;
}

// A stationary segment informs gyro bias only. Its accelerometer mean alone
// cannot separate gravity tilt from three-axis offset.
inline bool stationaryGyroPrior(const ImuWindow &window, double end, double gravity_norm,
                                const Vector3d &calibrated_gyro, Vector3d &mean_gyro) {
    vector<IMU> samples;
    if (!sliceImu(window, end - 0.65, end, 0.03, samples)) {
        return false;
    }
    Vector3d acc = Vector3d::Zero();
    Vector3d acc2 = Vector3d::Zero();
    Vector3d gyro = Vector3d::Zero();
    Vector3d gyro2 = Vector3d::Zero();
    double total = 0.;
    for (size_t i = 1; i < samples.size(); ++i) {
        const auto &sample = samples[i];
        total += sample.dt;
        acc += sample.dvel;
        gyro += sample.dtheta;
        acc2 += sample.dvel.array().square().matrix() / sample.dt;
        gyro2 += sample.dtheta.array().square().matrix() / sample.dt;
    }
    gyro /= total;
    acc /= total;
    if ((gyro - calibrated_gyro).norm() > 0.025 || std::abs(acc.norm() - gravity_norm) > 0.25 ||
        (acc2 / total - acc.cwiseAbs2()).cwiseMax(0.).maxCoeff() > 0.08 * 0.08 ||
        (gyro2 / total - gyro.cwiseAbs2()).cwiseMax(0.).maxCoeff() > 0.012 * 0.012) {
        return false;
    }
    mean_gyro = gyro;
    return true;
}

} // namespace vins_init
