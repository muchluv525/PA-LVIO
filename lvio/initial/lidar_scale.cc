#include "initial/lidar_scale.h"
#include "initial/lidar_motion.h"

#include <algorithm>
#include <cmath>

namespace vins_init {
namespace {

constexpr double kMinPairInterval = 0.24;
constexpr double kMaxPairInterval = 0.55;
constexpr double kResidualFloor = 0.025;

Pose interpolate(double time, const vector<double> &times, const vector<Matrix3d> &rotations,
                 const vector<Vector3d> &centers) {
    const auto i = std::distance(times.begin(), std::upper_bound(times.begin(), times.end(), time));
    if (i == 0) {
        return {rotations.front(), centers.front()};
    }
    if (i == static_cast<decltype(i)>(times.size())) {
        return {rotations.back(), centers.back()};
    }
    const double fraction = (time - times[i - 1]) / (times[i] - times[i - 1]);
    return {Quaterniond(rotations[i - 1]).slerp(fraction, Quaterniond(rotations[i])).toRotationMatrix(),
            (1. - fraction) * centers[i - 1] + fraction * centers[i]};
}

struct Equation {
    Vector3d direction;
    Vector3d displacement;
    Matrix3d weight;
};

} // namespace

std::optional<ScaleObservation> estimateLidarScale(const vector<TimedLidarScan> &scans,
    const vector<double> &times, const vector<Matrix3d> &rotations, const vector<Vector3d> &centers,
    const Pose &camera_in_body, const Pose &lidar_in_body, LidarScaleDiagnostics &diagnostics) {
    vector<Equation> equations;
    const Vector3d lever = lidar_in_body.t - camera_in_body.t;
    const TimedLidarScan *previous = nullptr;
    for (const auto &scan : scans) {
        if (scan.time < times.front() || scan.time > times.back()) {
            continue;
        }
        if (!previous || scan.time - previous->time > kMaxPairInterval) {
            previous = &scan;
            continue;
        }
        if (scan.time - previous->time < kMinPairInterval) {
            continue;
        }
        const auto left = interpolate(previous->time, times, rotations, centers);
        const auto right = interpolate(scan.time, times, rotations, centers);
        const Matrix3d from_world = (left.R * lidar_in_body.R).transpose();
        const Matrix3d visual_rotation = from_world * right.R * lidar_in_body.R;
        const auto motion = estimateLidarMotion(*previous->frame->rawPointCloud(), *scan.frame->rawPointCloud());
        previous = &scan;
        ++diagnostics.pairs;
        if (!motion.valid || motion.translation_rank == 0 ||
            Eigen::AngleAxisd(visual_rotation.transpose() * motion.rotation).angle() > 0.15) {
            continue;
        }
        const auto &information = motion.translation_information;
        const double strongest_direction = information.trace();
        if (!information.allFinite() || strongest_direction <= 0.) {
            continue;
        }
        const Matrix3d weight = information / (strongest_direction * std::pow(std::max(kResidualFloor, motion.rms), 2));
        const Vector3d direction = from_world * (right.t - left.t);
        const Vector3d displacement = motion.translation - from_world * (right.R - left.R) * lever;
        if (direction.dot(weight * direction) <= 1.e-4) {
            continue;
        }
        equations.push_back({direction, displacement, weight});
    }
    diagnostics.observable_pairs = equations.size();
    if (equations.size() < 2) {
        return std::nullopt;
    }

    double scale = 0.;
    double information = 0.;
    double normalized_error = 0.;
    for (int iteration = 0; iteration < 3; ++iteration) {
        double rhs = 0.;
        information = 0.;
        for (const auto &equation : equations) {
            const Vector3d error = scale * equation.direction - equation.displacement;
            const double norm = std::sqrt(std::max(0., error.dot(equation.weight * error)));
            const double huber = iteration == 0 || norm <= 2.5 ? 1. : 2.5 / norm;
            const Vector3d projected = huber * equation.weight * equation.direction;
            rhs += projected.dot(equation.displacement);
            information += projected.dot(equation.direction);
        }
        scale = rhs / information;
    }
    for (const auto &equation : equations) {
        const Vector3d error = scale * equation.direction - equation.displacement;
        normalized_error += error.dot(equation.weight * error);
    }
    diagnostics.rms = std::sqrt(std::max(0., normalized_error / equations.size()));
    const double sigma = std::max(1., diagnostics.rms) / std::sqrt(information);
    if (!std::isfinite(scale) || !std::isfinite(sigma) || scale <= 0. || sigma / scale > 0.45 ||
        diagnostics.rms > 3.) {
        return std::nullopt;
    }
    return ScaleObservation{scale, sigma};
}

} // namespace vins_init
