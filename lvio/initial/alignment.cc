/*
 * Adapted from VINS-Fusion initial_aligment.cpp, commit be55a937a57436548ddfb1bd324bc1e9a9e828e0.
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology.
 * Author: Qin Tong (qintonguav@gmail.com)
 * Licensed under the GNU General Public License v3.0.
 *
 * The VINS alignment equations use PA-LVIO's preintegrated increments and
 * gyro-bias Jacobian. Solve the stacked equations directly with pivoted QR.
 */

#include "initial/alignment.h"
#include "common/logging.h"

#include <Eigen/QR>
#include <Eigen/SVD>
#include <cmath>

namespace vins_init {
namespace {

Eigen::VectorXd solveTranslation(const vector<Matrix3d> &rotations, const vector<Vector3d> &centers,
                                 const Vector3d &lever, const vector<PreintegrationPtr> &intervals,
                                 const Vector3d &gravity, const Eigen::MatrixXd &basis, Alignment &quality,
                                 const std::optional<ScaleObservation> &scale_observation) {
    const int frames = static_cast<int>(rotations.size());
    const int gravity_dim = static_cast<int>(basis.cols());
    const int scale_col = 3 * frames + gravity_dim;
    const int motion_rows = 6 * (frames - 1);
    Eigen::MatrixXd system = Eigen::MatrixXd::Zero(motion_rows + (scale_observation ? 1 : 0), scale_col + 1);
    Eigen::VectorXd rhs(system.rows());
    for (int i = 0; i + 1 < frames; ++i) {
        const auto &interval = intervals[i];
        const double dt = interval->deltaTime();
        const Matrix3d from_world = rotations[i].transpose();
        const auto &delta = interval->deltaState();
        const int row = 6 * i;
        system.block<3, 3>(row, 3 * i) = -dt * Matrix3d::Identity();
        system.block(row, 3 * frames, 3, gravity_dim) = 0.5 * dt * dt * from_world * basis;
        system.block<3, 1>(row, scale_col) = from_world * (centers[i + 1] - centers[i]) / 100.;
        rhs.segment<3>(row) = delta.p + from_world * rotations[i + 1] * lever - lever
                             - 0.5 * dt * dt * from_world * gravity;
        system.block<3, 3>(row + 3, 3 * i) = -Matrix3d::Identity();
        system.block<3, 3>(row + 3, 3 * (i + 1)) = from_world * rotations[i + 1];
        system.block(row + 3, 3 * frames, 3, gravity_dim) = dt * from_world * basis;
        rhs.segment<3>(row + 3) = delta.v - dt * from_world * gravity;
    }
    if (scale_observation) {
        // Express the metric-scale observation in metres, as in the position rows above.
        const double weight = 0.025 / scale_observation->sigma;
        system(motion_rows, scale_col) = weight / 100.;
        rhs[motion_rows] = weight * scale_observation->value;
    }
    const Eigen::VectorXd norms = system.colwise().norm().transpose();
    if (!rhs.allFinite() || !norms.allFinite() || norms.minCoeff() < 1.e-12) {
        return {};
    }
    const Eigen::VectorXd inverse_norms = norms.cwiseInverse();
    system = system * inverse_norms.asDiagonal();
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(system);
    qr.setThreshold(1.e-7);
    quality.rank = qr.rank();
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(qr.matrixR().topLeftCorner(system.cols(), system.cols())
                                                  .triangularView<Eigen::Upper>().toDenseMatrix());
    const auto &singular = svd.singularValues();
    quality.condition = singular[0] / std::max(singular[singular.size() - 1], 1.e-15);
    if (quality.rank != system.cols() || quality.condition > 1.e7) {
        LOGI << "VINS linear rank " << quality.rank << "/" << system.cols() << ", condition " << quality.condition;
        return {};
    }
    return inverse_norms.asDiagonal() * qr.solve(rhs);
}

} // namespace

bool align(const vector<Matrix3d> &rotations, const vector<Vector3d> &centers,
           const Vector3d &lever, double gravity_norm, const vector<PreintegrationPtr> &intervals,
           Alignment &result, double min_excitation,
           const std::optional<ScaleObservation> &scale_observation, bool lock_gyro_seed) {
    if (rotations.size() < 4 || centers.size() != rotations.size() || intervals.size() + 1 != rotations.size() ||
        !lever.allFinite() || !std::isfinite(gravity_norm) || gravity_norm <= 0.) {
        return false;
    }
    const auto valid_rotation = [](const Matrix3d &r) {
        return r.allFinite() && std::abs(r.determinant() - 1.) < 1.e-5 &&
               (r.transpose() * r - Matrix3d::Identity()).norm() < 1.e-5;
    };
    for (size_t i = 0; i < rotations.size(); ++i) {
        if (!valid_rotation(rotations[i]) || !centers[i].allFinite()) {
            return false;
        }
    }
    if (!intervals.front()) {
        return false;
    }
    const Vector3d gyro_seed = intervals.front()->deltaState().bg;
    const Vector3d accel_seed = intervals.front()->deltaState().ba;
    if (!gyro_seed.allFinite() || !accel_seed.allFinite()) {
        return false;
    }
    Eigen::MatrixXd system(3 * intervals.size(), 3);
    Eigen::VectorXd rhs(3 * intervals.size());
    Vector3d mean = Vector3d::Zero();
    for (size_t i = 0; i < intervals.size(); ++i) {
        const auto &interval = intervals[i];
        if (!interval || !std::isfinite(interval->deltaTime()) || interval->deltaTime() <= 0. ||
            !std::isfinite(interval->startTime()) || !std::isfinite(interval->endTime()) ||
            std::abs(interval->endTime() - interval->startTime() - interval->deltaTime()) > 0.002 ||
            (i && std::abs(intervals[i - 1]->endTime() - interval->startTime()) > 0.002)) {
            return false;
        }
        const Quaterniond observed(rotations[i].transpose() * rotations[i + 1]);
        const auto &delta = interval->deltaState();
        if (!delta.q.coeffs().allFinite() || !delta.p.allFinite() || !delta.v.allFinite() ||
            !delta.bg.isApprox(gyro_seed, 1.e-8) || !delta.ba.isApprox(accel_seed, 1.e-8)) {
            return false;
        }
        const Quaterniond error = delta.q.inverse() * observed;
        const Matrix3d jacobian = interval->gyroBiasJacobian();
        system.block<3, 3>(3 * i, 0) = jacobian;
        rhs.segment<3>(3 * i) = (error.w() >= 0 ? 2.0 : -2.0) * error.vec();
        mean += delta.v / interval->deltaTime();
    }
    mean /= intervals.size();
    double variance = 0.;
    for (const auto &interval : intervals) {
        variance += (interval->deltaState().v / interval->deltaTime() - mean).squaredNorm();
    }
    result.excitation = std::sqrt(variance / intervals.size());
    if ((!scale_observation && result.excitation < min_excitation) || !system.allFinite() || !rhs.allFinite()) {
        LOGI << "VINS initialization waiting for IMU excitation " << result.excitation << " m/s^2";
        return false;
    }
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> gyro_qr(system);
    gyro_qr.setThreshold(1.e-7);
    if (gyro_qr.rank() != 3) {
        return false;
    }
    result.gyro_bias = gyro_seed;
    if (!lock_gyro_seed) {
        result.gyro_bias += gyro_qr.solve(rhs);
    }
    result.accel_bias = accel_seed;
    if (!result.gyro_bias.allFinite()) {
        return false;
    }
    for (const auto &interval : intervals) {
        IntegrationState seed{.time = interval->startTime(), .q = Quaterniond::Identity(),
                              .bg = result.gyro_bias, .ba = result.accel_bias};
        interval->reintegration(seed);
    }

    const int gravity_col = 3 * static_cast<int>(rotations.size());
    auto solution = solveTranslation(rotations, centers, lever, intervals, Vector3d::Zero(), Matrix3d::Identity(), result, scale_observation);
    if (!solution.size() || !solution.allFinite()) {
        LOGI << "VINS initialization alignment is rank deficient";
        return false;
    }
    Vector3d gravity = solution.segment<3>(gravity_col);
    double scale = solution.tail<1>()[0] / 100.;
    if (std::abs(gravity.norm() - gravity_norm) > 0.5 || scale <= 0.) {
        LOGI << "VINS initialization rejected alignment: scale " << scale << ", gravity " << gravity.norm()
             << " m/s^2, excitation " << result.excitation << " m/s^2";
        return false;
    }

    gravity = gravity.normalized() * gravity_norm;
    for (int iteration = 0; iteration < 4; ++iteration) {
        Eigen::Matrix<double, 3, 2> basis;
        basis.col(0) = gravity.unitOrthogonal();
        basis.col(1) = gravity.normalized().cross(basis.col(0));
        solution = solveTranslation(rotations, centers, lever, intervals, gravity, basis, result, scale_observation);
        if (!solution.size() || !solution.allFinite()) {
            return false;
        }
        gravity = (gravity + basis * solution.segment<2>(gravity_col)).normalized() * gravity_norm;
    }
    solution = solveTranslation(rotations, centers, lever, intervals, gravity, Eigen::MatrixXd(3, 0), result, scale_observation);
    if (!solution.size() || !solution.allFinite()) {
        return false;
    }
    scale = solution.tail<1>()[0] / 100.;
    if (!(scale > 0.) || !gravity.allFinite()) {
        return false;
    }
    result.scale = scale;
    result.gravity = gravity;
    result.body_velocities.resize(rotations.size());
    for (size_t i = 0; i < rotations.size(); ++i) {
        result.body_velocities[i] = solution.segment<3>(3 * i);
    }
    LOGI << "VINS initialization alignment: scale " << scale << ", gravity " << gravity.transpose()
         << ", gyro bias " << result.gyro_bias.transpose() << " rad/s, excitation " << result.excitation
         << " m/s^2, rank " << result.rank << ", condition " << result.condition;
    return true;
}

} // namespace vins_init
