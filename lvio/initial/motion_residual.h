#pragma once

#include "initial/alignment.h"

#include <ceres/rotation.h>
#include <Eigen/Cholesky>

namespace vins_init {

struct MotionResidual {
    using Matrix9 = Eigen::Matrix<double, 9, 9>;
    using Matrix93 = Eigen::Matrix<double, 9, 3>;

    double dt{0};
    double gravity_norm{0};
    Vector3d position, velocity, gyro, accel;
    Quaterniond rotation;
    Matrix93 gyro_derivative, accel_derivative;
    Matrix9 whitening;

    bool initialize(const PreintegrationPtr &interval, double norm) {
        dt = interval->deltaTime();
        gravity_norm = norm;
        const auto &delta = interval->deltaState();
        position = delta.p;
        velocity = delta.v;
        rotation = delta.q;
        gyro = delta.bg;
        accel = delta.ba;
        gyro_derivative = interval->initializationMotionJacobian().leftCols<3>();
        accel_derivative = interval->initializationMotionJacobian().rightCols<3>();
        const Matrix9 covariance = interval->initializationMotionCovariance();
        if (!covariance.allFinite() || !gyro_derivative.allFinite() || !accel_derivative.allFinite() ||
            dt <= 0. || norm <= 0.) {
            return false;
        }
        const Matrix9 symmetric = (covariance + covariance.transpose()) * 0.5;
        Eigen::LLT<Matrix9> cholesky(symmetric);
        if (cholesky.info() != Eigen::Success) {
            return false;
        }
        whitening = cholesky.matrixL().solve(Matrix9::Identity());
        return whitening.allFinite();
    }

    template<class T>
    bool evaluate(const Eigen::Quaternion<T> &qi, const Eigen::Quaternion<T> &qj,
                  const Eigen::Matrix<T, 3, 1> &position_change, const T *vi, const T *vj,
                  const T *bg, const T *ba, const T *unit_gravity, T *residual) const {
        using Vec3 = Eigen::Matrix<T, 3, 1>;
        const Vec3 dbg = Eigen::Map<const Vec3>(bg) - gyro.cast<T>();
        const Vec3 dba = Eigen::Map<const Vec3>(ba) - accel.cast<T>();
        const Vec3 g = T(gravity_norm) * Eigen::Map<const Vec3>(unit_gravity);
        const Vec3 correction = gyro_derivative.bottomRows<3>().cast<T>() * dbg;
        T wxyz[4];
        ceres::AngleAxisToQuaternion(correction.data(), wxyz);
        const Eigen::Quaternion<T> corrected = rotation.cast<T>() *
            Eigen::Quaternion<T>(wxyz[0], wxyz[1], wxyz[2], wxyz[3]);
        const auto delta_q = corrected.conjugate() * qi.conjugate() * qj;
        Eigen::Matrix<T, 9, 1> raw;
        raw.template segment<3>(0) = qi.conjugate() *
            (position_change - T(dt) * Eigen::Map<const Vec3>(vi) - T(0.5 * dt * dt) * g)
            - position.cast<T>() - gyro_derivative.topRows<3>().cast<T>() * dbg - accel_derivative.topRows<3>().cast<T>() * dba;
        raw.template segment<3>(3) = qi.conjugate() *
            (Eigen::Map<const Vec3>(vj) - Eigen::Map<const Vec3>(vi) - T(dt) * g)
            - velocity.cast<T>() - gyro_derivative.middleRows<3>(3).cast<T>() * dbg - accel_derivative.middleRows<3>(3).cast<T>() * dba;
        raw.template segment<3>(6) = (delta_q.w() >= T(0.) ? T(2.) : T(-2.)) * delta_q.vec();
        Eigen::Map<Eigen::Matrix<T, 9, 1>> output(residual);
        output = whitening.cast<T>() * raw;
        return true;
    }
};

struct BiasPrior {
    Vector3d mean;
    double standard_deviation;

    template<class T>
    bool operator()(const T *bias, T *residual) const {
        for (int k = 0; k < 3; ++k) {
            residual[k] = (bias[k] - T(mean[k])) / T(standard_deviation);
        }
        return true;
    }
};

} // namespace vins_init
