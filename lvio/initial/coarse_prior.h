#pragma once

#include "initial/imu_window.h"

namespace vins_init {

struct CoarsePrior {
    size_t windows{0};
    double last_static_time{0.};
    Vector3d gyro{Vector3d::Zero()};
    Vector3d accel{Vector3d::Zero()};
    Vector3d gyro_stdev{Vector3d::Zero()};
    Vector3d accel_stdev{Vector3d::Zero()};
};

inline CoarsePrior coarseImuPrior(const ImuWindow &window, double end, double gravity,
                                 const Vector3d &calibrated_gyro) {
    CoarsePrior result;
    Vector3d gyro2 = Vector3d::Zero(), accel2 = Vector3d::Zero();
    for (int index = 0; index < 6; ++index) {
        const double stop = end - 0.65 * index;
        Vector3d mean_gyro;
        if (!stationaryGyroPrior(window, stop, gravity, calibrated_gyro, mean_gyro)) {
            continue;
        }
        vector<IMU> samples;
        if (!sliceImu(window, stop - 0.65, stop, 0.03, samples)) {
            continue;
        }
        Vector3d mean_accel = Vector3d::Zero();
        for (size_t i = 1; i < samples.size(); ++i) {
            mean_accel += samples[i].dvel / 0.65;
        }
        if (result.windows && ((result.accel / result.windows - mean_accel).norm() > 0.15 ||
                               (result.gyro / result.windows - mean_gyro).norm() > 0.007)) {
            continue;
        }
        if (!result.windows) {
            result.last_static_time = stop - 0.325;
        }
        result.gyro += mean_gyro;
        result.accel += mean_accel;
        gyro2 += mean_gyro.cwiseAbs2();
        accel2 += mean_accel.cwiseAbs2();
        ++result.windows;
    }
    if (result.windows) {
        result.gyro /= result.windows;
        result.accel /= result.windows;
        result.gyro_stdev = (gyro2 / result.windows - result.gyro.cwiseAbs2()).cwiseMax(0.).cwiseSqrt();
        result.accel_stdev = (accel2 / result.windows - result.accel.cwiseAbs2()).cwiseMax(0.).cwiseSqrt();
    }
    return result;
}

} // namespace vins_init
