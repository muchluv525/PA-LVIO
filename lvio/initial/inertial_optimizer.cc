#include "initial/inertial_optimizer.h"
#include "initial/motion_residual.h"
#include "initial/initialization_evaluator.h"

#include <ceres/ceres.h>
#include <chrono>
#include <cmath>
#include <limits>

namespace vins_init {
namespace {

struct FixedVisionMotion {
    MotionResidual motion;
    Quaterniond qi, qj;
    Vector3d visual_displacement, lever_displacement;

    template<class T>
    bool operator()(const T *vi, const T *vj, const T *bg, const T *ba, const T *gravity,
                    const T *log_scale, T *residual) const {
        using std::exp;
        const Eigen::Matrix<T, 3, 1> dp = exp(*log_scale) * visual_displacement.cast<T>() - lever_displacement.cast<T>();
        return motion.evaluate(qi.cast<T>(), qj.cast<T>(), dp, vi, vj, bg, ba, gravity, residual);
    }
};

struct LidarScaleResidual {
    ScaleObservation measurement;

    template<class T>
    bool operator()(const T *log_scale, T *residual) const {
        using std::exp;
        residual[0] = (exp(log_scale[0]) - T(measurement.value)) / T(measurement.sigma);
        return true;
    }
};

struct GravityDirectionPrior {
    Vector3d direction;
    double sigma;

    template<class T>
    bool operator()(const T *gravity, T *residual) const {
        Eigen::Map<Eigen::Matrix<T, 3, 1>> error(residual);
        error = (Eigen::Map<const Eigen::Matrix<T, 3, 1>>(gravity) - direction.cast<T>()) / T(sigma);
        return true;
    }
};

double motionRms(ceres::Problem &problem, const vector<ceres::ResidualBlockId> &ids) {
    ceres::Problem::EvaluateOptions evaluate;
    evaluate.residual_blocks = ids;
    double cost = 0.;
    if (!problem.Evaluate(evaluate, &cost, nullptr, nullptr, nullptr)) {
        return std::numeric_limits<double>::infinity();
    }
    return std::sqrt(2. * cost / (9. * ids.size()));
}

} // namespace

InertialEstimate fromLinear(const vector<Matrix3d> &rotations, const Alignment &result) {
    InertialEstimate estimate;
    estimate.gyro = result.gyro_bias;
    estimate.accel = result.accel_bias;
    estimate.gravity = -result.gravity;
    estimate.scale = result.scale;
    for (size_t i = 0; i < rotations.size(); ++i) {
        estimate.velocities.emplace_back(rotations[i] * result.body_velocities[i]);
    }
    return estimate;
}

vector<PreintegrationPtr> repropagate(const std::shared_ptr<const IntegrationParameters> &parameters,
                                     const vector<PreintegrationPtr> &intervals,
                                     const Vector3d &gyro, const Vector3d &accel, bool shared_bias_model) {
    auto noise = std::make_shared<IntegrationParameters>(*parameters);
    if (shared_bias_model) {
        noise->gyr_bias_std = 0.;
        noise->acc_bias_std = 0.;
    }
    vector<PreintegrationPtr> rebuilt;
    for (const auto &interval : intervals) {
        const auto &samples = interval->imuBuffer();
        const IntegrationState seed{.time = samples.front().time, .q = Quaterniond::Identity(), .bg = gyro, .ba = accel};
        auto copy = Preintegration::createPreintegration(noise, samples.front(), seed);
        for (size_t k = 1; k < samples.size(); ++k) {
            copy->addNewImu(samples[k]);
        }
        rebuilt.push_back(std::move(copy));
    }
    return rebuilt;
}

bool optimizeInertial(const vector<Matrix3d> &rotations, const vector<Vector3d> &centers, const Vector3d &lever,
                      const std::shared_ptr<const IntegrationParameters> &parameters,
                      const vector<PreintegrationPtr> &intervals, const InertialOptions &options,
                      InertialEstimate &estimate, InertialQuality &quality, std::string &failure) {
    const auto started = std::chrono::steady_clock::now();
    const auto count = rotations.size();
    if (count < 4 || intervals.size() + 1 != count || centers.size() != count || estimate.velocities.size() != count ||
        estimate.scale < options.scale_min || estimate.scale > options.scale_max || !estimate.gravity.allFinite() ||
        estimate.gravity.norm() <= 0. || options.gyro_prior_std <= 0. || options.accel_prior_std <= 0.) {
        failure = "invalid MAP seed or bias-prior weights";
        return false;
    }
    auto candidate = estimate;
    if (options.static_gyro_limit) {
        if (options.estimate_gyro) {
            const Vector3d lower = options.gyro_prior - *options.static_gyro_limit;
            const Vector3d upper = options.gyro_prior + *options.static_gyro_limit;
            candidate.gyro = candidate.gyro.cwiseMax(lower).cwiseMin(upper);
        } else {
            candidate.gyro = options.gyro_prior;
        }
    }
    Vector3d gravity = candidate.gravity.normalized();
    double scale = std::log(candidate.scale);
    // Repeat with fresh IMU deltas and covariance at the new shared-bias linearization.
    for (int outer = 0; outer < 2; ++outer) {
        const auto rebuilt = repropagate(parameters, intervals, candidate.gyro, candidate.accel, true);
        ceres::Problem problem;
        vector<ceres::ResidualBlockId> motion_ids;
        for (size_t i = 0; i + 1 < count; ++i) {
            MotionResidual motion;
            if (!motion.initialize(rebuilt[i], parameters->gravity.norm())) {
                failure = "invalid 9D motion covariance";
                return false;
            }
            auto *cost = new ceres::AutoDiffCostFunction<FixedVisionMotion, 9, 3, 3, 3, 3, 3, 1>(
                new FixedVisionMotion{motion, Quaterniond(rotations[i]), Quaterniond(rotations[i + 1]),
                                      centers[i + 1] - centers[i], (rotations[i + 1] - rotations[i]) * lever});
            motion_ids.push_back(problem.AddResidualBlock(cost, nullptr, candidate.velocities[i].data(),
                candidate.velocities[i + 1].data(), candidate.gyro.data(), candidate.accel.data(), gravity.data(), &scale));
        }
        problem.SetManifold(gravity.data(), new ceres::SphereManifold<3>());
        if (options.static_gravity_direction && options.estimate_gravity) {
            auto *prior = new ceres::AutoDiffCostFunction<GravityDirectionPrior, 3, 3>(
                new GravityDirectionPrior{*options.static_gravity_direction, options.static_gravity_std});
            problem.AddResidualBlock(prior, nullptr, gravity.data());
        }
        problem.SetParameterLowerBound(&scale, 0, std::log(options.scale_min));
        problem.SetParameterUpperBound(&scale, 0, std::log(options.scale_max));
        if (!options.estimate_gravity) { problem.SetParameterBlockConstant(gravity.data()); }
        if (!options.estimate_scale) { problem.SetParameterBlockConstant(&scale); }
        if (options.static_gyro_limit && options.estimate_gyro) {
            for (int axis = 0; axis < 3; ++axis) {
                problem.SetParameterLowerBound(candidate.gyro.data(), axis,
                    options.gyro_prior[axis] - (*options.static_gyro_limit)[axis]);
                problem.SetParameterUpperBound(candidate.gyro.data(), axis,
                    options.gyro_prior[axis] + (*options.static_gyro_limit)[axis]);
            }
        }
        if (!options.estimate_gyro) { problem.SetParameterBlockConstant(candidate.gyro.data()); }
        else {
            problem.AddResidualBlock(new ceres::AutoDiffCostFunction<BiasPrior, 3, 3>(
                new BiasPrior{options.gyro_prior, options.gyro_prior_std}), nullptr, candidate.gyro.data());
        }
        if (!options.estimate_accel) { problem.SetParameterBlockConstant(candidate.accel.data()); }
        else {
            problem.AddResidualBlock(new ceres::AutoDiffCostFunction<BiasPrior, 3, 3>(
                new BiasPrior{options.accel_prior, options.accel_prior_std}), nullptr, candidate.accel.data());
        }
        auto measurement_ids = motion_ids;
        if (options.lidar_scale && options.estimate_scale) {
            auto *cost = new ceres::AutoDiffCostFunction<LidarScaleResidual, 1, 1>(
                new LidarScaleResidual{*options.lidar_scale});
            measurement_ids.push_back(problem.AddResidualBlock(cost, new ceres::HuberLoss(2.5), &scale));
        }
        if (outer == 0) {
            quality.rms_before = motionRms(problem, motion_ids);
        }
        ceres::Solver::Options solver;
        solver.linear_solver_type = ceres::DENSE_QR;
        solver.max_num_iterations = options.iterations;
        ceres::Solver::Summary report;
        ceres::Solve(solver, &problem, &report);
        quality.iterations += static_cast<int>(report.iterations.size());
        if (!report.IsSolutionUsable()) {
            failure = report.BriefReport();
            return false;
        }
        quality.rms_after = motionRms(problem, motion_ids);
        if (outer == 1 && options.check_observability) {
            vector<double *> velocities;
            for (auto &velocity : candidate.velocities) {
                velocities.push_back(velocity.data());
            }
            const vector<InformationBlock> critical{{candidate.gyro.data(), "bg", 0.01},
                {candidate.accel.data(), "ba", 0.15}, {gravity.data(), "gravity_tangent", 0.035},
                {&scale, "log_scale", 0.25}};
            if (!measurementInformation(problem, measurement_ids, velocities, critical, {},
                                        options.min_information_sigma, "inertial_map")) {
                failure = "weak measurement information in inertial MAP";
                return false;
            }
        }
    }
    if (options.static_gyro_limit && options.estimate_gyro &&
        ((candidate.gyro - options.gyro_prior).cwiseAbs().array() >= 0.999 * options.static_gyro_limit->array()).any()) {
        failure = "motion gyro estimate conflicts with the stationary measurement";
        return false;
    }
    candidate.gravity = parameters->gravity.norm() * gravity.normalized();
    candidate.scale = std::exp(scale);
    quality.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    if (!std::isfinite(quality.rms_after) || quality.rms_after > options.max_motion_rms ||
        quality.rms_after > quality.rms_before + 0.1 || !candidate.gyro.allFinite() || !candidate.accel.allFinite()) {
        failure = "MAP motion residual validation failed";
        return false;
    }
    estimate = std::move(candidate);
    return true;
}

} // namespace vins_init
