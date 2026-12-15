#include "initial/joint_initializer.h"
#include "initial/motion_residual.h"
#include "initial/initialization_evaluator.h"

#include <ceres/ceres.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace vins_init {
namespace {

struct VariableMotion {
    MotionResidual motion;

    template<class T>
    bool operator()(const T *const *blocks, T *residual) const {
        using Vec3 = Eigen::Matrix<T, 3, 1>;
        const Eigen::Quaternion<T> qi = Eigen::Map<const Eigen::Quaternion<T>>(blocks[0]);
        const Eigen::Quaternion<T> qj = Eigen::Map<const Eigen::Quaternion<T>>(blocks[3]);
        const Vec3 dp = Eigen::Map<const Vec3>(blocks[4]) - Eigen::Map<const Vec3>(blocks[1]);
        return motion.evaluate(qi, qj, dp, blocks[2], blocks[5], blocks[6], blocks[7], blocks[8], residual);
    }
};

struct Projection {
    Pose extrinsic;
    Vector2d ray;
    double weight;

    template<class T>
    bool operator()(const T *q, const T *p, const T *point, T *residual) const {
        using V = Eigen::Matrix<T, 3, 1>;
        const Eigen::Map<const Eigen::Quaternion<T>> attitude(q);
        const V local = extrinsic.R.transpose().cast<T>() *
            (attitude.conjugate() * (Eigen::Map<const V>(point) - Eigen::Map<const V>(p)) - extrinsic.t.cast<T>());
        if (local.z() <= T(1.e-6)) {
            return false;
        }
        residual[0] = T(weight) * (local.x() / local.z() - T(ray.x()));
        residual[1] = T(weight) * (local.y() / local.z() - T(ray.y()));
        return true;
    }
};

double reprojection(const IntegrationState &state, const Pose &extrinsic, const Vector3d &point, const Vector2d &ray) {
    const Vector3d local = extrinsic.R.transpose() * (state.q.conjugate() * (point - state.p) - extrinsic.t);
    return local.z() > 1.e-6 && local.allFinite() ? (local.hnormalized() - ray).norm()
                                                  : std::numeric_limits<double>::infinity();
}

double filterLandmarks(vector<JointLandmark> &landmarks, const vector<IntegrationState> &states,
                      const Pose &camera_in_body, double cutoff) {
    size_t observations = 0;
    double sum = 0.;
    for (auto &landmark : landmarks) {
        auto &obs = landmark.observations;
        obs.erase(std::remove_if(obs.begin(), obs.end(), [&](const auto &item) {
            return reprojection(states[item.frame], camera_in_body, landmark.point, item.ray) > cutoff;
        }), obs.end());
        if (obs.size() >= 2) {
            for (const auto &item : obs) {
                const double error = reprojection(states[item.frame], camera_in_body, landmark.point, item.ray);
                sum += error * error;
                ++observations;
            }
        }
    }
    landmarks.erase(std::remove_if(landmarks.begin(), landmarks.end(), [](const auto &landmark) {
        return landmark.observations.size() < 2;
    }), landmarks.end());
    return observations ? std::sqrt(sum / observations) : std::numeric_limits<double>::infinity();
}

} // namespace

bool optimizeJoint(vector<IntegrationState> &states, vector<JointLandmark> &landmarks, Vector3d &gravity,
                   const Pose &camera_in_body, double pixel_sigma, double focal, int iterations, size_t min_landmarks,
                   const std::shared_ptr<const IntegrationParameters> &parameters,
                   const vector<PreintegrationPtr> &intervals, const InertialOptions &options,
                   JointQuality &quality, std::string &failure) {
    const auto started = std::chrono::steady_clock::now();
    if (states.size() < 4 || intervals.size() + 1 != states.size() || gravity.norm() <= 0. ||
        !gravity.allFinite() || focal <= 0. || pixel_sigma <= 0.) {
        failure = "invalid joint BA seed";
        return false;
    }
    for (const auto &landmark : landmarks) {
        for (const auto &observation : landmark.observations) {
            if (observation.frame >= states.size()) {
                failure = "invalid joint BA observation index";
                return false;
            }
        }
    }
    auto candidate = states;
    auto points = landmarks;
    Vector3d gyro = candidate.front().bg, accel = candidate.front().ba, unit_gravity = gravity.normalized();
    const double cutoff = 3. * pixel_sigma / focal;
    quality.visual_rms_before = focal * filterLandmarks(points, candidate, camera_in_body, 2. * cutoff);
    if (points.size() < min_landmarks) {
        failure = "insufficient input landmarks for joint BA";
        return false;
    }
    for (int pass = 0; pass < 2; ++pass) {
        const auto rebuilt = repropagate(parameters, intervals, gyro, accel, true);
        ceres::Problem problem;
        vector<ceres::ResidualBlockId> motion_ids;
        for (auto &state : candidate) {
            problem.AddParameterBlock(state.q.coeffs().data(), 4, new ceres::EigenQuaternionManifold());
        }
        for (size_t i = 0; i + 1 < candidate.size(); ++i) {
            MotionResidual motion;
            if (!motion.initialize(rebuilt[i], parameters->gravity.norm())) {
                failure = "joint BA motion covariance failed";
                return false;
            }
            auto *cost = new ceres::DynamicAutoDiffCostFunction<VariableMotion>(new VariableMotion{motion});
            for (int dimension : {4, 3, 3, 4, 3, 3, 3, 3, 3}) {
                cost->AddParameterBlock(dimension);
            }
            cost->SetNumResiduals(9);
            auto &a = candidate[i];
            auto &b = candidate[i + 1];
            motion_ids.push_back(problem.AddResidualBlock(cost, nullptr, a.q.coeffs().data(), a.p.data(), a.v.data(),
                b.q.coeffs().data(), b.p.data(), b.v.data(), gyro.data(), accel.data(), unit_gravity.data()));
        }
        problem.SetParameterBlockConstant(candidate.front().p.data());
        problem.SetParameterBlockConstant(candidate.front().q.coeffs().data());
        problem.SetManifold(unit_gravity.data(), new ceres::SphereManifold<3>());
        if (!options.estimate_gravity) { problem.SetParameterBlockConstant(unit_gravity.data()); }
        if (!options.estimate_gyro) { problem.SetParameterBlockConstant(gyro.data()); }
        else {
            problem.AddResidualBlock(new ceres::AutoDiffCostFunction<BiasPrior, 3, 3>(
                new BiasPrior{options.gyro_prior, options.gyro_prior_std}), nullptr, gyro.data());
        }
        if (!options.estimate_accel) { problem.SetParameterBlockConstant(accel.data()); }
        else {
            problem.AddResidualBlock(new ceres::AutoDiffCostFunction<BiasPrior, 3, 3>(
                new BiasPrior{options.accel_prior, options.accel_prior_std}), nullptr, accel.data());
        }
        ceres::LossFunction *loss = pass == 0 ? new ceres::HuberLoss(2.) : nullptr;
        auto measurement_ids = motion_ids;
        for (auto &point : points) {
            for (const auto &obs : point.observations) {
                auto &state = candidate[obs.frame];
                auto *cost = new ceres::AutoDiffCostFunction<Projection, 2, 4, 3, 3>(
                    new Projection{camera_in_body, obs.ray, focal / pixel_sigma});
                measurement_ids.push_back(problem.AddResidualBlock(cost, loss, state.q.coeffs().data(),
                                                                    state.p.data(), point.point.data()));
            }
        }
        ceres::Solver::Options solver;
        solver.linear_solver_type = ceres::DENSE_SCHUR;
        solver.max_num_iterations = iterations;
        ceres::Solver::Summary report;
        ceres::Solve(solver, &problem, &report);
        quality.iterations += report.iterations.size();
        if (!report.IsSolutionUsable()) {
            failure = report.BriefReport();
            return false;
        }
        ceres::Problem::EvaluateOptions evaluate;
        evaluate.residual_blocks = motion_ids;
        double cost = 0.;
        if (!problem.Evaluate(evaluate, &cost, nullptr, nullptr, nullptr)) {
            failure = "cannot evaluate joint IMU residuals";
            return false;
        }
        quality.motion_rms_after = std::sqrt(2. * cost / (9. * motion_ids.size()));
        if (pass == 1 && options.check_observability) {
            vector<double *> pose_velocity, landmark_parameters;
            for (auto &state : candidate) {
                pose_velocity.push_back(state.q.coeffs().data());
                pose_velocity.push_back(state.p.data());
                pose_velocity.push_back(state.v.data());
            }
            for (auto &point : points) {
                landmark_parameters.push_back(point.point.data());
            }
            const vector<InformationBlock> critical{{gyro.data(), "bg", 0.01}, {accel.data(), "ba", 0.15},
                                                    {unit_gravity.data(), "gravity_tangent", 0.035}};
            if (!measurementInformation(problem, measurement_ids, pose_velocity, critical, landmark_parameters,
                                        options.min_information_sigma, "joint_ba")) {
                failure = "weak measurement information after joint BA";
                return false;
            }
        }
        quality.visual_rms_after = focal * filterLandmarks(points, candidate, camera_in_body, cutoff);
        if (points.size() < min_landmarks) {
            failure = "joint BA discarded too many landmarks";
            return false;
        }
    }
    quality.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    if (!std::isfinite(quality.visual_rms_after) || quality.visual_rms_after > 2. * pixel_sigma ||
        !std::isfinite(quality.motion_rms_after) || quality.motion_rms_after > options.max_motion_rms) {
        failure = "joint BA residual validation failed";
        return false;
    }
    for (auto &state : candidate) {
        state.bg = gyro;
        state.ba = accel;
    }
    gravity = parameters->gravity.norm() * unit_gravity.normalized();
    states = std::move(candidate);
    landmarks = std::move(points);
    return true;
}

} // namespace vins_init
