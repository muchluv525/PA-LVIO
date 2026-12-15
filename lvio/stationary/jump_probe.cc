#include "stationary/jump_probe.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>

namespace jump_probe {
namespace {
struct Logs {
    Logs() {
        if (const auto *path = std::getenv("PA_LVIO_JUMP_OUTPUT")) {
            directory = path;
        }
    }

    std::string directory;
    std::map<std::string, std::ofstream> streams;

    std::ostream &file(const std::string &name, const char *columns) {
        auto [it, inserted] = streams.try_emplace(name);
        if (inserted) {
            it->second.open(directory + '/' + name + ".csv");
            it->second << columns << '\n' << std::setprecision(17);
        }
        return it->second;
    }
};

Logs &logs() {
    static Logs value;
    return value;
}

template <typename Derived>
std::string serialized(const Eigen::MatrixBase<Derived> &matrix) {
    std::ostringstream out;
    out << std::setprecision(17);
    for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
        for (Eigen::Index col = 0; col < matrix.cols(); ++col) {
            if (row || col) out << ' ';
            out << matrix(row, col);
        }
    }
    return out.str();
}

const char *kind(const ceres::CostFunction &factor) {
    const std::string_view type(typeid(factor).name());
    if (type.find("StationaryBridgeFactor") != type.npos) return "stationary_bridge";
    if (type.find("RelativePositionFactor") != type.npos) return "relative_position";
    if (type.find("ZeroVelocityFactor") != type.npos) return "zupt";
    if (type.find("PreintegrationFactor") != type.npos) return "imu";
    if (type.find("Lidar") != type.npos || type.find("LiDAR") != type.npos) return "lidar";
    if (type.find("Reprojection") != type.npos || type.find("DepthFactor") != type.npos) return "visual";
    if (type.find("MarginalizationFactor") != type.npos) return "marginalization_prior";
    if (type.find("Prior") != type.npos || type.find("ImuErrorFactor") != type.npos) return "other_prior";
    return "other";
}

using StateBlocks = std::map<const double *, std::pair<std::uint64_t, const char *>>;

StateBlocks ids(const States &states) {
    StateBlocks result;
    for (auto &state : states) {
        result.emplace(state.pose, std::make_pair(state.stable_id, "pose"));
        result.emplace(state.mix, std::make_pair(state.stable_id, "mix"));
    }
    return result;
}

class FixedPositionManifold final : public ceres::Manifold {
public:
    explicit FixedPositionManifold(const ceres::Manifold &pose) : pose_(pose) {}
    int AmbientSize() const override { return 7; }
    int TangentSize() const override { return 3; }
    bool Plus(const double *x, const double *delta, double *out) const override {
        const double full[6]{0.0, 0.0, 0.0, delta[0], delta[1], delta[2]};
        return pose_.Plus(x, full, out);
    }
    bool PlusJacobian(const double *x, double *out) const override {
        Eigen::Matrix<double, 7, 6, Eigen::RowMajor> full;
        const bool ok = pose_.PlusJacobian(x, full.data());
        Eigen::Map<Eigen::Matrix<double, 7, 3, Eigen::RowMajor>> result(out);
        result = full.rightCols<3>();
        return ok;
    }
    bool Minus(const double *y, const double *x, double *out) const override {
        double full[6]{};
        const bool ok = pose_.Minus(y, x, full);
        std::copy_n(full + 3, 3, out);
        return ok;
    }
    bool MinusJacobian(const double *x, double *out) const override {
        Eigen::Matrix<double, 6, 7, Eigen::RowMajor> full;
        const bool ok = pose_.MinusJacobian(x, full.data());
        Eigen::Map<Eigen::Matrix<double, 3, 7, Eigen::RowMajor>> result(out);
        result = full.bottomRows<3>();
        return ok;
    }

private:
    const ceres::Manifold &pose_;
};

std::vector<ceres::ResidualBlockId> blocks(const ceres::Problem &problem) {
    std::vector<ceres::ResidualBlockId> result;
    problem.GetResidualBlocks(&result);
    return result;
}

double energy(ceres::Problem &problem, const std::vector<ceres::ResidualBlockId> &residuals,
              bool robust, const States &states, std::ostream *gradients,
              double time, const char *stage, const std::string &group) {
    if (residuals.empty()) return 0.0;
    ceres::Problem::EvaluateOptions options;
    options.residual_blocks = residuals;
    options.apply_loss_function = robust;
    double value = 0.0;
    if (!gradients) {
        problem.Evaluate(options, &value, nullptr, nullptr, nullptr);
        return value;
    }
    for (const auto &state : states) {
        options.parameter_blocks.push_back(const_cast<double *>(state.pose));
        options.parameter_blocks.push_back(const_cast<double *>(state.mix));
    }
    std::vector<double> gradient;
    ceres::CRSMatrix jacobian;
    if (!problem.Evaluate(options, &value, nullptr, &gradient, &jacobian)) return value;
    std::vector<double> norms(jacobian.num_cols, 0.0);
    for (std::size_t index = 0; index < jacobian.values.size(); ++index) {
        norms[jacobian.cols[index]] += jacobian.values[index] * jacobian.values[index];
    }
    std::size_t offset = 0;
    for (const auto &state : states) {
        for (const auto *parameter : {state.pose, state.mix}) {
            const auto size = problem.ParameterBlockTangentSize(parameter);
            if (offset + size > gradient.size()) return value;
            const auto begin = gradient.begin() + offset;
            const auto norm = std::accumulate(norms.begin() + offset, norms.begin() + offset + size, 0.0);
            *gradients << time << ',' << stage << ',' << group << ',' << state.stable_id << ','
                       << (parameter == state.pose ? "pose" : "mix") << ',' << std::sqrt(norm) << ',';
            for (auto entry = begin; entry != begin + size; ++entry) {
                if (entry != begin) *gradients << ' ';
                *gradients << *entry;
            }
            *gradients << '\n';
            offset += size;
        }
    }
    return value;
}
} // namespace

bool selected(double time) {
    if (logs().directory.empty()) return false;
    const auto *center = std::getenv("PA_LVIO_JUMP_CENTER");
    return center && std::abs(time - std::strtod(center, nullptr)) <= 4.0;
}

void event(double time, const char *name, std::uint64_t episode, std::uint64_t anchor,
           const States &states, double duration, const char *reason, std::uint64_t affected) {
    if (logs().directory.empty()) return;
    auto &out = logs().file("recovery_events_sensor", "sensor_time,event_type,stationary_state,stationary_segment_id,"
                            "anchor_state_id,latest_state_id,previous_state_id,state_count,imu_preintegration_dt,"
                            "event_reason,affected_state_id");
    const auto latest = states.empty() ? 0 : states.back().stable_id;
    const auto previous = states.size() < 2 ? 0 : states[states.size() - 2].stable_id;
    out << time << ',' << name << ',' << (episode != 0) << ',' << episode << ',' << anchor << ','
        << latest << ',' << previous << ',' << states.size() << ',' << duration << ',' << reason << ',' << affected << '\n';
}

void graph(double time, const char *stage, const ceres::Problem &problem, const States &states) {
    if (!selected(time)) return;
    auto &out = logs().file("factor_connectivity", "sensor_time,stage,residual_id,factor,block_index,state_id,"
                           "parameter_type,address,global_size,local_size,constant");
    auto state_ids = ids(states);
    std::size_t index = 0;
    for (auto residual : blocks(problem)) {
        std::vector<double *> parameters;
        problem.GetParameterBlocksForResidualBlock(residual, &parameters);
        for (std::size_t block = 0; block < parameters.size(); ++block) {
            const auto *p = parameters[block];
            const auto id = state_ids.find(p);
            out << time << ',' << stage << ',' << index << ',' << kind(*problem.GetCostFunctionForResidualBlock(residual))
                << ',' << block << ',' << (id == state_ids.end() ? 0 : id->second.first) << ','
                << (id == state_ids.end() ? "non_state" : id->second.second) << ',' << static_cast<const void *>(p) << ','
                << problem.ParameterBlockSize(p) << ',' << problem.ParameterBlockTangentSize(p) << ','
                << problem.IsParameterBlockConstant(p) << '\n';
        }
        ++index;
    }
}

void costs(double time, const char *stage, ceres::Problem &problem, const States &states) {
    if (!selected(time)) return;
    auto &out = logs().file("factor_cost_breakdown", "sensor_time,stage,factor,count,unrobust_cost,robust_cost");
    auto &gradients = logs().file("factor_gradients", "sensor_time,stage,factor,state_id,parameter_type,jacobian_frobenius,gradient");
    std::map<std::string, std::vector<ceres::ResidualBlockId>> grouped;
    for (auto residual : blocks(problem)) grouped[kind(*problem.GetCostFunctionForResidualBlock(residual))].push_back(residual);
    for (const auto &[name, residuals] : grouped) {
        const auto raw = energy(problem, residuals, false, states, nullptr, time, stage, name);
        const auto robust = energy(problem, residuals, true, states, &gradients, time, stage, name);
        out << time << ',' << stage << ',' << name << ',' << residuals.size() << ',' << raw << ',' << robust << '\n';
    }
}

void iterations(double time, const char *stage, const ceres::Solver::Summary &summary) {
    if (!selected(time)) return;
    auto &out = logs().file("ceres_iterations", "sensor_time,stage,iteration,cost,gradient_norm,step_norm,termination");
    for (const auto &step : summary.iterations) {
        out << time << ',' << stage << ',' << step.iteration << ',' << step.cost << ',' << step.gradient_norm << ','
            << step.step_norm << ',' << static_cast<int>(summary.termination_type) << '\n';
    }
}

void imu(double time, const ImuEdges &edges, const States &states) {
    if (!selected(time)) return;
    auto &out = logs().file("preintegration_intervals", "sensor_time,start_id,end_id,state_start,state_end,"
                           "imu_first,imu_last,integrated_seconds,samples,sum_dt,repeats,reversals,max_gap,"
                           "dp,dv,dq,linear_bg,linear_ba,bias_jacobian");
    auto &cov = logs().file("preintegration_covariance", "sensor_time,start_id,end_id,symmetry_error,min_eigenvalue,"
                           "max_eigenvalue,covariance_row_major");
    for (std::size_t i = 0; i < edges.size(); ++i) {
        auto &edge = *edges[i];
        const auto &buffer = edge.imuBuffer();
        double largest = 0.0;
        double total = 0.0;
        std::size_t repeats = 0;
        std::size_t reversed = 0;
        for (std::size_t k = 1; k < buffer.size(); ++k) {
            const double gap = buffer[k].time - buffer[k - 1].time;
            total += buffer[k].dt;
            largest = std::max(largest, gap);
            repeats += gap == 0;
            reversed += gap < 0;
        }
        const auto &delta = edge.deltaState();
        out << time << ',' << states[i].stable_id << ',' << states[i + 1].stable_id << ',' << states[i].time << ','
            << states[i + 1].time << ',' << edge.startTime() << ',' << edge.endTime() << ',' << edge.deltaTime()
            << ',' << buffer.size() << ',' << total << ',' << repeats << ',' << reversed << ',' << largest << ','
            << serialized(delta.p) << ',' << serialized(delta.v) << ',' << serialized(delta.q.coeffs()) << ','
            << serialized(delta.bg) << ',' << serialized(delta.ba) << ',' << serialized(edge.initializationMotionJacobian()) << '\n';
        const auto &matrix = edge.auditCovariance();
        const auto eigenvalues = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(
            0.5 * (matrix + matrix.transpose()), Eigen::EigenvaluesOnly).eigenvalues();
        cov << time << ',' << states[i].stable_id << ',' << states[i + 1].stable_id << ','
            << (matrix - matrix.transpose()).norm() << ',' << eigenvalues.minCoeff() << ',' << eigenvalues.maxCoeff()
            << ',' << serialized(matrix) << '\n';
    }
}

void prior(double time, MarginalizationInfo &info, const States &states, std::size_t removed,
           const std::vector<double *> &parameters, std::size_t zupt, std::size_t relative_position) {
    if (logs().directory.empty() || !info.isValid()) return;
    auto &out = logs().file("marginalization_prior", "sensor_time,removed_ids,retained_ids,prior_dimension,"
                           "zupt_input,relative_position_input,hessian_row_major,gradient,residual");
    const auto state_ids = ids(states);
    out << time << ',';
    for (std::size_t i = 0; i < removed; ++i) out << (i ? " " : "") << states[i].stable_id;
    out << ',';
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const auto found = state_ids.find(parameters[i]);
        out << (i ? " " : "") << (found == state_ids.end() ? 0 : found->second.first) << ':'
            << static_cast<const void *>(parameters[i]);
    }
    const auto &jacobian = info.linearizedJacobians();
    const auto &residual = info.linearizedResiduals();
    out << ',' << info.remainedSize() << ',' << zupt << ',' << relative_position << ',';
    if (selected(time) && jacobian.rows()) {
        out << serialized(jacobian.transpose() * jacobian) << ',' << serialized(jacobian.transpose() * residual)
            << ',' << serialized(residual);
    } else {
        out << ",,";
    }
    out << '\n';
}

void counterfactuals(double time, ceres::Problem &problem, const ceres::Solver::Options &options, const States &states) {
    if (!selected(time) || std::abs(time - 1703981482.600234) > 0.03) return;
    auto &out = logs().file("counterfactuals", "sensor_time,variant,px,py,pz,vx,vy,vz,initial_cost,final_cost,termination");
    for (const std::string variant : {"full", "no_relative", "no_zupt", "no_entire_prior", "imu_and_observations",
                                      "latest_only", "latest_position_fixed"}) {
        ceres::Problem::Options ownership;
        ownership.cost_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
        ownership.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
        ownership.manifold_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
        std::map<const double *, std::vector<double>> copies;
        FixedPositionManifold freeze_position(*problem.GetManifold(states.back().pose));
        ceres::Problem clone(ownership);
        std::vector<double *> parameters;
        problem.GetParameterBlocks(&parameters);
        for (auto *parameter : parameters) {
            auto &copy = copies[parameter];
            copy.assign(parameter, parameter + problem.ParameterBlockSize(parameter));
            auto *manifold = const_cast<ceres::Manifold *>(problem.GetManifold(parameter));
            if (variant == "latest_position_fixed" && parameter == states.back().pose) {
                manifold = &freeze_position;
            }
            clone.AddParameterBlock(copy.data(), copy.size(), manifold);
            if (problem.IsParameterBlockConstant(parameter) ||
                (variant == "latest_only" && parameter != states.back().pose && parameter != states.back().mix)) {
                clone.SetParameterBlockConstant(copy.data());
            }
        }
        for (auto residual : blocks(problem)) {
            const auto *cost = problem.GetCostFunctionForResidualBlock(residual);
            const std::string_view group(kind(*cost));
            if ((variant == "no_relative" && group == "relative_position") ||
                (variant == "no_zupt" && group == "zupt") ||
                (variant == "no_entire_prior" && group == "marginalization_prior") ||
                (variant == "imu_and_observations" && group != "imu" && group != "visual" && group != "lidar")) continue;
            problem.GetParameterBlocksForResidualBlock(residual, &parameters);
            for (auto *&parameter : parameters) parameter = copies.at(parameter).data();
            auto *loss = const_cast<ceres::LossFunction *>(problem.GetLossFunctionForResidualBlock(residual));
            clone.AddResidualBlock(const_cast<ceres::CostFunction *>(cost), loss, parameters);
        }
        ceres::Solver::Summary summary;
        ceres::Solve(options, &clone, &summary);
        const auto &pose = copies.at(states.back().pose);
        const auto &mix = copies.at(states.back().mix);
        out << time << ',' << variant << ',' << pose[0] << ',' << pose[1] << ',' << pose[2] << ',' << mix[0] << ','
            << mix[1] << ',' << mix[2] << ',' << summary.initial_cost << ',' << summary.final_cost << ','
            << static_cast<int>(summary.termination_type) << '\n';
    }
}
} // namespace jump_probe
