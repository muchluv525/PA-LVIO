#include "diagnostics/runtime_diagnostics.h"
#include "diagnostics/backend_review.h"

#include "preintegration/preintegration_factor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace runtime_diag {
namespace {
using Clock = std::chrono::steady_clock;
using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
constexpr char Prefix[] = "frame_id,optimization_id,frame_time_s,sensor_time_s,source";
constexpr char StateFields[] = "time_s,px_m,py_m,pz_m,qx,qy,qz,qw,vx_m_s,vy_m_s,vz_m_s,bgx_rad_s,bgy_rad_s,bgz_rad_s,bax_m_s2,bay_m_s2,baz_m_s2";
constexpr double Missing = std::numeric_limits<double>::quiet_NaN();

template <typename Context>
std::ostream &prefix(std::ostream &out, const Context &ctx, double time) {
    return out << ctx.frame << ',' << ctx.optimization << ',' << ctx.frame_time << ',' << time << ',' << ctx.source;
}

void quoted(std::ostream &out, std::string_view value) {
    out << '"';
    for (char c : value) {
        if (c == '"') out << '"';
        out << c;
    }
    out << '"';
}

void open(std::ofstream &out, const std::filesystem::path &dir, const char *file, const std::string &fields) {
    out.open(dir / file);
    if (!out) throw std::runtime_error(std::string("cannot open ") + file);
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << Prefix << ',' << fields << '\n';
}

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double angle(const Quaterniond &a, const Quaterniond &b) {
    if (a.norm() < 1.e-12 || b.norm() < 1.e-12) return Missing;
    return a.normalized().angularDistance(b.normalized()) * (180.0 / 3.14159265358979323846);
}

void writeVector(std::ostream &out, const Vector3d &v) {
    out << ',' << v.x() << ',' << v.y() << ',' << v.z();
}

void writeIntegration(std::ostream &out, const IntegrationState &s) {
    out << ',' << s.time;
    writeVector(out, s.p);
    out << ',' << s.q.x() << ',' << s.q.y() << ',' << s.q.z() << ',' << s.q.w();
    writeVector(out, s.v);
    writeVector(out, s.bg);
    writeVector(out, s.ba);
}

std::string prefixedFields(const std::string &prefix) {
    std::string result = prefix + StateFields;
    for (std::size_t index = 0; (index = result.find(',', index)) != std::string::npos;) {
        result.insert(++index, prefix);
        index += prefix.size();
    }
    return result;
}

enum class Family : std::size_t { Imu, Visual, Lidar, Marginalization, Other, Count };
constexpr std::array<const char *, 5> Families{"IMU", "Visual", "LiDAR", "Marginalization", "Other"};

Family family(const ceres::CostFunction &cost) {
    const std::string_view name = typeid(cost).name();
    const auto has = [name](std::string_view token) { return name.find(token) != std::string_view::npos; };
    if (has("MarginalizationFactor")) return Family::Marginalization;
    if (has("PreintegrationFactor") || has("ImuErrorFactor") || has("ZeroVelocityFactor") ||
        has("GyroBiasAtRest")) return Family::Imu;
    if (has("Reprojection") || has("DepthFactor") || has("DepthMscFactor") || has("TimeDelayFactor")) {
        return Family::Visual;
    }
    if (has("Lidar") || has("LiDAR")) return Family::Lidar;
    return Family::Other;
}

struct Block {
    std::uint64_t id;
    double time;
    const char *name;
    bool constant;
    int size;
    int offset{-1};
};

struct Group {
    std::vector<ceres::ResidualBlockId> ids;
    int dimensions{};
    int skipped{};
};

struct Evaluation {
    bool ok{};
    double cost{Missing};
    std::vector<double> residual, gradient;
    std::vector<Matrix> diagonal;
};

void writeList(std::ostream &out, const Eigen::VectorXd &values) {
    for (Eigen::Index i = 0; i < values.size(); ++i) {
        if (i) out << ' ';
        out << values[i];
    }
}

void writeUpper(std::ostream &out, const Matrix &matrix) {
    for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
        for (Eigen::Index col = row; col < matrix.cols(); ++col) {
            if (row || col) out << ' ';
            out << matrix(row, col);
        }
    }
}

Evaluation evaluate(ceres::Problem &copy, ceres::Problem::EvaluateOptions options, const std::vector<Block> &blocks,
                    const std::vector<std::size_t> &column_blocks, bool robust) {
    Evaluation out;
    out.diagonal.reserve(blocks.size());
    for (const auto &block : blocks) out.diagonal.emplace_back(Matrix::Zero(block.size, block.size));
    options.apply_loss_function = robust;
    ceres::CRSMatrix jacobian;
    out.ok = copy.Evaluate(options, &out.cost, robust ? nullptr : &out.residual,
                           column_blocks.empty() ? nullptr : &out.gradient,
                           column_blocks.empty() ? nullptr : &jacobian);
    if (!out.ok || column_blocks.empty()) return out;
    if (jacobian.num_cols != static_cast<int>(column_blocks.size()) || out.gradient.size() != column_blocks.size()) {
        out.ok = false;
        return out;
    }
    for (int row = 0; row < jacobian.num_rows; ++row) {
        for (int i = jacobian.rows[row]; i < jacobian.rows[row + 1]; ++i) {
            const int col_i = jacobian.cols[i];
            const auto index = column_blocks.at(col_i);
            const int offset = blocks[index].offset;
            auto &hessian = out.diagonal[index];
            for (int j = i; j < jacobian.rows[row + 1]; ++j) {
                const int col_j = jacobian.cols[j];
                if (column_blocks.at(col_j) != index) continue;
                const double contribution = jacobian.values[i] * jacobian.values[j];
                hessian(col_i - offset, col_j - offset) += contribution;
                if (i != j) hessian(col_j - offset, col_i - offset) += contribution;
            }
        }
    }
    return out;
}
} // namespace

std::shared_ptr<Logger> Logger::create(const YAML::Node &config, const std::string &output) {
    try {
        if (!config || !config["enabled"].as<bool>(false)) return {};
        return std::shared_ptr<Logger>(new Logger(config, output));
    } catch (const std::exception &error) {
        std::cerr << "Runtime diagnostics disabled: " << error.what() << '\n';
        return {};
    }
}

Logger::Logger(const YAML::Node &config, const std::string &output)
    : frame_every_(config["frame_every_n"].as<std::size_t>(10)),
      optimization_every_(config["optimization_every_n"].as<std::size_t>(20)),
      event_limit_(config["max_anomaly_events"].as<std::size_t>(100)),
      context_limit_(config["context_optimizations"].as<std::size_t>(4)),
      jump_m_(config["position_jump_m"].as<double>(0.10)),
      jump_deg_(config["rotation_jump_deg"].as<double>(3.0)) {
    if (!frame_every_ || !optimization_every_ || context_limit_ > 100 || !std::isfinite(jump_m_) ||
        !std::isfinite(jump_deg_) || jump_m_ <= 0. || jump_deg_ <= 0.) {
        throw std::invalid_argument("invalid runtime diagnostic sampling or anomaly thresholds");
    }
    if (config["focus_sensor_windows"]) {
        for (const auto &range : config["focus_sensor_windows"]) {
            const auto limits = range.as<std::vector<double>>();
            if (limits.size() != 2 || !std::isfinite(limits[0]) || !std::isfinite(limits[1]) ||
                limits[0] > limits[1]) throw std::invalid_argument("invalid focus_sensor_windows range");
            focus_.emplace_back(limits.front(), limits.back());
        }
    }
    const auto dir = std::filesystem::path(output) / "runtime-diagnostics";
    std::filesystem::create_directories(dir);
    if (config["backend_review"].as<bool>(false)) {
        if (focus_.empty()) throw std::invalid_argument("backend_review requires focus_sensor_windows");
        backend_ = std::make_shared<backend_diag::Review>(dir, config["observation_history"].as<bool>(false));
    }
    open(initialization_, dir, "initialization.csv", "mode,accepted,stage,imu_samples,landmarks");
    open(attempts_, dir, "initialization_attempts.csv", "window_start_s,window_end_s,frames,features,flow_links,imu_samples,landmarks,excitation,rank,condition,baseline_m,imu_rms,visual_rms_px,stage,ready,reason,wall_ms,cpu_ms");
    open(visual_, dir, "visual.csv", "source_id,status,keyframe_state,new_keyframe,features,lidar_depth_features,reference_tracks,new_features,tracking_ms");
    open(lidar_, dir, "lidar.csv", "source_id,scan_start_s,scan_end_s,raw_points,filtered_points,window_features,map_features,window_keyframes,keyframe");
    open(optimization_, dir, "optimization.csv", "stage,latest_state_id,window_states,residual_blocks,residual_dimensions,termination,successful_steps,unsuccessful_steps,solver_ms,delta_px_m,delta_py_m,delta_pz_m,delta_position_m,delta_rotation_deg,delta_velocity_m_s,previous_stage_delta_position_m,previous_stage_delta_rotation_deg,previous_stage_delta_velocity_m_s,diagnostic_ms");
    open(states_, dir, "states.csv", std::string("stage,state_id,") + StateFields);
    open(factors_, dir, "factor_statistics.csv", "stage,family,factor_count,residual_dimension,skipped_factors,evaluation_ok,white_scalar_rms,white_scalar_p90,white_scalar_max,raw_cost,robust_cost");
    open(information_, dir, "state_information.csv", "stage,family,state_id,state_time_s,block,tangent_size,constant,raw_jacobian_frobenius,robust_jacobian_frobenius,raw_gradient,robust_gradient,raw_hessian_upper,robust_hessian_upper");
    open(marginalization_, dir, "marginalization.csv", "valid,states_before,states_after,imu_edges_before,imu_edges_after,retained_blocks,eliminated_dim,retained_dim,prior_residual_norm,prior_jacobian_norm,elapsed_ms");
    open(propagation_, dir, "imu_propagation.csv", "kind,imu_start_s,imu_end_s,imu_count,elapsed_ms,delta_position_m,delta_rotation_deg,delta_velocity_m_s," + prefixedFields("seed_") + ',' + prefixedFields("before_") + ',' + prefixedFields("after_"));
    open(events_, dir, "events.csv", "event_id,event,value,latest_state_id");
    open(contexts_, dir, "event_context.csv", "event_id,latest_state_id,position_correction_m,rotation_correction_deg,velocity_correction_m_s");
}

bool Logger::inFocus(double time) const {
    return std::any_of(focus_.begin(), focus_.end(), [time](const auto &range) {
        return time >= range.first && time <= range.second;
    });
}

void Logger::beginFrame(std::string_view source, double time) {
    ++context_.frame;
    context_.source = source;
    context_.frame_time = context_.time = time;
    detailed_ = false;
}

void Logger::initialization(std::string_view mode, double time, bool accepted, int stage, std::size_t imu_samples,
                            std::size_t landmarks) {
    if (accepted || context_.frame % frame_every_ == 0 || inFocus(time)) {
        prefix(initialization_, context_, time) << ',' << mode << ',' << accepted << ',' << stage << ',' << imu_samples
                                                << ',' << landmarks << '\n';
    }
    if (accepted) event("initialization_commit", time, static_cast<double>(landmarks));
}

void Logger::initializationAttempt(const InitializationAttempt &a) {
    prefix(attempts_, context_, a.end) << ',' << a.start << ',' << a.end << ',' << a.frames << ',' << a.features << ','
        << a.flow_links << ',' << a.imu_samples << ',' << a.landmarks << ',' << a.excitation << ',' << a.rank << ','
        << a.condition << ',' << a.baseline << ',' << a.imu_rms << ',' << a.visual_rms << ',' << a.stage << ',' << a.ready << ',';
    quoted(attempts_, a.reason);
    attempts_ << ',' << a.wall_ms << ',' << a.cpu_ms << '\n';
}

void Logger::visual(const VisualObservation &v, bool lost) {
    if (lost || v.new_keyframe || context_.frame % frame_every_ == 0 || inFocus(v.time)) {
        prefix(visual_, context_, v.time) << ',' << v.source_id << ',' << v.status << ',' << v.keyframe_state << ','
            << v.new_keyframe << ',' << v.features << ',' << v.depth_features << ',' << v.reference_tracks << ','
            << v.new_features << ',' << v.tracking_ms << '\n';
    }
    if (lost) event("visual_tracking_lost", v.time, static_cast<double>(v.features));
}

void Logger::lidar(const LidarObservation &v) {
    if (!v.keyframe && context_.frame % frame_every_ != 0 && !inFocus(v.time)) return;
    prefix(lidar_, context_, v.time) << ',' << v.source_id << ',' << v.start << ',' << v.end << ',' << v.raw_points << ','
        << v.filtered_points << ',' << v.window_features << ',' << v.map_features << ',' << v.window_keyframes << ','
        << v.keyframe << '\n';
    if (v.keyframe && !v.window_features && !v.map_features && v.window_keyframes > 2) {
        event("lidar_no_plane_observations", v.time, 0.);
    }
}

void Logger::beginOptimization(const IntegrationStateData &latest) {
    ++context_.optimization;
    context_.time = latest.time;
    before_ = previous_stage_ = latest;
    if (backend_) backend_->begin(context_.frame, context_.optimization, latest.time, inFocus(latest.time));
    detailed_ = context_.optimization == 1 || context_.optimization % optimization_every_ == 0 || inFocus(latest.time);
}

void Logger::writeState(std::ostream &out, std::string_view stage, const IntegrationStateData &s) {
    prefix(out, context_, context_.time) << ',' << stage << ',' << s.stable_id << ',' << s.time;
    for (double value : s.pose) out << ',' << value;
    for (double value : s.mix) out << ',' << value;
    out << '\n';
}

void Logger::stage(std::string_view name, const ceres::Problem &problem,
                   const std::deque<IntegrationStateData> &states, const ceres::Solver::Summary *summary) {
    const auto start = Clock::now();
    const auto &latest = states.back();
    const Eigen::Map<const Vector3d> p(latest.pose), p0(before_.pose), pprev(previous_stage_.pose);
    const Eigen::Map<const Vector3d> v(latest.mix), v0(before_.mix), vprev(previous_stage_.mix);
    const Eigen::Map<const Quaterniond> q(latest.pose + 3), q0(before_.pose + 3), qprev(previous_stage_.pose + 3);
    const Vector3d delta = p - p0;
    const double dp = delta.norm(), dq = angle(q, q0), dv = (v - v0).norm();
    const bool final = name == "after_second";
    if (final && context_limit_) {
        recent_.push_back({context_, latest.stable_id, dp, dq, dv});
        if (recent_.size() > context_limit_ + 1) recent_.pop_front();
    }
    if (summary && (summary->termination_type == ceres::FAILURE || summary->termination_type == ceres::USER_FAILURE)) {
        event("solver_failure", latest.time, static_cast<double>(summary->termination_type));
    }
    if (final && (!std::isfinite(dp) || !std::isfinite(dq) || !std::isfinite(dv))) {
        event("nonfinite_state_correction", latest.time, dp);
    } else if (final && (dp >= jump_m_ || dq >= jump_deg_)) {
        event(dp >= jump_m_ ? "position_correction" : "rotation_correction", latest.time, dp >= jump_m_ ? dp : dq);
    }
    if (detailed_) {
        for (const auto &state : states) writeState(states_, name, state);
        try {
            collectFactors(name, problem, states);
        } catch (const std::exception &) {
            event("diagnostic_evaluation_error", latest.time, Missing);
        }
    }
    prefix(optimization_, context_, latest.time) << ',' << name << ',' << latest.stable_id << ',' << states.size()
        << ',' << problem.NumResidualBlocks() << ',' << problem.NumResiduals() << ','
        << (summary ? static_cast<int>(summary->termination_type) : -1) << ','
        << (summary ? summary->num_successful_steps : 0) << ',' << (summary ? summary->num_unsuccessful_steps : 0)
        << ',' << (summary ? summary->total_time_in_seconds * 1000. : Missing);
    writeVector(optimization_, delta);
    optimization_ << ',' << dp << ',' << dq << ',' << dv << ',' << (p - pprev).norm() << ',' << angle(q, qprev)
                  << ',' << (v - vprev).norm() << ',' << milliseconds(start) << '\n';
    if (backend_ && backend_->active()) backend_->stage(name, problem, states);
    previous_stage_ = latest;
}

void Logger::collectFactors(std::string_view stage, const ceres::Problem &problem,
                            const std::deque<IntegrationStateData> &states) {
    ceres::Problem::Options settings;
    settings.cost_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    settings.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    settings.manifold_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    std::vector<std::unique_ptr<ceres::CostFunction>> owned_costs;
    std::unordered_map<const double *, std::vector<double>> parameters;
    ceres::Problem snapshot(settings);
    std::vector<double *> originals;
    problem.GetParameterBlocks(&originals);
    parameters.reserve(originals.size());
    for (const auto *key : originals) {
        const int ambient_size = problem.ParameterBlockSize(key);
        auto &values = parameters.try_emplace(key, key, key + ambient_size).first->second;
        auto *manifold = const_cast<ceres::Manifold *>(problem.GetManifold(key));
        snapshot.AddParameterBlock(values.data(), ambient_size, manifold);
        if (problem.IsParameterBlockConstant(key)) snapshot.SetParameterBlockConstant(values.data());
    }
    std::vector<ceres::ResidualBlockId> ids;
    std::array<Group, Families.size()> groups;
    problem.GetResidualBlocks(&ids);
    for (auto id : ids) {
        const auto *cost = problem.GetCostFunctionForResidualBlock(id);
        auto &group = groups[static_cast<std::size_t>(family(*cost))];
        group.dimensions += cost->num_residuals();
        if (const auto *imu = dynamic_cast<const PreintegrationFactor *>(cost)) {
            auto detached = imu->diagnosticSnapshot();
            if (!detached) {
                ++group.skipped;
                continue;
            }
            cost = detached.get();
            owned_costs.push_back(std::move(detached));
        }
        std::vector<double *> keys;
        problem.GetParameterBlocksForResidualBlock(id, &keys);
        for (auto *&key : keys) key = parameters.at(key).data();
        group.ids.push_back(snapshot.AddResidualBlock(const_cast<ceres::CostFunction *>(cost),
            const_cast<ceres::LossFunction *>(problem.GetLossFunctionForResidualBlock(id)), keys));
    }

    ceres::Problem::EvaluateOptions options;
    std::vector<Block> blocks;
    std::vector<std::size_t> column_blocks;
    for (const auto &state : states) {
        for (const auto *key : {state.pose, state.mix}) {
            auto *values = parameters.at(key).data();
            const bool constant = snapshot.IsParameterBlockConstant(values);
            const int size = snapshot.ParameterBlockTangentSize(values);
            Block block{state.stable_id, state.time, key == state.pose ? "pose" : "mix", constant, size};
            if (!constant) {
                block.offset = static_cast<int>(column_blocks.size());
                column_blocks.insert(column_blocks.end(), size, blocks.size());
                options.parameter_blocks.push_back(values);
            }
            blocks.push_back(block);
        }
    }
    for (std::size_t group_index = 0; group_index < groups.size(); ++group_index) {
        const auto &group = groups[group_index];
        prefix(factors_, context_, context_.time) << ',' << stage << ',' << Families[group_index] << ','
            << group.ids.size() + group.skipped << ',' << group.dimensions << ',' << group.skipped;
        if (group.ids.empty()) {
            factors_ << ',' << !group.skipped << ",nan,nan,nan," << (group.skipped ? Missing : 0.) << ','
                     << (group.skipped ? Missing : 0.) << '\n';
            continue;
        }
        options.residual_blocks = group.ids;
        auto raw = evaluate(snapshot, options, blocks, column_blocks, false);
        const auto robust = evaluate(snapshot, options, blocks, column_blocks, true);
        if (!raw.ok || !robust.ok || raw.residual.empty()) {
            factors_ << ",0,nan,nan,nan,nan,nan\n";
            event("factor_evaluation_failed", context_.time, static_cast<double>(group_index));
            continue;
        }
        const double squared = std::inner_product(raw.residual.begin(), raw.residual.end(), raw.residual.begin(), 0.);
        for (auto &value : raw.residual) value = std::abs(value);
        const double highest = *std::max_element(raw.residual.begin(), raw.residual.end());
        const auto percentile = raw.residual.begin() + static_cast<std::ptrdiff_t>(std::ceil(.9 * raw.residual.size()) - 1.);
        std::nth_element(raw.residual.begin(), percentile, raw.residual.end());
        factors_ << ',' << !group.skipped << ',' << std::sqrt(squared / raw.residual.size()) << ',' << *percentile << ','
                 << highest << ',' << raw.cost << ',' << robust.cost << '\n';
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            const auto &block = blocks[i];
            const auto &hraw = raw.diagonal[i];
            const auto &hrobust = robust.diagonal[i];
            prefix(information_, context_, context_.time) << ',' << stage << ',' << Families[group_index] << ','
                << block.id << ',' << block.time << ',' << block.name << ',' << block.size << ',' << block.constant << ','
                << std::sqrt(hraw.trace()) << ',' << std::sqrt(hrobust.trace()) << ',';
            if (!block.constant) {
                writeList(information_, Eigen::Map<const Eigen::VectorXd>(raw.gradient.data() + block.offset, block.size));
                information_ << ',';
                writeList(information_, Eigen::Map<const Eigen::VectorXd>(robust.gradient.data() + block.offset, block.size));
            } else {
                information_ << ',';
            }
            information_ << ',';
            writeUpper(information_, hraw);
            information_ << ',';
            writeUpper(information_, hrobust);
            information_ << '\n';
        }
    }
}

void Logger::marginalization(const MarginalizationObservation &m) {
    if (detailed_ || !m.valid) {
        prefix(marginalization_, context_, context_.time) << ',' << m.valid << ',' << m.states_before << ','
            << m.states_after << ',' << m.imu_edges_before << ',' << m.imu_edges_after << ',' << m.retained_blocks << ','
            << m.eliminated_dim << ',' << m.retained_dim << ',' << m.prior_residual_norm << ','
            << m.prior_jacobian_norm << ',' << m.elapsed_ms << '\n';
    }
    if (!m.valid) event("invalid_marginalization_prior", context_.time, static_cast<double>(m.retained_dim));
}

void Logger::propagation(std::string_view kind, const IntegrationState &seed, const IntegrationState &before,
                         const IntegrationState &after, double imu_start, double imu_end, std::size_t imu_count,
                         double elapsed_ms) {
    const double dp = (after.p - before.p).norm(), dq = angle(after.q, before.q), dv = (after.v - before.v).norm();
    const bool comparable = std::isfinite(before.time) && std::isfinite(after.time) &&
                            std::abs(before.time - after.time) < 1.e-6;
    const bool large = comparable && (dp >= jump_m_ || dq >= jump_deg_);
    if (detailed_ || context_.optimization == 0 || large) {
        prefix(propagation_, context_, seed.time) << ',' << kind << ',' << imu_start << ',' << imu_end << ',' << imu_count
            << ',' << elapsed_ms << ',' << (comparable ? dp : Missing) << ',' << (comparable ? dq : Missing) << ','
            << (comparable ? dv : Missing);
        writeIntegration(propagation_, seed);
        writeIntegration(propagation_, before);
        writeIntegration(propagation_, after);
        propagation_ << '\n';
    }
    if (large) event(kind == "preintegration" ? "preintegration_correction" : "ins_repropagation_correction",
                     seed.time, dp >= jump_m_ ? dp : dq);
}

void Logger::event(std::string_view code, double time, double value) {
    if (event_count_ >= event_limit_) return;
    const auto event_id = ++event_count_;
    prefix(events_, context_, time) << ',' << event_id << ',' << code << ',' << value << ','
                                    << (recent_.empty() ? 0 : recent_.back().latest_state) << '\n';
    for (const auto &item : recent_) {
        prefix(contexts_, item.context, item.context.time) << ',' << event_id << ',' << item.latest_state << ','
            << item.position_m << ',' << item.angle_deg << ',' << item.velocity_m_s << '\n';
    }
}

} // namespace runtime_diag
