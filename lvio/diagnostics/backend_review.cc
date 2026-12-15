#include "diagnostics/backend_review.h"

#include "common/logging.h"
#include "factors/marginalization_factor.h"
#include "preintegration/preintegration_factor.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>

namespace backend_diag {
namespace {
using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

template <class Derived>
std::ostream &matrix(std::ostream &out, const Eigen::MatrixBase<Derived> &m) {
    for (Eigen::Index r = 0; r < m.rows(); ++r)
        for (Eigen::Index c = 0; c < m.cols(); ++c) {
            if (r || c) out << ' ';
            out << m(r, c);
        }
    return out;
}

template <class Values>
std::ostream &list(std::ostream &out, const Values &values) {
    bool first = true;
    for (const auto &v : values) {
        if (!first) out << ' ';
        out << v;
        first = false;
    }
    return out;
}

void open(std::ofstream &out, const std::filesystem::path &dir, const char *name, const char *header) {
    out.open(dir / name);
    if (!out) throw std::runtime_error(std::string("cannot open ") + name);
    out << std::setprecision(17) << "frame_id,optimization_id,sensor_time_s,stage," << header << '\n';
}

struct Metrics {
    double rms{NAN}, p90{NAN}, maximum{NAN};
};

Metrics metrics(std::vector<double> r) {
    if (r.empty()) return {};
    const auto rms = std::sqrt(std::inner_product(r.begin(), r.end(), r.begin(), 0.) / r.size());
    for (auto &value : r) value = std::abs(value);
    std::sort(r.begin(), r.end());
    return {rms, r[static_cast<std::size_t>(std::ceil(.9 * r.size())) - 1], r.back()};
}

struct Spectrum {
    Eigen::VectorXd values;
    int rank{};
    double condition{NAN};
};

Spectrum spectrum(const Eigen::MatrixXd &h) {
    if (h.rows() == 0 || !h.allFinite()) return {};
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(h, Eigen::EigenvaluesOnly);
    if (eig.info() != Eigen::Success) return {};
    const auto &v = eig.eigenvalues();
    const int rank = static_cast<int>((v.array() > std::max(0., v.maxCoeff()) * 1e-12).count());
    return {v, rank, rank ? v.maxCoeff() / v[v.size() - rank] : NAN};
}

struct Group {
    std::size_t count{};
    std::vector<double> residual;
    double raw{}, robust{}, max{};
    std::size_t max_id{};
};

bool visualOrDepth(const std::string &type) {
    return type.rfind("visual_", 0) == 0 || type.rfind("lidar_depth", 0) == 0 || type == "hybrid_msc";
}

std::vector<double> physical(const std::vector<double> &r, const std::vector<double> &sigma) {
    if (sigma.empty()) return {};
    auto out = r;
    for (std::size_t i = 0; i < out.size(); ++i) out[i] *= sigma.at(sigma.size() == 1 ? 0 : i);
    return out;
}
} // namespace

Review::Review(const std::filesystem::path &output, bool history)
    : output_(output), observation_history_(history) {
    std::filesystem::create_directories(output / "backend-snapshots");
    open(factors_, output, "factor_detail.csv",
         "factor_id,subtype,source_id,reference_id,landmark_id,obs_ids,parameter_ids,dimensions,loss,cull_eligible,"
         "active,removed_since_before,eval_ok,sigma,physical_residual,white_residual,white_rms,white_p90,white_max,"
         "white_norm,raw_cost,robust_cost");
    open(connectivity_, output, "factor_connectivity.csv",
         "factor_id,subtype,block_a,kind_a,state_a,state_time_a,block_b,kind_b,state_b,state_time_b,"
         "constant_a,constant_b,rows,cols,raw_jacobian_norm_a,robust_jacobian_norm_a,raw_gradient_a,robust_gradient_a,"
         "raw_hessian,robust_hessian");
    open(visual_, output, "visual_factor_diagnostics.csv",
         "factor_id,subtype,landmark_id,reference_frame_id,observation_frames,observations,uses_lidar_depth,"
         "depth_estimate_m,lidar_depth_m,estimate_minus_lidar_m,lidar_depth_std_m,white_residual,raw_cost,robust_cost,cull_eligible");
    open(msc_, output, "msc_diagnostics.csv",
         "factor_id,landmark_id,reference_frame_id,observation_frames,observations,depth_estimate_m,lidar_depth_m,"
         "estimate_minus_lidar_m,lidar_depth_std_m,visual_white_before_elimination,depth_white_before_elimination,"
         "depth_raw_m,visual_cost_before_elimination,depth_cost_before_elimination,projected_white,projected_raw_cost,projected_robust_cost");
    open(stationary_, output, "stationary_factor_diagnostics.csv",
         "record,factor_id,subtype,episode_id,anchor_state_id,attitude_reference_state_id,state_id,state_time_s,latest,"
         "direct_factor_ids,position_connected,attitude_connected,start_state_id,end_state_id,start_time_s,end_time_s,"
         "parameter_ids,sigma,physical_residual,white_residual,white_norm,velocity,bg,ba,"
         "monitor_confirmed_since_s,monitor_ended_observed_s,monitor_observed_time_s,monitor_known,window_ready,quiet,"
         "gyro_mean,gyro_variance,accel_mean,accel_variance");
    open(f2m_, output, "f2m_diagnostics.csv",
         "record,scan_id,scan_time_s,map_generation,map_points,map_insert_scan_ids,map_slots,valid_planes,rejected,"
         "retained_planes,first_termination,first_good,first_bad,first_initial_cost,first_final_cost,second_termination,"
         "second_good,second_bad,second_initial_cost,second_final_cost,solver_ms,covariance_ok,covariance_diagonal,"
         "std,initial_pose,solved_pose,delta_position_m,delta_attitude_deg,normal_scatter,normal_eigenvalues,"
         "plane_hessian_eigenvalues,plane_hessian_rank,plane_hessian_condition,plane_hessian_translation,"
         "full_hessian_eigenvalues,covariance_eigenvalues,prior_sigmas,factor_id,target_state_id,raw_translation,"
         "raw_rotation,white_translation,white_rotation,white_rms,white_max,white_norm,loss,cull_eligible,"
         "raw_translation_norm,raw_rotation_norm,white_translation_norm,white_rotation_norm,body_pose,extrinsic_pose");
    open(f2m_covariance_, output, "f2m_covariance_detail.csv",
         "scan_id,scan_time_s,map_generation,covariance_valid,covariance_row_major,correlation_row_major,plane_hessian_row_major,prior_hessian_row_major");
    open(marginalization_, output, "marginalization_detail.csv",
         "record,subtype,input_index,block_id,block_address,block_kind,state_id,state_time_s,ambient_size,eliminated,"
         "count,retained_states,eliminated_states,input_factor_count,prior_blocks,valid,elapsed_ms,reference,current,"
         "current_minus_reference,prior_dim,white_rms,white_p90,white_max,jacobian_norm,hessian_eigenvalues,rank,condition");
    open(groups_, output, "factor_subtype_statistics.csv",
         "subtype,factors,dimension,white_rms,white_p90,white_max,max_factor_id,raw_cost,robust_cost");
}

void Review::begin(std::uint64_t frame, std::uint64_t id, double time, bool active) {
    frame_ = frame;
    id_ = id;
    time_ = time;
    active_ = active;
    tags_.clear();
    observations_.clear();
    parameters_.clear();
    residual_ids_.clear();
    block_ids_.clear();
}

void Review::tagObservationHistory(ceres::ResidualBlockId id, YAML::Node history) {
    observations_.insert_or_assign(id, std::move(history));
}

void Review::tag(ceres::ResidualBlockId id, FactorMetadata metadata) { tags_.insert_or_assign(id, std::move(metadata)); }
void Review::parameter(const double *p, Parameter parameter) { parameters_.insert_or_assign(p, std::move(parameter)); }

std::ostream &Review::prefix(std::ostream &out, std::string_view stage) {
    return out << frame_ << ',' << id_ << ',' << time_ << ',' << stage << ',';
}

void Review::reportError(const char *operation, const std::exception &err) const {
    LOGW << "[DIAGNOSTIC][BACKEND] optimization_id=" << id_ << " " << operation << ": " << err.what();
}

void Review::stationaryContext(const stationary::Monitor *monitor, std::uint64_t anchor, std::uint64_t attitude,
                               const std::deque<IntegrationStateData> &states,
                               const std::vector<std::uint64_t> &episodes) {
    if (!active_) return;
    anchor_ = anchor;
    attitude_ = attitude;
    episodes_.clear();
    for (std::size_t i = 0; i < states.size(); ++i) episodes_[states[i].stable_id] = episodes.at(i);
    const auto current = monitor ? monitor->episode() : 0;
    const bool ended = monitor && monitor_episode_ && monitor_episode_ != current;
    prefix(stationary_, "before") << "detector,,," << (ended ? monitor_episode_ : current) << ',' << anchor_ << ','
        << attitude_ << ",,,,,,,,,,,,,,,,,,," << (ended ? monitor_start_ : (monitor ? monitor->confirmedSince() : NAN))
        << ',' << (ended ? monitor->diagnosticLastEvaluation() : NAN) << ','
        << (monitor ? monitor->diagnosticLastEvaluation() : NAN) << ',' << (monitor != nullptr);
    if (monitor) {
        const auto &m = monitor->statistics();
        stationary_ << ',' << m.window_ready << ',' << m.quiet << ',';
        matrix(stationary_, m.gyro_mean) << ',';
        matrix(stationary_, m.gyro_std.cwiseAbs2()) << ',';
        matrix(stationary_, m.accel_mean) << ',';
        matrix(stationary_, m.accel_std.cwiseAbs2());
    } else {
        stationary_ << ",,,,,,";
    }
    stationary_ << '\n';
    monitor_episode_ = current;
    monitor_start_ = monitor ? monitor->confirmedSince() : NAN;
}

void Review::auxiliaryVisual(std::string_view stage, ceres::Problem &problem, ceres::ResidualBlockId id,
                             const FactorMetadata &m, std::size_t ordinal) {
    const auto &cost = *problem.GetCostFunctionForResidualBlock(id);
    const auto name = subtype(cost);
    std::vector<double> white(cost.num_residuals());
    double raw{}, robust{};
    if (!problem.EvaluateResidualBlock(id, false, &raw, white.data(), nullptr) ||
        !problem.EvaluateResidualBlock(id, true, &robust, nullptr, nullptr)) return;
    prefix(visual_, stage) << ordinal << ',' << name << ',' << m.landmark << ',' << m.reference << ',';
    list(visual_, m.observations) << ',' << m.observations.size() << ',' << (name == "lidar_depth")
        << ',' << m.depth << ',' << m.lidar_depth << ',' << m.depth - m.lidar_depth << ',' << m.depth_std << ',';
    list(visual_, white) << ',' << raw << ',' << robust << ",0\n";
}

void Review::snapshot(const ceres::Problem &problem, const ceres::Solver::Options &options, int second_iterations,
                      const std::deque<IntegrationStateData> &states) {
    try {
        auto node = capture(problem, options, second_iterations, parameters_, tags_, frame_, id_, states);
        for (const auto &[residual, history] : observations_) {
            const auto ordinal = residual_ids_.at(residual);
            node["factors"][ordinal - 1]["observations_audit"] = history;
        }
        save(node, (output_ / "backend-snapshots" / ("optimization-" + std::to_string(id_) + ".yaml")).string());
    } catch (const std::exception &error) {
        reportError("snapshot", error);
    }
}

void Review::stage(std::string_view stage, const ceres::Problem &problem,
                   const std::deque<IntegrationStateData> &states) {
    try {
        for (const auto &s : states) {
            parameter(s.pose, {s.stable_id, s.time, "pose"});
            parameter(s.mix, {s.stable_id, s.time, "mix"});
        }
        std::vector<double *> keys;
        if (block_ids_.empty()) {
            problem.GetParameterBlocks(&keys);
            for (auto *p : keys) block_ids_.emplace(p, block_ids_.size() + 1);
        }
        std::vector<ceres::ResidualBlockId> ids;
        problem.GetResidualBlocks(&ids);
        if (residual_ids_.empty()) for (auto id : ids) residual_ids_.emplace(id, residual_ids_.size() + 1);
        const bool removed_stage = stage == "after_outlier_removal";
        if (removed_stage) {
            std::set<ceres::ResidualBlockId> present(ids.begin(), ids.end());
            for (const auto &[id, ordinal] : residual_ids_) {
                if (!present.count(id)) prefix(factors_, stage) << ordinal << ",,,,,,,,,,0,1,0,,,,,,,,,\n";
            }
        }
        std::map<std::string, Group> groups;
        std::map<std::uint64_t, std::vector<std::size_t>> stationary_ids;
        std::set<std::uint64_t> position, attitude;
        auto getParameter = [&](const double *key) {
            auto found = parameters_.find(key);
            return found == parameters_.end() ? Parameter{0, NAN, "unlabelled"} : found->second;
        };
        ceres::Problem::Options settings;
        settings.cost_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
        settings.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
        settings.manifold_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
        for (auto id : ids) {
            const auto *cost = problem.GetCostFunctionForResidualBlock(id);
            const auto *loss = problem.GetLossFunctionForResidualBlock(id);
            const auto name = subtype(*cost);
            const auto ordinal = residual_ids_.at(id);
            const auto tagged = tags_.find(id);
            const auto meta = tagged == tags_.end() ? FactorMetadata{} : tagged->second;
            const auto sigma = Codec::sigma(*cost);
            problem.GetParameterBlocksForResidualBlock(id, &keys);
            std::vector<std::size_t> blocks;
            for (auto *key : keys) blocks.push_back(block_ids_.at(key));
            const int dims = cost->num_residuals();
            if (dims == 0) continue;
            std::unique_ptr<ceres::CostFunction> detached;
            if (const auto *p = dynamic_cast<const PreintegrationFactor *>(cost)) detached = p->diagnosticSnapshot();
            std::vector<std::vector<double>> values(keys.size());
            std::vector<double *> safe;
            std::vector<Matrix> jw(keys.size()), jr(keys.size());
            std::vector<double *> ptr_w(keys.size()), ptr_r(keys.size());
            ceres::Problem copy(settings);
            for (std::size_t i = 0; i < keys.size(); ++i) {
                const auto *k = keys[i];
                values[i].assign(k, k + problem.ParameterBlockSize(k));
                auto *p = values[i].data();
                safe.push_back(p);
                copy.AddParameterBlock(p, values[i].size(), const_cast<ceres::Manifold *>(problem.GetManifold(k)));
                const bool constant = problem.IsParameterBlockConstant(k);
                if (constant) copy.SetParameterBlockConstant(p);
                jw[i].setZero(dims, problem.ParameterBlockTangentSize(k));
                jr[i].setZero(dims, problem.ParameterBlockTangentSize(k));
                ptr_w[i] = constant ? nullptr : jw[i].data();
                ptr_r[i] = constant ? nullptr : jr[i].data();
            }
            const auto clone = copy.AddResidualBlock(detached ? detached.get() : const_cast<ceres::CostFunction *>(cost),
                const_cast<ceres::LossFunction *>(loss), safe);
            std::vector<double> white(dims), robust(dims);
            double raw_cost{}, robust_cost{};
            const bool ok = (name != "imu_preintegration" || detached) &&
                copy.EvaluateResidualBlock(clone, false, &raw_cost, white.data(), ptr_w.data()) &&
                copy.EvaluateResidualBlock(clone, true, &robust_cost, robust.data(), ptr_r.data());
            const auto physical_r = ok ? physical(white, sigma) : std::vector<double>{};
            const auto stat = ok ? metrics(white) : Metrics{};
            auto &g = groups[name];
            ++g.count;
            if (ok) {
                g.residual.insert(g.residual.end(), white.begin(), white.end());
                g.raw += raw_cost;
                g.robust += robust_cost;
                if (stat.maximum > g.max) {
                    g.max = stat.maximum;
                    g.max_id = ordinal;
                }
            }
            prefix(factors_, stage) << ordinal << ',' << name << ',' << meta.source << ',' << meta.reference
                << ',' << meta.landmark << ',';
            list(factors_, meta.observations) << ',';
            list(factors_, blocks) << ',' << dims << ',' << kernel(loss) << ',' << meta.cull << ",1,0," << ok << ',';
            list(factors_, sigma) << ',';
            list(factors_, physical_r) << ',';
            if (ok) list(factors_, white);
            factors_ << ',' << stat.rms << ',' << stat.p90 << ',' << stat.maximum << ','
                     << stat.rms * std::sqrt(dims) << ',' << (ok ? raw_cost : NAN) << ',' << (ok ? robust_cost : NAN) << '\n';
            if (!ok) continue;

            for (std::size_t a = 0; a < keys.size(); ++a) {
                for (std::size_t b = a; b < keys.size(); ++b) {
                    const auto pa = getParameter(keys[a]);
                    const auto pb = getParameter(keys[b]);
                    prefix(connectivity_, stage) << ordinal << ',' << name << ',' << blocks[a] << ',' << pa.name
                        << ',' << pa.state << ',' << pa.time << ',' << blocks[b] << ',' << pb.name << ',' << pb.state
                        << ',' << pb.time << ',' << (ptr_w[a] == nullptr) << ',' << (ptr_w[b] == nullptr) << ','
                        << jw[a].cols() << ',' << jw[b].cols() << ',' << jw[a].norm() << ',' << jr[a].norm() << ',';
                    if (a == b) matrix(connectivity_, jw[a].transpose() * Eigen::Map<const Eigen::VectorXd>(white.data(), dims));
                    connectivity_ << ',';
                    if (a == b) matrix(connectivity_, jr[a].transpose() * Eigen::Map<const Eigen::VectorXd>(robust.data(), dims));
                    connectivity_ << ',';
                    matrix(connectivity_, jw[a].transpose() * jw[b]) << ',';
                    matrix(connectivity_, jr[a].transpose() * jr[b]) << '\n';
                }
            }
            if (visualOrDepth(name) || name == "lidar_plane_ba" ||
                name == "lidar_plane_pair" || name == "lidar_f2m_pose") {
                prefix(visual_, stage) << ordinal << ',' << name << ',' << meta.landmark << ',' << meta.reference << ',';
                list(visual_, meta.observations) << ',' << meta.observations.size() << ','
                    << (name == "hybrid_msc" || name.rfind("lidar_depth", 0) == 0) << ',' << meta.depth << ','
                    << meta.lidar_depth << ',' << meta.depth - meta.lidar_depth << ',' << meta.depth_std << ',';
                list(visual_, white) << ',' << raw_cost << ',' << robust_cost << ',' << meta.cull << '\n';
            }
            if (name == "hybrid_msc") {
                const auto all = Codec::mscComponents(*cost, keys);
                const auto image = all.head(all.size() - 1);
                const double depth = all[all.size() - 1];
                prefix(msc_, stage) << ordinal << ',' << meta.landmark << ',' << meta.reference << ',';
                list(msc_, meta.observations) << ',' << meta.observations.size() << ',' << meta.depth << ','
                    << meta.lidar_depth << ',' << meta.depth - meta.lidar_depth << ',' << meta.depth_std << ',';
                matrix(msc_, image) << ',' << depth << ',' << depth * meta.depth_std << ',' << .5 * image.squaredNorm()
                    << ',' << .5 * depth * depth << ',';
                list(msc_, white) << ',' << raw_cost << ',' << robust_cost << '\n';
            }
            if (name == "lidar_f2m_pose") {
                const auto target = getParameter(keys.front());
                prefix(f2m_, stage) << "main," << meta.source << ',' << target.time << ',' << meta.reference;
                for (int k = 4; k < 38; ++k) f2m_ << ',';
                f2m_ << ordinal << ',' << target.state << ',';
                const Eigen::Map<const Eigen::VectorXd> r(physical_r.data(), 6), w(white.data(), 6);
                matrix(f2m_, r.head(3)) << ',';
                matrix(f2m_, r.tail(3)) << ',';
                matrix(f2m_, w.head(3)) << ',';
                matrix(f2m_, w.tail(3)) << ',' << stat.rms << ',' << stat.maximum << ',' << w.norm() << ','
                    << kernel(loss) << ',' << meta.cull << ',' << r.head(3).norm() << ',' << r.tail(3).norm() << ','
                    << w.head(3).norm() << ',' << w.tail(3).norm() << ',';
                list(f2m_, values[0]) << ',';
                list(f2m_, values[1]) << '\n';
                if (stage == "before") LOGI << "[DIAGNOSTIC][F2M] optimization_id=" << id_ << " factor_id="
                    << ordinal << " scan=" << meta.source << " target_state=" << target.state << " white_max=" << stat.maximum;
            }
            if (backend_diag::stationary(name)) {
                std::vector<Parameter> connected;
                for (auto *k : keys) {
                    const auto p = getParameter(k);
                    if (!p.state) continue;
                    connected.push_back(p);
                    auto &edges = stationary_ids[p.state];
                    if (edges.empty() || edges.back() != ordinal) edges.push_back(ordinal);
                    if (name == "stationary_position_hold" || name == "stationary_relative_position") position.insert(p.state);
                    if (name == "stationary_attitude_hold") attitude.insert(p.state);
                }
                if (!connected.empty()) {
                    const auto &first = connected.front(), &last = connected.back();
                    prefix(stationary_, stage) << "factor," << ordinal << ',' << name << ',' << episodes_[first.state]
                        << ',' << anchor_ << ',' << attitude_ << ",,,,,,," << first.state << ',' << last.state << ','
                        << first.time << ',' << last.time << ',';
                    list(stationary_, blocks) << ',';
                    list(stationary_, sigma) << ',';
                    list(stationary_, physical_r) << ',';
                    list(stationary_, white) << ',' << stat.rms * std::sqrt(dims) << ",,,,,,,,,,,,,\n";
                }
            }
        }
        for (const auto &[name, g] : groups) {
            const auto stat = metrics(g.residual);
            prefix(groups_, stage) << name << ',' << g.count << ',' << g.residual.size() << ',' << stat.rms << ','
                << stat.p90 << ',' << stat.maximum << ',' << g.max_id << ',' << g.raw << ',' << g.robust << '\n';
        }
        for (const auto &s : states) {
            const bool latest = s.stable_id == states.back().stable_id;
            prefix(stationary_, stage) << "state,,," << episodes_[s.stable_id] << ',' << anchor_ << ',' << attitude_
                << ',' << s.stable_id << ',' << s.time << ',' << latest << ',';
            list(stationary_, stationary_ids[s.stable_id]) << ',' << position.count(s.stable_id) << ','
                << attitude.count(s.stable_id) << ",,,,,,,,,,";
            matrix(stationary_, Eigen::Map<const Vector3d>(s.mix)) << ',';
            matrix(stationary_, Eigen::Map<const Vector3d>(s.mix + 3)) << ',';
            matrix(stationary_, Eigen::Map<const Vector3d>(s.mix + 6)) << ",,,,,,,,,,\n";
        }
        if (stage == "before") {
            LOGI << "[DIAGNOSTIC][MSC] optimization_id=" << id_ << " two_view=" << groups["visual_two_view"].count
                 << " multi_view=" << groups["visual_multi_view"].count << " hybrid=" << groups["hybrid_msc"].count;
            LOGI << "[DIAGNOSTIC][STATIONARY] optimization_id=" << id_ << " anchor=" << anchor_
                 << " latest=" << states.back().stable_id << " direct_factors="
                 << stationary_ids[states.back().stable_id].size() << " zupt=" << groups["zupt"].count;
        }
    } catch (const std::exception &error) {
        reportError("factor detail", error);
    }
}


void Review::localF2m(ceres::Problem &problem, const double *pose, const Eigen::Matrix<double, 7, 1> &initial,
                      std::uint64_t scan, double scan_time, std::uint64_t map, int map_points,
                      const std::vector<std::uint64_t> &map_frames, std::size_t features, std::size_t valid,
                      int removed, bool covariance_ok, const Eigen::Matrix<double, 6, 6, Eigen::RowMajor> &covariance,
                      const double *std, const ceres::Solver::Summary &first, const ceres::Solver::Summary &second) {
    try {
        Eigen::Matrix<double, 6, 6> planes = Eigen::Matrix<double, 6, 6>::Zero(), full = planes;
        Eigen::Matrix3d normals = Eigen::Matrix3d::Zero();
        std::vector<ceres::ResidualBlockId> ids;
        problem.GetResidualBlocks(&ids);
        for (auto id : ids) {
            const auto *cost = problem.GetCostFunctionForResidualBlock(id);
            Matrix jacobian(cost->num_residuals(), 6);
            double val{};
            double *buffer = jacobian.data();
            Eigen::VectorXd residual(cost->num_residuals());
            if (!problem.EvaluateResidualBlock(id, true, &val, residual.data(), &buffer)) continue;
            const Eigen::Matrix<double, 6, 6> h = jacobian.transpose() * jacobian;
            full += h;
            const auto n = Codec::normal(*cost);
            if (!n.allFinite()) continue;
            normals += n * n.transpose();
            planes += h;
        }
        const auto geometry = spectrum(planes);
        const Eigen::Map<const Eigen::Matrix<double, 7, 1>> solved(pose);
        const double rotation = Quaterniond(initial.tail<4>()).angularDistance(Quaterniond(solved.tail<4>()))
                                * 180. / std::acos(-1.);
        std::lock_guard lock(f2m_mutex_);
        prefix(f2m_covariance_, "local") << scan << ',' << scan_time << ',' << map << ',' << covariance_ok << ',';
        if (covariance_ok) matrix(f2m_covariance_, covariance);
        f2m_covariance_ << ',';
        if (covariance_ok && (covariance.diagonal().array() > 0.).all()) {
            const auto sd = covariance.diagonal().cwiseSqrt().cwiseInverse().eval();
            matrix(f2m_covariance_, sd.asDiagonal() * covariance * sd.asDiagonal());
        }
        f2m_covariance_ << ',';
        matrix(f2m_covariance_, planes) << ',';
        matrix(f2m_covariance_, full - planes) << '\n';
        prefix(f2m_, "local") << "solve," << scan << ',' << scan_time << ',' << map << ',' << map_points << ',';
        list(f2m_, map_frames) << ',' << features << ',' << valid << ',' << removed << ',' << valid - removed << ','
            << ceres::TerminationTypeToString(first.termination_type) << ',' << first.num_successful_steps << ','
            << first.num_unsuccessful_steps << ',' << first.initial_cost << ',' << first.final_cost << ','
            << ceres::TerminationTypeToString(second.termination_type) << ',' << second.num_successful_steps << ','
            << second.num_unsuccessful_steps << ',' << second.initial_cost << ',' << second.final_cost << ','
            << (first.total_time_in_seconds + second.total_time_in_seconds) * 1000. << ',' << covariance_ok << ',';
        if (covariance_ok) matrix(f2m_, covariance.diagonal());
        f2m_ << ',';
        matrix(f2m_, Eigen::Map<const Eigen::Matrix<double, 6, 1>>(std)) << ',';
        matrix(f2m_, initial) << ',';
        matrix(f2m_, solved) << ',' << (initial.head<3>() - solved.head<3>()).norm() << ',' << rotation << ',';
        matrix(f2m_, normals) << ',';
        matrix(f2m_, spectrum(normals).values) << ',';
        matrix(f2m_, geometry.values) << ',' << geometry.rank << ',' << geometry.condition << ',';
        matrix(f2m_, planes.topLeftCorner<3, 3>()) << ',';
        matrix(f2m_, spectrum(full).values) << ',';
        if (covariance_ok) matrix(f2m_, spectrum(covariance).values);
        f2m_ << ",0.25 0.25 0.25 0.002 0.002 0.002";
        for (int i = 0; i < 17; ++i) f2m_ << ',';
        f2m_ << '\n';
    } catch (const std::exception &error) {
        reportError("local F2M", error);
    }
}

void Review::marginalization(const YAML::Node &inputs, MarginalizationInfo &info,
                             const std::deque<IntegrationStateData> &states, std::size_t removed,
                             const std::vector<double *> &retained, double milliseconds) {
    try {
        std::vector<std::uint64_t> eliminated_states, retained_states;
        std::unordered_map<const double *, Parameter> mapping = parameters_;
        for (std::size_t k = 0; k < states.size(); ++k) {
            const auto &s = states[k];
            (k < removed ? eliminated_states : retained_states).push_back(s.stable_id);
            mapping.insert_or_assign(s.pose, Parameter{s.stable_id, s.time, "pose"});
            mapping.insert_or_assign(s.mix, Parameter{s.stable_id, s.time, "mix"});
        }
        std::map<std::string, int> counts;
        std::unordered_map<const double *, long> block_ids;
        std::size_t input_idx = 0;
        for (const auto &input : inputs) {
            const auto name = input["type"].as<std::string>();
            const auto eliminations = input["marginalized"].as<std::vector<int>>();
            ++counts[name];
            ++input_idx;
            int index = 0;
            for (const auto &block : input["blocks"]) {
                const auto address = block["address"].as<long>();
                const auto *pointer = reinterpret_cast<const double *>(address);
                const auto id = block["id"].as<long>();
                block_ids.emplace(pointer, id);
                const auto &p = mapping.count(pointer) ? mapping.at(pointer) : Parameter{0, NAN, "unlabelled"};
                prefix(marginalization_, "build") << "input," << name << ',' << input_idx << ',' << id << ',' << address
                    << ',' << p.name << ',' << p.state << ',' << p.time << ',' << block["size"].as<int>() << ','
                    << (std::find(eliminations.begin(), eliminations.end(), index++) != eliminations.end());
                for (int i = 0; i < 18; ++i) marginalization_ << ',';
                marginalization_ << '\n';
            }
        }
        Eigen::VectorXd current;
        if (info.isValid()) {
            auto prior = MarginalizationFactor(std::shared_ptr<MarginalizationInfo>(&info, [](auto *) {}));
            if (retained.size() == info.remainedBlockSize().size() &&
                std::none_of(retained.begin(), retained.end(), [](const double *p) { return p == nullptr; })) {
                current.resize(prior.num_residuals());
                prior.Evaluate(retained.data(), current.data(), nullptr);
            }
        }
        const auto quality = spectrum(info.linearizedJacobians().transpose() * info.linearizedJacobians());
        std::vector<double> current_values;
        if (current.size()) current_values.assign(current.data(), current.data() + current.size());
        const auto st = metrics(current_values);
        prefix(marginalization_, "build") << "summary,,,,,,,,,,,";
        list(marginalization_, retained_states) << ',';
        list(marginalization_, eliminated_states) << ',' << inputs.size() << ',' << retained.size()
            << ',' << info.isValid() << ',' << milliseconds << ",,,," << info.remainedSize() << ',' << st.rms << ','
            << st.p90 << ',' << st.maximum << ',' << info.linearizedJacobians().norm() << ',';
        matrix(marginalization_, quality.values) << ',' << quality.rank << ',' << quality.condition << '\n';
        for (const auto &[name, count] : counts) {
            prefix(marginalization_, "build") << "input_type," << name << ",,,,,,,,," << count;
            for (int i = 0; i < 17; ++i) marginalization_ << ',';
            marginalization_ << '\n';
        }
        if (info.isValid()) {
            for (std::size_t i = 0; i < retained.size(); ++i) {
                const auto *key = retained[i];
                const auto &p = mapping.count(key) ? mapping.at(key) : Parameter{0, NAN, "unlabelled"};
                const int size = info.remainedBlockSize().at(i);
                prefix(marginalization_, "build") << "retained,," << i + 1 << ','
                    << (block_ids.count(key) ? block_ids.at(key) : -1) << ',' << reinterpret_cast<long>(key) << ','
                    << p.name << ',' << p.state << ',' << p.time << ',' << size << ",0,,,,,,,,";
                const Eigen::Map<const Eigen::VectorXd> reference(info.remainedBlockData().at(i), size);
                matrix(marginalization_, reference) << ',';
                if (key) {
                    const Eigen::Map<const Eigen::VectorXd> value(key, size);
                    matrix(marginalization_, value) << ',';
                    matrix(marginalization_, value - reference);
                } else {
                    marginalization_ << ',';
                }
                marginalization_ << ",,,,,,,,\n";
            }
        }
        LOGI << "[DIAGNOSTIC][MARGINALIZATION] optimization_id=" << id_ << " historical_inputs="
             << counts["historical_prior"] << " rank=" << quality.rank << " dimension=" << info.remainedSize();
    } catch (const std::exception &error) {
        reportError("marginalization", error);
    }
}
} // namespace backend_diag
