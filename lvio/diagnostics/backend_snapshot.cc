#include "diagnostics/backend_snapshot.h"
#include "diagnostics/backend_msc.h"
#include "factors/pose_manifold.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <chrono>
#include <set>
#include <sstream>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

namespace backend_diag {
namespace {
using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct Experiment {
    std::string name;
    std::set<std::size_t> remove, after_first;
    std::map<std::size_t, MscEdit> shadow;
    std::map<std::size_t, YAML::Node> replacement_f2m;
};

struct Graph {
    struct Factor {
        ceres::ResidualBlockId id;
        std::string type;
        bool cull;
        std::size_t ordinal;
    };
    std::vector<std::vector<double>> values;
    std::vector<Factor> factors;
    ceres::Problem::Options settings;
    std::unique_ptr<ceres::Problem> problem;

    Graph(const YAML::Node &snapshot, const std::string &drop, const Experiment *experiment = nullptr) {
        settings.enable_fast_removal = true;
        problem = std::make_unique<ceres::Problem>(settings);
        for (const auto &p : snapshot["parameters"]) values.push_back(p["value"].as<std::vector<double>>());
        for (std::size_t i = 0; i < values.size(); ++i) {
            auto *data = values[i].data();
            const auto p = snapshot["parameters"][i];
            problem->AddParameterBlock(data, values[i].size(), p["pose_manifold"].as<bool>() ? new PoseManifold : nullptr);
            if (p["constant"].as<bool>()) problem->SetParameterBlockConstant(data);
            for (const auto &b : p["bounds"]) {
                const auto index = b["index"].as<int>();
                problem->SetParameterLowerBound(data, index, b["lower"].as<double>());
                problem->SetParameterUpperBound(data, index, b["upper"].as<double>());
            }
        }
        std::size_t ordinal = 0;
        for (const auto &f : snapshot["factors"]) {
            ++ordinal;
            auto type = f["cost"]["type"].as<std::string>();
            if (type == drop || (drop == "all_stationary" && stationary(type)) ||
                (experiment && experiment->remove.count(ordinal))) continue;
            std::vector<double *> blocks;
            for (const auto &index : f["blocks"]) blocks.push_back(values.at(index.as<std::size_t>()).data());
            auto cost = Codec::decode(f["cost"]);
            if (experiment) {
                const auto replacement = experiment->replacement_f2m.find(ordinal);
                if (replacement != experiment->replacement_f2m.end()) cost = Codec::decode(replacement->second);
                const auto shadow = experiment->shadow.find(ordinal);
                if (shadow != experiment->shadow.end()) {
                    if (type != "hybrid_msc") throw std::runtime_error("shadow edit requires original MSC");
                    cost = makeMscShadow(f["cost"], shadow->second);
                    type = shadow->second.include_depth ? "hybrid_msc_edited" : "visual_msc_shadow";
                }
            }
            auto *loss = f["loss"].as<std::string>() == "Huber(1)" ? new ceres::HuberLoss(1.) : nullptr;
            const auto id = problem->AddResidualBlock(cost.release(), loss, blocks);
            factors.push_back({id, type, f["cull"].as<bool>(), ordinal});
        }
    }

    int cull(const std::set<std::size_t> &extra = {}) {
        const auto keep = std::remove_if(factors.begin(), factors.end(), [&](const Factor &f) {
            if (extra.count(f.ordinal)) {
                problem->RemoveResidualBlock(f.id);
                return true;
            }
            if (!f.cull) return false;
            const int dimensions = problem->GetCostFunctionForResidualBlock(f.id)->num_residuals();
            std::vector<double> residual(dimensions);
            double cost{};
            if (!problem->EvaluateResidualBlock(f.id, false, &cost, residual.data(), nullptr))
                throw std::runtime_error("ablation outlier evaluation failed");
            if (2. * cost <= (dimensions == 2 ? 5.991 : 3.841)) return false;
            problem->RemoveResidualBlock(f.id);
            return true;
        });
        const auto removed = std::distance(keep, factors.end());
        factors.erase(keep, factors.end());
        return static_cast<int>(removed);
    }
};

struct Rank {
    int dof{}, rank{};
    double threshold{NAN}, minimum{NAN}, maximum{NAN}, condition{NAN};
};

Rank rank(Graph &graph) {
    ceres::Problem::EvaluateOptions options;
    for (auto &p : graph.values) {
        if (!graph.problem->IsParameterBlockConstant(p.data())) options.parameter_blocks.push_back(p.data());
    }
    Rank result;
    if (options.parameter_blocks.empty()) return result;
    for (const auto *p : options.parameter_blocks) result.dof += graph.problem->ParameterBlockTangentSize(p);
    ceres::CRSMatrix j;
    if (!graph.problem->Evaluate(options, nullptr, nullptr, nullptr, &j))
        throw std::runtime_error("ablation rank evaluation failed");
    Eigen::MatrixXd h = Eigen::MatrixXd::Zero(j.num_cols, j.num_cols);
    for (int r = 0; r < j.num_rows; ++r)
        for (int a = j.rows[r]; a < j.rows[r + 1]; ++a)
            for (int b = j.rows[r]; b < j.rows[r + 1]; ++b)
                h(j.cols[a], j.cols[b]) += j.values[a] * j.values[b];
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(h, Eigen::EigenvaluesOnly);
    if (eig.info() != Eigen::Success) throw std::runtime_error("ablation eigensolver failed");
    const auto &e = eig.eigenvalues();
    result.maximum = e.maxCoeff();
    result.threshold = result.maximum * 1e-12;
    result.rank = static_cast<int>((e.array() > result.threshold).count());
    if (result.rank > 0) {
        result.minimum = e[e.size() - result.rank];
        result.condition = result.maximum / result.minimum;
    }
    return result;
}

void groupStats(Graph &graph, std::ostream &out, std::uint64_t frame, std::uint64_t id, double time,
                const std::string &case_id, const char *stage) {
    struct Values {
        std::vector<double> abs;
        double raw{}, robust{};
        int factors{};
    };
    std::map<std::string, Values> groups;
    for (const auto &f : graph.factors) {
        auto &g = groups[f.type];
        std::vector<double> r(graph.problem->GetCostFunctionForResidualBlock(f.id)->num_residuals());
        double raw{}, robust{};
        if (!graph.problem->EvaluateResidualBlock(f.id, false, &raw, r.data(), nullptr) ||
            !graph.problem->EvaluateResidualBlock(f.id, true, &robust, nullptr, nullptr))
            throw std::runtime_error("ablation group evaluation failed");
        for (double v : r) g.abs.push_back(std::abs(v));
        g.raw += raw;
        g.robust += robust;
        ++g.factors;
    }
    for (auto &[type, g] : groups) {
        std::sort(g.abs.begin(), g.abs.end());
        out << frame << ',' << id << ',' << time << ',' << case_id << ',' << stage << ',' << type << ',' << g.factors
            << ',' << g.abs.size() << ',' << std::sqrt(2. * g.raw / g.abs.size()) << ','
            << g.abs[static_cast<std::size_t>(std::ceil(.9 * g.abs.size())) - 1] << ',' << g.abs.back()
            << ',' << g.raw << ',' << g.robust << '\n';
    }
}

ceres::Solver::Options solverOptions(const YAML::Node &snapshot) {
    ceres::Solver::Options options;
    const auto config = snapshot["options"];
    options.linear_solver_type = static_cast<ceres::LinearSolverType>(config["linear_solver"].as<int>());
    options.trust_region_strategy_type = static_cast<ceres::TrustRegionStrategyType>(config["trust_region"].as<int>());
    options.num_threads = config["threads"].as<int>();
    return options;
}

template <typename Record>
void solve(Graph &graph, const YAML::Node &snapshot, Record record, const std::set<std::size_t> &extra = {}) {
    auto options = solverOptions(snapshot);
    record("before", nullptr, 0);
    ceres::Solver::Summary first;
    options.max_num_iterations = snapshot["options"]["first_iterations"].as<int>();
    ceres::Solve(options, graph.problem.get(), &first);
    record("after_first", &first, 0);
    if (!first.IsSolutionUsable()) return;
    const int removed = graph.cull(extra);
    record("after_outlier_removal", nullptr, removed);
    ceres::Solver::Summary second;
    options.max_num_iterations = snapshot["options"]["second_iterations"].as<int>();
    ceres::Solve(options, graph.problem.get(), &second);
    record("after_second", &second, removed);
}

void stateDeltas(Graph &graph, const YAML::Node &snapshot, std::ostream &out, const std::string &case_id,
                 const char *stage) {
    for (const auto &state : snapshot["states"]) {
        const auto i = state["pose"].as<std::size_t>();
        const auto j = state["mix"].as<std::size_t>();
        const auto b = snapshot["parameters"][i]["value"].as<std::vector<double>>();
        const auto m = snapshot["parameters"][j]["value"].as<std::vector<double>>();
        const auto &p = graph.values.at(i);
        const auto &mix = graph.values.at(j);
        const Eigen::Quaterniond qb(b[6], b[3], b[4], b[5]), q(p[6], p[3], p[4], p[5]);
        out << snapshot["frame"].as<std::uint64_t>() << ',' << snapshot["id"].as<std::uint64_t>() << ','
            << snapshot["time"].as<double>() << ',' << case_id << ',' << stage << ',' << state["id"].as<std::uint64_t>()
            << ',' << state["time"].as<double>() << ',' << state["latest"].as<bool>();
        for (int k = 0; k < 3; ++k) out << ',' << p[k] - b[k];
        out << ',' << qb.angularDistance(q) * 180. / std::acos(-1.);
        const Eigen::AngleAxisd angle(qb.inverse() * q);
        const Eigen::Vector3d signed_angle = angle.angle() * angle.axis();
        for (int k = 0; k < 3; ++k) out << ',' << signed_angle[k];
        for (int k = 0; k < 9; ++k) out << ',' << mix[k] - m[k];
        for (double value : p) out << ',' << value;
        for (double value : mix) out << ',' << value;
        out << '\n';
    }
}
} // namespace

YAML::Node capture(const ceres::Problem &problem, const ceres::Solver::Options &options, int second_iterations,
                   const Parameters &parameters, const Metadata &metadata, std::uint64_t frame, std::uint64_t id,
                   const std::deque<IntegrationStateData> &states) {
    YAML::Node snapshot;
    snapshot["schema"] = 1;
    snapshot["frame"] = frame;
    snapshot["id"] = id;
    snapshot["time"] = states.back().time;
    snapshot["options"]["first_iterations"] = options.max_num_iterations;
    snapshot["options"]["second_iterations"] = second_iterations;
    snapshot["options"]["threads"] = options.num_threads;
    snapshot["options"]["linear_solver"] = static_cast<int>(options.linear_solver_type);
    snapshot["options"]["trust_region"] = static_cast<int>(options.trust_region_strategy_type);
    std::vector<double *> keys;
    problem.GetParameterBlocks(&keys);
    std::unordered_map<const double *, std::size_t> indices;
    for (const auto *p : keys) {
        YAML::Node b;
        indices.emplace(p, indices.size());
        const int size = problem.ParameterBlockSize(p);
        b["value"] = std::vector<double>(p, p + size);
        b["constant"] = problem.IsParameterBlockConstant(p);
        const auto *manifold = problem.GetManifold(p);
        if (manifold && !dynamic_cast<const PoseManifold *>(manifold))
            throw std::runtime_error("unsupported snapshot manifold");
        b["pose_manifold"] = manifold != nullptr;
        if (auto it = parameters.find(p); it != parameters.end()) {
            b["name"] = it->second.name;
            b["state"] = it->second.state;
            b["time"] = it->second.time;
        }
        for (int i = 0; i < size; ++i) {
            const double lower = problem.GetParameterLowerBound(p, i);
            const double upper = problem.GetParameterUpperBound(p, i);
            if (lower == std::numeric_limits<double>::lowest() && upper == std::numeric_limits<double>::max()) continue;
            YAML::Node bound;
            bound["index"] = i;
            bound["lower"] = lower;
            bound["upper"] = upper;
            b["bounds"].push_back(bound);
        }
        snapshot["parameters"].push_back(b);
    }
    for (const auto &s : states) {
        YAML::Node n;
        n["pose"] = indices.at(s.pose);
        n["mix"] = indices.at(s.mix);
        n["id"] = s.stable_id;
        n["time"] = s.time;
        n["latest"] = s.stable_id == states.back().stable_id;
        snapshot["states"].push_back(n);
    }
    std::vector<ceres::ResidualBlockId> ids;
    problem.GetResidualBlocks(&ids);
    for (auto id : ids) {
        YAML::Node f;
        const auto *cost = problem.GetCostFunctionForResidualBlock(id);
        f["cost"] = Codec::encode(*cost);
        const auto loss = kernel(problem.GetLossFunctionForResidualBlock(id));
        if (loss == "unknown") throw std::runtime_error("unsupported snapshot loss");
        f["loss"] = loss;
        problem.GetParameterBlocksForResidualBlock(id, &keys);
        for (const auto *p : keys) f["blocks"].push_back(indices.at(p));
        const auto m = metadata.find(id);
        f["cull"] = m != metadata.end() && m->second.cull;
        snapshot["factors"].push_back(f);
    }
    return snapshot;
}

void save(const YAML::Node &payload, const std::string &path) {
    YAML::Emitter emitter;
    emitter.SetDoublePrecision(std::numeric_limits<double>::max_digits10);
    emitter.SetSeqFormat(YAML::Flow);
    emitter << payload;
    if (!emitter.good()) throw std::runtime_error(emitter.GetLastError());
    const auto tmp = path + ".tmp";
    std::ofstream out(tmp);
    out << emitter.c_str() << '\n';
    out.close();
    if (!out) throw std::runtime_error("could not write " + tmp);
    std::filesystem::rename(tmp, path);
}

void ablationHeaders(std::ostream &summary, std::ostream &states, std::ostream &groups) {
    for (auto *out : {&summary, &states, &groups}) *out << std::setprecision(17);
    summary << "frame_id,optimization_id,sensor_time_s,case,excluded,excluded_count,stage,termination,successful_steps,"
               "failed_steps,initial_cost,final_cost,latest_state_id,delta_position_m,delta_attitude_deg,"
               "delta_velocity_m_s,delta_bg_rad_s,delta_ba_m_s2,cull_removed,dof,rank,h_rank_threshold,h_min_retained,"
               "h_max,h_condition,usable,status\n";
    states << "frame_id,optimization_id,sensor_time_s,case,stage,state_id,state_time_s,latest,delta_px_m,delta_py_m,"
              "delta_pz_m,delta_attitude_deg,delta_rx_rad,delta_ry_rad,delta_rz_rad,delta_vx,delta_vy,delta_vz,delta_bgx,"
              "delta_bgy,delta_bgz,delta_bax,delta_bay,delta_baz,px,py,pz,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz\n";
    groups << "frame_id,optimization_id,sensor_time_s,case,stage,subtype,factors,dimensions,rms,p90,max,raw_cost,robust_cost\n";
}

void ablate(const YAML::Node &s, std::ostream &out, std::ostream &states, std::ostream &groups) {
    if (s["schema"].as<int>() != 1) throw std::runtime_error("unsupported snapshot schema");
    const auto frame = s["frame"].as<std::uint64_t>();
    const auto id = s["id"].as<std::uint64_t>();
    const auto time = s["time"].as<double>();
    const auto latest = s["states"][s["states"].size() - 1];
    const auto pose_i = latest["pose"].as<std::size_t>();
    const auto mix_i = latest["mix"].as<std::size_t>();
    const auto before_p = s["parameters"][pose_i]["value"].as<std::vector<double>>();
    const auto before_m = s["parameters"][mix_i]["value"].as<std::vector<double>>();
    const std::array<std::string, 6> exclusions{"none", "lidar_f2m_pose", "hybrid_msc", "lidar_plane_ba",
                                                   "historical_prior", "all_stationary"};
    for (std::size_t i = 0; i < exclusions.size(); ++i) {
        const std::string case_id(1, static_cast<char>('A' + i));
        const auto &excluded = exclusions[i];
        Graph graph(s, excluded);
        const auto omitted = s["factors"].size() - graph.factors.size();
        auto record = [&](const char *stage, const ceres::Solver::Summary *summary, int removed) {
            const auto r = rank(graph);
            const auto &p = graph.values.at(pose_i);
            const auto &m = graph.values.at(mix_i);
            const auto dp = (Eigen::Map<const Vector3d>(p.data()) - Eigen::Map<const Vector3d>(before_p.data())).norm();
            const double dq = Quaterniond(p[6], p[3], p[4], p[5]).angularDistance(
                Quaterniond(before_p[6], before_p[3], before_p[4], before_p[5])) * 180. / std::acos(-1.);
            out << frame << ',' << id << ',' << time << ',' << case_id << ',' << excluded << ',' << omitted << ',' << stage
                << ',' << (summary ? ceres::TerminationTypeToString(summary->termination_type) : "not_run")
                << ',' << (summary ? summary->num_successful_steps : 0)
                << ',' << (summary ? summary->num_unsuccessful_steps : 0)
                << ',' << (summary ? summary->initial_cost : NAN) << ',' << (summary ? summary->final_cost : NAN)
                << ',' << latest["id"].as<std::uint64_t>() << ',' << dp << ',' << dq;
            for (int offset : {0, 3, 6}) out << ',' << (Eigen::Map<const Vector3d>(m.data() + offset) -
                Eigen::Map<const Vector3d>(before_m.data() + offset)).norm();
            out << ',' << removed << ',' << r.dof << ',' << r.rank << ',' << r.threshold << ',' << r.minimum << ','
                << r.maximum << ',' << r.condition << ',' << (summary && summary->IsSolutionUsable()) << ','
                << (summary && !summary->IsSolutionUsable() ? "solver_unusable" :
                    (r.rank < r.dof ? "rank_deficient" : (i && !omitted ? "factor_absent" : "ok"))) << '\n';
            stateDeltas(graph, s, states, case_id, stage);
            groupStats(graph, groups, frame, id, time, case_id, stage);
        };
        solve(graph, s, record);
    }
}
namespace {

template <class Derived>
std::ostream &list(std::ostream &out, const Eigen::MatrixBase<Derived> &values) {
    for (Eigen::Index i = 0; i < values.rows(); ++i)
        for (Eigen::Index j = 0; j < values.cols(); ++j) {
            if (i || j) out << ' ';
            out << values(i, j);
        }
    return out;
}

std::string ids(const std::set<std::size_t> &values) {
    std::string text;
    for (auto id : values) {
        if (!text.empty()) text += ' ';
        text += std::to_string(id);
    }
    return text;
}

Experiment readExperiment(const YAML::Node &row, const YAML::Node &snapshot) {
    Experiment result;
    result.name = row["name"].as<std::string>();
    if (result.name.empty() || result.name.find_first_of(",\r\n") != std::string::npos)
        throw std::runtime_error("invalid experiment name");
    auto readIds = [&](const YAML::Node &values, auto &out) {
        for (const auto &v : values) {
            const auto id = v.as<std::size_t>();
            if (id == 0 || id > snapshot["factors"].size()) throw std::runtime_error("factor ordinal out of range");
            out.insert(id);
        }
    };
    readIds(row["remove"], result.remove);
    readIds(row["after_first"], result.after_first);
    for (const auto &edit : row["shadow"]) {
        const auto id = edit["id"].as<std::size_t>();
        if (!id || id > snapshot["factors"].size() || result.remove.count(id) || result.after_first.count(id))
            throw std::runtime_error("invalid shadow factor ordinal");
        MscEdit m;
        m.include_depth = edit["include_depth"].as<bool>(true);
        m.depth_sigma_scale = edit["depth_sigma_scale"].as<double>(1.);
        if (!(std::isfinite(m.depth_sigma_scale) && m.depth_sigma_scale > 0.))
            throw std::runtime_error("invalid offline depth sigma scale");
        const auto cost = snapshot["factors"][id - 1]["cost"];
        if (cost["type"].as<std::string>() != "hybrid_msc") throw std::runtime_error("shadow factor is not MSC");
        const auto observations = cost["frames"].as<std::size_t>() - 1;
        std::set<std::size_t> omitted;
        for (const auto &index : edit["omit_observations"]) {
            const auto n = index.as<std::size_t>();
            if (n >= observations) throw std::runtime_error("shadow observation out of range");
            omitted.insert(n);
        }
        if (omitted.size() == observations) throw std::runtime_error("remove the whole factor when omitting all observations");
        m.omitted_observations.assign(omitted.begin(), omitted.end());
        if (!result.shadow.emplace(id, std::move(m)).second) throw std::runtime_error("repeated shadow ordinal");
    }
    for (const auto &row : row["replace_f2m"]) {
        const auto id = row["id"].as<std::size_t>();
        if (!id || id > snapshot["factors"].size() || result.remove.count(id))
            throw std::runtime_error("invalid offline F2M replacement ordinal");
        const auto original = snapshot["factors"][id - 1]["cost"];
        if (original["type"].as<std::string>() != "lidar_f2m_pose")
            throw std::runtime_error("replacement requires an original F2M pose factor");
        auto cost = YAML::Clone(original);
        const auto position = row["position"].as<std::vector<double>>();
        const auto rotation = row["rotation"].as<std::vector<double>>();
        if (position.size() != 3 || rotation.size() != 4)
            throw std::runtime_error("invalid replacement pose");
        cost["position"] = position;
        cost["rotation"] = rotation;
        if (row["std"]) {
            const auto sigmas = row["std"].as<std::vector<double>>();
            if (sigmas.size() != 6) throw std::runtime_error("invalid replacement sigma dimensions");
            std::vector<double> information(36, 0.);
            for (std::size_t k = 0; k < 6; ++k) {
                if (!(std::isfinite(sigmas[k]) && sigmas[k] > 0.))
                    throw std::runtime_error("invalid replacement sigma");
                information[7 * k] = 1. / sigmas[k];
            }
            cost["sqrt_info"] = information;
        }
        if (!result.replacement_f2m.emplace(id, std::move(cost)).second)
            throw std::runtime_error("duplicate offline F2M replacement ordinal");
    }
    return result;
}

void factorValues(Graph &graph, const YAML::Node &snapshot, std::ostream &factor, std::ostream &trace,
                  const Experiment &experiment, const char *stage, bool capture_trace) {
    const auto &case_name = experiment.name;
    const auto frame = snapshot["frame"].as<std::uint64_t>();
    const auto id = snapshot["id"].as<std::uint64_t>();
    const auto time = snapshot["time"].as<double>();
    for (const auto &f : graph.factors) {
        if (f.type != "lidar_f2m_pose" && f.type != "hybrid_msc" && f.type != "hybrid_msc_edited" &&
            f.type != "visual_msc_shadow") continue;
        const auto *cost = graph.problem->GetCostFunctionForResidualBlock(f.id);
        Eigen::VectorXd r(cost->num_residuals());
        double raw{}, robust{};
        if (!graph.problem->EvaluateResidualBlock(f.id, false, &raw, r.data(), nullptr) ||
            !graph.problem->EvaluateResidualBlock(f.id, true, &robust, nullptr, nullptr))
            throw std::runtime_error("factor diagnostic evaluation failed");
        factor << frame << ',' << id << ',' << time << ',' << case_name << ',' << stage << ',' << f.ordinal << ','
            << f.type << ',' << cost->num_residuals() << ',' << raw << ',' << robust << ',';
        list(factor, r) << ',';
        if (f.type == "hybrid_msc" || f.type == "hybrid_msc_edited" || f.type == "visual_msc_shadow") {
            std::vector<double *> keys;
            graph.problem->GetParameterBlocksForResidualBlock(f.id, &keys);
            const auto cost = snapshot["factors"][f.ordinal - 1]["cost"];
            const auto edited = experiment.shadow.find(f.ordinal);
            const auto flags = edited == experiment.shadow.end() ? MscEdit{} : edited->second;
            const auto parts = traceMsc(cost, keys, flags);
            if (parts.valid) factor << parts.before.head(parts.before.size() - (flags.include_depth ? 1 : 0)).norm()
                                    << ',';
            else factor << ',';
            if (flags.include_depth && parts.valid) factor << parts.before.tail(1)[0];
        } else {
            factor << ',';
        }
        factor << '\n';
        if (!capture_trace || f.type != "hybrid_msc") continue;
        std::vector<double *> keys;
        graph.problem->GetParameterBlocksForResidualBlock(f.id, &keys);
        const auto row = snapshot["factors"][f.ordinal - 1]["cost"];
        const auto hybrid = traceMsc(row, keys, {});
        const auto visual = traceMsc(row, keys, {false, {}});
        if (!hybrid.valid) throw std::runtime_error("original MSC trace decomposition failed");
        const auto a = hybrid.nullspace.transpose() * hybrid.inverse_depth_jacobian;
        const auto jacobian = (hybrid.nullspace.transpose() * hybrid.retained_jacobian).eval();
        const double agreement = (hybrid.projected - r).norm();
        if (agreement > 1e-10 * std::max(1., r.norm()))
            throw std::runtime_error("MSC trace does not match original factor");
        trace << frame << ',' << id << ',' << time << ',' << case_name << ',' << stage << ',' << f.ordinal << ','
            << hybrid.before.size() << ',' << hybrid.projected.size() << ',' << visual.valid << ','
            << hybrid.inverse_depth_jacobian.norm() << ',' << visual.inverse_depth_jacobian.norm() << ','
            << a.norm() << ',' << agreement << ',';
        list(trace, hybrid.before) << ',';
        list(trace, hybrid.inverse_depth_jacobian) << ',';
        list(trace, hybrid.nullspace) << ',';
        list(trace, hybrid.projected) << ',';
        list(trace, visual.projected) << ',' << jacobian.norm() << '\n';
    }
}

} // namespace

void runFactorSuite(const YAML::Node &plan, const std::string &output) {
    using Clock = std::chrono::steady_clock;
    const auto elapsed = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    std::filesystem::create_directories(output);
    auto open = [&](const char *name) {
        std::ofstream out(std::filesystem::path(output) / name);
        if (!out) throw std::runtime_error(std::string("cannot open ") + name);
        out << std::setprecision(17);
        return out;
    };
    auto summary = open("msc_ablation_summary.csv");
    auto states = open("msc_ablation_states.csv");
    auto groups = open("msc_ablation_residuals.csv");
    auto factor = open("factor_ablation_residuals.csv");
    auto trace = open("msc_linearization.csv");
    auto timing = open("factor_suite_timing.csv");
    std::ostringstream unused;
    ablationHeaders(unused, states, groups);
    summary << "frame_id,optimization_id,sensor_time_s,case,stage,remove_ids,post_first_remove_ids,shadow_ids,"
               "latest_state_id,active_factors,active_dimensions,robust_graph_cost,termination,successful_steps,failed_steps,"
               "initial_cost,final_cost,cull_removed,rank,dof,h_condition,delta_px_m,delta_py_m,delta_pz_m,"
               "delta_position_m,delta_attitude_deg,delta_velocity_m_s,delta_bg_rad_s,delta_ba_m_s2,solver_ms,status\n";
    factor << "frame_id,optimization_id,sensor_time_s,case,stage,factor_id,subtype,dimension,raw_cost,robust_cost,white_residual,pre_image_white_norm,pre_depth_white\n";
    trace << "frame_id,optimization_id,sensor_time_s,case,stage,factor_id,unprojected_dimension,projected_dimension,"
             "visual_only_valid,inverse_depth_jacobian_norm,visual_only_inverse_depth_jacobian_norm,nullspace_error,"
             "original_projection_error,white_before,inverse_depth_jacobian,q2_row_major,white_joint,"
             "white_visual_only,jacobian_frobenius\n";
    timing << "frame_id,optimization_id,sensor_time_s,case,snapshot_read_ms,graph_build_ms,solver_total_ms,elapsed_ms,status\n";
    for (const auto &capture : plan["snapshots"]) {
        const auto start_load = Clock::now();
        const auto s = YAML::LoadFile(capture["file"].as<std::string>());
        const double load_ms = elapsed(start_load);
        if (s["schema"].as<int>() != 1) throw std::runtime_error("unsupported snapshot schema");
        const auto frame = s["frame"].as<std::uint64_t>();
        const auto id = s["id"].as<std::uint64_t>();
        const auto time = s["time"].as<double>();
        const auto latest = s["states"][s["states"].size() - 1];
        const auto pose_i = latest["pose"].as<std::size_t>();
        const auto mix_i = latest["mix"].as<std::size_t>();
        const auto p0 = s["parameters"][pose_i]["value"].as<std::vector<double>>();
        const auto m0 = s["parameters"][mix_i]["value"].as<std::vector<double>>();
        auto prefix = [&](std::ostream &out, const std::string &name) -> std::ostream & {
            return out << frame << ',' << id << ',' << time << ',' << name;
        };
        for (const auto &row : capture["cases"]) {
            const auto experiment = readExperiment(row, s);
            const auto start = Clock::now();
            double build_ms = NAN, solver_ms = 0.;
            Graph graph(s, "none", &experiment);
            build_ms = elapsed(start);
            std::set<std::size_t> shadows;
            for (const auto &[ordinal, edit] : experiment.shadow) shadows.insert(ordinal);
            auto record = [&](const char *stage, const ceres::Solver::Summary *solved, int culled) {
                if (solved) solver_ms += 1000. * solved->total_time_in_seconds;
                const auto &p = graph.values.at(pose_i);
                const auto &m = graph.values.at(mix_i);
                const Vector3d dp = Eigen::Map<const Vector3d>(p.data()) - Eigen::Map<const Vector3d>(p0.data());
                const auto attitude = Quaterniond(p[6], p[3], p[4], p[5]).angularDistance(
                    Quaterniond(p0[6], p0[3], p0[4], p0[5])) * 180. / std::acos(-1.);
                double value = NAN;
                Rank spectrum;
                const bool evaluated = graph.problem->Evaluate({}, &value, nullptr, nullptr, nullptr);
                if (evaluated) spectrum = rank(graph);
                prefix(summary, experiment.name) << ',' << stage << ',' << ids(experiment.remove) << ','
                    << ids(experiment.after_first) << ',' << ids(shadows) << ',' << latest["id"].as<std::uint64_t>()
                    << ',' << graph.problem->NumResidualBlocks() << ',' << graph.problem->NumResiduals() << ',' << value
                    << ',' << (solved ? ceres::TerminationTypeToString(solved->termination_type) : "not_run")
                    << ',' << (solved ? solved->num_successful_steps : 0)
                    << ',' << (solved ? solved->num_unsuccessful_steps : 0)
                    << ',' << (solved ? solved->initial_cost : NAN) << ',' << (solved ? solved->final_cost : NAN)
                    << ',' << culled << ',' << spectrum.rank << ',' << spectrum.dof << ',' << spectrum.condition
                    << ',' << dp.x() << ',' << dp.y() << ',' << dp.z() << ',' << dp.norm() << ',' << attitude;
                for (int offset : {0, 3, 6}) summary << ',' << (Eigen::Map<const Vector3d>(m.data() + offset) -
                    Eigen::Map<const Vector3d>(m0.data() + offset)).norm();
                summary << ',' << (solved ? 1000. * solved->total_time_in_seconds : 0.) << ','
                    << (!evaluated ? "evaluation_failed" : (solved && !solved->IsSolutionUsable() ? "solver_unusable" :
                        (spectrum.rank < spectrum.dof ? "rank_deficient" : "ok"))) << '\n';
                stateDeltas(graph, s, states, experiment.name, stage);
                if (!evaluated) return;
                groupStats(graph, groups, frame, id, time, experiment.name, stage);
                factorValues(graph, s, factor, trace, experiment, stage, row["trace"].as<bool>(false));
            };
            solve(graph, s, record, experiment.after_first);
            prefix(timing, experiment.name) << ',' << load_ms << ',' << build_ms << ',' << solver_ms << ','
                << elapsed(start) << ",recorded\n";
        }
    }
    if (!summary || !states || !groups || !factor || !trace || !timing)
        throw std::runtime_error("failed to write factor suite outputs");
}
} // namespace backend_diag
