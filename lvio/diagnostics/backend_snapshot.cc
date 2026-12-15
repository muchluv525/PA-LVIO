#include "diagnostics/backend_snapshot.h"
#include "factors/pose_manifold.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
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

struct Graph {
    struct Factor {
        ceres::ResidualBlockId id;
        std::string type;
        bool cull;
    };
    std::vector<std::vector<double>> values;
    std::vector<Factor> factors;
    ceres::Problem::Options settings;
    std::unique_ptr<ceres::Problem> problem;

    Graph(const YAML::Node &snapshot, const std::string &drop) {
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
        for (const auto &f : snapshot["factors"]) {
            const auto type = f["cost"]["type"].as<std::string>();
            if (type == drop || (drop == "all_stationary" && stationary(type))) continue;
            std::vector<double *> blocks;
            for (const auto &index : f["blocks"]) blocks.push_back(values.at(index.as<std::size_t>()).data());
            auto cost = Codec::decode(f["cost"]);
            auto *loss = f["loss"].as<std::string>() == "Huber(1)" ? new ceres::HuberLoss(1.) : nullptr;
            const auto id = problem->AddResidualBlock(cost.release(), loss, blocks);
            factors.push_back({id, type, f["cull"].as<bool>()});
        }
    }

    int cull() {
        const auto keep = std::remove_if(factors.begin(), factors.end(), [this](const Factor &f) {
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
                char case_id, const char *stage) {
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

void stateDeltas(Graph &graph, const YAML::Node &snapshot, std::ostream &out, char case_id, const char *stage) {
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
    auto options = ceres::Solver::Options{};
    options.linear_solver_type = static_cast<ceres::LinearSolverType>(s["options"]["linear_solver"].as<int>());
    options.trust_region_strategy_type = static_cast<ceres::TrustRegionStrategyType>(s["options"]["trust_region"].as<int>());
    options.num_threads = s["options"]["threads"].as<int>();
    for (std::size_t i = 0; i < exclusions.size(); ++i) {
        const auto case_id = static_cast<char>('A' + i);
        const auto &excluded = exclusions[i];
        Graph graph(s, excluded);
        const auto omitted = s["factors"].size() - graph.factors.size();
        int removed = 0;
        auto record = [&](const char *stage, const ceres::Solver::Summary *summary) {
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
        record("before", nullptr);
        ceres::Solver::Summary first;
        options.max_num_iterations = s["options"]["first_iterations"].as<int>();
        ceres::Solve(options, graph.problem.get(), &first);
        record("after_first", &first);
        if (!first.IsSolutionUsable()) continue;
        removed = graph.cull();
        record("after_outlier_removal", nullptr);
        ceres::Solver::Summary second;
        options.max_num_iterations = s["options"]["second_iterations"].as<int>();
        ceres::Solve(options, graph.problem.get(), &second);
        record("after_second", &second);
    }
}
} // namespace backend_diag
