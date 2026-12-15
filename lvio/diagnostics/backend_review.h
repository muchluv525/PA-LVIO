#pragma once

#include "diagnostics/backend_snapshot.h"
#include "stationary/monitor.h"

#include <filesystem>
#include <fstream>
#include <mutex>

namespace backend_diag {

class Review {
public:
    explicit Review(const std::filesystem::path &output, bool history);
    bool observationHistory() const { return observation_history_; }
    void tagObservationHistory(ceres::ResidualBlockId id, YAML::Node history);
    void begin(std::uint64_t frame, std::uint64_t id, double time, bool active);
    bool active() const { return active_; }
    void tag(ceres::ResidualBlockId id, FactorMetadata metadata);
    void parameter(const double *p, Parameter parameter);
    void stationaryContext(const stationary::Monitor *monitor, std::uint64_t anchor, std::uint64_t attitude,
                           const std::deque<IntegrationStateData> &states, const std::vector<std::uint64_t> &episodes);
    void stage(std::string_view stage, const ceres::Problem &problem, const std::deque<IntegrationStateData> &states);
    void auxiliaryVisual(std::string_view stage, ceres::Problem &problem, ceres::ResidualBlockId id,
                         const FactorMetadata &meta, std::size_t ordinal);
    void snapshot(const ceres::Problem &problem, const ceres::Solver::Options &options, int second_iterations,
                  const std::deque<IntegrationStateData> &states);
    void localF2m(ceres::Problem &problem, const double *pose, const Eigen::Matrix<double, 7, 1> &initial,
                  std::uint64_t scan, double scan_time, std::uint64_t map, int map_points,
                  const std::vector<std::uint64_t> &map_frames, std::size_t features, std::size_t valid, int removed,
                  bool covariance_ok, const Eigen::Matrix<double, 6, 6, Eigen::RowMajor> &covariance,
                  const double *std, const ceres::Solver::Summary &first, const ceres::Solver::Summary &second);
    void marginalization(const YAML::Node &inputs, MarginalizationInfo &info,
                         const std::deque<IntegrationStateData> &states, std::size_t removed,
                         const std::vector<double *> &retained, double milliseconds);

private:
    std::ostream &prefix(std::ostream &out, std::string_view stage);
    void reportError(const char *operation, const std::exception &err) const;

    std::filesystem::path output_;
    std::uint64_t frame_{}, id_{}, anchor_{}, attitude_{}, monitor_episode_{};
    double time_{}, monitor_start_{NAN};
    bool active_{}, observation_history_{};
    std::unordered_map<ceres::ResidualBlockId, YAML::Node> observations_;
    Metadata tags_;
    Parameters parameters_;
    std::unordered_map<ceres::ResidualBlockId, std::size_t> residual_ids_;
    std::unordered_map<const double *, std::size_t> block_ids_;
    std::unordered_map<std::uint64_t, std::uint64_t> episodes_;
    std::ofstream factors_, connectivity_, visual_, msc_, stationary_, f2m_, marginalization_, groups_;
    std::ofstream f2m_covariance_;
    std::mutex f2m_mutex_;
};
} // namespace backend_diag
