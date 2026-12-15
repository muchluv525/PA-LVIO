#pragma once

#include "common/integration_state.h"

#include <ceres/ceres.h>
#include <yaml-cpp/yaml.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace backend_diag { class Review; }

namespace runtime_diag {

struct InitializationAttempt {
    double start{}, end{}, excitation{}, condition{}, baseline{}, imu_rms{}, visual_rms{}, wall_ms{}, cpu_ms{};
    std::size_t frames{}, features{}, flow_links{}, imu_samples{}, landmarks{};
    int rank{}, stage{};
    bool ready{};
    std::string_view reason;
};

struct VisualObservation {
    double time{}, tracking_ms{};
    std::size_t source_id{}, features{}, depth_features{}, reference_tracks{}, new_features{};
    int status{}, keyframe_state{};
    bool new_keyframe{};
};

struct LidarObservation {
    double time{}, start{}, end{};
    std::size_t source_id{}, raw_points{}, filtered_points{}, window_features{}, map_features{}, window_keyframes{};
    bool keyframe{};
};

struct MarginalizationObservation {
    bool valid{};
    std::size_t states_before{}, states_after{}, imu_edges_before{}, imu_edges_after{}, retained_blocks{};
    int eliminated_dim{}, retained_dim{};
    double prior_residual_norm{}, prior_jacobian_norm{}, elapsed_ms{};
};

class Logger {
public:
    static std::shared_ptr<Logger> create(const YAML::Node &config, const std::string &output);
    void beginFrame(std::string_view source, double time);
    void initialization(std::string_view mode, double time, bool accepted, int stage, std::size_t imu_samples,
                        std::size_t landmarks);
    void initializationAttempt(const InitializationAttempt &attempt);
    void visual(const VisualObservation &observation, bool lost);
    void lidar(const LidarObservation &observation);
    void beginOptimization(const IntegrationStateData &latest);
    void stage(std::string_view name, const ceres::Problem &problem,
               const std::deque<IntegrationStateData> &states, const ceres::Solver::Summary *summary = nullptr);
    backend_diag::Review *backend() const { return backend_.get(); }
    const std::vector<std::pair<double, double>> &focusWindows() const { return focus_; }
    bool sample() const { return detailed_; }
    void marginalization(const MarginalizationObservation &observation);
    void propagation(std::string_view kind, const IntegrationState &seed, const IntegrationState &before,
                     const IntegrationState &after, double imu_start, double imu_end, std::size_t imu_count,
                     double elapsed_ms);
    void event(std::string_view code, double time, double value);

private:
    struct Context {
        std::uint64_t frame{}, optimization{};
        double frame_time{}, time{};
        std::string_view source;
    };
    struct Correction {
        Context context;
        std::uint64_t latest_state{};
        double position_m{}, angle_deg{}, velocity_m_s{};
    };

    explicit Logger(const YAML::Node &config, const std::string &output);
    bool inFocus(double time) const;
    void collectFactors(std::string_view stage, const ceres::Problem &problem,
                        const std::deque<IntegrationStateData> &states);
    void writeState(std::ostream &out, std::string_view stage, const IntegrationStateData &state);

    std::shared_ptr<backend_diag::Review> backend_;
    Context context_;
    std::deque<Correction> recent_;
    IntegrationStateData before_{};
    IntegrationStateData previous_stage_{};
    std::vector<std::pair<double, double>> focus_;
    std::size_t frame_every_{}, optimization_every_{}, event_limit_{}, event_count_{}, context_limit_{};
    double jump_m_{}, jump_deg_{};
    bool detailed_{false};
    std::ofstream initialization_, attempts_, visual_, lidar_, optimization_, states_, factors_, information_;
    std::ofstream marginalization_, propagation_, events_, contexts_;
};

} // namespace runtime_diag
