#pragma once

#include "initial/coarse_prior.h"
#include "initial/initializer_config.h"
#include "initial/lidar_scale.h"
#include "initial/startup_diagnostics.h"
#include "visual/visual_drawer.h"

#include <deque>
#include <map>

namespace vins_init {

class Initializer {
public:
    struct Result {
        vector<visual::VisualFrame::Ptr> frames;
        vector<IntegrationState> states;
        vector<PreintegrationPtr> intervals;
        size_t landmarks{0};
        Vector3d gyro_prior{Vector3d::Zero()};
        double gyro_prior_std{0.};
        std::optional<Vector3d> static_body_gravity;
        double static_gravity_std{0.};
    };

    Initializer(visual::Camera::Ptr camera, visual::VisualDrawer::Ptr drawer,
                size_t backend_window_size, int max_features, double reprojection_std, InitializerConfig config,
                const std::string &outputpath);
    bool process(const visual::VisualFrame::Ptr &frame, const Pose &camera_in_body,
                 const std::shared_ptr<const IntegrationParameters> &parameters,
                 const std::deque<std::pair<IMU, IntegrationState>> &imu_window, Result &result);
    void setLidarScan(TimedLidarScan scan, const Pose &lidar_in_body);
    bool usesLidarScale() const { return config_.use_lidar_scale; }
    bool usesMultiWindowPrior() const { return config_.use_multi_window_prior; }
    double oldestTime() const;
    InitializationState state() const { return state_; }
    void setRuntimeDiagnostics(runtime_diag::Logger *logger) { runtime_diagnostics_ = logger; }

private:
    struct Observation {
        cv::Point2f pixel;
        cv::Point2f undistorted;
        Vector2d normalized;
        Vector2d velocity;
    };
    struct Frame {
        visual::VisualFrame::Ptr image;
        std::map<int, Observation> observations;
        double sharpness{0};
        size_t flow_links{0};
    };
    using Window = vector<const Frame *>;

    void track(const visual::VisualFrame::Ptr &frame);
    bool reconstruct(const Window &window, const Pose &camera_in_body,
                     const std::shared_ptr<const IntegrationParameters> &parameters,
                     const std::deque<std::pair<IMU, IntegrationState>> &imu_window, Result &result);
    bool seedMap(const Window &window, const std::map<int, Vector3d> &points,
                 const Matrix3d &world_rotation, Result &result);

    visual::Camera::Ptr camera_;
    visual::VisualDrawer::Ptr drawer_;
    size_t window_size_;
    int max_features_;
    double reprojection_std_;
    InitializerConfig config_;
    InitializationState state_{InitializationState::WaitingData};
    std::ofstream attempts_, seeds_;
    runtime_diag::Logger *runtime_diagnostics_{nullptr};
    int next_id_{0};
    double last_attempt_{0.};
    std::deque<Frame> frames_;
    std::deque<TimedLidarScan> lidar_scans_;
    Pose lidar_in_body_{Matrix3d::Identity(), Vector3d::Zero()};
    CoarsePrior stationary_prior_;
    double last_static_check_{0.};
    cv::Mat previous_image_;
    cv::Ptr<cv::CLAHE> clahe_;
};

} // namespace vins_init
