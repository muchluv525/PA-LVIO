#include "initial/vio_initializer.h"
#include "common/rotation.h"
#include "initial/initial_sfm.h"
#include "initial/imu_window.h"
#include "initial/handoff.h"
#include "initial/joint_initializer.h"
#include "initial/initialization_evaluator.h"

#include "common/logging.h"
#include "common/misc.h"
#include "visual/camera.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>

namespace vins_init {
namespace {

constexpr double kMinRotationCompensatedParallax = 3. / 460.;
constexpr double kMinFrameInterval = 0.085;
constexpr double kMaxFrameInterval = 0.5;
constexpr size_t kWideWindowStride = 3;

struct RelativeCandidate {
    int anchor;
    Matrix3d rotation;
    Vector3d translation;
    double score;
};

vector<RelativeCandidate> relativeCandidates(const vector<SFMFeature> &features, int newest,
                                             const vector<double> &times, const vector<double> &sharpness,
                                             const std::string &method, double focal) {
    vector<RelativeCandidate> candidates;
    for (int i = 0; i < newest; ++i) {
        const auto started = std::chrono::steady_clock::now();
        vector<cv::Point2f> left, right;
        for (const auto &feature : features) {
            const auto &obs = feature.observation;
            if (obs.front().first > i || obs.back().first != newest) {
                continue;
            }
            const auto old = std::find_if(obs.begin(), obs.end(), [i](const auto &point) { return point.first == i; });
            if (old == obs.end()) {
                continue;
            }
            left.emplace_back(old->second.x(), old->second.y());
            right.emplace_back(obs.back().second.x(), obs.back().second.y());
        }
        if (left.size() <= 20) {
            continue;
        }
        cv::Mat mask, r, t;
        const cv::Mat identity = cv::Mat::eye(3, 3, CV_64F);
        const cv::Mat essential = method == "essential"
            ? cv::findEssentialMat(left, right, identity, cv::RANSAC, 0.99, 0.8 / focal, 300, mask)
            : cv::findFundamentalMat(left, right, cv::FM_RANSAC, 0.3 / 460., 0.99, 300, mask);
        if (essential.rows != 3 || essential.cols != 3) {
            continue;
        }
        const int ransac_inliers = cv::countNonZero(mask);
        const int inliers = cv::recoverPose(essential, left, right, identity, r, t, 50., mask);
        const double inlier_ratio = static_cast<double>(inliers) / left.size();
        if (inliers <= 12 || inlier_ratio < 0.25) {
            continue;
        }
        Matrix3d camera_rotation;
        Vector3d camera_translation;
        cv::cv2eigen(r, camera_rotation);
        cv::cv2eigen(t, camera_translation);
        vector<double> translation_parallax;
        vector<double> angles;
        vector<cv::Point2f> covered;
        for (size_t k = 0; k < left.size(); ++k) {
            if (!mask.at<uchar>(static_cast<int>(k))) {
                continue;
            }
            const Vector3d ray = camera_rotation * Vector3d(left[k].x, left[k].y, 1.);
            if (ray.z() > 0.) {
                translation_parallax.push_back((ray.hnormalized() - Vector2d(right[k].x, right[k].y)).norm());
                const Vector3d observed(right[k].x, right[k].y, 1.);
                angles.push_back(std::atan2(ray.cross(observed).norm(), ray.dot(observed)));
                covered.push_back(right[k]);
            }
        }
        if (translation_parallax.size() <= 12) {
            continue;
        }
        const auto median = translation_parallax.begin() + translation_parallax.size() / 2;
        std::nth_element(translation_parallax.begin(), median, translation_parallax.end());
        if (*median < kMinRotationCompensatedParallax) {
            continue;
        }
        const auto median_angle = angles.begin() + angles.size() / 2;
        std::nth_element(angles.begin(), median_angle, angles.end());
        vector<cv::Point2f> hull;
        cv::convexHull(covered, hull);
        const double coverage = cv::contourArea(hull);
        cv::Mat homography_mask;
        cv::findHomography(left, right, cv::RANSAC, 2. / focal, homography_mask, 150, 0.99);
        const double homography_ratio = homography_mask.empty() ? 0. :
                                       static_cast<double>(cv::countNonZero(homography_mask)) / left.size();
        // A plane can still provide a valid baseline; require stronger angular support when H dominates.
        if (coverage < 0.015 || (homography_ratio > 0.90 && *median_angle < 0.012)) {
            continue;
        }
        const double span = times.back() - times[i];
        const double score = std::sqrt(static_cast<double>(left.size())) * inlier_ratio *
            std::min(*median_angle / 0.035, 1.5) * std::sqrt(coverage) *
            std::clamp(std::sqrt(sharpness[i] / 100.), 0.25, 2.) * std::log1p(span);
        const Matrix3d rotation = camera_rotation.transpose();
        candidates.push_back({i, rotation, -rotation * camera_translation, score});
        LOGI << "SFM_PAIR method=" << method << " anchor=" << i << " matches=" << left.size()
             << " ransac=" << ransac_inliers << " positive=" << inliers << " ratio=" << inlier_ratio
             << " parallax_px=" << *median * focal << " angle_deg=" << *median_angle * R2D
             << " coverage=" << coverage << " homography_ratio=" << homography_ratio << " span=" << span
             << " score=" << score << " ms="
             << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto &a, const auto &b) {return a.score > b.score;});
    return candidates;
}

} // namespace

Initializer::Initializer(visual::Camera::Ptr camera, visual::VisualDrawer::Ptr drawer,
                         size_t backend_window_size, int max_features, double reprojection_std,
                         InitializerConfig config, const std::string &outputpath)
    : camera_(std::move(camera)), drawer_(std::move(drawer)),
      window_size_(std::max<size_t>(4, std::min(backend_window_size, config.window_size))),
      max_features_(std::max(1, max_features)), reprojection_std_(reprojection_std), config_(std::move(config)),
      clahe_(cv::createCLAHE(3., {8, 8})) {
    if (config_.diagnostics) {
        attempts_.open(outputpath + "/initialization_attempts.csv");
        attempts_ << "start,end,frames,features,flow_links,imu_samples,landmarks,excitation,rank,condition,"
                     "metric_baseline,map_imu_rms,joint_visual_rms_px,stage,ready,reason,wall_ms,cpu_ms\n";
        seeds_.open(outputpath + "/initialization_states.csv");
        seeds_ << "stamp,x,y,z,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz\n";
    }
}

void Initializer::setLidarScan(TimedLidarScan scan, const Pose &lidar_in_body) {
    if (lidar_scans_.empty() || lidar_scans_.back().time < scan.time) {
        lidar_scans_.push_back(std::move(scan));
    }
    while (!lidar_scans_.empty() && lidar_scans_.front().time < lidar_scans_.back().time - config_.max_window_duration) {
        lidar_scans_.pop_front();
    }
    lidar_in_body_ = lidar_in_body;
}

double Initializer::oldestTime() const {
    const double oldest_frame = frames_.empty() ? 0. : frames_.front().image->stamp();
    if (config_.enforce_static_consistency && stationary_prior_.windows >= 2) {
        return std::min(oldest_frame, stationary_prior_.last_static_time);
    }
    return oldest_frame;
}

void Initializer::track(const visual::VisualFrame::Ptr &frame) {
    cv::Mat current;
    clahe_->apply(frame->image(), current);
    const int separation = 20;
    const int border = 2;
    const cv::Rect usable(border, border, current.cols - 2 * border, current.rows - 2 * border);
    cv::Mat mask(current.size(), CV_8UC1, cv::Scalar(255));
    vector<int> ids;
    vector<cv::Point2f> pixels, arrows_from, arrows_to;

    if (!frames_.empty() && !frames_.back().observations.empty()) {
        const auto &old = frames_.back().observations;
        vector<cv::Point2f> before, after, reverse;
        for (const auto &[id, point] : old) {
            ids.push_back(id);
            before.push_back(point.pixel);
        }
        vector<uchar> forward_status, reverse_status;
        vector<float> error;
        cv::calcOpticalFlowPyrLK(previous_image_, current, before, after, forward_status, error, {21, 21}, 3);
        cv::calcOpticalFlowPyrLK(current, previous_image_, after, reverse, reverse_status, error, {21, 21}, 3);
        vector<int> kept_ids;
        for (size_t k = 0; k < before.size(); ++k) {
            if (forward_status[k] && reverse_status[k] && usable.contains(cv::Point(after[k])) &&
                cv::norm(before[k] - reverse[k]) <= 0.5) {
                kept_ids.push_back(ids[k]);
                pixels.push_back(after[k]);
                arrows_from.push_back(before[k]);
                arrows_to.push_back(after[k]);
                cv::circle(mask, after[k], separation, 0, cv::FILLED);
            }
        }
        ids.swap(kept_ids);
    }

    const int remaining = max_features_ - static_cast<int>(pixels.size());
    if (remaining > 0) {
        vector<cv::Point2f> added;
        cv::goodFeaturesToTrack(current, added, remaining, 0.01, separation, mask);
        for (const auto &point : added) {
            ids.push_back(next_id_++);
            pixels.push_back(point);
        }
    }
    auto undistorted = pixels;
    if (!undistorted.empty()) {
        camera_->undistortPoints(undistorted);
    }
    cv::Mat downsampled, laplacian;
    cv::resize(current, downsampled, {}, 0.5, 0.5, cv::INTER_AREA);
    cv::Laplacian(downsampled, laplacian, CV_32F);
    cv::Scalar mean, deviation;
    cv::meanStdDev(laplacian, mean, deviation);
    Frame tracked{frame, {}, deviation[0] * deviation[0], arrows_to.size()};
    for (size_t k = 0; k < ids.size(); ++k) {
        const Vector2d bearing = camera_->pixel2cam(undistorted[k]).head<2>();
        Vector2d velocity = Vector2d::Zero();
        if (k < arrows_to.size()) {
            const double dt = frame->stamp() - frames_.back().image->stamp();
            velocity = (bearing - frames_.back().observations.at(ids[k]).normalized) / dt;
        }
        tracked.observations.emplace(ids[k], Observation{pixels[k], undistorted[k], bearing, velocity});
    }
    if (drawer_ && drawer_->wantsTrackingImage()) {
        drawer_->updateTrackedRefPoints(arrows_from, arrows_to);
        drawer_->updateFrame(frame);
    }
    previous_image_ = std::move(current);
    frames_.push_back(std::move(tracked));
    while (frames_.size() > 1 + kWideWindowStride * (window_size_ - 1) ||
           frames_.back().image->stamp() - frames_.front().image->stamp() > config_.max_window_duration) {
        frames_.pop_front();
    }
}

bool Initializer::process(const visual::VisualFrame::Ptr &frame, const Pose &camera_in_body,
                          const std::shared_ptr<const IntegrationParameters> &parameters,
                          const std::deque<std::pair<IMU, IntegrationState>> &imu_window, Result &result) {
    state_ = InitializationState::WaitingData;
    if (!frames_.empty()) {
        const double dt = frame->stamp() - frames_.back().image->stamp();
        if (dt < kMinFrameInterval) {
            return false;
        }
        if (dt > kMaxFrameInterval) {
            frames_.clear();
            previous_image_.release();
            last_attempt_ = 0.;
        }
    }
    track(frame);
    if (frames_.size() < window_size_ || frame->stamp() - last_attempt_ < 0.15) {
        return false;
    }
    last_attempt_ = frame->stamp();
    try {
        for (const auto stride : {kWideWindowStride, size_t(1)}) {
            const size_t span = 1 + stride * (window_size_ - 1);
            if (frames_.size() < span) {
                continue;
            }
            Window window;
            for (size_t i = frames_.size() - span; i < frames_.size(); i += stride) {
                window.push_back(&frames_[i]);
            }
            if (reconstruct(window, camera_in_body, parameters, imu_window, result)) {
                return true;
            }
        }
        return false;
    } catch (const cv::Exception &error) {
        state_ = InitializationState::Failed;
        LOGW << "VINS initialization OpenCV failure: " << error.what();
        return false;
    }
}

bool Initializer::reconstruct(const Window &window, const Pose &camera_in_body,
                              const std::shared_ptr<const IntegrationParameters> &parameters,
                              const std::deque<std::pair<IMU, IntegrationState>> &imu_window, Result &result) {
    const double start_time = window.front()->image->stamp();
    if (config_.use_static_prior && config_.use_multi_window_prior && config_.enforce_static_consistency &&
        start_time - last_static_check_ >= 0.30) {
        last_static_check_ = start_time;
        const auto measured = coarseImuPrior(imu_window, start_time, parameters->gravity.norm(),
                                             config_.inertial.gyro_prior);
        if (measured.windows >= 2 && measured.last_static_time > stationary_prior_.last_static_time) {
            stationary_prior_ = measured;
        }
    }
    const int count = static_cast<int>(window.size());
    state_ = InitializationState::VisualSfm;
    AttemptTrace trace(attempts_, state_, window.front()->image->stamp(), window.back()->image->stamp(), count);
    trace.runtime_diagnostics = runtime_diagnostics_;
    trace.reason = "insufficient visual structure or parallax";
    std::map<int, SFMFeature> tracks;
    for (int i = 0; i < count; ++i) {
        trace.features += window[i]->observations.size();
        trace.links += window[i]->flow_links;
        for (const auto &[id, obs] : window[i]->observations) {
            auto &track = tracks[id];
            track.id = id;
            track.observation.emplace_back(i, obs.normalized);
        }
    }
    vector<SFMFeature> features;
    for (auto &[id, track] : tracks) {
        if (track.observation.size() >= 2) {
            features.push_back(std::move(track));
        }
    }
    int anchor = -1;
    vector<Quaterniond> camera_rotations(count);
    vector<Vector3d> camera_centers(count);
    std::map<int, Vector3d> points;
    GlobalSFM sfm;
    vector<double> times, sharpness;
    for (const auto *frame : window) {
        times.push_back(frame->image->stamp());
        sharpness.push_back(frame->sharpness);
    }
    const auto candidates = relativeCandidates(features, count - 1, times, sharpness, config_.relative_pose,
                                               camera_->focalLength());
    const auto started = std::chrono::steady_clock::now();
    for (size_t attempt = 0; attempt < std::min<size_t>(3, candidates.size()); ++attempt) {
        const auto &pair = candidates[attempt];
        auto candidate_features = features;
        if (sfm.construct(count, camera_rotations.data(), camera_centers.data(), pair.anchor,
                          pair.rotation, pair.translation, candidate_features, points)) {
            anchor = pair.anchor;
            break;
        }
    }
    if (anchor < 0) {
        LOG_EVERY_N_SEC(INFO, 2) << "VINS initialization waiting for visual SfM at "
                                << Logging::doubleData(window.back()->image->stamp());
        return false;
    }
    LOGI << "SFM_WINDOW start=" << Logging::doubleData(times.front()) << " end=" << Logging::doubleData(times.back())
         << " frames=" << count << " tracks=" << tracks.size() << " multiframe_tracks=" << features.size()
         << " points=" << points.size() << " anchor=" << anchor << " ms="
         << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();

    Result candidate;
    state_ = InitializationState::LinearAlignment;
    trace.reason = "invalid or discontinuous IMU interval";
    vector<Matrix3d> body_rotations;
    auto inertial_options = config_.inertial;
    Vector3d static_gyro;
    std::optional<CoarsePrior> static_reference;
    if (config_.use_static_prior && config_.use_multi_window_prior) {
        auto coarse = coarseImuPrior(imu_window, times.front(), parameters->gravity.norm(),
                                     inertial_options.gyro_prior);
        if (config_.enforce_static_consistency && coarse.windows < 2 && stationary_prior_.windows >= 2 &&
            stationary_prior_.last_static_time <= times.front()) {
            coarse = stationary_prior_;
        }
        if (coarse.windows >= 2) {
            inertial_options.gyro_prior = coarse.gyro;
            if (config_.enforce_static_consistency) {
                const double age = times.front() - coarse.last_static_time;
                const double averaging_time = 0.65 * coarse.windows;
                const double rotation_noise = parameters->gyr_arw / std::sqrt(averaging_time);
                const double decorrelation = -std::expm1(-2. * age / parameters->corr_time);
                const double drift = parameters->gyr_bias_std * std::sqrt(std::max(0., decorrelation));
                const auto gyro_sigma = coarse.gyro_stdev.cwiseMax(std::hypot(rotation_noise, drift)).eval();
                inertial_options.static_gyro_limit = 3. * gyro_sigma;
                inertial_options.gyro_prior_std = gyro_sigma.maxCoeff();
                static_reference = coarse;
                if (config_.mode == Mode::Map && config_.lock_gyro_after_static) {
                    inertial_options.estimate_gyro = false;
                }
            }
            const double roll = std::atan2(-coarse.accel.y(), -coarse.accel.z());
            const double pitch = std::atan2(coarse.accel.x(), std::hypot(coarse.accel.y(), coarse.accel.z()));
            LOGI << "INIT_COARSE windows=" << coarse.windows << " roll_pitch_deg=" << roll * R2D
                 << " " << pitch * R2D << " bg_rad_s=" << coarse.gyro.transpose()
                 << " specific_force_m_s2=" << coarse.accel.transpose() << " bg_window_std="
                 << coarse.gyro_stdev.transpose() << " force_window_std=" << coarse.accel_stdev.transpose()
                 << " prior_age_s=" << times.front() - coarse.last_static_time
                 << " lock_gyro=" << (inertial_options.static_gyro_limit.has_value() && !inertial_options.estimate_gyro);
        } else {
            LOGI << "INIT_COARSE weak_static_prior windows=" << coarse.windows;
        }
    } else if (config_.use_static_prior && stationaryGyroPrior(imu_window, times.front(), parameters->gravity.norm(),
                                                       inertial_options.gyro_prior, static_gyro)) {
        inertial_options.gyro_prior = static_gyro;
        LOGI << "INIT_STATIC_PRIOR end=" << Logging::doubleData(times.front()) << " bg_rad_s=" << static_gyro.transpose();
    }
    for (int i = 0; i < count; ++i) {
        const auto &frame = window[i]->image;
        candidate.frames.push_back(frame);
        body_rotations.emplace_back(camera_rotations[i].toRotationMatrix() * camera_in_body.R.transpose());
        if (i == 0) {
            continue;
        }
        vector<IMU> samples;
        const double start = candidate.frames[i - 1]->stamp();
        const double end = frame->stamp();
        if (!sliceImu(imu_window, start, end, 0.05, samples)) {
            LOGI << "VINS initialization rejected missing or discontinuous IMU interval";
            return false;
        }
        trace.imu_samples += samples.size() - 1;
        IntegrationState seed{.time = start, .q = Quaterniond::Identity(),
                              .bg = inertial_options.gyro_prior, .ba = inertial_options.accel_prior};
        auto interval = Preintegration::createPreintegration(parameters, samples.front(), seed);
        for (size_t k = 1; k < samples.size(); ++k) {
            interval->addNewImu(samples[k]);
        }
        candidate.intervals.push_back(std::move(interval));
    }

    if (config_.use_lidar_scale) {
        const vector<TimedLidarScan> scans(lidar_scans_.begin(), lidar_scans_.end());
        LidarScaleDiagnostics lidar_quality;
        inertial_options.lidar_scale = estimateLidarScale(scans, times, body_rotations, camera_centers,
                                                          camera_in_body, lidar_in_body_, lidar_quality);
        LOGI << "INIT_LIDAR_SCALE scans=" << scans.size() << " pairs=" << lidar_quality.pairs
             << " observable_pairs=" << lidar_quality.observable_pairs << " projected_rms=" << lidar_quality.rms
             << " accepted=" << static_cast<bool>(inertial_options.lidar_scale)
             << " scale=" << (inertial_options.lidar_scale ? inertial_options.lidar_scale->value : 0.)
             << " sigma=" << (inertial_options.lidar_scale ? inertial_options.lidar_scale->sigma : 0.);
    }

    Alignment alignment;
    const bool aligned = align(body_rotations, camera_centers, camera_in_body.t, parameters->gravity.norm(),
                               candidate.intervals, alignment, config_.min_excitation, inertial_options.lidar_scale,
                               inertial_options.static_gyro_limit.has_value() && !inertial_options.estimate_gyro);
    trace.excitation = alignment.excitation;
    trace.linear_rank = alignment.rank;
    trace.condition = alignment.condition;
    trace.reason = "linear alignment failed excitation, rank, scale or gravity";
    if (!aligned) {
        return false;
    }
    if (static_reference && config_.mode != Mode::Linear) {
        vector<IMU> samples;
        const double reference_time = static_reference->last_static_time;
        if (sliceImu(imu_window, reference_time, times.front(), 0.03, samples)) {
            const Vector3d specific_force = static_reference->accel - inertial_options.accel_prior;
            Vector3d body_gravity = -specific_force.normalized();
            for (size_t i = 1; i < samples.size(); ++i) {
                const auto &sample = samples[i];
                const Quaterniond delta = Rotation::rotvec2quaternion(sample.dtheta - sample.dt * static_reference->gyro);
                body_gravity = delta.conjugate() * body_gravity;
            }
            inertial_options.static_gravity_direction = (body_rotations.front() * body_gravity).normalized();
            const double accel_sigma = std::hypot(inertial_options.accel_prior_std, static_reference->accel_stdev.norm());
            const double age = times.front() - reference_time;
            const double angular_sigma = std::hypot(age * inertial_options.gyro_prior_std,
                                                     std::sqrt(age) * parameters->gyr_arw);
            inertial_options.static_gravity_std = std::hypot(accel_sigma / parameters->gravity.norm(), angular_sigma);
        }
    }
    auto estimate = fromLinear(body_rotations, alignment);
    if (config_.mode == Mode::Map || config_.mode == Mode::MapJoint) {
        state_ = InitializationState::InertialMap;
        InertialQuality quality;
        std::string failure;
        if (!optimizeInertial(body_rotations, camera_centers, camera_in_body.t, parameters, candidate.intervals,
                              inertial_options, estimate, quality, failure)) {
            trace.reason = failure;
            trace.map_rms = quality.rms_after;
            LOGI << "INIT_MAP_FAILED reason=" << failure << " before=" << quality.rms_before
                 << " after=" << quality.rms_after;
            return false;
        }
        trace.map_rms = quality.rms_after;
        LOGI << "INIT_MAP rms_before=" << quality.rms_before << " rms_after=" << quality.rms_after
             << " scale_before=" << alignment.scale << " scale_after=" << estimate.scale
             << " bg_before=" << alignment.gyro_bias.transpose() << " bg_after=" << estimate.gyro.transpose()
             << " ba_before=" << alignment.accel_bias.transpose() << " ba_after=" << estimate.accel.transpose()
             << " gravity_before=" << (-alignment.gravity).transpose() << " gravity_after="
             << estimate.gravity.transpose() << " iterations=" << quality.iterations << " ms=" << quality.elapsed_ms;
        candidate.intervals = repropagate(parameters, candidate.intervals, estimate.gyro, estimate.accel, false);
    }
    if (inertial_options.static_gravity_direction) {
        const auto &predicted = *inertial_options.static_gravity_direction;
        const double deviation = std::acos(std::clamp(estimate.gravity.normalized().dot(predicted), -1., 1.));
        const double limit = 3. * inertial_options.static_gravity_std;
        LOGI << "INIT_STATIC_GRAVITY deviation_deg=" << deviation * R2D << " limit_deg=" << limit * R2D;
        if (!std::isfinite(deviation) || deviation > limit) {
            trace.reason = "motion gravity estimate conflicts with the stationary measurement";
            return false;
        }
        candidate.static_body_gravity = body_rotations.front().transpose() * predicted;
        candidate.static_gravity_std = inertial_options.static_gravity_std;
    }
    candidate.gyro_prior = inertial_options.gyro_prior;
    if (inertial_options.static_gyro_limit && !inertial_options.estimate_gyro) {
        candidate.gyro_prior_std = inertial_options.gyro_prior_std;
    }
    const double metric_baseline = estimate.scale * (camera_centers.back() - camera_centers[anchor]).norm();
    trace.baseline = metric_baseline;
    if (metric_baseline < config_.min_baseline) {
        state_ = InitializationState::Quality;
        trace.reason = "insufficient metric camera baseline";
        LOGI << "VINS initialization rejected " << metric_baseline << " m camera baseline";
        return false;
    }
    const Vector3d origin = estimate.scale * camera_centers.front() - body_rotations.front() * camera_in_body.t;
    for (int i = 0; i < count; ++i) {
        candidate.states.push_back({
            .time = candidate.frames[i]->stamp(),
            .p = estimate.scale * camera_centers[i] - body_rotations[i] * camera_in_body.t - origin,
            .q = Quaterniond(body_rotations[i]).normalized(),
            .v = estimate.velocities[i],
            .bg = estimate.gyro,
            .ba = estimate.accel,
        });
    }
    for (auto &[id, point] : points) {
        point = estimate.scale * point - origin;
    }
    if (config_.mode == Mode::MapJoint) {
        state_ = InitializationState::JointBa;
        vector<JointLandmark> landmarks;
        for (const auto &[id, point] : points) {
            JointLandmark landmark{id, point, {}};
            for (size_t i = 0; i < window.size(); ++i) {
                const auto entry = window[i]->observations.find(id);
                if (entry != window[i]->observations.end()) {
                    landmark.observations.push_back({i, entry->second.normalized});
                }
            }
            landmarks.push_back(std::move(landmark));
        }
        JointQuality quality;
        std::string failure;
        if (!optimizeJoint(candidate.states, landmarks, estimate.gravity, camera_in_body, reprojection_std_,
                           camera_->focalLength(), config_.joint_iterations, config_.min_landmarks,
                           parameters, candidate.intervals, inertial_options, quality, failure)) {
            trace.reason = failure;
            trace.joint_px = quality.visual_rms_after;
            LOGI << "INIT_JOINT_FAILED reason=" << failure;
            return false;
        }
        trace.joint_px = quality.visual_rms_after;
        points.clear();
        for (const auto &landmark : landmarks) {
            points.emplace(landmark.id, landmark.point);
        }
        const auto &state = candidate.states.front();
        candidate.intervals = repropagate(parameters, candidate.intervals, state.bg, state.ba, false);
        LOGI << "INIT_JOINT rmse_before_px=" << quality.visual_rms_before
             << " rmse_after_px=" << quality.visual_rms_after << " imu_rms=" << quality.motion_rms_after
             << " points=" << points.size() << " iterations=" << quality.iterations << " ms=" << quality.elapsed_ms;
    }
    state_ = InitializationState::Quality;
    trace.reason = "final inertial or reprojection quality rejected";
    std::string quality_reason;
    if (config_.mode != Mode::Linear && config_.use_observability &&
        !stateQuality(candidate.states, estimate.gravity, -alignment.gravity, inertial_options.gyro_prior,
                      inertial_options.accel_prior, config_.max_gyro_delta, config_.max_accel_delta,
                      config_.max_initial_speed, quality_reason)) {
        LOGI << "INIT_QUALITY_FAILED reason=" << quality_reason;
        trace.reason = quality_reason;
        return false;
    }
    Matrix3d world = Quaterniond::FromTwoVectors(estimate.gravity, parameters->gravity).toRotationMatrix();
    const Matrix3d first = world * candidate.states.front().q.toRotationMatrix();
    const double yaw = std::atan2(first(1, 0), first(0, 0));
    world = Eigen::AngleAxisd(-yaw, Vector3d::UnitZ()) * world;
    for (int i = 0; i < count; ++i) {
        auto &state = candidate.states[i];
        state.p = world * state.p;
        state.v = world * state.v;
        state.q = (Quaterniond(world) * state.q).normalized();
        const auto body = state.q.toRotationMatrix();
        const auto &source = window[i]->image;
        auto clone = std::make_shared<visual::VisualFrame>(source->id(), source->stamp(), source->rawImage().clone());
        clone->setTimeDelay(source->timeDelay());
        candidate.frames[i] = std::move(clone);
        candidate.frames[i]->setPose({body * camera_in_body.R, state.p + body * camera_in_body.t});
    }
    if (!seedMap(window, points, world, candidate)) {
        trace.landmarks = candidate.landmarks;
        return false;
    }
    if (!prepareHandoffIntervals(parameters, candidate.states, candidate.intervals)) {
        trace.reason = "handoff failed interval/state consistency validation";
        return false;
    }
    trace.landmarks = candidate.landmarks;
    trace.reason.clear();
    state_ = InitializationState::Ready;
    if (seeds_.is_open()) {
        seeds_ << std::setprecision(16);
        for (const auto &s : candidate.states) {
            seeds_ << s.time << ',' << s.p.x() << ',' << s.p.y() << ',' << s.p.z()
                   << ',' << s.q.x() << ',' << s.q.y() << ',' << s.q.z() << ',' << s.q.w();
            for (const auto &v : {s.v, s.bg, s.ba}) {
                seeds_ << ',' << v.x() << ',' << v.y() << ',' << v.z();
            }
            seeds_ << '\n';
        }
        seeds_.flush();
    }
    LOGI << "VINS initialization camera baseline " << metric_baseline << " m";
    result = std::move(candidate);
    return true;
}

bool Initializer::seedMap(const Window &window, const std::map<int, Vector3d> &points,
                          const Matrix3d &world_rotation, Result &result) {
    using namespace visual;
    size_t latest_points = 0;
    std::array<bool, 12> coverage{};
    for (const auto &[id, position] : points) {
        Vector3d world = world_rotation * position;
        if (!world.allFinite()) {
            continue;
        }
        vector<std::pair<size_t, const Observation *>> supported;
        for (size_t i = 0; i < window.size(); ++i) {
            const auto found = window[i]->observations.find(id);
            if (found != window[i]->observations.end() &&
                VisualMapPoint::isGoodToTrack(camera_, found->second.undistorted, result.frames[i]->pose(),
                                              world, reprojection_std_, 1.)) {
                supported.emplace_back(i, &found->second);
            }
        }
        if (supported.size() < 2) {
            continue;
        }
        auto &reference = result.frames[supported.front().first];
        auto keypoint = supported.front().second->undistorted;
        const double depth = camera_->world2cam(world, reference->pose()).z();
        auto landmark = VisualMapPoint::createMapPoint(reference, world, keypoint, depth, MAPPOINT_TRIANGULATED);
        for (const auto &[index, obs] : supported) {
            auto &frame = result.frames[index];
            const auto feature = VisualFeature::createFeature(frame, obs->velocity, obs->undistorted, obs->pixel,
                                                               VisualFeature::FEATURE_TRIANGULATED);
            feature->addMapPoint(landmark);
            landmark->addObservation(feature);
            landmark->increaseUsedTimes();
            frame->addFeature(landmark->id(), feature);
        }
        result.frames.back()->addNewUnupdatedMappoint(landmark);
        ++result.landmarks;
        if (supported.back().first + 1 == result.frames.size()) {
            ++latest_points;
            const auto pixel = supported.back().second->pixel;
            const int col = std::clamp(static_cast<int>(4. * pixel.x / camera_->width()), 0, 3);
            const int row = std::clamp(static_cast<int>(3. * pixel.y / camera_->height()), 0, 2);
            coverage[row * 4 + col] = true;
        }
    }
    const auto cells = std::count(coverage.begin(), coverage.end(), true);
    LOGI << "INIT_VISUAL_QUALITY points=" << result.landmarks << " newest=" << latest_points << " cells=" << cells;
    if (latest_points >= config_.min_landmarks &&
        (!(config_.mode != Mode::Linear && config_.use_observability) || cells >= 4)) {
        return true;
    }
    LOGI << "VINS initialization rejected map: " << latest_points << " landmarks in the latest frame";
    for (const auto &frame : result.frames) {
        frame->clearFeatures();
    }
    return false;
}

} // namespace vins_init
