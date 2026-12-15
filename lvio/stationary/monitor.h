#pragma once

#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <deque>

namespace stationary {

struct MotionStatistics {
    Eigen::Vector3d gyro_mean = Eigen::Vector3d::Zero();
    Eigen::Vector3d accel_mean = Eigen::Vector3d::Zero();
    Eigen::Vector3d gyro_std = Eigen::Vector3d::Zero();
    Eigen::Vector3d accel_std = Eigen::Vector3d::Zero();
    bool window_ready = false;
    bool quiet = false;
};

// All times are sensor times. A low-variance IMU is supplemented by gravity,
// gyro bias and estimated-speed checks before activating a position constraint.
class Monitor {
public:
    bool observe(double time, const Eigen::Vector3d &gyro, const Eigen::Vector3d &accel,
                 const Eigen::Vector3d &gyro_bias, const Eigen::Vector3d &accel_bias,
                 double gravity, double speed) {
        if (!std::isfinite(time) || !gyro.allFinite() || !accel.allFinite() ||
            !gyro_bias.allFinite() || !accel_bias.allFinite() ||
            !std::isfinite(gravity) || !std::isfinite(speed)) {
            clear();
            return false;
        }
        if (!samples_.empty() && time <= samples_.back().time) {
            return false;
        }
        if (!samples_.empty() && time - samples_.back().time > 0.05) {
            clear();
        }
        samples_.push_back({time, gyro, accel});
        while (samples_.size() > 1 && samples_[1].time <= time - window_seconds) {
            samples_.pop_front();
        }

        const bool moving = (gyro - gyro_bias).norm() > 0.12 ||
                            std::abs((accel - accel_bias).norm() - gravity) > 0.65 || speed > max_speed;
        if (moving) {
            endEpisode();
        }
        if (time - last_evaluation_ < 0.05 && !moving) {
            return false;
        }
        last_evaluation_ = time;
        stats_ = {};
        if (time - samples_.front().time < window_seconds - 1e-6) {
            return true;
        }
        for (const auto &sample : samples_) {
            stats_.gyro_mean += sample.gyro;
            stats_.accel_mean += sample.accel;
        }
        const auto count = static_cast<double>(samples_.size());
        stats_.gyro_mean /= count;
        stats_.accel_mean /= count;
        for (const auto &sample : samples_) {
            stats_.gyro_std += (sample.gyro - stats_.gyro_mean).cwiseAbs2();
            stats_.accel_std += (sample.accel - stats_.accel_mean).cwiseAbs2();
        }
        stats_.gyro_std = (stats_.gyro_std / count).cwiseSqrt();
        stats_.accel_std = (stats_.accel_std / count).cwiseSqrt();
        stats_.window_ready = true;
        stats_.quiet = !moving && stats_.gyro_std.maxCoeff() < 0.01 &&
                       stats_.accel_std.maxCoeff() < 0.10 &&
                       (stats_.gyro_mean - gyro_bias).norm() < 0.045 &&
                       std::abs((stats_.accel_mean - accel_bias).norm() - gravity) < 0.35;
        if (!stats_.quiet) {
            endEpisode();
        } else if (quiet_since_ == 0.0) {
            quiet_since_ = time;
        } else if (episode_ == 0 && time - quiet_since_ >= 0.12) {
            episode_ = ++episode_counter_;
            confirmed_since_ = time;
        }
        return true;
    }

    std::uint64_t episode() const { return episode_; }
    double diagnosticLastEvaluation() const { return last_evaluation_; }
    double confirmedSince() const { return confirmed_since_; }
    const MotionStatistics &statistics() const { return stats_; }

private:
    struct Sample {
        double time;
        Eigen::Vector3d gyro;
        Eigen::Vector3d accel;
    };

    void endEpisode() {
        episode_ = 0;
        quiet_since_ = 0.0;
        confirmed_since_ = 0.0;
    }

    void clear() {
        samples_.clear();
        stats_ = {};
        endEpisode();
    }

    static constexpr double window_seconds = 0.5;
    static constexpr double max_speed = 0.35;
    std::deque<Sample> samples_;
    MotionStatistics stats_;
    double last_evaluation_{0.0};
    double quiet_since_{0.0};
    double confirmed_since_{0.0};
    std::uint64_t episode_{0};
    std::uint64_t episode_counter_{0};
};

} // namespace stationary
