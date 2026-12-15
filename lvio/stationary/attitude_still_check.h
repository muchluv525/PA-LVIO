#pragma once

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <cstdint>
#include <vector>

namespace stationary {

// Confirm image stillness across half a second, independent of tracking and its IMU prediction.
class AttitudeStillCheck {
public:
    void observe(double time, std::uint64_t episode, const cv::Mat &image) {
        if (episode == 0 || image.empty()) {
            episode_ = 0;
            trusted_from_ = trusted_until_ = 0.;
            reference_.release();
            anchor_.release();
            motion_since_anchor_ = false;
            return;
        }
        const bool reset = episode_ != episode || time - reference_time_ > 0.95;
        if (!reset && time - reference_time_ < 0.48) {
            return;
        }
        cv::Mat gray;
        if (image.channels() == 1) {
            gray = image;
        } else {
            cv::cvtColor(image, gray, cv::COLOR_RGB2GRAY);
        }
        cv::Mat small;
        cv::resize(gray, small, {}, 0.5, 0.5, cv::INTER_AREA);
        if (episode_ != episode || (!reference_.empty() && small.size() != reference_.size())) {
            anchor_.release();
            motion_since_anchor_ = false;
            trusted_from_ = trusted_until_ = 0.;
        }
        const auto recent = !reset && small.size() == reference_.size()
                                ? motion(reference_, corners_, small)
                                : Motion::Uncertain;
        if (!anchor_.empty() && small.size() == anchor_.size()) {
            const auto result = motion(anchor_, anchor_corners_, small);
            if (result != Motion::Uncertain) {
                motion_since_anchor_ = result == Motion::Moving;
            }
        } else if (recent == Motion::Still) {
            anchor_ = small;
            cv::goodFeaturesToTrack(anchor_, anchor_corners_, 180, 0.012, 8.);
        }
        if (recent == Motion::Moving) {
            motion_since_anchor_ = true;
        }
        if (recent == Motion::Still && !motion_since_anchor_) {
            trusted_from_ = time;
            // A brief feature dropout is not positive motion evidence.
            trusted_until_ = time + 1.25;
        } else if (recent == Motion::Moving || motion_since_anchor_) {
            trusted_from_ = trusted_until_ = 0.;
        }
        episode_ = episode;
        reference_time_ = time;
        reference_ = std::move(small);
        cv::goodFeaturesToTrack(reference_, corners_, 180, 0.012, 8.);
    }

    bool verified(double time, std::uint64_t episode) const {
        return episode != 0 && episode == episode_ && trusted_until_ > 0. &&
               time >= trusted_from_ - 0.025 && time <= trusted_until_;
    }

private:
    enum class Motion { Uncertain, Still, Moving };

    static bool hasCoverage(const std::vector<cv::Point2f> &points, const cv::Mat &image) {
        const auto bounds = cv::boundingRect(points);
        return bounds.width > image.cols * 0.35 && bounds.height > image.rows * 0.35;
    }

    static Motion motion(const cv::Mat &reference, const std::vector<cv::Point2f> &corners, const cv::Mat &image) {
        if (corners.size() < 24) {
            return Motion::Uncertain;
        }
        std::vector<cv::Point2f> forward, backward, fixed, moved;
        std::vector<unsigned char> forward_status, backward_status;
        std::vector<float> errors;
        cv::calcOpticalFlowPyrLK(reference, image, corners, forward, forward_status, errors);
        cv::calcOpticalFlowPyrLK(image, reference, forward, backward, backward_status, errors);
        std::size_t consistent = 0;
        for (std::size_t i = 0; i < corners.size(); ++i) {
            if (forward_status[i] && backward_status[i] && cv::norm(backward[i] - corners[i]) <= 0.55) {
                ++consistent;
                const auto distance = cv::norm(forward[i] - corners[i]);
                if (distance <= 0.40) {
                    fixed.push_back(corners[i]);
                }
                if (distance >= 1.1) {
                    moved.push_back(corners[i]);
                }
            }
        }
        if (fixed.size() >= 24 && fixed.size() * 10 >= consistent * 7 && hasCoverage(fixed, image)) {
            return Motion::Still;
        }
        if (moved.size() >= 24 && moved.size() * 10 >= consistent * 8 && hasCoverage(moved, image)) {
            return Motion::Moving;
        }
        return Motion::Uncertain;
    }

    cv::Mat reference_;
    std::vector<cv::Point2f> corners_;
    cv::Mat anchor_;
    std::vector<cv::Point2f> anchor_corners_;
    std::uint64_t episode_ = 0;
    double reference_time_ = 0.;
    double trusted_from_ = 0.;
    double trusted_until_ = 0.;
    bool motion_since_anchor_ = false;
};

} // namespace stationary
