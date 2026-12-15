#pragma once

#include "initial/inertial_optimizer.h"

namespace vins_init {

struct JointObservation {
    size_t frame;
    Vector2d ray;
};

struct JointLandmark {
    int id;
    Vector3d point;
    vector<JointObservation> observations;
};

struct JointQuality {
    double visual_rms_before{0};
    double visual_rms_after{0};
    double motion_rms_after{0};
    int iterations{0};
    double elapsed_ms{0};
};

bool optimizeJoint(vector<IntegrationState> &states, vector<JointLandmark> &landmarks, Vector3d &gravity,
                   const Pose &camera_in_body, double pixel_sigma, double focal, int iterations, size_t min_landmarks,
                   const std::shared_ptr<const IntegrationParameters> &parameters,
                   const vector<PreintegrationPtr> &intervals, const InertialOptions &options,
                   JointQuality &quality, std::string &failure);

} // namespace vins_init
