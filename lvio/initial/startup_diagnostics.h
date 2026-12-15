#pragma once
#include "diagnostics/runtime_diagnostics.h"

#include "common/misc.h"
#include <algorithm>
#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <string>

namespace vins_init {

enum class InitializationState { WaitingData, VisualSfm, LinearAlignment, InertialMap, JointBa, Quality, Ready, Failed };

inline const char *stageName(InitializationState state) {
    switch (state) {
    case InitializationState::WaitingData: return "WAITING_DATA";
    case InitializationState::VisualSfm: return "VISUAL_SFM";
    case InitializationState::LinearAlignment: return "LINEAR_ALIGNMENT";
    case InitializationState::InertialMap: return "INERTIAL_MAP_OPTIMIZATION";
    case InitializationState::JointBa: return "JOINT_BA";
    case InitializationState::Quality: return "QUALITY_CHECK";
    case InitializationState::Ready: return "READY";
    case InitializationState::Failed: return "FAILED";
    }
    return "UNKNOWN";
}

struct AttemptTrace {
    runtime_diag::Logger *runtime_diagnostics{nullptr};
    std::ofstream &stream;
    InitializationState &state;
    double start;
    double end;
    size_t frames;
    const std::chrono::steady_clock::time_point clock{std::chrono::steady_clock::now()};
    const std::clock_t cpu{std::clock()};
    size_t features{0}, links{0}, imu_samples{0}, landmarks{0};
    double excitation{0}, condition{0}, baseline{0}, map_rms{0}, joint_px{0};
    int linear_rank{0};
    std::string reason;

    AttemptTrace(std::ofstream &stream, InitializationState &state, double start, double end, size_t frames)
        : stream(stream), state(state), start(start), end(end), frames(frames) {}

    ~AttemptTrace() {
        const bool ready = state == InitializationState::Ready;
        if (runtime_diagnostics) {
            runtime_diagnostics->initializationAttempt({start, end, excitation, condition, baseline, map_rms, joint_px,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - clock).count(),
                1000. * (std::clock() - cpu) / CLOCKS_PER_SEC, frames, features, links, imu_samples, landmarks,
                linear_rank, static_cast<int>(state), ready, reason});
        }
        const auto stage = stageName(state);
        if (stream.is_open()) {
            std::replace(reason.begin(), reason.end(), ',', ';');
            stream << std::setprecision(15) << start << ',' << end << ',' << frames << ',' << features << ',' << links
                   << ',' << imu_samples << ',' << landmarks << ',' << excitation << ',' << linear_rank << ',' << condition
                   << ',' << baseline << ',' << map_rms << ',' << joint_px << ',' << stage << ',' << ready << ','
                   << reason << ',' << std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-clock).count()
                   << ',' << 1000. * (std::clock()-cpu) / CLOCKS_PER_SEC << '\n';
            stream.flush();
        }
        if (!ready) {
            state = InitializationState::Failed;
        }
    }
};

class PostDiagnostics {
public:
    explicit PostDiagnostics(const std::string &output)
        : imu_(output + "/init_post_imu.csv"), backend_(output + "/init_post_backend.csv") {
        imu_ << "stamp,elapsed,ax,ay,az,x,y,z,imu_x,imu_y,imu_z,bgx,bgy,bgz,bax,bay,baz\n";
        backend_ << "stamp,elapsed,landmarks,residuals,dx,dy,dz,dvx,dvy,dvz,dangle_deg,dbg,dba\n";
        imu_ << std::setprecision(16);
        backend_ << std::setprecision(16);
    }

    void arm(double accepted_time, const IntegrationState &propagated_start) {
        start_ = accepted_time;
        pure_ = propagated_start;
    }

    bool active(double time) const {
        return start_ > 0. && time >= start_ && time <= start_ + 20.;
    }

    void imu(const std::shared_ptr<const IntegrationParameters> &parameters, const IMU &prev, const IMU &sample,
             const IntegrationState &fused) {
        if (!active(sample.time) || !imu_) {
            return;
        }
        MISC::insMechanization(parameters, prev, sample, pure_);
        const Vector3d net = fused.q * (sample.dvel / sample.dt - fused.ba) + parameters->gravity;
        imu_ << sample.time << ',' << sample.time - start_;
        for (const auto &v : {net, fused.p, pure_.p, fused.bg, fused.ba}) {
            imu_ << ',' << v.x() << ',' << v.y() << ',' << v.z();
        }
        imu_ << '\n';
        if (++count_ % 100 == 0) {
            imu_.flush();
        }
    }

    void backend(const IntegrationState &before, const IntegrationState &after, size_t points, size_t residuals) {
        if (!active(after.time) || !backend_) {
            return;
        }
        const Vector3d dp = after.p - before.p, dv = after.v - before.v;
        backend_ << after.time << ',' << after.time - start_ << ',' << points << ',' << residuals
                 << ',' << dp.x() << ',' << dp.y() << ',' << dp.z() << ',' << dv.x() << ',' << dv.y() << ',' << dv.z()
                 << ',' << before.q.angularDistance(after.q) * R2D << ',' << (after.bg-before.bg).norm()
                 << ',' << (after.ba-before.ba).norm() << '\n';
        backend_.flush();
    }

private:
    std::ofstream imu_, backend_;
    double start_{0.};
    size_t count_{0};
    IntegrationState pure_{};
};

} // namespace vins_init
