#include "stationary/diagnostics.h"
#include "stationary/information.h"

#include <ceres/crs_matrix.h>
#include <algorithm>
#include <iomanip>
#include <unordered_set>

namespace stationary {
namespace {

template <class Derived>
void writeVector(std::ostream &out, const Eigen::MatrixBase<Derived> &v) {
    for (Eigen::Index i = 0; i < v.size(); ++i) {
        out << ',' << v.derived().coeff(i);
    }
}

void writeState(std::ostream &out, const IntegrationState &state) {
    writeVector(out, state.p);
    writeVector(out, state.q.coeffs());
    writeVector(out, state.v);
    writeVector(out, state.bg);
    writeVector(out, state.ba);
}

void initialize(std::ofstream &out, const char *header) {
    out << header << '\n' << std::setprecision(16);
}

} // namespace

Diagnostics::Diagnostics(const std::string &output_path, bool write_logs) {
    if (!write_logs) {
        return;
    }
    imu_.open(output_path + "/stationary_imu.csv");
    anchors_.open(output_path + "/stationary_anchors.csv");
    states_.open(output_path + "/optimizer_window_states.csv");
    initialize(imu_, "time,episode,window_ready,quiet,anchor_time,dx,dy,dz,distance,angle_deg,"
                     "px,py,pz,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz,net_ax,net_ay,net_az,"
                     "mean_gx,mean_gy,mean_gz,mean_ax,mean_ay,mean_az,std_gx,std_gy,std_gz,std_ax,std_ay,std_az");
    initialize(anchors_, "time,episode,event,anchor_time,px,py,pz,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz");
    initialize(states_, "solve_time,phase,state_time,episode,anchor_time,dx,dy,dz,distance,angle_deg,"
                        "px,py,pz,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz");
}

void Diagnostics::recordAnchor(double time, std::uint64_t id, const char *event) {
    if (!anchors_.is_open()) {
        return;
    }
    anchors_ << time << ',' << id << ',' << event << ',' << anchor_.time;
    writeState(anchors_, anchor_);
    anchors_ << '\n';
    anchors_.flush();
}

void Diagnostics::observe(const IMU &sample, const IntegrationState &state, const Vector3d &gravity) {
    if (sample.dt <= 0.0) {
        return;
    }
    const Vector3d gyro = sample.dtheta / sample.dt;
    const Vector3d accel = sample.dvel / sample.dt;
    if (!monitor_.observe(sample.time, gyro, accel, state.bg, state.ba, gravity.norm(), state.v.norm())) {
        return;
    }
    const auto id = monitor_.episode();
    if (active_id_ != id) {
        if (active_id_) {
            recordAnchor(sample.time, active_id_, "exit");
        }
        if (id) {
            anchor_ = state;
            recordAnchor(sample.time, id, "enter");
        }
        active_id_ = id;
    }
    if (!imu_.is_open()) {
        return;
    }
    Vector3d delta = Vector3d::Zero();
    if (id) {
        delta = state.p - anchor_.p;
    }
    const auto &stats = monitor_.statistics();
    imu_ << sample.time << ',' << id << ',' << stats.window_ready << ',' << stats.quiet << ','
         << (id ? anchor_.time : 0.0);
    writeVector(imu_, delta);
    imu_ << ',' << delta.norm() << ',' << (id ? anchor_.q.angularDistance(state.q) * R2D : 0.0);
    writeState(imu_, state);
    writeVector(imu_, state.q * (accel - state.ba) + gravity);
    writeVector(imu_, stats.gyro_mean);
    writeVector(imu_, stats.accel_mean);
    writeVector(imu_, stats.gyro_std);
    writeVector(imu_, stats.accel_std);
    imu_ << '\n';
}

void Diagnostics::states(double solve_time, const char *phase, const std::deque<IntegrationStateData> &window) {
    if (!states_.is_open()) {
        return;
    }
    for (const auto &entry : window) {
        const auto state = Preintegration::stateFromData(entry);
        const bool anchored = active_id_ && state.time >= anchor_.time;
        Vector3d delta = Vector3d::Zero();
        if (anchored) {
            delta = state.p - anchor_.p;
        }
        states_ << solve_time << ',' << phase << ',' << state.time << ',' << (anchored ? active_id_ : 0) << ','
                << (anchored ? anchor_.time : 0.0);
        writeVector(states_, delta);
        states_ << ',' << delta.norm() << ',' << (anchored ? anchor_.q.angularDistance(state.q) * R2D : 0.0);
        writeState(states_, state);
        states_ << '\n';
    }
    states_.flush();
}

LidarInformation::LidarInformation(const std::string &output_path)
    : stream_(output_path + "/lidar_translation_information.csv") {
    initialize(stream_, "time,source,factors,axis_x,axis_y,axis_z,axis_information,axis_ratio,"
                        "lambda_min,lambda_mid,lambda_max,weak_x,weak_y,weak_z,"
                        "hxx,hxy,hxz,hyy,hyz,hzz,axis_information_fixed_rotation");
}

void LidarInformation::record(double time, const char *source, ceres::Problem &problem, double *pose,
                              const std::vector<ceres::ResidualBlockId> &lidar_factors, const Vector3d &axis_world) {
    std::vector<ceres::ResidualBlockId> remaining;
    problem.GetResidualBlocks(&remaining);
    const std::unordered_set<ceres::ResidualBlockId> active(remaining.begin(), remaining.end());
    ceres::Problem::EvaluateOptions options;
    options.parameter_blocks = {pose};
    for (const auto &factor : lidar_factors) {
        if (!active.count(factor)) {
            continue;
        }
        std::vector<double *> parameters;
        problem.GetParameterBlocksForResidualBlock(factor, &parameters);
        if (std::find(parameters.begin(), parameters.end(), pose) != parameters.end()) {
            options.residual_blocks.push_back(factor);
        }
    }
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    if (!options.residual_blocks.empty()) {
        ceres::CRSMatrix J;
        if (!problem.Evaluate(options, nullptr, nullptr, nullptr, &J) || J.num_cols != 6) {
            return;
        }
        for (int i = 0; i < J.num_rows; ++i) {
            Eigen::Matrix<double, 6, 1> row = Eigen::Matrix<double, 6, 1>::Zero();
            for (int k = J.rows[i]; k < J.rows[i + 1]; ++k) {
                row[J.cols[k]] = J.values[k];
            }
            H.noalias() += row * row.transpose();
        }
    }
    const Matrix3d reduced = translationInformation(H);
    const Eigen::SelfAdjointEigenSolver<Matrix3d> eigen(reduced);
    const Vector3d values = eigen.eigenvalues().cwiseMax(0.0);
    const Vector3d axis = axis_world.normalized();
    const double information = std::max(0.0, axis.dot(reduced * axis));
    const std::lock_guard<std::mutex> lock(mutex_);
    stream_ << time << ',' << source << ',' << options.residual_blocks.size();
    writeVector(stream_, axis);
    stream_ << ',' << information << ',' << (values.z() > 0.0 ? information / values.z() : 0.0);
    writeVector(stream_, values);
    writeVector(stream_, eigen.eigenvectors().col(0));
    stream_ << ',' << reduced(0, 0) << ',' << reduced(0, 1) << ',' << reduced(0, 2) << ','
            << reduced(1, 1) << ',' << reduced(1, 2) << ',' << reduced(2, 2) << ','
            << axis.dot(H.topLeftCorner<3, 3>() * axis) << '\n';
    stream_.flush();
}

} // namespace stationary
