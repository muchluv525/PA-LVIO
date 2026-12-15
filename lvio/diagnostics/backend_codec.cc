#include "diagnostics/backend_snapshot.h"

#include "factors/depth_factor.h"
#include "factors/lidar_depth_msc_factor.h"
#include "factors/lidar_factor.h"
#include "factors/lidar_pose_factor.h"
#include "factors/reprojection_factor.h"
#include "factors/time_delay_factor.h"
#include "preintegration/imu_error_factor.h"
#include "preintegration/imu_mix_prior_factor.h"
#include "preintegration/imu_pose_prior_factor.h"
#include "preintegration/imu_zero_velocity_factor.h"
#include "preintegration/preintegration_factor.h"
#include "stationary/condensed_edges.h"
#include "stationary/position_hold_factor.h"
#include "stationary/relative_position_factor.h"
#include "stationary/stationary_attitude_factors.h"

#include <stdexcept>

namespace backend_diag {
namespace {
using Depth = ceres::AutoDiffCostFunction<DepthFactor, 1, 1>;
using Gyro = ceres::AutoDiffCostFunction<stationary::GyroBiasAtRest, 3, PreintegrationNormal::NUM_MIX>;

template <typename Derived>
std::vector<double> flat(const Eigen::MatrixBase<Derived> &v) {
    std::vector<double> values;
    values.reserve(v.size());
    for (Eigen::Index row = 0; row < v.rows(); ++row)
        for (Eigen::Index col = 0; col < v.cols(); ++col) values.push_back(v(row, col));
    return values;
}

template <typename T> void fill(const YAML::Node &n, T &v) {
    const auto a = n.as<std::vector<double>>();
    if (a.size() != static_cast<std::size_t>(v.size())) throw std::runtime_error("wrong measurement size");
    std::size_t index = 0;
    for (Eigen::Index row = 0; row < v.rows(); ++row)
        for (Eigen::Index col = 0; col < v.cols(); ++col) v(row, col) = a[index++];
}

template <int Size> Eigen::Matrix<double, Size, 1> vec(const YAML::Node &n) {
    Eigen::Matrix<double, Size, 1> v;
    fill(n, v);
    return v;
}

Quaterniond quat(const YAML::Node &n) { return Quaterniond(vec<4>(n)); }

template <typename T> std::vector<std::vector<double>> vectors(const T &source) {
    std::vector<std::vector<double>> out;
    for (const auto &v : source) out.push_back(flat(v));
    return out;
}

std::vector<Vector3d> vectors(const YAML::Node &n) {
    std::vector<Vector3d> out;
    for (const auto &item : n) out.push_back(vec<3>(item));
    return out;
}
} // namespace

std::string subtype(const ceres::CostFunction &c) {
    if (dynamic_cast<const stationary::StationaryBridgeFactor *>(&c)) return "stationary_bridge";
    if (dynamic_cast<const MarginalizationFactor *>(&c)) return "historical_prior";
    if (dynamic_cast<const PreintegrationFactor *>(&c)) return "imu_preintegration";
    if (dynamic_cast<const ImuErrorFactor *>(&c)) return "imu_bias_limit";
    if (dynamic_cast<const ImuMixPriorFactor *>(&c)) return "imu_mix_prior";
    if (dynamic_cast<const ImuPosePriorFactor *>(&c)) return "pose_prior";
    if (dynamic_cast<const ImuZeroVelocityFactor *>(&c)) return "zupt";
    if (dynamic_cast<const stationary::PositionHoldFactor *>(&c)) return "stationary_position_hold";
    if (dynamic_cast<const stationary::AttitudeHold *>(&c)) return "stationary_attitude_hold";
    if (dynamic_cast<const stationary::RelativePositionFactor *>(&c)) return "stationary_relative_position";
    if (dynamic_cast<const Gyro *>(&c)) return "stationary_gyro_bias";
    if (dynamic_cast<const PoseOnlyTwoViewReprojectionFactor *>(&c)) return "visual_two_view";
    if (dynamic_cast<const PoseOnlyReprojectionFactor *>(&c)) return "visual_multi_view";
    if (dynamic_cast<const ReprojectionFactor *>(&c)) return "visual_reprojection";
    if (dynamic_cast<const Depth *>(&c)) return "lidar_depth";
    if (dynamic_cast<const PoseOnlyDepthFactor *>(&c)) return "lidar_depth_pose";
    if (dynamic_cast<const LiDARDepthMscFactor *>(&c)) return "hybrid_msc";
    if (dynamic_cast<const LidarFactor *>(&c)) return "lidar_plane_pair";
    if (dynamic_cast<const LidarBAFactor *>(&c)) return "lidar_plane_ba";
    if (dynamic_cast<const LiDARPoseFactor *>(&c)) return "lidar_f2m_pose";
    if (dynamic_cast<const LidarFrameToMapFactor *>(&c)) return "lidar_f2m_plane";
    if (dynamic_cast<const TimeDelayFactor *>(&c)) return "time_delay_prior";
    return "unknown";
}

bool stationary(const std::string &type) { return type == "zupt" || type.rfind("stationary_", 0) == 0; }

std::string kernel(const ceres::LossFunction *loss) {
    if (!loss) return "none";
    if (!dynamic_cast<const ceres::HuberLoss *>(loss)) return "unknown";
    double rho[3];
    loss->Evaluate(4., rho);
    return rho[0] == 3. && rho[1] == .5 ? "Huber(1)" : "unknown";
}

YAML::Node Codec::prior(const MarginalizationInfo &p) {
    YAML::Node n;
    n["jacobian"] = flat(p.linearized_jacobians_);
    n["residual"] = flat(p.linearized_residuals_);
    n["eliminated"] = p.marginalized_size_;
    n["retained"] = p.remained_size_;
    n["sizes"] = p.remained_block_size_;
    n["offsets"] = p.remained_block_index_;
    for (std::size_t i = 0; i < p.remained_block_data_.size(); ++i) {
        const auto *reference = p.remained_block_data_[i];
        n["reference"].push_back(std::vector<double>(reference, reference + p.remained_block_size_[i]));
    }
    return n;
}

std::shared_ptr<MarginalizationInfo> Codec::decodePrior(const YAML::Node &n) {
    auto p = std::make_shared<MarginalizationInfo>();
    p->marginalized_size_ = n["eliminated"].as<int>();
    p->remained_size_ = n["retained"].as<int>();
    p->remained_block_size_ = n["sizes"].as<std::vector<int>>();
    p->remained_block_index_ = n["offsets"].as<std::vector<int>>();
    p->linearized_jacobians_.resize(p->remained_size_, p->remained_size_);
    p->linearized_residuals_.resize(p->remained_size_);
    fill(n["jacobian"], p->linearized_jacobians_);
    fill(n["residual"], p->linearized_residuals_);
    for (std::size_t i = 0; i < p->remained_block_size_.size(); ++i) {
        const auto data = n["reference"][i].as<std::vector<double>>();
        if (data.size() != static_cast<std::size_t>(p->remained_block_size_[i]))
            throw std::runtime_error("wrong prior reference size");
        auto reference = std::make_unique<double[]>(data.size());
        std::copy(data.begin(), data.end(), reference.get());
        p->parameter_block_data_.emplace(static_cast<long>(i), reference.get());
        p->remained_block_data_.push_back(reference.release());
    }
    return p;
}

std::shared_ptr<MarginalizationInfo> Codec::priorInfo(const ceres::CostFunction &cost) {
    if (const auto *prior = dynamic_cast<const MarginalizationFactor *>(&cost)) return prior->marg_info_;
    return {};
}

YAML::Node Codec::priorInputs(const MarginalizationInfo &info) {
    YAML::Node out(YAML::NodeType::Sequence);
    for (const auto &factor : info.factors_) {
        YAML::Node n;
        n["type"] = subtype(*factor->cost_function_);
        n["marginalized"] = factor->marg_para_index_;
        for (std::size_t i = 0; i < factor->parameter_blocks_.size(); ++i) {
            const auto *p = factor->parameter_blocks_[i];
            const auto address = reinterpret_cast<long>(p);
            const auto id = info.parameters_ids_.find(address);
            YAML::Node block;
            block["address"] = address;
            block["id"] = id == info.parameters_ids_.end() ? -1 : id->second;
            block["size"] = factor->cost_function_->parameter_block_sizes()[i];
            n["blocks"].push_back(block);
        }
        out.push_back(n);
    }
    return out;
}

YAML::Node Codec::encode(const ceres::CostFunction &cost) {
    YAML::Node n;
    const auto type = subtype(cost);
    n["type"] = type;
    if (auto p = priorInfo(cost)) {
        n["prior"] = prior(*p);
    } else if (const auto *f = dynamic_cast<const PreintegrationFactor *>(&cost)) {
        const auto *p = dynamic_cast<const PreintegrationNormal *>(f->preintegration_.get());
        if (!p) throw std::runtime_error("unknown IMU integration model");
        const auto &s = p->delta_state_;
        const auto &m = *p->parameters_;
        n["imu_params"] = std::vector<double>{m.acc_vrw, m.gyr_arw, m.gyr_bias_std, m.acc_bias_std, m.corr_time};
        n["gravity"] = flat(m.gravity);
        n["times"] = std::vector<double>{p->start_time_, p->end_time_, p->delta_time_, s.time};
        n["position"] = flat(s.p);
        n["rotation"] = flat(s.q.coeffs());
        n["velocity"] = flat(s.v);
        n["bg"] = flat(s.bg);
        n["ba"] = flat(s.ba);
        n["jacobian"] = flat(p->jacobian_);
        n["covariance"] = flat(p->covariance_);
    } else if (const auto *f = dynamic_cast<const ImuPosePriorFactor *>(&cost)) {
        n["pose"] = std::vector<double>(f->pose_, f->pose_ + 7);
        n["sqrt_info"] = flat(f->sqrt_info_);
    } else if (const auto *f = dynamic_cast<const ImuMixPriorFactor *>(&cost)) {
        n["mix"] = std::vector<double>(f->mix_, f->mix_ + 9);
        n["sigma"] = std::vector<double>(f->mix_std_, f->mix_std_ + 9);
    } else if (const auto *f = dynamic_cast<const ImuZeroVelocityFactor *>(&cost)) {
        n["sigma"] = f->vel_std_;
    } else if (const auto *f = dynamic_cast<const stationary::PositionHoldFactor *>(&cost)) {
        n["reference"] = flat(f->reference_);
        n["weight"] = f->inverse_sigma_;
    } else if (const auto *f = dynamic_cast<const stationary::AttitudeHold *>(&cost)) {
        n["reference"] = flat(f->reference_.coeffs());
        n["weight"] = f->inverse_std_;
    } else if (const auto *f = dynamic_cast<const stationary::RelativePositionFactor *>(&cost)) {
        n["sigma"] = f->sigma_;
    } else if (const auto *f = dynamic_cast<const Gyro *>(&cost)) {
        n["reference"] = flat(f->functor().mean);
        n["weight"] = f->functor().inverse_std;
    } else if (const auto *f = dynamic_cast<const LidarFactor *>(&cost)) {
        n["point"] = flat(f->point_lidar_);
        n["normal"] = flat(f->normal_vector_);
        n["center"] = flat(f->center_);
        n["velocities"] = vectors(std::array{f->vel0_, f->vel1_});
        n["omegas"] = vectors(std::array{f->omega0_, f->omega1_});
        n["td"] = std::vector<double>{f->td0_, f->td1_};
        n["weight"] = f->sqrt_info_;
    } else if (const auto *f = dynamic_cast<const LidarBAFactor *>(&cost)) {
        n["points"] = vectors(f->points_lidar_);
        n["velocities"] = vectors(f->vels_);
        n["omegas"] = vectors(f->omegas_);
        n["td"] = f->tds_;
        n["weight"] = f->sqrt_info_;
    } else if (const auto *f = dynamic_cast<const LiDARPoseFactor *>(&cost)) {
        n["position"] = flat(f->t_w_l_);
        n["rotation"] = flat(f->q_w_l_.coeffs());
        n["sqrt_info"] = flat(f->sqrt_info_);
    } else if (const auto *f = dynamic_cast<const LiDARDepthMscFactor *>(&cost)) {
        n["frames"] = f->num_frames_;
        n["depth"] = f->mappoint_depth_;
        for (const auto &child : f->costs_) n["children"].push_back(encode(*child));
    } else if (const auto *f = dynamic_cast<const Depth *>(&cost)) {
        n["depth"] = f->functor().depth_;
        n["sigma"] = f->functor().std_;
    } else if (const auto *f = dynamic_cast<const PoseOnlyDepthFactor *>(&cost)) {
        n["points"] = vectors(std::array{f->pts0_, f->pts2_});
        n["velocities"] = vectors(std::array{f->vel0_, f->vel2_});
        n["td"] = std::vector<double>{f->td0_, f->td2_};
        n["depth"] = f->depth_;
        n["weight"] = f->sqrt_info_depth_;
    } else if (const auto *f = dynamic_cast<const TimeDelayFactor *>(&cost)) {
        n["weight"] = f->sqrt_info_;
    } else if (const auto *f = dynamic_cast<const PoseOnlyReprojectionFactor *>(&cost)) {
        n["points"] = vectors(std::array{f->pts0_, f->pts1_, f->pts2_});
        n["velocities"] = vectors(std::array{f->vel0_, f->vel1_, f->vel2_});
        n["td"] = std::vector<double>{f->td0_, f->td1_, f->td2_};
        n["sqrt_info"] = flat(f->sqrt_info_);
    } else if (const auto *f = dynamic_cast<const PoseOnlyTwoViewReprojectionFactor *>(&cost)) {
        n["points"] = vectors(std::array{f->pts0_, f->pts1_});
        n["velocities"] = vectors(std::array{f->vel0_, f->vel1_});
        n["td"] = std::vector<double>{f->td0_, f->td1_};
        n["sqrt_info"] = flat(f->sqrt_info_);
    } else if (const auto *f = dynamic_cast<const ReprojectionFactor *>(&cost)) {
        n["points"] = vectors(std::array{f->pts0_, f->pts1_});
        n["velocities"] = vectors(std::array{f->vel0_, f->vel1_});
        n["td"] = std::vector<double>{f->td0_, f->td1_};
        n["sqrt_info"] = flat(f->sqrt_info_);
    } else if (type != "imu_bias_limit") {
        throw std::runtime_error("unsupported snapshot factor: " + std::string(typeid(cost).name()));
    }
    return n;
}

std::unique_ptr<ceres::CostFunction> Codec::decode(const YAML::Node &n) {
    const auto type = n["type"].as<std::string>();
    if (type == "historical_prior") return std::make_unique<MarginalizationFactor>(decodePrior(n["prior"]));
    if (type == "stationary_bridge")
        return std::make_unique<stationary::StationaryBridgeFactor>(decodePrior(n["prior"]));
    if (type == "imu_preintegration") {
        const auto imu = n["imu_params"].as<std::vector<double>>();
        auto params = std::make_shared<IntegrationParameters>(IntegrationParameters{
            imu.at(0), imu.at(1), imu.at(2), imu.at(3), imu.at(4), vec<3>(n["gravity"])});
        const auto times = n["times"].as<std::vector<double>>();
        const IntegrationState s{times.at(3), vec<3>(n["position"]), quat(n["rotation"]), vec<3>(n["velocity"]),
                                 vec<3>(n["bg"]), vec<3>(n["ba"])};
        const IMU first{times.at(0), 0., Vector3d::Zero(), Vector3d::Zero()};
        auto p = std::make_shared<PreintegrationNormal>(params, first, s);
        p->delta_state_ = s;
        p->start_time_ = times.at(0);
        p->end_time_ = times.at(1);
        p->delta_time_ = times.at(2);
        fill(n["jacobian"], p->jacobian_);
        fill(n["covariance"], p->covariance_);
        return std::make_unique<PreintegrationFactor>(p);
    }
    if (type == "pose_prior" || type == "lidar_f2m_pose") {
        auto std = Eigen::Matrix<double, 6, 1>::Ones().eval();
        if (type == "pose_prior") {
            auto pose = vec<7>(n["pose"]);
            auto f = std::make_unique<ImuPosePriorFactor>(pose.data(), std.data());
            fill(n["sqrt_info"], f->sqrt_info_);
            return f;
        }
        Eigen::Matrix<double, 7, 1> pose;
        pose << vec<3>(n["position"]), vec<4>(n["rotation"]);
        auto f = std::make_unique<LiDARPoseFactor>(pose.data(), std.data());
        fill(n["sqrt_info"], f->sqrt_info_);
        return f;
    }
    if (type == "imu_mix_prior")
        return std::make_unique<ImuMixPriorFactor>(vec<9>(n["mix"]).data(), vec<9>(n["sigma"]).data());
    if (type == "imu_bias_limit") return std::make_unique<ImuErrorFactor>();
    if (type == "zupt") return std::make_unique<ImuZeroVelocityFactor>(n["sigma"].as<double>());
    if (type == "stationary_relative_position")
        return std::make_unique<stationary::RelativePositionFactor>(n["sigma"].as<double>());
    if (type == "stationary_position_hold") {
        auto f = std::make_unique<stationary::PositionHoldFactor>(vec<3>(n["reference"]), 1.);
        f->inverse_sigma_ = n["weight"].as<double>();
        return f;
    }
    if (type == "stationary_attitude_hold") {
        auto f = std::make_unique<stationary::AttitudeHold>(quat(n["reference"]), 1.);
        f->reference_ = quat(n["reference"]);
        f->inverse_std_ = n["weight"].as<double>();
        return f;
    }
    if (type == "stationary_gyro_bias") return std::make_unique<Gyro>(new stationary::GyroBiasAtRest{
        vec<3>(n["reference"]), n["weight"].as<double>()});
    if (type == "hybrid_msc") {
        std::vector<std::shared_ptr<ceres::CostFunction>> children;
        for (const auto &child : n["children"]) children.emplace_back(decode(child));
        return std::make_unique<LiDARDepthMscFactor>(children, n["frames"].as<int>(), n["depth"].as<double>());
    }
    if (type == "lidar_depth")
        return std::unique_ptr<ceres::CostFunction>(DepthFactor::create(n["depth"].as<double>(), n["sigma"].as<double>()));
    if (type == "time_delay_prior") {
        auto f = std::make_unique<TimeDelayFactor>(1.);
        f->sqrt_info_ = n["weight"].as<double>();
        return f;
    }
    if (type == "lidar_plane_pair") {
        const auto vel = vectors(n["velocities"]);
        const auto omega = vectors(n["omegas"]);
        const auto td = n["td"].as<std::vector<double>>();
        const auto point_vector = vec<3>(n["point"]);
        PointType point{};
        point.x = static_cast<float>(point_vector.x());
        point.y = static_cast<float>(point_vector.y());
        point.z = static_cast<float>(point_vector.z());
        auto f = std::make_unique<LidarFactor>(point, vec<3>(n["normal"]), vec<3>(n["center"]), 1.,
            vel.at(0), omega.at(0), td.at(0), vel.at(1), omega.at(1), td.at(1));
        f->point_lidar_ = point_vector;
        f->sqrt_info_ = n["weight"].as<double>();
        return f;
    }
    const auto points = vectors(n["points"]);
    const auto velocities = vectors(n["velocities"]);
    const auto td = n["td"].as<std::vector<double>>();
    if (type == "lidar_plane_ba") {
        auto f = std::make_unique<LidarBAFactor>(points, velocities, vectors(n["omegas"]), td, 1.);
        f->sqrt_info_ = n["weight"].as<double>();
        return f;
    }
    if (type == "lidar_depth_pose") {
        auto f = std::make_unique<PoseOnlyDepthFactor>(points.at(0), points.at(1), velocities.at(0),
            velocities.at(1), td.at(0), td.at(1), n["depth"].as<double>(), 1.);
        f->sqrt_info_depth_ = n["weight"].as<double>();
        return f;
    }
    if (type == "visual_multi_view") {
        auto f = std::make_unique<PoseOnlyReprojectionFactor>(points.at(0), points.at(1), points.at(2),
            velocities.at(0), velocities.at(1), velocities.at(2), td.at(0), td.at(1), td.at(2), 1.);
        fill(n["sqrt_info"], f->sqrt_info_);
        return f;
    }
    if (type == "visual_two_view") {
        auto f = std::make_unique<PoseOnlyTwoViewReprojectionFactor>(points.at(0), points.at(1), velocities.at(0),
            velocities.at(1), td.at(0), td.at(1), 1.);
        fill(n["sqrt_info"], f->sqrt_info_);
        return f;
    }
    if (type == "visual_reprojection") {
        auto f = std::make_unique<ReprojectionFactor>(points.at(0), points.at(1), velocities.at(0),
            velocities.at(1), td.at(0), td.at(1), 1.);
        fill(n["sqrt_info"], f->sqrt_info_);
        return f;
    }
    throw std::runtime_error("unsupported snapshot factor: " + type);
}

std::vector<double> Codec::sigma(const ceres::CostFunction &c) {
    if (const auto *f = dynamic_cast<const LiDARPoseFactor *>(&c))
        return flat(f->sqrt_info_.diagonal().cwiseInverse());
    if (const auto *f = dynamic_cast<const LidarFactor *>(&c)) return {1. / f->sqrt_info_};
    if (const auto *f = dynamic_cast<const LidarBAFactor *>(&c)) return {1. / f->sqrt_info_};
    if (const auto *f = dynamic_cast<const LidarFrameToMapFactor *>(&c)) return {1. / f->sqrt_info_};
    if (const auto *f = dynamic_cast<const PoseOnlyTwoViewReprojectionFactor *>(&c))
        return flat(f->sqrt_info_.diagonal().cwiseInverse());
    if (const auto *f = dynamic_cast<const PoseOnlyReprojectionFactor *>(&c))
        return flat(f->sqrt_info_.diagonal().cwiseInverse());
    if (const auto *f = dynamic_cast<const ReprojectionFactor *>(&c))
        return flat(f->sqrt_info_.diagonal().cwiseInverse());
    if (const auto *f = dynamic_cast<const stationary::PositionHoldFactor *>(&c)) return {1. / f->inverse_sigma_};
    if (const auto *f = dynamic_cast<const stationary::AttitudeHold *>(&c)) return {1. / f->inverse_std_};
    if (const auto *f = dynamic_cast<const stationary::RelativePositionFactor *>(&c)) return {f->sigma_};
    if (const auto *f = dynamic_cast<const ImuZeroVelocityFactor *>(&c)) return {f->vel_std_};
    if (const auto *f = dynamic_cast<const Gyro *>(&c)) return {1. / f->functor().inverse_std};
    if (const auto *f = dynamic_cast<const Depth *>(&c)) return {f->functor().std_};
    return {};
}

Eigen::VectorXd Codec::mscComponents(const ceres::CostFunction &cost, const std::vector<double *> &p) {
    const auto *f = dynamic_cast<const LiDARDepthMscFactor *>(&cost);
    if (!f) return {};
    const double inverse = 1. / f->mappoint_depth_;
    Eigen::VectorXd residual(2 * (f->num_frames_ - 1) + 1);
    for (int i = 1; i < f->num_frames_; ++i) {
        const double *params[]{p[0], p[2 * i], p.back(), &inverse, p[1], p[2 * i + 1]};
        f->costs_.at(i - 1)->Evaluate(params, residual.data() + 2 * (i - 1), nullptr);
    }
    const double *params[]{&inverse};
    f->costs_.back()->Evaluate(params, residual.data() + residual.size() - 1, nullptr);
    return residual;
}

Eigen::Vector3d Codec::normal(const ceres::CostFunction &c) {
    if (const auto *f = dynamic_cast<const LidarFrameToMapFactor *>(&c)) return f->normal_vector_;
    return Eigen::Vector3d::Constant(NAN);
}

} // namespace backend_diag
