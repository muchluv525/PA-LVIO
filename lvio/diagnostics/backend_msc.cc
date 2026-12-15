#include "diagnostics/backend_msc.h"
#include "diagnostics/backend_snapshot.h"

#include <Eigen/QR>
#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace backend_diag {
namespace {

using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

class ShadowMsc final : public ceres::CostFunction {
public:
    ShadowMsc(const YAML::Node &node, const MscEdit &edit)
        : frames_(node["frames"].as<int>()), inverse_depth_(1. / node["depth"].as<double>()) {
        const auto children = node["children"];
        if (frames_ < 2 || children.size() != static_cast<std::size_t>(frames_))
            throw std::runtime_error("invalid MSC snapshot");
        std::vector<int> sizes;
        for (int i = 0; i < frames_; ++i) {
            sizes.push_back(7);
            sizes.push_back(1);
        }
        sizes.push_back(7);
        *mutable_parameter_block_sizes() = sizes;
        offsets_.push_back(0);
        for (int size : sizes) offsets_.push_back(offsets_.back() + size);
        for (int i = 0; i < frames_ - 1; ++i) {
            if (std::find(edit.omitted_observations.begin(), edit.omitted_observations.end(),
                          static_cast<std::size_t>(i)) == edit.omitted_observations.end()) {
                observations_.push_back({2 * (i + 1), Codec::decode(children[i])});
            }
        }
        if (edit.include_depth) {
            auto prior = YAML::Clone(children[children.size() - 1]);
            prior["sigma"] = prior["sigma"].as<double>() * edit.depth_sigma_scale;
            depth_ = Codec::decode(prior);
        }
        if (observations_.empty()) throw std::runtime_error("shadow MSC requires an image observation");
        set_num_residuals(2 * observations_.size() + (depth_ ? 1 : 0) - 1);
    }

    MscTrace trace(const double *const *parameters, bool retained) const {
        const int rows = num_residuals() + 1;
        MscTrace data;
        data.before.resize(rows);
        data.inverse_depth_jacobian.resize(rows);
        if (retained) data.retained_jacobian.setZero(rows, offsets_.back());
        int row = 0;
        for (const auto &[index, cost] : observations_) {
            const double *p[]{parameters[0], parameters[index], parameters[2 * frames_], &inverse_depth_,
                              parameters[1], parameters[index + 1]};
            Eigen::Matrix<double, 2, 7, Eigen::RowMajor> j_ref, j_obs, j_ext;
            Eigen::Vector2d j_td_ref, j_td_obs;
            double *j[]{retained ? j_ref.data() : nullptr, retained ? j_obs.data() : nullptr,
                        retained ? j_ext.data() : nullptr, data.inverse_depth_jacobian.data() + row,
                        retained ? j_td_ref.data() : nullptr, retained ? j_td_obs.data() : nullptr};
            if (!cost->Evaluate(p, data.before.data() + row, j)) return data;
            if (retained) {
                data.retained_jacobian.block<2, 7>(row, 0) = j_ref;
                data.retained_jacobian.block<2, 7>(row, offsets_[index]) = j_obs;
                data.retained_jacobian.block<2, 7>(row, offsets_[2 * frames_]) = j_ext;
                data.retained_jacobian.block<2, 1>(row, offsets_[1]) = j_td_ref;
                data.retained_jacobian.block<2, 1>(row, offsets_[index + 1]) = j_td_obs;
            }
            row += 2;
        }
        if (depth_) {
            const double *p[]{&inverse_depth_};
            double *j[]{data.inverse_depth_jacobian.data() + row};
            if (!depth_->Evaluate(p, data.before.data() + row, j)) return data;
        }
        if (!data.before.allFinite() || !data.inverse_depth_jacobian.allFinite() ||
            data.inverse_depth_jacobian.norm() <= 1e-12) return data;
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(data.inverse_depth_jacobian);
        const Eigen::MatrixXd q = qr.householderQ();
        data.nullspace = q.rightCols(rows - 1);
        data.projected = data.nullspace.transpose() * data.before;
        data.valid = data.projected.allFinite() && (!retained || data.retained_jacobian.allFinite());
        return data;
    }

    bool Evaluate(const double *const *p, double *residuals, double **jacobians) const override {
        const auto data = trace(p, jacobians != nullptr);
        if (!data.valid) return false;
        Eigen::Map<Eigen::VectorXd>(residuals, num_residuals()) = data.projected;
        if (jacobians) {
            const Eigen::MatrixXd jacobian = data.nullspace.transpose() * data.retained_jacobian;
            for (std::size_t i = 0; i < parameter_block_sizes().size(); ++i)
                if (jacobians[i])
                    Eigen::Map<RowMatrix>(jacobians[i], num_residuals(), parameter_block_sizes()[i]) =
                        jacobian.middleCols(offsets_[i], parameter_block_sizes()[i]);
        }
        return true;
    }

private:
    int frames_;
    double inverse_depth_;
    std::vector<int> offsets_;
    std::vector<std::pair<int, std::unique_ptr<ceres::CostFunction>>> observations_;
    std::unique_ptr<ceres::CostFunction> depth_;
};

} // namespace

std::unique_ptr<ceres::CostFunction> makeMscShadow(const YAML::Node &cost, const MscEdit &edit) {
    return std::make_unique<ShadowMsc>(cost, edit);
}

MscTrace traceMsc(const YAML::Node &cost, const std::vector<double *> &parameters, const MscEdit &edit) {
    const std::vector<const double *> p(parameters.begin(), parameters.end());
    return ShadowMsc(cost, edit).trace(p.data(), true);
}

} // namespace backend_diag
