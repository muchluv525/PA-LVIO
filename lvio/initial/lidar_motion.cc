#include "lidar_motion.h"

#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <pcl/kdtree/kdtree_flann.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <vector>

namespace vins_init {
namespace {

using Cloud = pcl::PointCloud<pcl::PointXYZ>;
using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;

constexpr double kVoxelSize = 0.14;
constexpr std::size_t kReferencePoints = 11000;
constexpr std::size_t kMovingPoints = 2400;
constexpr int kPlaneNeighbors = 8;
constexpr std::size_t kMinimumPlanes = 35;
constexpr int kMaximumIterations = 12;
constexpr double kPlaneRadiusSquared = 0.95 * 0.95;
constexpr double kMatchRadiusSquared = 0.75 * 0.75;
constexpr double kMaximumResidual = 0.45;
constexpr double kHuberDistance = 0.075;
constexpr double kRelativeInformationCutoff = 0.02;
constexpr double kAbsoluteInformationCutoff = 4.0;

struct Plane {
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();
    bool valid = false;
};

struct Equations {
    Matrix6d hessian = Matrix6d::Zero();
    Vector6d gradient = Vector6d::Zero();
    std::size_t count = 0;
    double squared_error = 0.0;
    double squared_lever = 0.0;
};

struct ObservableModes {
    Vector6d step = Vector6d::Zero();
    Matrix6d hessian = Matrix6d::Zero();
    int rank = 0;
};

template <typename Point>
Cloud::Ptr sampleCloud(const pcl::PointCloud<Point> &raw, std::size_t limit) {
    Cloud unique;
    std::set<std::array<int, 3>> occupied;
    for (const auto &point : raw) {
        const Eigen::Vector3d position(point.x, point.y, point.z);
        const double distance = position.squaredNorm();
        if (!std::isfinite(distance) || distance < 0.04 || distance > 1000.0 * 1000.0) {
            continue;
        }
        const std::array<int, 3> cell = {
            static_cast<int>(std::floor(position.x() / kVoxelSize)),
            static_cast<int>(std::floor(position.y() / kVoxelSize)),
            static_cast<int>(std::floor(position.z() / kVoxelSize)),
        };
        if (occupied.insert(cell).second) {
            unique.emplace_back(point.x, point.y, point.z);
        }
    }
    auto sampled = Cloud::Ptr(new Cloud);
    const auto count = std::min(limit, unique.size());
    sampled->reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        sampled->push_back(unique[(i * unique.size()) / count]);
    }
    return sampled;
}

Eigen::Vector3d xyz(const pcl::PointXYZ &point) {
    return point.getVector3fMap().cast<double>();
}

std::vector<Plane> fitPlanes(const Cloud &reference, const pcl::KdTreeFLANN<pcl::PointXYZ> &tree) {
    std::vector<Plane> planes(reference.size());
    pcl::Indices indices(kPlaneNeighbors);
    std::vector<float> distances(kPlaneNeighbors);
    for (std::size_t i = 0; i < reference.size(); ++i) {
        if (tree.nearestKSearch(reference[i], kPlaneNeighbors, indices, distances) != kPlaneNeighbors ||
            distances.back() > kPlaneRadiusSquared) {
            continue;
        }
        auto &plane = planes[i];
        for (const auto index : indices) {
            plane.center += xyz(reference[index]);
        }
        plane.center /= kPlaneNeighbors;
        Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
        for (const auto index : indices) {
            const Eigen::Vector3d offset = xyz(reference[index]) - plane.center;
            covariance.noalias() += offset * offset.transpose();
        }
        covariance /= kPlaneNeighbors;
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigensystem(covariance);
        if (eigensystem.info() != Eigen::Success || eigensystem.eigenvalues()[1] < 0.001 ||
            eigensystem.eigenvalues()[0] > 0.06 * eigensystem.eigenvalues()[1] ||
            eigensystem.eigenvalues()[0] > 0.04 * 0.04) {
            continue;
        }
        plane.normal = eigensystem.eigenvectors().col(0);
        plane.valid = true;
    }
    return planes;
}

Equations linearize(const Cloud &moving, const pcl::KdTreeFLANN<pcl::PointXYZ> &tree,
                    const std::vector<Plane> &planes, const LidarMotion &motion) {
    Equations equations;
    pcl::Indices indices(1);
    std::vector<float> distances(1);
    for (const auto &point : moving) {
        const Eigen::Vector3d rotated = motion.rotation * xyz(point);
        const Eigen::Vector3d position = rotated + motion.translation;
        const pcl::PointXYZ query(static_cast<float>(position.x()), static_cast<float>(position.y()),
                                  static_cast<float>(position.z()));
        if (tree.nearestKSearch(query, 1, indices, distances) != 1 || distances.front() > kMatchRadiusSquared) {
            continue;
        }
        const auto &plane = planes[indices.front()];
        if (!plane.valid) {
            continue;
        }
        const double residual = plane.normal.dot(position - plane.center);
        const double distance = std::abs(residual);
        if (distance > kMaximumResidual) {
            continue;
        }
        const double weight = kHuberDistance / std::max(kHuberDistance, distance);
        Vector6d jacobian;
        jacobian.head<3>() = plane.normal;
        jacobian.tail<3>() = rotated.cross(plane.normal);
        equations.hessian.noalias() += weight * jacobian * jacobian.transpose();
        equations.gradient.noalias() += (weight * residual) * jacobian;
        equations.squared_error += residual * residual;
        equations.squared_lever += rotated.squaredNorm();
        ++equations.count;
    }
    return equations;
}

ObservableModes solveObservableModes(const Equations &equations) {
    ObservableModes result;
    const double lever = std::clamp(std::sqrt(equations.squared_lever / equations.count), 1.0, 20.0);
    const Vector6d scale = (Vector6d() << 1.0, 1.0, 1.0, 1.0 / lever, 1.0 / lever, 1.0 / lever).finished();
    const Matrix6d normalized_hessian = scale.asDiagonal() * equations.hessian * scale.asDiagonal();
    const Vector6d normalized_gradient = scale.asDiagonal() * equations.gradient;
    const Eigen::SelfAdjointEigenSolver<Matrix6d> eigensystem(normalized_hessian);
    if (eigensystem.info() != Eigen::Success) {
        return result;
    }
    const double cutoff = std::max(kAbsoluteInformationCutoff,
                                   kRelativeInformationCutoff * eigensystem.eigenvalues().maxCoeff());
    for (int i = 0; i < 6; ++i) {
        const double eigenvalue = eigensystem.eigenvalues()[i];
        if (eigenvalue < cutoff) {
            continue;
        }
        const Vector6d mode = eigensystem.eigenvectors().col(i);
        const Vector6d physical_information_mode = mode.cwiseQuotient(scale);
        result.step.noalias() -= (mode.dot(normalized_gradient) / eigenvalue) * mode.cwiseProduct(scale);
        result.hessian.noalias() += eigenvalue * physical_information_mode * physical_information_mode.transpose();
        ++result.rank;
    }
    return result;
}

Eigen::Matrix3d translationInformation(const Matrix6d &hessian, int &rank) {
    const Eigen::Matrix3d rotation_information = hessian.bottomRightCorner<3, 3>();
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> rotation_modes(rotation_information);
    if (rotation_modes.info() != Eigen::Success) {
        return Eigen::Matrix3d::Zero();
    }
    const auto cross_information = hessian.topRightCorner<3, 3>();
    Eigen::Matrix3d marginalized = hessian.topLeftCorner<3, 3>();
    // A weak, numerically nonzero angular mode can absorb radial translation
    // when the surfaces are cylindrical. Marginalize the supported rotations.
    const double rotation_cutoff = std::max(kAbsoluteInformationCutoff,
                                            kRelativeInformationCutoff * rotation_modes.eigenvalues().maxCoeff());
    for (int i = 0; i < 3; ++i) {
        const double eigenvalue = rotation_modes.eigenvalues()[i];
        if (eigenvalue > rotation_cutoff) {
            const Eigen::Vector3d projected = cross_information * rotation_modes.eigenvectors().col(i);
            marginalized.noalias() -= projected * projected.transpose() / eigenvalue;
        }
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> translation_modes(marginalized);
    if (translation_modes.info() != Eigen::Success) {
        return Eigen::Matrix3d::Zero();
    }
    const double cutoff = std::max(kAbsoluteInformationCutoff,
                                   kRelativeInformationCutoff * translation_modes.eigenvalues().maxCoeff());
    Eigen::Matrix3d result = Eigen::Matrix3d::Zero();
    for (int i = 0; i < 3; ++i) {
        const double eigenvalue = translation_modes.eigenvalues()[i];
        if (eigenvalue >= cutoff) {
            const Eigen::Vector3d mode = translation_modes.eigenvectors().col(i);
            result.noalias() += eigenvalue * mode * mode.transpose();
            ++rank;
        }
    }
    return result;
}

template <typename Point>
LidarMotion estimate(const pcl::PointCloud<Point> &previous, const pcl::PointCloud<Point> &current,
                     const Eigen::Matrix3d &seed_rotation) {
    LidarMotion motion;
    if (!seed_rotation.allFinite() ||
        (seed_rotation.transpose() * seed_rotation - Eigen::Matrix3d::Identity()).norm() > 1e-3 ||
        std::abs(seed_rotation.determinant() - 1.0) > 1e-3) {
        return motion;
    }
    const Cloud::Ptr reference = sampleCloud(previous, kReferencePoints);
    const Cloud::Ptr moving = sampleCloud(current, kMovingPoints);
    if (reference->size() < kMinimumPlanes || moving->size() < kMinimumPlanes) {
        return motion;
    }
    pcl::KdTreeFLANN<pcl::PointXYZ> tree;
    tree.setInputCloud(reference);
    const auto planes = fitPlanes(*reference, tree);
    const auto minimum_planes = std::max(kMinimumPlanes, moving->size() / 20);
    motion.rotation = seed_rotation;
    for (int iteration = 0; iteration < kMaximumIterations; ++iteration) {
        const auto equations = linearize(*moving, tree, planes, motion);
        if (equations.count < minimum_planes) {
            return motion;
        }
        const auto modes = solveObservableModes(equations);
        if (modes.rank == 0 || !modes.step.allFinite()) {
            return motion;
        }
        const double step_limit =
            std::max({1.0, modes.step.head<3>().norm() / 0.25, modes.step.tail<3>().norm() / 0.15});
        const Vector6d step = modes.step / step_limit;
        motion.translation += step.head<3>();
        const double angle = step.tail<3>().norm();
        if (angle > 1e-10) {
            const Eigen::AngleAxisd perturbation(angle, step.tail<3>() / angle);
            motion.rotation = perturbation.toRotationMatrix() * motion.rotation;
        }
        if (step.head<3>().norm() < 0.0005 && angle < 0.00025) {
            break;
        }
    }
    const auto final_equations = linearize(*moving, tree, planes, motion);
    motion.planes = final_equations.count;
    if (motion.planes < minimum_planes) {
        return motion;
    }
    motion.rms = std::sqrt(final_equations.squared_error / motion.planes);
    const auto final_modes = solveObservableModes(final_equations);
    const double variance = std::max(0.025 * 0.025, motion.rms * motion.rms);
    motion.rank = final_modes.rank;
    motion.information = final_modes.hessian / variance;
    motion.translation_information = translationInformation(final_modes.hessian, motion.translation_rank) / variance;
    motion.valid = motion.rank > 0 && motion.rms <= 0.12 && motion.translation.norm() <= 1.0;
    return motion;
}

} // namespace

LidarMotion estimateLidarMotion(const PointCloud &previous, const PointCloud &current,
                               const Eigen::Matrix3d &seed_rotation) {
    return estimate(previous, current, seed_rotation);
}

LidarMotion estimateLidarMotion(const PointCloudCustom &previous, const PointCloudCustom &current,
                               const Eigen::Matrix3d &seed_rotation) {
    return estimate(previous, current, seed_rotation);
}

} // namespace vins_init
