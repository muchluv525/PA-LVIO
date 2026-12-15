#pragma once

#include <Eigen/Eigenvalues>

namespace stationary {

inline Eigen::Matrix3d translationInformation(const Eigen::Matrix<double, 6, 6> &H) {
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> rotation(H.bottomRightCorner<3, 3>());
    const auto eigenvalues = rotation.eigenvalues();
    Eigen::Vector3d inverse = Eigen::Vector3d::Zero();
    const double tolerance = eigenvalues.maxCoeff() * 1e-9;
    for (int i = 0; i < inverse.size(); ++i) {
        if (eigenvalues[i] > tolerance) {
            inverse[i] = 1.0 / eigenvalues[i];
        }
    }
    const Eigen::Matrix3d cross = H.topRightCorner<3, 3>() * rotation.eigenvectors();
    const Eigen::Matrix3d reduced = H.topLeftCorner<3, 3>() - cross * inverse.asDiagonal() * cross.transpose();
    return (reduced + reduced.transpose()) * 0.5;
}

} // namespace stationary
