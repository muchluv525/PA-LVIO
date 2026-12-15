#include "initial/initialization_evaluator.h"
#include "common/logging.h"

#include <Eigen/Eigenvalues>
#include <Eigen/SparseCore>
#include <algorithm>
#include <cmath>

namespace vins_init {
namespace {

Eigen::MatrixXd pseudoInverse(const Eigen::MatrixXd &matrix, int &rank) {
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(matrix);
    if (solver.info() != Eigen::Success) {
        rank = 0;
        return Eigen::MatrixXd::Zero(matrix.rows(), matrix.cols());
    }
    auto values = solver.eigenvalues().eval();
    const double threshold = std::max(1.e-12, values.maxCoeff() * 1.e-10);
    rank = 0;
    for (auto &value : values) {
        if (value > threshold) { value = 1. / value; ++rank; }
        else { value = 0.; }
    }
    return solver.eigenvectors() * values.asDiagonal() * solver.eigenvectors().transpose();
}

} // namespace

bool measurementInformation(ceres::Problem &problem, const vector<ceres::ResidualBlockId> &ids,
                            const vector<double *> &nuisance, const vector<InformationBlock> &interest,
                            const vector<double *> &landmarks, double min_sigma, const char *stage) {
    ceres::Problem::EvaluateOptions options;
    options.apply_loss_function = false;
    options.residual_blocks = ids;
    int nuisance_dimension = 0;
    vector<double> scales;
    vector<std::string> labels;
    for (auto *block : nuisance) {
        if (!problem.IsParameterBlockConstant(block)) {
            options.parameter_blocks.push_back(block);
            nuisance_dimension += problem.ParameterBlockTangentSize(block);
        }
    }
    for (const auto &block : interest) {
        if (!problem.IsParameterBlockConstant(block.data)) {
            options.parameter_blocks.push_back(block.data);
            for (int i = 0; i < problem.ParameterBlockTangentSize(block.data); ++i) {
                scales.push_back(block.perturbation);
                labels.emplace_back(block.label);
            }
        }
    }
    if (scales.empty()) {
        return true;
    }
    options.parameter_blocks.insert(options.parameter_blocks.end(), landmarks.begin(), landmarks.end());
    ceres::CRSMatrix jacobian;
    if (!problem.Evaluate(options, nullptr, nullptr, nullptr, &jacobian)) {
        return false;
    }
    const int interest_dimension = static_cast<int>(scales.size());
    const int core_dimensions = nuisance_dimension + interest_dimension;
    if (jacobian.num_cols != core_dimensions + static_cast<int>(landmarks.size()) * 3 ||
        jacobian.rows.size() != static_cast<size_t>(jacobian.num_rows + 1)) {
        return false;
    }
    vector<Eigen::Triplet<double>> entries;
    entries.reserve(jacobian.values.size());
    for (int row = 0; row < jacobian.num_rows; ++row) {
        for (int k = jacobian.rows[row]; k < jacobian.rows[row + 1]; ++k) {
            const int col = jacobian.cols[k];
            const double scale = col >= nuisance_dimension && col < core_dimensions ? scales[col - nuisance_dimension] : 1.;
            entries.emplace_back(row, col, jacobian.values[k] * scale);
        }
    }
    Eigen::SparseMatrix<double> j(jacobian.num_rows, jacobian.num_cols);
    j.setFromTriplets(entries.begin(), entries.end());
    const Eigen::SparseMatrix<double> h = j.transpose() * j;
    Eigen::MatrixXd core(h.topLeftCorner(core_dimensions, core_dimensions));
    // Reprojection connects each independent landmark only to poses.
    for (size_t i = 0; i < landmarks.size(); ++i) {
        const int offset = core_dimensions + 3 * i;
        const Matrix3d diagonal = Matrix3d(h.block(offset, offset, 3, 3));
        const Eigen::MatrixXd cross(h.block(0, offset, core_dimensions, 3));
        int rank;
        core.noalias() -= cross * pseudoInverse(diagonal, rank) * cross.transpose();
    }
    Eigen::MatrixXd reduced = core.bottomRightCorner(interest_dimension, interest_dimension);
    int auxiliary_rank = 0;
    if (nuisance_dimension > 0) {
        const Eigen::MatrixXd aux = core.topLeftCorner(nuisance_dimension, nuisance_dimension);
        const Eigen::MatrixXd cross = core.topRightCorner(nuisance_dimension, interest_dimension);
        reduced.noalias() -= cross.transpose() * pseudoInverse(aux, auxiliary_rank) * cross;
    }
    reduced = (reduced + reduced.transpose()).eval() * 0.5;
    if (!reduced.allFinite()) {
        return false;
    }
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> spectrum(reduced);
    if (spectrum.info() != Eigen::Success) {
        return false;
    }
    const auto eigenvalues = spectrum.eigenvalues().cwiseMax(0.).eval();
    const double smallest = std::sqrt(eigenvalues[0]);
    const double largest = std::sqrt(eigenvalues[eigenvalues.size() - 1]);
    LOGI << "INIT_INFORMATION stage=" << stage << " rows=" << jacobian.num_rows
         << " auxiliary_rank=" << auxiliary_rank << " auxiliary_cols=" << nuisance_dimension
         << " eigenvalues=" << eigenvalues.transpose() << " min_sigma=" << smallest
         << " relative_sigma=" << (largest > 0. ? smallest / largest : 0.);
    if (eigenvalues[0] > 1.e-12) {
        const Eigen::MatrixXd covariance = spectrum.eigenvectors() * eigenvalues.cwiseInverse().asDiagonal() *
                                          spectrum.eigenvectors().transpose();
        for (int i = 0; i < interest_dimension; ++i) {
            LOGI << "INIT_INFORMATION_STD stage=" << stage << " state=" << labels[i] << " index=" << i
                 << " std=" << scales[i] * std::sqrt(std::max(0., covariance(i, i)));
        }
    }
    return auxiliary_rank == nuisance_dimension && smallest >= min_sigma &&
           largest > 0. && smallest / largest >= 1.e-5;
}

bool stateQuality(const vector<IntegrationState> &states, const Vector3d &gravity,
                  const Vector3d &linear_gravity, const Vector3d &gyro_prior, const Vector3d &accel_prior,
                  double max_gyro_delta, double max_accel_delta, double max_speed, std::string &reason) {
    if (!gravity.allFinite() || gravity.norm() <= 0. || linear_gravity.norm() <= 0. ||
        gravity.normalized().dot(linear_gravity.normalized()) < std::cos(20. * D2R)) {
        reason = "gravity changed by more than 20 deg during refinement";
        return false;
    }
    for (const auto &state : states) {
        if (!state.p.allFinite() || !state.q.coeffs().allFinite() || !state.v.allFinite() ||
            !state.bg.allFinite() || !state.ba.allFinite() ||
            (state.bg - gyro_prior).norm() > max_gyro_delta ||
            (state.ba - accel_prior).norm() > max_accel_delta || state.v.norm() > max_speed) {
            reason = "non-finite or implausible velocity/IMU bias";
            return false;
        }
    }
    return true;
}

} // namespace vins_init
