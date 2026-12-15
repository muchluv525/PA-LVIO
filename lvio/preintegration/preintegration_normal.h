/*
 * Copyright (C) 2026 i2Nav Group, Wuhan University
 *
 *     Author : Hailiang Tang
 *    Contact : thl@whu.edu.cn
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#ifndef PREINTEGRATION_NORMAL_H
#define PREINTEGRATION_NORMAL_H

#include "preintegration/preintegration_base.h"

class PreintegrationNormal : public PreintegrationBase {

public:
    PreintegrationNormal(const std::shared_ptr<const IntegrationParameters> parameters, const IMU &imu0, IntegrationState state);

    Eigen::MatrixXd evaluate(const IntegrationState &state0, const IntegrationState &state1,
                             double *residuals) override;

    Eigen::MatrixXd residualJacobianPose0(const IntegrationState &state0, const IntegrationState &state1,
                                          double *jacobian) override;
    Eigen::MatrixXd residualJacobianPose1(const IntegrationState &state0, const IntegrationState &state1,
                                          double *jacobian) override;
    Eigen::MatrixXd residualJacobianMix0(const IntegrationState &state0, const IntegrationState &state1,
                                         double *jacobian) override;
    Eigen::MatrixXd residualJacobianMix1(const IntegrationState &state0, const IntegrationState &state1,
                                         double *jacobian) override;
    std::shared_ptr<PreintegrationNormal> diagnosticSnapshot() const {
        // Copy the measurement and its linearization without reading the evaluation scratch state.
        const IntegrationState seed{start_time_, Vector3d::Zero(), Quaterniond::Identity(), Vector3d::Zero(),
                                    delta_state_.bg, delta_state_.ba};
        auto snapshot = std::make_shared<PreintegrationNormal>(parameters_, imu_buffer_.front(), seed);
        snapshot->delta_state_ = {end_time_, delta_state_.p, delta_state_.q, delta_state_.v,
                                  delta_state_.bg, delta_state_.ba};
        snapshot->delta_time_ = delta_time_;
        snapshot->end_time_ = end_time_;
        snapshot->jacobian_ = jacobian_;
        snapshot->covariance_ = covariance_;
        return snapshot;
    }

    int numResiduals() override;
    int numMixParametersBlocks() override;
    vector<int> numBlocksParameters() override;

    static IntegrationStateData stateToData(const IntegrationState &state);
    static IntegrationState stateFromData(const IntegrationStateData &data);
    void constructState(const double *const *parameters, IntegrationState &state0, IntegrationState &state1) override;

protected:
    void integrationProcess(unsigned long index) override;
    void resetState(const IntegrationState &state) override;

    void updateJacobianAndCovariance(const IMU &imu_pre, const IMU &imu_cur) override;

private:
    void resetState(const IntegrationState &state, int num);
    void setNoiseMatrix();

public:
    static constexpr int NUM_MIX = 9;

private:
    static constexpr int NUM_STATE = 15;
    static constexpr int NUM_NOISE = 12;
};

#endif // PREINTEGRATION_NORMAL_H
