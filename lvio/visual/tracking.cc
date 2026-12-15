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

#include "visual/tracking.h"

#include "common/logging.h"
#include "common/rotation.h"
#include "common/timecost.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <stdexcept>
#include <Eigen/LU>
#include <opencv2/calib3d.hpp>
#include <tbb/tbb.h>
#include <yaml-cpp/yaml.h>

namespace visual {
namespace {

cv::Point2f predictUndistortedPixel(const Camera &camera, const cv::Point2f &pixel, const Vector2d &velocity,
                                   double dt) {
    // 速度的单位是归一化坐标每秒，预测后再投影回去畸变像素。
    Vector3d ray = camera.pixel2cam(pixel);
    ray.x() += velocity.x() * dt;
    ray.y() += velocity.y() * dt;
    const auto predicted = camera.cam2pixel(ray);
    return std::isfinite(predicted.x) && std::isfinite(predicted.y) ? predicted : pixel;
}

} // namespace

Tracking::Tracking(Camera::Ptr camera, VisualMap::Ptr map, VisualDrawer::Ptr drawer, const string &configfile,
                   const string &outputpath)
    : frame_cur_(nullptr)
    , frame_ref_(nullptr)
    , camera_(std::move(camera))
    , visual_map_(std::move(map))
    , visual_drawer_(std::move(drawer))
    , is_new_keyframe_(false)
    , is_initializing_(true) {

    YAML::Node config;
    std::vector<double> resolution;
    config = YAML::LoadFile(configfile);
    const auto diagnostic = config["runtime_diagnostics"];
    audit_history_ = diagnostic && diagnostic["enabled"].as<bool>(false) &&
                     diagnostic["backend_review"].as<bool>(false) &&
                     diagnostic["observation_history"].as<bool>(false);


    track_max_features_  = config["visual"]["track_max_features"].as<int>();
    track_aiding_source_ = config["visual"]["track_aiding_source"].as<int>();
    resolution           = config["visual"]["resolution"].as<vector<double>>();

    is_use_visualization_  = config["is_use_visualization"].as<bool>() && visual_drawer_;
    reprojection_error_std_ = config["optimizer"]["optimize_reprojection_std"].as<double>();

    // 直方图均衡化
    clahe_ = cv::cuda::createCLAHE(3.0, cv::Size(21, 21));

    // 特征提取
    // 提取特征数量平方面积为总面积的 2/3
    track_min_pixel_distance_ =
        static_cast<int>(round(sqrt(camera_->width() * camera_->height()) / sqrt(track_max_features_ * 1.5)));
    corners_detector_ =
        cv::cuda::createGoodFeaturesToTrackDetector(CV_8UC1, 200, 0.01, track_min_pixel_distance_);

    // 光流跟踪
    bool is_initial_flow = track_aiding_source_ != AIDING_NONE;
    optical_flow_map_ =
        cv::cuda::SparsePyrLKOpticalFlow::create(cv::Size(21, 21), 1, TRACK_MAX_ITERATION, is_initial_flow);
    optical_flow_ref_ =
        cv::cuda::SparsePyrLKOpticalFlow::create(cv::Size(21, 21), 3, TRACK_MAX_ITERATION, is_initial_flow);

    configureMapTracking(config["visual"], outputpath);
    configurePyramidFactorial(config["visual"], outputpath);

    frame_ref_ = nullptr;
    frame_cur_ = nullptr;

    LOGI << "Visual tracking is constructed";
}

bool Tracking::preprocessing(VisualFrame::Ptr frame) {
    is_new_keyframe_ = false;

    frame_pre_ = frame_cur_;
    frame_cur_ = frame;

    // 需要硬拷贝
    image_cur_gpu_.copyTo(image_pre_gpu_);
    image_cur_gpu_.upload(frame_cur_->image());

    // 直方图均衡化
    clahe_->apply(image_cur_gpu_, image_cur_gpu_);

    // 拷贝到图像用于特征提取和可视化
    image_cur_gpu_.download(frame_cur_->image());

    return true;
}

TrackState Tracking::track(VisualFrame::Ptr frame, PointCloud &pointcloud) {

    TrackState track_state = TRACK_PASSED;
    show_tracking_ = is_use_visualization_ && visual_drawer_->wantsTrackingImage();

    // 预处理
    if (!preprocessing(frame)) {
        return track_state;
    }

    if (is_initializing_) {
        // 初始化
        if ((frame_ref_ == nullptr) || (pts2d_ref_.empty())) {
            doResetTracking(true);
            return TRACK_FIRST_FRAME;
        }

        TimeCost timecost;

        // 从参考帧跟踪过来的特征点
        trackReferenceFrame();

        tracking_timecost_ = timecost.costInMillisecond();

        // 初始化需要足够的平移
        double translation = relativeTranslation();
        double dt          = frame_cur_->stamp() - frame_ref_->stamp();
        if (!((translation > TRACK_MIN_TRANSLATION) && (dt > TRACK_DEFAULT_INTERVAl))) {
            // 显示跟踪情况
            showTracking();
            return TRACK_INITIALIZING;
        }
        LOGI << "Initialization tracking with translation " << translation;

        // 首次三角化
        triangulation();

        // 初始化失败, 重置初始化
        if (doResetTracking(false)) {
            showTracking();
            return TRACK_LOST;
        }

        // 新关键帧, 地图更新, 数据转存
        makeNewFrame(KEYFRAME_NORMAL);
        last_keyframe_ = frame_cur_;

        is_initializing_ = false;

        track_state = TRACK_TRACKING;
    } else {
        // tracking

        TimeCost timecost;

        // 跟踪上一帧中带路标点的特征, 利用预测的位姿先验
        trackMappoint();

        // 未关联路标点的新特征
        trackReferenceFrame();

        tracking_timecost_ = timecost.costInMillisecond();

        // 检查关键帧类型
        auto keyframe_state = checkKeyFrameSate();

        // 正常关键帧, 需要三角化路标点
        if ((keyframe_state == KEYFRAME_NORMAL) || (keyframe_state == KEYFRAME_REMOVE_OLDEST)) {
            // 激光深度关联
            if (!pointcloud.empty()) {
                depthAssociationProjection(pointcloud);

                if (!unit_sphere_pointcloud_->empty()) {
                    // 关联已有路标点
                    depthAssociationMapPoint();

                    // 关联未三角化的路标点
                    depthAssociationReference();
                }
            }

            // 三角化补充路标点
            triangulation();
        } else {
            // 添加新的特征
            featuresDetection(true);
        }

        // 跟踪失败, 路标点数据严重不足
        if (doResetTracking(false)) {
            return TRACK_LOST;
        }

        // 观测帧, 进行插入
        if (keyframe_state != KEYFRAME_NONE) {
            makeNewFrame(keyframe_state);
        }

        track_state = TRACK_TRACKING;
    }

    // 显示跟踪情况
    showTracking();

    return track_state;
}

void Tracking::startFromInitializedFrame(const VisualFrame::Ptr &frame) {
    pts2d_new_.clear();
    pts2d_ref_.clear();
    pts2d_ref_frame_.clear();
    velocity_ref_.clear();
    preprocessing(frame);
    frame_ref_ = frame;
    last_keyframe_ = frame;
    is_initializing_ = false;
    featuresDetection(true);
}

void Tracking::makeNewFrame(int state) {
    // 插入关键帧
    frame_cur_->setKeyFrame(state);
    is_new_keyframe_ = true;

    // 仅当正常关键帧才更新参考帧
    if ((state == KEYFRAME_NORMAL) || (state == KEYFRAME_REMOVE_OLDEST)) {
        // 参考帧变化
        frame_ref_ = frame_cur_;

        // 添加新的特征
        featuresDetection(true);
    }
}

keyFrameState Tracking::checkKeyFrameSate() {
    keyFrameState keyframe_state = KEYFRAME_NONE;

    // 相邻时间太短, 不进行关键帧处理
    double dt = frame_cur_->stamp() - last_keyframe_->stamp();
    if (dt < TRACK_MIN_INTERVAl) {
        return keyframe_state;
    }

    double translation = relativeTranslation();
    double rotation    = relativeRotation();
    if (((translation > TRACK_MIN_TRANSLATION) && (dt > TRACK_DEFAULT_INTERVAl)) || (rotation > TRACK_MIN_ROTATION)) {
        // 新的关键帧, 满足最小像素视差

        keyframe_state = visual_map_->isWindowNormal() ? KEYFRAME_REMOVE_OLDEST : KEYFRAME_NORMAL;
        LOGI << "Keyframe at " << Logging::doubleData(frame_cur_->stamp()) << ", mappoints "
             << frame_cur_->numFeatures() << ", interval " << dt;
    } else if (dt > TRACK_MAX_INTERVAl) {
        // 普通观测帧, 非关键帧
        keyframe_state = KEYFRAME_REMOVE_SECOND_NEW;
        LOGI << "Keyframe at " << Logging::doubleData(frame_cur_->stamp()) << " due to long interval";
    }

    // 切换上一关键帧, 用于时间间隔计算
    if (keyframe_state != KEYFRAME_NONE) {
        last_keyframe_ = frame_cur_;
    }

    if ((keyframe_state == KEYFRAME_REMOVE_OLDEST) || (keyframe_state == KEYFRAME_NORMAL)) {
        for (auto &mappoint : tracked_mappoint_) {
            // 更新路标点在观测帧中的使用次数
            if (!mappoint->isTrackingOnly()) {
                mappoint->increaseUsedTimes();
            }
        }
    }

    return keyframe_state;
}

bool Tracking::doResetTracking(bool is_reserved) {
    if (!frame_cur_->numFeatures()) {
        is_initializing_ = true;
        pts2d_new_.clear();
        pts2d_ref_.clear();
        pts2d_ref_frame_.clear();
        velocity_ref_.clear();

        if (is_reserved) {
            frame_ref_ = frame_cur_;

            // 当前帧为关键帧
            frame_cur_->setKeyFrame(KEYFRAME_NORMAL);
            is_new_keyframe_ = true;

            // 提取特征点
            featuresDetection(false);
        } else {
            frame_ref_ = nullptr;
        }

        return true;
    }

    return false;
}

double Tracking::relativeTranslation() {
    return (frame_cur_->pose().t - frame_ref_->pose().t).norm();
}

double Tracking::relativeRotation() {
    Eigen::AngleAxisd angleaxis(frame_cur_->pose().R.transpose() * frame_ref_->pose().R);

    return fabs(angleaxis.angle());
}

void Tracking::showTracking() {
    if (show_tracking_) {
        visual_drawer_->updateFrame(frame_cur_);
    }
}

void Tracking::setDepthProjectionAudit(VisualMapPoint::DepthAssociationAudit context,
                                       std::vector<VisualMapPoint::DepthPointAudit> points) {
    depth_projection_audit_ = std::move(context);
    depth_source_audit_ = std::move(points);
}

bool Tracking::depthAssociationProjection(PointCloud &pointcloud) {

    TimeCost timecost;

    // 点云数据投影降采样到一个距离图像, 仅保留最近距离的点, 剔除当前不可视的点, 并取前景点云

    size_t point_size = pointcloud.size();
    tbb::concurrent_vector<bool> is_point_valid(point_size, false);
    tbb::concurrent_vector<std::pair<int, int>> point_index(point_size);
    tbb::concurrent_vector<float> point_distance(point_size);
    tbb::parallel_for(size_t(0), point_size, [&](const size_t &k) {
        const auto &point = pointcloud[k];

        // 不在图像中的点云, 深度超出范围的点
        if ((point.z >= VisualMapPoint::NEAREST_DEPTH) && (point.z <= VisualMapPoint::FARTHEST_DEPTH) &&
            (fabs(point.x / point.z) < ASSOCIATE_POINT_TAN_VALUE) &&
            (fabs(point.y / point.z) < ASSOCIATE_POINT_TAN_VALUE)) {

            // top -> bottom
            double row_angle =
                atan2(point.y, sqrt(point.x * point.x + point.z * point.z)) + (M_PI * 0.5 - ASSOCIATE_IMAGE_FOV * 0.5);
            // right -> left
            double col_angle = atan2(point.z, point.x) - (M_PI * 0.5 - ASSOCIATE_IMAGE_FOV * 0.5);

            // 四舍五入
            int row = static_cast<int>(round(row_angle / ASSOCIATE_RANGE_IMAGE_ANGLE));
            int col = static_cast<int>(round(col_angle / ASSOCIATE_RANGE_IMAGE_ANGLE));

            if ((row >= 0) && (col >= 0) && (row < ASSOCIATE_IMAGE_SIZE) && (col < ASSOCIATE_IMAGE_SIZE)) {
                is_point_valid[k] = true;
                point_index[k]    = std::make_pair(row, col);
                point_distance[k] = point.getVector3fMap().norm();
            }
        }
    });

    // 取前景点云

    vector<float> range_image(ASSOCIATE_IMAGE_SIZE * ASSOCIATE_IMAGE_SIZE, FLT_MAX);
    vector<PointType> points_valid(ASSOCIATE_IMAGE_SIZE * ASSOCIATE_IMAGE_SIZE);
    const bool trace = audit_history_ && depth_source_audit_.size() == point_size;
    std::vector<std::size_t> origin_indices;
    std::vector<unsigned> bin_counts;
    depth_sphere_audit_.clear();
    if (trace) {
        origin_indices.resize(points_valid.size());
        bin_counts.resize(points_valid.size());
    }
    for (size_t k = 0; k < point_size; k++) {
        if (is_point_valid[k]) {
            const int &row        = point_index[k].first;
            const int &col        = point_index[k].second;
            const float &distance = point_distance[k];

            int index = col + row * ASSOCIATE_IMAGE_SIZE;
            if (trace) ++bin_counts[index];
            if (distance < range_image[index]) {
                if (trace) origin_indices[index] = k;
                range_image[index]  = distance;
                points_valid[index] = pointcloud[k];
            }
        }
    }

    // 抽取降采样的点云投影到单位球相机坐标系

    unit_sphere_pointcloud_ = PointCloudPtr(new PointCloud);
    for (int i = 0; i < ASSOCIATE_IMAGE_SIZE; i++) {
        for (int j = 0; j < ASSOCIATE_IMAGE_SIZE; j++) {
            int index = j + i * ASSOCIATE_IMAGE_SIZE;
            if (range_image[index] != FLT_MAX) {

                PointType p;
                // 强度数据保存距离信息
                p.intensity        = points_valid[index].getVector3fMap().norm();
                p.getVector3fMap() = points_valid[index].getVector3fMap().normalized();

                unit_sphere_pointcloud_->push_back(p);
                if (trace) {
                    auto audit = depth_source_audit_[origin_indices[index]];
                    audit.competing_points = bin_counts[index];
                    depth_sphere_audit_.push_back(audit);
                }
            }
        }
    }

    if (unit_sphere_pointcloud_->empty()) {
        return false;
    }

    // 建立KD树
    kdtree_ = pcl::KdTreeFLANN<PointType>::Ptr(new pcl::KdTreeFLANN<PointType>());
    kdtree_->setInputCloud(unit_sphere_pointcloud_);

    LOGI << "Depth association projection " << unit_sphere_pointcloud_->size() << " points cost "
         << timecost.costInMillisecond() << " ms";

    return !unit_sphere_pointcloud_->empty();
}

int Tracking::depthAssociationReference() {
    // 无跟踪上的特征
    if (pts2d_cur_.empty()) {
        return 0;
    }

    TimeCost timecost;

    // 视觉特征投影到单位球相机坐标系

    // 参考帧的跟踪上的未三角化特征点
    auto pts2d_ref_undis = pts2d_ref_;
    auto pts2d_cur_undis = pts2d_cur_;

    camera_->undistortPoints(pts2d_ref_undis);
    camera_->undistortPoints(pts2d_cur_undis);

    PointCloud unit_sphere_features;
    for (const auto &pts2d : pts2d_ref_undis) {
        PointType point;
        Vector3d puc           = camera_->pixel2unitcam(pts2d);
        point.getVector3fMap() = puc.cast<float>();
        point.intensity        = 0;

        unit_sphere_features.push_back(point);
    }

    int num_succeed = 0;
    vector<MapPointType> mappoint_types;
    std::vector<VisualMapPoint::DepthAssociationAudit> associations(audit_history_ ? unit_sphere_features.size() : 0);
    for (size_t k = 0; k < unit_sphere_features.size(); k++) {
        // 非当前参考帧, 跳过
        if (pts2d_ref_frame_[k] != frame_ref_) {
            mappoint_types.push_back(MAPPOINT_NONE);
            continue;
        }
        auto &point = unit_sphere_features.points[k];

        auto type = depthAssociationPlaneFitting(point, audit_history_ ? &associations[k] : nullptr);

        mappoint_types.push_back(type);
        if (type != MAPPOINT_NONE) {
            num_succeed++;
        }
    }

    if (!num_succeed) {
        LOGW << "No associated depth and feature at " << Logging::doubleData(frame_ref_->stamp());
        return 0;
    }

    // 深度关联, 建立新的路标点
    int num_best       = 0;
    int num_associated = 0;
    vector<uint8_t> status;
    for (size_t k = 0; k < unit_sphere_features.size(); k++) {

        auto frame_ref = pts2d_ref_frame_[k];
        auto &point    = unit_sphere_features.points[k];
        auto depth     = point.intensity;

        // 未有效关联, 非当前参考帧, 深度无效
        if ((mappoint_types[k] == MAPPOINT_NONE) || (frame_ref != frame_ref_) ||
            !VisualMapPoint::isGoodDepth(depth, 1.0)) {
            status.push_back(1);
            continue;
        }

        Vector3d pc(point.x, point.y, point.z);
        // 创建新的路标点
        auto pw       = camera_->cam2world(pc, frame_ref_->pose());
        auto mappoint = VisualMapPoint::createMapPoint(frame_ref_, pw, pts2d_ref_undis[k], depth, mappoint_types[k]);
        if (audit_history_) {
            auto &audit = mappoint->depthAudit();
            audit.initial_source = "lidar_association";
            audit.created = audit.updated = frame_cur_->stamp();
            audit.last_update = audit.initial_source;
            audit.events.push_back({frame_cur_->stamp(), depth, "lidar_association"});
            audit.last_association = std::move(associations[k]);
            ++audit.lidar_associations;
        }

        auto feature = VisualFeature::createFeature(frame_cur_, velocity_cur_[k], pts2d_cur_undis[k], pts2d_cur_[k],
                                                    VisualFeature::FEATURE_DEPTH_ASSOCIATED);
        if (audit_history_ && k < reference_flow_audit_.size() &&
            reference_flow_audit_[k].target_time == frame_cur_->stamp()) feature->recordFlow(reference_flow_audit_[k]);
        mappoint->addObservation(feature);
        feature->addMapPoint(mappoint);
        frame_cur_->addFeature(mappoint->id(), feature);
        mappoint->increaseUsedTimes();

        feature = VisualFeature::createFeature(frame_ref_, velocity_ref_[k], pts2d_ref_undis[k], pts2d_ref_[k],
                                               VisualFeature::FEATURE_DEPTH_ASSOCIATED);
        mappoint->addObservation(feature);
        feature->addMapPoint(mappoint);
        frame_ref_->addFeature(mappoint->id(), feature);
        mappoint->increaseUsedTimes();

        // 新路标点缓存到最新的关键帧, 不直接加入地图
        frame_cur_->addNewUnupdatedMappoint(mappoint);

        status.push_back(0);
        num_associated++;

        if (mappoint_types[k] == MAPPOINT_DEPTH_ASSOCIATED) {
            num_best++;
        }
    }

    // 未关联的特征

    if (audit_history_ && reference_flow_audit_.size() == status.size())
        reduceVector(reference_flow_audit_, status);
    reduceVector(pts2d_ref_, status);
    reduceVector(pts2d_ref_frame_, status);
    reduceVector(pts2d_cur_, status);
    reduceVector(velocity_ref_, status);
    reduceVector(velocity_cur_, status);

    pts2d_new_ = pts2d_cur_;

    LOGI << "Associate reference features cost " << timecost.costInMillisecond() << " ms with " << num_succeed
         << " succeed " << num_associated << " associated with " << num_best << " best and left " << pts2d_cur_.size();

    return num_associated;
}

int Tracking::depthAssociationMapPoint() {
    if (mappoint_matched_.empty()) {
        return 0;
    }

    TimeCost timecost;

    vector<cv::Point2f> pts2d_map_undis;
    vector<VisualMapPoint::Ptr> candidates;
    const auto &features = frame_ref_->features();
    for (const auto &mappoint : mappoint_matched_) {
        if (mappoint->isTrackingOnly() || mappoint->mapPointType() == MAPPOINT_DEPTH_ASSOCIATED) {
            continue;
        }
        const auto feature = features.find(mappoint->id());
        if (feature != features.end() && feature->second && !feature->second->isOutlier()) {
            candidates.push_back(mappoint);
            pts2d_map_undis.push_back(feature->second->keyPoint());
        }
    }
    if (candidates.empty()) {
        return 0;
    }

    PointCloud unit_sphere_features;
    for (const auto &pts2d : pts2d_map_undis) {
        PointType point;
        Vector3d puc           = camera_->pixel2unitcam(pts2d);
        point.getVector3fMap() = puc.cast<float>();
        point.intensity        = 0;

        unit_sphere_features.push_back(point);
    }

    // 最近邻搜索并进行平面拟合计算深度
    vector<int> k_indices;
    vector<float> k_sqr_distances;

    int num_succeed = 0;
    vector<MapPointType> mappoint_types;
    std::vector<VisualMapPoint::DepthAssociationAudit> associations(audit_history_ ? unit_sphere_features.size() : 0);
    for (size_t k = 0; k < unit_sphere_features.size(); k++) {
        auto &point = unit_sphere_features[k];

        auto type = depthAssociationPlaneFitting(point, audit_history_ ? &associations[k] : nullptr);
        mappoint_types.push_back(type);
        if (type != MAPPOINT_NONE) {
            num_succeed++;
        }
    }

    if (!num_succeed) {
        LOGW << "No associated depth and feature at " << Logging::doubleData(frame_ref_->stamp());
        return 0;
    }

    // 深度关联, 重设已有路标点
    int num_best       = 0;
    int num_associated = 0;
    for (size_t k = 0; k < unit_sphere_features.size(); k++) {
        const auto &point = unit_sphere_features.points[k];
        auto depth        = point.intensity;

        if (mappoint_types[k] == MAPPOINT_NONE || !VisualMapPoint::isGoodDepth(depth, 1.0)) {
            continue;
        }

        Vector3d pc(point.x, point.y, point.z);
        auto pw       = camera_->cam2world(pc, frame_ref_->pose());
        auto mappoint = candidates[k];

        // 重设路标点的参考帧
        mappoint->setReferenceFrame(frame_ref_, pw, pts2d_map_undis[k], depth, mappoint_types[k]);
        if (audit_history_) {
            auto &audit = mappoint->depthAudit();
            audit.updated = frame_cur_->stamp();
            audit.last_update = "lidar_reassociation";
            audit.events.push_back({frame_cur_->stamp(), depth, "lidar_reassociation"});
            audit.last_association = std::move(associations[k]);
            ++audit.lidar_associations;
        }

        num_associated++;

        if (mappoint_types[k] == MAPPOINT_DEPTH_ASSOCIATED) {
            num_best++;
        }
    }

    LOGI << "Associate mappoint features cost " << timecost.costInMillisecond() << " ms with " << num_succeed
         << " succeed " << num_associated << " associated and " << num_best << " best";

    return num_associated;
}

MapPointType Tracking::depthAssociationPlaneFitting(PointType &point, VisualMapPoint::DepthAssociationAudit *audit) {
    vector<int> k_indices;
    vector<float> k_sqr_distances;

    MapPointType type = MAPPOINT_NONE;

    // 最近邻搜索
    kdtree_->nearestKSearch(point, 5, k_indices, k_sqr_distances);

    if (k_sqr_distances[4] > ASSOCIATE_NEAREST_SQUARE_DISTANCE_THRESHOLD) {
        return type;
    }

    vector<Eigen::Vector3d> points;
    for (int k = 0; k < 5; k++) {
        const auto &pt = unit_sphere_pointcloud_->points[k_indices[k]];
        points.emplace_back(pt.getVector3fMap().cast<double>() * pt.intensity);
    }

    // 构建正定方程求解平面法向量
    Eigen::Matrix<double, 5, 3> ma;
    Eigen::Matrix<double, 5, 1> mb = -Eigen::Matrix<double, 5, 1>::Ones();
    for (int k = 0; k < 5; k++) {
        ma.row(k) = points[k];
    }
    Eigen::Vector3d mx = ma.colPivHouseholderQr().solve(mb);

    // 归一化处理
    double norm_inverse = 1.0 / mx.norm();
    mx.normalize();

    // 校验平面
    bool isvalid = true;
    vector<double> threshold;
    for (int k = 0; k < 5; k++) {
        double sm = fabs(mx.dot(points[k]) + norm_inverse);
        threshold.push_back(sm);
        if (sm > 0.1) {
            isvalid = false;
            break;
        }
    }

    double depth_diff = fabs(unit_sphere_pointcloud_->points[k_indices[0]].intensity -
                             unit_sphere_pointcloud_->points[k_indices[4]].intensity);
    if (depth_diff > 0.5) {
        isvalid = false;
    }
    if (isvalid) {
        // 选择距离最远的点构建方程求解深度
        Eigen::Vector3f vr = points[4].cast<float>();
        Eigen::Vector3f vi = point.getVector3fMap();
        Eigen::Vector3f vn = mx.cast<float>();

        float t = vn.dot(vr) / vn.dot(vi);

        // 有效特征深度, nan比较总是返回false
        if (std::isnan(t) || (t < VisualMapPoint::NEAREST_DEPTH) || (t > VisualMapPoint::FARTHEST_DEPTH)) {
            return type;
        }

        // 相机坐标系下的绝对坐标
        point.getVector3fMap() *= t;

        // 深度信息
        point.intensity = point.z;
        type            = MAPPOINT_DEPTH_ASSOCIATED;
        if (audit && depth_sphere_audit_.size() == unit_sphere_pointcloud_->size()) {
            *audit = depth_projection_audit_;
            audit->association_frame = frame_cur_->id();
            audit->association_time = frame_cur_->stamp();
            for (int k = 0; k < 5; ++k) {
                auto origin = depth_sphere_audit_.at(k_indices[k]);
                origin.distance_squared = k_sqr_distances[k];
                audit->neighbors.push_back(origin);
            }
        }
    }

    return type;
}

namespace {

bool finitePixel(const cv::Point2f &p) {
    return std::isfinite(p.x) && std::isfinite(p.y);
}

int gridCell(const cv::Point2f &p, cv::Size size) {
    const int x = std::clamp(static_cast<int>(p.x * 4 / size.width), 0, 3);
    const int y = std::clamp(static_cast<int>(p.y * 4 / size.height), 0, 3);
    return y * 4 + x;
}

int coveredCells(const vector<cv::Point2f> &points, cv::Size size) {
    std::array<bool, 16> occupied{};
    for (const auto &p : points) occupied[gridCell(p, size)] = true;
    return std::count(occupied.begin(), occupied.end(), true);
}

Matrix3d so3LeftJacobian(const Vector3d &w) {
    const double theta = w.norm();
    const Matrix3d s = Rotation::skewSymmetric(w);
    const double a = theta < 1e-4 ? .5 - theta * theta / 24 : (1. - std::cos(theta)) / (theta * theta);
    const double b = theta < 1e-4 ? 1. / 6 - theta * theta / 120 : (theta - std::sin(theta)) / std::pow(theta, 3);
    return Matrix3d::Identity() + a * s + b * s * s;
}

double sampsonPixels(const cv::Matx33d &f, cv::Point2f a, cv::Point2f b) {
    const cv::Vec3d x(a.x, a.y, 1.), y(b.x, b.y, 1.);
    const auto u = f * x, v = f.t() * y;
    const double denominator = u[0]*u[0] + u[1]*u[1] + v[0]*v[0] + v[1]*v[1];
    return denominator > 1e-18 ? std::abs(y.dot(u)) / std::sqrt(denominator) : INFINITY;
}

} // namespace

void Tracking::configureMapTracking(const YAML::Node &visual, const string &outputpath) {
    const auto mode = visual["map_point_tracking_mode"].as<int>(0);
    map_shadow_ = visual["map_point_tracking_shadow_all"].as<bool>(false);
    map_audit_ = visual["map_point_tracking_audit"].as<bool>(false) || map_shadow_;
    map_fallback_ratio_ = visual["map_point_tracking_fallback_ratio"].as<double>(.8);
    if (mode < 0 || mode > 5 || !(map_fallback_ratio_ >= 0. && map_fallback_ratio_ <= 1.) ||
        (map_shadow_ && mode != 0))
        throw std::invalid_argument("Invalid map-point tracking mode, fallback ratio, or shadow driver");
    if ((mode != 0 || map_audit_) && track_aiding_source_ != AIDING_INS)
        throw std::invalid_argument("Map-point tracking experiments require track_aiding_source: 2");
    map_mode_ = static_cast<MapMode>(mode);
    if (const auto windows = visual["map_point_tracking_focus_windows"]) {
        if (!windows.IsSequence()) throw std::invalid_argument("map_point_tracking_focus_windows must be a sequence");
        for (const auto &node : windows) {
            if (!node.IsSequence() || node.size() != 2)
                throw std::invalid_argument("Expected [start, end] in map_point_tracking_focus_windows");
            const auto lo = node[0].as<double>(), hi = node[1].as<double>();
            if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi)
                throw std::invalid_argument("Invalid map-point tracking focus window");
            map_focus_.push_back({lo, hi});
        }
    }
    if (map_shadow_ && map_focus_.empty())
        throw std::invalid_argument("Map-point shadow tracking requires an explicit focus window");
    if (mode != 0 || map_shadow_) {
        map_unseeded_ = cv::cuda::SparsePyrLKOpticalFlow::create({21, 21}, 3, TRACK_MAX_ITERATION, false);
        map_seeded_deep_ = cv::cuda::SparsePyrLKOpticalFlow::create({21, 21}, 3, TRACK_MAX_ITERATION, true);
    }
    if (!map_audit_) return;
    map_detail_.open(outputpath + "/map_point_tracking_ablation.csv");
    map_summary_.open(outputpath + "/map_point_tracking_summary.csv");
    if (!map_detail_ || !map_summary_) throw std::runtime_error("Cannot open map-point tracking audit files");
    map_detail_ << "frame_id,previous_frame_id,sensor_time,previous_sensor_time,state_time,landmark_id,reference_frame_id,"
                   "mode,origin,prediction_source,point_order,previous_x,previous_y,initial_x,initial_y,tracked_x,tracked_y,"
                   "reverse_x,reverse_y,seed_offset,forward_status,reverse_status,border_valid,forward_backward_error,"
                   "photometric_score,photometric_error,patch_samples,patch_texture_std,epipolar_error,geometry_inlier,"
                   "fallback_used,selected_candidate,accepted,reject_reason,tracking_time_ms,"
                   "world_x,world_y,world_z,ins_translation_seed_shift_px\n" << std::setprecision(17);
    map_summary_ << "frame_id,previous_frame_id,sensor_time,previous_sensor_time,mode,origin,input,forward,reverse,fb_pass,"
                    "outside,photo_failure,geometry_inliers,geometry_tested,geometry_status,geometry_support,accepted,rejected,"
                    "fallback,ins,visual,constant_velocity,rotation,grid_coverage,tracking_time_ms,cuda_calls,"
                    "optimized_older_frame,optimized_recent_frame,optimized_older_time,optimized_recent_time,"
                    "prediction_ratio,baseline_status_differences,baseline_max_pixel_difference\n" << std::setprecision(17);
}

bool Tracking::mapTrackingInFocus() const {
    const double t = frame_cur_->stamp() - frame_cur_->timeDelay();
    return std::any_of(map_focus_.begin(), map_focus_.end(), [t](const auto &w) { return w[0] <= t && t <= w[1]; });
}

std::optional<Tracking::OptimizedPrediction> Tracking::predictFromOptimizedFrames() const {
    // VisualFrame exposes no optimizer completion flag. A changed pose on a
    // previously observed frame in the live map proves optimizer write-back.
    std::array<VisualFrame::Ptr, 2> recent{};
    for (const auto &[id, frame] : visual_map_->keyframes()) {
        if (!frame->isKeyFrame() || !(frame->stamp() < frame_cur_->stamp())) continue;
        const auto before = std::find_if(observed_ins_poses_.rbegin(), observed_ins_poses_.rend(),
                                        [&frame](const auto &x) { return x.first == frame->id(); });
        if (before == observed_ins_poses_.rend() || !frame->pose().R.allFinite() || !frame->pose().t.allFinite()) continue;
        if ((frame->pose().R - before->second.R).norm() < 1e-12 &&
            (frame->pose().t - before->second.t).norm() < 1e-12) continue;
        if (!recent[0] || frame->stamp() > recent[0]->stamp()) {
            recent[1] = recent[0];
            recent[0] = frame;
        } else if (frame->stamp() < recent[0]->stamp() && (!recent[1] || frame->stamp() > recent[1]->stamp())) {
            recent[1] = frame;
        }
    }
    if (!recent[1]) return std::nullopt;
    const double new_time = recent[0]->stamp(), old_time = recent[1]->stamp();
    const double dt = new_time - old_time, ahead = frame_cur_->stamp() - new_time;
    if (!(dt > 1e-6 && std::isfinite(ahead))) return std::nullopt;
    const double ratio = ahead / dt;
    const auto &old = recent[1]->pose(), &last = recent[0]->pose();
    const Quaterniond a = Quaterniond(old.R).normalized(), b = Quaterniond(last.R).normalized();
    const Eigen::AngleAxisd relative((a.conjugate() * b).normalized());
    const Vector3d w = relative.angle() * relative.axis();
    const Vector3d tangent = so3LeftJacobian(w).fullPivLu().solve(a.conjugate() * (last.t - old.t));
    const Vector3d step = ratio * w;
    const Quaterniond predicted = (b * Quaterniond(Eigen::AngleAxisd(ratio * relative.angle(), relative.axis()))).normalized();
    Pose pose{predicted.toRotationMatrix(), last.t + b * (so3LeftJacobian(step) * (ratio * tangent))};
    if (!pose.R.allFinite() || !pose.t.allFinite()) return std::nullopt;
    return OptimizedPrediction{pose, old_time, new_time, ratio, recent[1]->id(), recent[0]->id()};
}

Tracking::MapBatch Tracking::runMapFlow(Seed seed, const vector<cv::Point2f> &previous,
                                        const vector<cv::Point2f> &rectified, const vector<size_t> &indices,
                                        const std::optional<OptimizedPrediction> &prediction) {
    TimeCost clock;
    MapBatch out;
    out.flows.resize(previous.size());
    vector<cv::Point2f> input, initial;
    vector<size_t> active;
    Matrix3d rotation;
    if (seed == Seed::Rotation) rotation = frame_cur_->pose().R.transpose() * frame_pre_->pose().R;
    for (auto i : indices) {
        auto &flow = out.flows[i];
        cv::Point2f pixel = previous[i];
        if (seed == Seed::Ins) {
            pixel = camera_->world2pixel(mappoint_matched_[i]->pos(), frame_cur_->pose());
        } else if (seed == Seed::ConstantVelocity || seed == Seed::Rotation) {
            if (seed == Seed::ConstantVelocity && !prediction) {
                flow.failure = "missing_optimized_history";
                continue;
            }
            const Vector3d ray = seed == Seed::Rotation
                                    ? Vector3d(rotation * camera_->pixel2cam(rectified[i]))
                                    : camera_->world2cam(mappoint_matched_[i]->pos(), prediction->pose);
            if (!(ray.allFinite() && ray.z() > 1e-6)) {
                flow.failure = "invalid_projection";
                continue;
            }
            pixel = camera_->cam2pixel(ray);
        }
        if (seed != Seed::Visual) camera_->distortPoint(pixel);
        flow.initial = pixel;
        if (seed != Seed::Ins && !finitePixel(pixel)) {
            flow.failure = "invalid_projection";
            continue;
        }
        active.push_back(i);
        input.push_back(previous[i]);
        initial.push_back(pixel);
    }
    if (active.empty()) return out;
    auto lk = seed == Seed::Ins ? optical_flow_map_ :
              seed == Seed::Visual ? map_unseeded_ : map_seeded_deep_;
    cv::cuda::GpuMat source(input), matched(initial), forward, backward, reverse;
    lk->calc(image_pre_gpu_, image_cur_gpu_, source, matched, forward);
    if (seed != Seed::Visual) reverse = source;
    lk->calc(image_cur_gpu_, image_pre_gpu_, matched, reverse, backward);
    vector<cv::Point2f> target, returned;
    vector<uint8_t> fwd, rev;
    matched.download(target);
    reverse.download(returned);
    forward.download(fwd);
    backward.download(rev);
    for (size_t j = 0; j < active.size(); ++j) {
        auto &v = out.flows[active[j]];
        v.attempted = true;
        v.tracked = target[j];
        v.reverse = returned[j];
        v.forward = fwd[j];
        v.backward = rev[j];
        v.border = !isOnBorder(v.tracked) && (seed == Seed::Ins || finitePixel(v.tracked));
        v.fb = ptsDistance(input[j], returned[j]);
    }
    out.calls = 2;
    out.ms = clock.costInMillisecond();
    return out;
}

void Tracking::evaluateMapPatches(MapBatch &batch, const vector<cv::Point2f> &previous) const {
    const auto &first = frame_pre_->image(), &second = frame_cur_->image();
    constexpr int size = 9, radius = size / 2 + 1;
    const auto valid = [radius](cv::Point2f p, const cv::Mat &image) {
        return p.x >= radius && p.y >= radius && p.x < image.cols - radius && p.y < image.rows - radius;
    };
    cv::Mat a, b;
    for (size_t i = 0; i < batch.flows.size(); ++i) {
        auto &f = batch.flows[i];
        if (!f.forward || !valid(previous[i],first) || !valid(f.tracked,second)) continue;
        cv::getRectSubPix(first,{size,size},previous[i],a,CV_32F);
        cv::getRectSubPix(second,{size,size},f.tracked,b,CV_32F);
        const float *x = a.ptr<float>(), *y = b.ptr<float>();
        double sx{},sy{},xx{},yy{},xy{},l1{};
        for (int j = 0; j < size*size; ++j) {
            sx+=x[j]; sy+=y[j]; xx+=x[j]*x[j]; yy+=y[j]*y[j]; xy+=x[j]*y[j];
        }
        f.samples = size*size;
        f.texture = std::sqrt(std::max(0., xx/f.samples - std::pow(sx/f.samples,2)));
        const double norm = std::sqrt(std::max(0.,xx-sx*sx/f.samples)*std::max(0.,yy-sy*sy/f.samples));
        f.zncc = norm > 1e-8 ? std::clamp((xy-sx*sy/f.samples)/norm, -1., 1.) : -1.;
        const double bias = (sx-sy)/f.samples;
        for (int j = 0; j < f.samples; ++j) l1 += std::abs(x[j]-y[j]-bias);
        f.photo = l1/(255*f.samples);
    }
}

Tracking::MapGeometry Tracking::scoreMapGeometry(std::array<MapBatch, 4> &batches,
                                                 const vector<cv::Point2f> &previous, const vector<int> &eligible) {
    MapGeometry model;
    if (eligible.empty()) return model;
    vector<cv::Point2f> a,b;
    for (size_t i = 0; i < previous.size(); ++i) {
        const MapFlow *best = nullptr;
        for (int k : eligible) {
            const auto &v = batches[k].flows[i];
            if (v.flowValid() && v.patchValid() && (!best || v.score() < best->score())) best = &v;
        }
        if (best) {
            a.push_back(previous[i]);
            b.push_back(best->tracked);
        }
    }
    model.support = a.size();
    if (a.size() < 20) return model;
    if (coveredCells(a,camera_->size()) < 6 || coveredCells(b,camera_->size()) < 6) {
        model.reason = "limited_coverage";
        return model;
    }
    camera_->undistortPoints(a);
    camera_->undistortPoints(b);
    vector<uint8_t> fm_mask, homography_mask;
    const cv::Mat f = cv::findFundamentalMat(a,b,cv::FM_RANSAC,1.5,.99,500,fm_mask);
    const int inliers = std::count(fm_mask.begin(),fm_mask.end(),1);
    if (f.rows != 3 || f.cols != 3 || !cv::checkRange(f) || inliers < 16 || inliers < .65*a.size()) {
        model.reason = "weak_fundamental";
        return model;
    }
    vector<cv::Point2f> fa, fb;
    for (size_t i = 0; i < a.size(); ++i) if (fm_mask[i]) {
        fa.push_back(a[i]);
        fb.push_back(b[i]);
    }
    if (coveredCells(fa,camera_->size()) < 6 || coveredCells(fb,camera_->size()) < 6) {
        model.reason = "limited_inlier_coverage";
        return model;
    }
    cv::findHomography(fa,fb,cv::RANSAC,2.,homography_mask,300,.99);
    if (std::count(homography_mask.begin(),homography_mask.end(),1) >= .85*inliers) {
        model.reason = "homography_dominant";
        return model;
    }
    model.reason = "usable";
    model.fundamental = f;
    const cv::Matx33d ff = f;
    auto corrected = previous;
    camera_->undistortPoints(corrected);
    for (int k : eligible) {
        auto &flows = batches[k].flows;
        vector<cv::Point2f> points;
        vector<size_t> ids;
        for (size_t i = 0; i < flows.size(); ++i) if (flows[i].flowValid() && finitePixel(flows[i].tracked)) {
            points.push_back(flows[i].tracked);
            ids.push_back(i);
        }
        if (!points.empty()) camera_->undistortPoints(points);
        for (size_t j = 0; j < ids.size(); ++j) {
            auto &v = flows[ids[j]];
            v.epipolar = sampsonPixels(ff,corrected[ids[j]],points[j]);
            v.geometry = v.epipolar <= 2.;
        }
    }
    return model;
}

void Tracking::experimentMapTracking(const vector<cv::Point2f> &previous, const vector<cv::Point2f> &rectified,
                                     const MapBatch *original, bool shadow, bool detail, bool audit,
                                     vector<cv::Point2f> &matched, vector<uint8_t> &status, vector<uint8_t> &reverse_status,
                                     vector<cv::Point2f> &reverse) {
    const size_t n = previous.size();
    const auto mode = map_mode_;
    const std::array<const char *,4> source{"ins_pose","unseeded","optimized_constant_velocity","rotation_only"};
    vector<size_t> all(n);
    std::iota(all.begin(),all.end(),0);
    const auto prediction = shadow || mode == MapMode::ConstantVelocity || mode == MapMode::Multi
                                ? predictFromOptimizedFrames() : std::nullopt;
    std::array<MapBatch,4> batches;
    for (auto &v : batches) v.flows.resize(n);
    if (original) batches[0] = *original;
    else if (mode == MapMode::Fallback || mode == MapMode::Multi)
        batches[0] = runMapFlow(Seed::Ins,previous,rectified,all,prediction);
    if (shadow || mode == MapMode::Visual || mode == MapMode::Multi ||
        (mode == MapMode::ConstantVelocity && !prediction))
        batches[1] = runMapFlow(Seed::Visual,previous,rectified,all,prediction);
    if (shadow || mode == MapMode::ConstantVelocity || mode == MapMode::Multi)
        batches[2] = runMapFlow(Seed::ConstantVelocity,previous,rectified,all,prediction);
    if (shadow || mode == MapMode::Rotation || mode == MapMode::Multi)
        batches[3] = runMapFlow(Seed::Rotation,previous,rectified,all,prediction);

    const auto acceptable = [](const MapFlow &f) { return f.flowValid() && f.patchValid(); };
    const auto markQuality = [&](MapBatch &v, bool include_time) {
        TimeCost elapsed;
        evaluateMapPatches(v,previous);
        if (include_time) v.ms += elapsed.costInMillisecond();
    };
    if (audit || mode == MapMode::Fallback || mode == MapMode::Multi)
        for (size_t j = 0; j < batches.size(); ++j)
            markQuality(batches[j], !original || j != 0);
    int mismatch = 0;
    double max_difference = 0.;
    if (shadow && original) {
        const auto again = runMapFlow(Seed::Ins,previous,rectified,all,prediction);
        for (size_t i = 0; i < n; ++i) {
            const auto &a = original->flows[i], &b = again.flows[i];
            mismatch += a.forward != b.forward || a.backward != b.backward || a.flowValid() != b.flowValid();
            max_difference = std::max(max_difference,a.forward && b.forward ? cv::norm(a.tracked-b.tracked) : 0.);
            max_difference = std::max(max_difference,a.backward && b.backward ? cv::norm(a.reverse-b.reverse) : 0.);
            max_difference = std::max(max_difference,finitePixel(a.initial) && finitePixel(b.initial)
                                                      ? cv::norm(a.initial-b.initial) : 0.);
        }
    }
    const double t = frame_cur_->stamp() - frame_cur_->timeDelay();
    const double pre_t = frame_pre_->stamp() - frame_pre_->timeDelay();
    const auto emit = [&](MapMode group, std::array<MapBatch,4> &runs, const vector<int> &active,
                          const MapGeometry &geometry, int calls, double elapsed, const vector<int> &selected) {
        if (!audit) return;
        const char label = static_cast<char>('A'+static_cast<int>(group));
        const char *origin = shadow && group != MapMode::Ins ? "shadow_cuda" : "adopted_cuda";
        int fwd{},rev{},fb{},outside{},bad_photo{},geom{},tested{},accepted{},fallback{};
        std::array<int,4> count{};
        vector<cv::Point2f> visible;
        for (size_t i = 0; i < n; ++i) {
            const int chosen=selected[i], representative=chosen<0 ? active.front() : chosen;
            const auto &r=runs[representative].flows[i];
            fwd+=r.forward; rev+=r.backward; fb+=r.forward && r.backward && r.fb<.5;
            outside+=r.attempted && r.forward && !r.border;
            bad_photo+=r.flowValid() && !r.patchValid();
            geom+=r.geometry==1; tested+=r.geometry>=0;
            if (chosen>=0) { ++accepted; ++count[chosen]; visible.push_back(r.tracked); }
            const bool used=(group==MapMode::Fallback && chosen==1) ||
                            (group==MapMode::ConstantVelocity && chosen==1);
            fallback+=used;
            if (!detail) continue;
            const auto world=mappoint_matched_[i]->pos();
            double translation_shift=NAN;
            if (group==MapMode::Ins) {
                Pose fixed_center{frame_cur_->pose().R,frame_pre_->pose().t};
                const auto p=camera_->world2cam(world,fixed_center);
                if (p.allFinite() && p.z()>1e-6 && finitePixel(r.initial)) {
                    auto pixel=camera_->cam2pixel(p);
                    camera_->distortPoint(pixel);
                    if (finitePixel(pixel)) translation_shift=cv::norm(r.initial-pixel);
                }
            }
            for (int k : active) {
                const auto &v=runs[k].flows[i];
                const char *reason=chosen==k ? "accepted" : !v.attempted ? v.failure :
                    !v.forward ? "forward" : !v.backward ? "reverse" : !v.border ? "border" :
                    !(v.fb<.5) ? "forward_backward" : !v.patchValid() ? "photometric" :
                    v.geometry==0 ? "epipolar" : "other_candidate";
                const auto ref=mappoint_matched_[i]->referenceFrame();
                map_detail_ << frame_cur_->id() << ',' << frame_pre_->id() << ',' << t << ',' << pre_t << ','
                            << frame_cur_->stamp() << ',' << mappoint_matched_[i]->id() << ',';
                if (ref) map_detail_ << ref->id();
                map_detail_ << ',' << label << ',' << origin << ',' << source[k] << ',' << i << ','
                            << previous[i].x << ',' << previous[i].y << ',' << v.initial.x << ',' << v.initial.y << ','
                            << v.tracked.x << ',' << v.tracked.y << ',' << v.reverse.x << ',' << v.reverse.y << ','
                            << (v.forward ? cv::norm(v.tracked-v.initial) : NAN) << ','
                            << v.forward << ',' << v.backward << ',' << v.border << ',' << v.fb << ','
                            << v.zncc << ',' << v.photo << ',' << v.samples << ',' << v.texture << ',' << v.epipolar << ','
                            << v.geometry << ',' << used << ',' << (chosen < 0 ? "" : source[chosen]) << ','
                            << (chosen==k) << ',' << reason << ',' << runs[k].ms << ','
                            << world.x() << ',' << world.y() << ',' << world.z() << ',' << translation_shift << '\n';
            }
        }
        map_summary_ << frame_cur_->id() << ',' << frame_pre_->id() << ',' << t << ',' << pre_t << ','
                     << label << ',' << origin << ',' << n << ',' << fwd << ',' << rev << ',' << fb << ','
                     << outside << ',' << bad_photo << ',' << geom << ',' << tested << ',' << geometry.reason << ','
                     << geometry.support << ',' << accepted << ',' << (n-accepted) << ',' << fallback << ','
                     << count[0] << ',' << count[1] << ',' << count[2] << ',' << count[3] << ','
                     << coveredCells(visible,camera_->size())/16. << ',' << elapsed << ',' << calls << ',';
        if (prediction && (group==MapMode::ConstantVelocity || group==MapMode::Multi)) {
            map_summary_ << prediction->older_id << ',' << prediction->recent_id << ',' << prediction->older_time << ','
                         << prediction->recent_time << ',' << prediction->ratio;
        } else map_summary_ << ",,,,";
        map_summary_ << ',';
        if (shadow && group==MapMode::Ins) map_summary_ << mismatch << ',' << max_difference;
        else map_summary_ << ',';
        map_summary_ << '\n';
    };
    const auto adopt = [&](const std::array<MapBatch,4> &runs, const vector<int> &selected) {
        if (original || n==0) return;
        status.assign(n,0);
        reverse_status.assign(n,0);
        matched = previous;
        reverse = previous;
        for (size_t i=0;i<n;++i) if (selected[i]>=0) {
            const auto &f=runs[selected[i]].flows[i];
            matched[i]=f.tracked;
            reverse[i]=f.reverse;
            status[i]=f.forward;
            reverse_status[i]=f.backward;
        }
    };
    auto model = MapGeometry{};
    if (shadow || mode == MapMode::Multi) {
        TimeCost geometry_time;
        model = scoreMapGeometry(batches,previous,{0,1,2,3});
        const double geometry_ms = geometry_time.costInMillisecond();
        vector<int> chosen(n,-1);
        for (size_t i=0;i<n;++i) {
            // Test unseeded first for ties; the score never references prediction distance.
            for (int k : {1,3,2,0}) {
                const auto &f=batches[k].flows[i];
                if (!acceptable(f) || f.geometry==0) continue;
                if (chosen[i]<0 || f.score()<batches[chosen[i]].flows[i].score()) chosen[i]=k;
            }
        }
        const double ms=std::accumulate(batches.begin(),batches.end(),geometry_ms,
                                        [](double a,const auto &b){return a+b.ms;});
        const int calls=std::accumulate(batches.begin(),batches.end(),0,[](int a,const auto &b){return a+b.calls;});
        emit(MapMode::Multi,batches,{0,1,2,3},model,calls,ms,chosen);
        if (mode==MapMode::Multi) adopt(batches,chosen);
    }
    if (shadow || mode == MapMode::Fallback) {
        const auto valid=std::count_if(batches[0].flows.begin(),batches[0].flows.end(),acceptable);
        const bool rerun_all=valid < map_fallback_ratio_*n;
        vector<size_t> retry;
        for (size_t i=0;i<n;++i) if (rerun_all || !acceptable(batches[0].flows[i])) retry.push_back(i);
        std::array<MapBatch,4> pair;
        pair[0]=batches[0];
        for (auto &v:pair[0].flows) { v.geometry=-1; v.epipolar=NAN; }
        pair[1]=runMapFlow(Seed::Visual,previous,rectified,retry,prediction);
        markQuality(pair[1],true);
        TimeCost geometry_time;
        const auto geom=scoreMapGeometry(pair,previous,{0,1});
        vector<int> chosen(n,-1);
        for (size_t i=0;i<n;++i) {
            const auto &a=pair[0].flows[i], &b=pair[1].flows[i];
            if (acceptable(a) && a.geometry!=0) chosen[i]=0;
            if (acceptable(b) && b.geometry!=0 && (chosen[i]<0 || b.score()+.04<a.score())) chosen[i]=1;
        }
        emit(MapMode::Fallback,pair,{0,1},geom,pair[0].calls+pair[1].calls,
             pair[0].ms+pair[1].ms+geometry_time.costInMillisecond(),chosen);
        if (mode==MapMode::Fallback) adopt(pair,chosen);
    }
    for (int k=0;k<4;++k) if (shadow || static_cast<int>(mode)==k) {
        const auto group=static_cast<MapMode>(k);
        const int active=k==2 && !prediction ? 1 : k;
        vector<int> chosen(n,-1);
        for (size_t i=0;i<n;++i) if (batches[active].flows[i].flowValid()) chosen[i]=active;
        auto geometry=model;
        if (!shadow && audit) geometry=scoreMapGeometry(batches,previous,{active});
        emit(group,batches,active==k ? vector<int>{k}:vector<int>{k,active},geometry,
             batches[active].calls,batches[active].ms,chosen);
        if (!shadow) adopt(batches,chosen);
    }
}



void Tracking::configurePyramidFactorial(const YAML::Node &visual, const string &outputpath) {
    if (!visual["map_point_factorial_seed"]) return;
    const auto seed = visual["map_point_factorial_seed"].as<string>();
    const int level = visual["map_point_factorial_max_level"].as<int>(1);
    pyramid_shadow_ = visual["map_point_factorial_shadow_all"].as<bool>(false);
    const bool audit = visual["map_point_factorial_audit"].as<bool>(false) || pyramid_shadow_;
    const int method = seed == "ins" ? 0 : seed == "fixed_center" ? 1 : seed == "none" ? 2 : -1;
    if (method < 0 || (level != 1 && level != 3) || track_aiding_source_ != AIDING_INS ||
        map_mode_ != MapMode::Ins || map_audit_ || (pyramid_shadow_ && (method != 0 || level != 1 || map_focus_.empty()))) {
        throw std::invalid_argument("Invalid map-point seed/level or factorial shadow configuration");
    }
    pyramid_group_ = method * 2 + (level == 3);
    for (int i = 0; i < 6; ++i) {
        if (!pyramid_shadow_ && (i != pyramid_group_ || i == 0)) continue;
        pyramid_lk_[i] = cv::cuda::SparsePyrLKOpticalFlow::create(
            {21, 21}, i % 2 ? 3 : 1, TRACK_MAX_ITERATION, i < 4);
    }
    if (!audit) return;
    pyramid_detail_.open(outputpath + "/map_point_pyramid_factorial_raw.csv");
    pyramid_summary_.open(outputpath + "/map_point_pyramid_factorial_frame.csv");
    if (!pyramid_detail_ || !pyramid_summary_) throw std::runtime_error("Cannot open map-point factorial logs");
    pyramid_detail_ << "frame_id,previous_frame_id,sensor_time,previous_sensor_time,state_time,landmark_id,reference_frame_id,"
        "point_order,experiment_group,origin,seed_mode,max_level,previous_pixel_x,previous_pixel_y,initial_pixel_x,"
        "initial_pixel_y,ins_x,ins_y,fixed_x,fixed_y,ins_fixed_seed_px,ins_center_x,ins_center_y,ins_center_z,"
        "previous_center_x,previous_center_y,previous_center_z,center_delta_x,center_delta_y,center_delta_z,"
        "current_rotation_xyzw,map_point_world_x,map_point_world_y,map_point_world_z,forward_status,reverse_status,"
        "forward_pixel_x,forward_pixel_y,reverse_pixel_x,reverse_pixel_y,forward_backward_error,border_valid,accepted,"
        "reject_reason,seed_shift,patch_zncc,photometric_error,patch_texture_std,patch_samples,grid_previous,grid_forward\n"
        << std::setprecision(17);
    pyramid_summary_ << "frame_id,previous_frame_id,sensor_time,experiment_group,origin,input,forward,reverse,fb_pass,"
        "outside,accepted,rejected,grid_coverage,seed_ms,upload_ms,forward_ms,reverse_ms,download_ms,tracking_time_ms,"
        "cuda_calls,a1_status_errors,a1_max_seed_px,a1_max_forward_px,a1_max_reverse_px\n" << std::setprecision(17);
}

Tracking::PyramidFrame Tracking::capturePyramidFrame() const {
    PyramidFrame frame;
    frame.current = frame_cur_->pose();
    frame.previous_center = frame_pre_->pose().t;
    frame.world.reserve(mappoint_matched_.size());
    for (const auto &point : mappoint_matched_) frame.world.push_back(point->pos());
    return frame;
}

Tracking::MapBatch Tracking::runPyramidFlow(int group, const vector<cv::Point2f> &previous,
                                           const PyramidFrame &frame, PyramidTiming &timing) {
    TimeCost timer, seed_time;
    MapBatch batch;
    batch.flows.resize(previous.size());
    auto predicted = previous;
    if (group < 4) {
        Pose pose = frame.current;
        // Pose is T_wc. Camera::world2cam evaluates R_wc^T * (p_w - t_wc).
        if (group >= 2) pose.t = frame.previous_center;
        for (size_t i = 0; i < previous.size(); ++i)
            predicted[i] = camera_->world2pixel(frame.world[i], pose);
        camera_->distortPoints(predicted);
    }
    timing.seed = seed_time.costInMillisecond();
    if (previous.empty()) return batch;

    TimeCost upload;
    cv::cuda::GpuMat start(previous), matched(predicted), forward, backward, returned;
    timing.upload = upload.costInMillisecond();
    TimeCost forward_time;
    pyramid_lk_[group]->calc(image_pre_gpu_, image_cur_gpu_, start, matched, forward);
    timing.forward = forward_time.costInMillisecond();
    if (group < 4) returned = start;
    TimeCost reverse_time;
    pyramid_lk_[group]->calc(image_cur_gpu_, image_pre_gpu_, matched, returned, backward);
    timing.reverse = reverse_time.costInMillisecond();
    TimeCost download;
    vector<cv::Point2f> target, reversed;
    vector<uint8_t> fwd, rev;
    matched.download(target);
    returned.download(reversed);
    forward.download(fwd);
    backward.download(rev);
    timing.download = download.costInMillisecond();
    batch.ms = timer.costInMillisecond();
    batch.calls = 2;
    for (size_t i = 0; i < previous.size(); ++i) {
        auto &flow = batch.flows[i];
        flow.initial = predicted[i];
        flow.tracked = target[i];
        flow.reverse = reversed[i];
        flow.attempted = true;
        flow.forward = fwd[i];
        flow.backward = rev[i];
        flow.border = !isOnBorder(flow.tracked);
        flow.fb = cv::norm(previous[i] - reversed[i]);
    }
    return batch;
}

void Tracking::recordPyramidFlow(int group, const vector<cv::Point2f> &previous, const PyramidFrame &frame,
                                  MapBatch &batch, const PyramidTiming &timing, const MapBatch *original) {
    if (!pyramid_summary_.is_open()) return;
    constexpr const char *groups[]{"A1", "A3", "T1", "T3", "N1", "N3"};
    constexpr const char *seeds[]{"ins","fixed_center","none"};
    const char *origin = group && pyramid_group_ == 0 ? "shadow_cuda" : "adopted_cuda";
    const auto now = frame_cur_->stamp() - frame_cur_->timeDelay();
    const auto before = frame_pre_->stamp() - frame_pre_->timeDelay();
    const auto grid_size = camera_->size();
    size_t fwd{}, rev{}, fb{}, outside{}, errors{};
    double seed_error{}, forward_error{}, reverse_error{};
    vector<cv::Point2f> accepted;
    const bool detail = mapTrackingInFocus();
    if (detail) evaluateMapPatches(batch, previous);
    Pose fixed = frame.current;
    fixed.t = frame.previous_center;
    const auto delta = frame.current.t - fixed.t;
    const Quaterniond rotation(frame.current.R);
    const auto compatible = [](const cv::Point2f &a, const cv::Point2f &b) {
        if (finitePixel(a) && finitePixel(b)) return cv::norm(a-b);
        return ((std::isnan(a.x) && std::isnan(b.x)) || a.x == b.x) &&
               ((std::isnan(a.y) && std::isnan(b.y)) || a.y == b.y) ? 0. : INFINITY;
    };
    for (size_t i = 0; i < batch.flows.size(); ++i) {
        const auto &v = batch.flows[i];
        const bool good = v.flowValid();
        fwd += v.forward;
        rev += v.backward;
        fb += v.forward && v.backward && v.fb < .5;
        outside += v.forward && !v.border;
        if (good && finitePixel(v.tracked)) accepted.push_back(v.tracked);
        if (original) {
            const auto &a = original->flows[i];
            errors += a.forward != v.forward || a.backward != v.backward || a.border != v.border ||
                      a.flowValid() != good;
            seed_error = std::max(seed_error, compatible(v.initial, a.initial));
            if (a.forward && v.forward) forward_error = std::max(forward_error, compatible(v.tracked, a.tracked));
            if (a.backward && v.backward) reverse_error = std::max(reverse_error, compatible(v.reverse, a.reverse));
        }
        if (!detail) continue;
        auto ins = camera_->world2pixel(frame.world[i], frame.current);
        auto prior = camera_->world2pixel(frame.world[i], fixed);
        camera_->distortPoint(ins);
        camera_->distortPoint(prior);
        const auto ref = mappoint_matched_[i]->referenceFrame();
        const char *reason = good ? "accepted" : !v.forward ? "forward" : !v.backward ? "reverse" :
            !v.border ? "border" : "forward_backward";
        pyramid_detail_ << frame_cur_->id() << ',' << frame_pre_->id() << ',' << now << ',' << before << ','
            << frame_cur_->stamp() << ',' << mappoint_matched_[i]->id() << ',';
        if (ref) pyramid_detail_ << ref->id();
        pyramid_detail_ << ',' << i << ',' << groups[group] << ',' << origin << ',' << seeds[group/2] << ','
            << (group % 2 ? 3 : 1) << ',' << previous[i].x << ',' << previous[i].y << ',' << v.initial.x << ','
            << v.initial.y << ',' << ins.x << ',' << ins.y << ',' << prior.x << ',' << prior.y << ','
            << cv::norm(ins-prior) << ',' << frame.current.t.x() << ',' << frame.current.t.y() << ','
            << frame.current.t.z() << ',' << fixed.t.x() << ',' << fixed.t.y() << ',' << fixed.t.z() << ','
            << delta.x() << ',' << delta.y() << ',' << delta.z() << ',' << rotation.x() << ' ' << rotation.y() << ' '
            << rotation.z() << ' ' << rotation.w() << ',' << frame.world[i].x() << ',' << frame.world[i].y() << ','
            << frame.world[i].z() << ',' << v.forward << ',' << v.backward << ',' << v.tracked.x << ',' << v.tracked.y
            << ',' << v.reverse.x << ',' << v.reverse.y << ',' << v.fb << ',' << v.border << ',' << good << ','
            << reason << ',' << (v.forward ? cv::norm(v.initial-v.tracked) : NAN) << ',' << v.zncc << ',' << v.photo
            << ',' << v.texture << ',' << v.samples << ',' << gridCell(previous[i],grid_size) << ',';
        if (v.forward && v.border && finitePixel(v.tracked)) pyramid_detail_ << gridCell(v.tracked,grid_size);
        pyramid_detail_ << '\n';
    }
    const auto count = std::count_if(batch.flows.begin(), batch.flows.end(), [](const auto &v){ return v.flowValid(); });
    pyramid_summary_ << frame_cur_->id() << ',' << frame_pre_->id() << ',' << now << ',' << groups[group] << ','
        << origin << ',' << previous.size() << ',' << fwd << ',' << rev << ',' << fb << ',' << outside << ','
        << count << ',' << (previous.size() - count) << ',' << coveredCells(accepted, grid_size)/16. << ','
        << timing.seed << ',' << timing.upload << ',' << timing.forward << ',' << timing.reverse << ','
        << timing.download << ',' << batch.ms << ',' << batch.calls << ',';
    if (original) {
        pyramid_summary_ << errors << ',' << seed_error << ',' << forward_error << ',' << reverse_error;
        if (errors || seed_error > 1e-5 || forward_error > 1e-5 || reverse_error > 1e-5)
            throw std::runtime_error("Factorial A1 differs from original map-point tracking on identical ordered input");
    } else pyramid_summary_ << ",,,";
    pyramid_summary_ << '\n';
}


bool Tracking::trackMappoint() {
    const bool factorial = pyramid_group_ >= 0;
    const bool baseline = factorial ? pyramid_group_ == 0 : map_mode_ == MapMode::Ins;
    const bool factorial_audit = pyramid_summary_.is_open();
    const bool factorial_compare = pyramid_shadow_ && mapTrackingInFocus();
    PyramidTiming timing;
    std::optional<TimeCost> step_time;
    if (factorial_audit && baseline) step_time.emplace();
    const bool focus = (map_audit_ || map_shadow_) && mapTrackingInFocus();
    const bool shadow = map_shadow_ && focus;
    if (map_shadow_ || map_mode_ == MapMode::ConstantVelocity || map_mode_ == MapMode::Multi) {
        observed_ins_poses_.emplace_back(frame_cur_->id(), frame_cur_->pose());
        if (observed_ins_poses_.size() > 128) observed_ins_poses_.pop_front();
    }

    // 上一帧中的路标点
    mappoint_matched_.clear();
    vector<cv::Point2f> pts2d_map, pts2d_matched, pts2d_map_undis;
    vector<MapPointType> mappoint_type;
    auto features = frame_pre_->features();
    auto dt       = frame_cur_->stamp() - frame_pre_->stamp();
    for (auto &feature : features) {
        auto mappoint = feature.second->getMapPoint();
        if (mappoint && !mappoint->isOutlier()) {
            mappoint_matched_.push_back(mappoint);
            pts2d_map_undis.push_back(feature.second->keyPoint());
            pts2d_map.push_back(feature.second->distortedKeyPoint());
            mappoint_type.push_back(mappoint->mapPointType());

            if (!baseline) continue;
            if (track_aiding_source_ == AIDING_VEL) {
                const auto &feat = feature.second;
                const Vector2d velocity = feat->velocityInPixel().head<2>();
                pts2d_matched.emplace_back(predictUndistortedPixel(*camera_, feat->keyPoint(), velocity, dt));
            } else {
                // INS预测的特征点
                auto pixel = camera_->world2pixel(mappoint->pos(), frame_cur_->pose());
                pts2d_matched.emplace_back(pixel);
            }
        }
    }
    if (pts2d_map.empty()) {
        if (factorial_audit) {
            const auto frame = capturePyramidFrame();
            MapBatch empty;
            recordPyramidFlow(pyramid_group_, pts2d_map, frame, empty, timing, factorial_compare ? &empty : nullptr);
            if (factorial_compare)
                for (int i = 1; i < 6; ++i) recordPyramidFlow(i, pts2d_map, frame, empty, timing);
        }
        if (map_audit_) {
            vector<uint8_t> empty_status;
            vector<cv::Point2f> empty_pixels;
            experimentMapTracking(pts2d_map, pts2d_map_undis, nullptr, shadow, focus, true,
                                  pts2d_matched, empty_status, empty_status, empty_pixels);
        }
        LOGE << "No feature with mappoint in previous frame";
        return false;
    }

    vector<uint8_t> status, status_reverse;
    vector<cv::Point2f> pts2d_reverse;
    if (baseline) {
        // 预测的特征点像素坐标添加畸变, 用于跟踪
        camera_->distortPoints(pts2d_matched);
        vector<cv::Point2f> initial;
        if (step_time) timing.seed = step_time->costInMillisecond();
        if (map_audit_ || shadow || factorial_audit) initial = pts2d_matched;
        std::optional<TimeCost> baseline_time;
        if (map_audit_ || shadow || factorial_audit) baseline_time.emplace();

        if (step_time) step_time->restart();
        pts2d_reverse = pts2d_map;
        cv::cuda::GpuMat pts2d_reverse_gpu(pts2d_reverse), pts2d_matched_gpu(pts2d_matched);
        cv::cuda::GpuMat status_gpu, status_reverse_gpu;
        if (step_time) {
            timing.upload = step_time->costInMillisecond();
            step_time->restart();
        }

        optical_flow_map_->calc(image_pre_gpu_, image_cur_gpu_, pts2d_reverse_gpu, pts2d_matched_gpu, status_gpu);
        if (step_time) {
            timing.forward = step_time->costInMillisecond();
            step_time->restart();
        }
        optical_flow_map_->calc(image_cur_gpu_, image_pre_gpu_, pts2d_matched_gpu, pts2d_reverse_gpu, status_reverse_gpu);
        if (step_time) {
            timing.reverse = step_time->costInMillisecond();
            step_time->restart();
        }

        pts2d_reverse_gpu.download(pts2d_reverse);
        pts2d_matched_gpu.download(pts2d_matched);
        status_gpu.download(status);
        status_reverse_gpu.download(status_reverse);
        if (baseline_time) {
            MapBatch original;
            original.calls = 2;
            original.ms = baseline_time->costInMillisecond();
            if (step_time) {
                timing.download = step_time->costInMillisecond();
                original.ms += timing.seed;
            }
            original.flows.resize(pts2d_map.size());
            for (size_t i = 0; i < pts2d_map.size(); ++i) {
                auto &flow = original.flows[i];
                if (!initial.empty()) flow.initial = initial[i];
                flow.tracked = pts2d_matched[i];
                flow.reverse = pts2d_reverse[i];
                flow.attempted = true;
                flow.forward = status[i];
                flow.backward = status_reverse[i];
                flow.border = !isOnBorder(flow.tracked);
                flow.fb = ptsDistance(pts2d_reverse[i], pts2d_map[i]);
            }
            if (factorial_audit) {
                const auto frame = capturePyramidFrame();
                if (factorial_compare) {
                    for (int i = 0; i < 6; ++i) {
                        PyramidTiming replay_timing;
                        auto replay = runPyramidFlow(i, pts2d_map, frame, replay_timing);
                        recordPyramidFlow(i, pts2d_map, frame, replay, replay_timing, i == 0 ? &original : nullptr);
                    }
                } else {
                    recordPyramidFlow(0, pts2d_map, frame, original, timing);
                }
            } else {
                experimentMapTracking(pts2d_map, pts2d_map_undis, &original, shadow, focus, map_audit_,
                                      pts2d_matched, status, status_reverse, pts2d_reverse);
            }
        }
    } else if (factorial) {
        const auto frame = capturePyramidFrame();
        auto batch = runPyramidFlow(pyramid_group_, pts2d_map, frame, timing);
        recordPyramidFlow(pyramid_group_, pts2d_map, frame, batch, timing);
        for (const auto &flow : batch.flows) {
            pts2d_matched.push_back(flow.tracked);
            pts2d_reverse.push_back(flow.reverse);
            status.push_back(flow.forward);
            status_reverse.push_back(flow.backward);
        }
    } else {
        experimentMapTracking(pts2d_map, pts2d_map_undis, nullptr, false, focus, map_audit_,
                              pts2d_matched, status, status_reverse, pts2d_reverse);
    }

    // // 正向光流
    // cv::calcOpticalFlowPyrLK(frame_pre_->image(), frame_cur_->image(), pts2d_map, pts2d_matched, status, error,
    //                          cv::Size(21, 21), TRACK_PYRAMID_LEVEL,
    //                          cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
    //                          cv::OPTFLOW_USE_INITIAL_FLOW);
    // // 反向光流
    // cv::calcOpticalFlowPyrLK(frame_cur_->image(), frame_pre_->image(), pts2d_matched, pts2d_reverse, status_reverse,
    //                          error, cv::Size(21, 21), TRACK_PYRAMID_LEVEL,
    //                          cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
    //                          cv::OPTFLOW_USE_INITIAL_FLOW);

    std::vector<VisualFeature::FlowAudit> flow_audit;
    if (audit_history_) flow_audit.resize(status.size());
    // 跟踪失败的
    for (size_t k = 0; k < status.size(); k++) {
        if (audit_history_) flow_audit[k] = {status[k], status_reverse[k], ptsDistance(pts2d_reverse[k], pts2d_map[k]),
                                             frame_pre_->stamp(), frame_cur_->stamp()};
        if (status[k] && status_reverse[k] && !isOnBorder(pts2d_matched[k]) &&
            (ptsDistance(pts2d_reverse[k], pts2d_map[k]) < 0.5)) {
            status[k] = 1;
        } else {
            status[k] = 0;
        }
    }
    if (audit_history_) reduceVector(flow_audit, status);
    reduceVector(pts2d_map, status);
    reduceVector(pts2d_matched, status);
    reduceVector(mappoint_matched_, status);
    reduceVector(mappoint_type, status);
    reduceVector(pts2d_map_undis, status);

    if (pts2d_matched.empty()) {
        LOGE << "Track previous with mappoint failed at " << Logging::doubleData(frame_cur_->stamp());
        // 清除上一帧的跟踪
        if (show_tracking_) {
            visual_drawer_->updateTrackedMapPoints({}, {}, {});
        }
        return false;
    }

    // 匹配后的点, 需要重新矫正畸变
    auto pts2d_matched_undis = pts2d_matched;
    camera_->undistortPoints(pts2d_matched_undis);

    // 匹配的3D-2D
    frame_cur_->clearFeatures();
    tracked_mappoint_.clear();
    size_t tracking_only_matches = 0;
    for (size_t k = 0; k < pts2d_matched_undis.size(); k++) {
        auto mappoint = mappoint_matched_[k];

        // 将3D-2D匹配到的landmarks指向到当前帧
        auto velocity = (camera_->pixel2cam(pts2d_matched_undis[k]) - camera_->pixel2cam(pts2d_map_undis[k])) / dt;
        auto feature  = VisualFeature::createFeature(frame_cur_, {velocity.x(), velocity.y()}, pts2d_matched_undis[k],
                                                     pts2d_matched[k], VisualFeature::FEATURE_MATCHED);
        if (audit_history_) feature->recordFlow(flow_audit[k]);
        mappoint->addObservation(feature);
        feature->addMapPoint(mappoint);
        frame_cur_->addFeature(mappoint->id(), feature);

        // 用于更新使用次数
        tracked_mappoint_.push_back(mappoint);
        tracking_only_matches += mappoint->isTrackingOnly();
    }
    if (tracking_only_matches > 0) {
        LOG_EVERY_N_SEC(INFO, 5) << "Tracking-only landmarks matched: " << tracking_only_matches;
    }

    // 路标点跟踪情况
    if (show_tracking_) {
        visual_drawer_->updateTrackedMapPoints(pts2d_map, pts2d_matched, mappoint_type);
    }

    // LOGI << "Track " << tracked_mappoint_.size() << " map points";

    return true;
}

bool Tracking::trackReferenceFrame() {
    if (audit_history_) reference_flow_audit_.clear();

    if (pts2d_ref_.empty()) {
        LOGW << "No new feature in previous frame " << Logging::doubleData(frame_cur_->stamp());
        return false;
    }

    // 原始畸变补偿
    auto pts2d_new_undis = pts2d_new_;
    camera_->undistortPoints(pts2d_new_undis);

    // 补偿旋转预测
    Matrix3d r_cur_pre = frame_cur_->pose().R.transpose() * frame_pre_->pose().R;
    double dt          = frame_cur_->stamp() - frame_pre_->stamp();

    pts2d_cur_.clear();
    for (size_t k = 0; k < pts2d_new_undis.size(); k++) {
        auto pixel = pts2d_new_undis[k];
        if (track_aiding_source_ == AIDING_VEL) {
            pts2d_cur_.emplace_back(predictUndistortedPixel(*camera_, pixel, velocity_ref_[k], dt));
        } else {
            Vector3d pc_pre = camera_->pixel2cam(pixel);
            Vector3d pc_cur = r_cur_pre * pc_pre;

            pixel = camera_->cam2pixel(pc_cur);
            pts2d_cur_.emplace_back(pixel);
        }
    }

    // 添加畸变
    camera_->distortPoints(pts2d_cur_);

    // 跟踪参考帧
    vector<uint8_t> status, status_reverse;
    vector<float> error;
    vector<cv::Point2f> pts2d_reverse = pts2d_new_;

    cv::cuda::GpuMat pts2d_reverse_gpu(pts2d_reverse), pts2d_cur_gpu(pts2d_cur_);
    cv::cuda::GpuMat status_gpu, status_reverse_gpu;

    optical_flow_ref_->calc(image_pre_gpu_, image_cur_gpu_, pts2d_reverse_gpu, pts2d_cur_gpu, status_gpu);
    optical_flow_ref_->calc(image_cur_gpu_, image_pre_gpu_, pts2d_cur_gpu, pts2d_reverse_gpu, status_reverse_gpu);

    pts2d_reverse_gpu.download(pts2d_reverse);
    pts2d_cur_gpu.download(pts2d_cur_);
    status_gpu.download(status);
    status_reverse_gpu.download(status_reverse);

    // // 正向光流
    // cv::calcOpticalFlowPyrLK(frame_pre_->image(), frame_cur_->image(), pts2d_new_, pts2d_cur_, status, error,
    //                          cv::Size(21, 21), TRACK_PYRAMID_LEVEL,
    //                          cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
    //                          cv::OPTFLOW_USE_INITIAL_FLOW);
    // // 反向光流
    // cv::calcOpticalFlowPyrLK(frame_cur_->image(), frame_pre_->image(), pts2d_cur_, pts2d_reverse, status_reverse,
    // error,
    //                          cv::Size(21, 21), TRACK_PYRAMID_LEVEL,
    //                          cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
    //                          cv::OPTFLOW_USE_INITIAL_FLOW);

    if (audit_history_) reference_flow_audit_.resize(status.size());
    // 剔除跟踪失败的, 正向反向跟踪在0.5个像素以内
    for (size_t k = 0; k < status.size(); k++) {
        if (audit_history_) reference_flow_audit_[k] = {status[k], status_reverse[k],
            ptsDistance(pts2d_reverse[k], pts2d_new_[k]), frame_pre_->stamp(), frame_cur_->stamp()};
        if (status[k] && status_reverse[k] && !isOnBorder(pts2d_cur_[k]) &&
            (ptsDistance(pts2d_reverse[k], pts2d_new_[k]) < 0.5)) {
            status[k] = 1;
        } else {
            status[k] = 0;
        }
    }

    if (audit_history_ && reference_flow_audit_.size() == status.size())
        reduceVector(reference_flow_audit_, status);
    reduceVector(pts2d_ref_, status);
    reduceVector(pts2d_cur_, status);
    reduceVector(pts2d_new_, status);
    reduceVector(pts2d_ref_frame_, status);
    reduceVector(velocity_ref_, status);

    if (pts2d_ref_.empty()) {
        LOGW << "No new feature in previous frame";
        if (show_tracking_) {
            visual_drawer_->updateTrackedRefPoints({}, {});
        }
        return false;
    }

    // 原始带畸变的角点
    pts2d_new_undis      = pts2d_new_;
    auto pts2d_cur_undis = pts2d_cur_;
    camera_->undistortPoints(pts2d_new_undis);
    camera_->undistortPoints(pts2d_cur_undis);

    // 计算像素速度
    velocity_cur_.clear();
    for (size_t k = 0; k < pts2d_cur_undis.size(); k++) {
        Vector3d vel      = (camera_->pixel2cam(pts2d_cur_undis[k]) - camera_->pixel2cam(pts2d_new_undis[k])) / dt;
        Vector2d velocity = {vel.x(), vel.y()};
        velocity_cur_.push_back(velocity);

        // 在关键帧后新增加的特征
        if (pts2d_ref_frame_[k]->id() > frame_ref_->id()) {
            velocity_ref_[k] = velocity;
        } else if (velocity_ref_[k].isZero()) {
            velocity_ref_[k] = velocity;
        }
    }

    // 计算视差
    auto pts2d_ref_undis = pts2d_ref_;
    camera_->undistortPoints(pts2d_ref_undis);

    // Fundamental粗差剔除
    if (pts2d_cur_.size() >= 15) {
        cv::findFundamentalMat(pts2d_new_undis, pts2d_cur_undis, cv::FM_RANSAC, reprojection_error_std_, 0.99, status);

        if (audit_history_ && reference_flow_audit_.size() == status.size())
            reduceVector(reference_flow_audit_, status);
        reduceVector(pts2d_ref_, status);
        reduceVector(pts2d_cur_, status);
        reduceVector(pts2d_ref_frame_, status);
        reduceVector(velocity_cur_, status);
        reduceVector(velocity_ref_, status);
    }

    if (pts2d_cur_.empty()) {
        LOGW << "No new feature in previous frame";
        if (show_tracking_) {
            visual_drawer_->updateTrackedRefPoints({}, {});
        }
        return false;
    }

    // 从参考帧跟踪过来的新特征点
    if (show_tracking_) {
        visual_drawer_->updateTrackedRefPoints(pts2d_ref_, pts2d_cur_);
    }

    // 用于下一帧的跟踪
    pts2d_new_ = pts2d_cur_;

    // LOGI << "Track " << pts2d_new_.size() << " reference points";

    return !pts2d_new_.empty();
}

void Tracking::featuresDetection(bool ismask) {
    TimeCost timecost;

    // 特征点足够则无需提取
    const auto &features = frame_cur_->features();
    const int num_active_landmarks = static_cast<int>(std::count_if(features.begin(), features.end(), [](const auto &item) {
        const auto mappoint = item.second->getMapPoint();
        return !mappoint || !mappoint->isTrackingOnly();
    }));
    const int num_features = num_active_landmarks + static_cast<int>(pts2d_ref_.size());
    if (num_features > (track_max_features_ - 5)) {
        return;
    }

    // 设置感兴趣区域, 没有特征的区域
    Mat mask = Mat(camera_->size(), CV_8UC1, 255);
    if (ismask) {
        // 掩膜对应带畸变的检测图像。
        for (auto &pt : frame_cur_->features()) {
            cv::circle(mask, pt.second->distortedKeyPoint(), track_min_pixel_distance_, 0, cv::FILLED);
        }

        // 还在跟踪的点
        for (const auto &pts2d : pts2d_new_) {
            cv::circle(mask, pts2d, track_min_pixel_distance_, 0, cv::FILLED);
        }
    }
    cv::cuda::GpuMat mask_gpu;
    mask_gpu.upload(mask);

    cv::cuda::GpuMat corners_gpu;
    int track_num = track_max_features_ - num_active_landmarks;
    corners_detector_->setMaxCorners(track_num);
    corners_detector_->detect(image_cur_gpu_, corners_gpu, mask_gpu);

    if (!corners_gpu.empty()) {
        cv::Mat corners;
        corners_gpu.download(corners);

        // 亚像素角点提取参数
        cv::Size win_size  = cv::Size(5, 5);
        cv::Size zero_zone = cv::Size(-1, -1);
        auto term_crit     = cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 20, 0.01);
        cv::cornerSubPix(frame_cur_->image(), corners, win_size, zero_zone, term_crit);
        for (int k = 0; k < corners.cols; k++) {
            auto pt = corners.at<cv::Point2f>(k);
            pts2d_ref_.push_back(pt);
            pts2d_new_.push_back(pt);
            pts2d_ref_frame_.push_back(frame_cur_);
            velocity_ref_.emplace_back(0, 0);
        }
    }

    LOGI << "Feature detection cost " << timecost.costInMillisecond() << " ms";
}

bool Tracking::triangulation() {
    // 无跟踪上的特征
    if (pts2d_cur_.empty()) {
        return false;
    }

    Pose pose0;
    Pose pose1 = frame_cur_->pose();

    Eigen::Matrix<double, 3, 4> T_c_w_0, T_c_w_1;
    T_c_w_1 = pose2Tcw(pose1).topRows<3>();

    int num_succeeded = 0;
    int num_outlier   = 0;
    int num_reset     = 0;
    int num_outtime   = 0;

    // 原始带畸变的角点
    auto pts2d_ref_undis = pts2d_ref_;
    auto pts2d_cur_undis = pts2d_cur_;

    // 矫正畸变以进行三角化
    camera_->undistortPoints(pts2d_ref_undis);
    camera_->undistortPoints(pts2d_cur_undis);

    // 计算使用齐次坐标, 相机坐标系
    vector<uint8_t> status;
    for (size_t k = 0; k < pts2d_cur_.size(); k++) {
        auto pp0 = pts2d_ref_undis[k];
        auto pp1 = pts2d_cur_undis[k];

        // 参考帧
        auto frame_ref = pts2d_ref_frame_[k];
        if (frame_ref->id() > frame_ref_->id()) {
            // 中途添加的特征, 修改参考帧
            pts2d_ref_frame_[k] = frame_cur_;
            pts2d_ref_[k]       = pts2d_cur_[k];
            status.push_back(1);
            num_reset++;
            continue;
        }

        // 移除长时间跟踪导致参考帧已经不在窗口内的观测, 避免移除当前参考帧
        if (visual_map_->isWindowNormal() && !visual_map_->isKeyFrameInMap(frame_ref)) {
            status.push_back(0);
            num_outtime++;
            continue;
        }

        // 进行必要的视差检查, 保证三角化有效
        pose0           = frame_ref->pose();
        double parallax = keyPointParallax(pts2d_ref_undis[k], pts2d_cur_undis[k], pose0, pose1);
        if (parallax < TRACK_MIN_PARALLAX) {
            status.push_back(1);
            continue;
        }
        T_c_w_0 = pose2Tcw(pose0).topRows<3>();

        // 三角化
        Vector3d pc0 = camera_->pixel2cam(pts2d_ref_undis[k]);
        Vector3d pc1 = camera_->pixel2cam(pts2d_cur_undis[k]);
        Vector3d pw;
        triangulatePoint(T_c_w_0, T_c_w_1, pc0, pc1, pw);

        // 三角化错误的点剔除
        if (!VisualMapPoint::isGoodToTrack(camera_, pp0, pose0, pw, reprojection_error_std_, 3.0) ||
            !VisualMapPoint::isGoodToTrack(camera_, pp1, pose1, pw, reprojection_error_std_, 3.0)) {
            status.push_back(0);
            num_outlier++;
            continue;
        }
        status.push_back(0);
        num_succeeded++;

        // 新的路标点, 加入新的观测, 路标点加入地图
        auto pc       = camera_->world2cam(pw, frame_ref->pose());
        double depth  = pc.z();
        auto mappoint = VisualMapPoint::createMapPoint(frame_ref, pw, pts2d_ref_undis[k], depth, MAPPOINT_TRIANGULATED);
        if (audit_history_) {
            auto &audit = mappoint->depthAudit();
            audit.initial_source = "triangulation";
            audit.created = audit.updated = frame_cur_->stamp();
            audit.last_update = audit.initial_source;
            audit.events.push_back({frame_cur_->stamp(), depth, "triangulation"});
            ++audit.triangulations;
        }

        // 参考帧特征
        auto feature = VisualFeature::createFeature(frame_ref, velocity_ref_[k], pts2d_ref_undis[k], pts2d_ref_[k],
                                                    VisualFeature::FEATURE_TRIANGULATED);
        mappoint->addObservation(feature);
        feature->addMapPoint(mappoint);
        frame_ref->addFeature(mappoint->id(), feature);
        mappoint->increaseUsedTimes();

        // 当前帧特征
        feature = VisualFeature::createFeature(frame_cur_, velocity_cur_[k], pts2d_cur_undis[k], pts2d_cur_[k],
                                               VisualFeature::FEATURE_TRIANGULATED);
        if (audit_history_ && k < reference_flow_audit_.size() &&
            reference_flow_audit_[k].target_time == frame_cur_->stamp()) feature->recordFlow(reference_flow_audit_[k]);
        mappoint->addObservation(feature);
        feature->addMapPoint(mappoint);
        frame_cur_->addFeature(mappoint->id(), feature);
        mappoint->increaseUsedTimes();

        // 新三角化的路标点缓存到最新的关键帧, 不直接加入地图
        frame_cur_->addNewUnupdatedMappoint(mappoint);
    }

    // 由于视差不够未及时三角化的角点

    if (audit_history_ && reference_flow_audit_.size() == status.size())
        reduceVector(reference_flow_audit_, status);
    reduceVector(pts2d_ref_, status);
    reduceVector(pts2d_ref_frame_, status);
    reduceVector(pts2d_cur_, status);
    reduceVector(velocity_ref_, status);

    pts2d_new_ = pts2d_cur_;

    LOGI << "Triangulate " << num_succeeded << " 3D points with " << pts2d_cur_.size() << " left, " << num_reset
         << " reset, " << num_outtime << " outtime and " << num_outlier << " outliers";
    return true;
}

void Tracking::triangulatePoint(const Eigen::Matrix<double, 3, 4> &pose0, const Eigen::Matrix<double, 3, 4> &pose1,
                                const Eigen::Vector3d &pc0, const Eigen::Vector3d &pc1, Eigen::Vector3d &pw) {
    Eigen::Matrix4d design_matrix = Eigen::Matrix4d::Zero();

    design_matrix.row(0) = pc0[0] * pose0.row(2) - pose0.row(0);
    design_matrix.row(1) = pc0[1] * pose0.row(2) - pose0.row(1);
    design_matrix.row(2) = pc1[0] * pose1.row(2) - pose1.row(0);
    design_matrix.row(3) = pc1[1] * pose1.row(2) - pose1.row(1);

    Eigen::Vector4d point = design_matrix.jacobiSvd(Eigen::ComputeFullV).matrixV().rightCols<1>();
    pw                    = point.head<3>() / point(3);
}

template <typename T> void Tracking::reduceVector(T &vec, vector<uint8_t> status) {
    size_t index = 0;
    for (size_t k = 0; k < vec.size(); k++) {
        if (status[k]) {
            vec[index++] = vec[k];
        }
    }
    vec.resize(index);
}

double Tracking::ptsDistance(cv::Point2f &pt1, cv::Point2f &pt2) {
    double dx = pt1.x - pt2.x;
    double dy = pt1.y - pt2.y;
    return sqrt(dx * dx + dy * dy);
}

bool Tracking::isOnBorder(const cv::Point2f &pts) {
    // 边界上的点
    return pts.x < 5.0 || pts.y < 5.0 || (pts.x > (camera_->width() - 5.0)) || (pts.y > (camera_->height() - 5.0));
}

Eigen::Matrix4d Tracking::pose2Tcw(const Pose &pose) {
    Eigen::Matrix4d Tcw;
    Tcw.setZero();
    Tcw(3, 3) = 1;

    Tcw.block<3, 3>(0, 0) = pose.R.transpose();
    Tcw.block<3, 1>(0, 3) = -pose.R.transpose() * pose.t;
    return Tcw;
}

double Tracking::keyPointParallax(const cv::Point2f &pp0, const cv::Point2f &pp1, const Pose &pose0,
                                  const Pose &pose1) {
    const Vector3d pc0 = camera_->pixel2cam(pp0);
    const Vector3d pc01 = pose1.R.transpose() * pose0.R * pc0;
    constexpr double min_depth = 1e-8;
    if (!pc01.allFinite() || pc01.z() <= min_depth) {
        return 0.0;
    }

    // 旋转后 Z 通常不为 1，需要重新投影才能比较像素视差。
    const auto pp01 = camera_->cam2pixel(pc01);
    if (!std::isfinite(pp01.x) || !std::isfinite(pp01.y) || !std::isfinite(pp1.x) || !std::isfinite(pp1.y)) {
        return 0.0;
    }
    return std::hypot(static_cast<double>(pp01.x) - pp1.x, static_cast<double>(pp01.y) - pp1.y);
}

int Tracking::parallaxFromReferenceMapPoints(double &parallax) {

    parallax      = 0;
    int counts    = 0;
    auto features = frame_ref_->features();

    for (auto &feature : features) {
        auto mappoint = feature.second->getMapPoint();
        if (mappoint && !mappoint->isOutlier()) {
            // 取最新的一个路标点观测
            const auto &observations = mappoint->observations();
            if (observations.empty()) {
                continue;
            }
            auto feat = observations.back().lock();
            if (feat && !feat->isOutlier()) {
                auto frame = feat->getFrame();
                if (frame && (frame == frame_cur_)) {
                    // 对应同一路标点在当前帧的像素观测
                    parallax += keyPointParallax(feature.second->keyPoint(), feat->keyPoint(), frame_ref_->pose(),
                                                 frame_cur_->pose());
                    counts++;
                }
            }
        }
    }

    if (counts != 0) {
        parallax /= counts;
    }

    return counts;
}

int Tracking::parallaxFromReferenceKeyPoints(const vector<cv::Point2f> &ref, const vector<cv::Point2f> &cur,
                                             double &parallax) {

    int counts = 0;

    parallax = 0;
    for (size_t k = 0; k < pts2d_ref_frame_.size(); k++) {
        if (pts2d_ref_frame_[k] == frame_ref_) {
            parallax += keyPointParallax(ref[k], cur[k], frame_ref_->pose(), frame_cur_->pose());
            counts++;
        }
    }

    if (counts != 0) {
        parallax /= counts;
    }

    return counts;
}

} // namespace visual
