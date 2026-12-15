#pragma once

#include "lidar/lidar.h"

#include <algorithm>
#include <cstdint>
#include <limits>

template <class Points>
std::size_t convertLivoxPacket(const Points &points, uint64_t timebase, int scan_line, int filter_stride,
                               double min_range_squared, double max_range_squared, PointCloudCustom &raw_cloud,
                               PointCloudCustom &filtered_cloud, double &start, double &end, bool audit = false) {
    raw_cloud.clear();
    raw_cloud.reserve(points.size());
    filtered_cloud.clear();
    filtered_cloud.reserve(points.size());
    start = std::numeric_limits<double>::max();
    end   = 0;
    int valid_points = 0;
    for (std::size_t index = 0; index < points.size(); ++index) {
        const auto &raw = points[index];
        if (raw.line >= scan_line || ((raw.tag & 0x30) != 0x00 && (raw.tag & 0x30) != 0x10)) {
            continue;
        }
        PointTypeCustom point;
        point.x         = raw.x;
        point.y         = raw.y;
        point.z         = raw.z;
        point.intensity = raw.reflectivity;
        if (audit) point.audit_input_index = static_cast<std::uint32_t>(index);
        point.time      = static_cast<double>(timebase + raw.offset_time) * 1.0e-9;
        start = std::min(start, point.time);
        end   = std::max(end, point.time);
        const double distance = point.getVector3fMap().squaredNorm();
        if (distance > min_range_squared && distance < max_range_squared) {
            raw_cloud.push_back(point);
            if (++valid_points % filter_stride == 0) {
                filtered_cloud.push_back(point);
            }
        }
    }
    return filtered_cloud.size();
}
