#!/usr/bin/env bash
set -eo pipefail

source /opt/ros/humble/setup.bash
source /opt/pa-lvio/livox/share/livox_ros_driver2/local_setup.bash
export ROS_LOCALHOST_ONLY=1

exec /opt/pa-lvio/build/pa_lvio_ros2_offline /run-case/config.yaml /bag
