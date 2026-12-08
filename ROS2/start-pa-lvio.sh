#!/usr/bin/env bash
set -eo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if (( $# )); then
    printf '%s\n' 'Usage: start-pa-lvio.sh' >&2
    exit 2
fi

source /opt/ros/humble/setup.bash
source "$HOME/livox_ros_ws/install/local_setup.bash"
source "$HOME/hardware_ws/install/local_setup.bash"

logs="$root/live-sensor-logs"
mkdir -p "$logs"
exec 9>"$logs/domain-${ROS_DOMAIN_ID:-0}.lock"
if ! flock -n 9; then
    printf '%s\n' 'The PA-LVIO sensor launcher is already running in this ROS domain.'
    exit 0
fi

publishers=$(python3 - <<'PY'
import time
import rclpy

rclpy.init()
node = rclpy.create_node('pa_lvio_sensor_discovery')
try:
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.2)
    topics = ('/livox/lidar', '/livox/imu', '/camera/image1/compressed')
    print(*(node.count_publishers(topic) for topic in topics))
finally:
    node.destroy_node()
    rclpy.shutdown()
PY
)
read -r lidar imu compressed <<< "$publishers"

children=()
cleanup() {
    local pid
    for pid in "${children[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
    for pid in "${children[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_logs=$(mktemp -d "$logs/$(date +%Y%m%d-%H%M%S)-XXXXXX")
start() {
    local name=$1
    shift
    setsid "$@" > "$run_logs/$name.log" 2>&1 9>&- &
    children+=("$!")
    printf '%s\n' "Started $name. Log $run_logs/$name.log"
}

if (( lidar == 0 && imu == 0 )); then
    start livox ros2 launch livox_ros_driver2 msg_MID360_launch.py
elif (( lidar == 0 || imu == 0 )); then
    printf '%s\n' 'The existing Livox driver has only one input advertised. Check its device connection.' >&2
fi
if (( compressed == 0 )); then
    start camera ros2 run jh_camera_pkg camera_node
fi
if (( ${#children[@]} == 0 )); then
    printf '%s\n' 'Using existing publishers for /livox/lidar, /livox/imu and /camera/image1/compressed.'
    exit 0
fi
status=0
wait -n "${children[@]}" || status=$?
printf '%s\n' "A sensor process exited with status $status. Logs are in $run_logs." >&2
exit "$status"
