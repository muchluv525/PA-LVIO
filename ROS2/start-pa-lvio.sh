#!/usr/bin/env bash
set -eo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=${1:-}
case "$mode" in
    --drivers-only|--estimator-only) shift ;;
    *) mode=live ;;
esac
if (( $# > 1 )) || [[ ${1:-} == --* ]] || [[ $mode == --drivers-only && $# != 0 ]]; then
    printf '%s\n' 'Usage: start-pa-lvio.sh [--drivers-only | [--estimator-only] [CONFIG_YAML]]' >&2
    exit 2
fi
if [[ $mode != --drivers-only ]]; then
    config=$(realpath -- "${1:-$root/config/lvio_fastlivo2.yaml}")
    binary="$root/build/ros2/pa_lvio_ros2_live"
    if [[ ! -r $config || ! -x $binary ]]; then
        printf '%s\n' 'Missing PA-LVIO executable or configuration.' >&2
        exit 1
    fi
fi

source /opt/ros/humble/setup.bash
source "$HOME/livox_ros_ws/install/local_setup.bash"
if [[ $mode != --estimator-only ]]; then
    source "$HOME/hardware_ws/install/local_setup.bash"
fi

logs="$root/live-sensor-logs"
mkdir -p "$logs"
domain=${ROS_DOMAIN_ID:-0}
if [[ $mode != --drivers-only ]]; then
    exec 8>"$logs/estimator-domain-$domain.lock"
    if ! flock -n 8; then
        printf '%s\n' 'PA-LVIO is already running in this ROS domain.'
        exit 0
    fi
fi

start_drivers=false
if [[ $mode != --estimator-only ]]; then
    exec 9>"$logs/domain-$domain.lock"
    if flock -n 9; then
        start_drivers=true
    else
        printf '%s\n' 'Reusing the PA-LVIO sensor launcher in this ROS domain.'
        if [[ $mode == --drivers-only ]]; then
            exit 0
        fi
    fi
fi

discover_publishers() {
    python3 - <<'PY'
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
}

children=()
log_follower=
cleanup() {
    local pid
    for pid in "${children[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
    for pid in "${children[@]}"; do wait "$pid" 2>/dev/null || true; done
    if [[ -n $log_follower ]]; then
        wait "$log_follower" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_logs=$(mktemp -d "$logs/$(date +%Y%m%d-%H%M%S)-XXXXXX")
start() {
    local name=$1
    shift
    setsid "$@" > "$run_logs/$name.log" 2>&1 8>&- 9>&- &
    children+=("$!")
    printf '%s\n' "Started $name. Log $run_logs/$name.log"
}

show_estimator_log() {
    local estimator_pid=$1 console_log=$2 startup output
    local marker='Live PA-LVIO started. Output: '
    while true; do
        startup=$(grep -m 1 -F -- "$marker" "$console_log" 2>/dev/null || true)
        if [[ -n $startup ]]; then
            output=${startup#*"$marker"}
            printf '%s\n' "PA-LVIO processing log $(realpath -- "$output/lvio.log")"
            exec tail --pid="$estimator_pid" --sleep-interval=0.2 -n +1 -f -- "$output/lvio.log"
        fi
        if ! kill -0 "$estimator_pid" 2>/dev/null; then
            cat -- "$console_log"
            return
        fi
        sleep 0.2
    done
}

if "$start_drivers"; then
    publishers=$(discover_publishers)
    read -r lidar imu compressed <<< "$publishers"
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
    fi
fi
if [[ $mode != --drivers-only ]]; then
    cd -- "$root"
    start pa-lvio env RCUTILS_COLORIZED_OUTPUT=0 "$binary" "$config"
    show_estimator_log "${children[-1]}" "$run_logs/pa-lvio.log" 8>&- 9>&- &
    log_follower=$!
fi
if (( ${#children[@]} == 0 )); then
    exit 0
fi
status=0
wait -n "${children[@]}" || status=$?
printf '%s\n' "A PA-LVIO process exited with status $status. Logs are in $run_logs." >&2
exit "$status"
