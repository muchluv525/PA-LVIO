#!/usr/bin/env bash
set -eo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if (( $# )); then
    printf '%s\n' 'Usage: start-pa-lvio-rviz.sh (pass CONFIG_YAML to start-pa-lvio.sh)' >&2
    exit 2
fi
source /opt/ros/humble/setup.bash
source "$HOME/livox_ros_ws/install/local_setup.bash"

# Reuse the current user's desktop when invoked from a plain SSH shell.
if [[ -z ${DISPLAY:-} && -z ${WAYLAND_DISPLAY:-} ]]; then
    while read -r pid; do
        while IFS= read -r -d '' item; do
            case "$item" in
                DISPLAY=*|XAUTHORITY=*|WAYLAND_DISPLAY=*) export "$item" ;;
            esac
        done < "/proc/$pid/environ"
        if [[ -n ${DISPLAY:-} || -n ${WAYLAND_DISPLAY:-} ]]; then
            break
        fi
    done < <(pgrep -u "$(id -u)" -x gnome-shell || true)
fi
if [[ -z ${DISPLAY:-} && -z ${WAYLAND_DISPLAY:-} ]]; then
    printf '%s\n' 'Open the Jetson desktop or connect with a forwarded display, then run this script.' >&2
    exit 1
fi

exec rviz2 -d "$root/config/pa_lvio_ros2.rviz"
