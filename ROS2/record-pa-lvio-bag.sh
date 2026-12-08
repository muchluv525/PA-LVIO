#!/usr/bin/env bash
set -eo pipefail

case "${1:-}" in
    start|stop) ;;
    *) printf '用法：%s {start|stop}\n' "$0"; exit 2 ;;
esac

source /opt/ros/humble/setup.bash
source "$HOME/livox_ros_ws/install/local_setup.bash"

exec python3 - "$1" <<'PY'
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root = Path.home() / "bags"
root.mkdir(exist_ok=True)
state_file = root / ".pa-lvio-recording.json"

def is_recording(state):
    if state is None:
        return False
    try:
        args = (Path("/proc") / str(state["pid"]) / "cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return False
    return b"record" in args and os.fsencode(state["bag"]) in args

with (root / ".pa-lvio-recording.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    state = json.loads(state_file.read_text()) if state_file.exists() else None

    if sys.argv[1] == "start":
        if is_recording(state):
            print("已在录制：", state["bag"])
            sys.exit(0)

        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        bag = root / ("pa_lvio_" + stamp)
        log = bag.with_suffix(".log")
        topics = ["/livox/lidar", "/livox/imu", "/camera/image1/compressed"]
        with log.open("ab") as output:
            child = subprocess.Popen(
                ["ros2", "bag", "record", "-s", "sqlite3", "-o", str(bag), *topics],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            state_file.write_text(json.dumps({"pid": child.pid, "bag": str(bag)}))
        except OSError:
            child.send_signal(signal.SIGINT)
            raise
        time.sleep(0.5)
        if child.poll() is not None:
            state_file.unlink(missing_ok=True)
            sys.exit(f"录制启动失败，请查看 {log}")
        print(f"已启动录制：{bag}\n录制日志：{log}")
    else:
        if not is_recording(state):
            sys.exit("没有正在运行的 PA-LVIO 录包进程。")
        try:
            os.kill(state["pid"], signal.SIGINT)
        except ProcessLookupError:
            pass

        deadline = time.monotonic() + 30
        while is_recording(state) and time.monotonic() < deadline:
            time.sleep(0.2)
        if is_recording(state):
            sys.exit("录包进程仍在退出，请稍后检查。")

        bag = Path(state["bag"])
        state_file.unlink(missing_ok=True)
        if not (bag / "metadata.yaml").is_file():
            sys.exit(f"录包已退出，未生成 metadata.yaml，请查看 {bag.with_suffix('.log')}")
        print(f"录制已保存：{bag}")
PY
