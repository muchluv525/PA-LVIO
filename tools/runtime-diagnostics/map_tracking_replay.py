"""Run PA-LVIO map tracking mode and shadow comparisons on calibrated ROS 2 bags."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import struct
import subprocess
import time

import yaml

from docker_transport import for_wsl

IMAGE = "pa-lvio:humble-r4-map-point-tracking"
FOCUS = [[1703981942.5,1703981945.5]]
COMMAND = ("source /opt/ros/humble/setup.bash && "
           "source /opt/pa-lvio/livox/share/livox_ros_driver2/local_setup.bash && "
           "export ROS_LOCALHOST_ONLY=1 && "
           "exec /opt/pa-lvio/build/pa_lvio_ros2_offline /case/config.yaml /bag")


def sensor_start(bag, topic):
    db, = bag.glob("*.db3")
    with sqlite3.connect(db.as_uri()+"?mode=ro", uri=True) as con:
        data, = con.execute("select messages.data from messages join topics on messages.topic_id=topics.id "
                            "where topics.name=? order by timestamp limit 1",(topic,)).fetchone()
    sec,ns=struct.unpack_from("<iI",data,4)
    return sec+ns*1e-9


def specifications(root, base):
    work=root/"work"
    return {
        "xianghanback": (work/"xianghanback-replay/xianghanback-ros2",
                         base/"backend-review-xianghanback-v2/on/config.yaml", FOCUS),
        "huajiaback": (work/"huajiaback-init-refactor/huajiaback-stop-82s-ros2",
                        base/"huajiaback-lidar-diagnostics/F-verified-map/config.yaml", [[38,42],[46.2,69.95],[72,74]]),
        "convert": (work/"convert-init-refactor/convert-ros2",
                    base/"huajiaback-static-fix/Convert-retained-gravity-regression/config.yaml", [[0,49.34]]),
    }


def case(scenario, mode, shadow, bag, profile, focus, output, image, cpu, audit=True, distro=None, lidar_queue=None):
    path=output/scenario/("shadow" if shadow else chr(65+mode) if audit else "baseline-reference")
    path.mkdir(parents=True,exist_ok=True)
    status=path/"exit-code.txt"
    if status.exists() and status.read_text().strip()=="0" and (path/"trajectory.csv").stat().st_size:
        return
    config=yaml.safe_load(profile.read_text(encoding="utf-8"))
    config["outputpath"]="/case"
    config["is_use_visualization"]=False
    config["ros"]["offline_playback_rate"]=0
    if lidar_queue is not None:
        config["ros"]["offline_lidar_queue_frames"]=lidar_queue
    config["runtime_diagnostics"]={"enabled":True,"frame_every_n":1,"optimization_every_n":1}
    first=sensor_start(bag,config["ros"]["image_topic"])
    config["visual"].update(track_aiding_source=2,map_point_tracking_mode=mode,map_point_tracking_audit=audit,
                            map_point_tracking_shadow_all=shadow,map_point_tracking_fallback_ratio=.8,
                            map_point_tracking_focus_windows=focus if scenario=="xianghanback" else
                            [[first+lo, first+hi] for lo,hi in focus])
    (path/"config.yaml").write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
    mounts = [f"type=bind,source={bag},target=/bag,readonly",f"type=bind,source={path},target=/case"]
    command=["docker","run","--rm","--network","none","--gpus","all","--cpuset-cpus",cpu,
             "--mount",mounts[0],"--mount",mounts[1],"--entrypoint","/bin/bash",image,"-c",COMMAND]
    command,_=for_wsl(command,distro)
    start=time.monotonic()
    print(f"{scenario}/{path.name} started",flush=True)
    with (path/"offline.log").open("wb") as log:
        code=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT).returncode
    (path/"wall-seconds.txt").write_text(f"{time.monotonic()-start:.3f}\n",encoding="ascii")
    (path/"sensor-origin.txt").write_text(f"{first:.9f}\n",encoding="ascii")
    status.write_text(str(code)+"\n",encoding="ascii")
    print(f"{scenario}/{path.name} exit={code}",flush=True)
    if code: raise RuntimeError(f"{path}/offline.log")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--scenario",choices=("xianghanback","huajiaback","convert"),nargs="+",
                    default=["xianghanback","huajiaback","convert"])
    ap.add_argument("--modes",type=int,nargs="+",default=list(range(6)))
    ap.add_argument("--shadow",action="store_true")
    ap.add_argument("--lidar-queue",type=int,help="Override the bag-feed LiDAR queue capacity for paired runs")
    ap.add_argument("--only-shadow",action="store_true")
    ap.add_argument("--image",default=IMAGE)
    ap.add_argument("--wsl-docker",help="Optional name of a local WSL distro running Docker")
    ap.add_argument("--cpus",nargs="+",default=["0-5","6-11","12-17"])
    args=ap.parse_args()
    root=args.workspace.resolve()
    base=root/"outputs/PA-LVIO-RViz2/init-refactor"
    spec=specifications(root,base)
    tasks=[]
    for scenario in args.scenario:
        if not args.only_shadow:
            tasks.extend((scenario,mode,False) for mode in args.modes)
        if scenario=="xianghanback" and (args.shadow or args.only_shadow):
            tasks.insert(0,(scenario,0,True))
    def lane(cpu, pending):
        errors=[]
        for scenario,mode,shadow in pending:
            try:
                case(scenario,mode,shadow,*spec[scenario],args.output.resolve(),args.image,cpu,distro=args.wsl_docker,lidar_queue=args.lidar_queue)
            except (OSError,RuntimeError) as e:
                print(e,flush=True)
                errors.append(e)
        return errors
    with ThreadPoolExecutor(max_workers=len(args.cpus)) as pool:
        workers=[pool.submit(lane,cpu,tasks[index::len(args.cpus)]) for index,cpu in enumerate(args.cpus)]
        errors=[error for w in workers for error in w.result()]
    if errors: raise SystemExit(1)


if __name__=="__main__":
    main()
