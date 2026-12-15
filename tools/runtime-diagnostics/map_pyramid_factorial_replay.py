"""Run the PA-LVIO 3×2 map-point study serially on calibrated ROS 2 bags."""
import argparse
import csv
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time
from types import SimpleNamespace

import yaml

from map_tracking_replay import sensor_start, specifications

IMAGE = "pa-lvio:humble-r4-map-pyramid-factorial"
GROUPS = {
    "A1_INS_L1": ("ins", 1),
    "A3_INS_L3": ("ins", 3),
    "T1_FIXED_CENTER_L1": ("fixed_center", 1),
    "T3_FIXED_CENTER_L3": ("fixed_center", 3),
    "N1_NONE_L1": ("none", 1),
    "N3_NONE_L3": ("none", 3),
}
LABELS = [name[:2] for name in GROUPS]
COMMAND = ("source /opt/ros/humble/setup.bash && "
           "source /opt/pa-lvio/livox/share/livox_ros_driver2/local_setup.bash && "
           "export ROS_LOCALHOST_ONLY=1 && "
           "exec /opt/pa-lvio/build/pa_lvio_ros2_offline /case/config.yaml /bag")
INPUT = re.compile(r"OFFLINE_INPUT imu=(\d+) images=(\d+) lidar=(\d+) bag_seconds=([\d.]+)")


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_shadow(path):
    frames = table(path / "map_point_pyramid_factorial_frame.csv")
    rows = table(path / "map_point_pyramid_factorial_raw.csv")
    subset = [r for r in frames if r["a1_status_errors"]]
    if not subset or any(int(r["a1_status_errors"]) or
                         max(float(r[key]) for key in ["a1_max_seed_px","a1_max_forward_px","a1_max_reverse_px"]) > 1e-5
                         for r in subset):
        raise ValueError("Original A1 equality check missing or failed")
    fields = ("landmark_id", "reference_frame_id", "previous_frame_id", "previous_sensor_time",
              "previous_pixel_x","previous_pixel_y","map_point_world_x","map_point_world_y","map_point_world_z",
              "ins_center_x","ins_center_y","ins_center_z","previous_center_x","previous_center_y",
              "previous_center_z","current_rotation_xyzw")
    inputs = {}
    for r in rows:
        identifier = (r["frame_id"],r["sensor_time"],r["point_order"])
        group = r["experiment_group"]
        item = inputs.setdefault(identifier,{})
        if group in item:
            raise ValueError(f"Duplicate factorial observation {identifier} in {group}")
        item[group] = tuple(r[k] for k in fields)
    if not inputs or any(set(v)!=set(LABELS) or len(set(v.values()))!=1 for v in inputs.values()):
        raise ValueError("Factorial groups do not share identical observation inputs")
    result = dict(paired_points=len(inputs), paired_frames=len({k[0] for k in inputs}),
                  audited_A1_frames=len(subset),
                  max_a1_seed_px=max(float(r["a1_max_seed_px"]) for r in subset),
                  max_a1_forward_px=max(float(r["a1_max_forward_px"]) for r in subset),
                  max_a1_reverse_px=max(float(r["a1_max_reverse_px"]) for r in subset))
    (path/"same_input_qa.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result),flush=True)
    return result


def metadata_counts(bag, config):
    info = yaml.safe_load((bag/"metadata.yaml").read_text(encoding="utf-8"))["rosbag2_bagfile_information"]
    counts={r["topic_metadata"]["name"]:r["message_count"] for r in info["topics_with_message_count"]}
    return {name: counts[config["ros"][topic]] if needed else 0 for name,topic,needed in (
        ("imu","imu_topic",True), ("images","image_topic",config["visual"]["is_use_visual"]),
        ("lidar","lidar_topic",config["lidar"]["is_use_lidar"]))
    }


def replay(scenario, spec, case, group, output, args, shadow=False):
    path=output/scenario/case
    status=path/"result.json"
    if status.exists():
        previous = json.loads(status.read_text(encoding="utf-8"))
        if previous["exit_code"] == 0 and previous.get("input_complete"):
            if shadow:
                validate_shadow(path)
            return
        raise RuntimeError(f"Preserve the incomplete run at {path} before retrying")
    path.mkdir(parents=True,exist_ok=True)
    bag,profile,focus=spec
    config=yaml.safe_load(profile.read_text(encoding="utf-8"))
    config["outputpath"]="/case"
    config["is_use_visualization"]=False
    config["ros"]["offline_playback_rate"]=0.0
    config["ros"]["offline_lidar_queue_frames"]=1024
    config["runtime_diagnostics"]={"enabled":True,"frame_every_n":1,"optimization_every_n":1}
    first=sensor_start(bag, config["ros"]["image_topic"])
    seed,level=GROUPS[group]
    config["visual"].update(track_aiding_source=2,map_point_tracking_mode=0,map_point_tracking_audit=False,
        map_point_tracking_shadow_all=False,map_point_factorial_seed=seed,map_point_factorial_max_level=level,
        map_point_factorial_shadow_all=shadow,map_point_factorial_audit=True,
        map_point_tracking_focus_windows=focus if scenario=="xianghanback" else [[first+a,first+b] for a,b in focus])
    (path/"config.yaml").write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
    (path/"sensor-origin.txt").write_text(f"{first:.9f}\n",encoding="ascii")
    mounts=[f"type=bind,source={bag},target=/bag,readonly", f"type=bind,source={path},target=/case"]
    command=["docker","run","--rm","--network","none","--gpus","all","--cpuset-cpus",args.cpus,
             "--mount",mounts[0],"--mount",mounts[1],"--entrypoint","/bin/bash",args.image,"-c",COMMAND]
    print(f"Start {scenario}/{case}",flush=True)
    start=time.monotonic()
    with (path/"offline.log").open("wb") as log:
        code=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT).returncode
    elapsed=time.monotonic()-start
    result=dict(case=case,group=group,scenario=scenario,exit_code=code,wall_s=elapsed,
                image=args.image,cpuset=args.cpus,argv=command,expected=metadata_counts(bag,config),shadow=shadow)
    with (path/"offline.log").open(encoding="utf-8",errors="replace") as log:
        fed=next((m for line in log if (m:=INPUT.search(line))),None)
    if fed:
        result["fed"]=dict(zip(("imu","images","lidar"),map(int,fed.groups()[:3])))
        result["bag_seconds"]=float(fed[4])
        result["input_complete"]=result["expected"]==result["fed"]
    (path/"exit-code.txt").write_text(str(code)+"\n")
    (path/"wall-seconds.txt").write_text(f"{elapsed:.3f}\n")
    status.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    if code or not result.get("input_complete"):
        raise RuntimeError(f"Check incomplete replay and input checksum at {path}")
    if shadow: validate_shadow(path)
    print(f"Finished {scenario}/{case} in {elapsed:.1f}s, inputs {result['fed']}",flush=True)


def replay_parking(root, base, output, args, prefix_level=None):
    profile = base / "map-point-tracking/parking00/Current/config.yaml"
    entry = base / "validate_parking00.py"
    image = args.image + "-parking00"
    folder = output / "parking00" if prefix_level is None else output / "parking00-120s" / f"A{prefix_level}"
    metrics = folder / "Current/metrics.json"
    if metrics.is_file():
        finished = json.loads(metrics.read_text(encoding="utf-8"))
        if finished["input_complete"] and "ate_rmse_m" in finished:
            return
    print(f"Start {folder.relative_to(output)}", flush=True)
    main = runpy.run_path(str(entry))["main"]
    official = main.__globals__

    def pinned_run(command, *rest, **kwargs):
        if list(command[:2]) == ["docker", "run"]:
            command = [*command[:2], "--cpuset-cpus", args.cpus, *command[2:]]
        return subprocess.run(command, *rest, **kwargs)

    official["subprocess"] = SimpleNamespace(
        run=pinned_run, check_output=subprocess.check_output, STDOUT=subprocess.STDOUT
    )
    options = ["--image", image, "--profile", str(profile), "--run-dir", str(folder)]
    if prefix_level is None:
        options += ["--base-image", args.image]
    else:
        original_config = official["make_config"]

        def prefix_config(calibration, replay_profile, stride, scan_count):
            config = original_config(calibration, replay_profile, stride, scan_count)
            config["visual"].update(
                map_point_factorial_seed="ins",
                map_point_factorial_max_level=prefix_level,
                map_point_factorial_audit=True,
            )
            return config

        official["make_config"] = prefix_config
        options += ["--bag", str(root / "work/parking00-regression/parking00-120s-ros2"), "--allow-prefix"]
    original_argv = sys.argv
    try:
        sys.argv = [str(entry), *options]
        status = main()
    finally:
        sys.argv = original_argv
    if status:
        raise RuntimeError(f"Official parking00 validation exited with {status} at {folder}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--image",default=IMAGE)
    p.add_argument("--cpus",default="0-15")
    p.add_argument("--phase",choices=["shadow","full","regression","all"],default="all")
    p.add_argument("--without-parking",action="store_true")
    args=p.parse_args()
    root=args.workspace.resolve()
    output=args.output.resolve()
    base=root/"outputs/PA-LVIO-RViz2/init-refactor"
    spec=specifications(root,base)
    if args.phase in ("shadow","all"):
        replay("xianghanback",spec["xianghanback"],"shadow","A1_INS_L1",output,args,shadow=True)
    if args.phase in ("full","all"):
        validate_shadow(output/"xianghanback/shadow")
        # Interleave the baseline repeats to detect slow environmental drift.
        sequence=[("A1_INS_L1","A1_INS_L1"),("A3_INS_L3","A3_INS_L3"),("T1_FIXED_CENTER_L1","T1_FIXED_CENTER_L1"),
                  ("A1_repeat_2","A1_INS_L1"),("T3_FIXED_CENTER_L3","T3_FIXED_CENTER_L3"),
                  ("N1_NONE_L1","N1_NONE_L1"),("N3_NONE_L3","N3_NONE_L3"),("A1_repeat_3","A1_INS_L1")]
        for name,group in sequence:
            replay("xianghanback",spec["xianghanback"],name,group,output,args)
    if args.phase in ("regression","all"):
        for scenario in ("huajiaback","convert"):
            for group in ("A1_INS_L1","A3_INS_L3","T3_FIXED_CENTER_L3","N3_NONE_L3"):
                replay(scenario,spec[scenario],group,group,output,args)
        if not args.without_parking:
            replay_parking(root, base, output, args)
            for level in (1, 3):
                replay_parking(root, base, output, args, prefix_level=level)


if __name__=="__main__":
    main()
