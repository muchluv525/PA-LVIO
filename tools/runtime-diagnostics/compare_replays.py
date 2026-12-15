"""Replay the same bag with runtime diagnostics off and on, then compare outputs."""

import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import yaml


EXPERIMENT = Path(__file__).resolve().parent
DEFAULT_IMAGE = "pa-lvio:humble-stationary-attitude-r4-runtime-diagnostics"
INPUT_RE = re.compile(r"OFFLINE_INPUT imu=(\d+) images=(\d+) lidar=(\d+) bag_seconds=([.\d]+)")
PERF_RE = re.compile(r"DIAGNOSTIC_PERF wall_s=([.\d]+) user_s=([.\d]+) system_s=([.\d]+)")
STAGES = {"before", "after_first", "after_outlier_removal", "after_second"}


def count_topics(bag, profile):
    metadata = yaml.safe_load((bag / "metadata.yaml").read_text(encoding="utf-8"))["rosbag2_bagfile_information"]
    counts = {item["topic_metadata"]["name"]: int(item["message_count"]) for item in metadata["topics_with_message_count"]}
    ros = profile["ros"]
    return [counts[ros["imu_topic"]], counts[ros["image_topic"]] if profile["visual"]["is_use_visual"] else 0,
            counts[ros["lidar_topic"]] if (profile["lidar"]["is_use_lidar"] or profile["visual"]["is_use_lidar_depth"]) else 0]


def run_case(args, image_id, profile, name, enabled):
    case = args.output / name
    case.mkdir()
    settings = dict(profile)
    settings["ros"] = dict(profile["ros"])
    settings["ros"]["offline_playback_rate"] = args.rate
    settings["runtime_diagnostics"] = {"enabled": enabled, "frame_every_n": args.frame_every,
                                        "optimization_every_n": args.optimization_every,
                                        "focus_sensor_windows": args.focus}
    if args.backend_review and name == "on":
        settings["runtime_diagnostics"]["backend_review"] = True
    settings["outputpath"] = "/run-case"
    settings["is_use_visualization"] = False
    settings["is_make_outputdir"] = False
    (case / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    cmd = ["docker", "run", "--rm", "--network", "none", "--gpus", "all"]
    if args.cpus:
        cmd += ["--cpuset-cpus", args.cpus]
    for directory, target, readonly in ((args.bag, "/bag", True), (EXPERIMENT, "/experiment", True),
                                        (case, "/run-case", False)):
        cmd += ["--mount", f"type=bind,source={directory},target={target}" + (",readonly" if readonly else "")]
    cmd += ["--entrypoint", "/bin/bash", image_id, "-c",
            'export LC_ALL=C; TIMEFORMAT="DIAGNOSTIC_PERF wall_s=%R user_s=%U system_s=%S"; '
            'time /bin/bash /experiment/replay-offline.sh']
    print(f"{name}: {case}", flush=True)
    with (case / "offline.log").open("wb") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    (case / "exit-code.txt").write_text(f"{rc}\n", encoding="ascii")


def case_metrics(case):
    log = (case / "offline.log").read_text(encoding="utf-8", errors="replace")
    seen = INPUT_RE.search(log)
    perf = PERF_RE.search(log)
    directory = case / "runtime-diagnostics"
    data = None
    if (case / "trajectory.csv").exists() and (case / "trajectory.csv").stat().st_size:
        data = np.loadtxt(case / "trajectory.csv", ndmin=2)
        if not np.isfinite(data).all() or (np.diff(data[:, 0]) <= 0).any():
            raise ValueError(f"Invalid trajectory timestamps or values in {case}")
    metrics = {"exit": int((case / "exit-code.txt").read_text(encoding="ascii")),
               "input_counts": list(map(int, seen.groups()[:3])) if seen else None,
               "bag_seconds": float(seen[4]) if seen else None,
               "trajectory_count": len(data) if data is not None else 0,
               "trajectory_sensor_time": data[[0, -1], 0].tolist() if data is not None else None,
               "process": dict(zip(("wall_s", "user_s", "system_s"), map(float, perf.groups()))) if perf else None,
               "diagnostic_sizes_bytes": {p.name: p.stat().st_size for p in sorted(directory.glob("*.csv"))}}
    if directory.is_dir():
        phases = {}
        with (directory / "optimization.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            key = int(row["optimization_id"])
            phases.setdefault(key, set()).add(row["stage"])
        with (directory / "factor_statistics.csv").open(newline="", encoding="utf-8") as stream:
            detailed = {int(row["optimization_id"]) for row in csv.DictReader(stream)}
        times = np.asarray([float(row["diagnostic_ms"]) for row in rows if int(row["optimization_id"]) in detailed])
        metrics.update(detailed_optimizations=len(detailed), optimization_rows=len(rows),
                       incomplete_four_stage_optimizations=sum(value != STAGES for value in phases.values()),
                       recorded_diagnostic_ms_p50=float(np.median(times)) if len(times) else None,
                       recorded_diagnostic_ms_p95=float(np.quantile(times, .95)) if len(times) else None)
    return metrics, data


def compare(a, b, pos_tol, ang_tol):
    if a is None or b is None:
        return {"passed": False, "reason": "missing trajectory"}
    common, left, right = np.intersect1d(a[:, 0], b[:, 0], assume_unique=True, return_indices=True)
    if not len(common):
        return {"passed": False, "common_samples": 0}
    positions = np.linalg.norm(a[left, 1:4] - b[right, 1:4], axis=1)
    rotations = Rotation.from_quat(a[left, 4:8]).inv() * Rotation.from_quat(b[right, 4:8])
    orientations = np.rad2deg(rotations.magnitude())
    status = bool(len(common) == len(a) == len(b) and positions.max() <= pos_tol and orientations.max() <= ang_tol)
    over = np.flatnonzero((positions > pos_tol) | (orientations > ang_tol))
    return {"passed": status, "common_samples": len(common), "off_only_samples": len(a) - len(common),
            "on_only_samples": len(b) - len(common), "position_tolerance_m": pos_tol, "rotation_tolerance_deg": ang_tol,
            "position_max_m": float(positions.max()), "position_rmse_m": float(np.sqrt(np.mean(positions**2))),
            "rotation_max_deg": float(orientations.max()), "rotation_rmse_deg": float(np.sqrt(np.mean(orientations**2))),
            "first_excess_sensor_s": float(common[over[0]]) if len(over) else None,
            "position_max_sensor_s": float(common[np.argmax(positions)])}


def report(args, profile):
    cases = [name for name in ("off", "on", "off-repeat") if (args.output / name / "exit-code.txt").is_file()]
    results = {name: case_metrics(args.output / name) for name in cases}
    expected = count_topics(args.bag, profile)
    payload = {"bag": str(args.bag), "expected_counts": expected, "rate": args.rate,
               "cases": {name: item[0] for name, item in results.items()}}
    if "off" in results and "on" in results:
        off, on = results["off"], results["on"]
        payload["toggle"] = compare(off[1], on[1], args.position_tolerance, args.rotation_tolerance)
        payload["diagnostic_outputs_valid"] = (not off[0]["diagnostic_sizes_bytes"] and
            on[0].get("detailed_optimizations", 0) > 0 and on[0].get("incomplete_four_stage_optimizations") == 0)
        if off[0]["process"] and on[0]["process"]:
            cpu = {name: case[0]["process"]["user_s"] + case[0]["process"]["system_s"]
                   for name, case in (("off", off), ("on", on))}
            if cpu["off"] > 0:
                payload["performance"] = {"cpu_s": cpu, "cpu_overhead_percent": 100 * (cpu["on"] / cpu["off"] - 1),
                    "wall_difference_s": on[0]["process"]["wall_s"] - off[0]["process"]["wall_s"],
                    "diagnostic_total_bytes": sum(on[0]["diagnostic_sizes_bytes"].values())}
    if "off-repeat" in results:
        payload["off_repeat"] = compare(results["off"][1], results["off-repeat"][1],
                                        args.position_tolerance, args.rotation_tolerance)
        if "on" in results:
            payload["on_vs_off_repeat"] = compare(results["on"][1], results["off-repeat"][1],
                                                  args.position_tolerance, args.rotation_tolerance)
    payload["input_complete"] = all(case[0]["exit"] == 0 and case[0]["input_counts"] == expected
                                    for case in results.values())
    (args.output / "comparison.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return bool(payload["input_complete"] and payload.get("toggle", {}).get("passed") and
                payload.get("diagnostic_outputs_valid"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--cpus")
    parser.add_argument("--rate", type=float, default=1.)
    parser.add_argument("--backend-review", action="store_true")
    parser.add_argument("--focus", type=float, nargs=2, action="append", default=[])
    parser.add_argument("--frame-every", type=int, default=10)
    parser.add_argument("--optimization-every", type=int, default=20)
    parser.add_argument("--position-tolerance", type=float, default=1.e-4)
    parser.add_argument("--rotation-tolerance", type=float, default=1.e-3)
    parser.add_argument("--repeat-off", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    args.bag, args.output = args.bag.resolve(), args.output.resolve()
    profile = yaml.safe_load(args.profile.read_text(encoding="utf-8"))
    if not args.report_only:
        args.output.mkdir(parents=True)
        image_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", args.image], text=True).strip()
        (args.output / "image-id.txt").write_text(f"{image_id}\n", encoding="ascii")
        for name, enabled in [("off", False), ("on", True)] + ([("off-repeat", False)] if args.repeat_off else []):
            run_case(args, image_id, profile, name, enabled)
    return 0 if report(args, profile) else 1


if __name__ == "__main__":
    sys.exit(main())
