"""Summarize serial PA-LVIO trajectories without treating a reference replay as ground truth."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import yaml

from analyze_map_tracking import motion_stats, pose_array
from geometry_common import rows, table

FOCUS = (1703981942.5,1703981945.5)
WINDOWS = {"xianghanback":{"rollover_387s":(386,390),"stationary":(43,53.8),"restart":(54,57)},
           "huajiaback":{"stationary":(46.2,69.95),"restart":(72,74),"entry":(38,42)},
           "convert":{"startup":(0,15),"later":(20,49.3)}}


def values(records, key, p=50):
    array=np.array([float(r[key]) for r in records if r.get(key) not in (None,"")])
    array=array[np.isfinite(array)]
    return float(np.percentile(array,p)) if len(array) else np.nan


def as_pose(a,t):
    return np.array([np.interp(t,a[:,0],a[:,i]) for i in (1,2,3)]).T,Slerp(
        a[:,0],Rotation.from_quat(a[:,4:8]))(t)


def common_metrics(a,b,times,origin):
    pa,qa=as_pose(a,times)
    pb,qb=as_pose(b,times)
    rot=qa[0]*qb[0].inv()
    aligned=pa[0]+rot.apply(pb-pb[0])
    raw=np.linalg.norm(pa-pb,axis=1)
    error=np.linalg.norm(pa-aligned,axis=1)
    angle=np.degrees((qa.inv()*(rot*qb)).magnitude())
    relative_a=qa[:-10].inv().apply(pa[10:]-pa[:-10])
    relative_b=qb[:-10].inv().apply(pb[10:]-pb[:-10])
    relative=np.linalg.norm(relative_a-relative_b,axis=1)
    first=lambda m:float(times[np.flatnonzero(m)[0]]-origin) if np.any(m) else None
    focus=(times>=FOCUS[0])&(times<=FOCUS[1])
    return dict(samples=len(times),raw_position_rmse_m=np.sqrt(np.mean(raw**2)),
                initial_pose_aligned_rmse_m=np.sqrt(np.mean(error**2)),max_aligned_position_difference_m=max(error),
                aligned_attitude_rmse_deg=np.sqrt(np.mean(angle**2)),
                relative_translation_1s_disagreement_rmse_m=np.sqrt(np.mean(relative**2)),
                first_aligned_difference_over_10cm_s=first(error>.1),
                absolute_diff_focus_rms_m=np.sqrt(np.mean(raw[focus]**2)) if focus.any() else None)


def line_metric(pose,origin):
    # A path-shape proxy only. Curved motion and the fitted line can both affect it.
    selected=pose[(pose[:,0]-origin>70)&(pose[:,0]-origin<320),1:3]
    if len(selected)<10:
        return dict(lateral_line_p95_m=np.nan)
    centred=selected-selected.mean(axis=0)
    _,_,v=np.linalg.svd(centred,full_matrices=False)
    lateral=np.abs(centred@v[-1,:])
    return dict(lateral_line_p95_m=np.percentile(lateral,95))


def run_metrics(path,result,pose,origin):
    rtd=path/"runtime-diagnostics"
    f=list(rows(path/"map_point_pyramid_factorial_frame.csv"))
    visual=list(rows(rtd/"visual.csv"))
    optimization=list(rows(rtd/"optimization.csv"))
    opt=[r for r in optimization if r["stage"]=="after_second"]
    focus=[r for r in opt if FOCUS[0]<=float(r["sensor_time_s"])<=FOCUS[1]]
    visual_factors=[r for r in rows(rtd/"factor_statistics.csv")
                    if r["family"].lower()=="visual" and r["stage"]=="after_second"]
    count=lambda rr,k: sum(int(r[k]) for r in rr)
    points=count(f,"input")
    mode=path.name[:2]
    if path.name.startswith("A1_"): mode="A1"
    return dict(scenario=result["scenario"],case=path.name,group=mode,wall_s=result["wall_s"],
                imu=result["fed"]["imu"],images=result["fed"]["images"],lidar=result["fed"]["lidar"],
                input_complete=result["input_complete"],opt_rounds=len(opt),keyframes=count(visual,"new_keyframe"),
                input_points=points,accepted_points=count(f,"accepted"),
                tracking_success_pct=100*count(f,"accepted")/points if points else np.nan,
                map_points_per_frame_p50=values(f,"accepted"),vision_points_per_frame_p50=values(visual,"features"),
                visual_factors_per_window_p50=values(visual_factors,"factor_count"),
                tracking_ms_p50=values([r for r in f if int(r["input"])],"tracking_time_ms"),
                tracking_ms_p90=values([r for r in f if int(r["input"])],"tracking_time_ms",90),
                solver_ms_p50=values(opt,"solver_ms"),solver_ms_p90=values(opt,"solver_ms",90),
                focus_opt_correction_max_m=values(focus,"delta_position_m",100),
                **motion_stats(pose,origin),**line_metric(pose,origin))


def verify_configurations(group_results):
    out={}
    for scenario, runs in group_results.items():
        base=None
        signature=None
        for path,result in runs:
            config=yaml.safe_load((path/"config.yaml").read_text())
            for key in ("map_point_factorial_seed","map_point_factorial_max_level"):
                config["visual"].pop(key)
            if base is None:
                base=config
                signature=(result["image"],result["cpuset"],result["fed"])
            if base!=config or signature!=(result["image"],result["cpuset"],result["fed"]):
                raise ValueError(f"Replay parameters or input stream differed in {path}")
        out[scenario]=dict(equal_except_seed_and_level=True, runs=len(runs),same_image=signature[0],
                           cpuset=signature[1],fed=signature[2])
    return out


def lidar_proxy(base,pose_cases):
    prev=base/"frame-geometry-audit"
    native=base/"backend-review-xianghanback-v2/on/runtime-diagnostics"
    with (native/"backend-snapshots/optimization-859.yaml").open(encoding="utf-8") as f:
        snap=yaml.safe_load(f)
    ext=snap["parameters"][snap["factors"][146]["blocks"][1]]["value"]
    rbl=Rotation.from_quat(ext[3:7])
    tbl=np.asarray(ext[:3])
    observed=[r for r in rows(prev/"f2m147_independent_map.csv") if r["reconstructed_map"]=="reconstructed_386_sources"
              and r["plane_subset"]=="all_retained" and r["use_prior"]=="1"]
    observed.sort(key=lambda r:int(r["scan_id"]))
    clocks={int(r["scan_id"]):float(r["scan_time_s"]) for r in rows(native/"f2m_diagnostics.csv")
            if r["optimization_id"]=="859" and r["stage"]=="local"}
    times=[clocks[int(r["scan_id"])] for r in observed]
    ref_p=np.array([[float(t) for t in r["p_xyz"].split()] for r in observed])
    ref_r=Rotation.from_quat([[float(t) for t in r["q_xyzw"].split()] for r in observed])
    ref_delta=ref_r[0].inv().apply(ref_p[1]-ref_p[0])
    ref_rdelta=ref_r[0].inv()*ref_r[1]
    entries=[]
    for name,pose in pose_cases.items():
        if pose[0,0]>times[0] or pose[-1,0]<times[1]: continue
        body_p,body_r=as_pose(pose,times)
        body_p=body_p*[1,-1,-1]
        body_r=Rotation.from_quat(body_r.as_quat()*[1,-1,-1,1])
        lidar_p=body_p+body_r.apply(tbl)
        lidar_r=body_r*rbl
        delta=lidar_r[0].inv().apply(lidar_p[1]-lidar_p[0])
        rdelta=lidar_r[0].inv()*lidar_r[1]
        entries.append(dict(case=name,scan_a=3780,scan_b=3872,start_s=times[0],end_s=times[1],
            proxy_length_m=np.linalg.norm(ref_delta),trajectory_length_m=np.linalg.norm(delta),
            local_translation_disagreement_m=np.linalg.norm(delta-ref_delta),
            relative_rotation_disagreement_deg=np.degrees((rdelta.inv()*ref_rdelta).magnitude()),
            provenance="previous_reconstructed_map_deskewed_with_R4_pose_not_external_truth"))
    return entries


def analyze(output,base):
    metrics=[]; slices=[]; cases={}; pairs=[]
    for name,segments in WINDOWS.items():
        poses={}
        for p in sorted((output/name).glob("*")):
            result_path=p/"result.json"
            if not result_path.is_file() or p.name=="shadow": continue
            result=json.loads(result_path.read_text())
            if result["exit_code"] or not result.get("input_complete"): continue
            cases.setdefault(name,[]).append((p,result))
            x=pose_array(p/"trajectory.csv")
            origin=float((p/"sensor-origin.txt").read_text())
            poses[p.name]=x
            metrics.append(run_metrics(p,result,x,origin))
            for label,interval in segments.items():
                slices.append(dict(scenario=name,case=p.name,window=label,
                                   **motion_stats(x,origin,interval)))
        if len(poses)>1:
            names=list(poses)
            t=np.arange(max(p[0,0] for p in poses.values()),min(p[-1,0] for p in poses.values()),.1)
            for first,second in combinations(names,2):
                control=first.startswith("A1") and second.startswith("A1")
                if not control and not(first=="A1_INS_L1" or second=="A1_INS_L1"):
                    continue
                pairs.append(dict(scenario=name,first=first,second=second,kind="A1_repeat" if control else "vs_A1",
                                  **common_metrics(poses[first],poses[second],t,origin)))
        if name=="xianghanback" and poses:
            table(output/"pyramid_lidar_proxy.csv",lidar_proxy(base,poses))
    table(output/"pyramid_full_replay_summary.csv",metrics)
    table(output/"pyramid_trajectory_windows.csv",slices)
    if pairs:
        table(output/"pyramid_repeatability.csv",pairs)
    (output/"pyramid_config_equivalence.json").write_text(
        json.dumps(verify_configurations(cases),indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("previous_runs",type=Path)
    args=parser.parse_args()
    analyze(args.output,args.previous_runs)
