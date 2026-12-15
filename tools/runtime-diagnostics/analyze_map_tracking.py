"""Measure shared-frame tracking and independent replay without treating a private run as ground truth."""
import argparse
from collections import defaultdict
import csv
from itertools import groupby
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def read(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    if not records:
        return
    with path.open("w",encoding="utf-8",newline="") as stream:
        f=csv.DictWriter(stream,list(dict.fromkeys(k for row in records for k in row)))
        f.writeheader()
        f.writerows(records)


def percentile(values, level):
    valid=np.asarray(values,dtype=float)
    valid=valid[np.isfinite(valid)]
    return float(np.percentile(valid,level)) if len(valid) else np.nan


def median(rows, key):
    return percentile([float(r[key]) for r in rows],50)


def summed(rows, key):
    return sum(int(r[key]) for r in rows)


def bundle(rows, detail):
    n=summed(rows,"input")
    count=summed(rows,"accepted")
    valid=[r for r in detail if r["accepted"]=="1"]
    tested=summed(rows,"geometry_tested")
    examined=[r for r in detail if r["prediction_source"] == r["selected_candidate"] and r["forward_status"]=="1"]
    flow_rms=[float(r["forward_backward_error"]) for r in valid]
    result=dict(frames=len(rows),inputs=n,accepted=count,accept_pct=100*count/n if n else np.nan,
                fb_p50_px=percentile(flow_rms,50),fb_p90_px=percentile(flow_rms,90),
                patch_zncc_p50=median(valid,"photometric_score"),seed_p50_px=median(examined,"seed_offset"),
                seed_p90_px=percentile([float(r["seed_offset"]) for r in examined],90),
                geom_inliers=summed(rows,"geometry_inliers"),geom_tested=tested,
                geom_inlier_pct=100*summed(rows,"geometry_inliers")/tested if tested else np.nan,
                geom_usable_frames=sum(r["geometry_status"]=="usable" for r in rows),
                epipolar_p90_px=percentile([float(r["epipolar_error"]) for r in valid],90),
                accepted_epipolar_outliers=sum(r["geometry_inlier"]=="0" for r in valid),
                fallback=summed(rows,"fallback"),ins=summed(rows,"ins"),visual=summed(rows,"visual"),
                constant_velocity=summed(rows,"constant_velocity"),rotation=summed(rows,"rotation"),
                median_accepted_grid=median(rows,"grid_coverage"),median_track_ms=median(rows,"tracking_time_ms"),
                track_p90_ms=percentile([float(r["tracking_time_ms"]) for r in rows],90),
                cuda_calls_per_frame=summed(rows,"cuda_calls")/len(rows) if rows else np.nan,
                detail_inputs=len({(r["sensor_time"],r["landmark_id"]) for r in detail}),
                detail_accepted=len(valid))
    tracks=defaultdict(list)
    for r in valid:
        tracks[r["landmark_id"]].append(float(r["sensor_time"]))
    result["detail_track_span_p50_s"]=percentile([max(v)-min(v) for v in tracks.values()],50)
    return result


def pose_array(path):
    a=np.loadtxt(path)
    a=a[np.argsort(a[:,0],kind="stable")]
    _, unique=np.unique(a[::-1,0],return_index=True)
    return a[np.sort(len(a)-1-unique)]


def motion_stats(poses,first,interval=None):
    if interval is not None:
        poses=poses[(poses[:,0]-first>=interval[0])&(poses[:,0]-first<=interval[1])]
    if len(poses)<2:
        return dict(trajectory_samples=len(poses))
    delta_pos=np.linalg.norm(np.diff(poses[:,1:4],axis=0),axis=1)
    a=Rotation.from_quat(poses[:,4:8])
    steps=np.degrees((a[:-1].inv()*a[1:]).magnitude())
    span=np.linalg.norm(poses[:,1:4]-poses[0,1:4],axis=1)
    return dict(trajectory_samples=len(poses),coverage_start_s=poses[0,0]-first,coverage_end_s=poses[-1,0]-first,
                max_step_m=max(delta_pos),max_step_bag_s=poses[1+np.argmax(delta_pos),0]-first,
                jumps_over_10cm=int(np.count_nonzero(delta_pos>.1)),max_attitude_step_deg=max(steps),
                endpoint_displacement_m=span[-1],peak_displacement_m=max(span),
                peak_relative_attitude_deg=max(np.degrees((a[0].inv()*a).magnitude())))


def system(path, origin, poses):
    rt=path/"runtime-diagnostics"
    opt=read(rt/"optimization.csv")
    visual=read(rt/"visual.csv")
    visual_factors=[r for r in read(rt/"factor_statistics.csv") if r["family"].lower()=="visual" and r["stage"]=="after_second"]
    final=[r for r in opt if r["stage"]=="after_second"]
    near=[r for r in final if 1703981942.5<=float(r["sensor_time_s"])<=1703981945.5]
    log=(path/"offline.log").read_text(encoding="utf-8",errors="replace")
    feed=re.search(r"OFFLINE_INPUT imu=(\d+) images=(\d+) lidar=(\d+) bag_seconds=([\d.]+)",log)
    return dict(**motion_stats(poses,origin),imu_input=int(feed[1]),image_input=int(feed[2]),lidar_input=int(feed[3]),
                bag_seconds=float(feed[4]),wall_s=float((path/"wall-seconds.txt").read_text()),
                visual_frames=len(visual),keyframes=summed(visual,"new_keyframe"),
                frame_features_p50=median(visual,"features"),visual_factor_p50=median(visual_factors,"factor_count"),
                opt_rounds=len(final),opt_time_p50_ms=median(final,"solver_ms"),
                opt_correction_p90_m=percentile([float(r["delta_position_m"]) for r in final],90),
                focus_opt_correction_max_m=percentile([float(r["delta_position_m"]) for r in near],100))


def relative(a,b):
    # Common absolute sensor times. Align the two trajectories at the first simultaneous pose.
    if max(a[0,0],b[0,0])+1>=min(a[-1,0],b[-1,0]):
        return {}
    time=np.arange(max(a[0,0],b[0,0]), min(a[-1,0],b[-1,0]),.1)
    p=[np.stack([np.interp(time,x[:,0],x[:,k]) for k in (1,2,3)],axis=1) for x in (a,b)]
    q=[Slerp(x[:,0],Rotation.from_quat(x[:,4:8]))(time) for x in (a,b)]
    initial=q[0][0]*q[1][0].inv()
    pb=p[0][0]+initial.apply(p[1]-p[1][0])
    qb=initial*q[1]
    diff=np.linalg.norm(p[0]-pb,axis=1)
    aa=q[0][:-10].inv().apply(p[0][10:]-p[0][:-10])
    bb=qb[:-10].inv().apply(pb[10:]-pb[:-10])
    return dict(common_10hz_samples=len(time),position_vs_A_rmse_m=np.sqrt(np.mean(diff**2)),
                attitude_vs_A_rmse_deg=np.sqrt(np.mean(np.degrees((q[0].inv()*qb).magnitude())**2)),
                relative_motion_vs_A_1s_rmse_m=np.sqrt(np.mean(np.sum((aa-bb)**2,axis=1))))


def shadow_comparison(path, out, previous):
    summary=read(path/"map_point_tracking_summary.csv")
    selected=[r for r in summary if r["baseline_status_differences"] or r["origin"]=="shadow_cuda"]
    detail=read(path/"map_point_tracking_ablation.csv")
    result=[]
    for group in "ABCDEF":
        s=[r for r in selected if r["mode"]==group]
        d=[r for r in detail if r["mode"]==group]
        result.append(dict(mode=group,**bundle(s,d)))
    # "Shadow" must preserve exact input ordering and both CUDA buffers of A.
    assert all(r["baseline_status_differences"]=="0" and float(r["baseline_max_pixel_difference"])<1e-5
               for r in selected if r["mode"]=="A")
    key=lambda r:(r["sensor_time"],r["point_order"])
    inputs=defaultdict(dict)
    for r in detail:
        inputs[key(r)][r["mode"]]=tuple(r[field] for field in (
            "landmark_id","reference_frame_id","previous_sensor_time","previous_x","previous_y","world_x","world_y","world_z"))
    assert inputs and all(len(v)==6 and len(set(v.values()))==1 for v in inputs.values())
    write(out/"shadow_same_input_summary.csv",result)
    comparisons=[]
    exceptions=[]
    for k, frame_rows in groupby(sorted(detail,key=key),key=key):
        rr=list(frame_rows)
        a=next(x for x in rr if x["mode"]=="A")
        record=dict(sensor_time=k[0],point_order=k[1],landmark_id=a["landmark_id"],frame_id=a["frame_id"],
                    accept_A=int(a["accepted"]),A_geometry=a["geometry_inlier"],A_fb=a["forward_backward_error"])
        for mode in "BCDEF":
            match=next((x for x in rr if x["mode"]==mode and x["accepted"]=="1"),None)
            record[f"accept_{mode}"]=int(match is not None)
            if match is not None:
                record[f"geometry_{mode}"]=match["geometry_inlier"]
            if match is not None and a["accepted"]=="1":
                record[f"pixel_difference_{mode}_vs_A"]=np.linalg.norm(
                    [float(match[f"tracked_{c}"])-float(a[f"tracked_{c}"]) for c in ("x","y")])
        comparisons.append(record)
        if a["accepted"]=="1" and a["geometry_inlier"]=="0": exceptions.append(record)
    write(out/"shadow_point_decisions.csv",comparisons)
    write(out/"shadow_A_flow_pass_geometry_fail.csv",exceptions)
    aggregate=[]
    for mode in "BCDEF":
        common=[r for r in comparisons if r["accept_A"] and r[f"accept_{mode}"]]
        aggregate.append(dict(mode=mode,common=len(common),
            recoveries_from_A=sum(not r["accept_A"] and r[f"accept_{mode}"] for r in comparisons),
            lost_from_A=sum(r["accept_A"] and not r[f"accept_{mode}"] for r in comparisons),
            common_px_difference_p90=percentile([r[f"pixel_difference_{mode}_vs_A"] for r in common],90),
            common_gt_1px=sum(r[f"pixel_difference_{mode}_vs_A"]>1 for r in common),
            A_outlier_landmarks_reaccepted=sum(r[f"accept_{mode}"] for r in exceptions),
            A_outlier_matches_reaccepted_within_1px=sum(r.get(f"pixel_difference_{mode}_vs_A",np.inf)<=1 for r in exceptions)))
    write(out/"shadow_candidate_comparison.csv",aggregate)
    sensor=(1703981943.900234,1703981944.200349)
    ranks=[]
    for (_,order), block in groupby(sorted(detail,key=key),key=key):
        r=list(block)
        if not sensor[0]-.001 < float(r[0]["sensor_time"]) <= sensor[1]+.001: continue
        baseline=next(x for x in r if x["mode"]=="A")
        angle=next(x for x in r if x["mode"]=="D")
        z=np.linalg.norm([float(baseline[f"initial_{i}"])-float(angle[f"initial_{i}"]) for i in ("x","y")])
        record=dict(sensor_time=baseline["sensor_time"],previous_sensor_time=baseline["previous_sensor_time"],
                    landmark_id=baseline["landmark_id"],order=order,reference_frame_id=baseline["reference_frame_id"],
                    ins_vs_rotation_seed_px=z,ins_translation_seed_shift_px=baseline.get("ins_translation_seed_shift_px"),previous_x=baseline["previous_x"],previous_y=baseline["previous_y"])
        for m in "ABCDEF":
            m_rows=[x for x in r if x["mode"]==m]
            found=next((x for x in m_rows if x["accepted"]=="1"),None)
            record[f"{m}_accepted"]=int(found is not None)
            if found:
                for field in ("tracked_x","tracked_y","seed_offset","photometric_score","geometry_inlier","selected_candidate"):
                    record[f"{m}_{field}"]=found[field]
        ranks.append(record)
    write(out/"focus_landmark_comparison.csv",sorted(ranks,key=lambda x: -x["ins_vs_rotation_seed_px"]))
    if previous and ranks:
        compare_previous_cohort(previous,ranks,out,sensor)
    return result


def compare_previous_cohort(previous,ranks,out,sensor):
    history=[r for r in read(previous) if r["source_frame_id"]=="3869" and r["observation_frame_id"]=="3872"]
    raw_start=[r for r in ranks if abs(float(r["previous_sensor_time"])-sensor[0])<.001]
    raw_end=[r for r in ranks if abs(float(r["sensor_time"])-sensor[1])<.001]
    comparison=[]
    for r in history:
        original=np.array([float(r["raw_ref_x"]),float(r["raw_ref_y"])])
        near=sorted((np.linalg.norm(original-[float(x["previous_x"]),float(x["previous_y"])]),i) for i,x in enumerate(raw_start))
        if not near:
            comparison.append(dict(historical_landmark=r["landmark_id"],status="missing_reference_track_inputs"))
            continue
        distance,i=near[0]
        unique=distance<=3 and (len(near)<2 or near[1][0]>distance+2)
        row=dict(historical_landmark=r["landmark_id"],reference_pixel_distance_px=distance,
                 status="nearby_unique_pixel" if unique else "not_matched")
        if unique:
            assigned=raw_start[i]["landmark_id"]
            row["new_landmark"]=assigned
            endpoint=next((x for x in raw_end if x["landmark_id"]==assigned),None)
            for mode in "ABCDEF":
                if endpoint and endpoint[f"{mode}_accepted"]:
                    diff=[float(endpoint[f"{mode}_tracked_{j}"])-float(r[f"raw_obs_{j}"]) for j in ("x","y")]
                    row[f"{mode}_endpoint_difference_px"]=np.linalg.norm(diff)
        comparison.append(row)
    write(out/"historical_cohort_pixel_crosswalk.csv",comparison)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    parser.add_argument("--previous-frame-geometry",type=Path)
    ns=parser.parse_args()
    out=ns.run_dir
    summaries=[]; segments=[]
    windows={"xianghanback":{"stop":[43,53.8],"restart":[54,57],"focus":[386,390]},
             "huajiaback":{"stop":[46.2,69.95],"restart":[72,74],"entry":[38,42]},
             "convert":{"early":[0,10],"late":[20,49]}}
    for name, intervals in windows.items():
        scenario=out/name
        start_pose=None
        for case in sorted(p for p in scenario.glob("?") if p.is_dir()):
            if not (case/"exit-code.txt").is_file() or (case/"exit-code.txt").read_text().strip()!="0": continue
            t0=float((case/"sensor-origin.txt").read_text())
            pose=pose_array(case/"trajectory.csv")
            if case.name=="A": start_pose=pose
            summary=read(case/"map_point_tracking_summary.csv")
            detail=read(case/"map_point_tracking_ablation.csv")
            summaries.append(dict(scenario=name,mode=case.name,**bundle(summary,detail),**system(case,t0,pose),
                                  **(relative(start_pose,pose) if start_pose is not None else {})))
            for label, bounds in intervals.items():
                sub=[r for r in summary if bounds[0]<=float(r["sensor_time"])-t0<=bounds[1]]
                det=[r for r in detail if bounds[0]<=float(r["sensor_time"])-t0<=bounds[1]]
                segments.append(dict(scenario=name,mode=case.name,window=label,**bundle(sub,det),**motion_stats(pose,t0,bounds)))
    write(out/"system_comparison.csv",summaries)
    write(out/"scene_segment_comparison.csv",segments)
    shadow=out/"xianghanback/shadow"
    if (shadow/"exit-code.txt").is_file() and (shadow/"exit-code.txt").read_text().strip()=="0":
        shadow_comparison(shadow,out,ns.previous_frame_geometry)


if __name__=="__main__":
    main()
