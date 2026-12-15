"""Summarize shared inputs by image texture and motion, and compare a LiDAR relative-motion proxy."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import yaml

from analyze_map_tracking import percentile, pose_array, read, write


def scene_shadow(case):
    frames=defaultdict(lambda:defaultdict(list))
    for r in read(case/"map_point_tracking_ablation.csv"):
        frames[r["sensor_time"]][r["point_order"]].append(r)
    pose=pose_array(case/"trajectory.csv")
    rotation=Slerp(pose[:,0],Rotation.from_quat(pose[:,4:]))
    denominators=defaultdict(int)
    outcomes=defaultdict(list)
    for ts, inputs in frames.items():
        points=[]
        compens=[]
        pre_time=None
        for rows in inputs.values():
            ref=rows[0]
            pre_time=float(ref["previous_sensor_time"])
            prior=np.array([float(ref["previous_x"]),float(ref["previous_y"])])
            by_mode={r["mode"]:r for r in rows if r["accepted"]=="1"}
            chosen=next((by_mode[k] for k in ("B","D","A") if k in by_mode),None)
            texture=next((float(r["patch_texture_std"]) for r in rows if r["patch_texture_std"]!="nan"),np.nan)
            if chosen:
                target=np.array([float(chosen["tracked_x"]),float(chosen["tracked_y"])])
                points.append(np.linalg.norm(target-prior))
                rot_seed=next((r for r in rows if r["mode"]=="D" and r["prediction_source"]=="rotation_only"),None)
                if rot_seed is not None:
                    compens.append(np.linalg.norm(target-[float(rot_seed["initial_x"]),float(rot_seed["initial_y"])]))
            group=["whole_focus"]
            if np.isfinite(texture):
                group.append("low_contrast_std_lt8" if texture<8 else "contrast_std_ge8")
            else:
                group.append("texture_unmeasured")
            record=(by_mode,group)
            rows_group=outcomes[("pending",ts)]
            rows_group.append(record)
        fixed_groups=[]
        if points and np.median(points)>=12:
            fixed_groups.append("frame_median_flow_ge12px")
        if compens and percentile(compens,50)>=8:
            fixed_groups.append("frame_median_rotation_compensated_flow_ge8px")
        if pre_time is not None and pose[0,0]<=pre_time<float(ts)<=pose[-1,0]:
            angle=np.degrees((rotation(pre_time).inv()*rotation(float(ts))).magnitude())
            fixed_groups.append("published_rotation_ge1deg" if angle>=1 else "published_rotation_lt1deg")
        for selected,group in outcomes.pop(("pending",ts)):
            for name in group+fixed_groups:
                denominators[name]+=1
                for mode,r in selected.items():
                    outcomes[(name,mode)].append(r)
    results=[]
    for name,n in sorted(denominators.items()):
        for mode in "ABCDEF":
            r=outcomes[(name,mode)]
            results.append(dict(segment=name,mode=mode,inputs=n,accepted=len(r),accepted_percent=100*len(r)/n,
                                fb_p90_px=percentile([float(x["forward_backward_error"]) for x in r],90),
                                zncc_p50=percentile([float(x["photometric_score"]) for x in r],50)))
    return results


def lidar_relative(out, reference, original):
    source=read(original/"runtime-diagnostics/f2m_diagnostics.csv")
    ts={int(r["scan_id"]):float(r["scan_time_s"]) for r in source
        if r["optimization_id"]=="859" and r["stage"]=="local"}
    lidar=[r for r in read(reference/"f2m147_independent_map.csv") if r["reconstructed_map"]=="reconstructed_386_sources"
           and r["plane_subset"]=="all_retained" and r["use_prior"]=="1"]
    lidar.sort(key=lambda r: int(r["scan_id"]))
    ta,tb=[ts[int(r["scan_id"])] for r in lidar]
    xyz=np.array([[float(x) for x in r["p_xyz"].split()] for r in lidar])
    q=Rotation.from_quat([[float(x) for x in r["q_xyzw"].split()] for r in lidar])
    ref_delta=q[0].inv().apply(xyz[1]-xyz[0])
    ref_angle=q[0].inv()*q[1]
    snap=original/"runtime-diagnostics/backend-snapshots/optimization-859.yaml"
    graph=yaml.safe_load(snap.read_bytes())
    # The live Livox preprocessing converts the calibrated extrinsic. Use the
    # actual fixed xyz+xyzw block consumed by F2M, not the YAML input quaternion.
    raw=graph["parameters"][graph["factors"][146]["blocks"][1]]["value"]
    t=np.asarray(raw[:3])
    rb=Rotation.from_quat(raw[3:7])
    result=[]
    for p in sorted((out/"xianghanback").glob("?")):
        if not (p/"exit-code.txt").exists() or (p/"exit-code.txt").read_text().strip()!="0": continue
        a=pose_array(p/"trajectory.csv")
        if not (a[0,0]<=ta<tb<=a[-1,0]): continue

        # ROS 2 publishes FLU for both bases; local LiDAR solutions use FRD.
        body_q=Slerp(a[:,0],Rotation.from_quat(a[:,4:8]*[1.,-1.,-1.,1.]))([ta,tb])
        body_p=np.array([np.interp([ta,tb],a[:,0],a[:,i]) for i in (1,2,3)]).T*[1.,-1.,-1.]
        lid_q=body_q*rb
        lid_p=body_p+body_q.apply(t)
        delta=lid_q[0].inv().apply(lid_p[1]-lid_p[0])
        ca=lid_q[0].inv()*lid_q[1]
        result.append(dict(mode=p.name,scan_a=3780,scan_b=3872,time_a=ta,time_b=tb,
                           lidar_proxy_delta_m=np.linalg.norm(ref_delta),replay_delta_m=np.linalg.norm(delta),
                           local_translation_vector_error_m=np.linalg.norm(delta-ref_delta),
                           local_rotation_difference_deg=np.degrees((ca.inv()*ref_angle).magnitude()),
                           lidar_proxy_lineage="reconstructed_map_deskew_using_previous_R4_trajectory"))
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("previous_audit",type=Path)
    ap.add_argument("original_run",type=Path)
    args=ap.parse_args()
    shadow=args.out/"xianghanback/shadow"
    if (shadow/"exit-code.txt").exists() and (shadow/"exit-code.txt").read_text().strip()=="0":
        write(args.out/"shadow_scene_metrics.csv",scene_shadow(shadow))
    write(args.out/"lidar_relative_proxy.csv",lidar_relative(args.out,args.previous_audit,args.original_run))
