"""Prepare archived 508 observations for an isolated CUDA recheck using original logged INS seeds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from frame_geometry_audit import images_from_bag
from geometry_common import Capture, Trajectory, compose, rows, table, unpack_pose


def choose_fixed_seed(points, observed, shift_norm, pose_priors, k, dist):
    """Recover fixed-center pixels from seed magnitudes where reasonably constrained."""
    (centre, rotation), (old_centre, _) = pose_priors

    def project(p, rotation):
        cam = rotation.inv().apply(points-p)
        return cv2.projectPoints(cam,np.zeros(3),np.zeros(3),k,dist)[0].reshape(-1,2)

    def parameters(x):
        return centre+x[:3],rotation*Rotation.from_rotvec(x[3:])

    def fit_camera(x):
        residual=(project(*parameters(x))-observed).ravel()
        return np.r_[residual,1e-3*x]

    fit=least_squares(fit_camera,np.zeros(6),max_nfev=300,xtol=1e-13,ftol=1e-13,gtol=1e-13)
    p,r=parameters(fit.x)
    current_rmse=float(np.sqrt(np.mean((project(p,r)-observed)**2)))
    has_norm=np.isfinite(shift_norm)

    def fit_previous(c):
        delta=np.linalg.norm(project(c,r)-observed,axis=1)-shift_norm
        return np.r_[delta[has_norm],1e-4*(c-old_centre)]

    candidates=[]
    for start in (old_centre,2*p-old_centre):
        fit=least_squares(fit_previous,start,max_nfev=200,xtol=1e-13,ftol=1e-13,gtol=1e-13)
        pixels=project(fit.x,r)
        error=np.linalg.norm(pixels-observed,axis=1)-shift_norm
        cost=np.sqrt(np.mean(error[has_norm]**2)) if has_norm.any() else None
        candidates.append((fit.x,pixels,cost))
    selected=min(candidates,key=lambda x:(x[2] if x[2] is not None else np.inf)+1e-7*np.linalg.norm(x[0]-old_centre))
    ident=(len(points)>=8 and np.count_nonzero(has_norm)>=8 and current_rmse<.02 and selected[2]<.02)
    pixel_difference=float(np.max(np.linalg.norm(candidates[0][1]-candidates[1][1],axis=1)))
    both_sol=np.count_nonzero(has_norm)>=3 and len(points)>=3 and all(x[2] is not None and x[2]<.02 for x in candidates)
    if ident and (not both_sol or pixel_difference<=.10):
        lineage="constrained_seed_reconstruction"
    else:
        lineage="weak_or_ambiguous_seed_reconstruction"
    return selected[1],dict(seed_provenance=lineage,pnp_seed_rmse_px=current_rmse,
                            fixed_seed_magnitude_rmse_px=selected[2],fixed_branch_difference_px=pixel_difference)


def prepare(base, workspace,out):
    out.mkdir(parents=True,exist_ok=True)
    native=base/"map-point-tracking/xianghanback/shadow"
    captured=Capture(base/"backend-review-xianghanback-v2/on",base/"backend-factor-audit")
    log=[r for r in rows(native/"map_point_tracking_ablation.csv") if r["mode"]=="A"]
    assert len(log)==508
    wanted={}
    groups=defaultdict(list)
    for row in log:
        wanted[int(row["frame_id"])]=float(row["sensor_time"])
        wanted[int(row["previous_frame_id"])]=float(row["previous_sensor_time"])
        groups[int(row["frame_id"])].append(row)
    bag=workspace/"work/xianghanback-replay/xianghanback-ros2/xianghanback-ros2.db3"
    manifest=images_from_bag(bag,captured,wanted,out)
    traj=Trajectory(native/"trajectory.csv")
    extr=unpack_pose(captured.block(captured.factor(35)["blocks"][-1])["value"])
    frames=[]
    quality=[]
    for cur,records in groups.items():
        prev=int(records[0]["previous_frame_id"])
        previous_time = wanted[prev]+float(records[0]["state_time"])-wanted[cur]
        current_time=float(records[0]["state_time"])
        pose_priors=[compose(traj.at(t),extr) for t in (current_time,previous_time)]
        world=np.array([[float(r[f"world_{d}"]) for d in "xyz"] for r in records])
        seeds=np.array([[float(r[f"initial_{d}"]) for d in "xy"] for r in records])
        magnitudes=np.array([float(r["ins_translation_seed_shift_px"]) for r in records])
        predicted,diagnostics=choose_fixed_seed(world,seeds,magnitudes,pose_priors,captured.k,captured.dist)
        quality.append(dict(frame_id=cur,points=len(records),**diagnostics))
        input_points=[]
        for r,seed,fixed in zip(records,seeds,predicted):
            input_points.append(dict(landmark_id=int(r["landmark_id"]),order=int(r["point_order"]),
                                     previous=[float(r[f"previous_{d}"]) for d in "xy"],ins=seed.tolist(),
                                     fixed=fixed.tolist(),old_a1=int(r["accepted"]),
                                     old_forward=[float(r[f"tracked_{d}"]) for d in "xy"],
                                     old_reverse=[float(r[f"reverse_{d}"]) for d in "xy"]))
        frames.append(dict(frame_id=cur,previous_id=prev,sensor_time=wanted[cur],inputs=input_points,
                           t_provenance=diagnostics["seed_provenance"]))
    table(out/"fixed_seed_reconstruction.csv",quality)
    (out/"prior_508_plan.json").write_text(json.dumps(dict(frames=frames,
                images=[dict(id=i,path=f"/out/images/raw-{i}.png",header_ns=manifest[i][0]) for i in sorted(wanted)]),
                                   indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    prepare(args.workspace/"outputs/PA-LVIO-RViz2/init-refactor", args.workspace, args.out)
