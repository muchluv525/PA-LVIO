"""Fixed visual geometry, paired summaries and frame-block factorial inference."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from geometry_common import camera_geometry, rows, table
from map_pyramid_factorial_replay import LABELS, validate_shadow


GROUP = {g:i for i,g in enumerate(LABELS)}
CONTRASTS = {
    "L3_minus_L1_average": [-1,1,-1,1,-1,1],
    "fixed_center_minus_INS_average": [-1,-1,1,1,0,0],
    "unseeded_minus_INS_average": [-1,-1,0,0,1,1],
    "unseeded_minus_fixed_center_average": [0,0,-1,-1,1,1],
    "interaction_A_minus_T": [-1,1,1,-1,0,0],
    "interaction_A_minus_N": [-1,1,0,0,1,-1],
    "pyramid_effect_INS": [-1,1,0,0,0,0],
    "pyramid_effect_fixed_center": [0,0,-1,1,0,0],
    "pyramid_effect_unseeded": [0,0,0,0,-1,1],
    "fixed_center_minus_INS_L1": [-1,0,1,0,0,0],
    "fixed_center_minus_INS_L3": [0,-1,0,1,0,0],
}
for k in list(CONTRASTS)[:4]:
    CONTRASTS[k] = np.asarray(CONTRASTS[k],dtype=float)/(3 if k.startswith("L3") else 2)


def arr(records,a,b):
    return np.array([[float(x[a]),float(x[b])] for x in records])


def finite(records, key, p=50):
    x=np.array([float(r[key]) for r in records if r.get(key) not in (None,"")])
    x=x[np.isfinite(x)]
    return float(np.percentile(x,p)) if len(x) else np.nan


def grid_count(points, width, height):
    cell=np.clip(np.floor(points/np.array([width/4,height/4])),0,3)
    return int(len(np.unique(cell,axis=0)))


def sampson(f, a,b):
    a=np.c_[a,np.ones(len(a))]
    b=np.c_[b,np.ones(len(b))]
    left=a@f.T
    right=b@f
    return np.abs(np.sum(b*left,axis=1))/np.sqrt(np.maximum(1e-18,np.sum(left[:,:2]**2+right[:,:2]**2,axis=1)))


def common_geometry(frame_id,data,k,d,size):
    """Learn geometry using only fixed, group-neutral train points, then score fixed holdouts."""
    shared = {g:{int(r["point_order"]):r for r in data[g] if r["accepted"]=="1"} for g in LABELS}
    ids=np.array(sorted(set.intersection(*(set(x) for x in shared.values()))),dtype=int)
    width,height=size
    reason="insufficient_common_support"
    cv2.setRNGSeed(859)
    rng=np.random.default_rng(859+int(frame_id))
    ordering=rng.permutation(ids)
    n=len(ordering)
    nt=max(0,min(n-4,round(n*.65)))
    train,test=np.sort(ordering[:nt]),np.sort(ordering[nt:])
    manifest=[dict(frame_id=frame_id,point_order=int(i),landmark_id=shared["A1"][i]["landmark_id"],
                   subset=subset) for subset,points in [("train",train),("holdout",test)] for i in points]
    all_metrics=[]
    positions={g: arr([shared[g][i] for i in ids],"forward_pixel_x","forward_pixel_y") for g in LABELS}
    source=arr([shared["A1"][i] for i in ids],"previous_pixel_x","previous_pixel_y")
    model, fit_count = None,0
    if nt>=12 and len(test)>=4:
        ind = np.searchsorted(ids,train)
        target_median=np.median(np.stack([positions[g][ind] for g in LABELS]),axis=0)
        prev=source[ind]
        a=cv2.undistortPoints(prev.reshape(-1,1,2),k,d,P=k).reshape(-1,2)
        q=cv2.undistortPoints(target_median.reshape(-1,1,2),k,d,P=k).reshape(-1,2)
        if min(grid_count(a,width,height),grid_count(q,width,height))<5:
            reason="limited_train_coverage"
        else:
            f,mask=cv2.findFundamentalMat(a,q,cv2.FM_RANSAC,1.5,.99,500)
            if f is None or f.shape!=(3,3) or mask is None:
                reason="no_fundamental"
            else:
                use=mask.ravel().astype(bool)
                fit_count=np.count_nonzero(use)
                if fit_count < max(10,.65*nt):
                    reason="weak_fundamental"
                elif min(grid_count(a[use],width,height),grid_count(q[use],width,height))<5:
                    reason="limited_inlier_coverage"
                else:
                    _,h=cv2.findHomography(a[use],q[use],cv2.RANSAC,2.,maxIters=300,confidence=.99)
                    if h is not None and np.count_nonzero(h)>=.85*fit_count:
                        reason="homography_dominant"
                    else:
                        model=f
                        reason="usable"
    common_xyz=np.array([[float(shared["A1"][i][f"map_point_world_{c}"]) for c in "xyz"] for i in ids])
    for g in LABELS:
        tested, inliers=0,0
        tested_holdout, inliers_holdout=0,0
        herr=[]
        per_point={int(r["point_order"]):r for r in data[g]}
        for r in data[g]:
            r["geometry_model_valid"]=int(model is not None)
            r["geometry_reason"]=reason
            r["epipolar_error"]=""
            r["geometry_inlier"]=-1
        if model is not None:
            eligible=[r for r in data[g] if r["accepted"]=="1"]
            a=cv2.undistortPoints(arr(eligible,"previous_pixel_x","previous_pixel_y").reshape(-1,1,2),k,d,P=k).reshape(-1,2)
            b=cv2.undistortPoints(arr(eligible,"forward_pixel_x","forward_pixel_y").reshape(-1,1,2),k,d,P=k).reshape(-1,2)
            holdouts=set(test)
            for r,e in zip(eligible,sampson(model,a,b)):
                r["epipolar_error"]=float(e)
                r["geometry_inlier"]=int(e<=2.)
                tested+=1
                inliers+=r["geometry_inlier"]
                if int(r["point_order"]) in holdouts:
                    tested_holdout+=1
                    inliers_holdout+=r["geometry_inlier"]
                    herr.append(e)
        row = dict(frame_id=frame_id, experiment_group=g, common_points=n, train=len(train), holdout=len(test),
                   geometry_model_valid=int(model is not None), geometry_reason=reason, fundamental_ransac_train_inliers=fit_count,
                   geom_tested=tested, geom_inliers=inliers, geom_holdout_tested=tested_holdout, geom_holdout_inliers=inliers_holdout,
                   epipolar_holdout_p50=float(np.percentile(herr,50)) if herr else np.nan,
                   epipolar_holdout_p90=float(np.percentile(herr,90)) if herr else np.nan,
                   pnp_train_inliers=0, pnp_holdout_p50=np.nan,pnp_holdout_p90=np.nan)
        if nt>=12 and len(test)>=4:
            fit=np.searchsorted(ids,train); evaluate=np.searchsorted(ids,test)
            cv2.setRNGSeed(859)
            ok,rv,tv,inlier=cv2.solvePnPRansac(np.ascontiguousarray(common_xyz[fit]),np.ascontiguousarray(positions[g][fit]),k,d,
                   iterationsCount=300,reprojectionError=2.5,confidence=.995,flags=cv2.SOLVEPNP_EPNP)
            if ok and inlier is not None and len(inlier)>=6:
                predicted,_=cv2.projectPoints(common_xyz[evaluate],rv,tv,k,d)
                errors=np.linalg.norm(predicted.reshape(-1,2)-positions[g][evaluate],axis=1)
                row.update(pnp_train_inliers=len(inlier),pnp_holdout_p50=float(np.percentile(errors,50)),
                           pnp_holdout_p90=float(np.percentile(errors,90)))
                for i,e in zip(test,errors):
                    per_point[i]["pnp_holdout_error_px"]=float(e)
        all_metrics.append(row)
    return all_metrics,manifest


def bootstrap(values,weights, metric, mode="frames", for_pooled=True):
    """Frame-cluster or length-three circular block-cluster bootstrap."""
    if len(values)<3:
        sampled=None
    else:
        rng=np.random.default_rng(859)
        if mode=="frames":
            idx=rng.integers(len(values),size=(5000,len(values)))
        else:
            start=rng.integers(len(values),size=(5000,int(np.ceil(len(values)/3))))
            idx=((start[:,:,None]+np.arange(3))%len(values)).reshape(5000,-1)[:,:len(values)]
        sampled=np.sum(values[idx],axis=1)/np.sum(weights[idx],axis=1)
    mean=np.sum(values,axis=0)/np.sum(weights,axis=0)
    estimates=[]
    for name, coeff in CONTRASTS.items():
        point=mean@coeff
        quantile=np.percentile(sampled@coeff,[2.5,97.5]) if sampled is not None else [np.nan,np.nan]
        estimates.append(dict(metric=metric,contrast=name,estimate=float(point),
                              ci95_low=float(quantile[0]),ci95_high=float(quantile[1]),
                              clusters=len(values),bootstrap=mode,replicates=5000 if sampled is not None else 0,
                              weight="point_trials" if for_pooled else "equal_frame"))
    return estimates


def coverage_scene(frame_id,point_groups):
    accepted=[r for r in point_groups["A1"] if r["accepted"]=="1"]
    values=[np.hypot(float(x["forward_pixel_x"])-float(x["previous_pixel_x"]),
                     float(x["forward_pixel_y"])-float(x["previous_pixel_y"])) for x in accepted]
    return "median_motion_ge12px" if values and np.median(values)>=12 else "median_motion_lt12px"


def summarize_group(name,d,frame,geometry,scope):
    take=[r for r in d if r["accepted"]=="1"]
    available=[r for r in frame if int(r["input"])]
    count=lambda key:sum(int(r[key]) for r in frame)
    gsum=lambda key:sum(int(r[key]) for r in geometry)
    trials=count("input")
    metrics=dict(scope=scope,experiment_group=name,frames=len(frame),trials=trials,forward=count("forward"),
                 reverse=count("reverse"),fb_pass=count("fb_pass"),outside=count("outside"),accepted=count("accepted"),
                 rejected=count("rejected"),success_pct=100*count("accepted")/trials if trials else np.nan,
                 fb_p50=finite(take,"forward_backward_error"),fb_p90=finite(take,"forward_backward_error",90),
                 fb_max=finite(take,"forward_backward_error",100),seed_p50=finite(take,"seed_shift"),
                 seed_p90=finite(take,"seed_shift",90),zncc_p50=finite(take,"patch_zncc"),
                 zncc_p90=finite(take,"patch_zncc",90),texture_p50=finite(d,"patch_texture_std"),
                 median_grid_coverage=finite(available,"grid_coverage"),
                 geom_usable_frames=gsum("geometry_model_valid"),geom_tested=gsum("geom_tested"),geom_inliers=gsum("geom_inliers"),
                 geom_holdout_tested=gsum("geom_holdout_tested"),geom_holdout_inliers=gsum("geom_holdout_inliers"),
                 epipolar_p50=finite(take,"epipolar_error"),epipolar_p90=finite(take,"epipolar_error",90),
                 pnp_usable_frames=sum(int(r["pnp_train_inliers"])>0 for r in geometry),
                 pnp_holdout_median_frame_p90=finite(geometry,"pnp_holdout_p90"))
    metrics["geom_holdout_inlier_pct"]=(100*metrics["geom_holdout_inliers"]/metrics["geom_holdout_tested"]
                                       if metrics["geom_holdout_tested"] else np.nan)
    for k in ("seed_ms","upload_ms","download_ms","forward_ms","reverse_ms","tracking_time_ms","cuda_calls"):
        metrics[k+"_p50"]=finite(available,k)
        metrics[k+"_p90"]=finite(available,k,90)
    return metrics


def shadow_analysis(path,out):
    qa=validate_shadow(path)
    d=list(rows(path/"map_point_pyramid_factorial_raw.csv"))
    f=list(rows(path/"map_point_pyramid_factorial_frame.csv"))
    p=yaml.safe_load((path/"config.yaml").read_text(encoding="utf-8"))
    k,dist=camera_geometry(p)
    resolution=p["visual"]["resolution"]
    size=tuple(q//2 if the_half else q for q,the_half in zip(resolution,[p["ros"]["resize_image_to_half"]]*2))
    frames=defaultdict(lambda:defaultdict(list))
    for r in d:
        frames[r["frame_id"]][r["experiment_group"]].append(r)
    paired=[r for r in f if r["frame_id"] in frames]
    geometry=[]; split_manifest=[]
    scopes={}; stats=[]; detailed=[]
    frames_data={r["frame_id"]:{} for r in paired}
    for r in paired:
        frames_data[r["frame_id"]][r["experiment_group"]]=r
    for fid, groups in sorted(frames.items(),key=lambda x:int(x[0])):
        models,split=common_geometry(fid,groups,k,dist,size)
        geometry.extend(models)
        split_manifest.extend(split)
        scopes[fid]=coverage_scene(fid,groups)
        detailed.extend(x for g in LABELS for x in groups[g])
        stats.extend(summarize_group(g,groups[g],[frames_data[fid][g]],
                     [next(r for r in models if r["experiment_group"]==g)],"frame_"+fid) for g in LABELS)
    summaries=[]
    for scenario in ["focus_all","median_motion_ge12px","median_motion_lt12px"]:
        ids=[x for x in scopes if scenario=="focus_all" or scopes[x]==scenario]
        for g in LABELS:
            summaries.append(summarize_group(g,[r for x in ids for r in frames[x][g]],
                [frames_data[x][g] for x in ids],
                [r for r in geometry if r["frame_id"] in ids and r["experiment_group"]==g],scenario))
    base=summaries[0]["tracking_time_ms_p50"]
    for row in summaries:
        row["median_ms_change_vs_A1"]=row["tracking_time_ms_p50"]-base if row["scope"]=="focus_all" else None
    ids=sorted(frames,key=int)
    counts=np.array([[int(frames_data[f][g]["accepted"]) for g in LABELS] for f in ids])
    denom=np.array([[int(frames_data[f][g]["input"]) for g in LABELS] for f in ids])
    assert np.all(denom==denom[:,:1]),"Same-input point counts differ"
    outcomes=bootstrap(counts*100.,denom,"success_percentage_points")
    outcomes+=bootstrap(counts*100.,denom,"success_percentage_points",mode="blocks3")
    times=np.array([[float(frames_data[f][g]["tracking_time_ms"]) for g in LABELS] for f in ids])
    outcomes+=bootstrap(times,np.ones_like(times),"elapsed_ms",for_pooled=False)
    for metric in ("forward_backward_error","seed_shift","patch_zncc","epipolar_error"):
        sample=[]; sizes=[]
        for f in ids:
            groups=frames[f]
            good={g:{int(r["point_order"]):float(r[metric]) for r in groups[g]
                    if r["accepted"]=="1" and r.get(metric) not in (None,"") and np.isfinite(float(r[metric]))}
                  for g in LABELS}
            keys=set.intersection(*(set(x) for x in good.values()))
            if keys:
                sample.append([sum(good[g][i] for i in sorted(keys)) for g in LABELS])
                sizes.append([len(keys)]*len(LABELS))
        if sample:
            outcomes+=bootstrap(np.asarray(sample),np.asarray(sizes),metric)
    table(out/"map_point_pyramid_factorial.csv",detailed)
    table(out/"map_point_pyramid_factorial_summary.csv",summaries+stats)
    table(out/"pyramid_frame_geometry.csv",geometry)
    if split_manifest:
        table(out/"pyramid_fixed_train_holdout.csv",split_manifest)
    table(out/"pyramid_effects.csv",outcomes)
    print(json.dumps(qa,indent=2))
    return summaries


def historical(path, out):
    """Retain previous frozen 16 independently of the new IDs and 508-observation input."""
    r=list(rows(path))
    targets={"full_pose_l1":"A1","full_pose_l3":"A3","fixed_center_l1":"T1","fixed_center_l3":"T3",
             "unseeded_l1":"N1","unseeded_l3":"N3"}
    tracked=defaultdict(dict)
    for x in r:
        if x["mode"] in targets:
            g=targets[x["mode"]]
            k=int(x["landmark_id"])
            t=tracked[k].setdefault(g,[])
            t.append(x)
    estimates=[]
    for k,array in sorted(tracked.items()):
        if set(array)!=set(LABELS): continue
        passes={}
        for g,v in array.items():
            result=next((x for x in v if x["step_target_image"]=="3872"),None)
            passes[g]=int(result is not None and result["accepted"]=="1")
        if passes["A1"]==0:
            if passes["T1"] and passes["A3"]:
                label="both_each_sufficient"
            elif passes["T1"]:
                label="fixed_center_sufficient_at_L1"
            elif passes["A3"]:
                label="deeper_INS_sufficient"
            elif passes["T3"]:
                label="combined_fixed_center_and_deeper"
            elif passes["N3"]:
                label="unseeded_deep_only"
            else:
                label="not_rescued_in_any_group"
        else:
            label="A1_accepted"
        estimates.append(dict(historical_landmark_id=k,**passes,classification=label,
            ins_translation_seed_shift_last_step_px=next((x["ins_translation_seed_shift_px"] for g in LABELS
             for x in array[g] if x["step_target_image"]=="3872"),None)))
    if len(estimates)!=16:
        raise ValueError(f"Expected 16 frozen historical points, got {len(estimates)}")
    table(out/"historical_16_factorial.csv",estimates)
    previous=out/"prior-508/prior_508_cuda.csv"
    if previous.is_file():
        records=list(rows(previous))
        summary=[]
        for g in LABELS:
            trial=[x for x in records if x["experiment_group"]==g]
            assert len(trial)==508, (g,len(trial))
            good=sum(x["accepted"]=="1" for x in trial)
            a1_mismatch=sum(x["accepted"]!=x["old_a1_accepted"] for x in trial) if g=="A1" else None
            summary.append(dict(experiment_group=g,input=len(trial),accepted=good,success_pct=100*good/len(trial),
                                A1_status_mismatches=a1_mismatch,
                                A1_forward_max_delta_px=finite(trial,"old_a1_forward_delta_px",100),
                                A1_reverse_max_delta_px=finite(trial,"old_a1_reverse_delta_px",100),
                                seed_provenance=" ".join(f"{key}:{n}" for key,n in Counter(x["seed_provenance"] for x in trial).items())))
        table(out/"prior_508_cuda_summary.csv",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--frozen-16",type=Path)
    args=parser.parse_args()
    shadow_analysis(args.output/"xianghanback/shadow",args.output)
    if args.frozen_16:
        historical(args.frozen_16,args.output)
