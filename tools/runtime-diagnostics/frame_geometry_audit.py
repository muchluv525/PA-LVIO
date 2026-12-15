"""Read the three recorded frames and generate exact-snapshot geometry and ablation inputs."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import yaml

from geometry_common import Capture, Cdr, compact, compose, connect, relative, rows, table, unpack_pose


def images_from_bag(bag, capture, wanted, out):
    image_dir = out/"images"
    image_dir.mkdir(exist_ok=True)
    low, high = min(wanted.values()),max(wanted.values())
    offset = 1783564169.9235227 + 387.793 - 1703981944.200349
    images = {}
    with connect(bag) as conn:
        topic, = conn.execute("select id from topics where name=?", (capture.profile["ros"]["image_topic"],)).fetchone()
        # Keep both signed sensor and bag times. SQL only selects a small range.
        select = """select timestamp,data from messages where topic_id=? and timestamp between ? and ?
                    order by timestamp,id"""
        query = list(conn.execute(select, (topic,round((low+offset-1)*1e9),round((high+offset+1)*1e9))))
        first, = conn.execute("select count(*) from messages where topic_id=? and timestamp<?",(topic,query[0][0])).fetchone()
        for i, (rx,data) in enumerate(query,first):
            c = Cdr(data)
            ns, frame = c.header()
            stamp = ns*1e-9
            if not low-.02 <= stamp <= high+.02:
                continue
            format_ = c.string()
            n = c.get("I",4)
            payload = np.frombuffer(data[c.pos:c.pos+n],dtype=np.uint8)
            gray = format_.split(";")[0] in ("mono8","8UC1")
            im = cv2.imdecode(payload,cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
            if capture.profile["ros"]["resize_image_to_half"]:
                im = cv2.resize(im, (im.shape[1]//2,im.shape[0]//2), interpolation=cv2.INTER_AREA)
            if im.ndim==3:
                im = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            images[i] = (ns, rx, im, format_, frame)
            cv2.imwrite(str(image_dir/f"raw-{i}.png"),im)
    for frame, t in wanted.items():
        if frame not in images or abs(images[frame][0]*1e-9-t)>2e-6:
            raise ValueError(f"archived camera frame {frame} does not match header time {t:.9f}")
    table(out/"image_manifest.csv",(
        {"frame_id":i,"optimization_id":859,"sensor_time":ns*1e-9,"header_ns":ns,"bag_receive_ns":rx,
         "width":im.shape[1],"height":im.shape[0],"encoding":fmt,"frame_header":name,
         "resized":capture.profile["ros"]["resize_image_to_half"],"cropped":False}
        for i,(ns,rx,im,fmt,name) in images.items()))
    return images


def pattern(geometry, capture, out):
    base = np.array([[r["rect_prediction_x"],r["rect_prediction_y"]] for r in geometry])
    measured = np.array([[r["rect_obs_x"],r["rect_obs_y"]] for r in geometry])
    target = measured-base
    center = capture.k[:2,2]
    xyz=(base-center)/1000.
    u,v = xyz.T
    N = len(base)
    mat=np.zeros((N,2,6))
    mat[:,0,0]=mat[:,1,1]=1
    mat[:,0,2]=-v;mat[:,1,2]=u
    mat[:,0,3]=u;mat[:,1,3]=v
    mat[:,0,4]=u;mat[:,1,4]=-v
    mat[:,0,5]=v;mat[:,1,5]=u
    result, points = [], []
    def rec(name, prediction, loo=None, **attributes):
        err = prediction-measured
        mag = np.linalg.norm(err,axis=1)
        result.append(dict(frame_id=3873,optimization_id=859,sensor_time=capture.snapshot["time"],source_frame_id=3869,
                           observation_frame_id=3872,state_id=868,model=name,n=N,rms_px=np.sqrt(np.mean(mag**2)),
                           median_px=np.median(mag),p90_px=np.quantile(mag,.9),mean_xy_px=compact(err.mean(axis=0)),
                           std_xy_px=compact(np.std(err,axis=0)),median_xy_px=compact(np.median(err,axis=0)),
                           p90_abs_xy_px=compact(np.quantile(abs(err),.9,axis=0)),
                           loo_rms_px=np.sqrt(np.mean(np.sum((loo-measured)**2,axis=1))) if loo is not None else None,
                           **attributes))
        points.extend(dict(frame_id=3873,optimization_id=859,sensor_time=capture.snapshot["time"],state_id=868,
                           source_frame_id=3869,observation_frame_id=3872,factor_id=r["factor_id"],landmark_id=r["landmark_id"],
                           model=name,prediction_x=px[0],prediction_y=px[1],residual_x=e[0],residual_y=e[1],norm=m)
                      for r,px,e,m in zip(geometry,prediction,err,mag))
    rec("archived_reprojection",base)
    radial=(xyz*np.sum(xyz**2,axis=1)[:,None])[:,:,None]
    models={"translation":mat[:,:,:2], "rotation_about_principal_point":mat[:,:,2:3],
            "scale_about_principal_point":mat[:,:,3:4],"radial":radial,"similarity":mat[:,:,:4],
            "affine":mat,"affine_plus_radial":np.concatenate([mat,radial],axis=2)}
    for name,A in models.items():
        def fit(indices):
            X=A[indices]; y=target[indices]
            return least_squares(lambda p: (X@p-y).ravel(),np.zeros(A.shape[-1]),loss="soft_l1",f_scale=3).x
        co=fit(np.arange(N))
        cross=np.array([base[j]+A[j]@fit(np.arange(N)!=j) for j in range(N)])
        rec(name,base+A@co,cross,parameters=compact(co))
    cv2.setRNGSeed(859)
    af,mask=cv2.estimateAffine2D(base,measured,method=cv2.RANSAC,ransacReprojThreshold=4.,maxIters=3000,confidence=.995)
    if af is not None:
        rec("affine_RANSAC_4px",base@af[:,:2].T+af[:,2],inliers=int(mask.sum()),parameters=compact(af))
    return rec, result, points


def relative_models(images, cohort, capture, out, rec):
    k,dist=capture.k,capture.dist
    raw0,raw1=(images[i][2] for i in (3869,3872))
    sift=cv2.SIFT_create(nfeatures=1800)
    k0,d0=sift.detectAndCompute(raw0,None)
    k1,d1=sift.detectAndCompute(raw1,None)
    bf=cv2.BFMatcher(cv2.NORM_L2)
    def mutual(query,train):
        return {x.queryIdx:x.trainIdx for x,y in bf.knnMatch(query,train,k=2) if x.distance<.75*y.distance}
    right=mutual(d0,d1); left=mutual(d1,d0)
    pairs=[(i,j) for i,j in right.items() if left.get(j)==i]
    p0=np.float64([k0[i].pt for i,_ in pairs]); p1=np.float64([k1[j].pt for _,j in pairs])
    und=lambda p: cv2.undistortPoints(p[:,None,:],k,dist)[:,0,:]
    n0,n1=map(und,(p0,p1))
    data=[]; matches=[]
    b0,b1=map(lambda names:np.array([[r[key] for key in names] for r in cohort]),
              (("ref_u","ref_v"),("obs_u","obs_v")))
    pts=np.c_[b0,np.ones(len(b0))]*np.array([r["depth_m"] for r in cohort])[:,None]
    scale_proj=lambda q: q[:,:2]/q[:,2,None] @ k[:2,:2].T + k[:2,2]
    factor=capture.factor(cohort[0]["factor_id"])
    ids=factor["blocks"]
    tbase,rbase=relative(capture.cam_pose(ids[0],ids[-1]),capture.cam_pose(ids[2],ids[-1]))
    base_R=rbase.as_matrix()
    skew=lambda t: np.cross(np.eye(3),t).T*-1
    def sampson(a,b,t,R):
        K=skew(t) @ R
        aa=np.c_[a,np.ones(len(a))];bb=np.c_[b,np.ones(len(b))]
        l1=aa@K.T;l0=bb@K
        return np.abs(np.sum(bb*l1,axis=1))/np.sqrt(np.sum(l1[:,:2]**2,axis=1)+np.sum(l0[:,:2]**2,axis=1)) * k[0,0]
    def register(name,t,R,metric, inliers=None,status="available",**kwargs):
        t=np.asarray(t).ravel()
        deg=np.degrees(np.arccos(np.clip(t@tbase/(np.linalg.norm(t)*np.linalg.norm(tbase)),-1,1))) if np.linalg.norm(t)>1e-10 else None
        angle=np.degrees((rbase.inv()*Rotation.from_matrix(R)).magnitude())
        se=sampson(b0,b1,t,R) if np.linalg.norm(t)>1e-10 else np.array([np.nan])
        data.append(dict(frame_id=3873,optimization_id=859,sensor_time=capture.snapshot["time"],state_id=868,
                         source_frame_id=3869,observation_frame_id=3872,model=name,status=status,
                         transform="camera_3872_from_camera_3869",translation_scale=metric,tx=t[0],ty=t[1],tz=t[2],
                         translation_norm=np.linalg.norm(t), rotation_vec_deg=compact(np.degrees(Rotation.from_matrix(R).as_rotvec())),
                         rotation_from_snapshot_deg=angle,translation_direction_from_snapshot_deg=deg,
                         epipolar_median_px=np.median(se),epipolar_p90_px=np.quantile(se,.9),
                         inliers=inliers,**kwargs))
    register("snapshot",tbase,base_R,"meter")
    # Capture the exact preintegrated rotation between the two active state nodes.
    edge=next((f for f in capture.snapshot["factors"] if f["cost"]["type"]=="imu_preintegration"
               and f["blocks"][0]==ids[0] and f["blocks"][2]==ids[2]),None)
    if edge:
        f=edge["cost"]
        j=np.asarray(f["jacobian"]).reshape(15,15)
        correction=j[6:9,9:12]@(np.array(capture.block(edge["blocks"][1])["value"][3:6])-f["bg"])
        delta=Rotation.from_quat(f["rotation"])*Rotation.from_rotvec(correction)
        bc=unpack_pose(capture.block(ids[-1])["value"])[1]
        rc=bc.inv()*delta.inv()*bc
        register("captured_imu_rotation",np.zeros(3),rc.as_matrix(),"rotation_only")
        rec("imu_rotation_with_snapshot_translation",scale_proj(rc.apply(pts)+tbase))
    cv2.setRNGSeed(859)
    H,hm=cv2.findHomography(n0,n1,cv2.RANSAC,2/k[0,0],maxIters=4000,confidence=.999)
    for label,a,b in (("SIFT",n0,n1),("cohort",b0,b1)):
        for threshold in (1.,2.,3.):
            cv2.setRNGSeed(859)
            E,mask=cv2.findEssentialMat(a,b,np.eye(3),cv2.RANSAC,.999,threshold/k[0,0])
            if E is None: continue
            for j in range(0,len(E),3):
                count,R,t,positive=cv2.recoverPose(E[j:j+3],a,b,np.eye(3),mask=mask.copy())
                native_fit=label=="SIFT"
                case=f"{label}_essential_{threshold:g}px_solution_{j//3}"
                register(case,t,R,"unit_direction_only",count,ransac_inliers=int(mask.sum()),
                         match_count=len(a),homography_inliers=int(hm.sum()) if native_fit else None)
                if native_fit and threshold==2. and j==0:
                    for x,y,z in zip(p0,p1,mask.ravel()):
                        matches.append(dict(frame_id=3873,optimization_id=859,sensor_time=capture.snapshot["time"],
                                            source_frame_id=3869,observation_frame_id=3872,x0=x[0],y0=x[1],x1=y[0],y1=y[1],
                                            inlier=int(z)))
                    def residual(v):
                        return (scale_proj(pts@R.T+t.ravel()*v[0])-scale_proj(np.c_[b1,np.ones(len(b1))])).ravel()
                    s=least_squares(residual,[max(.001,np.linalg.norm(tbase))],bounds=(0.,2.),loss="soft_l1",f_scale=3.).x[0]
                    rec("pure_visual_SIFT_rotation_direction_scale_fit_to_cohort_depth",scale_proj(pts@R.T+t.ravel()*s),
                        fitted_scale_m=s)
    if matches: table(out/"independent_image_matches.csv",matches)
    target=scale_proj(np.c_[b1,np.ones(len(b1))])
    init=np.r_[tbase,rbase.as_rotvec()]
    for name, x0 in (("pose_refit_from_snapshot",init),("pose_refit_from_zero",np.zeros(6))):
        def pose(x):
            return scale_proj(Rotation.from_rotvec(x[3:]).apply(pts)+x[:3])
        def fit(y,x):
            return least_squares(lambda v:(pose(v)[y]-target[y]).ravel(),x,loss="soft_l1",f_scale=3,max_nfev=120).x
        solution=fit(np.arange(len(pts)),x0)
        loo=np.array([pose(fit(np.arange(len(pts))!=i,x0))[i] for i in range(len(pts))])
        rec(name,pose(solution),loo,parameters=compact(solution))
        register(name,solution[:3],Rotation.from_rotvec(solution[3:]).as_matrix(),"conditioned_on_archived_depths")
    # Numerical sensitivity to shifting the two camera pose query times, not a clock calibration.
    state_times=[cohort[0]["ref_time"],cohort[0]["obs_time"]]
    ext=unpack_pose(capture.block(ids[-1])["value"])
    traj=capture.imu_trajectory
    for ms in (-50,-20,-10,0,10,20,50):
        def motion(t):
            z0=traj.at(t);z1=traj.at(t+ms/1000)
            return z1[0]-z0[0],z0[1].inv()*z1[1]
        c0,c1=[capture.cam_pose(ids[i],ids[-1]) for i in (0,2)]
        d0,d1=[motion(t) for t in state_times]
        # Apply only relative body rotation and translation change from the trajectory.
        dc=ext[1]
        ca=(c0[0]+d0[0],c0[1]*(dc.inv()*d0[1]*dc))
        cb=(c1[0]+d1[0],c1[1]*(dc.inv()*d1[1]*dc))
        tr,ro=relative(ca,cb)
        rec(f"both_camera_pose_query_shift_{ms:+d}ms", scale_proj(ro.apply(pts)+tr), assumed_shift_ms=ms)
    table(out/"frame_pair_pose_comparison.csv",data)


def create_plans(capture,out, images):
    all_rows=list(capture.frame_rows())
    cohort=[r for r,_,_,_,_ in all_rows if r["factor_id"] in capture.cohort and r["observation_frame_id"]==3872]
    assert len(cohort)==16
    geometry=[r for r,*_ in all_rows]
    table(out/"frame_pair_geometry.csv",geometry)
    rec,model_rows,point_rows=pattern(cohort,capture,out)
    relative_models(images,cohort,capture,out,rec)
    table(out/"frame_pair_residual_pattern.csv",model_rows)
    table(out/"frame_pair_pattern_points.csv",point_rows)
    history=[]
    plan_tracks=[]
    p=out/"cuda";p.mkdir(exist_ok=True)
    ext=unpack_pose(capture.block(capture.factor(35)["blocks"][-1])["value"])
    for row,pose0,pose1,world,cpu in all_rows:
        identity={k:row[k] for k in ("frame_id","optimization_id","sensor_time","factor_id","landmark_id","source_frame_id",
                                      "observation_frame_id","state_id","scan_id","map_generation")}
        history.append({**identity,"origin":"historical_cuda","status":"original_downloaded_values_not_saved"})
        history.append({**identity,"origin":"independent_cpu_keyframe_pair","mode":"seeded",
                        "forward_status":cpu["seeded_forward"],"reverse_status":cpu["seeded_reverse"],
                        "fb_px":cpu["seeded_fb_px"],"endpoint_error_px":cpu["seeded_vs_archived_px"]})
        if row["factor_id"] not in capture.cohort: continue
        f0,f1=row["source_frame_id"],row["observation_frame_id"]
        step=1 if f1>f0 else -1
        steps=[]
        for i in range(f0,f1+step,step):
            if i not in images: raise ValueError(f"missing image {i} on adjacent-frame chain")
            pose=pose0 if i==f0 else pose1 if i==f1 else compose(capture.imu_trajectory.at(images[i][0]*1e-9),ext)
            steps.append(dict(image=i,p=pose[0].tolist(),q=pose[1].as_quat().tolist()))
        plan_tracks.append({**identity,"steps":steps,"world":world.tolist(),"raw_start":[row["raw_ref_x"],row["raw_ref_y"]],
                            "raw_target":[row["raw_obs_x"],row["raw_obs_y"]]})
    table(out/"frame_pair_tracking.csv",history)
    (out/"cuda-plan.yaml").write_text(yaml.safe_dump(dict(frame_id=3873,optimization_id=859,sensor_time=capture.snapshot["time"],
        intrinsic=capture.profile["visual"]["intrinsic"],distortion=capture.profile["visual"]["distortion"],
        resolution=capture.profile["visual"]["resolution"],
        images=[dict(id=i,path=f"/out/images/raw-{i}.png",time=images[i][0]*1e-9)
                for i in sorted({x["image"] for track in plan_tracks for x in track["steps"]})],tracks=plan_tracks)),
        encoding="utf-8")
    cases=[
        dict(name="A"),dict(name="B_cohort_removed",remove=capture.cohort),
        dict(name="C_cohort_visual_only",shadow=[dict(id=i,include_depth=False) for i in capture.cohort]),
        dict(name="D_only_8620_3872_removed",shadow=[dict(id=35,omit_observations=[1])]),
        dict(name="E_only_8654_3872_removed",remove=[24]),
        dict(name="F_no_independently_confirmed_tracking_removals"),
        dict(name="F_CPU_clear_failure_candidates",remove=[24],shadow=[dict(id=35,omit_observations=[1])]),
        dict(name="F2M_A"),dict(name="F2M_B1",remove=[146]),dict(name="F2M_B2",remove=[147]),
        dict(name="F2M_B3",remove=[146,147]),
        dict(name="joint_visual_only_147_removed",remove=[147],shadow=[dict(id=i,include_depth=False) for i in capture.cohort]),
    ]
    for label, group in [(str(i),[i]) for i in capture.cohort]+[("cohort",capture.cohort)]:
        for scale in (2,5,10):
            cases.append(dict(name=f"depth_{label}_x{scale}",shadow=[dict(id=i,depth_sigma_scale=scale) for i in group]))
        cases.append(dict(name=f"depth_{label}_visual",shadow=[dict(id=i,include_depth=False) for i in group]))
        cases.append(dict(name=f"depth_{label}_remove",remove=group))
    for case in cases:
        case["trace"] = True
    (out/"ablation-plan.yaml").write_text(yaml.safe_dump(dict(snapshots=[dict(file="/snapshots/optimization-859.yaml",cases=cases)])),
        encoding="utf-8")
    depth=[]
    for i,row in capture.sources.items():
        depth.append(dict(frame_id=3873,optimization_id=859,sensor_time=capture.snapshot["time"],factor_id=i,
                          landmark_id=row["landmark_id"],state_id=868,source_frame_id=row["reference_frame_id"],
                          observation_frame_id=row["observation_frame_ids"],scan_id=None,map_generation=None,
                          original_initial_source=None,original_update_sequence=None,original_3sigma_value=None,
                          captured_depth_m=row["depth_at_msc_linearization_m"],
                          inverse_depth_per_m=1./float(row["depth_at_msc_linearization_m"]),
                          archived_lidar_depth_m=row["depth_lidar_m"],lidar_sigma_m=row["lidar_depth_sigma_m"],
                          geometry_depth_m=row["snapshot_geometry_m"],geometry_sigma_m=row["snapshot_geometry_sigma_m"],
                          geometry_observation_frame_id=row["snapshot_geometry_observation_frame"],
                          geometric_minus_lidar_m=row["snapshot_geometry_minus_lidar_m"],
                          geometry_combined_z=row["snapshot_geometry_lidar_z"],
                          data_lineage="archived_stage_values_and_recomputed_conditional_geometry"))
    for row in depth:
        item=next((r for r in geometry if r["factor_id"]==row["factor_id"] and
                   str(r["observation_frame_id"])==row["geometry_observation_frame_id"]),None)
        row["triangulation_parallax_deg"]=item["world_ray_parallax_deg"] if item else None
    table(out/"landmark_depth_history.csv",depth)
    capture.save_snapshot_digest(out)


def main():
    p=argparse.ArgumentParser()
    for x in ("old_run","previous_report","bag_sqlite","output"):
        p.add_argument(x,type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    c=Capture(a.old_run,a.previous_report)
    wanted={}
    for r,*_ in c.frame_rows():
        wanted[r["source_frame_id"]]=r["ref_time"]
        wanted[r["observation_frame_id"]]=r["obs_time"]
    images=images_from_bag(a.bag_sqlite,c,wanted,a.output)
    create_plans(c,a.output,images)
    print("Exact image headers and frozen factor ordinals verified")


if __name__=="__main__":
    main()
