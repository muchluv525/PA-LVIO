"""Deskew recorded Livox samples, refit independent maps, and audit F2M information."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from geometry_common import Capture, Cdr, compact, compose, connect, numbers, relative, rows, table, unpack_pose


DTYPE=np.dtype(dict(names=["offset","xyz","intensity","tag","line"],
                    formats=["<u4",("<f4",3),"u1","u1","u1"],offsets=[0,4,16,17,18],itemsize=20))


def points(data):
    c=Cdr(data)
    stamp, _=c.header()
    c.get("Q",8)  # Livox timebase field. Production uses Header.stamp.
    declared=c.get("I",4)
    c.pos += 4  # lidar_id and three reserved uint8 bytes
    n=c.get("I",4)
    buf=memoryview(data)[c.pos:]
    if n!=declared or (n and len(buf) < 20*n-1):
        raise ValueError(f"invalid Livox point sequence: {declared}/{n}, {len(buf)} bytes")
    if len(buf)==20*n-1:
        buf=bytes(buf)+b"\0"
    return stamp,np.frombuffer(buf,dtype=DTYPE,count=n)


def raw_scans(bag, capture, requested, depth_window):
    p=capture.profile
    stride=p["lidar"]["point_filter_num"]
    scans,depth=[],[]
    with connect(bag) as c:
        topic,=c.execute("select id from topics where name=?",(p["ros"]["lidar_topic"],)).fetchone()
        index=-1
        for rx,data in c.execute("select timestamp,data from messages where topic_id=? order by timestamp,id",(topic,)):
            base,x=points(data)
            squared=np.sum(x["xyz"]**2,axis=1)
            good=np.flatnonzero((x["line"]<p["lidar"]["scan_line"])&((x["tag"]&0x30)<=0x10)&
                                 (squared>p["lidar"]["nearest_distance"]**2)&(squared<p["lidar"]["farthest_distance"]**2))
            if len(good)<stride:
                continue
            index+=1
            # Sensor stamps use exact original packet indices and offset_time.
            if index in requested:
                selected=good[stride-1::stride]
                scans.append((index,base,rx,x["xyz"][selected].astype(float),
                              (base+x["offset"][selected].astype(np.int64))*1e-9))
            if depth_window[0]-.2 <= base*1e-9 <= depth_window[1]+.2:
                t=(base+x["offset"][good].astype(np.int64))*1e-9
                keep=(t>=depth_window[0]) & (t<=depth_window[1])
                if np.any(keep):
                    ids=good[keep]
                    depth.append((np.tile([index,base],(len(ids),1)),ids,t[keep],x["xyz"][ids].astype(float)))
            if index>max(requested) and base*1e-9>depth_window[1]+.2:
                break
    if requested != set(v[0] for v in scans):
        raise ValueError(f"missing original scan ids: {requested-set(v[0] for v in scans)}")
    return scans,depth


def world_points(capture, points, time, extrinsic):
    p,r=capture.imu_trajectory.at(time)
    return p+r.apply(extrinsic[1].apply(points)+extrinsic[0])


def voxel(x, scale=.5):
    cell=np.floor(x/scale).astype(np.int32)
    unique, ids=np.unique(cell,axis=0,return_inverse=True)
    sums=np.column_stack([np.bincount(ids,weights=x[:,j]) for j in range(3)])
    return sums/np.bincount(ids)[:,None]


def nearest_planes(model, query_local, prior, gate):
    p,q=prior
    predicted=q.apply(query_local)+p
    distance,index=cKDTree(model).query(predicted,k=5,workers=2)
    near=model[index]
    center=near.mean(axis=1)
    pts=near-center[:,None,:]
    cov=pts.transpose(0,2,1)@pts/5.
    ev,vec=np.linalg.eigh(cov)
    normal=vec[:,:,0]
    error=np.einsum("ijk,ik->ij",pts,normal)
    residual=np.einsum("ij,ij->i",predicted-center,normal)
    ok=(distance[:,-1]**2<5.)&(np.max(np.abs(error),axis=1)<1.5*gate)&(ev[:,1]>1e-6)&(
      np.abs(residual)<.1*np.sqrt(np.linalg.norm(query_local,axis=1)))&(np.abs(residual)<.45)
    # Same point-variance approximation as production, on the reconstructed correspondences.
    u=query_local[ok]; n=normal[ok]; c=center[ok]; dev=pts[ok]; values=ev[ok]; dirs=vec[ok]
    target=predicted[ok]-c
    jn=np.zeros((len(n),5,3))
    for m in (1,2):
        v=dirs[:,:,m]
        vn=(target*v).sum(axis=1)/(5*(values[:,0]-values[:,m]))
        jn+=vn[:,None,None]*((dev*v[:,None,:]).sum(axis=2)[:,:,None]*n[:,None,:]+
                            (dev*n[:,None,:]).sum(axis=2)[:,:,None]*v[:,None,:])
    sigma=.03*np.sqrt(1+np.sum((jn-n[:,None,:]/5)**2,axis=(1,2)))
    return u,n,c,sigma


def solve_f2m(factors, prior, use_prior, trim=None):
    local,n,c,sigma=factors
    if trim is not None:
        local,n,c,sigma=[a[trim] for a in (local,n,c,sigma)]
    if len(local)<20:
        return None
    pp,rr=prior
    def residual(x):
        q=rr*Rotation.from_rotvec(x[3:])
        p=pp+x[:3]
        r=np.einsum("ij,ij->i",q.apply(local)+p-c,n)/sigma
        if use_prior:
            r=np.r_[r,x[:3]/.25,2*Rotation.from_rotvec(x[3:]).as_quat()[:3]/.002]
        return r
    count=len(local)
    def loss(s):
        val=np.vstack([s.copy(),np.ones(len(s)),np.zeros(len(s))])
        mark=np.where(s[:count]>1)[0];v=s[mark]
        val[:,mark]=np.vstack([2*np.sqrt(v)-1,1/np.sqrt(v),-.5/(v**1.5)])
        return val
    solution=least_squares(residual,np.zeros(6),loss=loss,max_nfev=65,ftol=1e-9,xtol=1e-10)
    rot=rr*Rotation.from_rotvec(solution.x[3:]);p=pp+solution.x[:3]
    values=residual(solution.x)[:count]
    w=np.minimum(1,1/np.maximum(1.,np.abs(values)))
    J=np.c_[n,np.cross(local,rot.inv().apply(n))]/sigma[:,None]
    H=(J.T*w)@J
    P=np.zeros((6,6))
    if use_prior:
        # Tangent right perturbation at solved pose; use exact quaternion-vector derivative numerically.
        rel=rr.inv()*rot
        eps=1e-6
        rotJ=np.column_stack([((rel*Rotation.from_rotvec(e)).as_quat()[:3]-
                               (rel*Rotation.from_rotvec(-e)).as_quat()[:3])/.002/eps
                              for e in np.eye(3)*eps])
        P[:3,:3]=np.eye(3)/.25**2
        P[3:,3:]=rotJ.T@rotJ
    full=H+P; eig=np.linalg.eigvalsh(full); rank=int(np.sum(eig>eig[-1]*1e-12))
    covariance=np.linalg.inv(full) if rank==6 else np.linalg.pinv(full,rcond=1e-12)
    return dict(p=p,r=rot,residual=values,fit=solution,cov=covariance,H=H,P=P,eig=eig,rank=rank,
                condition=eig[-1]/eig[0] if rank==6 else np.inf,normals=n,mask=np.abs(values)<=np.sqrt(3.841))


def depth_reconstruction(capture, depth, ext, out):
    aa=np.concatenate([v[0] for v in depth])
    ii=np.concatenate([v[1] for v in depth]); t=np.concatenate([v[2] for v in depth])
    xyz=np.concatenate([v[3] for v in depth])
    factor=capture.factor(35)
    b0,b1=factor["blocks"][0],factor["blocks"][-1]
    prior=capture.cam_pose(b0,b1)
    # Stack points into the same reference frame. The archived published trajectory
    # approximates the incremental INS prediction used by production.
    ww=world_points(capture,xyz,t,ext)
    cam=prior[1].inv().apply(ww-prior[0])
    distance=np.linalg.norm(cam,axis=1)
    idx=np.flatnonzero((cam[:,2]>=.1)&(cam[:,2]<=200.)&(abs(cam[:,0])<cam[:,2])&(abs(cam[:,1])<cam[:,2]))
    cloud=cam[idx]
    bin_step=np.deg2rad(.3)
    rs=np.floor((np.arctan2(cloud[:,1],np.hypot(cloud[:,0],cloud[:,2]))+np.pi/4)/bin_step+.5).astype(int)
    cs=np.floor((np.arctan2(cloud[:,2],cloud[:,0])-np.pi/4)/bin_step+.5).astype(int)
    inside=(rs>=0)&(rs<300)&(cs>=0)&(cs<300)
    idx=idx[inside]; bins=rs[inside]*300+cs[inside]
    order=np.lexsort((distance[idx],bins))
    _,first,counts=np.unique(bins[order],return_index=True,return_counts=True)
    foreground=idx[order[first]]
    directions=cam[foreground]/distance[foreground,None]
    tree=cKDTree(directions)
    ray_rows=[]
    for ord_ in capture.all_msc:
        meta=capture.meta[ord_]
        if ord_ not in capture.cohort:
            ray_rows.append(dict(frame_id=3873,optimization_id=859,sensor_time=capture.snapshot["time"],factor_id=ord_,
                landmark_id=meta["landmark_id"],source_frame_id=meta["reference_id"],observation_frame_id=meta["obs_ids"],
                state_id=868,scan_id=None,map_generation=None,lineage="historical_association_unavailable"))
            continue
        f=capture.factor(ord_)["cost"]; ray=np.asarray(f["children"][0]["points"][0])
        unit=ray/np.linalg.norm(ray);d,ids=tree.query(unit,k=5)
        near=cam[foreground[ids]]
        w=np.linalg.lstsq(near,-np.ones(5),rcond=None)[0]
        depth_est=1./(-w@ray)
        fit=np.abs(near@w+1)/np.linalg.norm(w)
        depth_diff=abs(distance[foreground[ids[4]]]-distance[foreground[ids[0]]])
        radius=3*np.sin(bin_step)
        accepted=(d[4]<=radius and max(fit)<=.1 and depth_diff<=.5 and
                  .1<=depth_est*np.linalg.norm(ray)<=200)
        reason=("accepted_proxy" if accepted else ("angular_gate" if d[4]>radius else
                ("nonplanar" if max(fit)>.1 else ("depth_edge" if depth_diff>.5 else "depth_range"))))
        common=dict(frame_id=3873,optimization_id=859,sensor_time=capture.snapshot["time"],factor_id=ord_,
                    landmark_id=meta["landmark_id"],source_frame_id=3869,observation_frame_id=meta["obs_ids"],state_id=868,
                    map_generation=None,lineage="raw_points_reassociated_with_archived_pose_not_historical_matches",
                    projection_time=capture.block(b0)["time"],cached_camera_pose=compact([*prior[0],*prior[1].as_quat()]),
                    li_depth_archived_m=f["children"][-1]["depth"],sigma_m=f["children"][-1]["sigma"],
                    plane_depth_proxy_m=depth_est,plane_depth_residual_proxy_m=depth_est-f["children"][-1]["depth"],
                    gate=reason,angular_neighbor_5=d[-1],front_back_range_difference_m=depth_diff,
                    plane_max_residual_m=max(fit),landmark_rectified_px=compact((capture.k@ray)[:2]))
        for k, ind in enumerate(ids):
            j=foreground[ind]
            px=(capture.k@(cam[j]/cam[j,2]))[:2]
            ray_rows.append({**common,"candidate_rank":k+1,"scan_id":int(aa[j,0]),"packet_header_ns":int(aa[j,1]),
                "original_packet_point_index":int(ii[j]),"point_time":t[j],"raw_lidar_xyz":compact(xyz[j]),"camera_xyz":compact(cam[j]),
                "projected_rectified_px":compact(px),"projected_distance_px":np.linalg.norm(px-(capture.k@ray)[:2]),
                "angular_bin_candidate_count":int(counts[ind]),"camera_z_m":cam[j,2],"ray_distance":d[k]})
    table(out/"lidar_depth_association_history.csv",ray_rows)
    return ray_rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("old_run","previous_report","bag_sqlite","output"):
        p.add_argument(x,type=Path)
    a=p.parse_args();out=a.output
    c=Capture(a.old_run,a.previous_report)
    t0=c.block(c.factor(35)["blocks"][0])["time"]
    nominal={int(x) for x in c.f2m[3872]["map_insert_scan_ids"].split()}-{3872,3780}
    late=set(range(3800,3865,3))-{3872,3780}
    mid=set(range(3745,3800,3))-{3872,3780}
    earlier={i for i in nominal if i<3745}
    query={3780,3872}
    needed=nominal|late|mid|query
    scans,raw_depth=raw_scans(a.bag_sqlite,c,needed,(t0-.5,t0))
    ext=unpack_pose(c.block(c.factor(147)["blocks"][1])["value"])
    predictions={i:world_points(c,xyz,t,ext) for i,_,_,xyz,t in scans}
    table(out/"lidar_scan_manifest.csv",(
        dict(frame_id=3873,optimization_id=859,sensor_time=c.snapshot["time"],scan_id=i,map_generation=386 if i in nominal else None,
             packet_header_ns=ns,bag_receive_ns=rx,filtered_points=len(x),min_point_stamp_s=t.min(),max_point_stamp_s=t.max(),
             historical_map_source=int(i in nominal),query_scan=int(i in query))
        for i,ns,rx,x,t in scans))
    priors={i:unpack_pose(numbers(c.f2m[i]["initial_pose"])) for i in query}
    if any(abs(t.max()-float(c.f2m[i]["scan_time_s"]))>.2 for i,ns,rx,x,t in scans if i in query):
        raise ValueError("reconstructed query packet does not agree with archived scanner time")
    local={i:priors[i][1].inv().apply(predictions[i]-priors[i][0]) for i in query}
    raw_depth_rows=depth_reconstruction(c,raw_depth,ext,out)
    sets={"reconstructed_386_sources":nominal,"early_386_sources":earlier,"mid_disjoint":mid,"late_disjoint":late,
          "last_24_map_sources":set(sorted(nominal)[-24:])}
    clouds={name:voxel(np.concatenate([predictions[i] for i in sorted(ids)])) for name,ids in sets.items()}
    merged=clouds["reconstructed_386_sources"]
    sets["spatial_even_meters"]=nominal
    sets["spatial_odd_meters"]=nominal
    side=(np.floor(merged[:,0])%2)==0
    clouds["spatial_even_meters"]=merged[side]
    clouds["spatial_odd_meters"]=merged[~side]
    results,covs,answers,solved=[],[],{},{}
    prior_gate=c.profile["lidar"]["plane_estimation_threshold"]
    for name, model in clouds.items():
        assert not query.intersection(sets[name])
        for i, factor_id in ((3780,146),(3872,147)):
            matches=nearest_planes(model,local[i],priors[i],prior_gate)
            fitted=solve_f2m(matches,priors[i],True)
            if fitted is None: continue
            keep=fitted["mask"]
            retained=tuple(x[keep] for x in matches)
            plane_subsets={"all_retained":retained}
            if name=="reconstructed_386_sources":
                for label,selector in (("normal_axial",abs(retained[1][:,0])>=.4),
                                       ("normal_transverse",abs(retained[1][:,0])<.4)):
                    plane_subsets[label]=tuple(x[selector] for x in retained)
            for subset,points_ in plane_subsets.items():
                same=solve_f2m(points_,priors[i],True)
                for use in (True,False):
                    z=same if use else solve_f2m(points_,priors[i],False)
                    if z is None: continue
                    if subset=="all_retained" and use: solved[name,i]=z
                    historical=unpack_pose(numbers(c.f2m[i]["solved_pose"]))
                    error=z["p"]-historical[0]
                    angle=np.degrees((historical[1].inv()*z["r"]).magnitude())
                    # Compare H with/without prior at the *same* fitted pose as well.
                    no_prior_same=np.linalg.pinv(z["H"],rcond=1e-12)
                    st=np.sqrt(np.maximum(0.,np.diag(z["cov"])))
                    evidence=dict(frame_id=3873,optimization_id=859,sensor_time=c.snapshot["time"],factor_id=factor_id,
                                  state_id=842 if i==3780 else 868,scan_id=i,map_generation=386,
                                  reconstructed_map=name,plane_subset=subset,use_prior=int(use),
                                  scan_ids=compact(sorted(sets[name])),target_excluded=True,scan_count=len(sets[name]),map_points=len(model),
                                  voxels_collapsed=sum(len(predictions[ix]) for ix in sets[name])-len(model),
                                  candidates=len(matches[0]),retained=len(points_[0]),h_rank=z["rank"],condition=z["condition"],
                                  status=z["fit"].status,solver_cost=z["fit"].cost,p_xyz=compact(z["p"]),q_xyzw=compact(z["r"].as_quat()),
                                  delta_to_historical_xyz_m=compact(error),delta_to_historical_position_m=np.linalg.norm(error),
                                  delta_to_historical_angle_deg=angle,sigma=compact(st),
                                  plane_normal_eigen=compact(np.linalg.eigvalsh(z["normals"].T@z["normals"])),
                                  weakest_translation_axis=compact(np.linalg.eigh(z["H"][:3,:3])[1][:,0]),
                                  h_eigen=compact(z["eig"]))
                    results.append(evidence)
                    covs.append({**evidence,"plane_hessian":compact(z["H"]),"prior_hessian":compact(z["P"]),
                        "total_hessian":compact(z["H"]+z["P"]),"conditional_covariance":compact(z["cov"]),
                        "conditional_covariance_diagonal":compact(np.diag(z["cov"])),
                        "conditional_covariance_eigenvalues":compact(np.linalg.eigvalsh(z["cov"])),
                        "geometry_only_covariance_at_same_pose":compact(no_prior_same),
                        "geometry_only_sigma_at_same_pose":compact(np.sqrt(np.maximum(0,np.diag(no_prior_same)))),
                        "h_geometry_eigenvalues":compact(np.linalg.eigvalsh(z["H"]))})
                    if i==3872 and name=="reconstructed_386_sources" and subset=="all_retained" and use and z["rank"]==6:
                        answers=dict(id=147,position=z["p"].tolist(),rotation=z["r"].as_quat().tolist(),
                                     std=st.tolist(),map=name)
    table(out/"f2m147_independent_map.csv",results)
    table(out/"f2m147_covariance_sensitivity.csv",covs)
    if not answers: raise ValueError("no full-rank candidate to use in the marked F2M shadow test")
    rng=np.random.default_rng(859)
    cells,inverse=np.unique(np.floor(merged/1.5).astype(int),axis=0,return_inverse=True)
    trials=[]
    baselines={i:solved["reconstructed_386_sources",i] for i in query}
    for trial in range(48):
        retain=rng.random(len(cells))<.8
        model=merged[retain[inverse]]
        zz=[]
        for i in (3780,3872):
            factors=nearest_planes(model,local[i],priors[i],prior_gate)
            z=solve_f2m(factors,priors[i],True)
            if z is None or z["rank"]!=6: break
            z=solve_f2m(factors,priors[i],True,z["mask"])
            if z is None or z["rank"]!=6: break
            base=baselines[i]
            zz.append(np.r_[z["p"]-base["p"],(base["r"].inv()*z["r"]).as_rotvec()])
        if len(zz)==2:
            trials.append(dict(frame_id=3873,optimization_id=859,sensor_time=c.snapshot["time"],map_generation=386,
                               trial=trial,blocks_retained=int(retain.sum()),map_points=len(model),
                               delta_146=compact(zz[0]),delta_147=compact(zz[1])))
    table(out/"f2m_shared_map_trials.csv",trials)
    if len(trials)>=20:
        v=np.array([np.r_[numbers(r["delta_146"]),numbers(r["delta_147"])] for r in trials])
        covariance=np.cov(v,rowvar=False)
        corr=np.corrcoef(v,rowvar=False)
        table(out/"f2m_shared_map_cross_covariance.csv",[dict(frame_id=3873,optimization_id=859,sensor_time=c.snapshot["time"],
            factor_id=146,paired_factor_id=147,map_generation=386,n_trials=len(v),
            xyz_m_then_tangent_rotation_rad="world_translation_local_rotation",
            cov_146=compact(covariance[:6,:6]),cov_147=compact(covariance[6:,6:]),
            cross_covariance_146_147=compact(covariance[:6,6:]),cross_corr_146_147=compact(corr[:6,6:]),
            lineage="common_spatial_subsample_of_reconstructed_map_not_historical_cross_covariance")])
    base=yaml.safe_load((out/"ablation-plan.yaml").read_text())
    pure=[dict(id=i,include_depth=False) for i in c.cohort]
    records=[
        dict(name="joint_visual_only_147_original",shadow=pure),
        dict(name="joint_original_msc_reconstructed_147",replace_f2m=[answers]),
        dict(name="joint_visual_only_reconstructed_147",shadow=pure,replace_f2m=[answers]),
        dict(name="F2M_shadow_pose_only_keep_archived_sigma",replace_f2m=[{k:v for k,v in answers.items() if k!="std"}]),
        dict(name="joint_A_again"),
    ]
    for case in records:
        case["trace"] = True
    base["snapshots"][0]["cases"]=records
    (out/"replacement-plan.yaml").write_text(yaml.safe_dump(base),encoding="utf-8")
    print(f"Audited {len(results)} map/pose/priors, {len(raw_depth_rows)} source-point comparisons; {len(trials)} joint map draws")


if __name__=="__main__":
    main()
