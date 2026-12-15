"""CPU-only seed perturbation check on archived box-culvert frames, separate from runtime CUDA ablation."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from analyze_map_tracking import write


def track_pair(images, old, target, point, guess, level, seeded):
    params=dict(winSize=(21,21),maxLevel=level,
                criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01),
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW if seeded else 0)
    p=np.array(point,dtype=np.float32).reshape(1,1,2)
    g=np.array(guess,dtype=np.float32).reshape(1,1,2)
    new,status,_=cv2.calcOpticalFlowPyrLK(images[old],images[target],p,g,**params)
    reverse,status_back,_=cv2.calcOpticalFlowPyrLK(images[target],images[old],new,p.copy(),**params)
    fb=np.linalg.norm(reverse-p)
    h,w=images[target].shape
    x,y=new.ravel()
    return new.ravel(),status.item(),status_back.item(),fb,status.item() and status_back.item() and fb<.5 and 5<=x<=w-5 and 5<=y<=h-5


def audit(source, output):
    plan=yaml.safe_load((source/"cuda-plan.yaml").read_text())
    fx,fy,cx,cy=plan["intrinsic"][:4]
    k=np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
    dist=np.array(plan["distortion"])
    images={x["id"]:cv2.imread(str(source/f"cuda/clahe-{x['id']}.png"),cv2.IMREAD_GRAYSCALE) for x in plan["images"]}
    assert all(im is not None for im in images.values())
    out=[]
    for row in plan["tracks"]:
        if row["observation_frame_id"]!=3872: continue
        for mode in ("full_pose_l1","full_pose_l3","same_rotation_no_center_change_l1", "same_rotation_no_center_change_l3", "unseeded_l1","unseeded_l3","rotation_only_l1","rotation_only_l3"):
            current=np.array(row["raw_start"])
            for a,b in zip(row["steps"],row["steps"][1:]):
                def project(ray):
                    return cv2.projectPoints(np.array(ray).reshape(1,3),np.zeros(3),np.zeros(3),k,dist)[0].ravel()
                ra=Rotation.from_quat(a["q"])
                rb=Rotation.from_quat(b["q"])
                world=np.array(row["world"])
                original=project(rb.inv().apply(world-b["p"]))
                fixed=project(rb.inv().apply(world-a["p"]))
                ray=cv2.undistortPoints(current.reshape(1,1,2),k,dist).ravel()
                rotate=project(rb.inv().apply(ra.apply(np.r_[ray,1.])))
                seed={"full_pose":original,"same_rotation_no_center_change":fixed,
                      "unseeded":current,"rotation_only":rotate}[mode[:-3]]
                result,fwd,back,fb,accepted=track_pair(images,a["image"],b["image"],current,seed,
                                                       1 if mode.endswith("l1") else 3, not mode.startswith("unseeded"))
                out.append(dict(landmark_id=row["landmark_id"],factor_id=row["factor_id"],mode=mode,
                                origin="independent_cpu_frozen_pose_recheck",from_frame=a["image"],to_frame=b["image"],
                                initial_x=seed[0],initial_y=seed[1],track_x=result[0],track_y=result[1],
                                translation_only_seed_shift_px=np.linalg.norm(original-fixed),
                                seed_to_track_px=np.linalg.norm(result-seed),forward=fwd,backward=back,
                                fb_px=fb,accepted=int(accepted),archive_endpoint_error_px=
                                np.linalg.norm(result-row["raw_target"]) if b["image"]==3872 and accepted else None))
                if not accepted: break
                current=result
    write(output,out)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("previous_audit",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    audit(args.previous_audit,args.output)
