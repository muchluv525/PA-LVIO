"""Validate the map seed coordinate convention from actual CUDA-captured inputs."""
import argparse
from collections import defaultdict
from pathlib import Path
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from geometry_common import camera_geometry,rows,table

LABELS=("A1","A3","T1","T3","N1","N3")


def xy(r,name):
    return np.array([float(r[name+"_x"]),float(r[name+"_y"])])


def triple(r,name):
    return np.array([float(r[name+"_"+axis]) for axis in "xyz"])


def audit(out):
    shadow=out/"xianghanback/shadow"
    data=list(rows(shadow/"map_point_pyramid_factorial_raw.csv"))
    config=yaml.safe_load((shadow/"config.yaml").read_text())
    k,d=camera_geometry(config)
    max_current=max_fixed=max_axis=max_none=0.
    by=defaultdict(dict)
    seed_motions=[]
    branch_rows=[]
    for r in data:
        by[r["frame_id"],r["point_order"]][r["experiment_group"]]=r
    for f in by.values():
        a=f["A1"];t=f["T1"]
        current=triple(a,"ins_center")
        previous=triple(a,"previous_center")
        logged=np.fromstring(a["current_rotation_xyzw"],sep=" ")
        transform=Rotation.from_quat(logged)
        world=triple(a,"map_point_world")
        cam=transform.inv().apply(np.stack([world-current,world-previous]))
        independent=cv2.projectPoints(cam,np.zeros(3),np.zeros(3),k,d)[0].reshape(-1,2)
        max_current=max(max_current,np.linalg.norm(independent[0]-xy(a,"initial_pixel")))
        max_fixed=max(max_fixed,np.linalg.norm(independent[1]-xy(t,"initial_pixel")))
        max_axis=max(max_axis,np.linalg.norm((current-previous)-triple(a,"center_delta")))
        for g in ("N1","N3"):
            max_none=max(max_none,np.linalg.norm(xy(f[g],"initial_pixel")-xy(f[g],"previous_pixel")))
        seed_motions.append(float(a["ins_fixed_seed_px"]))
        branch_rows.append({**{k:a[k] for k in ("frame_id","sensor_time","point_order","landmark_id","ins_fixed_seed_px")},
                            **{g:int(f[g]["accepted"]) for g in LABELS}})
    report=dict(points_checked=len(by),max_ins_projection_error_px=max_current,max_fixed_projection_error_px=max_fixed,
                max_center_delta_error_m=max_axis,max_none_buffer_delta_px=max_none,
                center_shift_seed_px_p50=np.percentile(seed_motions,50),center_shift_seed_px_p90=np.percentile(seed_motions,90),
                center_shift_seed_px_max=max(seed_motions),camera_convention="T_wc; camera coordinates R_wc^T(P_w-C_w)")
    assert max(max_current,max_fixed)<.005 and max_axis<1e-10 and max_none==0.
    (out/"pyramid_coordinates_qa.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    table(out/"pyramid_point_decisions.csv",branch_rows)
    tests=[]
    for g in LABELS[1:]:
        same=[s for s in by.values() if s["A1"]["accepted"]=="1" and s[g]["accepted"]=="1"]
        distances=[np.linalg.norm(xy(s["A1"],"forward_pixel")-xy(s[g],"forward_pixel")) for s in same]
        trials=list(by.values())
        tests.append(dict(group=g,common_accepted=len(same),
                          added=sum(s["A1"]["accepted"]=="0" and s[g]["accepted"]=="1" for s in trials),
                          lost=sum(s["A1"]["accepted"]=="1" and s[g]["accepted"]=="0" for s in trials),
                          paired_pixel_delta_p90=np.percentile(distances,90),paired_pixel_delta_max=max(distances),
                          paired_pixel_delta_gt1=sum(d>1 for d in distances)))
    table(out/"pyramid_pair_recoveries.csv",tests)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    audit(ap.parse_args().output)
