"""Estimate image-only PnP agreement on the shared shadow measurements."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from analyze_map_tracking import read,write,percentile


def evaluate(path):
    profile=yaml.safe_load((path/"config.yaml").read_text())
    fx,fy,cx,cy=profile["visual"]["intrinsic"][:4]
    k=np.array([[fx,0.,cx],[0.,fy,cy],[0.,0.,1.]])
    if profile["ros"]["resize_image_to_half"]:
        k[:2]*=.5
    distortion=np.array(profile["visual"]["distortion"])
    groups=defaultdict(list)
    for r in read(path/"map_point_tracking_ablation.csv"):
        if r["accepted"]=="1":
            groups[(r["mode"],r["sensor_time"])].append(r)
    report=[]
    for (mode,stamp),r in sorted(groups.items()):
        data=np.array([[float(x[f]) for f in ("world_x","world_y","world_z","tracked_x","tracked_y")] for x in r])
        data=data[np.isfinite(data).all(1)]
        n=len(data)
        if n<12: continue
        # Fit on one parity of the common input ordering and score held-out points.
        test=np.arange(n)%2==1
        world,img=np.ascontiguousarray(data[:,:3]),np.ascontiguousarray(data[:,3:])
        cv2.setRNGSeed(859)
        ok,rv,tv,inliers=cv2.solvePnPRansac(world[~test],img[~test],k,distortion,
                                          iterationsCount=200,reprojectionError=2.5,confidence=.995,
                                          flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers)<6: continue
        points,_=cv2.projectPoints(world[test],rv,tv,k,distortion)
        error=np.linalg.norm(points.reshape(-1,2)-img[test],axis=1)
        report.append(dict(mode=mode,sensor_time=stamp,fit_points=int(np.sum(~test)),holdout_points=len(error),
                           fit_inliers=len(inliers),heldout_inlier_fraction=np.mean(error<=2.5),
                           holdout_p50_px=percentile(error,50),holdout_p90_px=percentile(error,90)))
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shadow",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    write(args.output,evaluate(args.shadow))
