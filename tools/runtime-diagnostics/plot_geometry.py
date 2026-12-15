"""Render raw image/CLAHE and per-feature residual evidence for the geometry report."""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geometry_common import rows


def draw(p):
    fig, panels = plt.subplots(2,3,figsize=(13,7.1),layout="constrained")
    for j, frame in enumerate((3865,3869,3872)):
        images = (p/f"images/raw-{frame}.png", p/f"cuda/clahe-{frame}.png")
        for i, (image, name) in enumerate(zip(images,("Raw grayscale","Runtime CUDA CLAHE"))):
            panels[i,j].imshow(cv2.imread(str(image),cv2.IMREAD_GRAYSCALE),cmap="gray",vmin=0,vmax=255)
            panels[i,j].set_title(f"{frame}  |  {name}")
            panels[i,j].axis("off")
    fig.savefig(p/"camera-frames.png",dpi=140)
    plt.close(fig)
    fig, panels = plt.subplots(1,3,figsize=(13,4.2),sharex=True,sharey=True,layout="constrained")
    case_names = ("archived_reprojection","affine","pose_refit_from_snapshot")
    metrics = {r["model"]:float(r["rms_px"]) for r in rows(p/"frame_pair_residual_pattern.csv")}
    pts = list(rows(p/"frame_pair_pattern_points.csv"))
    fixed = {x["landmark_id"]: (float(x["rect_obs_x"]),float(x["rect_obs_y"]))
             for x in rows(p/"frame_pair_geometry.csv") if x["source_frame_id"]=="3869" and x["observation_frame_id"]=="3872"}
    for a,mode,name in zip(panels,case_names,("Frozen graph","Robust affine fit","Relative pose refit")):
        group = [x for x in pts if x["model"] == mode]
        x,y = np.array([fixed[r["landmark_id"]] for r in group]).T
        u,v = np.array([[float(r["residual_x"]),float(r["residual_y"])] for r in group]).T
        q=a.quiver(x,y,u,v,np.hypot(u,v),cmap="viridis",clim=(0,32),angles="xy",scale_units="xy",scale=.22,
                   width=.005,headwidth=4)
        a.scatter(x,y,s=7,c="#1f2937")
        for xx,yy,r in zip(x,y,group):
            if r["landmark_id"] in {"8620","8654","8639","8649","8644"}:
                a.annotate(r["landmark_id"],(xx,yy),xytext=(4,-8),textcoords="offset points",fontsize=7)
        a.set_title(f"{name}\nRMS {metrics[mode]:.2f} px")
        a.set_xlabel("Rectified x (px)")
        a.grid(alpha=.18)
        a.set_xlim(0,1280)
        a.set_ylim(1024,0)
        a.set_aspect("equal")
    panels[0].set_ylabel("Rectified y (px)")
    fig.colorbar(q,ax=panels,label="Residual magnitude (px)",shrink=.85)
    fig.savefig(p/"frame-pair-residuals.png",dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    draw(parser.parse_args().output)
