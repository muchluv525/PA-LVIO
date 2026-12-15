"""Generate mode comparison and equal-scale trajectory plots from measured replays."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_map_tracking import read,pose_array


def draw(out):
    trajectory=out/"xianghanback"
    fig, (ax,ax2)=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for mode in "ABCDEF":
        case=trajectory/mode
        if not (case/"exit-code.txt").exists() or (case/"exit-code.txt").read_text().strip()!="0": continue
        p=pose_array(case/"trajectory.csv")
        t=p[:,0]-float((case/"sensor-origin.txt").read_text())
        ax.plot(p[:,1],p[:,2],label=mode,lw=1.0)
        mask=(t>384)&(t<392)
        ax.scatter(p[mask,1][::4],p[mask,2][::4],s=5,label=mode)
        step=np.r_[np.nan,np.linalg.norm(np.diff(p[:,1:4],axis=0),axis=1)]
        ax2.plot(t[mask],step[mask]*100,linewidth=1.0,label=mode)
    ax.set(title="Xianghanback trajectory",xlabel="FLU X (m)",ylabel="FLU Y (m)")
    ax.set_aspect("equal",adjustable="datalim")
    ax2.set(title="Trajectory increments near 387.8 s",xlabel="Camera-relative sensor time (s)",ylabel="Single IMU output step (cm)")
    for panel in (ax,ax2):
        h,l=panel.get_legend_handles_labels()
        if h:
            ordered=dict(zip(l,h))
            panel.legend(ordered.values(),ordered.keys())
        panel.grid(alpha=.2)
    fig.savefig(out/"trajectory_modes.png",dpi=160)
    plt.close(fig)
    stats=out/"shadow_same_input_summary.csv"
    if not stats.exists(): return
    rows=read(stats)
    fig, panels=plt.subplots(1,3,figsize=(11,3.7),layout="constrained")
    colors=plt.get_cmap("tab10").colors[:6]
    for ax,key,title in zip(panels,("accept_pct","fb_p90_px","median_track_ms"),
                            ("Accepted tracks (%)","P90 forward–backward error (px)","Median tracking time (ms)")):
        ax.bar([r["mode"] for r in rows],[float(r[key]) for r in rows],color=colors)
        ax.set(title=title,xlabel="Mode")
        ax.grid(axis="y",alpha=.2)
    fig.savefig(out/"shadow_modes.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    draw(parser.parse_args().output)
