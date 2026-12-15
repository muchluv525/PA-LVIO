"""Plot the paired factorial results and the serial box-culvert trajectories."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_map_tracking import pose_array
from geometry_common import rows

COLORS={"A1":"#215b8c","A3":"#51a4cf","T1":"#a15725","T3":"#dd9b37","N1":"#493983","N3":"#9d78c5"}
LABELS=list(COLORS)


def factorial(out):
    r={x["experiment_group"]:x for x in rows(out/"map_point_pyramid_factorial_summary.csv") if x["scope"]=="focus_all"}
    fig, ax=plt.subplots(1,3,figsize=(12,4.5),layout="constrained",gridspec_kw={"width_ratios":[1,1,1.5]})
    methods=[("A","INS pose"),("T","Fixed center"),("N","Unseeded")]
    annotated = set()
    for start,name in methods:
        for a,key in ((ax[0],"success_pct"),(ax[1],"tracking_time_ms_p50")):
            y=[float(r[start+str(i)][key]) for i in (1,3)]
            a.plot([1,3],y,marker="o",lw=2,color=COLORS[start+"1"],label=name)
            for xx,yy in zip([1,3],y):
                position = (key, xx, round(yy, 2))
                if position in annotated:
                    continue
                annotated.add(position)
                a.annotate(f"{yy:.2f}",(xx,yy),xytext=(4,2),textcoords="offset points",fontsize=8)
    for a,title,lab in zip(ax,("Paired tracking","CUDA wall time"),("Accepted (%)","Tracking P50 (ms)")):
        a.set(title=title,ylabel=lab,xlabel="maxLevel",xticks=[1,3],xlim=[.8,3.5])
        a.grid(alpha=.2)
    ax[0].legend(loc="lower right",fontsize=8)
    effects={r["contrast"]:r for r in rows(out/"pyramid_effects.csv")
             if r["metric"]=="success_percentage_points" and r["bootstrap"]=="frames"}
    specs=[("L3_minus_L1_average","L3 − L1"),("fixed_center_minus_INS_average","Fixed − INS"),
           ("unseeded_minus_INS_average","None − INS"),("interaction_A_minus_T","L × (INS − fixed)"),
           ("interaction_A_minus_N","L × (INS − none)")]
    for i,(k,label) in enumerate(specs):
        item=effects[k]
        x,lo,hi=[float(item[j]) for j in ("estimate","ci95_low","ci95_high")]
        ax[2].errorbar(x, i, xerr=[[x-lo], [hi-x]], fmt="o", color="#215b8c", capsize=3)
    ax[2].axvline(0,color="#526477",lw=1)
    ax[2].set(yticks=range(len(specs)),yticklabels=[n for _,n in specs],
              title="Paired effects with frame-bootstrap 95% CI",xlabel="Success difference (percentage points)")
    ax[2].invert_yaxis()
    ax[2].grid(axis="x",alpha=.2)
    fig.savefig(out/"pyramid_factorial.png",dpi=160)
    plt.close(fig)


def trajectories(out):
    cases={}
    for p in (out/"xianghanback").glob("*"):
        if p.name=="shadow" or not (p/"result.json").is_file(): continue
        x=pose_array(p/"trajectory.csv")
        t=float((p/"sensor-origin.txt").read_text())
        cases[p.name]=(x[:,0]-t,x[:,1:4])
    if not cases: return
    fig,ax=plt.subplots(2,2,figsize=(11.8,7.8),layout="constrained")
    repeats=[("A1_INS_L1","baseline","#215b8c"),("A1_repeat_2","repeat 2","#299573"),
             ("A1_repeat_3","repeat 3","#dd9241")]
    for key,(t,p) in sorted(cases.items()):
        if "repeat" in key: continue
        g=key[:2]
        ax[0,0].plot(p[:,0],p[:,1],lw=1,color=COLORS[g],label=g)
        step=np.r_[np.nan,np.linalg.norm(np.diff(p,axis=0),axis=1)]*100
        focus=(t>=385)&(t<=390)
        ax[0,1].plot(t[focus],step[focus],lw=.9,color=COLORS[g],label=g)
    for key,name,c in repeats:
        if key not in cases: continue
        t,p=cases[key]
        ax[1,0].plot(p[:,0],p[:,1],lw=1.2,color=c,label=name)
        if key==repeats[0][0]: continue
        tb,pb=cases[repeats[0][0]]
        window=(t>=tb.min())&(t<=tb.max())
        t=t[window];p=p[window]
        q=np.column_stack([np.interp(t,tb,pb[:,i]) for i in (0,1,2)])
        ax[1,1].plot(t,np.linalg.norm(p-q,axis=1),lw=1.2,color=c,label=name)
    for panel,title,x,y in zip(ax.ravel(),["Full box-culvert XY","Anomaly-window output increments",
                                            "A1 repeat XY","A1 repeated replay difference"],
                               ["FLU X (m)","Camera-relative time (s)","FLU X (m)","Camera-relative time (s)"],
                               ["FLU Y (m)","Single output step (cm)","FLU Y (m)","Position difference (m)"]):
        panel.set(title=title,xlabel=x,ylabel=y)
        panel.grid(alpha=.2)
        if panel.lines: panel.legend(fontsize=8)
    ax[0,0].set_aspect("equal",adjustable="datalim")
    ax[1,0].set_aspect("equal",adjustable="datalim")
    fig.savefig(out/"pyramid_serial_trajectories.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    factorial(args.output)
    trajectories(args.output)
