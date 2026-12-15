"""Check appearance and keyframe-to-keyframe CPU LK on saved ROS 2 image observations."""

import argparse
import csv
from pathlib import Path
import sqlite3
import struct

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
import yaml


def read_cdr(data):
    """Read the standard ROS 2 CompressedImage payload with default CDR alignment."""
    if data[:2] not in (b"\x00\x01", b"\x00\x00"):
        raise ValueError("unsupported CDR representation")
    endian = "<" if data[:2] == b"\x00\x01" else ">"
    sec, ns = struct.unpack_from(endian + "iI", data, 4)
    cursor = 12
    for _ in range(2):
        cursor += (-(cursor - 4)) & 3
        length, = struct.unpack_from(endian + "I", data, cursor)
        cursor += 4 + length
    cursor += (-(cursor - 4)) & 3
    length, = struct.unpack_from(endian + "I", data, cursor)
    payload = memoryview(data)[cursor + 4:cursor + 4 + length]
    if len(payload) != length:
        raise ValueError("invalid image payload length")
    return sec + ns / 1e9, np.frombuffer(payload, dtype=np.uint8)


def read_images(db, sensor_times):
    records = {}
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        topic, = conn.execute("SELECT id FROM topics WHERE type=?", ("sensor_msgs/msg/CompressedImage",)).fetchone()
        start, end = conn.execute("SELECT MIN(timestamp), MAX(timestamp) FROM messages WHERE topic_id=?", (topic,)).fetchone()
        # The dataset-specific mapping supplies a small SQL search window. Header stamps are checked below.
        receive_offset = 1783564169.9235227 + 387.793 - 1703981944.200349
        low = max(start, round((min(sensor_times) + receive_offset - 2.) * 1e9))
        high = min(end, round((max(sensor_times) + receive_offset + 2.) * 1e9))
        best = {t: (float("inf"), None, None) for t in sensor_times}
        for receive, data in conn.execute("SELECT timestamp, data FROM messages WHERE topic_id=? AND timestamp BETWEEN ? AND ?",
                                          (topic, low, high)):
            stamp, payload = read_cdr(data)
            for t in sensor_times:
                difference = abs(stamp - t)
                if difference < best[t][0]:
                    best[t] = (difference, stamp, payload)
        for t, (distance, stamp, payload) in best.items():
            if distance > 1e-4:
                raise ValueError(f"exact image missing near sensor timestamp {t:.9f}")
            records[t] = (stamp, cv2.imdecode(payload, cv2.IMREAD_GRAYSCALE))
    return records


def raw_pixel(rect, k, dist):
    def undist(u):
        return cv2.undistortPoints(np.asarray(u).reshape(1, 1, 2), k, dist, P=k).ravel()
    normalized = np.linalg.inv(k) @ np.r_[rect, 1.]
    guess, _ = cv2.projectPoints(normalized.reshape(1, 1, 3), np.zeros(3), np.zeros(3), k, dist)
    result = least_squares(lambda u: undist(u) - rect, guess.ravel(), max_nfev=40)
    if np.linalg.norm(result.fun) > .001:
        raise ValueError(f"inverse undistort mismatch for pixel {rect}")
    return result.x, np.linalg.norm(result.fun)


def lk(im0, im1, p0, p1, seed):
    # This uses a whole keyframe interval and a CPU operator, so it is independent
    # of the production adjacent-frame CUDA flow and cannot recover its status.
    params = dict(winSize=(21, 21), maxLevel=3, criteria=(3, 30, .01))
    a, b = [np.array(p, dtype=np.float32).reshape(1, 1, 2) for p in (p0,p1)]
    end, ok, _ = cv2.calcOpticalFlowPyrLK(im0, im1, a, b.copy() if seed else None,
                                         flags=cv2.OPTFLOW_USE_INITIAL_FLOW if seed else 0, **params)
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(im1, im0, end, None, **params)
    return int(ok[0,0]), int(back_ok[0,0]), float(np.linalg.norm(back-a)), float(np.linalg.norm(end-b))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    out = args.output
    with (out/"msc_factor_detail.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["optimization_id"] == "859" and r["stage"] == "before"
                and r["record"] == "observation"]
    profile = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    fx, fy, cx, cy = profile["visual"]["intrinsic"][:4]
    skew = profile["visual"]["intrinsic"][4] if len(profile["visual"]["intrinsic"]) == 5 else 0.
    k = np.array([[fx,skew,cx], [0.,fy,cy], [0.,0.,1.]])
    distortion = np.array(profile["visual"]["distortion"])
    ids = {int(r[id_col]): float(r[t_col]) for r in rows for id_col,t_col in (
        ("reference_frame_id","reference_sensor_time_s"),("observation_frame_id","observation_sensor_time_s"))}
    data = read_images(args.db, set(ids.values()))
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    images = {frame: data[t][1] for frame,t in ids.items()}
    equalized = {frame: clahe.apply(im) for frame,im in images.items()}
    records = []
    for row in rows:
        ref, obs = int(row["reference_frame_id"]), int(row["observation_frame_id"])
        rectify = [np.array([float(v) for v in row[key].split()]) for key in ("reference_rectified_pixel", "rectified_pixel")]
        (a, ea),(b, eb) = [raw_pixel(v,k,distortion) for v in rectify]
        initial={"frame_id":row["frame_id"],"optimization_id":859,"sensor_time_s":row["sensor_time_s"],
                 "factor_id":row["factor_id"],"landmark_id":row["landmark_id"],"state_id":row["observation_state_id"],
                 "reference_frame_id":ref,"observation_frame_id":obs,
                 "reference_raw_image_stamp":data[ids[ref]][0],"observation_raw_image_stamp":data[ids[obs]][0],
                 "reference_raw_x":a[0],"reference_raw_y":a[1],"observation_raw_x":b[0],"observation_raw_y":b[1],
                 "inverse_undistort_pixel_check":max(ea,eb)}
        for mode, seed in (("seeded",True),("unseeded",False)):
            for name,val in zip(("forward","reverse","fb_px","vs_archived_px"),lk(equalized[ref],equalized[obs],a,b,seed)):
                initial[f"{mode}_{name}"]=val
        records.append(initial)
    with (out/"msc_image_crosscheck.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    fig, axes = plt.subplots(1,3,figsize=(14,5.3),layout="constrained")
    frames = (3865,3869,3872)
    for frame, ax in zip(frames, axes):
        ax.imshow(images[frame],cmap="gray",vmin=0,vmax=255)
        ax.set_title(f"Image frame {frame}")
        ax.set_axis_off()
        for r in records:
            c = None
            if frame==r["reference_frame_id"]:
                c="reference"
            if frame==r["observation_frame_id"]:
                c="observation"
            if c is None: continue
            x,y = r[f"{c}_raw_x"],r[f"{c}_raw_y"]
            strong=int(r["factor_id"]) in (26,27,28,30,32,33,34,35)
            color="#ffba35" if strong else "#2ed8db"
            ax.scatter([x],[y],s=30,facecolors="none",edgecolors=color,linewidths=.9)
            if strong:
                ax.annotate(r["landmark_id"],(x,y),xytext=(8,2),textcoords="offset points",fontsize=7,color=color)
    fig.suptitle("859 MSC observations projected back to the recorded raw images")
    fig.savefig(out/"msc_859_observations.png",dpi=165)
    print(f"Matched {len(images)} recorded images and checked {len(records)} observations")


if __name__=="__main__":
    main()
