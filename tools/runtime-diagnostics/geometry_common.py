"""Shared read-only archive and coordinate helpers for the 859 geometry audit."""
import csv
import hashlib
from pathlib import Path
import sqlite3
import struct

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import yaml


def rows(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def table(path, records):
    data = list(records)
    if not data:
        raise ValueError(f"empty table: {path}")
    columns = list(dict.fromkeys(k for row in data for k in row))
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        write = csv.DictWriter(f, fieldnames=columns)
        write.writeheader()
        write.writerows(data)


def numbers(value):
    return np.array([float(x) for x in value.split()])


def compact(value):
    return " ".join(f"{x:.12g}" for x in np.asarray(value).ravel())


class Cdr:
    def __init__(self, data):
        self.data = data
        self.pos = 4
        if data[:2] not in (b"\x00\x01", b"\x00\x00"):
            raise ValueError("unsupported CDR encoding")
        self.endian = "<" if data[:2] == b"\x00\x01" else ">"

    def align(self, n):
        self.pos += (-(self.pos - 4)) % n

    def get(self, code, n):
        self.align(n)
        value, = struct.unpack_from(self.endian + code, self.data, self.pos)
        self.pos += n
        return value

    def string(self):
        n = self.get('I', 4)
        value = self.data[self.pos:self.pos + n - 1].decode()
        self.pos += n
        return value

    def header(self):
        t = self.get('i', 4) * 1_000_000_000 + self.get('I', 4)
        return t, self.string()


def connect(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def camera_geometry(profile):
    fx, fy, cx, cy, *skew = profile["visual"]["intrinsic"]
    scale = .5 if profile["ros"]["resize_image_to_half"] else 1.
    return np.array([[fx*scale, (skew[0] if skew else 0.)*scale, cx*scale],
                     [0., fy*scale, cy*scale], [0., 0., 1.]]), np.array(profile["visual"]["distortion"])


def rotation(q):
    return Rotation.from_quat(np.asarray(q))


def compose(a, b):
    p, r = a
    q, s = b
    return p + r.apply(q), r * s


def unpack_pose(value):
    return np.array(value[:3]), rotation(value[3:7])


def relative(a, b):
    pa, ra = a
    pb, rb = b
    return rb.inv().apply(pa - pb), rb.inv() * ra


class Trajectory:
    def __init__(self, file):
        data = np.loadtxt(file, ndmin=2)
        # Some R4 runs emit ambiguous duplicate timestamps. Drop their entries.
        unique, index, count = np.unique(data[:, 0], return_index=True, return_counts=True)
        self.t = unique[count == 1]
        # ROS 2 offline publishes FLU. Frozen Ceres states use FRD for both bases.
        self.p = data[index[count == 1], 1:4] * [1., -1., -1.]
        self.r = Slerp(self.t, Rotation.from_quat(data[index[count == 1], 4:8] * [1., -1., -1., 1.]))

    def at(self, time):
        time = np.asarray(time)
        if np.any(time < self.t[0]) or np.any(time > self.t[-1]):
            raise ValueError("trajectory query outside capture")
        p = np.stack([np.interp(time, self.t, self.p[:, k]) for k in range(3)], axis=-1)
        return p, self.r(time)


class Capture:
    def __init__(self, prior_run, previous_report):
        self.prior = Path(prior_run)
        self.history = Path(previous_report)
        self.files = self.prior / "runtime-diagnostics"
        self.file = self.files / "backend-snapshots/optimization-859.yaml"
        self.snapshot = yaml.safe_load(self.file.read_bytes())
        self.profile = yaml.safe_load((self.prior / "config.yaml").read_bytes())
        self.imu_trajectory = Trajectory(self.prior/"trajectory.csv")
        self.k, self.dist = camera_geometry(self.profile)
        self.meta = {int(x["factor_id"]): x for x in rows(self.files/"factor_detail.csv")
                     if x["optimization_id"]=="859" and x["stage"]=="before"}
        self.sources = {int(x["factor_id"]): x for x in rows(self.history/"msc_outlier_ranking.csv")}
        self.f2m = {int(x["scan_id"]): x for x in rows(self.files/"f2m_diagnostics.csv")
                    if x["optimization_id"]=="859" and x["stage"]=="local"}
        self.all_msc = [i for i, row in self.meta.items() if row["subtype"]=="hybrid_msc"]
        self.cohort = [i for i in self.all_msc if self.meta[i]["reference_id"]=="3869"]
        assert self.snapshot["id"]==859 and len(self.all_msc)==20 and len(self.cohort)==16
        for i, v in self.meta.items():
            f = self.factor(i)
            assert f["cost"]["type"]==v["subtype"] and " ".join(str(x+1) for x in f["blocks"])==v["parameter_ids"]

    def factor(self, ordinal):
        return self.snapshot["factors"][ordinal-1]

    def block(self, i):
        return self.snapshot["parameters"][i]

    def cam_pose(self, body_i, camera_i):
        return compose(unpack_pose(self.block(body_i)["value"]), unpack_pose(self.block(camera_i)["value"]))

    def frame_rows(self):
        keyed = { (int(x["factor_id"]),int(x["observation_frame_id"])): x
                  for x in rows(self.history/"msc_image_crosscheck.csv") }
        for i in self.all_msc:
            f, meta = self.factor(i), self.meta[i]
            blocks, depth = f["blocks"], f["cost"]["depth"]
            for j, (obs, child) in enumerate(zip(map(int, meta["obs_ids"].split()), f["cost"]["children"][:-1]), 1):
                ref = int(meta["reference_id"])
                origin, target = self.cam_pose(blocks[0],blocks[-1]), self.cam_pose(blocks[2*j],blocks[-1])
                addr0, addr1 = self.block(blocks[0]), self.block(blocks[2*j])
                a,b = np.asarray(child["points"])
                tda,tdb = self.block(blocks[1])["value"][0], self.block(blocks[2*j+1])["value"][0]
                td_res = np.array([tda,tdb]) - child["td"]
                a,b = np.array([a,b]) - td_res[:,None] * child["velocities"]
                world = origin[0] + origin[1].apply(a*depth)
                pc = target[1].inv().apply(world-target[0])
                xy = pc[:2]/pc[2] - b[:2]
                white = np.array(child["sqrt_info"]).reshape(2,2) @ xy
                pix = self.k[:2,:2] @ xy
                ra, rb = origin[1].apply(a), target[1].apply(b)
                entry = dict(frame_id=self.snapshot["frame"],optimization_id=859,sensor_time=self.snapshot["time"],
                             factor_id=i,landmark_id=int(meta["landmark_id"]),source_frame_id=ref,observation_frame_id=obs,
                             state_id=addr1["state"],scan_id=None,map_generation=None,
                             ref_time=addr0["time"],obs_time=addr1["time"],dt_s=addr1["time"]-addr0["time"],
                             ref_u=a[0],ref_v=a[1],obs_u=b[0],obs_v=b[1],depth_m=depth,
                             inverse_depth_per_m=1./depth, ref_pose=compact([*origin[0],*origin[1].as_quat()]),
                             obs_pose=compact([*target[0],*target[1].as_quat()]),
                             raw_ref_x=float(keyed[i,obs]["reference_raw_x"]),raw_ref_y=float(keyed[i,obs]["reference_raw_y"]),
                             raw_obs_x=float(keyed[i,obs]["observation_raw_x"]),raw_obs_y=float(keyed[i,obs]["observation_raw_y"]),
                             td0_delta_s=td_res[0],td1_delta_s=td_res[1],
                             rect_ref_x=(self.k@a)[0],rect_ref_y=(self.k@a)[1],
                             rect_obs_x=(self.k@b)[0],rect_obs_y=(self.k@b)[1],
                             rect_prediction_x=(self.k@(pc/pc[2]))[0],rect_prediction_y=(self.k@(pc/pc[2]))[1],
                             normalized_residual_x=xy[0],normalized_residual_y=xy[1],
                             raw_rect_px_x=pix[0],raw_rect_px_y=pix[1],px_norm=np.linalg.norm(pix),
                             white_x=white[0],white_y=white[1],
                             world_ray_parallax_deg=np.degrees(np.arctan2(np.linalg.norm(np.cross(ra,rb)),ra@rb)))
                yield entry, origin, target, world, keyed[i,obs]

    def save_snapshot_digest(self, out):
        Path(out,"snapshot-sha256.txt").write_text(hashlib.sha256(self.file.read_bytes()).hexdigest()+"\n")
