"""Prepare same-snapshot Ceres experiments and export the paired diagnostics."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2
import yaml


FOCUS = (858, 859, 860, 861)
NAMED_MSC = {35: 8620, 34: 8626, 32: 8639, 30: 8644, 27: 8649}
NAMED_F2M = {146: (3780, 842), 147: (3872, 868)}
STATE_FIELDS = ("px_m py_m pz_m qx qy qz qw vx_m_s vy_m_s vz_m_s bgx_rad_s bgy_rad_s bgz_rad_s "
                "bax_m_s2 bay_m_s2 baz_m_s2").split()
REPLAY_FIELDS = "px py pz qx qy qz qw vx vy vz bgx bgy bgz bax bay baz".split()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"empty output: {path}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)


def seq(value, kind=float):
    return [kind(v) for v in value.split()] if value else []


def encoded(values):
    return " ".join(f"{v:.17g}" for v in values)


def rows_by_id(path, stage):
    return {(int(r["optimization_id"]), int(r["factor_id"])): r for r in read_csv(path)
            if int(r["optimization_id"]) in FOCUS and r["stage"] == stage and r["factor_id"]}


def source_inputs(run):
    old = run / "runtime-diagnostics"
    before = rows_by_id(old / "factor_detail.csv", "before")
    snapshots, manifests = {}, []
    for op in FOCUS:
        file = old / "backend-snapshots" / f"optimization-{op}.yaml"
        data = file.read_bytes()
        s = yaml.safe_load(data)
        if int(s["id"]) != op:
            raise ValueError(f"snapshot ID mismatch: {file}")
        live = [r for (i, _), r in before.items() if i == op]
        if len(live) != len(s["factors"]):
            raise ValueError(f"online factor count differs: {op}")
        for factor_id, f in enumerate(s["factors"], 1):
            row = before[op, factor_id]
            if (f["cost"]["type"] != row["subtype"] or f["loss"] != row["loss"]
                    or f["cull"] != bool(int(row["cull_eligible"]))
                    or [v + 1 for v in f["blocks"]] != seq(row["parameter_ids"], int)):
                raise ValueError(f"factor ordinal or block mapping differs: {op}/{factor_id}")
        snapshots[op] = s
        manifests.append({"optimization_id": op, "frame_id": s["frame"], "sensor_time_s": s["time"],
                          "factors": len(live), "sha256": hashlib.sha256(data).hexdigest()})
    for factor, landmark in NAMED_MSC.items():
        if int(before[859, factor]["landmark_id"]) != landmark:
            raise ValueError(f"landmark mismatch: 859/{factor}")
    for factor, (scan, state) in NAMED_F2M.items():
        row = before[859, factor]
        f = snapshots[859]["factors"][factor - 1]
        if int(row["source_id"]) != scan or int(snapshots[859]["parameters"][f["blocks"][0]]["state"]) != state:
            raise ValueError(f"F2M scan/target mismatch: 859/{factor}")
    return old, snapshots, before, manifests


def prepare(run, out, container_root):
    old, snapshots, before, manifests = source_inputs(run)
    post = rows_by_id(old / "factor_detail.csv", "after_first")
    plan, screens, experiment_metadata = [], [], []
    for op, s in snapshots.items():
        ids = [f for (i, f), row in before.items() if i == op and row["subtype"] == "hybrid_msc"]
        f2m = [f for (i, f), row in before.items() if i == op and row["subtype"] == "lidar_f2m_pose"]
        if (op == 859 and len(ids) != 20) or len(f2m) != 2:
            raise ValueError(f"unexpected MSC or F2M counts: {op}")
        cases = []

        def add(name, remove=(), shadow=(), after_first=(), trace=False):
            row = {"name": name, "remove": list(remove), "after_first": list(after_first), "shadow": list(shadow)}
            if trace:
                row["trace"] = True
            cases.append(row)
            all_remove = (*remove, *after_first)
            experiment_metadata.append({
                "optimization_id": op, "case": name, "remove_ids": " ".join(map(str, remove)),
                "post_first_remove_ids": " ".join(map(str, after_first)),
                "remove_landmark_ids": " ".join(before[op, f]["landmark_id"] for f in all_remove
                                               if int(before[op, f]["landmark_id"]) >= 0),
                "shadow_ids": " ".join(str(f["id"]) for f in shadow),
                "shadow_landmark_ids": " ".join(before[op, f["id"]]["landmark_id"] for f in shadow),
                "shadow_spec": json.dumps(list(shadow), separators=(",", ":")),
            })

        add("MSC-A", trace=True)
        for f in ids:
            add(f"MSC-B-{f}", (f,))
        add("MSC-I", ids)
        add("F2M-A")
        add("F2M-B1", f2m[:1])
        add("F2M-B2", f2m[1:])
        add("F2M-B3", f2m)
        if op == 859:
            for label, f in zip("CDEFG", NAMED_MSC):
                add(f"MSC-{label}", (f,))
            add("MSC-H", tuple(NAMED_MSC))
            for f in ids:
                add(f"MSC-visual-{f}", shadow=({"id": f, "include_depth": False},))
                frames = seq(before[op, f]["obs_ids"], int)
                if len(frames) > 1:
                    for k, frame in enumerate(frames):
                        add(f"MSC-omit-observation-{f}-{frame}", shadow=(
                            {"id": f, "include_depth": True, "omit_observations": [k]},))
            add("MSC-visual-top5", shadow=[{"id": f, "include_depth": False} for f in NAMED_MSC])
            add("MSC-visual-all", shadow=[{"id": f, "include_depth": False} for f in ids])

        for label, table, tail, after in (
            ("MSC-screen-pre99", before, .01, False),
            ("MSC-screen-bonferroni95", before, .05 / len(ids), False),
            ("MSC-screen-post99", post, .01, True),
        ):
            selected = []
            for f in ids:
                row = table[op, f]
                dim = int(row["dimensions"])
                r2 = 2 * float(row["raw_cost"])
                cutoff = float(chi2.isf(tail, dim))
                screens.append({"frame_id": s["frame"], "optimization_id": op, "sensor_time_s": s["time"],
                                "experiment": label, "stage": row["stage"], "factor_id": f,
                                "landmark_id": row["landmark_id"], "degrees_of_freedom": dim, "tail": tail,
                                "white_norm_squared": r2, "nominal_chi2_cutoff": cutoff,
                                "selected": int(r2 > cutoff)})
                if r2 > cutoff:
                    selected.append(f)
            add(label, after_first=selected if after else (), remove=selected if not after else ())
        plan.append({"file": str(PurePosixPath(container_root) / f"optimization-{op}.yaml"), "cases": cases})
    out.mkdir(parents=True, exist_ok=True)
    (out / "factor_suite_plan.yaml").write_text(yaml.safe_dump({"snapshots": plan}, sort_keys=False), encoding="utf-8")
    write_csv(out / "snapshot_manifest.csv", manifests)
    write_csv(out / "msc_screening.csv", screens)
    write_csv(out / "factor_suite_experiments.csv", experiment_metadata)
    print(f"Verified {len(snapshots)} snapshots and prepared {sum(len(s['cases']) for s in plan)} experiments")


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def metrics(x):
    if not len(x):
        return dict(rms=None, p90=None, max=None, norm=None)
    return dict(rms=rms(x), p90=float(np.sort(np.abs(x))[math.ceil(.9 * len(x)) - 1]),
                max=float(np.max(np.abs(x))), norm=float(np.linalg.norm(x)))


def camera_pose(snapshot, i, j):
    b = snapshot["parameters"][i]["value"]
    c = snapshot["parameters"][j]["value"]
    rb, rc = Rotation.from_quat(b[3:]), Rotation.from_quat(c[3:])
    return (rb * rc).as_matrix(), np.asarray(b[:3]) + rb.apply(c[:3])


def skew(p):
    x, y, z = p
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def geometric_depth(f, s):
    """Reproduce the geometry formula on the captured active pose/observation subset."""
    blocks = f["blocks"]
    children = f["cost"]["children"][:-1]
    R0, t0 = camera_pose(s, blocks[0], blocks[-1])
    candidates = []
    for k, child in enumerate(children, 1):
        R1, t1 = camera_pose(s, blocks[2*k], blocks[-1])
        R, t = R1.T @ R0, R1.T @ (t0 - t1)
        p0, p1 = np.array(child["points"])
        S = skew(p1)
        q, n = S @ R @ p0, S @ t
        theta, scale = np.linalg.norm(q), np.linalg.norm(n)
        if theta <= 1e-12 or scale <= 1e-12:
            continue
        warped = R @ p0
        c0 = (S @ R).T @ q / theta * (-scale / theta**2)
        c1 = (-skew(warped)).T @ q / theta * (-scale / theta**2)
        n1 = (-skew(t)).T @ n / scale / theta
        sigmas = 1. / np.diag(np.asarray(child["sqrt_info"]).reshape(2, 2))
        sigma = np.linalg.norm(np.hstack((c0[:2]*sigmas, (c1+n1)[:2]*sigmas)))
        parallax = np.degrees(np.arctan2(theta, p1 @ warped))
        candidates.append((theta, k - 1, scale / theta, sigma, parallax))
    return max(candidates) if candidates else (math.nan, -1, math.nan, math.nan, math.nan)


def baseline_qa(old, out):
    online = {(int(r["optimization_id"]), r["stage"], int(r["state_id"])): r for r in read_csv(old / "states.csv")}
    optimizer = {(int(r["optimization_id"]), r["stage"]): r for r in read_csv(old / "optimization.csv")}
    costs = defaultdict(float)
    for row in read_csv(old / "factor_detail.csv"):
        if row["active"] == "1":
            costs[int(row["optimization_id"]), row["stage"]] += float(row["robust_cost"])
    previous = {(int(r["optimization_id"]), r["stage"]): r for r in read_csv(old / "ablation_summary.csv") if r["case"] == "A"}
    position, orientation, velocity, gyro, accel, cost, solver_cost = [], [], [], [], [], [], []
    rows = 0
    for row in read_csv(out / "msc_ablation_states.csv"):
        if row["case"] not in ("MSC-A", "F2M-A"):
            continue
        live = online[int(row["optimization_id"]), row["stage"], int(row["state_id"])]
        d = np.array([float(row[k]) - float(live[n]) for k, n in zip(REPLAY_FIELDS, STATE_FIELDS)])
        for values, block in ((position, d[:3]), (orientation, d[3:7]), (velocity, d[7:10]),
                              (gyro, d[10:13]), (accel, d[13:16])):
            values.append(float(np.linalg.norm(block)))
        rows += 1
    termination = {-1: "not_run", 0: "CONVERGENCE", 1: "NO_CONVERGENCE", 2: "FAILURE",
                   3: "USER_SUCCESS", 4: "USER_FAILURE"}
    for row in read_csv(out / "msc_ablation_summary.csv"):
        if row["case"] not in ("MSC-A", "F2M-A"):
            continue
        key = int(row["optimization_id"]), row["stage"]
        live, previous_a = optimizer[key], previous[key]
        cost.append(abs(float(row["robust_graph_cost"]) - costs[key]))
        if int(live["residual_blocks"]) != int(row["active_factors"]) or int(live["residual_dimensions"]) != int(row["active_dimensions"]):
            raise ValueError(f"factor/dimension mismatch: {key}")
        if live["successful_steps"] != row["successful_steps"] or live["unsuccessful_steps"] != row["failed_steps"]:
            raise ValueError(f"iteration mismatch: {key}")
        if (int(row["cull_removed"]) != int(previous_a["cull_removed"])
                or row["termination"] != previous_a["termination"]
                or row["termination"] != termination[int(live["termination"])]):
            raise ValueError(f"solver/cull mismatch: {key}")
        if row["termination"] != "not_run":
            for k in ("initial_cost", "final_cost"):
                solver_cost.append(abs(float(row[k]) - float(previous_a[k])))
    report = dict(states=rows, max_position_m=max(position), max_quaternion_l2=max(orientation), max_velocity_m_s=max(velocity),
                  max_bg_rad_s=max(gyro), max_ba_m_s2=max(accel), max_graph_cost_abs=max(cost),
                  max_saved_A_solver_cost_abs=max(solver_cost))
    if max(position + velocity + gyro + accel) > 1e-6 or max(orientation) > 1e-7 or max(cost + solver_cost) > 1e-6:
        raise ValueError(f"A failed comparison: {report}")
    return report


def f2m_output(old, out, summary, states, groups, factor_rows):
    source = read_csv(old / "f2m_diagnostics.csv")
    correlations = []
    for op in FOCUS:
        entries = [r for r in source if int(r["optimization_id"]) == op and r["stage"] == "before"]
        for main in entries:
            local = next(r for r in source if r["record"] == "solve" and r["optimization_id"] == main["optimization_id"]
                         and r["scan_id"] == main["scan_id"] and r["map_generation"] == main["map_generation"])
            d, v = [np.array(seq(local[k])) for k in ("covariance_diagonal", "covariance_eigenvalues")]
            off = max(0., float(v @ v - d @ d)) / 2
            scale = float((np.sum(d)**2 - d @ d) / 2)
            correlations.append({"frame_id": main["frame_id"], "optimization_id": op, "sensor_time_s": main["sensor_time_s"],
                                 "factor_id": main["factor_id"], "scan_id": main["scan_id"],
                                 "state_id": main["target_state_id"], "map_generation": main["map_generation"],
                                 "off_diagonal_frobenius": math.sqrt(2*off),
                                 "max_abs_correlation_lower_bound": math.sqrt(off/scale) if scale else math.nan,
                                 "full_matrix_available_historical": 0, **{k: local[k] for k in ("map_points", "valid_planes",
                                   "retained_planes", "normal_eigenvalues", "normal_scatter", "plane_hessian_eigenvalues",
                                   "plane_hessian_condition", "covariance_eigenvalues", "covariance_diagonal", "std",
                                   "initial_pose", "solved_pose", "delta_position_m", "delta_attitude_deg",
                                   "first_termination", "second_termination")},
                                 "cull_eligible": main["cull_eligible"], "loss": main["loss"],
                                 "world_white_translation": main["white_translation"], "white_rotation": main["white_rotation"]})
    write_csv(out / "f2m_historical_covariance_evidence.csv", correlations)
    combined = []
    for row in states:
        if not row["case"].startswith("F2M-"):
            continue
        key = (row["optimization_id"], row["case"], row["stage"])
        result = {**summary[key], **row}
        group = groups[key]
        for family, name in (("lidar_f2m_pose", "f2m"), ("lidar_plane_ba", "plane_ba"), ("imu_preintegration", "imu")):
            for k in ("factors", "dimensions", "rms", "max", "robust_cost"):
                result[f"{name}_{k}"] = group.get(family, {}).get(k, 0 if k in ("factors", "dimensions") else "")
        for member in factor_rows[key]:
            if member["subtype"] == "lidar_f2m_pose":
                result[f"factor_{member['factor_id']}_white"] = member["white_residual"]
        combined.append(result)
    write_csv(out / "f2m_single_ablation.csv", combined)
    return correlations


def analyze(run, out):
    old, snapshots, before, _ = source_inputs(run)
    live_msc = { (int(r["optimization_id"]), int(r["factor_id"]), r["stage"]): r
                 for r in read_csv(old / "msc_diagnostics.csv") if int(r["optimization_id"]) in FOCUS }
    traces = read_csv(out / "msc_linearization.csv")
    connection = {}
    for row in read_csv(old / "factor_connectivity.csv"):
        if (row["subtype"] == "hybrid_msc" and row["kind_a"] == "pose" and row["block_a"] == row["block_b"]
                and int(row["optimization_id"]) in FOCUS):
            connection[int(row["optimization_id"]), int(row["factor_id"]), row["stage"], int(row["state_a"])] = row
    cases = {(r["optimization_id"], r["case"], r["stage"]): r for r in read_csv(out / "msc_ablation_summary.csv")}
    states = read_csv(out / "msc_ablation_states.csv")
    groups, factor_rows = defaultdict(dict), defaultdict(list)
    for row in read_csv(out / "msc_ablation_residuals.csv"):
        groups[row["optimization_id"], row["case"], row["stage"]][row["subtype"]] = row
    for row in read_csv(out / "factor_ablation_residuals.csv"):
        factor_rows[row["optimization_id"], row["case"], row["stage"]].append(row)
    newer = { (m["optimization_id"], m["case"]): m for m in read_csv(out / "factor_suite_experiments.csv") }
    def include_experiment(row):
        source = newer[row["optimization_id"], row["case"]]
        return {**row, **{key: value for key, value in source.items()
                         if key not in ("optimization_id", "case")}}

    write_csv(out / "msc_ablation_summary.csv", [include_experiment(row) for row in cases.values()])
    write_csv(out / "msc_ablation_states.csv", [include_experiment(row) for row in states])
    write_csv(out / "msc_ablation_residuals.csv",
              [include_experiment(row) for combined in groups.values() for row in combined.values()])
    config = yaml.safe_load((run / "config.yaml").read_text())
    intrinsics = config["visual"]["intrinsic"]
    fx, fy, cx, cy = intrinsics[:4]
    pixel_skew = intrinsics[4] if len(intrinsics) == 5 else 0.
    if config["ros"]["resize_image_to_half"]:
        fx, fy, cx, cy, pixel_skew = (v / 2 for v in (fx, fy, cx, cy, pixel_skew))
    details, before_summary = [], defaultdict(list)
    snapshot_geometry = {(op, f): geometric_depth(snapshots[op]["factors"][f-1], snapshots[op])
                         for op, f in before if before[op, f]["subtype"] == "hybrid_msc"}
    for t in traces:
        op, factor, stage = int(t["optimization_id"]), int(t["factor_id"]), t["stage"]
        s = snapshots[op]
        f = s["factors"][factor-1]
        row = live_msc[op, factor, stage]
        ids = seq(row["observation_frames"], int)
        latest = int(s["states"][-1]["id"])
        latest_j = connection.get((op, factor, stage, latest), {})
        g = seq(latest_j.get("robust_gradient_a")) or [0.]*6
        h = seq(latest_j.get("robust_hessian")) or [0.]*36
        all_terms = np.array(seq(t["white_before"]))
        qr = np.array(seq(t["q2_row_major"])).reshape(len(all_terms), -1)
        projected = np.array(seq(t["white_joint"]))
        image, ld = all_terms[:-1], all_terms[-1]
        image_projection = qr[:-1].T @ image
        depth_projection = qr[-1] * ld
        joint = metrics(projected)
        geometry = snapshot_geometry[op, factor]
        std = float(row["lidar_depth_std_m"])
        geometry_delta = geometry[2] - float(row["lidar_depth_m"])
        measurement_term = float(projected @ projected)
        data = {"frame_id": t["frame_id"], "optimization_id": op, "sensor_time_s": s["time"], "stage": stage,
                "factor_id": factor, "landmark_id": int(row["landmark_id"]), "state_id": latest,
                "reference_frame_id": int(row["reference_frame_id"]), "observation_frame_ids": row["observation_frames"],
                "obs_count": len(ids), "map_point_type": "depth_associated_inferred_from_admission",
                "created_time_s": None, "tracked_duration_s": None, "optimization_count": None,
                "is_outlier_at_graph_add": 0, "depth_at_msc_linearization_m": row["depth_estimate_m"],
                "depth_lidar_m": row["lidar_depth_m"], "lidar_depth_sigma_m": std,
                "estimate_minus_lidar_m": row["estimate_minus_lidar_m"], "depth_init_source": None,
                "lidar_init_confirmed": None, "triangulation_update_confirmed": None, "production_3sigma_gate": "admitted",
                "snapshot_geometry_m": geometry[2], "snapshot_geometry_sigma_m": geometry[3],
                "snapshot_geometry_observation_frame": ids[geometry[1]] if geometry[1] >= 0 else None,
                "snapshot_geometry_minus_lidar_m": geometry_delta,
                "snapshot_geometry_lidar_z": geometry_delta / np.hypot(std, geometry[3]),
                "snapshot_geometry_method": "formula_on_captured_pre_solve_parameters_not_logged_frontend_gate",
                "pre_image_white_rms": metrics(image)["rms"], "pre_image_white_p90": metrics(image)["p90"],
                "pre_image_white_max": metrics(image)["max"], "pre_depth_white": ld, "pre_depth_raw_m": ld * std,
                "pre_white_dimension": t["unprojected_dimension"], "joint_white_dimension": t["projected_dimension"],
                "visual_only_dimension": len(seq(t["white_visual_only"])),
                "inverse_depth_rank": 1, "inverse_depth_white_jacobian": t["inverse_depth_jacobian"],
                "inverse_depth_white_jacobian_norm": t["inverse_depth_jacobian_norm"],
                "visual_only_inverse_depth_jacobian_norm": t["visual_only_inverse_depth_jacobian_norm"],
                "qr_nullspace_error": t["nullspace_error"], "qr_agreement_error": t["original_projection_error"],
                "joint_white": t["white_joint"], "joint_white_rms": joint["rms"], "joint_white_p90": joint["p90"],
                "joint_white_max": joint["max"], "joint_white_norm": joint["norm"],
                "white_visual_only_at_same_state": t["white_visual_only"],
                "projected_image_only_cost_same_q": float(.5 * (image_projection @ image_projection)),
                "projected_depth_only_cost_same_q": float(.5 * (depth_projection @ depth_projection)),
                "projected_cross_cost_same_q": float(image_projection @ depth_projection),
                "raw_cost": row["projected_raw_cost"], "robust_cost": row["projected_robust_cost"],
                "huber_rho_prime": min(1., 1./np.sqrt(measurement_term)) if measurement_term else 1.,
                "latest_pose_gradient_xyz": encoded(g[:3]), "latest_pose_gradient_norm": float(np.linalg.norm(g)),
                "latest_pose_position_gradient_norm": float(np.linalg.norm(g[:3])),
                "latest_pose_hessian_trace": float(np.trace(np.array(h).reshape(6, 6))),
                "latest_pose_translation_hessian_trace": float(np.trace(np.array(h).reshape(6, 6)[:3, :3])),
                "latest_pose_jacobian_frob": latest_j.get("raw_jacobian_norm_a", 0),
                "projected_ambient_jacobian_frobenius": t["jacobian_frobenius"]}
        if abs(measurement_term/2 - float(row["projected_raw_cost"])) > 1e-6:
            raise ValueError(f"factor projection cost differs from online data: {op}/{factor}/{stage}")
        children = f["cost"]["children"][:-1]
        blocks = f["blocks"]
        t0 = s["parameters"][blocks[0]]["time"]
        ref_pixel = None
        for k, child in enumerate(children):
            day = s["parameters"][blocks[2*(k+1)]]["time"]
            ref, obs = child["points"]
            sigma = 1. / np.diag(np.asarray(child["sqrt_info"]).reshape(2, 2))
            pixels = lambda v: (fx * v[0] + pixel_skew * v[1] + cx, fy * v[1] + cy)
            ref_pixel = pixels(ref)
            raw_norm = image[2*k:2*k+2] * sigma
            R0, _ = camera_pose(s, blocks[0], blocks[-1])
            R1, _ = camera_pose(s, blocks[2*(k+1)], blocks[-1])
            w0, w1 = R0 @ ref, R1 @ obs
            parallax = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(w0,w1)), w0 @ w1)))
            details.append({**data, "record": "observation", "observation_index": k,
                            "observation_frame_id": ids[k], "observation_sensor_time_s": day,
                            "observation_state_id": s["parameters"][blocks[2*(k+1)]]["state"],
                            "reference_sensor_time_s": t0, "feature_key": f"{ids[k]}/{row['landmark_id']}",
                            "reference_feature_key": f"{row['reference_frame_id']}/{row['landmark_id']}",
                            "observation_interval_s": day - t0, "world_ray_parallax_deg_at_capture": parallax,
                            "reference_rectified_pixel": encoded(ref_pixel), "rectified_pixel": encoded(pixels(obs)),
                            "distorted_pixel": None, "normalized_camera_point": encoded(obs),
                            "velocity_normalized_per_s": encoded(child["velocities"][1]),
                            "flow_forward": None, "flow_reverse": None, "flow_fb_px": None,
                            "tracking_status": "admitted_observation_only", "observation_outlier_at_build": 0,
                            "reprojection_raw_normalized": encoded(raw_norm),
                            "reprojection_raw_rectified_px": encoded(np.array([[fx, pixel_skew], [0., fy]]) @ raw_norm),
                            "reprojection_white_xy": encoded(image[2*k:2*k+2]),
                            "reprojection_white_norm": float(np.linalg.norm(image[2*k:2*k+2])),
                            "reprojection_inverse_depth_jacobian": encoded(seq(t["inverse_depth_jacobian"])[2*k:2*k+2])})
        term = {**data, "record": "factor", "reference_rectified_pixel": encoded(ref_pixel) if ref_pixel else "",
                "reference_sensor_time_s": t0}
        details.append(term)
        if stage == "before":
            before_summary[op].append(term)
    write_csv(out / "msc_factor_detail.csv", details)
    ranks = before_summary[859]
    for name, key in (("white_max", lambda r:r["joint_white_max"]), ("white_norm", lambda r:r["joint_white_norm"]),
                      ("robust_cost", lambda r:float(r["robust_cost"])), ("latest_pose_gradient", lambda r:r["latest_pose_gradient_norm"]),
                      ("latest_pose_hessian", lambda r:r["latest_pose_hessian_trace"]), ("observations", lambda r:r["obs_count"]),
                      ("geometry_lidar_difference", lambda r:abs(r["snapshot_geometry_minus_lidar_m"])),
                      ("stored_depth_lidar_difference", lambda r:abs(float(r["estimate_minus_lidar_m"])))):
        for i, row in enumerate(sorted(ranks, key=lambda r:(-key(r), r["factor_id"])), 1):
            row[f"rank_{name}"] = i
    original = cases["859","MSC-A","after_second"]
    for r in ranks:
        case = cases["859", f"MSC-B-{r['factor_id']}", "after_second"]
        r["leave_one_out_delta_position_m"] = float(case["delta_position_m"])
        for axis in "xyz":
            r[f"leave_one_out_change_d{axis}_m"] = float(case[f"delta_p{axis}_m"]) - float(original[f"delta_p{axis}_m"])
    for i, row in enumerate(sorted(ranks, key=lambda r:(r["leave_one_out_delta_position_m"], r["factor_id"])), 1):
        row["rank_leave_one_out_position"] = i
    write_csv(out / "msc_outlier_ranking.csv", sorted(ranks, key=lambda r:r["rank_white_max"]))
    temporal = []
    for op, rows in before_summary.items():
        prev = {r["landmark_id"]: r for r in before_summary.get(op-1, [])}
        next_ = {r["landmark_id"]: r for r in before_summary.get(op+1, [])}
        for r in rows:
            lm = r["landmark_id"]
            temporal.append({**r, "seen_previous": int(lm in prev), "seen_next": int(lm in next_),
                             "previous_same_reference": int(lm in prev and prev[lm]["reference_frame_id"] == r["reference_frame_id"]),
                             "observed_span_s": max(float(snapshots[op]["parameters"][i]["time"]) for i in
                                 snapshots[op]["factors"][r["factor_id"]-1]["blocks"][0:-1:2]) -
                                 min(float(snapshots[op]["parameters"][i]["time"]) for i in
                                      snapshots[op]["factors"][r["factor_id"]-1]["blocks"][0:-1:2]),
                             "screen_pre99": int(r["joint_white_norm"] ** 2 > chi2.isf(.01, int(r["joint_white_dimension"]))),
                             "A_full_position_m": cases[str(op),"MSC-A","after_second"]["delta_position_m"],
                             "without_this_msc_position_m": cases[str(op),f"MSC-B-{r['factor_id']}","after_second"]["delta_position_m"]})
    write_csv(out / "msc_temporal_tracking.csv", temporal)
    correlations = f2m_output(old, out, cases, states, groups, factor_rows)
    qa = baseline_qa(old, out)
    qa["experiment_count"] = len(newer)
    qa["measured_files_bytes"] = sum(f.stat().st_size for f in out.glob("*.csv"))
    (out / "factor_suite_validation.json").write_text(json.dumps(qa, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qa, indent=2))


def prepare_interaction(root, container_root):
    out=root/"interaction"
    out.mkdir(exist_ok=True)
    ranks=list(csv.DictReader((root/"msc_outlier_ranking.csv").open(newline="",encoding="utf-8")))
    ranked=sorted(ranks,key=lambda r:float(r["leave_one_out_delta_position_m"]))
    top=[int(r["factor_id"]) for r in ranked[:5]]
    msc=[int(r["factor_id"]) for r in ranks]
    cohort=[int(r["factor_id"]) for r in ranks if r["reference_frame_id"]=="3869"]
    other=[i for i in cohort if i!=35]
    cases=[
        {"name":"A"},
        {"name":"top5-by-leave-one-out", "remove": top},
        {"name":"visual-only-top5-by-leave-one-out", "shadow":[{"id": i,"include_depth":False} for i in top]},
        {"name":"remove-new-reference-3869", "remove":cohort},
        {"name":"visual-only-new-reference-3869", "shadow":[{"id": i,"include_depth":False} for i in cohort]},
        {"name":"remove-only-new-3872-observations", "remove":other,
         "shadow":[{"id":35,"include_depth":True,"omit_observations":[1]}]},
        {"name":"remove-147-and-all-msc","remove":[147,*msc]},
        {"name":"remove-147-and-new-msc","remove":[147,*cohort]},
        {"name":"remove-146-and-new-msc","remove":[146,*cohort]},
        {"name":"remove-both-f2m-and-new-msc","remove":[146,147,*cohort]},
    ]
    (out/"plan.yaml").write_text(yaml.safe_dump({"snapshots":[{"file":str(PurePosixPath(container_root) / "optimization-859.yaml"),"cases":cases}]},
                                             sort_keys=False),encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "analyze", "interaction"))
    parser.add_argument("run_directory", type=Path, help="baf3f1c on directory with config.yaml and runtime-diagnostics")
    parser.add_argument("output", type=Path)
    parser.add_argument("--container-snapshots", default="/snapshots")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.run_directory, args.output, args.container_snapshots)
    elif args.mode == "interaction":
        prepare_interaction(args.output, args.container_snapshots)
    else:
        analyze(args.run_directory, args.output)


if __name__ == "__main__":
    main()
