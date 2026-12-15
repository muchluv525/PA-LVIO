"""Join 859 offline audit evidence and validate every frozen baseline duplicate."""
import argparse
import json
from pathlib import Path

import numpy as np

from geometry_common import numbers, rows, table

ID_FIELDS = (
    "frame_id", "optimization_id", "sensor_time", "factor_id", "landmark_id",
    "source_frame_id", "observation_frame_id", "state_id", "scan_id", "map_generation",
)
A_CASES = {"A", "F2M_A", "joint_A_again"}
COVERED = (
    "frame_pair_geometry.csv", "frame_pair_tracking.csv", "frame_pair_pose_comparison.csv",
    "frame_pair_residual_pattern.csv", "lidar_depth_association_history.csv", "landmark_depth_history.csv",
    "msc_depth_sensitivity.csv", "f2m147_independent_map.csv", "f2m147_covariance_sensitivity.csv",
    "joint_ablation_summary.csv", "joint_ablation_states.csv",
)
STATES = "px py pz qx qy qz qw vx vy vz bgx bgy bgz bax bay baz".split()
ARCHIVED = ("px_m py_m pz_m qx qy qz qw vx_m_s vy_m_s vz_m_s bgx_rad_s bgy_rad_s bgz_rad_s "
            "bax_m_s2 bay_m_s2 baz_m_s2").split()


def with_ids(row):
    complete = {field: row.get(field) for field in ID_FIELDS}
    complete["sensor_time"] = row.get("sensor_time", row.get("sensor_time_s"))
    complete["state_id"] = row.get("state_id", row.get("latest_state_id"))
    return {**complete, **row}


def baseline(old, summaries, states, sha):
    online = {(r["stage"], r["state_id"]): r for r in rows(old/"states.csv") if r["optimization_id"] == "859"}
    metrics = {r["stage"]: r for r in rows(old/"ablation_summary.csv")
               if r["optimization_id"] == "859" and r["case"] == "A"}
    cycle = {r["stage"]: r for r in rows(old/"optimization.csv") if r["optimization_id"] == "859"}
    archived_costs = {}
    for row in rows(old/"factor_detail.csv"):
        if row["optimization_id"] == "859" and row["active"] == "1":
            archived_costs[row["stage"]] = archived_costs.get(row["stage"], 0.) + float(row["robust_cost"])
    qa = {"snapshot_sha256": sha, "cases": {}}
    for case in sorted(A_CASES):
        differences = []
        for row in states:
            if row["case"] != case:
                continue
            expected = online[row["stage"], row["state_id"]]
            a = np.array([float(expected[k]) for k in ARCHIVED])
            b = np.array([float(row[k]) for k in STATES])
            differences.append([np.linalg.norm(a[i:j]-b[i:j]) for i, j in ((0,3),(3,7),(7,10),(10,13),(13,16))])
        graph_cost, solver_cost = [], []
        for row in summaries:
            if row["case"] != case:
                continue
            stage = row["stage"]
            a, m = metrics[stage], cycle[stage]
            assert (m["residual_blocks"], m["residual_dimensions"], m["successful_steps"], m["unsuccessful_steps"]) == tuple(
                row[key] for key in ("active_factors","active_dimensions","successful_steps","failed_steps")), (case,stage)
            assert (a["termination"],a["cull_removed"]) == (row["termination"],row["cull_removed"]), (case,stage)
            graph_cost.append(abs(float(row["robust_graph_cost"]) - archived_costs[stage]))
            if row["termination"] != "not_run":
                solver_cost.extend(abs(float(row[k])-float(a[k])) for k in ("initial_cost","final_cost"))
        max_diff = np.max(differences, axis=0)
        assert len(graph_cost) == 4 and len(differences) == len(online)
        assert np.all(max_diff < [1e-6,1e-7,1e-6,1e-6,1e-6]) and max(graph_cost+solver_cost) < 1e-6
        qa["cases"][case] = dict(window_state_rows=len(differences), max_position_m=max_diff[0], max_quaternion_l2=max_diff[1],
                                max_velocity_m_s=max_diff[2], max_bg_rad_s=max_diff[3], max_ba_m_s2=max_diff[4],
                                max_graph_cost_abs=max(graph_cost), max_solver_cost_abs=max(solver_cost))
    return qa


def analysis(out, old):
    cuda = list(rows(out/"cuda/frame_pair_cuda.csv"))
    tracking = [r for r in rows(out/"frame_pair_tracking.csv") if r["origin"] != "targeted_cuda_recheck"]+cuda
    table(out/"frame_pair_tracking.csv", map(with_ids, tracking))
    summaries, states, groups, factor_trace, linear, timings = (
        [with_ids(r) for directory in ("ablation","replacement") for r in rows(out/directory/filename)]
        for filename in ("msc_ablation_summary.csv","msc_ablation_states.csv","msc_ablation_residuals.csv",
                         "factor_ablation_residuals.csv","msc_linearization.csv","factor_suite_timing.csv")
    )
    factor_trace_idx = {(r["case"],r["stage"],r["factor_id"]): r for r in factor_trace}
    groups_idx = {(r["case"],r["stage"],r["subtype"]): r for r in groups}
    factor_variant = dict(x2="B",x5="C",x10="D",visual="E",remove="F")
    history = {r["factor_id"]: r for r in rows(out/"landmark_depth_history.csv") if r["source_frame_id"] == "3869"}
    detail = []
    for result in summaries:
        label = result["case"]
        if label == "A":
            targets, experiment = list(history)+["cohort"], "A"
        elif label.startswith("depth_"):
            _, target, variant = label.split("_")
            targets, experiment = [target], factor_variant[variant]
        else:
            continue
        for target in targets:
            stage = result["stage"]
            source = history.get(target, {})
            f = factor_trace_idx.get((label,stage,target), {})
            joint = [
                factor_trace_idx[label,stage,i] for i in history if (label,stage,i) in factor_trace_idx
            ] if target == "cohort" else ([f] if f else [])
            image = [float(v["pre_image_white_norm"]) for v in joint if v["pre_image_white_norm"]]
            depth = [float(v["pre_depth_white"]) for v in joint if v["pre_depth_white"]]
            pure_cost = sum(float(groups_idx[label,stage,k]["robust_cost"]) for k in ("visual_two_view","visual_multi_view")
                            if (label,stage,k) in groups_idx)
            detail.append(with_ids({**result, "experiment":experiment, "target":target, "factor_id":source.get("factor_id"),
                "landmark_id":source.get("landmark_id"), "source_frame_id":3869,
                "observation_frame_id":source.get("observation_frame_id",3872),
                "tested_original_factors_retained":len(joint), "projected_robust_cost_sum":sum(float(v["robust_cost"]) for v in joint),
                "projected_white_residual":f.get("white_residual"),
                "pre_image_white_l2_over_tested_factors":np.linalg.norm(image) if image else None,
                "pre_depth_white_l2_over_tested_factors":np.linalg.norm(depth) if depth else None,
                "pre_depth_white_signed_factor":f.get("pre_depth_white"),
                "native_pure_visual_robust_cost":pure_cost}))
    assert len(detail) == 17*6*4
    table(out/"msc_depth_sensitivity.csv",detail)
    for filename, data in (("joint_ablation_summary.csv",summaries),("joint_ablation_states.csv",states),
                           ("joint_ablation_residuals.csv",groups),("joint_ablation_factor_residuals.csv",factor_trace),
                           ("joint_ablation_linearization.csv",linear),("joint_ablation_timing.csv",timings)):
        table(out/filename,data)
    for name in COVERED:
        data = list(rows(out/name))
        assert data
        if not set(ID_FIELDS).issubset(data[0]):
            table(out/name,map(with_ids,data))
    assert len(history) == 16 and len(list(rows(out/"frame_pair_geometry.csv"))) == 21
    views = {(r["factor_id"],r["observation_frame_id"]) for r in tracking if r["origin"]=="targeted_cuda_recheck"}
    assert len(views) == 17
    qa = baseline(old,summaries,states,(out/"snapshot-sha256.txt").read_text().strip())
    (out/"frozen_baseline_qa.json").write_text(json.dumps(qa,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(qa,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("historical_runtime_diagnostics",type=Path)
    args = parser.parse_args()
    analysis(args.output,args.historical_runtime_diagnostics)


if __name__ == "__main__":
    main()
