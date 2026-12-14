"""
reach_exec.py  -  plans and executes one reach for mimic_pick.py (--planner / --ik options)

plan_reach()    height map from the live point cloud -> straight line (always, for comparison) and the chosen
                planner (RRT* or A*) -> collision-free flange path look pose -> above the stem -> pre-grasp pose
joint_path()    our own IK (xarm_kin.py) for every waypoint, joint-space segments checked through our FK,
                and each solution compared with the xArm controller's own FK and IK (logged, and a safety stop)
run_path()      sends the path: set_servo_angle (own IK) or set_position (controller IK)
"""
import json
import math
import os
import time

import numpy as np

import xarm_kin as kin
import plan_rrt as pr


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def plan_reach(P_now, plan, cloud, X, table_z, args, n, folder, look_pose=None):
    """Returns (prob, chosen result, info dict). prob["results"]["line"] is always there.
    P_now = where the reach starts (the look pose, or the --start-pose side pose);
    look_pose = where the cloud was taken from."""
    start = list(P_now)
    hover = list(plan["hover"])
    hover[5] = start[5] + wrap(hover[5] - start[5])        # continuous wrist angle from the look pose
    scene = pr.make_scene_from_cloud(cloud, start, hover, table_z, X, unknown=args.unknown, look_pose=look_pose)
    for b in (args.virtual_box or []):
        scene.add_box(b[0], b[1], 50.0, 50.0, table_z + b[2])
    sph = pr.body_spheres(X, tip_mm=args.tip_mm)
    planners = ["line"] if args.planner == "line" else ["line", args.planner]
    t0 = time.perf_counter()
    prob = pr.solve_reach(scene, sph, start, hover, approach_mm=args.approach_mm, margin=args.margin,
                          planners=planners, rrt_time=args.rrt_time, seed=n,
                          target_xy=plan["grasp"][:2], target_z=float(plan["paper"]) - args.margin - 5.0,
                          max_yaw_change=args.max_yaw_change)
    total_ms = (time.perf_counter() - t0) * 1000
    chosen = prob["results"][args.planner]
    line = prob["results"]["line"]
    info = {"planner": args.planner, "plan_ms": round(1000 * chosen.get("time_s", 0.0), 1),
            "plan_total_ms": round(total_ms, 1), "plan_ok": bool(chosen["ok"]),
            "path_len_mm": round(chosen.get("length_mm", float("nan")), 1),
            "path_min_clear_mm": round(chosen.get("min_clear_mm", float("nan")), 1),
            "path_waypoints": chosen.get("waypoints", 0),
            "line_free": bool(line["ok"]), "line_min_clear_mm": round(line.get("min_clear_mm", float("nan")), 1),
            "line_hit_part": line.get("hit_part", ""), "goal_lifted_mm": prob["goal_lifted_mm"],
            "unknown_cells": scene.unknown_cells, "depth_hole_cells": scene.hole_cells}
    if not chosen["ok"]:
        info["plan_why"] = chosen.get("why") or ("pre-grasp pose blocked: " + prob.get("goal_block", "?")
                                                if not prob["goal_free"] else "descent blocked")
    if args.save_scenes:
        pr.save_problem_npz(os.path.join(folder, f"{n:02d}_scene.npz"), cloud, start, hover, plan["grasp"], X,
                            table_z, {"tip_mm": args.tip_mm, "approach_mm": args.approach_mm, "margin": args.margin,
                                      "virtual_box": args.virtual_box or [],
                                      "look_pose": list(map(float, look_pose if look_pose is not None else start))})
    # for the live 3D view (track3d.py) and the report
    chk = prob["checker"]
    cam_i = [i for i, nm in enumerate(chk.names) if nm == "camera"]
    out = {"n": n, "time": time.strftime("%H:%M:%S"), "planner": args.planner, "ok": bool(chosen["ok"]),
           "virtual_box": args.virtual_box or [], "table_z": table_z}
    for name, r in prob["results"].items():
        if r.get("path") is None:
            continue
        _, _, pts = chk.path_clearance(r["path"], step=10.0)
        cam = pts[:, :3] + np.einsum("mij,j->mi", pr.flange_R(pts[:, 3]), chk.c[cam_i].mean(axis=0))
        out[name] = {"flange": np.round(np.array(r["path"])[:, :3], 1).tolist(), "camera": np.round(cam, 1).tolist(),
                     "ok": bool(r["ok"])}
    with open(os.path.join(folder, "planned_path.json"), "w") as f:
        json.dump(out, f)
    return prob, chosen, info, scene


def side_move_check(P_look, P_side, plan, cloud, X, table_z, args):
    """--start-pose: the straight move look pose -> side pose must be collision-free in the same map
    (unknown cells beyond the view count as table + 40 mm). Returns '' or the reason."""
    if P_side[2] < table_z + 120:
        return f"side pose Z {P_side[2]:.0f} is too low (keep it at least 120 mm above the table)"
    r = float(np.hypot(P_side[0], P_side[1]))
    if r < 185 or r > 600:
        return f"side pose is {r:.0f} mm from the base axis (allowed 185..600)"
    scene = pr.make_scene_from_cloud(cloud, P_look, P_side, table_z, X, unknown=args.unknown, look_pose=P_look)
    for b in (args.virtual_box or []):
        scene.add_box(b[0], b[1], 50.0, 50.0, table_z + b[2])
    chk = pr.Checker(scene, pr.body_spheres(X, tip_mm=args.tip_mm), args.margin)
    a, b = pr.pose_to_cfg(P_look), pr.pose_to_cfg(P_side)
    if not bool(chk.free(b)[0]):
        return f"side pose itself is not free ({chk.worst_part(b)})"
    if not chk.edge_free(a, b):
        return "the straight move look pose -> side pose would hit something"
    return ""


def ik_for(arm, pose):
    """Own IK for a pose, seeded with the current joints (dry runs with --start-pose)."""
    _, q_now = arm.a.get_servo_angle(is_radian=False)
    q, _ = kin.ik(kin.pose_to_T(list(pose)), np.array(q_now[:6], float))
    return q


def joint_path(arm, path, prob, args, q_start=None):
    """Own IK for the planned path + comparison with the controller. Returns (qs, info) or (None, info).
    q_start: joints at the path start if the arm is not there yet (dry run from a side pose)."""
    a = arm.a
    code, q_now = a.get_servo_angle(is_radian=False)
    q_now = np.array(q_now[:6], float)
    info = {}
    # 1) our FK against the controller at the current joints (checks the kinematic model every visit)
    p_ctrl = np.array(arm.pose()[:3])
    info["fk_now_vs_ctrl_mm"] = round(float(np.linalg.norm(kin.fk(q_now)[:3, 3] - p_ctrl)), 2)
    qs, ji = pr.to_joint_path(path, q_now if q_start is None else np.asarray(q_start, float),
                              max_dev_mm=args.max_dev_mm, chk=prob["checker"])
    info.update({"ik_ms": round(sum(ji["ik_ms"]), 1), "joint_dev_mm": round(ji["max_dev_mm"], 2),
                 "joint_splits": ji["splits"],
                 "joint_min_clear_mm": round(ji["min_clear_mm"], 1) if math.isfinite(ji["min_clear_mm"]) else ""})
    if qs is None:
        info["ik_fail"] = ji["fail"]
        return None, info
    if ji["min_clear_mm"] < args.margin * 0.5:
        info["ik_fail"] = f"joint-space motion comes within {ji['min_clear_mm']:.1f} mm of an obstacle"
        return None, info
    # 2) every solution through the controller's FK and IK
    fk_d, ik_d = [], []
    for q, c in zip(qs[1:], path[1:] if len(path) == len(qs) else [None] * (len(qs) - 1)):
        T = kin.fk(q)
        code, p = a.get_forward_kinematics(list(map(float, q)) + [0.0] * (7 - 6), input_is_radian=False,
                                           return_is_radian=False)
        if code == 0:
            fk_d.append(float(np.linalg.norm(np.array(p[:3]) - T[:3, 3])))
        pose = kin.T_to_pose(T)
        code, qc = a.get_inverse_kinematics(pose, input_is_radian=False, return_is_radian=False)
        if code == 0:
            d = np.array(qc[:6]) - q
            d = (d + 180) % 360 - 180
            ik_d.append(float(np.abs(d).max()))
    info["fk_vs_ctrl_mm"] = round(max(fk_d), 2) if fk_d else ""
    info["ik_vs_ctrl_deg"] = round(max(ik_d), 2) if ik_d else ""
    if fk_d and max(fk_d) > args.max_fk_diff:
        info["ik_fail"] = (f"controller puts our joint solution {max(fk_d):.1f} mm from our FK "
                           f"(limit --max-fk-diff {args.max_fk_diff}) - not moving")
        return None, info
    # 3) cable / joint sanity: no big jumps, wrist turn limit
    steps = [float(np.abs(b - c).max()) for b, c in zip(qs[1:], qs[:-1])]
    info["max_joint_step_deg"] = round(max(steps), 1) if steps else 0.0
    if steps and max(steps) > 60:
        info["ik_fail"] = f"joint jump of {max(steps):.0f} deg between waypoints"
        return None, info
    if abs(qs[-1][5] - qs[0][5]) > args.max_yaw_change + 5:
        info["ik_fail"] = f"J6 would turn {abs(qs[-1][5] - qs[0][5]):.0f} deg (camera cable)"
        return None, info
    return qs, info


def _seg_speed(q0, q1, p0, p1, lin_speed, lo=3.0, hi=60.0):
    """Joint speed (deg/s, fastest joint) so the flange moves at about lin_speed mm/s."""
    L = float(np.linalg.norm(np.asarray(p1[:3]) - np.asarray(p0[:3])))
    dq = float(np.abs(np.asarray(q1) - np.asarray(q0)).max())
    if L < 1e-3 or dq < 1e-6:
        return lo
    return float(np.clip(dq * lin_speed / L, lo, hi))


def run_joints(arm, qs, speeds, args):
    """Send joint waypoints. Queued without waiting, then wait for the last one (no stop in between
    when --blend-r > 0; the controller blends the corners)."""
    a = arm.a
    for attempt in range(2):
        ok = True
        for i, (q, v) in enumerate(zip(qs, speeds)):
            last = i == len(qs) - 1
            kw = dict(angle=[float(x) for x in q], speed=v, mvacc=args.joint_acc, wait=last, is_radian=False)
            if args.blend_r > 0 and not last:
                kw["radius"] = args.blend_r
            try:
                code = a.set_servo_angle(**kw)
            except TypeError:
                kw.pop("radius", None)
                code = a.set_servo_angle(**kw)
            if code != 0:
                ok = False
                break
        if ok:
            time.sleep(0.4)
            return True
        if code == 9 and attempt == 0:
            arm.ready()
            continue
        print(f"  joint move refused / failed: code {code}, robot error {a.error_code}")
        return False
    return False


def execute(arm, path, qs, args, own_ik):
    """Look pose -> ... -> approach (travel speed) -> pre-grasp (down speed). Returns (ok, times)."""
    t0 = time.time()
    poses = [pr.cfg_to_pose(c) for c in path]
    if not own_ik:
        for i, p in enumerate(poses[1:], 1):
            spd = args.down_speed if i == len(poses) - 1 else args.speed
            if not arm.move(p, spd):
                return False, time.time() - t0
        return True, time.time() - t0
    # own IK: joint waypoints; travel part then the slow descent
    fk_p = [kin.T_to_pose(kin.fk(q)) for q in qs]
    speeds = [_seg_speed(qs[i - 1], qs[i], fk_p[i - 1], fk_p[i], args.speed) for i in range(1, len(qs))]
    # waypoints at/below the approach height belong to the descent
    z_appr = poses[-2][2] if len(poses) >= 2 else poses[-1][2]
    i_desc = next((i for i in range(1, len(qs)) if fk_p[i][2] < z_appr - 1.0), len(qs) - 1)
    travel, descent = qs[1:i_desc], qs[i_desc:]
    sp_t, sp_d = speeds[:i_desc - 1], [
        _seg_speed(qs[i - 1], qs[i], fk_p[i - 1], fk_p[i], args.down_speed) for i in range(i_desc, len(qs))]
    if travel and not run_joints(arm, travel, sp_t, args):
        return False, time.time() - t0
    if descent and not run_joints(arm, descent, sp_d, args):
        return False, time.time() - t0
    return True, time.time() - t0


def retreat(arm, qs, path, args, own_ik, P_look):
    """Back the same way (a reversed collision-free path is collision-free)."""
    if own_ik and qs is not None:
        rq = qs[::-1]
        fk_p = [kin.T_to_pose(kin.fk(q)) for q in rq]
        sp = [_seg_speed(rq[i - 1], rq[i], fk_p[i - 1], fk_p[i], args.down_speed if i == 1 else args.speed)
              for i in range(1, len(rq))]
        return run_joints(arm, rq[1:], sp, args)
    poses = [pr.cfg_to_pose(c) for c in path][::-1]
    ok = True
    for i, p in enumerate(poses[1:], 1):          # back to the path start (look pose or side pose)
        ok = ok and arm.move(p, args.down_speed if i == 1 else args.speed)
    return ok and arm.move(P_look, args.speed)
