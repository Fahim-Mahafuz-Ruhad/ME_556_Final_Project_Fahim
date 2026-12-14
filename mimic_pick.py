#!/usr/bin/env python3
"""
mimic_pick.py  -  live seedling detection + "pretend pick" with the xArm 6 (no gripper yet)

    python3 mimic_pick.py --dry          # first time: shows what it WOULD do, the arm does not move
    python3 mimic_pick.py                # real run
    python3 mimic_pick.py --tip-mm 130   # if you fix a pointer (pen / dowel) on the tool axis, 130 mm long
                                         # from the flange face: its tip then goes to 10 mm above the stem

Final-project options (ME 556): planned, collision-free path + our own inverse kinematics
    python3 mimic_pick.py --planner rrt --ik own --dry      # plan + IK + controller cross-check, no motion
    python3 mimic_pick.py --planner rrt --ik own            # RRT* path, joint commands from OUR IK (set_servo_angle)
    python3 mimic_pick.py --planner astar                   # A* path, controller IK (set_position)
    python3 mimic_pick.py --planner rrt --virtual-box 380 -40 120   # pretend a 120 mm box stands at X 380 Y -40
    --planner line (default) = old straight line. The straight line is always checked too and logged
    (line_free, line_min_clear_mm), so every visit is also a planner comparison. Per visit it saves
    NN_scene.npz (point cloud + poses: `python3 plan_rrt.py --replay mimic_runs/<run>` re-plans and plots)
    and planned_path.json (drawn by track3d.py).

Start with the arm at the look pose (camera ~316 mm above the table, seedlings lying sideways in the image).
Keys in the window:
    n  = go to the next seedling: approach, slowly come down over the stem, hold ("grab"),
         lift, return to the look pose, then detect again
    a  = AUTOMATIC run: visits every seedling back to back without key presses, then prints and saves
         the throughput (auto_run_NN.txt). Press a or space to stop it (the arm finishes the current visit).
    c  = start / stop recording the live view (mp4)     s = save the current view as a picture
    r  = forget which seedlings were visited      h = back to the look pose      q = quit

Everything is saved in mimic_runs/<date_time>/ :
    01_target.jpg  the frame it locked on, chosen seedling in YELLOW (orange bar = gripper closing direction),
                   other seedlings found in cyan, already-visited ones grey with their number
    01_after.jpg   the view after returning, with the visited point marked
    log.csv / log.json   one row per visit: pixel, camera XYZ, robot XYZ, commanded and reached pose, times
    summary.jpg    last live view with all visited points, written when you quit

Tracking (default): every live frame feeds a Kalman filter per seedling (grasp point in robot coordinates)
and a Bayes filter (is it really a seedling?) - see seedling_kf.py. The live view shows each track as a ring:
WHITE = confirmed (p >= 0.95), grey = not yet; the ring size is the filter's 2-sigma uncertainty. `n` / auto
go to confirmed tracks whose uncertainty is below --kf-max-sigma. Moved seedlings get a new track, the old one
fades out. Per-frame raw vs filtered positions go to kf_tracks.csv. --no-kf = old way (fresh 5-frame median).

How low it goes: with no gripper the camera (41 mm below the flange, 73 mm to the side) is the lowest
part. The script reads the depth under the camera's footprint and keeps the camera >= --clear-mm above
the highest thing there. A 2-finger gripper is symmetric, so of the two wrist angles it uses the one that
turns the wrist least (max 100 deg, to protect the camera cable). Needs handeye.json from `handeye.py calib`.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import cv2

import handeye as he
from seedling_kf import SeedlingTracker
import reach_exec as rx

KP_JUNCTION, KP_GRASP, KP_ROOT = 0, 1, 2


# ----------------------------------------------------------------------------------------------
# detection (same preprocessing as the seedling script: stretch the whole frame to 640x640)
# ----------------------------------------------------------------------------------------------

def detect(model, img, conf, stretch=640):
    H, W = img.shape[:2]
    small = cv2.resize(img, (stretch, stretch), interpolation=cv2.INTER_AREA)
    r = model.predict(small, imgsz=stretch, conf=conf, verbose=False)[0]
    out = []
    if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
        return out
    kxy = r.keypoints.xy.cpu().numpy()
    kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kxy.shape[:2])
    bc = r.boxes.conf.cpu().numpy()
    bx = r.boxes.xyxy.cpu().numpy()
    sx, sy = W / stretch, H / stretch
    for i in range(len(bc)):
        k = kxy[i] * [sx, sy]
        out.append({"conf": float(bc[i]), "kp": k, "kp_conf": kc[i],
                    "box": bx[i] * [sx, sy, sx, sy]})
    return out


def window_pts(pc, u, v, half):
    H, W = pc.shape[:2]
    u0, u1 = max(0, int(u) - half), min(W, int(u) + half + 1)
    v0, v1 = max(0, int(v) - half), min(H, int(v) + half + 1)
    p = pc[v0:v1, u0:u1, :3].reshape(-1, 3)
    return p[np.isfinite(p).all(axis=1)]


def grasp_3d(det, pc):
    """Grasp keypoint -> 3D point on the TOP of the stem (camera frame, mm), plus the stem direction."""
    u, v = det["kp"][KP_GRASP]
    p = window_pts(pc, u, v, 5)
    if len(p) < 8:
        return None
    z = np.percentile(p[:, 2], 20)               # closest 20 % = top of the stem, not the table
    near = p[p[:, 2] <= z + 1.5]
    g = np.array([np.median(near[:, 0]), np.median(near[:, 1]), z])
    d = det["kp"][KP_ROOT] - det["kp"][KP_JUNCTION]   # stem direction in the image (needles -> roots)
    if np.linalg.norm(d) < 5:
        return None
    d = d / np.linalg.norm(d)
    return g, np.array([d[0], d[1], 0.0])


def lock_targets(cam, model, args, n_frames=5):
    """Detect over several frames and keep seedlings seen in at least 3 of them."""
    hits = []
    pc_last = None
    img_last = None
    for _ in range(n_frames):
        img, pc = cam.grab_rgbd()
        if img is None:
            continue
        img_last, pc_last = img, pc
        for d in detect(model, img, args.conf):
            if d["kp_conf"][KP_GRASP] < 0.5:
                continue
            r = grasp_3d(d, pc)
            if r is None:
                continue
            hits.append({"g": r[0], "dir": r[1], "conf": d["conf"], "px": d["kp"][KP_GRASP].copy(), "det": d})
    clusters = []
    for h in sorted(hits, key=lambda h: -h["conf"]):
        for c in clusters:
            if np.linalg.norm(c["members"][0]["g"] - h["g"]) < 12:
                c["members"].append(h)
                break
        else:
            clusters.append({"members": [h]})
    targets = []
    for c in clusters:
        m = c["members"]
        if len(m) < 3:
            continue
        g = np.median([x["g"] for x in m], axis=0)
        ang = np.array([2 * math.atan2(x["dir"][1], x["dir"][0]) for x in m])   # doubled angle: mod 180
        a = 0.5 * math.atan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))
        targets.append({"g_cam": g, "dir_cam": np.array([math.cos(a), math.sin(a), 0.0]),
                        "conf": float(np.mean([x["conf"] for x in m])), "seen": len(m),
                        "px": np.median([x["px"] for x in m], axis=0), "det": m[0]["det"]})
    targets.sort(key=lambda t: t["px"][1])        # top to bottom in the image
    return targets, img_last, pc_last


def kf_step(kf, kf_csv, t, dets, pc, T_base_cam, K, shape, margin=40):
    """Feed one frame of detections to the Kalman + Bayes filters (robot base frame)."""
    R, tr0 = T_base_cam[:3, :3], T_base_cam[:3, 3]
    Rm = kf.meas_cov(R)
    meas = []
    for d in dets:
        if d["kp_conf"][KP_GRASP] < 0.5:
            continue
        r = grasp_3d(d, pc)
        if r is None:
            continue
        g, dir_cam = r
        stem = R @ dir_cam
        meas.append({"z": R @ g + tr0, "R": Rm, "stem_xy": stem[:2], "conf": d["conf"],
                     "px": d["kp"][KP_GRASP].copy()})
    H, W = shape[:2]

    def in_view(x):
        uv = project(K, T_base_cam, x)
        return uv is not None and margin < uv[0] < W - margin and margin < uv[1] < H - margin

    for tr, z in kf.step(t, meas, in_view):
        if kf_csv is not None:
            kf_csv.writerow([round(t, 3), tr.id, int(z is not None)]
                            + ([round(float(v), 2) for v in z] if z is not None else ["", "", ""])
                            + [round(float(v), 2) for v in tr.x]
                            + [round(tr.sigma, 3), round(tr.p_exist, 4), tr.hits, tr.misses,
                               "" if tr.last_nis is None else round(tr.last_nis, 2)])


def kf_ready(kf, records, T_base_cam, K, args):
    """Confirmed, unvisited, certain-enough tracks, as targets for plan_pick (camera frame), top to bottom."""
    Tcb = he.inv_T(T_base_cam)
    ready, waiting = [], 0
    for tr in kf.tracks:
        if tr.visited or any(np.hypot(*(tr.x[:2] - r["grasp_base"][:2])) <= 15 for r in records if not r.get("retry")):
            continue
        uv = project(K, T_base_cam, tr.x)
        if uv is None:
            continue
        if tr.p_exist < kf.p_confirm or tr.sigma > args.kf_max_sigma:
            waiting += 1
            continue
        ready.append({"g_cam": Tcb[:3, :3] @ tr.x + Tcb[:3, 3], "dir_cam": Tcb[:3, :3] @ tr.stem_dir(),
                      "conf": float(tr.conf), "seen": tr.hits, "px": uv, "det": None, "track": tr})
    ready.sort(key=lambda r: r["px"][1])
    return ready, waiting


# ----------------------------------------------------------------------------------------------
# planning the pretend pick
# ----------------------------------------------------------------------------------------------

def cloud_to_base(pc, T_base_cam, step=6):
    p = pc[::step, ::step, :3].reshape(-1, 3)
    p = p[np.isfinite(p).all(axis=1)]
    return (T_base_cam[:3, :3] @ p.T).T + T_base_cam[:3, 3]


def top_within(cloud, xy, radius, min_pts=40):
    d = np.hypot(cloud[:, 0] - xy[0], cloud[:, 1] - xy[1])
    sel = cloud[d < radius, 2]
    if len(sel) < min_pts:
        return None
    return float(np.percentile(sel, 98))         # ignore a few flying pixels


def floor_within(cloud, xy, radius):
    d = np.hypot(cloud[:, 0] - xy[0], cloud[:, 1] - xy[1])
    sel = cloud[d < radius, 2]
    if len(sel) < 20:
        return None
    return float(np.percentile(sel, 20))


def plan_pick(t, T_base_cam, X, cloud, P_look, args):
    """Returns dict with approach / hover poses and the reasons for the hover height."""
    R, tr = T_base_cam[:3, :3], T_base_cam[:3, 3]
    g = R @ t["g_cam"] + tr
    stem = R @ t["dir_cam"]
    stem[2] = 0
    stem /= np.linalg.norm(stem) + 1e-9
    closing = np.array([-stem[1], stem[0], 0.0])
    phi = math.degrees(math.atan2(closing[1], closing[0]))     # tool X along the closing direction

    paper = floor_within(cloud, g[:2], 40.0)
    if paper is None:
        paper = float(np.percentile(cloud[:, 2], 30))
    cam_lens = X[:3, 3]                                        # left lens, flange frame
    cam_centre = (X @ np.array([25.0, 0, 0, 1.0]))[:3]         # ZED X Mini: 50 mm baseline
    cam_drop = float(cam_lens[2]) + 3.0                        # lowest camera point below the flange

    best = None
    for yaw in (phi, phi + 180.0):
        yaw = he.wrap180(yaw)
        if abs(he.wrap180(yaw - P_look[5])) > args.max_yaw_change:
            continue                                           # don't twist the camera cable
        Rf = he.rpy_to_R(180.0, 0.0, yaw)
        cxy = g[:2] + (Rf @ cam_centre)[:2]                    # camera footprint centre at the hover pose
        top_cam = top_within(cloud, cxy, 55.0)
        unknown = top_cam is None
        if unknown:
            top_cam = paper + 40.0                             # outside the view: assume something tall
        # flange height needed so that ...
        need = {}
        if args.tip_mm > 0:
            need["pointer tip %.0f mm above the stem" % args.tip_gap] = g[2] + args.tip_gap + args.tip_mm
        else:
            need["mount plate %.0f mm above the stem" % args.plate_gap] = g[2] + 10.0 + args.plate_gap
        need["camera %.0f mm above what is under it%s" % (args.clear_mm, " (not in view)" if unknown else "")] = \
            top_cam + cam_drop + args.clear_mm
        z = max(need.values())
        why = max(need, key=need.get)
        dyaw = abs(he.wrap180(yaw - P_look[5]))
        cand = {"yaw": yaw, "z": z, "why": why, "top_cam": top_cam, "unknown": unknown, "dyaw": dyaw}
        if best is None or z < best["z"] - 0.5 or (abs(z - best["z"]) <= 0.5 and dyaw < best["dyaw"]):
            best = cand
    hover = [float(g[0]), float(g[1]), best["z"], 180.0, 0.0, best["yaw"]]
    approach = list(hover)
    approach[2] = best["z"] + args.approach_mm
    tool_above = best["z"] - (g[2] + args.tip_mm if args.tip_mm > 0 else g[2])
    return {"grasp": g, "paper": paper, "stem_h": g[2] - paper, "hover": hover, "approach": approach,
            "why": best["why"], "unknown": best["unknown"], "tool_above_stem": tool_above,
            "cam_above": best["z"] - cam_drop - best["top_cam"]}


def safety_check(P_look, plan, X, args):
    """Sideways distance from the look pose, and an absolute floor for the camera."""
    h = plan["hover"]
    dxy = math.hypot(h[0] - P_look[0], h[1] - P_look[1])
    if dxy > args.max_travel:
        return f"refused: {dxy:.0f} mm sideways from the look pose (limit {args.max_travel:.0f})"
    floor = plan["paper"] + float(X[2, 3]) + 3.0 + 10.0      # camera never closer than 10 mm to the paper
    if h[2] < floor:
        return f"refused: flange Z {h[2]:.0f} below the safety floor {floor:.0f}"
    return None


# ----------------------------------------------------------------------------------------------
# camera with depth
# ----------------------------------------------------------------------------------------------

class CamRGBD:
    def __init__(self, depth_mode="NEURAL"):
        import pyzed.sl as sl
        self.sl = sl
        self.cam = sl.Camera()
        init = sl.InitParameters()
        init.camera_resolution = sl.RESOLUTION.HD1200
        init.camera_fps = 30
        init.depth_mode = getattr(sl.DEPTH_MODE, depth_mode)
        init.coordinate_units = sl.UNIT.MILLIMETER
        init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
        init.depth_minimum_distance = 150
        err = self.cam.open(init)
        if err != sl.ERROR_CODE.SUCCESS:
            print(f"Could not open ZED: {err}. Close ZED Explorer / the seedling script first.")
            sys.exit(1)
        lc = self.cam.get_camera_information().camera_configuration.calibration_parameters.left_cam
        self.K = np.array([[lc.fx, 0, lc.cx], [0, lc.fy, lc.cy], [0, 0, 1]], float)
        self.img = sl.Mat()
        self.pc = sl.Mat()
        self.rt = sl.RuntimeParameters()

    def grab_rgbd(self):
        if self.cam.grab(self.rt) != self.sl.ERROR_CODE.SUCCESS:
            return None, None
        self.cam.retrieve_image(self.img, self.sl.VIEW.LEFT)
        self.cam.retrieve_measure(self.pc, self.sl.MEASURE.XYZ)
        return self.img.get_data()[:, :, :3].copy(), self.pc.get_data()[:, :, :3].copy()

    def close(self):
        self.cam.close()


# ----------------------------------------------------------------------------------------------
# drawing, saving, logging
# ----------------------------------------------------------------------------------------------

FONT = cv2.FONT_HERSHEY_SIMPLEX


def project(K, T_base_cam, p_base):
    c = he.inv_T(T_base_cam) @ np.r_[np.asarray(p_base, float), 1.0]
    if c[2] <= 1:
        return None
    q = K @ c[:3]
    return q[:2] / q[2]


def text(vis, s, xy, col, size=1.0, thick=2):
    x, y = int(xy[0]), int(xy[1])
    cv2.putText(vis, s, (x, y), FONT, size, (0, 0, 0), thick + 4)
    cv2.putText(vis, s, (x, y), FONT, size, col, thick)


def annotate(img, K, T_base_cam, dets=(), records=(), status=(), others=(), target=None, plan=None, n_next=None,
             tracks=()):
    """Full-resolution annotated copy of a camera frame (what is shown and what is saved)."""
    vis = img.copy()
    for tr in tracks:                                        # Kalman tracks: ring = 2-sigma uncertainty
        uv = project(K, T_base_cam, tr.x)
        if uv is None or tr.visited:
            continue
        depth = float((he.inv_T(T_base_cam) @ np.r_[tr.x, 1.0])[2])
        r = max(16, int(2 * tr.sigma * K[0, 0] / max(depth, 1.0)))
        ok = tr.p_exist >= 0.95
        col = (255, 255, 255) if ok else (150, 150, 150)
        cv2.circle(vis, (int(uv[0]), int(uv[1])), r, col, 3 if ok else 1)
        text(vis, f"T{tr.id} p{tr.p_exist:.2f} +-{tr.sigma:.1f}mm", (uv[0] - 60, uv[1] + r + 26), col, 0.7, 2)
    for d in dets:                                           # live model output: thin green
        x0, y0, x1, y1 = d["box"].astype(int)
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 200, 0), 2)
        for k, col in zip(d["kp"], [(255, 255, 255), (0, 255, 255), (0, 0, 255)]):
            cv2.circle(vis, (int(k[0]), int(k[1])), 7, col, -1)
        text(vis, f"{d['conf']:.2f}", (x0, y0 - 8), (0, 200, 0), 0.9)
    for i, o in enumerate(others):                           # other seedlings found at lock time
        u, v = o["px"]
        cv2.circle(vis, (int(u), int(v)), 16, (255, 255, 0), 3)
    for r in records:                                        # where the arm has already been
        uv = project(K, T_base_cam, r["grasp_base"])
        if uv is None:
            continue
        u, v = uv
        col = (255, 0, 200) if r["moved"] else (0, 140, 255)      # magenta = visited, orange = skipped / dry
        cv2.circle(vis, (int(u), int(v)), 22, col, 4)
        cv2.drawMarker(vis, (int(u), int(v)), col, cv2.MARKER_TILTED_CROSS, 30, 3)
        text(vis, f"#{r['n']} done", (u + 26, v - 14), col, 0.9)
        text(vis, f"({r['grasp_base'][0]:.0f}, {r['grasp_base'][1]:.0f}, {r['grasp_base'][2]:.0f})",
             (u + 26, v + 18), col, 0.7, 2)
    if target is not None and plan is not None:              # the one it is about to visit: big yellow
        u, v = target["px"]
        g = plan["grasp"]
        cv2.circle(vis, (int(u), int(v)), 40, (0, 255, 255), 5)
        cv2.drawMarker(vis, (int(u), int(v)), (0, 255, 255), cv2.MARKER_CROSS, 110, 3)
        Rf = he.rpy_to_R(180.0, 0.0, plan["hover"][5])
        a = project(K, T_base_cam, g + Rf[:, 0] * 15)        # closing direction = where fingers would go
        b = project(K, T_base_cam, g - Rf[:, 0] * 15)
        if a is not None and b is not None:
            cv2.line(vis, tuple(int(x) for x in a), tuple(int(x) for x in b), (0, 140, 255), 5)
        lab = f"GO #{n_next}: X {g[0]:.1f}  Y {g[1]:.1f}  Z {g[2]:.1f} mm"
        lab2 = f"stem {plan['stem_h']:.0f} mm above paper, tool stops {plan['tool_above_stem']:.0f} mm above it, yaw {plan['hover'][5]:.0f}"
        tx = min(u + 50, vis.shape[1] - 900)
        text(vis, lab, (tx, v - 50), (0, 255, 255), 1.1, 3)
        text(vis, lab2, (tx, v - 15), (0, 255, 255), 0.8, 2)
    y = 44
    for ln in status:
        text(vis, ln, (20, y), (0, 255, 0), 1.1, 2)
        y += 44
    return vis


def show(vis, scale=0.5, wait=1):
    small = cv2.resize(vis, None, fx=scale, fy=scale)
    cv2.imshow("mimic pick", small)
    return small, cv2.waitKey(wait) & 0xFF


class Recorder:
    def __init__(self, folder):
        self.folder = folder
        self.w = None
        self.n = 0

    def toggle(self, shape):
        if self.w is None:
            self.n += 1
            path = os.path.join(self.folder, f"live_{self.n:02d}.mp4")
            self.w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 3.0, (shape[1], shape[0]))
            print(f"  recording -> {path}")
        else:
            self.w.release()
            self.w = None
            print("  recording stopped")

    def write(self, frame, repeat=1):
        if self.w is not None:
            for _ in range(repeat):
                self.w.write(frame)

    def close(self):
        if self.w is not None:
            self.w.release()


LOG_FIELDS = ["n", "time", "moved", "conf", "seen", "kf_track", "kf_sigma_mm", "kf_p_exist", "kf_hits", "kf_misses",
              "pixel_u", "pixel_v",
              "cam_X", "cam_Y", "cam_Z", "base_X", "base_Y", "base_Z", "stem_above_paper_mm",
              "yaw_deg", "hover_X", "hover_Y", "hover_Z", "reached_X", "reached_Y", "reached_Z",
              "reach_error_mm", "tool_above_stem_mm", "camera_clearance_mm", "limited_by",
              "detect_s", "to_stem_s", "cycle_s", "image_target", "image_after",
              # final project: planner + own IK (empty with the defaults)
              "planner", "plan_ok", "plan_ms", "plan_total_ms", "path_len_mm", "path_min_clear_mm", "path_waypoints",
              "line_free", "line_min_clear_mm", "line_hit_part", "goal_lifted_mm", "plan_why", "unknown_cells",
              "depth_hole_cells", "ik_mode", "ik_ms", "joint_dev_mm", "joint_splits", "joint_min_clear_mm",
              "fk_now_vs_ctrl_mm", "fk_vs_ctrl_mm", "ik_vs_ctrl_deg", "max_joint_step_deg", "ik_fail",
              "joint_err_deg", "reach_vs_ownfk_mm", "start_pose", "after_pose"]


def save_log(folder, records):
    import csv
    import json
    with open(os.path.join(folder, "log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        w.writeheader()
        for r in records:
            w.writerow({k: r["row"].get(k, "") for k in LOG_FIELDS})
    with open(os.path.join(folder, "log.json"), "w") as f:
        json.dump([r["row"] for r in records], f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolov8m_best.pt")
    ap.add_argument("--calib", default="handeye.json")
    ap.add_argument("--ip", default="192.168.1.210")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--dry", action="store_true", help="plan and print only, the arm does not move")
    ap.add_argument("--tip-mm", type=float, default=0.0, help="pointer length below the flange face (0 = none)")
    ap.add_argument("--tip-gap", type=float, default=10.0, help="pointer tip stops this far above the stem")
    ap.add_argument("--plate-gap", type=float, default=15.0, help="no pointer: mount plate stops this far above the stem")
    ap.add_argument("--clear-mm", type=float, default=15.0, help="camera stays this far above anything under it")
    ap.add_argument("--approach-mm", type=float, default=60.0)
    ap.add_argument("--speed", type=float, default=60.0, help="travel speed mm/s")
    ap.add_argument("--down-speed", type=float, default=15.0, help="last part down / up, mm/s")
    ap.add_argument("--hold-s", type=float, default=1.5, help="pretend-grab pause")
    ap.add_argument("--max-travel", type=float, default=200.0, help="max sideways distance from the look pose, mm")
    ap.add_argument("--max-yaw-change", type=float, default=100.0,
                    help="never turn the wrist more than this from the look pose (camera cable)")
    ap.add_argument("--depth-mode", default="NEURAL")
    ap.add_argument("--out", default="mimic_runs", help="folder for images, logs and videos")
    ap.add_argument("--record", action="store_true", help="start recording the live view right away")
    ap.add_argument("--auto", action="store_true", help="start the automatic run right away (same as pressing a)")
    ap.add_argument("--auto-show-ms", type=int, default=300, help="automatic run: how long to show each chosen target")
    ap.add_argument("--auto-retries", type=int, default=2,
                    help="automatic run: look again this many times when no new seedling is found before stopping")
    ap.add_argument("--no-kf", action="store_true", help="old behaviour: 5-frame median lock instead of the filters")
    # ---- final project: planning + own IK
    ap.add_argument("--planner", choices=["line", "rrt", "astar"], default="line",
                    help="path from the look pose to the pre-grasp pose (line = old straight moves)")
    ap.add_argument("--ik", choices=["controller", "own"], default="controller",
                    help="own = our IK (xarm_kin.py) -> joint commands; controller = Cartesian set_position")
    ap.add_argument("--margin", type=float, default=5.0, help="planner: min clearance of tool/camera/wrist, mm")
    ap.add_argument("--rrt-time", type=float, default=0.8, help="RRT* time budget, s")
    ap.add_argument("--unknown", choices=["tall", "low"], default="tall",
                    help="cells with no depth: tall = could be anything up to the camera's blind range")
    ap.add_argument("--virtual-box", type=float, nargs=3, action="append", metavar=("X", "Y", "H"),
                    help="add a 50x50 mm obstacle H mm tall at robot X, Y to the map (repeatable)")
    ap.add_argument("--start-pose", type=float, nargs=3, metavar=("X", "Y", "Z"),
                    help="E3: after looking, move (straight, checked) to this side pose and plan the reach from there, "
                         "e.g. 300 150 170 (a drop-off tray beside the seedlings). Back to the look pose after each visit")
    ap.add_argument("--hole-retries", type=int, default=2,
                    help="re-plan a seedling this often if the plan failed while the depth map had holes")
    ap.add_argument("--save-scenes", action="store_true", help="save NN_scene.npz also with --planner line")
    ap.add_argument("--max-dev-mm", type=float, default=1.5, help="own IK: joint motion may leave the line by this")
    ap.add_argument("--max-fk-diff", type=float, default=3.0,
                    help="own IK: stop if the controller's FK of our joints differs more than this (mm)")
    ap.add_argument("--joint-acc", type=float, default=200.0, help="own IK: joint acceleration, deg/s^2")
    ap.add_argument("--blend-r", type=float, default=0.0, help="own IK: corner blending radius (0 = stop at waypoints)")
    ap.add_argument("--kf-sig-xy", type=float, default=1.0, help="measurement noise across the image, mm")
    ap.add_argument("--kf-sig-z", type=float, default=2.5, help="measurement noise in depth, mm")
    ap.add_argument("--kf-q", type=float, default=0.3, help="process noise, mm per sqrt(s)")
    ap.add_argument("--kf-max-sigma", type=float, default=1.5, help="only go to tracks this certain (mm)")
    ap.add_argument("--kf-wait-s", type=float, default=8.0,
                    help="automatic run: stop after this long without a ready seedling")
    args = ap.parse_args()
    if args.planner != "line":
        args.save_scenes = True
    use_plan = args.planner != "line" or args.ik == "own" or bool(args.start_pose)

    cal, X = he.load_calib(args.calib)
    if not os.path.exists(args.model):
        print(f"model {args.model} not found")
        sys.exit(1)
    from ultralytics import YOLO
    model = YOLO(args.model)
    cam = CamRGBD(args.depth_mode)
    K = cam.K
    arm = he.Arm(args.ip, args.speed)
    P_look = arm.pose()
    folder = os.path.join(args.out, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(folder, exist_ok=True)
    rec = Recorder(folder)
    kf = None if args.no_kf else SeedlingTracker(q=args.kf_q, sig_xy=args.kf_sig_xy, sig_z=args.kf_sig_z)
    kf_csv = None
    if kf is not None:
        import csv
        kf_file = open(os.path.join(folder, "kf_tracks.csv"), "w", newline="")
        kf_csv = csv.writer(kf_file)
        kf_csv.writerow(["t_s", "track", "detected", "raw_X", "raw_Y", "raw_Z", "kf_X", "kf_Y", "kf_Z",
                         "sigma_mm", "p_exist", "hits", "misses", "nis"])
        t_kf0 = time.time()
    print(f"Look pose {np.round(P_look, 1).tolist()}   {'DRY RUN - arm will not move' if args.dry else ''}")
    print(f"Saving images and logs to {folder}/")
    print("Keys: n = next seedling   a = AUTOMATIC run (all seedlings; a / space stops it)   c = record video on/off\n"
          "      s = save this view   r = reset   h = home   q = quit\n")
    records = []
    status_msg = "press n to go to the next seedling"
    last_vis = None
    auto = {"on": False, "t0": 0.0, "start": 0, "misses": 0, "runs": 0, "t_last": None, "wait0": None}

    def finish_auto(reason):
        auto["on"] = False
        mine = [r["row"] for r in records[auto["start"]:]]
        done = [r for r in mine if r.get("moved") is True]
        total = (auto.get("t_last") or time.time()) - auto["t0"]     # up to the end of the last visit
        lines = [f"automatic run {auto['runs']}  ({time.strftime('%Y-%m-%d %H:%M:%S')}, stopped: {reason})",
                 f"seedlings visited       {len(done)}   (skipped {sum(1 for r in mine if r.get('moved') == 'skipped')})",
                 f"total time              {total:.1f} s",
                 f"throughput              {60.0 * len(done) / total:.2f} seedlings per minute" if done and total > 0
                 else "throughput              -"]
        if done:
            for key, lab in [("cycle_s", "cycle (detect -> back)"), ("detect_s", "detection"),
                             ("to_stem_s", "look pose -> stem")]:
                vals = [float(r[key]) for r in done if r.get(key) not in (None, "")]
                if vals:
                    lines.append(f"{lab:24s}{np.mean(vals):6.1f} s mean  ({min(vals):.1f} - {max(vals):.1f})")
            lines.append("")
            for r in done:
                lines.append(f"  #{r['n']}: X {r['base_X']:.1f}  Y {r['base_Y']:.1f}  Z {r['base_Z']:.1f}   "
                             f"cycle {r.get('cycle_s', '-')} s   conf {r['conf']:.2f}")
        txt = "\n".join(lines)
        with open(os.path.join(folder, f"auto_run_{auto['runs']:02d}.txt"), "w") as f:
            f.write(txt + "\n")
        print("\n" + "=" * 70 + "\n" + txt + "\n" + "=" * 70 + "\n")
        return f"AUTO finished: {len(done)} seedlings in {total:.0f} s - see auto_run_{auto['runs']:02d}.txt"

    try:
        while True:
            img, pc = cam.grab_rgbd()
            if img is None:
                continue
            dets = detect(model, img, args.conf)
            T_base_cam = he.pose_to_T(arm.pose()) @ X
            if kf is not None:
                kf_step(kf, kf_csv, time.time() - t_kf0, dets, pc, T_base_cam, K, img.shape)
            vis = annotate(img, K, T_base_cam, dets, records,
                           [f"live: {len(dets)} seedlings   visited: {len(records)}"
                            + ("   DRY RUN" if args.dry else "") + ("   REC" if rec.w is not None else ""),
                            ("AUTO RUN - press a or space to stop" if auto["on"] else
                             "n next  a auto  c record  s save  r reset  h home  q quit"), status_msg],
                           tracks=kf.tracks if kf is not None else ())
            last_vis = vis
            small, key = show(vis)
            if args.record and rec.w is None and rec.n == 0:
                rec.toggle(small.shape)
            rec.write(small)
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                rec.toggle(small.shape)
            if key == ord("s"):
                p = os.path.join(folder, time.strftime("view_%H%M%S.jpg"))
                cv2.imwrite(p, vis)
                status_msg = f"saved {os.path.basename(p)}"
            if key == ord("r"):
                records = []
                if kf is not None:
                    for tr in kf.tracks:
                        tr.visited = False
                status_msg = "visited list cleared"
            if key == ord("h"):
                arm.move(P_look)
            if auto["on"]:
                if key in (ord("a"), ord(" ")):
                    status_msg = finish_auto("stopped by you")
                    continue
                key = ord("n")
            elif key == ord("a") or (args.auto and auto["runs"] == 0):
                auto.update(on=True, t0=time.time(), start=len(records), misses=0, runs=auto["runs"] + 1, t_last=None,
                            wait0=None)
                status_msg = "AUTO run started"
                print(f"\n*** automatic run {auto['runs']} started - press a or space in the window to stop ***\n")
                key = ord("n")
            if key != ord("n"):
                continue

            # ---- lock on, choose, show + save the chosen target ----
            t0 = time.time()
            P_now = arm.pose()
            T_base_cam = he.pose_to_T(P_now) @ X
            if kf is not None:
                img_l, pc_l = img, pc
                ready, waiting = kf_ready(kf, records, T_base_cam, K, args)
                targets = ready
                if not ready and waiting:
                    # tracks exist but the filter is not sure enough yet: keep watching (more frames)
                    if auto["on"]:
                        auto["wait0"] = auto["wait0"] or time.time()
                        if time.time() - auto["wait0"] < args.kf_wait_s:
                            continue
                    else:
                        status_msg = f"filter still settling ({waiting} track(s)) - press n again in a moment"
                        print("  " + status_msg)
                        continue
                if not ready and auto["on"]:
                    auto["wait0"] = auto["wait0"] or time.time()
                    if time.time() - auto["wait0"] < args.kf_wait_s:
                        continue
                    auto["misses"] = args.auto_retries          # waited long enough: finish below
                auto["wait0"] = None
            else:
                targets, img_l, pc_l = lock_targets(cam, model, args)
                if img_l is None:
                    continue
            cloud = cloud_to_base(pc_l, T_base_cam)
            todo = []
            for t in targets:
                gb = T_base_cam[:3, :3] @ t["g_cam"] + T_base_cam[:3, 3]
                if all(np.hypot(*(gb[:2] - r["grasp_base"][:2])) > 15 for r in records if not r.get("retry")):
                    todo.append(t)
            if not todo:
                if auto["on"] and auto["misses"] < args.auto_retries:
                    auto["misses"] += 1
                    print(f"  no new seedling this time - looking again ({auto['misses']}/{args.auto_retries})")
                    continue
                status_msg = f"no unvisited seedling ({len(targets)} found) - press r to start again"
                print("  " + status_msg)
                if auto["on"]:
                    status_msg = finish_auto("no more seedlings")
                continue
            auto["misses"] = 0
            t = todo[0]
            n = len(records) + 1
            plan = plan_pick(t, T_base_cam, X, cloud, P_now, args)
            g = plan["grasp"]
            t_detect = time.time() - t0
            if t.get("track") is not None:
                tr = t["track"]
                print(f"#{n}: seedling at robot X {g[0]:.1f}  Y {g[1]:.1f}  Z {g[2]:.1f} mm "
                      f"(stem {plan['stem_h']:.1f} mm above the paper; Kalman track T{tr.id}: {tr.hits} detections, "
                      f"+-{tr.sigma:.2f} mm, p {tr.p_exist:.3f}, conf {t['conf']:.2f})")
            else:
                print(f"#{n}: seedling at robot X {g[0]:.1f}  Y {g[1]:.1f}  Z {g[2]:.1f} mm "
                      f"(stem {plan['stem_h']:.1f} mm above the paper, seen {t['seen']}/5, conf {t['conf']:.2f}); "
                      f"detected in {t_detect:.1f} s")
            print(f"  hover: flange at Z {plan['hover'][2]:.1f}, yaw {plan['hover'][5]:.1f} -> "
                  f"{'pointer tip' if args.tip_mm > 0 else 'flange'} {plan['tool_above_stem']:.0f} mm above the stem, "
                  f"camera {plan['cam_above']:.0f} mm above what is under it  (limited by: {plan['why']})")
            bad = safety_check(P_now, plan, X, args)
            motion, qs, pinfo = None, None, {}
            table_z = float(cal.get("table_z_mm", plan["paper"]))
            P_from, q_from, at_side = P_now, None, False
            if not bad and args.start_pose:
                P_from = [float(v) for v in args.start_pose] + list(P_now[3:])
                bad = rx.side_move_check(P_now, P_from, plan, cloud, X, table_z, args)
                if not bad and not args.dry:
                    if arm.move(P_from, args.speed):
                        at_side = True
                        print(f"  at the side pose {np.round(P_from[:3], 1).tolist()} - planning the reach from here")
                    else:
                        bad = "could not move to the side pose"
                elif not bad:
                    q_from = rx.ik_for(arm, P_from)
                    if q_from is None:
                        bad = "no IK solution for the side pose"
            if not bad and (use_plan or args.save_scenes or args.start_pose):
                prob, chosen, pinfo, _ = rx.plan_reach(P_from, plan, cloud, X, table_z, args, n, folder, look_pose=P_now)
                line_txt = "free" if pinfo["line_free"] else f"WOULD HIT ({pinfo['line_hit_part']})"
                print(f"  plan [{args.planner}]: {'ok' if chosen['ok'] else 'FAILED'} in {pinfo['plan_ms']:.0f} ms, "
                      f"{pinfo['path_waypoints']} waypoints, {pinfo['path_len_mm']:.0f} mm, min clearance "
                      f"{pinfo['path_min_clear_mm']:.0f} mm  |  straight line: {line_txt}, min clearance "
                      f"{pinfo['line_min_clear_mm']:.0f} mm")
                if use_plan:
                    if not chosen["ok"]:
                        bad = "no safe path: " + pinfo.get("plan_why", "?")
                    else:
                        motion = chosen["path"]
                        if pinfo["goal_lifted_mm"] > 0:
                            print(f"  pre-grasp pose raised {pinfo['goal_lifted_mm']:.0f} mm to clear the map")
                        if args.ik == "own":
                            qs, jinfo = rx.joint_path(arm, motion, prob, args, q_start=q_from)
                            pinfo.update(jinfo)
                            print(f"  own IK: {len(qs) if qs is not None else 0} joint waypoints in {jinfo['ik_ms']:.0f} ms, "
                                  f"joint motion within {jinfo['joint_dev_mm']:.2f} mm of the path; vs controller: "
                                  f"FK {jinfo.get('fk_vs_ctrl_mm', '-')} mm, IK {jinfo.get('ik_vs_ctrl_deg', '-')} deg; "
                                  f"our FK at the current joints {jinfo['fk_now_vs_ctrl_mm']} mm from the controller")
                            if qs is None:
                                bad = "own IK: " + jinfo["ik_fail"]
            rec_n = {"n": n, "grasp_base": g.copy(), "moved": False}
            # a plan that failed only because the depth map still had holes (e.g. the first frames after the
            # camera starts) is tried again with a fresh map instead of being given up
            n_tries = sum(1 for r in records if r.get("retry") and np.hypot(*(r["grasp_base"][:2] - g[:2])) <= 15)
            retry = bool(bad) and pinfo.get("depth_hole_cells", 0) > 0 and n_tries < args.hole_retries
            if retry:
                rec_n["retry"] = True
            vis_t = annotate(img_l, K, T_base_cam, (), records,
                             [time.strftime("%H:%M:%S") + f"   target #{n} of {len(targets)} found"
                              + ("   DRY RUN" if args.dry else ""),
                              ("SKIPPED: " + bad) if bad else "arm is going to the yellow point"],
                             [o for o in todo if o is not t], t, plan, n)
            f_target = f"{n:02d}_target.jpg"
            cv2.imwrite(os.path.join(folder, f_target), vis_t)
            small, _ = show(vis_t, wait=args.auto_show_ms if auto["on"] else 1200)   # time to see the choice
            rec.write(small, repeat=4)
            row = {"n": n, "time": time.strftime("%H:%M:%S"), "conf": round(t["conf"], 3), "seen": t["seen"],
                   "pixel_u": round(float(t["px"][0]), 1), "pixel_v": round(float(t["px"][1]), 1),
                   "cam_X": round(float(t["g_cam"][0]), 2), "cam_Y": round(float(t["g_cam"][1]), 2),
                   "cam_Z": round(float(t["g_cam"][2]), 2),
                   "base_X": round(float(g[0]), 2), "base_Y": round(float(g[1]), 2), "base_Z": round(float(g[2]), 2),
                   "stem_above_paper_mm": round(plan["stem_h"], 1), "yaw_deg": round(plan["hover"][5], 1),
                   "hover_X": round(plan["hover"][0], 2), "hover_Y": round(plan["hover"][1], 2),
                   "hover_Z": round(plan["hover"][2], 2), "tool_above_stem_mm": round(plan["tool_above_stem"], 1),
                   "camera_clearance_mm": round(plan["cam_above"], 1), "limited_by": plan["why"],
                   "detect_s": round(t_detect, 2), "image_target": f_target, "moved": False}
            if t.get("track") is not None:
                tr = t["track"]
                tr.visited = not retry
                row.update({"kf_track": tr.id, "kf_sigma_mm": round(tr.sigma, 3), "kf_p_exist": round(tr.p_exist, 4),
                            "kf_hits": tr.hits, "kf_misses": tr.misses})
            row.update(pinfo)
            row["ik_mode"] = args.ik
            if args.start_pose:
                row["start_pose"] = " ".join(f"{v:.1f}" for v in P_from[:3])
            if motion is not None and pinfo.get("goal_lifted_mm", 0) > 0:
                # the pre-grasp pose the arm actually goes to (raised to clear the map)
                row["hover_Z"] = round(float(motion[-1][2]), 2)
                row["tool_above_stem_mm"] = round(plan["tool_above_stem"] + pinfo["goal_lifted_mm"], 1)
            rec_n["row"] = row
            records.append(rec_n)
            if at_side and (bad or args.dry):
                arm.move(P_look, args.speed)
            if bad or args.dry:
                status_msg = ("skipped: " + bad) if bad else \
                    f"DRY #{n}: would go to X {g[0]:.0f} Y {g[1]:.0f}, flange down to Z {plan['hover'][2]:.0f}"
                print("  " + status_msg)
                row["moved"] = ("retry" if retry else "skipped") if bad else "dry"
                if retry:
                    print(f"  depth map had {pinfo.get('depth_hole_cells')} hole cells - trying this seedling again "
                          f"with a fresh map ({n_tries + 1}/{args.hole_retries})")
                    time.sleep(0.5)
                save_log(folder, records)
                continue

            # ---- the pretend pick ----
            t1 = time.time()
            if motion is not None:
                ok, _ = rx.execute(arm, motion, qs, args, own_ik=args.ik == "own")
                target_pose = rx.pr.cfg_to_pose(motion[-1])
            else:
                ok = (arm.move(plan["approach"], args.speed)
                      and arm.move(plan["hover"], args.down_speed))
                target_pose = plan["hover"]
            if ok:
                reached = arm.pose()
                err = float(np.linalg.norm(np.array(reached[:3]) - np.array(target_pose[:3])))
                if args.ik == "own" and qs is not None:
                    _, qr = arm.a.get_servo_angle(is_radian=False)
                    row["joint_err_deg"] = round(float(np.abs(np.array(qr[:6]) - qs[-1]).max()), 3)
                    row["reach_vs_ownfk_mm"] = round(float(np.linalg.norm(
                        np.array(reached[:3]) - rx.kin.fk(qs[-1])[:3, 3])), 2)
                row.update({"reached_X": round(reached[0], 2), "reached_Y": round(reached[1], 2),
                            "reached_Z": round(reached[2], 2), "reach_error_mm": round(err, 2),
                            "to_stem_s": round(time.time() - t1, 1)})
                rec_n["moved"] = True
                row["moved"] = True
                print(f"  'grabbing' ... ({time.time() - t1:.1f} s from look pose to the stem; "
                      f"arm reports {err:.2f} mm from the commanded point)")
                time.sleep(args.hold_s)
                if motion is not None:
                    rx.retreat(arm, qs, motion, args, args.ik == "own", P_look)
                else:
                    arm.move(plan["approach"], args.down_speed)
            arm.move(P_look, args.speed)
            row["cycle_s"] = round(time.time() - t0, 1)
            # picture after returning, with the visited point marked
            img_a, _ = cam.grab_rgbd()
            if img_a is not None:
                T_base_cam = he.pose_to_T(arm.pose()) @ X
                vis_a = annotate(img_a, K, T_base_cam, (), records,
                                 [time.strftime("%H:%M:%S") + f"   back at look pose after #{n}",
                                  f"#{n} at X {g[0]:.1f} Y {g[1]:.1f} Z {g[2]:.1f}, cycle {row['cycle_s']} s"])
                f_after = f"{n:02d}_after.jpg"
                cv2.imwrite(os.path.join(folder, f_after), vis_a)
                cv2.imwrite(os.path.join(folder, f"{n:02d}_after_raw.jpg"), img_a)   # unmarked, for measure_reach.py
                row["after_pose"] = " ".join(f"{v:.3f}" for v in arm.pose())
                row["image_after"] = f_after
            save_log(folder, records)
            print(f"  back at the look pose. Whole cycle {row['cycle_s']} s  (saved {f_target}, log.csv)\n")
            auto["t_last"] = time.time()
            status_msg = f"done #{n}" + ("" if auto["on"] else " - press n for the next one")
    finally:
        if auto["on"]:
            finish_auto("quit")
        print("Returning to the look pose ...")
        try:
            arm.move(P_look)
        except Exception as e:  # noqa
            print("  could not return:", e)
        if last_vis is not None and records:
            cv2.imwrite(os.path.join(folder, "summary.jpg"), last_vis)
            save_log(folder, records)
            print(f"Saved {len(records)} visits to {folder}/ (log.csv, log.json, *_target.jpg, *_after.jpg, summary.jpg)")
        rec.close()
        if kf_csv is not None:
            kf_file.close()
        cv2.destroyAllWindows()
        cam.close()
        arm.close()


if __name__ == "__main__":
    main()
