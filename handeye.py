#!/usr/bin/env python3
"""
handeye.py  -  eye-in-hand calibration and reach checks for xArm 6 + ZED X Mini (camera on the wrist)

  python3 handeye.py calib       # 1. collect ~15 views of the checkerboard and solve camera -> flange
  python3 handeye.py check       # 2. arm aims the camera at 5 board corners from new angles, reports error in mm
  python3 handeye.py seedlings   # 3. converts the newest *_grasp_plan.json to ROBOT coordinates and
                                 #    centres the camera over each pickable seedling (crosshair check)
  python3 handeye.py solve calib_data/captures.json   # re-solve saved captures (no hardware)

Frames and units: millimetres and degrees everywhere.
  A = T_base_flange   (xArm pose with TCP offset 0, RPY = Rz(yaw) Ry(pitch) Rx(roll))
  X = T_flange_cam    (what calibration finds)
  B = T_cam_board     (solvePnP on the rectified left image, OpenCV frame = ZED IMAGE frame:
                       X right, Y down, Z forward, the same frame as the seedling script's CSV/JSON)
  Board is fixed on the table:  T_base_board = A_i @ X @ B_i  for every capture i.

Safety: every move is slow (default 40 mm/s), needs a key press unless you press 'a',
and is refused if it goes too low or too far from the start pose. Keep the e-stop in reach.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import cv2

VERSION = "1.0 (2026-11-08)"

# ----------------------------------------------------------------------------------------------
# rotation / transform helpers
# ----------------------------------------------------------------------------------------------

def rpy_to_R(roll, pitch, yaw):
    r, p, y = np.radians([roll, pitch, yaw])
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def R_to_rpy(R):
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock, not expected here
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[1, 1])
    return [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]


def pose_to_T(pose):
    T = np.eye(4)
    T[:3, :3] = rpy_to_R(*pose[3:6])
    T[:3, 3] = pose[:3]
    return T


def T_to_pose(T):
    return [float(v) for v in T[:3, 3]] + R_to_rpy(T[:3, :3])


def inv_T(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def rt_to_T(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]
    T[:3, 3] = np.asarray(tvec, float).reshape(3)
    return T


def so3_exp(w):
    return cv2.Rodrigues(np.asarray(w, float).reshape(3, 1))[0]


def so3_log(R):
    return cv2.Rodrigues(np.asarray(R, float))[0].reshape(3)


def se3_exp(xi):
    """xi = [wx, wy, wz, tx, ty, tz] -> small transform (rotation vector + translation)."""
    T = np.eye(4)
    T[:3, :3] = so3_exp(xi[:3])
    T[:3, 3] = xi[3:]
    return T


def project_to_SO3(M):
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def rot_angle_deg(R):
    return math.degrees(np.linalg.norm(so3_log(R)))


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def board_object_points(cols, rows, sq):
    objp = np.zeros((cols * rows, 3), np.float64)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq
    return objp


# ----------------------------------------------------------------------------------------------
# board detection
# ----------------------------------------------------------------------------------------------

def detect_board(gray, pattern, accurate=True):
    """Returns (ok, corners Nx2 float64) in full-resolution pixels.
    Fast path: find the board at half resolution, then refine every corner at full resolution."""
    ok, c = detect_preview(gray, pattern)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)
    if ok:
        c = cv2.cornerSubPix(gray, c.reshape(-1, 1, 2).astype(np.float32), (11, 11), (-1, -1), crit)
        return True, c.reshape(-1, 2).astype(np.float64)
    if accurate and hasattr(cv2, "findChessboardCornersSB"):
        ok, c = cv2.findChessboardCornersSB(gray, pattern,
                                            flags=cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            return True, c.reshape(-1, 2).astype(np.float64)
    return False, None


def detect_preview(gray, pattern, scale=0.5):
    """Fast, low-res detection for the live preview only."""
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, c = cv2.findChessboardCorners(small, pattern,
                                      cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
                                      | cv2.CALIB_CB_FAST_CHECK)
    if not ok:
        return False, None
    return True, c.reshape(-1, 2) / scale


def orient_like(corners, ref_dir, cols):
    """A 9x6 board can come back rotated by 180 deg (reversed order). Make the board's +x axis in the
    image point the same way as ref_dir. Returns (corners, dir)."""
    d = corners[cols - 1] - corners[0]
    if ref_dir is not None and float(np.dot(d, ref_dir)) < 0:
        corners = corners[::-1].copy()
        d = corners[cols - 1] - corners[0]
    return corners, d / (np.linalg.norm(d) + 1e-9)


def solve_pnp(objp, corners, K):
    ok, rvec, tvec = cv2.solvePnP(objp, corners, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(objp, corners, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    rvec, tvec = cv2.solvePnPRefineLM(objp, corners, K, None, rvec, tvec)
    proj = cv2.projectPoints(objp, rvec, tvec, K, None)[0].reshape(-1, 2)
    err = float(np.sqrt(np.mean(np.sum((proj - corners) ** 2, axis=1))))
    return rt_to_T(rvec, tvec), err


# ----------------------------------------------------------------------------------------------
# hand-eye solver:  A_i X B_i = Y   (X = T_flange_cam, Y = T_base_board)
# ----------------------------------------------------------------------------------------------

def handeye_park(As, Bs, min_rot_deg=3.0):
    """Closed-form Park & Martin from all pairs with enough rotation."""
    alphas, betas, rows_C, rows_d = [], [], [], []
    pairs = []
    n = len(As)
    for i in range(n):
        for j in range(i + 1, n):
            Aij = inv_T(As[j]) @ As[i]          # Aij X = X Bij
            Bij = Bs[j] @ inv_T(Bs[i])
            if rot_angle_deg(Aij[:3, :3]) < min_rot_deg:
                continue
            pairs.append((Aij, Bij))
            alphas.append(so3_log(Aij[:3, :3]))
            betas.append(so3_log(Bij[:3, :3]))
    if len(pairs) < 3:
        raise RuntimeError("not enough rotation between captures (need tilted / rotated views)")
    H = np.zeros((3, 3))
    for a, b in zip(alphas, betas):
        H += np.outer(b, a)                    # find R with R b = a
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    Rx = Vt.T @ D @ U.T
    for Aij, Bij in pairs:                     # (RA - I) t = Rx tB - tA
        rows_C.append(Aij[:3, :3] - np.eye(3))
        rows_d.append(Rx @ Bij[:3, 3] - Aij[:3, 3])
    t = np.linalg.lstsq(np.vstack(rows_C), np.concatenate(rows_d), rcond=None)[0]
    X = np.eye(4)
    X[:3, :3] = Rx
    X[:3, 3] = t
    return X


def average_T(Ts):
    M = sum(T[:3, :3] for T in Ts) / len(Ts)
    Y = np.eye(4)
    Y[:3, :3] = project_to_SO3(M)
    Y[:3, 3] = np.mean([T[:3, 3] for T in Ts], axis=0)
    return Y


def reproj_residuals(X, Y, As, corners_list, objp, K):
    res = []
    for A, c in zip(As, corners_list):
        T_cam_board = inv_T(A @ X) @ Y
        P = (T_cam_board[:3, :3] @ objp.T).T + T_cam_board[:3, 3]
        uv = (K @ P.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        res.append((uv - c).reshape(-1))
    return np.concatenate(res)


def refine_LM(X, Y, As, corners_list, objp, K, iters=40):
    """Jointly refine X and Y by minimising the reprojection error of every corner in every image."""
    def f(xi):
        return reproj_residuals(se3_exp(xi[:6]) @ X, se3_exp(xi[6:]) @ Y, As, corners_list, objp, K)
    xi = np.zeros(12)
    r = f(xi)
    cost = float(r @ r)
    lam = 1e-3
    eps = np.array([1e-6] * 3 + [1e-4] * 3 + [1e-6] * 3 + [1e-4] * 3)
    for _ in range(iters):
        J = np.empty((r.size, 12))
        for k in range(12):
            d = np.zeros(12)
            d[k] = eps[k]
            J[:, k] = (f(xi + d) - r) / eps[k]
        JtJ, Jtr = J.T @ J, J.T @ r
        improved = False
        for _ in range(10):
            step = -np.linalg.solve(JtJ + lam * np.diag(np.diag(JtJ) + 1e-12), Jtr)
            r2 = f(xi + step)
            c2 = float(r2 @ r2)
            if c2 < cost:
                xi, r, lam = xi + step, r2, max(lam / 3, 1e-9)
                improved = cost - c2 > 1e-10 * cost
                cost = c2
                break
            lam *= 4
        if not improved:
            break
    return se3_exp(xi[:6]) @ X, se3_exp(xi[6:]) @ Y


def evaluate(X, Y, As, Bs, corners_list, objp, K):
    """Per-capture numbers: where each capture puts the board corners in the robot frame."""
    per = []
    Pb_all = []
    for A, B in zip(As, Bs):
        T = A @ X @ B
        Pb_all.append((T[:3, :3] @ objp.T).T + T[:3, 3])
    Pb_mean = np.mean(Pb_all, axis=0)
    for i, (Pb, A, c) in enumerate(zip(Pb_all, As, corners_list)):
        d = np.linalg.norm(Pb - Pb_mean, axis=1)
        rp = reproj_residuals(X, Y, [A], [c], objp, K).reshape(-1, 2)
        per.append({"capture": i, "corner_spread_mm": float(np.sqrt(np.mean(d ** 2))),
                    "reproj_px": float(np.sqrt(np.mean(np.sum(rp ** 2, axis=1))))})
    allr = reproj_residuals(X, Y, As, corners_list, objp, K).reshape(-1, 2)
    spread = np.concatenate([np.linalg.norm(Pb - Pb_mean, axis=1) for Pb in Pb_all])
    return {
        "reproj_rms_px": float(np.sqrt(np.mean(np.sum(allr ** 2, axis=1)))),
        "corner_rms_mm": float(np.sqrt(np.mean(spread ** 2))),
        "corner_max_mm": float(spread.max()),
        "per_capture": per,
    }


def _solve_once(As, Bs, cl, objp, K):
    """Closed-form Park & Martin, then joint reprojection refinement. Keep whichever puts the board
    corners closer together in the robot frame."""
    X0 = handeye_park(As, Bs)
    Y0 = average_T([A @ X0 @ B for A, B in zip(As, Bs)])
    ev0 = evaluate(X0, Y0, As, Bs, cl, objp, K)
    X1, Y1 = refine_LM(X0, Y0, As, cl, objp, K)
    ev1 = evaluate(X1, Y1, As, Bs, cl, objp, K)
    # In simulation the closed-form result is usually closer to the truth; the refinement can trade
    # camera rotation against translation to absorb robot noise. Use it only if it is clearly better.
    if ev1["corner_rms_mm"] < 0.7 * ev0["corner_rms_mm"]:
        ev1["method"] = "park+refine"
        return X1, Y1, ev1
    ev0["method"] = "park"
    return X0, Y0, ev0


def solve_captures(caps, objp, K, verbose=True):
    As = [pose_to_T(c["robot_pose"]) for c in caps]
    Bs = [np.array(c["T_cam_board"]) for c in caps]
    cl = [np.array(c["corners"]) for c in caps]
    X, Y, ev = _solve_once(As, Bs, cl, objp, K)
    used = list(range(len(caps)))
    # drop clear outliers once (bad detection, arm still moving, board bumped)
    errs = np.array([p["corner_spread_mm"] for p in ev["per_capture"]])
    med = float(np.median(errs))
    bad = [i for i, e in enumerate(errs) if e > max(3.0 * med, 3.0)]
    if bad and len(caps) - len(bad) >= 6:
        keep = [i for i in range(len(caps)) if i not in bad]
        if verbose:
            print(f"  dropping outlier captures {bad} (corner spread {[round(errs[i], 1) for i in bad]} mm)")
        As, Bs, cl = [As[i] for i in keep], [Bs[i] for i in keep], [cl[i] for i in keep]
        X, Y, ev = _solve_once(As, Bs, cl, objp, K)
        used = keep
    ev["used_captures"] = used
    # rotation diversity (bad diversity = unreliable translation)
    angs = [rot_angle_deg((inv_T(As[0]) @ A)[:3, :3]) for A in As[1:]]
    ev["max_rotation_between_views_deg"] = float(max(angs) if angs else 0)
    return X, Y, ev


# ----------------------------------------------------------------------------------------------
# hardware wrappers (imported lazily so the maths can be tested without the robot / camera)
# ----------------------------------------------------------------------------------------------

class Arm:
    def __init__(self, ip, speed):
        from xarm.wrapper import XArmAPI
        self.a = XArmAPI(ip, is_radian=False)
        self.speed = speed
        if self.a.error_code:
            print(f"  robot reports error {self.a.error_code}: clearing it")
            self.a.clean_error()
        self.a.clean_warn()
        self.a.motion_enable(True)
        self.ready()
        tcp = list(self.a.tcp_offset)
        if any(abs(v) > 1e-3 for v in tcp):
            print(f"  WARNING: TCP offset is {tcp}. Calibration assumes TCP = flange (all zeros).")
            print("           Set Offset to 0 in Studio (Settings > Motion > TCP) and run again.")
            sys.exit(1)

    def ready(self):
        self.a.set_mode(0)
        self.a.set_state(0)
        time.sleep(0.3)

    def pose(self):
        code, p = self.a.get_position(is_radian=False)
        if code != 0:
            raise RuntimeError(f"get_position failed, code {code}")
        return [float(v) for v in p]

    def move(self, pose, speed=None):
        p = [float(v) for v in pose]
        p[3:] = [wrap180(v) for v in p[3:]]
        for attempt in range(2):
            code = self.a.set_position(*p, speed=speed or self.speed, mvacc=400, wait=True, is_radian=False)
            if code == 0:
                time.sleep(0.7)                # let the arm settle before taking a picture
                return True
            if code == 9 and attempt == 0:     # "not ready" (often Studio changed the state)
                self.ready()
                continue
            print(f"  move refused / failed: code {code}, robot error {self.a.error_code}")
            return False
        return False

    def close(self):
        self.a.disconnect()


class Cam:
    def __init__(self, resolution="HD1200"):
        import pyzed.sl as sl
        self.sl = sl
        self.cam = sl.Camera()
        init = sl.InitParameters()
        init.camera_resolution = getattr(sl.RESOLUTION, resolution)
        init.camera_fps = 30
        init.depth_mode = getattr(sl.DEPTH_MODE, "NONE", sl.DEPTH_MODE.PERFORMANCE)
        init.coordinate_units = sl.UNIT.MILLIMETER
        err = self.cam.open(init)
        if err != sl.ERROR_CODE.SUCCESS:
            print(f"Could not open ZED: {err}. Close ZED Explorer / the seedling script first.")
            sys.exit(1)
        lc = self.cam.get_camera_information().camera_configuration.calibration_parameters.left_cam
        self.K = np.array([[lc.fx, 0, lc.cx], [0, lc.fy, lc.cy], [0, 0, 1]], float)
        self.mat = sl.Mat()
        self.rt = sl.RuntimeParameters()

    def grab(self, n=1):
        img = None
        for _ in range(n):
            if self.cam.grab(self.rt) == self.sl.ERROR_CODE.SUCCESS:
                self.cam.retrieve_image(self.mat, self.sl.VIEW.LEFT)
                img = self.mat.get_data()[:, :, :3].copy()
        return img

    def close(self):
        self.cam.close()


WIN = "handeye (ZED left)"


def show(img, lines, corners=None, pattern=None, ok=False, cross=None, scale=0.5):
    vis = img.copy()
    if corners is not None and pattern is not None:
        cv2.drawChessboardCorners(vis, pattern, corners.reshape(-1, 1, 2).astype(np.float32), ok)
    if cross is not None:
        x, y, r = cross
        cv2.drawMarker(vis, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, 80, 3)
        cv2.circle(vis, (int(x), int(y)), int(r), (0, 0, 255), 2)
    vis = cv2.resize(vis, None, fx=scale, fy=scale)
    y = 26
    for ln in lines:
        cv2.putText(vis, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(vis, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        y += 24
    cv2.imshow(WIN, vis)
    return cv2.waitKey(1) & 0xFF


# ----------------------------------------------------------------------------------------------
# planned calibration poses
# ----------------------------------------------------------------------------------------------

# (d_roll, d_pitch, d_yaw, dx, dy, dz) applied in the BASE frame, rotations about a pivot point
# PIVOT_MM below the flange (roughly the board), so the board stays in view.
CALIB_PLAN = [
    (0, 0, 0, 0, 0, 0),
    (10, 0, 0, 0, 0, 0),
    (-10, 0, 0, 0, 0, 0),
    (0, 10, 0, 0, 0, 0),
    (0, -10, 0, 0, 0, 0),
    (0, 0, 20, 0, 0, 0),
    (0, 0, -20, 0, 0, 0),
    (8, 8, 0, 0, 0, 20),
    (-8, 8, 10, 0, 0, -20),
    (8, -8, -10, 0, 0, 30),
    (-8, -8, 0, 0, 0, -30),
    (6, 0, 15, 20, 0, 40),
    (0, -6, -15, -20, 0, 20),
    (-6, 6, 12, 0, 20, 0),
    (6, -6, -12, 0, -20, 10),
]


def pivot_pose(P0, dr, dp, dy, dx=0, dyy=0, dz=0, pivot_mm=320.0):
    T0 = pose_to_T(P0)
    piv = T0[:3, 3] + T0[:3, 2] * pivot_mm          # tool z points down when roll = 180
    D = rpy_to_R(dr, dp, dy)
    T = np.eye(4)
    T[:3, :3] = D @ T0[:3, :3]
    T[:3, 3] = piv + D @ (T0[:3, 3] - piv) + np.array([dx, dyy, dz], float)
    return T_to_pose(T)


def check_move(P0, P, max_travel, min_z):
    d = float(np.linalg.norm(np.array(P[:3]) - np.array(P0[:3])))
    if d > max_travel:
        return f"refused: {d:.0f} mm from the start pose (limit {max_travel:.0f})"
    if P[2] < min_z:
        return f"refused: flange Z {P[2]:.0f} mm is below the safety limit {min_z:.0f} mm"
    return None


# ----------------------------------------------------------------------------------------------
# subcommand: calib
# ----------------------------------------------------------------------------------------------

def cmd_calib(args):
    pattern = (args.cols, args.rows)
    objp = board_object_points(args.cols, args.rows, args.square_mm)
    os.makedirs(args.data, exist_ok=True)
    cam = Cam(args.resolution)
    arm = Arm(args.ip, args.speed)
    K = cam.K
    P0 = arm.pose()
    min_z = P0[2] - args.max_drop
    print(f"Start pose: {np.round(P0, 1).tolist()}   (fx={K[0, 0]:.1f}, cx={K[0, 2]:.1f}, cy={K[1, 2]:.1f})")
    print("Keys in the image window:")
    print("  n = move to the next planned pose and capture     a = do ALL remaining poses (q/ESC stops)")
    print("  SPACE = capture here (if you jog the arm yourself)  u = undo last capture")
    print("  c = compute now      h = go back to start pose      q = quit (computes if >= 6 captures)")
    caps = []
    ref_dir = None
    plan_i = 0
    auto = False
    msg = ""
    solved_n = 0
    pivot = {"mm": args.pivot_mm}

    def capture():
        nonlocal ref_dir, msg
        if arm.a.get_is_moving():
            msg = "arm still moving - not captured"
            return False
        img = cam.grab(3)
        if img is None:
            msg = "camera frame failed - not captured"
            return False
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, c = detect_board(gray, pattern, accurate=True)
        if not ok:
            msg = "board NOT found - not captured"
            return False
        c, d = orient_like(c, ref_dir, args.cols)
        if ref_dir is None:
            ref_dir = d
        T, err = solve_pnp(objp, c, K)
        if pivot["mm"] <= 0:
            pivot["mm"] = float(T[2, 3]) + 45.0
            print(f"  tilting about a point {pivot['mm']:.0f} mm below the flange (about the board)")
        pose = arm.pose()
        i = len(caps)
        cv2.imwrite(os.path.join(args.data, f"cap{i:02d}.png"), img)
        caps.append({"robot_pose": pose, "corners": c.tolist(), "T_cam_board": T.tolist(), "pnp_px": err})
        msg = f"captured #{i + 1}: board at {T[2, 3]:.0f} mm, PnP {err:.2f} px"
        print("  " + msg)
        save_caps(args, caps, K)
        return True

    try:
        while True:
            img = cam.grab()
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ok, c = detect_preview(gray, pattern)
            lines = [f"captures: {len(caps)}   next planned pose: {plan_i + 1}/{len(CALIB_PLAN)}"
                     + ("   AUTO" if auto else ""),
                     "board: FOUND" if ok else "board: not found",
                     "n next  a all  SPACE capture  u undo  c compute  h home  q quit", msg]
            key = show(img, lines, c, pattern, ok)
            if auto:
                if key in (ord("q"), 27):
                    auto = False
                    msg = "auto stopped"
                    continue
                key = ord("n")
            if key == ord("n") or key == ord("a"):
                if key == ord("a"):
                    auto = True
                if not caps:
                    if not capture():
                        auto = False
                        continue
                    if plan_i == 0:
                        plan_i = 1          # pose 1 of the plan is the start pose itself
                    continue
                if plan_i >= len(CALIB_PLAN):
                    auto = False
                    msg = "all planned poses done - press c to compute"
                    continue
                P = pivot_pose(P0, *CALIB_PLAN[plan_i], pivot_mm=pivot["mm"])
                plan_i += 1
                why = check_move(P0, P, args.max_travel, min_z)
                if why:
                    msg = f"pose {plan_i} {why}"
                    print("  " + msg)
                    continue
                print(f"  moving to pose {plan_i}: {np.round(P, 1).tolist()}")
                if arm.move(P):
                    capture()
                else:
                    auto = False
                    msg = f"pose {plan_i} could not be reached - skipped (press n to continue)"
            elif key == ord(" "):
                capture()
            elif key == ord("u") and caps:
                caps.pop()
                save_caps(args, caps, K)
                msg = f"removed last capture, {len(caps)} left"
            elif key == ord("h"):
                arm.move(P0)
                msg = "back at start pose"
            elif key == ord("c"):
                if len(caps) >= 6:
                    finish(args, caps, K, objp, P0)
                    solved_n = len(caps)
                    msg = f"solved with {solved_n} captures - see terminal (q to quit)"
                else:
                    msg = "need at least 6 captures"
            elif key in (ord("q"), 27):
                break
    finally:
        print("Returning to the start pose ...")
        try:
            arm.move(P0)
        except Exception as e:  # noqa
            print("  could not return:", e)
        if len(caps) >= 6 and len(caps) != solved_n:
            finish(args, caps, K, objp, P0)
        elif len(caps) < 6:
            print(f"Only {len(caps)} captures - nothing solved (need 6+, 12-15 is better).")
        cv2.destroyAllWindows()
        cam.close()
        arm.close()


def save_caps(args, caps, K):
    with open(os.path.join(args.data, "captures.json"), "w") as f:
        json.dump({"K": K.tolist(), "cols": args.cols, "rows": args.rows, "square_mm": args.square_mm,
                   "resolution": args.resolution, "captures": caps}, f, indent=1)


def finish(args, caps, K, objp, look_pose):
    print(f"\nSolving with {len(caps)} captures ...")
    X, Y, ev = solve_captures(caps, objp, K)
    report(X, Y, ev, objp)
    out = {
        "T_flange_cam": X.tolist(),
        "T_base_board": Y.tolist(),
        "table_z_mm": float(np.mean(((Y[:3, :3] @ objp.T).T + Y[:3, 3])[:, 2])),
        "look_pose": look_pose,
        "K": K.tolist(),
        "resolution": args.resolution,
        "square_mm": args.square_mm,
        "pattern": [args.cols, args.rows],
        "quality": {k: v for k, v in ev.items() if k != "per_capture"},
        "per_capture": ev["per_capture"],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": VERSION,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"Saved {args.out}\n")
    return out


def report(X, Y, ev, objp):
    t = X[:3, 3]
    print("Camera relative to the flange (T_flange_cam):")
    print(f"  position  x {t[0]:7.1f}  y {t[1]:7.1f}  z {t[2]:7.1f} mm   ({np.linalg.norm(t[:2]):.1f} mm off the tool axis)")
    zc = X[:3, 2]
    tilt = math.degrees(math.acos(max(-1, min(1, zc[2]))))
    print(f"  camera looks {tilt:.1f} deg away from the tool Z axis")
    Pb = (Y[:3, :3] @ objp.T).T + Y[:3, 3]
    nz = abs(Y[2, 2])
    print(f"Board/table in the robot frame: Z = {Pb[:, 2].mean():.1f} mm, tilted {math.degrees(math.acos(min(1, nz))):.1f} deg")
    print(f"Quality:  reprojection {ev['reproj_rms_px']:.2f} px RMS,  board corners agree to "
          f"{ev['corner_rms_mm']:.2f} mm RMS (max {ev['corner_max_mm']:.2f} mm)")
    print(f"          {len(ev['used_captures'])} captures used, views differ by up to "
          f"{ev['max_rotation_between_views_deg']:.0f} deg  (method: {ev.get('method', '?')})")
    worst = sorted(ev["per_capture"], key=lambda p: -p["corner_spread_mm"])[:3]
    print("  worst captures: " + ", ".join(f"#{p['capture'] + 1} {p['corner_spread_mm']:.2f} mm" for p in worst))
    rms = ev["corner_rms_mm"]
    verdict = "GOOD" if rms < 1.5 else ("OK" if rms < 3.0 else "POOR - check the board is flat and taped down, then redo")
    print(f"Verdict: {verdict}")


def cmd_solve(args):
    d = json.load(open(args.file))
    objp = board_object_points(d["cols"], d["rows"], args.square_mm or d["square_mm"])
    K = np.array(d["K"])
    X, Y, ev = solve_captures(d["captures"], objp, K)
    report(X, Y, ev, objp)
    if args.out:
        args.cols, args.rows, args.resolution = d["cols"], d["rows"], d.get("resolution", "HD1200")
        args.square_mm = args.square_mm or d["square_mm"]
        finish(args, d["captures"], K, objp, d["captures"][0]["robot_pose"])


# ----------------------------------------------------------------------------------------------
# aiming the camera at a point (used by check and seedlings)
# ----------------------------------------------------------------------------------------------

def aim_pose(X, R_cam, target, dist):
    """Flange pose so the camera with orientation R_cam (base frame) sits `dist` mm from `target`
    on its optical axis. Returns xArm pose list."""
    Tc = np.eye(4)
    Tc[:3, :3] = R_cam
    Tc[:3, 3] = np.asarray(target, float) - R_cam[:, 2] * dist
    return T_to_pose(Tc @ inv_T(X))


def load_calib(path):
    if not os.path.exists(path):
        print(f"{path} not found - run 'python3 handeye.py calib' first")
        sys.exit(1)
    d = json.load(open(path))
    return d, np.array(d["T_flange_cam"])


# ----------------------------------------------------------------------------------------------
# subcommand: check
# ----------------------------------------------------------------------------------------------

def cmd_check(args):
    cal, X = load_calib(args.calib)
    cols, rows = cal["pattern"]
    pattern = (cols, rows)
    objp = board_object_points(cols, rows, cal["square_mm"])
    cam = Cam(cal.get("resolution", "HD1200"))
    arm = Arm(args.ip, args.speed)
    K = cam.K
    P0 = arm.pose()
    table_z = cal["table_z_mm"]
    min_z = table_z + args.min_clear

    img = cam.grab(5)
    ok, c = detect_board(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), pattern)
    if not ok:
        print("Board not visible from the start pose. Put it under the camera and try again.")
        return
    B0, _ = solve_pnp(objp, c, K)
    A0 = pose_to_T(P0)
    T_base_board = A0 @ X @ B0
    Pb = (T_base_board[:3, :3] @ objp.T).T + T_base_board[:3, 3]
    R_c0 = (A0 @ X)[:3, :3]

    tg = [(rows // 2) * cols + cols // 2, 1 * cols + 2, 1 * cols + cols - 3,
          (rows - 2) * cols + 2, (rows - 2) * cols + cols - 3]
    views = [(0, 0, 30, 300), (8, 0, -25, 270), (0, 8, 20, 330), (-6, 0, -15, 310), (0, -8, 30, 310)]
    print(f"Start pose {np.round(P0, 1).tolist()}. Table Z {table_z:.1f} mm, flange kept above {min_z:.0f} mm.")
    print("For each target the arm aims the camera at one board corner from a NEW angle and height.")
    print("If the calibration is right, that corner lands on the red crosshair. n = next, q = quit\n")
    results = []
    i = 0
    go_next = False
    try:
        while i < len(tg):
            if not go_next:
                img = cam.grab()
                k = show(img, [f"target {i + 1}/{len(tg)}: press n to move, q to quit"], cross=None)
                if k in (ord("q"), 27):
                    break
                if k != ord("n"):
                    continue
            go_next = False
            dr, dp, dy, dist = views[i]
            R_c = rpy_to_R(dr, dp, dy) @ R_c0
            target = Pb[tg[i]]
            P = aim_pose(X, R_c, target, dist)
            why = check_move(P0, P, args.max_travel, min_z)
            if why:
                print(f"  target {i + 1}: {why}")
                i += 1
                continue
            if not arm.move(P):
                i += 1
                continue
            img = cam.grab(4)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ok, c = detect_board(gray, pattern)
            if not ok:
                print(f"  target {i + 1}: board not found after the move")
                i += 1
                continue
            c = match_order(c, X, arm.pose(), T_base_board, objp, K)
            B, _ = solve_pnp(objp, c, K)
            p_cam = B[:3, :3] @ objp[tg[i]] + B[:3, 3]    # where the target really is, in the camera
            ex, ey, ez = p_cam[0], p_cam[1], p_cam[2] - dist
            lat = math.hypot(ex, ey)
            results.append(lat)
            print(f"  target {i + 1} (view yaw {dy:+d}, tilt {dr:+d}/{dp:+d}, {dist} mm): "
                  f"off the crosshair by {lat:.1f} mm  (x {ex:+.1f}, y {ey:+.1f}),  distance error {ez:+.1f} mm")
            r = 3.0 * K[0, 0] / dist
            while True:
                im2 = cam.grab()
                k2 = show(im2, [f"target {i + 1}: {lat:.1f} mm from the crosshair (circle = 3 mm)",
                                "n = next target   q = quit"], c, pattern, True, cross=(K[0, 2], K[1, 2], r))
                if k2 in (ord("n"), ord("q"), 27):
                    break
            if k2 in (ord("q"), 27):
                break
            go_next = True
            i += 1
    finally:
        print("Returning to the start pose ...")
        arm.move(P0)
        if results:
            print(f"\nReach error over {len(results)} targets: mean {np.mean(results):.1f} mm, "
                  f"max {np.max(results):.1f} mm   ({'GOOD' if np.max(results) < 3 else 'needs work'})")
        cv2.destroyAllWindows()
        cam.close()
        arm.close()


def match_order(corners, X, pose, T_base_board, objp, K):
    """Pick the corner ordering (as detected, or reversed) that matches where the calibration
    predicts the board to be. Avoids mixing up corners when the view is rotated."""
    Tcb = inv_T(pose_to_T(pose) @ X) @ T_base_board
    P = (Tcb[:3, :3] @ objp.T).T + Tcb[:3, 3]
    uv = (K @ P.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    rev = corners[::-1].copy()
    if np.mean(np.linalg.norm(rev - uv, axis=1)) < np.mean(np.linalg.norm(corners - uv, axis=1)):
        return rev
    return corners


# ----------------------------------------------------------------------------------------------
# subcommand: seedlings
# ----------------------------------------------------------------------------------------------

def find_plan(path):
    if path:
        return path
    files = glob.glob("**/*_grasp_plan.json", recursive=True)
    if not files:
        print("No *_grasp_plan.json found. Run the seedling script, press s, then q.")
        sys.exit(1)
    return max(files, key=os.path.getmtime)


def cmd_seedlings(args):
    cal, X = load_calib(args.calib)
    plan_path = find_plan(args.plan)
    plan = json.load(open(plan_path))
    arm = Arm(args.ip, args.speed)
    P0 = arm.pose()
    look = cal.get("look_pose")
    if look:
        dpos = np.linalg.norm(np.array(P0[:3]) - np.array(look[:3]))
        drot = rot_angle_deg(rpy_to_R(*P0[3:]).T @ rpy_to_R(*look[3:]))
        print(f"Using plan {plan_path}")
        print(f"Arm pose now {np.round(P0, 1).tolist()} (differs from the calibration look pose by "
              f"{dpos:.1f} mm / {drot:.1f} deg)")
    print("IMPORTANT: the arm must be exactly where it was when you pressed 's' in the seedling script.\n")
    T_base_cam = pose_to_T(P0) @ X
    Rb = T_base_cam[:3, :3]
    rows = []
    print(" id  order  pickable      X_base    Y_base    Z_base (mm)   closing-axis angle (deg)   reasons")
    for s in plan["seedlings"]:
        g = T_base_cam[:3, :3] @ np.array(s["grasp_centre"]) + T_base_cam[:3, 3]
        ap = T_base_cam[:3, :3] @ np.array(s["approach"]) + T_base_cam[:3, 3]
        xc = Rb @ np.array(s["tool_x_closing"])
        yaw = math.degrees(math.atan2(xc[1], xc[0]))
        yaw = (yaw + 90) % 180 - 90                    # a two-finger gripper is symmetric
        row = {"id": s["id"], "order": s["order"], "pickable": s["pickable"], "reasons": s["reasons"],
               "grasp_base_mm": g.round(2).tolist(), "approach_base_mm": ap.round(2).tolist(),
               "closing_axis_base": xc.round(4).tolist(), "gripper_yaw_base_deg": round(yaw, 1),
               "open_mm": s.get("open_mm")}
        rows.append(row)
        print(f"{s['id']:3d}  {str(s['order'] or '-'):>5}  {str(s['pickable']):>8}   {g[0]:8.1f}  {g[1]:8.1f}  "
              f"{g[2]:8.1f}           {yaw:+7.1f}              {', '.join(s['reasons'])}")
    out = plan_path.replace("_grasp_plan.json", "_grasp_plan_BASE.json")
    with open(out, "w") as f:
        json.dump({"frame": "xArm base, mm", "robot_pose_at_capture": P0, "calib": args.calib,
                   "seedlings": rows}, f, indent=1)
    print(f"\nSaved robot-frame targets to {out}")
    zs = [r["grasp_base_mm"][2] for r in rows]
    print(f"Grasp heights in the robot frame: {min(zs):.1f} to {max(zs):.1f} mm "
          f"(table from calibration: {cal['table_z_mm']:.1f} mm)")
    if args.no_move:
        arm.close()
        return

    targets = [r for r in rows if r["pickable"] or args.all]
    targets.sort(key=lambda r: (r["order"] is None, r["order"] or 0))
    cam = Cam(cal.get("resolution", "HD1200"))
    K = cam.K
    min_z = cal["table_z_mm"] + args.min_clear
    R_c0 = T_base_cam[:3, :3]
    go_next = False
    print("\nCrosshair check: the arm puts each grasp point under the red crosshair, "
          f"{args.dist:.0f} mm below the camera, from a different yaw. n = next, q = quit")
    i = 0
    try:
        while i < len(targets):
            if not go_next:
                img = cam.grab()
                k = show(img, [f"seedling {targets[i]['id']}: press n to move, q to quit"])
                if k in (ord("q"), 27):
                    break
                if k != ord("n"):
                    continue
            go_next = False
            dy = 25 if i % 2 == 0 else -25
            R_c = rpy_to_R(0, 0, dy) @ R_c0
            P = aim_pose(X, R_c, targets[i]["grasp_base_mm"], args.dist)
            why = check_move(P0, P, args.max_travel, min_z)
            if why:
                print(f"  seedling {targets[i]['id']}: {why}")
                i += 1
                continue
            if arm.move(P):
                print(f"  seedling {targets[i]['id']}: camera centred at {np.round(P[:3], 1).tolist()}. "
                      "Is the crosshair on the stem, at the grasp point? Press n for the next one.")
                r = 3.0 * K[0, 0] / args.dist
                while True:
                    im2 = cam.grab()
                    k = show(im2, [f"seedling {targets[i]['id']}: crosshair should sit on the grasp point "
                                   f"(circle = 3 mm)", "n next   q quit"], cross=(K[0, 2], K[1, 2], r))
                    if k in (ord("n"), ord("q"), 27):
                        break
                if k in (ord("q"), 27):
                    break
                go_next = True
            i += 1
    finally:
        print("Returning to the look pose ...")
        arm.move(P0)
        cv2.destroyAllWindows()
        cam.close()
        arm.close()


# ----------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", default="192.168.1.210")
    ap.add_argument("--speed", type=float, default=40, help="mm/s (default 40)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calib", help="collect board views and solve")
    c.add_argument("--square-mm", type=float, default=18.0, help="MEASURED square size of your print")
    c.add_argument("--cols", type=int, default=9, help="inner corners along the long side")
    c.add_argument("--rows", type=int, default=6, help="inner corners along the short side")
    c.add_argument("--resolution", default="HD1200")
    c.add_argument("--data", default="calib_data")
    c.add_argument("--out", default="handeye.json")
    c.add_argument("--pivot-mm", type=float, default=0, help="tilt about a point this far below the flange "
                   "(default: board distance seen in the first capture + 45 mm)")
    c.add_argument("--max-travel", type=float, default=200.0, help="refuse moves further than this from start")
    c.add_argument("--max-drop", type=float, default=60.0, help="never go more than this below the start Z")

    s = sub.add_parser("solve", help="re-solve a saved captures.json (no hardware)")
    s.add_argument("file")
    s.add_argument("--square-mm", type=float, default=None)
    s.add_argument("--out", default=None)

    k = sub.add_parser("check", help="aim the camera at board corners from new angles")
    k.add_argument("--calib", default="handeye.json")
    k.add_argument("--max-travel", type=float, default=250.0)
    k.add_argument("--min-clear", type=float, default=200.0, help="min flange height above the table, mm")

    g = sub.add_parser("seedlings", help="convert the latest grasp plan to robot coordinates + crosshair check")
    g.add_argument("--calib", default="handeye.json")
    g.add_argument("--plan", default=None, help="a *_grasp_plan.json (default: newest found)")
    g.add_argument("--dist", type=float, default=250.0, help="camera-to-seedling distance for the check, mm")
    g.add_argument("--all", action="store_true", help="also visit seedlings that are not pickable")
    g.add_argument("--no-move", action="store_true", help="only print robot coordinates")
    g.add_argument("--max-travel", type=float, default=250.0)
    g.add_argument("--min-clear", type=float, default=200.0, help="min flange height above the table, mm")

    args = ap.parse_args()
    {"calib": cmd_calib, "solve": cmd_solve, "check": cmd_check, "seedlings": cmd_seedlings}[args.cmd](args)


if __name__ == "__main__":
    main()
