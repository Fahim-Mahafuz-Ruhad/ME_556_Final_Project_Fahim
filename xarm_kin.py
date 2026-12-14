#!/usr/bin/env python3
"""
xarm_kin.py  -  our own forward and inverse kinematics for the UFACTORY xArm 6 (ME 556 ch. 1.2-1.5)

Forward kinematics: product of exponentials (PoE, ch. 1.4.3), space form
    T(q) = exp([S1] q1) exp([S2] q2) ... exp([S6] q6) M
    The screw axes S_i and the home pose M are read off the xArm 6 nominal geometry at q = 0
    (modified DH values from UFACTORY); the PoE result is checked against a DH chain and Studio.
Inverse kinematics: Newton-Raphson on the body twist (ch. 1.5, "Numerical IK using the body Jacobian"),
    V_b = log( T(q)^-1 T_desired ),   q <- q + J_b(q)^+ V_b
    with damped least squares (J^T (J J^T + l^2 I)^-1) so it stays well behaved near the wrist
    singularity (J5 ~ 0 deg, which happens at the seedling), joint limits, and several seeds.

    python3 xarm_kin.py        # self-test: PoE vs DH, Studio poses, IK round trips, timing

Units: mm and degrees at the interface (like the xArm SDK), radians inside.
Poses are [x, y, z, roll, pitch, yaw] with R = Rz(yaw) Ry(pitch) Rx(roll) (xArm convention).
"""
import json
import math
import os
import time

import numpy as np

# ---------------------------------------------------------------- geometry (UFACTORY nominal, mm)
_T2 = math.atan2(284.5, 53.5)
DH = [(0, 0, 267, 0), (0, -math.pi / 2, 0, -_T2), (289.48866, 0, 0, _T2),
      (77.5, -math.pi / 2, 342.5, 0), (0, math.pi / 2, 0, 0), (76, -math.pi / 2, 97, 0)]   # a, alpha, d, offset
DH_NOMINAL = [tuple(r) for r in DH]
BASE_XYZ = np.zeros(3)      # small base / flange offsets (mm), only non-zero after calibrate_kin.py
TOOL_XYZ = np.zeros(3)
# joint compliance (gravity sag): J2, J3, J5 turn a little under the gravity torque they carry.
# [J2: elbow, wrist, flange lever | J3: wrist, flange lever | J5: flange lever], degrees per mm of lever arm
COMPLIANCE = np.zeros(6)
MODEL = "UFACTORY nominal DH"
# calibrate_kin.py fits this robot's own parameters to the controller and saves them here; used when present
PARAMS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xarm_kin_params.json")
if os.path.exists(PARAMS_FILE):
    try:
        _p = json.load(open(PARAMS_FILE))
        DH = [tuple(float(v) for v in r) for r in _p["DH"]]
        BASE_XYZ = np.array(_p.get("BASE_XYZ", [0, 0, 0]), float)
        TOOL_XYZ = np.array(_p.get("TOOL_XYZ", [0, 0, 0]), float)
        COMPLIANCE = np.array(_p.get("COMPLIANCE", [0] * 6), float)
        MODEL = f"calibrated to the controller ({_p.get('date', '?')}, fit max {_p.get('max_after_mm', '?')} mm)"
    except (ValueError, KeyError, OSError):
        pass
# joint limits (deg), xArm 6
LIMITS = np.array([[-360, 360], [-118, 120], [-225, 11], [-360, 360], [-97, 180], [-360, 360]], float)


# ---------------------------------------------------------------- small Lie-group helpers
def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)


def exp_so3(w, th):
    W = skew(w)
    return np.eye(3) + math.sin(th) * W + (1 - math.cos(th)) * W @ W


def exp_se3(S, th):
    """exp([S] th) for a unit screw S = [w, v]."""
    w, v = S[:3], S[3:]
    T = np.eye(4)
    if np.linalg.norm(w) < 1e-12:
        T[:3, 3] = v * th
        return T
    W = skew(w)
    R = exp_so3(w, th)
    G = np.eye(3) * th + (1 - math.cos(th)) * W + (th - math.sin(th)) * W @ W
    T[:3, :3] = R
    T[:3, 3] = G @ v
    return T


def log_se3(T):
    """Twist V = [w, v] (rad, mm) with exp([V]) = T."""
    R, p = T[:3, :3], T[:3, 3]
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    th = math.acos(c)
    if th < 1e-9:
        return np.r_[0, 0, 0, p]
    if abs(math.pi - th) < 1e-6:                                 # 180 deg: pick the axis from R + I
        k = int(np.argmax(np.diag(R)))
        w = (R[:, k] + np.eye(3)[:, k]) / math.sqrt(2 * (1 + R[k, k]))
    else:
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    W = skew(w)
    Ginv = np.eye(3) / th - 0.5 * W + (1 / th - 0.5 / math.tan(th / 2)) * W @ W
    return np.r_[w * th, Ginv @ p * th]


def adjoint(T):
    R, p = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = R
    A[3:, 3:] = R
    A[3:, :3] = skew(p) @ R
    return A


def inv_T(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def rpy_to_R(roll, pitch, yaw):
    r, p, y = np.radians([roll, pitch, yaw])
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def R_to_rpy(R):
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(pitch)) > 1e-6:
        return [math.degrees(math.atan2(R[2, 1], R[2, 2])), math.degrees(pitch), math.degrees(math.atan2(R[1, 0], R[0, 0]))]
    return [0.0, math.degrees(pitch), math.degrees(math.atan2(-R[0, 1], R[1, 1]))]


def pose_to_T(pose):
    T = np.eye(4)
    T[:3, :3] = rpy_to_R(*pose[3:6])
    T[:3, 3] = pose[:3]
    return T


def T_to_pose(T):
    return [float(v) for v in T[:3, 3]] + R_to_rpy(T[:3, :3])


# ---------------------------------------------------------------- DH chain (reference / link drawing)
def _mdh(a, al, d, th):
    ca, sa, ct, st = math.cos(al), math.sin(al), math.cos(th), math.sin(th)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -sa * d], [st * sa, ct * sa, ca, ca * d], [0, 0, 0, 1]])


def fk_dh(q_deg, frames=False):
    """DH chain. frames=True: base + the 6 joint frames (for the screw axes); else the flange pose."""
    T = np.eye(4)
    T[:3, 3] = BASE_XYZ
    out = [T.copy()]
    for (a, al, d, off), q in zip(DH, q_deg):
        T = T @ _mdh(a, al, d, math.radians(q) + off)
        out.append(T.copy())
    if frames:
        return out
    Tt = np.eye(4)
    Tt[:3, 3] = TOOL_XYZ
    return T @ Tt


# ---------------------------------------------------------------- PoE model built from the zero pose
def _build_poe():
    F = fk_dh([0] * 6, frames=True)
    S = []
    for i in range(1, 7):                    # joint i turns about z of DH frame i
        w = F[i][:3, 2]
        p = F[i][:3, 3]
        S.append(np.r_[w, -np.cross(w, p)])
    Tt = np.eye(4)
    Tt[:3, 3] = TOOL_XYZ
    return np.array(S), F[6] @ Tt


S_LIST, M_HOME = _build_poe()


def set_dh(dh, base_xyz=(0, 0, 0), tool_xyz=(0, 0, 0), compliance=(0, 0, 0, 0, 0, 0)):
    """Use another DH table (a, alpha, d, offset per joint) + base/flange offsets + sag from now on."""
    global DH, S_LIST, M_HOME, BASE_XYZ, TOOL_XYZ, COMPLIANCE
    DH = [tuple(float(v) for v in r) for r in dh]
    BASE_XYZ, TOOL_XYZ = np.array(base_xyz, float), np.array(tool_xyz, float)
    COMPLIANCE = np.array(compliance, float)
    S_LIST, M_HOME = _build_poe()


def gravity_levers(F, p_flange):
    """Lever arms (mm) of gravity about joints 2, 3, 5: z_j . ((p - o_j) x (0, 0, -1)), for the elbow, wrist and
    flange points. F = rigid DH frames (fk_dh frames=True)."""
    def lev(j, p):
        return float(F[j][:3, 2] @ np.cross(p - F[j][:3, 3], [0.0, 0.0, -1.0]))
    o3, o4 = F[3][:3, 3], F[4][:3, 3]
    return np.array([lev(2, o3), lev(2, o4), lev(2, p_flange), lev(3, o4), lev(3, p_flange), lev(5, p_flange)])


def deflection(q_deg, comp=None):
    """Joint sag (deg) at the commanded joints: dq2, dq3, dq5 = compliance x gravity lever arms."""
    c = COMPLIANCE if comp is None else comp
    d = np.zeros(6)
    if not np.any(c):
        return d
    F = fk_dh(q_deg, frames=True)
    h = gravity_levers(F, fk_dh(q_deg)[:3, 3]) * c
    d[1], d[2], d[4] = h[0] + h[1] + h[2], h[3] + h[4], h[5]
    return d


def fk_rigid(q_deg):
    """Product of exponentials, no sag."""
    T = np.eye(4)
    for S, q in zip(S_LIST, q_deg):
        T = T @ exp_se3(S, math.radians(q))
    return T @ M_HOME


def fk(q_deg):
    """Flange pose T (4x4, mm) for joint angles in degrees - product of exponentials, evaluated at the joints
    after gravity sag (zero sag unless calibrate_kin.py found some)."""
    q = np.asarray(q_deg, float)
    return fk_rigid(q + deflection(q))


def jacobian_space(q_deg):
    q_deg = np.asarray(q_deg, float)
    q_deg = q_deg + deflection(q_deg)
    J = np.zeros((6, 6))
    T = np.eye(4)
    for i, (S, q) in enumerate(zip(S_LIST, q_deg)):
        J[:, i] = adjoint(T) @ S
        T = T @ exp_se3(S, math.radians(q))
    return J


def jacobian_body(q_deg):
    return adjoint(inv_T(fk(q_deg))) @ jacobian_space(q_deg)


def within_limits(q_deg, margin=0.0):
    q = np.asarray(q_deg)
    return bool(np.all(q >= LIMITS[:, 0] + margin) and np.all(q <= LIMITS[:, 1] - margin))


def ik(T_d, q_seed_deg, tol_mm=0.05, tol_deg=0.05, max_iter=100, damping=2.0, extra_seeds=True):
    """Numerical IK (body Jacobian, damped least squares). Returns (q_deg, info) or (None, info).

    Units inside the iteration: rad for angles, mm for lengths; the damping is in mm (it matters
    only near singularities). Tries the seed first, then a few nearby seeds."""
    seeds = [np.asarray(q_seed_deg, float)]
    if extra_seeds:
        rng = np.random.default_rng(0)
        for _ in range(6):
            seeds.append(seeds[0] + rng.normal(0, 25, 6))
    best = None
    t0 = time.perf_counter()
    for k, s in enumerate(seeds):
        q = np.radians(s)
        for it in range(max_iter):
            T = fk(np.degrees(q))
            Vb = log_se3(inv_T(T) @ T_d)
            err_rot = math.degrees(np.linalg.norm(Vb[:3]))
            err_pos = np.linalg.norm(T_d[:3, 3] - T[:3, 3])
            if err_rot < tol_deg and err_pos < tol_mm:
                break
            J = jacobian_body(np.degrees(q))
            W = np.diag([300.0] * 3 + [1.0] * 3)          # 1 rad of rotation weighs like 300 mm
            Jw, Vw = W @ J, W @ Vb
            dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + damping ** 2 * np.eye(6), Vw)
            n = np.linalg.norm(dq)
            if n > math.radians(20):
                dq *= math.radians(20) / n
            q = q + dq
            q = np.clip(q, np.radians(LIMITS[:, 0]), np.radians(LIMITS[:, 1]))   # projected step: stay in limits
        qd = np.degrees(q)
        info = {"seed": k, "iterations": it + 1, "pos_err_mm": float(err_pos), "rot_err_deg": float(err_rot),
                "time_ms": (time.perf_counter() - t0) * 1000.0}
        ok = err_pos < tol_mm * 10 and err_rot < tol_deg * 10 and within_limits(qd)
        if ok:
            # keep J1, J4, J6 closest to the seed (they can wrap by 360)
            for j in (0, 3, 5):
                while qd[j] - s[j] > 180 and qd[j] - 360 >= LIMITS[j, 0]:
                    qd[j] -= 360
                while s[j] - qd[j] > 180 and qd[j] + 360 <= LIMITS[j, 1]:
                    qd[j] += 360
            info["joint_step_deg"] = float(np.max(np.abs(qd - seeds[0])))
            return qd, info
        if not within_limits(qd):
            bad = [f"J{j + 1} {qd[j]:.1f}" for j in range(6) if not LIMITS[j, 0] <= qd[j] <= LIMITS[j, 1]]
            info["why"] = "outside joint limits: " + ", ".join(bad)
        elif err_pos >= tol_mm * 10:
            info["why"] = f"did not converge ({err_pos:.1f} mm)"
        if best is None or err_pos < best["pos_err_mm"]:
            best = info
    best["time_ms"] = (time.perf_counter() - t0) * 1000.0
    return None, best


def manipulability(q_deg):
    """Smallest singular value of the 6x6 body Jacobian (mm-scaled): ~0 near a singularity."""
    J = jacobian_body(q_deg)
    J = np.diag([300.0] * 3 + [1.0] * 3) @ J
    return float(np.linalg.svd(J, compute_uv=False)[-1])


# ---------------------------------------------------------------- self-test
def _selftest():
    print(f"xarm_kin self-test   (model: {MODEL})")
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(500):
        q = rng.uniform(LIMITS[:, 0], LIMITS[:, 1])
        d = np.abs(fk_rigid(q) - fk_dh(q)).max()
        worst = max(worst, d)
    print(f"  PoE vs DH chain, 500 random poses: max difference {worst:.2e} (mm / rotation entries)")
    p = T_to_pose(fk([0] * 6))
    print(f"  all joints 0 -> X {p[0]:.1f} Y {p[1]:.1f} Z {p[2]:.1f}   (xArm Studio: 207, 0, 112)")
    # IK round trips around the seedling workspace
    look_q = np.array([0.3, -34.9, -29.9, 0.0, 64.8, -89.7])
    errs, times, fails = [], [], 0
    for _ in range(300):
        pose = [rng.uniform(220, 380), rng.uniform(-160, 60), rng.uniform(60, 380), 180, 0, rng.uniform(0, 180)]
        q, info = ik(pose_to_T(pose), look_q)
        if q is None:
            fails += 1
            continue
        errs.append(np.linalg.norm(fk(q)[:3, 3] - np.array(pose[:3])))
        times.append(info["time_ms"])
    print(f"  IK, 300 random seedling-area poses from the look-pose seed: {300 - fails} solved, "
          f"pos error max {max(errs):.4f} mm, time median {np.median(times):.1f} ms (max {max(times):.0f} ms)")
    pose = [300, 1.5, 358, 180, 0, 90]
    q, info = ik(pose_to_T(pose), np.zeros(6))
    print(f"  look pose [300, 1.5, 358, 180, 0, 90] -> joints {np.round(q, 1).tolist()}  ({info['iterations']} it.)")
    print(f"  weakest direction (smallest singular value) at the look pose {manipulability(q):.1f}, "
          f"with J5 = 0: {manipulability([0, -20, -40, 0, 0, 0]):.1f}  (wrist near-singularity at the stem)")


if __name__ == "__main__":
    _selftest()
