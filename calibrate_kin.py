#!/usr/bin/env python3
"""
calibrate_kin.py  -  fit OUR kinematic model to THIS robot (ME 556 ch. 1.7.1, data-driven model parameters;
ch. 12.1 Levenberg-Marquardt). The arm does NOT move.

Why: with UFACTORY's catalogue DH values, our FK differed from the xArm controller by ~2.5 mm at every pose
(dry run, 2026-12-13). The controller uses this arm's own calibrated parameters, and the hand-eye calibration
was made with the controller's poses, so our model must match the controller.

How: the controller's forward kinematics (get_forward_kinematics: pure computation, no motion) is asked for
~300 joint sets, most around the seedling workspace. The 24 modified-DH parameters (a, alpha, d, offset of
each joint) plus a small base and flange offset (3 + 3 mm) are then fitted by Levenberg-Marquardt so that our FK gives the same flange poses. 20 % of the
joint sets are held out to check the fit. Result -> xarm_kin_params.json, which xarm_kin.py then loads
automatically (delete the file to go back to the catalogue values).

    python3 calibrate_kin.py           # robot on (any mode), arm does not move, ~1 min
    python3 calibrate_kin.py --fake    # test without the robot (a fake controller with changed parameters)
"""
import argparse
import json
import math
import os
import time

import numpy as np

import xarm_kin as kin

W_ROT = 300.0          # 1 rad of orientation error weighs like 300 mm


def chain(p, q_deg):
    """Rigid modified-DH chain from a flat parameter vector: frames (base + 6 joints) and the flange pose."""
    T = np.eye(4)
    T[:3, 3] = p[24:27]
    F = [T.copy()]
    for i in range(6):
        a, al, d, off = p[4 * i:4 * i + 4]
        th = math.radians(q_deg[i]) + off
        ca, sa, ct, st = math.cos(al), math.sin(al), math.cos(th), math.sin(th)
        T = T @ np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -sa * d], [st * sa, ct * sa, ca, ca * d], [0, 0, 0, 1]])
        F.append(T.copy())
    Tt = np.eye(4)
    Tt[:3, 3] = p[27:30]
    return F, T @ Tt


def fk_params(p, q_deg):
    """FK from p = 6 x [a, alpha, d, offset] (modified DH) + base xyz + flange xyz + 6 sag compliances:
    the joints first sag under gravity (J2, J3, J5), then the rigid chain."""
    q = np.asarray(q_deg, float)
    c = p[30:36]
    if np.any(c):
        F, Tf = chain(p, q)
        h = kin.gravity_levers(F, Tf[:3, 3]) * c
        q = q.copy()
        q[1] += h[0] + h[1] + h[2]
        q[2] += h[3] + h[4]
        q[4] += h[5]
    return chain(p, q)[1]


def rot_err(Ra, Rb):
    """Rotation vector of Ra^T Rb (rad)."""
    R = Ra.T @ Rb
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    th = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-9:
        return v / 2
    return v * th / (2 * math.sin(th))


def residuals(p, Q, Ts):
    r = np.empty((len(Q), 6))
    for k, (q, T) in enumerate(zip(Q, Ts)):
        F = fk_params(p, q)
        r[k, :3] = F[:3, 3] - T[:3, 3]
        r[k, 3:] = W_ROT * rot_err(T[:3, :3], F[:3, :3])
    return r.ravel()


def errors(p, Q, Ts):
    pos = np.array([np.linalg.norm(fk_params(p, q)[:3, 3] - T[:3, 3]) for q, T in zip(Q, Ts)])
    ang = np.array([math.degrees(np.linalg.norm(rot_err(T[:3, :3], fk_params(p, q)[:3, :3]))) for q, T in zip(Q, Ts)])
    return pos, ang


def fit(p0, Q, Ts, iters=40, prior=1e-3):
    """Levenberg-Marquardt with a numerical Jacobian; a weak prior keeps unobservable parameters at nominal."""
    p = p0.copy()
    lam = 1e-2
    scale = np.array([1.0, 1e-3, 1.0, 1e-3] * 6 + [1.0] * 6 + [1e-4] * 6)   # mm; rad (x1000); deg/mm (x1e4)
    r = residuals(p, Q, Ts)
    cost = r @ r + prior * np.sum(((p - p0) / scale) ** 2)
    for it in range(iters):
        J = np.empty((len(r), len(p)))
        for j in range(len(p)):
            dp = np.zeros_like(p)
            dp[j] = scale[j] * 1e-3
            J[:, j] = (residuals(p + dp, Q, Ts) - r) / dp[j]
        Js = J * scale
        H = Js.T @ Js + prior * np.eye(len(p))
        g = Js.T @ r + prior * (p - p0) / scale
        improved = False
        for _ in range(10):
            step = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g) * scale
            pn = p + step
            rn = residuals(pn, Q, Ts)
            cn = rn @ rn + prior * np.sum(((pn - p0) / scale) ** 2)
            if cn < cost:
                p, r, cost, lam = pn, rn, cn, max(lam / 3, 1e-9)
                improved = True
                break
            lam *= 4
        rms = math.sqrt(np.mean((r.reshape(-1, 6)[:, :3] ** 2).sum(1)))
        print(f"  LM iteration {it + 1:2d}: position RMS {rms:.4f} mm   (lambda {lam:.1e})")
        if not improved or np.linalg.norm(step / scale) < 1e-7:
            break
    return p


def sample_joints(rng, n_work=240, n_wide=80):
    look = np.array([0.3, -34.9, -29.9, 0.0, 64.8, -89.7])
    Q = []
    while len(Q) < n_work:          # around the seedling workspace (what we actually use)
        q = look + rng.uniform([-45, -35, -40, -90, -60, -150], [45, 40, 35, 90, 60, 150])
        if kin.within_limits(q, 2.0):
            Q.append(q)
    while len(Q) < n_work + n_wide:  # the whole range, so the fit is not only local
        q = rng.uniform(kin.LIMITS[:, 0] + 2, kin.LIMITS[:, 1] - 2)
        Q.append(q)
    return np.array(Q)


class FakeCtrl:
    """A controller whose arm differs a little from the catalogue (to test the fit)."""
    def __init__(self, sag=False):
        self.sag = sag
        p = np.r_[np.array([v for r in kin.DH_NOMINAL for v in r], float), np.zeros(12)]
        p[28] += 0.6         # flange y offset
        p[8] += 1.8          # a3
        p[14] -= 1.1         # d4
        p[11] += math.radians(0.12)   # offset3
        p[13] += math.radians(0.08)   # alpha4
        p[22] += 0.7         # d6
        self.p = p

    def fk(self, q):
        q = np.asarray(q, float).copy()
        if self.sag:
            # joints that bend under gravity: J2/J3 deflect in proportion to the gravity torque they carry
            F = kin.fk_dh(q, frames=True)
            reach2 = np.linalg.norm(F[6][:2, 3] - F[2][:2, 3])
            reach3 = np.linalg.norm(F[6][:2, 3] - F[3][:2, 3])
            q[1] += 0.0012 * reach2           # deg per mm of horizontal reach
            q[2] += 0.0008 * reach3
        return 0, kin.T_to_pose(fk_params(self.p, q))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", default="192.168.1.210")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--fake-sag", action="store_true", help="fake controller that also bends under gravity")
    ap.add_argument("--wide", type=float, default=0.0,
                    help="fraction of joint sets over the whole range (default 0: seedling workspace only)")
    ap.add_argument("--save-max", type=float, default=0.5, help="save only if held-out max error is below this, mm")
    ap.add_argument("--n", type=int, default=320, help="joint sets to ask the controller")
    ap.add_argument("--out", default=kin.PARAMS_FILE)
    args = ap.parse_args()
    rng = np.random.default_rng(556)
    n_wide = int(round(args.n * args.wide))
    Q = sample_joints(rng, n_work=args.n - n_wide, n_wide=n_wide)
    ctrl_dh = None
    if args.fake:
        fake = FakeCtrl(sag=args.fake_sag)
        fkc = fake.fk
        print("FAKE controller (catalogue values changed: flange y +0.6 mm, a3 +1.8 mm, d4 -1.1 mm, d6 +0.7 mm, offset3 +0.12 deg, alpha4 +0.08 deg)")
    else:
        from xarm.wrapper import XArmAPI
        a = XArmAPI(args.ip, is_radian=False)
        time.sleep(0.5)
        print(f"connected to {args.ip}; the arm will NOT move (only FK computations are requested)")
        try:
            code, dh = a.get_dh_params()
            if code == 0:
                ctrl_dh = [float(v) for v in dh]
                print(f"  controller reports DH params (code 0): {np.round(ctrl_dh, 4).tolist()}")
        except Exception as e:     # older SDK / firmware
            print(f"  get_dh_params not available ({type(e).__name__})")

        def fkc(q):
            return a.get_forward_kinematics([float(v) for v in q] + [0.0], input_is_radian=False,
                                            return_is_radian=False)
    Ts, Qok = [], []
    t0 = time.time()
    for q in Q:
        code, pose = fkc(q)
        if code == 0 and pose is not None:
            Ts.append(kin.pose_to_T([float(v) for v in pose[:6]]))
            Qok.append(q)
    Q = np.array(Qok)
    print(f"  {len(Q)} controller FK answers in {time.time() - t0:.1f} s")
    if len(Q) < 50:
        print("Too few answers from the controller - is the robot on and connected? Nothing saved.")
        return
    idx = rng.permutation(len(Q))
    n_test = len(Q) // 5
    te, tr = idx[:n_test], idx[n_test:]
    p0 = np.r_[np.array([v for r in kin.DH_NOMINAL for v in r], float), np.zeros(12)]
    pos0, ang0 = errors(p0, Q[te], [Ts[i] for i in te])
    print(f"catalogue model vs controller (held-out {n_test}): position mean {pos0.mean():.3f}, max {pos0.max():.3f} mm;"
          f" angle max {ang0.max():.3f} deg")
    print("fitting 24 DH parameters + base/flange offsets + joint sag under gravity (Levenberg-Marquardt) ...")
    p = fit(p0, Q[tr], [Ts[i] for i in tr])
    pos1, ang1 = errors(p, Q[te], [Ts[i] for i in te])
    print(f"fitted model vs controller (held-out {n_test}): position mean {pos1.mean():.4f}, max {pos1.max():.4f} mm;"
          f" angle max {ang1.max():.4f} deg")
    look = np.array([0.3, -34.9, -29.9, 0.0, 64.8, -89.7])
    _, pl = fkc(look)
    if pl is not None:
        Tl = kin.pose_to_T([float(v) for v in pl[:6]])
        print(f"at the look-pose joints: catalogue {np.linalg.norm(fk_params(p0, look)[:3, 3] - Tl[:3, 3]):.3f} mm -> "
              f"fitted {np.linalg.norm(fk_params(p, look)[:3, 3] - Tl[:3, 3]):.3f} mm")
    names = ["a", "alpha", "d", "offset"]
    print("changed parameters (fitted - catalogue):")
    cs = p[30:36]
    if np.any(np.abs(cs) > 1e-6):
        print(f"   joint sag (deg per 100 mm of gravity lever): J2 {np.round(100 * cs[:3], 4).tolist()}  "
              f"J3 {np.round(100 * cs[3:5], 4).tolist()}  J5 {round(100 * cs[5], 4)}")
    for k, lab in ((24, "base"), (27, "flange")):
        d = p[k:k + 3] - p0[k:k + 3]
        if np.abs(d).max() > 0.05:
            print(f"   {lab} offset x y z {np.round(d, 3).tolist()} mm")
    for i in range(6):
        for j in range(4):
            d = p[4 * i + j] - p0[4 * i + j]
            if (j in (0, 2) and abs(d) > 0.05) or (j in (1, 3) and abs(math.degrees(d)) > 0.005):
                print(f"   joint {i + 1} {names[j]:6s} {d:+.3f} mm" if j in (0, 2) else
                      f"   joint {i + 1} {names[j]:6s} {math.degrees(d):+.4f} deg")
    # also check on the WORKING poses only: hover / look poses over the seedling area through our own IK
    Wq = []
    for _ in range(60):
        pose = [rng.uniform(220, 420), rng.uniform(-170, 80), rng.uniform(40, 380), 180, 0, rng.uniform(-10, 190)]
        qq, _ = kin.ik(kin.pose_to_T(pose), look)
        if qq is not None:
            Wq.append(qq)
    WT, WQ = [], []
    for qq in Wq:
        code, pw = fkc(qq)
        if code == 0 and pw is not None:
            WT.append(kin.pose_to_T([float(v) for v in pw[:6]]))
            WQ.append(qq)
    if WQ:
        pw0, _ = errors(p0, WQ, WT)
        pw1, aw1 = errors(p, WQ, WT)
        print(f"working poses over the seedling area ({len(WQ)}): catalogue mean {pw0.mean():.3f} max {pw0.max():.3f} mm"
              f" -> fitted mean {pw1.mean():.3f} max {pw1.max():.3f} mm, angle max {aw1.max():.3f} deg")
    worst = max(pos1.max(), pw1.max() if WQ else 0.0)
    if worst > args.save_max:
        print(f"\nThe fit is not good enough (max {worst:.2f} mm > {args.save_max} mm) - NOT saved. Send this output to Claude.")
        return
    out = {"DH": [[float(v) for v in p[4 * i:4 * i + 4]] for i in range(6)],
           "BASE_XYZ": [float(v) for v in p[24:27]], "TOOL_XYZ": [float(v) for v in p[27:30]],
           "COMPLIANCE": [float(v) for v in p[30:36]],
           "units": "a, d in mm; alpha, offset in rad (modified DH, same layout as xarm_kin.DH)",
           "date": time.strftime("%Y-%m-%d"), "n_fit": int(len(tr)), "n_test": int(n_test),
           "mean_before_mm": round(float(pos0.mean()), 3), "max_before_mm": round(float(pos0.max()), 3),
           "mean_after_mm": round(float(pos1.mean()), 4), "max_after_mm": round(float(pos1.max()), 4),
           "max_angle_after_deg": round(float(ang1.max()), 4), "fake": bool(args.fake),
           "work_mean_before_mm": round(float(pw0.mean()), 3) if WQ else None,
           "work_max_before_mm": round(float(pw0.max()), 3) if WQ else None,
           "work_mean_after_mm": round(float(pw1.mean()), 4) if WQ else None,
           "work_max_after_mm": round(float(pw1.max()), 4) if WQ else None, "wide_fraction": args.wide,
           "controller_get_dh_params": ctrl_dh}
    if args.fake:
        args.out = "xarm_kin_params_FAKE.json"
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nsaved {args.out}" + ("" if args.fake else " - xarm_kin.py (and mimic_pick --ik own) now use it."
                                                         " Run the dry run again to check."))


if __name__ == "__main__":
    main()
