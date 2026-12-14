#!/usr/bin/env python3
"""
check_rtb.py  -  our kinematics (xarm_kin.py) against Peter Corke's Robotics Toolbox for Python

    pip3 install roboticstoolbox-python      (laptop / Colab is fine if it does not install on the Jetson)
    python3 check_rtb.py                     # -> rtb_check.txt, rtb_check.png

The toolbox has no xArm 6 model, so the arm is built in it from UFACTORY's modified-DH table
(RevoluteMDH links). The toolbox's own FK and its Levenberg-Marquardt IK (ikine_LM) then check our PoE FK
and our body-Jacobian IK: same robot, independent code. A planned path (plan_rrt.py simulation) is also
run through the toolbox model, as the "simulated xArm 6" of the proposal.
"""
import time

import numpy as np

import xarm_kin as kin


def build():
    import roboticstoolbox as rtb
    links = [rtb.RevoluteMDH(a=a / 1000.0, alpha=al, d=d / 1000.0, offset=off,
                             qlim=np.radians(kin.LIMITS[i])) for i, (a, al, d, off) in enumerate(kin.DH)]
    return rtb.DHRobot(links, name="xArm6 (UFACTORY modified DH)")


def main():
    import spatialmath as sm
    robot = build()
    print(robot)
    rng = np.random.default_rng(0)
    lines = []
    # FK
    worst = 0.0
    for _ in range(300):
        q = rng.uniform(kin.LIMITS[:, 0], kin.LIMITS[:, 1])
        T_rtb = np.array(robot.fkine(np.radians(q)).A)
        T_rtb[:3, 3] *= 1000.0
        worst = max(worst, float(np.abs(T_rtb - kin.fk(q)).max()))
    lines.append(f"FK, 300 random joint sets: largest difference toolbox vs ours {worst:.2e} (mm / rotation entries)")
    # IK
    seed = np.array([0.3, -34.9, -29.9, 0, 64.8, -89.7])
    e_ours, e_rtb, t_ours, t_rtb, dq = [], [], [], [], []
    fails = [0, 0]
    for _ in range(100):
        pose = [rng.uniform(230, 420), rng.uniform(-160, 60), rng.uniform(50, 360), 180, 0, rng.uniform(0, 180)]
        T = kin.pose_to_T(pose)
        t0 = time.perf_counter()
        q, _ = kin.ik(T, seed)
        t_ours.append((time.perf_counter() - t0) * 1000)
        Ts = T.copy()
        Ts[:3, 3] /= 1000.0
        t0 = time.perf_counter()
        sol = robot.ikine_LM(sm.SE3(Ts, check=False), q0=np.radians(seed), joint_limits=True)
        t_rtb.append((time.perf_counter() - t0) * 1000)
        if q is None:
            fails[0] += 1
        else:
            e_ours.append(np.linalg.norm(kin.fk(q)[:3, 3] - T[:3, 3]))
        if not sol.success:
            fails[1] += 1
        else:
            qr = np.degrees(sol.q)
            e_rtb.append(np.linalg.norm(kin.fk(qr)[:3, 3] - T[:3, 3]))
            if q is not None:
                d = (qr - q + 180) % 360 - 180
                dq.append(np.abs(d).max())
    lines.append(f"IK, 100 random tool-down poses over the table (same seed = look pose):")
    lines.append(f"  ours (body Jacobian, DLS): {100 - fails[0]} solved, position error max {max(e_ours):.3f} mm, "
                 f"time median {np.median(t_ours):.1f} ms")
    lines.append(f"  toolbox ikine_LM:          {100 - fails[1]} solved, position error max {max(e_rtb) if e_rtb else float('nan'):.3f} mm, "
                 f"time median {np.median(t_rtb):.1f} ms")
    lines.append(f"  same joint solution (max joint difference): median {np.median(dq):.3f} deg, max {np.max(dq):.3f} deg")
    # simulated planned path
    import plan_rrt as pr
    args = type("A", (), {"seed": 556, "trials": 1, "plots": 0, "no_box": False, "box_h": 150.0, "scenario": "block",
                          "tip_mm": 0.0, "approach_mm": 60.0, "margin": 5.0, "rrt_time": 0.8})()
    rngp = np.random.default_rng(args.seed)
    X = pr.default_calib()
    sph = pr.body_spheres(X)
    for _ in range(30):
        sc = pr.sim_scene(rngp, box=False)
        scene = pr.Scene(sc["cloud"], sc["bounds"], table_z=sc["table_z"], unknown="low")
        hover = pr.hover_for(sc["target"], X, sc["look"], sc["table_z"], scene=scene)
        box = pr.block_line(scene, sph, sc["look"], hover, sc["target"]["grasp"], args, rngp)
        if box is not None:
            break
    prob = pr.solve_reach(scene, sph, sc["look"], hover, planners=("line", "rrt"), target_xy=sc["target"]["grasp"][:2],
                          target_z=sc["table_z"] - 10)
    path = prob["results"]["rrt"]["path"]
    qs, info = pr.to_joint_path(path, kin.ik(kin.pose_to_T(sc["look"]), seed)[0], chk=prob["checker"])
    # interpolate joints linearly (what the controller does) and run them through the toolbox model
    Q = np.vstack([np.linspace(a, b, 15) for a, b in zip(qs[:-1], qs[1:])])
    P = np.array([np.array(robot.fkine(np.radians(q)).t) * 1000 for q in Q])
    lines.append(f"Simulated reach around a {box['top'] - sc['table_z']:.0f} mm box: RRT* path {len(path)} waypoints, "
                 f"{len(qs)} joint waypoints, joint motion within {info['max_dev_mm']:.2f} mm of the plan, "
                 f"min clearance {info['min_clear_mm']:.1f} mm (toolbox FK of {len(Q)} interpolated joint sets)")
    txt = "\n".join(lines)
    print(txt)
    open("rtb_check.txt", "w").write(txt + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import mpl3d_fix
    mpl3d_fix.enable_3d()
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    for q in Q[:: max(1, len(Q) // 6)]:
        F = [np.array(T.t) * 1000 for T in robot.fkine_all(np.radians(q))]
        F = np.array(F)
        ax.plot(F[:, 0], F[:, 1], F[:, 2], "-o", color="#999", lw=3, ms=3, alpha=0.6)
    ax.plot(P[:, 0], P[:, 1], P[:, 2], color="#1f77b4", lw=2, label="flange (toolbox FK of the joint path)")
    Pp = np.array(path)
    ax.plot(Pp[:, 0], Pp[:, 1], Pp[:, 2], "--o", color="#ff7f0e", lw=1.5, ms=3, label="RRT* plan")
    b = box
    x, y, h = b["c"][0], b["c"][1], b["top"]
    for z in (sc["table_z"], h):
        ax.plot([x - 25, x + 25, x + 25, x - 25, x - 25], [y - 25, y - 25, y + 25, y + 25, y - 25], [z] * 5, color="#8c564b")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    ax.legend(fontsize=8)
    ax.set_title("simulated xArm 6 (Robotics Toolbox model) following the plan")
    fig.tight_layout()
    fig.savefig("rtb_check.png", dpi=110)
    print("wrote rtb_check.txt, rtb_check.png")


if __name__ == "__main__":
    main()
